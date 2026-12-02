"""R5.1 D01: one shared final selection over the complete candidate list.

The research pipeline already computes candidate rows (candidate_id, state,
score, physical_status, cnn_pose_score).  This module maps those rows onto the
frozen ``r4_cnn_v1`` selector inputs and selects within each chemical-state
scope.  It does not read reference coordinates, RMSD/joint labels, cluster
support or sampling convergence.

Mapping is explicit:
  identity = candidate["identity"] (research pipeline enforces input identity)
  pb       = candidate["physical_status"] == "eligible"
  affinity = candidate["score"]
  cnn      = candidate["cnn_pose_score"]
Missing/nonfinite CNN or affinity makes that candidate ineligible; there is no
silent fallback to the legacy ranking.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from app.modules.analysis.pose_selectors import (
    SELECTOR_ID, SELECTOR_VERSION, VINA_SELECTOR_ID, VINA_SELECTOR_VERSION,
    select_r4_cnn_v1, select_vina_energy_v1,
)


_CHEMICAL_STATE_FIELDS = ("smiles", "protomer_smiles", "formal_charge")

# R2/N3: one selection scope may only be ranked on ONE engine and ONE potential.
# The 7OLT r4g pool mixed 60 vinardo rows (kcal/mol, all > -4.93) with 76 gnina
# rows (down to -7.57); vina_energy_v1 then "won" the gnina pose by scale and
# delivered 8.914 A, while that same pose costs -3.16 kcal/mol on the production
# potential and a 1.293 A pose costs -6.93.  A foreign-context row is therefore
# re-scored onto the production context (same receptor, unchanged coordinates)
# before it may enter the comparison; if that re-score fails the row stays
# ineligible -- the foreign value is never used as a fallback.
POOL_SCORE_RULE_VERSION = "uniform_pool_score_v2"
POOL_SCORE_FIELD = "pool_score"


def score_context(candidate: dict) -> tuple[str, str]:
    """(execution_engine, scoring_function) of the value stored in ``score``."""
    scope = candidate.get("score_scope") or {}
    if not isinstance(scope, dict):
        return ("", "")
    return (str(scope.get("execution_engine") or ""),
            str(scope.get("scoring_function") or ""))


def normalize_pool_scores(
    candidates: Iterable[dict],
    *,
    receptor_pdbqt: Any = None,
    engine_binary: Any = None,
    scorer: Any = None,
    work_dir: Any = None,
) -> tuple[list[dict], dict]:
    """Give every row one comparable score before a shared selection.

    Returns ``(rows, audit)``; the input rows are not mutated.  A pool that
    already carries a single ``(engine, potential)`` context is returned
    unchanged, so an ordinary single-route task keeps its exact behaviour.

    Reference context: the production Vina route when present (the ordinary
    arm), otherwise the largest context.  In a mixed domain EVERY row is
    re-scored with ``scorer`` (``cross_rescore.vina_score`` by default) on the
    same receptor with unchanged coordinates, not only the foreign rows: the
    r4h same-pose cross-check showed the reference rows themselves deviate from
    a common re-computation (up to 1.8 kcal/mol, and 4.4 kcal/mol on an arms-B
    pose whose stored SDF carries no explicit hydrogens), so keeping the
    search-time score for one side still compares two representations.

    A failed re-score leaves ``pool_score`` None, and any failure marks the
    whole domain ``mixed_context_incomplete`` so the caller stops ranking it:
    no fallback to the raw number, which is what let a representation
    difference look like physics.
    """
    rows = [dict(row) for row in candidates]
    contexts: dict[tuple[str, str], int] = {}
    for row in rows:
        ctx = score_context(row)
        contexts[ctx] = contexts.get(ctx, 0) + 1
    audit: dict[str, Any] = {
        "rule_version": POOL_SCORE_RULE_VERSION,
        "contexts": {f"{e}|{f}": n for (e, f), n in contexts.items()},
        "n_rows": len(rows),
        "n_rescored": 0,
        "n_failed": 0,
        "reference_context": None,
        "status": "single_context_no_action",
    }
    if len(contexts) <= 1:
        return rows, audit

    vina_contexts = [ctx for ctx in contexts if ctx[0] == "vina"]
    reference = max(vina_contexts or list(contexts), key=lambda c: contexts[c])
    potential = reference[1] or "vina"
    audit["reference_context"] = f"{reference[0]}|{reference[1]}"
    audit["potential"] = potential
    audit["engine_binary"] = str(engine_binary) if engine_binary else "vina"

    if scorer is None:
        from app.modules.analysis.cross_rescore import vina_score as scorer  # noqa: PLC0415

    usable = bool(receptor_pdbqt) and Path(str(receptor_pdbqt)).is_file()
    audit["receptor_pdbqt"] = str(receptor_pdbqt) if receptor_pdbqt else None
    audit["status"] = ("mixed_context_normalized" if usable
                       else "mixed_context_without_receptor_refused")

    for row in rows:
        ctx = score_context(row)
        if not usable:
            row[POOL_SCORE_FIELD] = None
            row["pool_score_context"] = {"rescored": False,
                                         "reason": "mixed_context_without_receptor"}
            continue
        detail = scorer(row.get("sdf_content") or "", receptor_pdbqt,
                        work_dir=(Path(work_dir) / f"pool_score_{str(row.get('candidate_id'))[:12]}")
                        if work_dir else None,
                        vina_binary=engine_binary, scoring_function=potential)
        value = (detail or {}).get("vina_energy")
        row[POOL_SCORE_FIELD] = value
        row["pool_score_context"] = {
            "execution_engine": reference[0],
            "scoring_function": potential,
            "rescored": True,
            "original_context": f"{ctx[0]}|{ctx[1]}",
            "original_score": row.get("score"),
            "pose_sha256": hashlib.sha256(
                (row.get("sdf_content") or "").encode("utf-8")).hexdigest(),
            "error": (detail or {}).get("error"),
        }
        if value is None:
            audit["n_failed"] += 1
        else:
            audit["n_rescored"] += 1
    if audit["status"] == "mixed_context_normalized" and audit["n_failed"]:
        # One unscored row is enough to make the domain unrankable: ranking the
        # rest would silently compare a re-scored subset with an ununified one.
        audit["status"] = "mixed_context_incomplete"
    return rows, audit


def _state_key(candidate: dict) -> str:
    """Chemical-state scope: identity/formal charge/stereochemistry only.

    Grouping prefers the shared canonical chemical_state_id when
    present (search/score/select/deliver share one ID; same state never gets
    duplicate search budgets).  Legacy rows without a state_id keep the
    historical normalized-dict key (legacy grouping preserved verbatim).
    Enumeration counters and provenance metadata never split a state.
    """
    state = candidate.get("state") or {}
    if isinstance(state, dict):
        sid = state.get("chemical_state_id") or candidate.get("chemical_state_id")
        if sid:
            return f"state_id:{sid}"
        normalized = {f: state[f] for f in _CHEMICAL_STATE_FIELDS if state.get(f) is not None}
        if normalized:
            return json.dumps(normalized, sort_keys=True, ensure_ascii=False, default=str)
    return json.dumps(state, sort_keys=True, ensure_ascii=False, default=str)


def selector_input(candidate: dict) -> dict:
    """Map a research candidate row onto the frozen selector inputs.

    R56/E01 hard gate: the prepared-state authority certification travels with
    the row and is required by the selector; ``authority`` False/unknown blocks
    the candidate from primary, alternates and research recommendations even
    when identity, PB and scores are perfect (F01 control).

    R2/N3: when the row carries a ``pool_score`` (a mixed-engine pool that was
    normalized onto the production context) the selector ranks on that value,
    never on the foreign-engine number.  A present-but-None ``pool_score`` makes
    the row ineligible instead of falling back.
    """
    authority = candidate.get("authority_certified")
    if authority is None:
        auth = candidate.get("authority") or {}
        if isinstance(auth, dict):
            authority = auth.get("certified")
    affinity = (candidate.get(POOL_SCORE_FIELD) if POOL_SCORE_FIELD in candidate
                else candidate.get("score"))
    return {
        "candidate_id": candidate["candidate_id"],
        "authority": authority is True,
        "identity": candidate.get("identity") is True,
        "pb": candidate.get("physical_status") == "eligible",
        "affinity": affinity,
        "cnn_score": candidate.get("cnn_pose_score"),
        "readable_3d": candidate.get("readable_3d") is not False,
    }


def select_final_candidates(candidates: Iterable[dict], selector_id: Any) -> dict:
    """Select a primary candidate within each chemical-state scope.

    Returns ``primary`` only when exactly one state scope exists and it has an
    eligible candidate.  Unresolved multi-state jobs keep per-state primaries
    (``by_state``) but no global primary, matching the existing chemical-state
    policy.
    """
    rows = list(candidates)
    if selector_id not in (SELECTOR_ID, VINA_SELECTOR_ID):
        return {"selector_id": selector_id, "selector_version": None,
                "status": "legacy_or_unknown_selector", "primary": None,
                "by_state": [], "n_candidates": len(rows)}
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(_state_key(row), []).append(row)
    by_state = []
    for state_key, members in groups.items():
        mapped = [selector_input(row) for row in members]
        if selector_id == VINA_SELECTOR_ID:
            result = select_vina_energy_v1(mapped)
        else:
            result = select_r4_cnn_v1(mapped)
        by_state.append({
            "state_key": state_key,
            "n_candidates": len(members),
            "primary_candidate_id": (result["primary"] or {}).get("candidate_id"),
            "selector_stats": result["stats"],
        })
    primaries = [s for s in by_state if s["primary_candidate_id"]]
    if len(groups) == 1 and len(primaries) == 1:
        primary = next(r for r in rows if r["candidate_id"] == primaries[0]["primary_candidate_id"])
        status = "selected"
    elif primaries:
        primary = None
        status = "unresolved_multiple_states"
    else:
        primary = None
        status = "no_eligible_candidate"
    return {"selector_id": selector_id,
            "selector_version": (VINA_SELECTOR_VERSION if selector_id == VINA_SELECTOR_ID
                                 else SELECTOR_VERSION),
            "status": status, "primary": primary, "by_state": by_state,
            "n_candidates": len(rows)}


# --- R55/D02B: finite alternates per chemical state (versioned rule) --------
#
# alternates_rule_v1:
# * one frozen primary (r4_cnn_v1 semantics) per CHEMICAL state;
# * up to two alternates: disagreement candidates first (frozen old-expert
# b2702027 native scores and affinity order supplied by the caller as
# ``disagreement_order``), then CNN fill;
# * conformational distinction uses same-receptor-frame full heavy-atom
# pose-pose distance at a fixed 2.5 A threshold, deterministic
# complete-link style - NEVER centroid distance (flips share centroids);
# * raw affinities of different receptors are never compared;
# * return size fixed: 1 primary + <=2 alternates per chemical state.

ALTERNATES_RULE_VERSION = "alternates_rule_v1"
ALTERNATES_DIST_THRESHOLD = 2.5
ALTERNATES_CAP = 2


def _pose_pose_distance(sdf_a, sdf_b):
    """Same-receptor-frame full-graph heavy-atom pose distance.

    Returns None when coordinates are unreadable or the same-state same-frame
    full heavy-atom mapping fails.  Per the frozen evaluation contract
    (R56/E00 EVALUATION_CONTRACT): UNKNOWN is never 'distinct' and never inf -
    callers must refuse to fill a slot on an unknown distance (F07).
    """
    try:
        from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols, mol_from_sdf
        ma, mb = mol_from_sdf(sdf_a or ''), mol_from_sdf(sdf_b or '')
        if ma is None or mb is None:
            return None
        r = receptor_frame_rmsd_mols(ma, mb, allow_mcs=False, require_same_identity=False)
        return float(r.rmsd) if r is not None else None
    except Exception:
        return None


def select_with_alternates(pool_rows, *, disagreement_order=None, ranking='cnn'):
    """Per chemical state: one primary + up to two distinct alternates.

    pool_rows: candidate dicts with candidate_id, cnn, sdf_content,
    gate_passing (bool: identity-certified + PB pass + finite scores).
    disagreement_order: optional list of candidate_ids from the frozen
    challenger rankings (old expert first, affinity second).
    """
    import math as _math
    if ranking == 'affinity':
        elig = [r for r in pool_rows
                if r.get("gate_passing") and r.get("affinity_raw") is not None]
        elig.sort(key=lambda r: (float(r["affinity_raw"]),
                                 str(r.get("candidate_id"))))
    else:
        elig = [r for r in pool_rows if r.get("gate_passing") and r.get("cnn") is not None]
        # ONE key for primary and alternates: production selection_key
        # (-CNN, raw affinity ascending, stable id) - F07 tie-break unification.
        elig.sort(key=lambda r: (-float(r["cnn"]), float(r.get("affinity_raw")
                                                        if r.get("affinity_raw") is not None
                                                        else float("inf")),
                                 str(r.get("candidate_id"))))
    if not elig:
        return {"rule": ALTERNATES_RULE_VERSION, "primary": None, "alternates": [],
                "return_size": 0, "n_eligible": 0,
                "threshold_A": ALTERNATES_DIST_THRESHOLD}
    primary = elig[0]
    picked = []
    picked_ids = {primary["candidate_id"]}

    def distinct(row):
        for other in [primary] + picked:
            d = _pose_pose_distance(row.get("sdf_content"), other.get("sdf_content"))
            # unknown distance is NEVER distinct (R56/E00 contract, F07):
            # an unreadable/failed-mapping candidate cannot fill a slot
            if d is None or d < ALTERNATES_DIST_THRESHOLD:
                return False
        return True

    # disagreement-first
    for cid in (disagreement_order or []):
        if len(picked) >= ALTERNATES_CAP:
            break
        if cid in picked_ids:
            continue
        row = next((r for r in elig if r["candidate_id"] == cid), None)
        if row is not None and distinct(row):
            picked.append(row)
            picked_ids.add(cid)
    # CNN fill
    for row in elig:
        if len(picked) >= ALTERNATES_CAP:
            break
        if row["candidate_id"] in picked_ids:
            continue
        if distinct(row):
            picked.append(row)
            picked_ids.add(row["candidate_id"])
    return {"rule": ALTERNATES_RULE_VERSION, "primary": primary, "alternates": picked,
            "return_size": 1 + len(picked), "n_eligible": len(elig),
            "threshold_A": ALTERNATES_DIST_THRESHOLD}


def decode_production_returns(selection, legal_pool_ids) -> dict:
    """the ONE shared decoder for production ``{primary, alternates}``.

    Validates that return ids are unique, inside the legal pool, at most 3
    total, and that the first return id equals the production primary.
    Unknown schemas raise (never silently decode as an empty set); a valid
    empty selection (``primary=None``) is labeled ``no_legal_primary`` and is
    distinct from decoding failure, so real hits can never be decoded into
    "zero gains"."""
    if selection is None:
        return {"status": "no_selection_call", "primary_id": None, "return_ids": [], "n": 0}
    if not isinstance(selection, dict):
        raise ValueError("selection_schema_unknown:not_a_dict")
    if "primary" not in selection and "alternates" not in selection:
        raise ValueError("selection_schema_unknown:missing_primary_and_alternates")
    primary = selection.get("primary")
    if isinstance(primary, dict):
        primary_id = primary.get("candidate_id")
    else:
        primary_id = primary
    alternates = selection.get("alternates") or []
    ids = []
    if primary_id is not None:
        ids.append(primary_id)
    for a in alternates:
        aid = a.get("candidate_id") if isinstance(a, dict) else a
        if aid is not None:
            ids.append(aid)
    pool = set(legal_pool_ids or [])
    violations = []
    if primary_id is None and ids:
        violations.append("alternates_without_primary")
    if len(ids) != len(set(ids)):
        violations.append("duplicate_ids")
    if pool:
        outside = [i for i in ids if i not in pool]
        if outside:
            violations.append("ids_outside_legal_pool:" + ",".join(str(i) for i in outside[:5]))
    if len(ids) > 3:
        violations.append("more_than_three_returns")
    if primary_id is not None and ids and ids[0] != primary_id:
        violations.append("first_return_is_not_primary")
    if violations:
        raise ValueError("selection_decode_violations:" + ";".join(violations))
    if primary_id is None:
        return {"status": "no_legal_primary", "primary_id": None, "return_ids": [], "n": 0}
    return {"status": "ok", "primary_id": primary_id, "return_ids": list(ids), "n": len(ids)}
