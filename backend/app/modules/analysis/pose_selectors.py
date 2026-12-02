"""Versioned pose selectors shared by experiments, API, CLI and benchmarks.

`r4_cnn_v1` reproduces the R4 fixed-pool selection contract exactly:
among candidates eligible by frozen identity+PB gates with finite affinity and
finite CNNscore, pick the maximum CNNscore; ties break to lower affinity, then
to the lexicographically smallest candidate_id.

Reference coordinates, RMSD/joint labels, cluster support and convergence
statistics are deliberately not inputs. Missing or nonfinite evidence makes a
candidate ineligible; it never silently falls back to another ranking.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

SELECTOR_ID = "r4_cnn_v1"
SELECTOR_VERSION = "1.1"
VINA_SELECTOR_ID = "vina_energy_v1"
VINA_SELECTOR_VERSION = "1.0"


def _field(candidate: Any, key: str, default=None):
    return candidate.get(key, default) if isinstance(candidate, dict) else getattr(candidate, key, default)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def eligibility_blockers(candidate: Any) -> list[str]:
    """Frozen r4_cnn_v1 production eligibility (v1.1, R56/E01 hard gate).

    v1.0 required identity+PB+finite scores.  v1.1 adds the prepared-state
    authority certification as a hard gate (R56 F01): a candidate whose
    ``authority`` certification is not explicitly True can never enter the
    primary, alternates or research recommendations, no matter how high it
    scores.  Ordering (selection_key) is unchanged.  Rows produced before the
    authority chain existed keep their historical semantics outside this
    selector; new jobs must certify.
    """
    blockers: list[str] = []
    if _field(candidate, "authority") is not True:
        blockers.append("authority_not_true")
    if _field(candidate, "identity") is not True:
        blockers.append("identity_not_true")
    if _field(candidate, "pb") is not True:
        blockers.append("pb_not_true")
    if not _finite(_field(candidate, "affinity")):
        blockers.append("affinity_missing_or_nonfinite")
    if not _finite(_field(candidate, "cnn_score")):
        blockers.append("cnn_score_missing_or_nonfinite")
    if _field(candidate, "readable_3d") is False:
        blockers.append("coordinates_unreadable")
    return blockers


def selection_key(candidate: Any) -> tuple:
    """Sort key: higher CNNscore first, then lower affinity, then stable id."""
    return (
        -float(_field(candidate, "cnn_score")),
        float(_field(candidate, "affinity")),
        str(_field(candidate, "candidate_id")),
    )


def select_r4_cnn_v1(candidates: Iterable[Any], require_unique_ids: bool = True) -> dict:
    """Return {'primary': candidate|None, 'stats': {...}} for one comparison scope.

    The caller groups candidates by task scope (e.g. case, receptor state and
    score condition) before calling; this function never compares across scopes.
    Reference labels are never read.
    """
    pool = list(candidates)
    seen: set[str] = set()
    for candidate in pool:
        cid = _field(candidate, "candidate_id")
        if cid is None:
            raise ValueError("candidate_missing_candidate_id")
        if require_unique_ids and cid in seen:
            raise ValueError(f"duplicate_candidate_id:{cid}")
        seen.add(cid)
    eligible = [c for c in pool if not eligibility_blockers(c)]
    stats = {
        "selector_id": SELECTOR_ID,
        "selector_version": SELECTOR_VERSION,
        "n_candidates": len(pool),
        "n_eligible": len(eligible),
        "n_ineligible_identity": sum(1 for c in pool if _field(c, "identity") is not True),
        "n_ineligible_pb": sum(1 for c in pool if _field(c, "pb") is not True),
        "n_ineligible_affinity": sum(1 for c in pool if not _finite(_field(c, "affinity"))),
        "n_ineligible_cnn": sum(1 for c in pool if not _finite(_field(c, "cnn_score"))),
    }
    if not eligible:
        stats["no_selection_reason"] = "no_eligible_candidate"
        return {"primary": None, "stats": stats}
    ordered = sorted(eligible, key=selection_key)
    primary = ordered[0]
    stats["tie_group_size_cnn"] = sum(
        1 for c in eligible if float(_field(c, "cnn_score")) == float(_field(primary, "cnn_score"))
    )
    stats["tie_broken_by"] = (
        "affinity" if stats["tie_group_size_cnn"] > 1
        and sum(1 for c in eligible
                if float(_field(c, "cnn_score")) == float(_field(primary, "cnn_score"))
                and float(_field(c, "affinity")) == float(_field(primary, "affinity"))) < stats["tie_group_size_cnn"]
        else ("candidate_id" if stats["tie_group_size_cnn"] > 1 else "none")
    )
    return {"primary": primary, "stats": stats}


def vina_eligibility_blockers(candidate: Any) -> list[str]:
    """Vina-only selector: same authority/identity/PB gates, no CNN required."""
    blockers: list[str] = []
    authority = _field(candidate, "authority")
    if isinstance(authority, dict):
        authority = authority.get("certified")
    if authority is not True:
        blockers.append("authority_not_true")
    if _field(candidate, "identity") is not True:
        blockers.append("identity_not_true")
    if _field(candidate, "pb") is not True:
        blockers.append("pb_not_true")
    if not _finite(_field(candidate, "affinity")):
        blockers.append("affinity_missing_or_nonfinite")
    if _field(candidate, "readable_3d") is False:
        blockers.append("coordinates_unreadable")
    return blockers


def vina_selection_key(candidate: Any) -> tuple:
    return (float(_field(candidate, "affinity")), str(_field(candidate, "candidate_id")))


def select_vina_energy_v1(candidates: Iterable[Any], require_unique_ids: bool = True) -> dict:
    """Registered macrocycle selector: lowest finite Vina energy, stable id.

    Missing CNN is not a blocker and is never replaced with 0.  Identity,
    authority, PB and readable coordinates remain hard gates.
    """
    pool = list(candidates)
    seen: set[str] = set()
    for candidate in pool:
        cid = _field(candidate, "candidate_id")
        if cid is None:
            raise ValueError("candidate_missing_candidate_id")
        if require_unique_ids and cid in seen:
            raise ValueError(f"duplicate_candidate_id:{cid}")
        seen.add(cid)
    eligible = [c for c in pool if not vina_eligibility_blockers(c)]
    stats = {
        "selector_id": VINA_SELECTOR_ID, "selector_version": VINA_SELECTOR_VERSION,
        "n_candidates": len(pool), "n_eligible": len(eligible),
        "n_ineligible_identity": sum(1 for c in pool if _field(c, "identity") is not True),
        "n_ineligible_pb": sum(1 for c in pool if _field(c, "pb") is not True),
        "n_ineligible_affinity": sum(1 for c in pool if not _finite(_field(c, "affinity"))),
        "cnn_requirement": "not_required",
    }
    if not eligible:
        stats["no_selection_reason"] = "no_eligible_candidate"
        return {"primary": None, "stats": stats}
    ordered = sorted(eligible, key=vina_selection_key)
    return {"primary": ordered[0], "stats": stats}
