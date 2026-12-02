# -*- coding: utf-8 -*-
"""Production ensemble selector: the frozen WP8 deployment pipeline.

Semantics correspond directly to the formal calibration pipeline
(calibration report ``wp8-reranker-report-v5.json`` records the measured
performance and the defect corrected to obtain it: 0.556 -> 0.722 top-1 joint):

  * physical filter: PoseBusters 0.3.1 redock rules applied with the pose as
    its own reference.  The molecule-identity rules become trivial while every
    receptor-contact, internal-geometry and energy rule stays active, and no
    experimental reference is ever read - so the same code runs in production.
  * consensus features: within a candidate pool, pairwise receptor-frame
    symmetry-aware heavy-atom RMSD (crystal frame, never ligand-superposed).
      cluster_size           - neighbours within 2.0 A, any source
      cross_source_neighbors - neighbours within 2.0 A from a *different* engine
      fractions              - divided by (n - 1), the pool minus self
  * ranking: descending (cross_source_fraction, cluster_fraction,
    score_percentile), deterministic, no training and no reference.

Frozen constants: CLUSTER_THRESHOLD 2.0 A, CENTROID_PREFILTER 8.0 A.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Optional, Sequence

CLUSTER_THRESHOLD_ANGSTROM = 2.0
CENTROID_PREFILTER_ANGSTROM = 8.0
# Engines whose raw score is a "lower is better" energy/affinity.
HIGHER_IS_BETTER_SOURCES = {"diffdock"}


def percentile(values: Sequence[float], value: float) -> float:
    """Mid-rank percentile; matches the frozen feature construction exactly."""
    if len(values) <= 1:
        return 0.5
    below = sum(1 for v in values if v < value)
    equal = sum(1 for v in values if v == value)
    return (below + 0.5 * equal) / len(values)


def normalize_source_scores(source: str, raw_scores: Sequence[Optional[float]]) -> list[Optional[float]]:
    """Per-engine score percentiles where higher is always better."""
    valid = [s for s in raw_scores if s is not None]
    if not valid:
        return [None] * len(raw_scores)
    flip = source not in HIGHER_IS_BETTER_SOURCES
    reference = [-s for s in valid] if flip else list(valid)
    return [percentile(reference, -s if flip else s) if s is not None else None
            for s in raw_scores]


def candidate_id_for(row: dict) -> str:
    """Canonical full-length id for a raw candidate row.

    Derived from (source, rank, molblock) so the same pose gets the same id in
    every report and the id never depends on pool ordering.
    """
    return hashlib.sha256(
        f"{row.get('source')}|{row.get('rank')}|{row.get('molblock') or ''}".encode()
    ).hexdigest()


def _centroid(mol) -> tuple[float, float, float]:
    conf = mol.GetConformer()
    points = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    n = len(points)
    return (sum(p.x for p in points) / n, sum(p.y for p in points) / n,
            sum(p.z for p in points) / n)


def annotate_consensus(candidates: Sequence[dict]) -> list[dict]:
    """Attach the frozen within-pool consensus features to every candidate.

    ``candidates`` must be one case's pool (a single ligand chemistry).  Each
    row needs ``molblock`` and ``source``; ``score_percentile`` is honoured when
    supplied, otherwise it is derived from ``raw_score`` per engine.
    """
    from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols

    rows = [dict(candidate) for candidate in candidates]
    n = len(rows)
    if n == 0:
        return rows
    # A caller may omit ids; the decision contract needs one full-length stable
    # id per row, so derive the canonical content-addressed id rather than
    # inventing a positional label that would change with pool order.
    for row in rows:
        if not row.get("candidate_id"):
            row["candidate_id"] = candidate_id_for(row)
    mols = [mol_from_sdf(row.get("molblock") or "") for row in rows]
    centroids = [_centroid(mol) if mol is not None else None for mol in mols]

    percentiles: list[Optional[float]] = [None] * n
    by_source: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_source.setdefault(row.get("source", "?"), []).append(index)
    for source, indices in by_source.items():
        raw = [rows[i].get("raw_score") for i in indices]
        derived = normalize_source_scores(source, raw)
        for position, i in enumerate(indices):
            supplied = rows[i].get("score_percentile")
            percentiles[i] = supplied if supplied is not None else derived[position]

    for index in range(n):
        cluster_size, neighbors = 0, 0
        cross_distances: list[float] = []
        min_cross: Optional[float] = None
        neighbor_sources: set = set()
        for other in range(n):
            if other == index or mols[index] is None or mols[other] is None:
                continue
            if math.dist(centroids[index], centroids[other]) > CENTROID_PREFILTER_ANGSTROM:
                continue
            metric = receptor_frame_rmsd_mols(mols[index], mols[other], require_same_identity=True)
            if metric is None or metric.rmsd >= CLUSTER_THRESHOLD_ANGSTROM:
                continue
            cluster_size += 1
            if rows[other].get("source") != rows[index].get("source"):
                neighbors += 1
                neighbor_sources.add(rows[other].get("source"))
                cross_distances.append(metric.rmsd)
                min_cross = metric.rmsd if min_cross is None else min(min_cross, metric.rmsd)
        row = rows[index]
        row["cluster_size"] = cluster_size
        row["cross_source_neighbors"] = neighbors
        # How many DISTINCT engines place a candidate here.  Agreement from two
        # independent search methods is stronger evidence than several poses
        # from one method, which ``cross_source_neighbors`` conflates.
        row["cross_source_diversity"] = len(neighbor_sources)
        row["cross_source_fraction"] = neighbors / max(n - 1, 1)
        row["cluster_fraction"] = cluster_size / max(n - 1, 1)
        row["mean_cross_source_rmsd"] = (float(sum(cross_distances) / len(cross_distances))
                                          if cross_distances else None)
        row["min_cross_source_rmsd"] = min_cross
        row["score_percentile"] = percentiles[index]
        row["intra_rank_score"] = (
            sum(1 for peer in rows
                if (peer.get("score_percentile") or -1) > (percentiles[index] or -1))
            / max(n - 1, 1))
    return rows


def consensus_key(row: dict) -> tuple[float, float, float]:
    """The frozen deterministic ranking key (higher is better)."""
    return (row.get("cross_source_fraction") or 0.0,
            row.get("cluster_fraction") or 0.0,
            row.get("score_percentile") if row.get("score_percentile") is not None else -1.0)


def rank_candidates(candidates: Sequence[dict]) -> list[dict]:
    """Deterministic descending sort by the frozen consensus key.

    Ties keep input order (Python's sort is stable), so an identical pool
    always yields the identical recommendation.
    """
    return sorted(candidates, key=consensus_key, reverse=True)


def physical_filter_reference_free(annotated: Sequence[dict], receptor_path: str) -> dict[str, Any]:
    """Split annotated candidates into survivors and rejections.

    Runs the PoseBusters redock rules with the pose as its own reference and
    records every failed rule, so a rejection is always attributable.
    """
    from app.modules.analysis.posebusters_validation import validate_pose_with_posebusters

    survivors, rejected = [], []
    for index, candidate in enumerate(annotated):
        molblock = candidate.get("molblock") or ""
        record = validate_pose_with_posebusters(molblock, molblock, receptor_path)
        if record.get("physical_valid") is True:
            survivors.append(dict(candidate))
        else:
            rejected.append({
                "candidate_id": candidate.get("candidate_id", f"candidate_{index:04d}"),
                "source": candidate.get("source"),
                "reason": "physical_invalid" if record.get("available") else "physical_unknown",
                "failed_rules": record.get("failed_rules") or [],
                "error": record.get("error"),
            })
    return {"survivors": survivors, "rejected": rejected}


def select_ensemble_decision(
    candidates: Sequence[dict],
    receptor_path: str,
    *,
    physical_valid: Optional[Sequence[bool]] = None,
    max_alternatives: int = 3,
) -> dict[str, Any]:
    """Filter -> consensus -> rank -> decision payload.

    The consensus features are computed over the *whole* pool and the physical
    verdict only selects which candidates may be recommended.  That is the
    validated order of operations (``annotate`` then ``physical_prod`` mask in
    run-wp8-formal-calibration-v6.py): agreement with a physically impossible
    pose still carries placement information, so discarding those poses before
    clustering would change the frozen numbers.

    The recommendation is the frozen rule: the highest consensus key among
    physically valid candidates.  Nothing else may suppress it, or the deployed
    top-1 would no longer be the validated 0.722 - support diagnostics are
    reported as warnings instead.  ``indeterminate`` is reserved for the frozen
    physical-zero-survivor case (the measured 0.056 abstention rate).

    ``physical_valid`` lets a caller replay a frozen verdict list (benchmarks);
    production callers leave it None so the reference-free filter runs.
    """
    if not candidates:
        return {
            "state": "indeterminate",
            "primary_candidate_id": None,
            "recommended_candidate_ids": [],
            "competing_candidate_ids": [],
            "warnings": [],
            "blockers": ["no_candidates"],
            "physical_filter": {"input": 0, "survivors": 0, "rejected": []},
            "ranked": [],
            "is_calibrated_probability": False,
            "selection_rule": "wp8_reference_free_physical_filter_then_cross_source_consensus",
        }
    annotated = annotate_consensus(candidates)
    if physical_valid is None:
        filtered = physical_filter_reference_free(annotated, receptor_path)
    else:
        if len(physical_valid) != len(annotated):
            raise ValueError("physical_valid_length_mismatch")
        filtered = {
            "survivors": [row for row, ok in zip(annotated, physical_valid) if ok is True],
            "rejected": [{"candidate_id": row.get("candidate_id"), "source": row.get("source"),
                          "reason": "physical_invalid"}
                         for row, ok in zip(annotated, physical_valid) if ok is not True],
        }
    ranked = rank_candidates(filtered["survivors"])

    warnings: set[str] = set()
    sources_present = {row.get("source") for row in candidates}
    if len(sources_present) < 2:
        warnings.add("single_engine_only")

    if not ranked:
        state, recommended, competing = "indeterminate", [], []
        blockers = {"no_physically_valid_candidate"}
    else:
        top = ranked[0]
        recommended = [top["candidate_id"]]
        if (top.get("cross_source_neighbors") or 0) < 1:
            warnings.add("no_cross_engine_support_for_recommendation")
        # Alternatives are survivors occupying a genuinely different placement
        # (beyond the frozen 2.0 A cluster threshold from the recommendation),
        # measured with the same receptor-frame metric.
        competing = _distinct_alternatives(ranked, max_alternatives)
        state = "competing_hypotheses" if competing else "recommended_hypothesis"
        blockers = set()
    return {
        "state": state,
        "primary_candidate_id": recommended[0] if recommended else None,
        "recommended_candidate_ids": recommended,
        "competing_candidate_ids": competing,
        "warnings": sorted(warnings),
        "blockers": sorted(blockers),
        "physical_filter": {
            "input": len(candidates),
            "survivors": len(ranked),
            "rejected": filtered["rejected"],
        },
        "ranked": [
            {"candidate_id": row.get("candidate_id"), "source": row.get("source"),
             "raw_score": row.get("raw_score"),
             "score_percentile": (round(row["score_percentile"], 6)
                                   if row.get("score_percentile") is not None else None),
             "cluster_size": row.get("cluster_size"),
             "cross_source_neighbors": row.get("cross_source_neighbors"),
             "cluster_fraction": row.get("cluster_fraction"),
             "cross_source_fraction": row.get("cross_source_fraction"),
             "min_cross_source_rmsd": (round(row["min_cross_source_rmsd"], 3)
                                        if row.get("min_cross_source_rmsd") is not None else None)}
            for row in ranked
        ],
        "counts": {"candidates": len(candidates),
                   "sources": sorted({str(source) for source in sources_present})},
        "is_calibrated_probability": False,
        "selection_rule": "wp8_reference_free_physical_filter_then_cross_source_consensus",
    }


def _distinct_alternatives(ranked: Sequence[dict], max_alternatives: int) -> list[str]:
    """Survivors >2.0 A (receptor frame) from the recommendation, best key first."""
    from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols

    if len(ranked) < 2 or max_alternatives <= 0:
        return []
    top_mol = mol_from_sdf(ranked[0].get("molblock") or "")
    if top_mol is None:
        return []
    alternatives = []
    for row in ranked[1:]:
        if len(alternatives) >= max_alternatives:
            break
        other = mol_from_sdf(row.get("molblock") or "")
        if other is None:
            continue
        metric = receptor_frame_rmsd_mols(top_mol, other, require_same_identity=True)
        if metric is None or metric.rmsd >= CLUSTER_THRESHOLD_ANGSTROM:
            alternatives.append(row["candidate_id"])
    return alternatives


# ---------------------------------------------------------------------------
# Ranking rules beyond the frozen WP8 key.
#
# The frozen key was validated on 18 internal development cases.  On the
# external PoseBusters Benchmark its first component loses resolution: with a
# 50-candidate pool, `cross_source_fraction` divides a neighbour count by 49, so
# a genuine two-engine agreement scores 0.02 - numerically indistinguishable
# from the noise floor, and the ordering falls through to `cluster_fraction`,
# which rewards any group of mutually close poses regardless of whether that
# group is native-like.
#
# `cross_count_then_score` keeps the same consensus idea (agreement between
# independent engines is evidence) but compares integer neighbour counts, then
# the within-engine score percentile.  It is an available rule rather than a
# replacement: `rank_candidates` above stays frozen so the WP8 parity check
# keeps reproducing the validated study, and the external-benchmark analysis
# selects among rules on a held-out split.
# ---------------------------------------------------------------------------

DIVERSITY_RULES = ("cross_source_diversity_then_score", "diversity_then_count_then_score")


def rank_candidates_by_rule(candidates: Sequence[dict], rule: str) -> list[dict]:
    """Rank candidates by a named rule.

    ``consensus`` is the frozen WP8 key (identical to ``rank_candidates``);
    ``cross_count_then_score`` and the other variants exist so a rule can be
    chosen on held-out data instead of being assumed.
    """
    if rule == "consensus":
        return rank_candidates(candidates)
    if rule == "cross_count_then_score":
        return sorted(candidates, key=lambda r: (r.get("cross_source_neighbors") or 0,
                                                 r.get("score_percentile")
                                                 if r.get("score_percentile") is not None else -1.0),
                      reverse=True)
    if rule == "cluster_count_then_score":
        return sorted(candidates, key=lambda r: (r.get("cluster_size") or 0,
                                                 r.get("score_percentile")
                                                 if r.get("score_percentile") is not None else -1.0),
                      reverse=True)
    if rule == "native_score":
        return sorted(candidates, key=lambda r: (r.get("score_percentile")
                                                 if r.get("score_percentile") is not None else -1.0,),
                      reverse=True)
    if rule == "cross_source_diversity_then_score":
        return sorted(candidates, key=lambda r: (r.get("cross_source_diversity") or 0,
                                                 r.get("score_percentile")
                                                 if r.get("score_percentile") is not None else -1.0),
                      reverse=True)
    if rule == "diversity_then_count_then_score":
        return sorted(candidates, key=lambda r: (r.get("cross_source_diversity") or 0,
                                                 r.get("cross_source_neighbors") or 0,
                                                 r.get("score_percentile")
                                                 if r.get("score_percentile") is not None else -1.0),
                      reverse=True)
    raise ValueError("unknown_ranking_rule:" + rule)


AVAILABLE_RANKING_RULES = ("consensus", "cross_count_then_score",
                           "cluster_count_then_score", "native_score")
