"""Deterministic final ordering shared by the API and scientific callers.

Diagnostic composite scores are intentionally excluded. The existing protocol
evidence remains explicit; this module does not assign calibrated probabilities.
"""

from __future__ import annotations

import math
from typing import Any


def _get(pose: Any, key: str, default=None):
    return pose.get(key, default) if isinstance(pose, dict) else getattr(pose, key, default)


def _number(value: Any, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError, OverflowError):
        return default


def pose_validity_blockers(pose: Any) -> list[str]:
    """Consume explicit failures, without treating absent checks as successes."""
    summary = _get(pose, "interaction_summary") or {}
    from app.modules.analysis.physical_validation import validation_blockers
    blockers = validation_blockers(pose, require=False)
    receptor = summary.get("receptor_conformation") or {}
    flex_present = any(line.startswith("BEGIN_RES") for line in (_get(pose, "pdbqt_content") or "").splitlines())
    if (receptor.get("mode") == "flexible" or flex_present) and receptor.get("status") != "ready":
        blockers.append("selected_pose_receptor_reconstruction_failed")
    elif receptor.get("mode") == "flexible" or flex_present:
        from app.modules.preparation.flexible_receptor import resolve_pose_receptor
        try:
            resolve_pose_receptor(pose)
        except (ValueError, OSError, TypeError):
            blockers.append("selected_pose_receptor_reconstruction_failed")
    if (summary.get("chemical_reconstruction") or {}).get("status") == "unavailable":
        blockers.append("selected_pose_chemical_reconstruction_failed")
    if _get(pose, "geometry_valid") is False or summary.get("geometry_valid") is False:
        blockers.append("selected_pose_geometry_invalid")
    if (summary.get("pocket_fit") or {}).get("out_of_pocket") is True:
        blockers.append("selected_pose_outside_requested_pocket")
    if not math.isfinite(_number(_get(pose, "affinity"), math.inf)):
        blockers.append("selected_pose_score_unavailable")
    return blockers


def final_pose_sort_key(pose: Any, mode: str) -> tuple:
    summary = _get(pose, "interaction_summary") or {}
    validity = (bool(pose_validity_blockers(pose)),)
    if mode not in {"precise", "crossval", "consensus", "research"}:
        return validity + (_number(_get(pose, "affinity"), math.inf),)
    crossval = mode == "crossval"
    cv_rank = {"high": 0, "medium": 1, "low": 2, "no_match": 3}
    rmsd = _number(summary.get("crossval_receptor_frame_rmsd_angstrom"), math.inf)
    if rmsd < 0:
        rmsd = math.inf
    return validity + (
        cv_rank.get(summary.get("crossval_consensus_level"), 4) if crossval else 0,
        rmsd if crossval else 0.0,
        -_number(summary.get("sampling_convergence"), 0.0),
        -_number(summary.get("cluster_protomer_coverage"), 0.0),
        -_number(summary.get("cluster_microstate_coverage"), 0.0),
        -_number(summary.get("cluster_run_fraction", summary.get("cluster_fraction")), 0.0),
        _number(summary.get("source_pose_rank"), math.inf),
        _number(summary.get("cluster_id"), math.inf),
    )


def order_final_poses(poses: list, mode: str) -> list:
    """Use raw scores only when the entire comparison shares one score scope."""
    from app.modules.analysis.ensemble_evidence import score_condition, stable_pose_key
    mixed = len({score_condition(p) for p in poses}) > 1
    if mode not in {"precise", "crossval", "consensus", "research"} and mixed:
        return sorted(poses, key=lambda p: (
            bool(pose_validity_blockers(p)),
            _number((p.interaction_summary or {}).get("source_pose_rank", p.mode), math.inf),
            stable_pose_key(p),
        ))
    return sorted(poses, key=lambda p: (final_pose_sort_key(p, mode), stable_pose_key(p)))
