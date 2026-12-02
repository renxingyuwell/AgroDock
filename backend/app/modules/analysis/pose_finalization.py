"""Finalize one authoritative docking pose order for every downstream consumer."""

from __future__ import annotations

from typing import Any, Dict, List

from app.modules.reporting.structure_bundle import pose_coordinate_digest


def _summary(pose: Any) -> Dict[str, Any]:
    if isinstance(pose, dict):
        current = pose.get("interaction_summary")
        if not isinstance(current, dict):
            current = {}
            pose["interaction_summary"] = current
        return current
    current = getattr(pose, "interaction_summary", None)
    if not isinstance(current, dict):
        current = {}
        setattr(pose, "interaction_summary", current)
    return current


def _mode(pose: Any) -> Any:
    return pose.get("mode") if isinstance(pose, dict) else getattr(pose, "mode", None)


def _set_mode(pose: Any, value: int) -> None:
    if isinstance(pose, dict):
        pose["mode"] = value
    else:
        setattr(pose, "mode", value)


def finalize_pose_identity(result: Any) -> Dict[str, Any]:
    """Renumber and synchronize the already sorted result in-place.

    No scoring or re-ranking happens here.  The function only makes the order
    chosen by the scientific protocol authoritative for the API, display cache,
    reports and exports.
    """
    poses: List[Any] = (
        list(result.get("poses") or [])
        if isinstance(result, dict)
        else list(getattr(result, "poses", None) or [])
    )
    existing_display = (
        result.get("display_poses")
        if isinstance(result, dict)
        else getattr(result, "display_poses", None)
    )
    display_count = len(existing_display) if existing_display else 0

    for final_rank, pose in enumerate(poses, start=1):
        summary = _summary(pose)
        original_mode = _mode(pose)
        summary.setdefault("pre_final_rank_mode", original_mode)
        summary["final_rank"] = final_rank
        current_digest = pose_coordinate_digest(pose)
        from app.modules.analysis.physical_validation import validation_blockers
        still_valid = summary.get("pose_sha256") == current_digest and not validation_blockers(pose)
        summary["pose_sha256"] = current_digest
        # Preserve an existing structure-bound decision during read/export.
        summary["is_recommended"] = bool(still_valid and summary.get("research_decision_id") and summary.get("is_recommended"))
        summary["is_primary_candidate"] = final_rank == 1
        if final_rank != 1:
            summary.pop("recommended_reason", None)
        _set_mode(pose, final_rank)

    synchronized_display = poses[:display_count] if display_count else None
    if isinstance(result, dict):
        result["poses"] = poses
        result["display_poses"] = synchronized_display
    else:
        result.poses = poses
        result.display_poses = synchronized_display

    return {
        "available": bool(poses),
        "top1_final_rank": 1 if poses else None,
        "top1_pose_sha256": pose_coordinate_digest(poses[0]) if poses else None,
        "top1_pre_final_rank_mode": _summary(poses[0]).get("pre_final_rank_mode") if poses else None,
        "display_poses_synchronized": existing_display is not None,
        "display_pose_count": len(synchronized_display or []),
    }
def format_pose_table(poses):
    """Presentation-only table: preserve zero and explicitly mark unavailable values."""
    import math
    def number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return "      N/A"
        return f"{value:9.3f}"
    lines = ["Aggregated candidate presentation (not raw engine output)",
             "mode | scoring value | source-run RMSD lower | source-run RMSD upper",
             "N/A = not reported; RMSD columns are not recalculated against aggregate Top1"]
    for pose in poses:
        lines.append(f"{pose.mode:>4}    {number(pose.affinity)}  {number(pose.rmsd_lb)}  {number(pose.rmsd_ub)}")
    return "\n".join(lines)

