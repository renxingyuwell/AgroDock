"""Reference-free pose diversity diagnostics for joint-prediction candidates."""
from __future__ import annotations

from pathlib import Path

from app.modules.analysis.pose_metrics import receptor_frame_rmsd_sdf


def summarize_joint_sampling(candidates, *, cluster_threshold=2.0, invocation_count=1):
    if not candidates:
        return {"schema_version": "1.0", "status": "unavailable", "candidate_count": 0,
                "invocation_count": invocation_count, "independent_replicate_count": invocation_count,
                "reason": "no_candidates"}
    if not isinstance(invocation_count, int) or invocation_count < 1:
        raise ValueError("positive_joint_sampling_invocation_count_required")
    if not isinstance(cluster_threshold, (int, float)) or cluster_threshold <= 0:
        raise ValueError("positive_joint_sampling_cluster_threshold_required")
    contents = []
    for candidate in candidates:
        path = candidate.get("sdf_path")
        if not path or not Path(path).is_file():
            raise ValueError("joint_sampling_candidate_sdf_unavailable")
        contents.append(Path(path).read_text())
    parent = list(range(len(candidates)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[second] = first

    pairwise = []
    for first in range(len(candidates)):
        for second in range(first + 1, len(candidates)):
            metric = receptor_frame_rmsd_sdf(contents[first], contents[second], allow_mcs=False)
            if metric is None:
                raise ValueError("joint_sampling_complete_chemical_graph_mapping_required")
            pairwise.append({"first_model": candidates[first]["model"],
                             "second_model": candidates[second]["model"],
                             "rmsd_angstrom": metric.rmsd})
            if metric.rmsd < cluster_threshold:
                union(first, second)
    clusters = {}
    for index, candidate in enumerate(candidates):
        clusters.setdefault(find(index), []).append(candidate["model"])
    ordered = sorted((sorted(models) for models in clusters.values()), key=lambda x: x[0])
    return {"schema_version": "1.0", "status": "completed",
            "candidate_count": len(candidates), "invocation_count": invocation_count,
            "independent_replicate_count": invocation_count,
            "within_invocation_samples_are_independent": False,
            "cluster_threshold_angstrom": float(cluster_threshold),
            "distinct_pose_cluster_count": len(ordered), "clusters": ordered,
            "pairwise_rmsd": pairwise,
            "maximum_pairwise_rmsd_angstrom": max((row["rmsd_angstrom"] for row in pairwise), default=0.0),
            "interpretation": "Candidate diversity in the shared receptor frame; samples from one invocation are correlated candidates and do not increase independent replicate count."}
