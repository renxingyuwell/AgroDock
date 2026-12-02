"""State-conditional evidence for docking ensembles.

An initial conformer or scoring function is a condition, not a replicate.
Repeated poses from one run contribute only once. Actual seeds, when recorded,
identify independent repeats; legacy records retain their declared replicate IDs.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=8192)
def _canonical(smiles: str, sdf: str) -> str:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else Chem.MolFromMolBlock(sdf, removeHs=True)
    if mol is None:
        return ""
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def state_key(pose: Any) -> str:
    sm = pose.interaction_summary or {}
    state = sm.get("ligand_microstate") or {}
    try:
        identity = _canonical(state.get("smiles") or "", pose.sdf_content or "")
    except Exception:
        identity = ""
    # Unknown chemistry is isolated by run rather than asserted to be one state.
    return json.dumps([identity or f"unknown-run-{pose.run_id}",
                       state.get("microstate_index"), state.get("formal_charge")],
                      ensure_ascii=False, separators=(",", ":"))


def score_condition(pose: Any) -> tuple:
    sm = pose.interaction_summary or {}
    return (state_key(pose), str(sm.get("engine") or "unknown"),
            str(sm.get("execution_engine") or "unknown"),
            str(sm.get("receptor_state_id") or "shared_receptor") + ':' +
            str(sm.get("receptor_sampling_context") or "rigid"))


def sampling_condition(pose: Any) -> tuple:
    return score_condition(pose) + (str(pose.conformer_id or (pose.interaction_summary or {}).get("conformer") or 1),)


def stable_pose_key(pose: Any) -> tuple:
    digest = hashlib.sha256(((pose.sdf_content or "") + (pose.pdbqt_content or "")).encode()).hexdigest()
    return (sampling_condition(pose), str(pose.run_id), int(pose.mode or 10**6), digest)


def record_from_pose(pose: Any) -> dict:
    sm = pose.interaction_summary or {}
    state = sm.get("ligand_microstate") or {}
    return {
        "condition": list(sampling_condition(pose)), "run_id": pose.run_id,
        "replicate_id": pose.replicate_id, "seed": sm.get("seed"),
        "microstate_id": state.get("microstate_index"),
        "protomer_id": state.get("protomer_index"), "status": "completed",
    }


def _repeat(record: dict):
    seed = record.get("seed")
    try:
        if seed is not None and int(seed) > 0:
            return ("seed", int(seed))
    except (TypeError, ValueError, OverflowError):
        pass
    rep = record.get("replicate_id")
    return ("replicate", str(rep)) if rep is not None else None


def sampling_unit(pose: Any) -> tuple:
    record = record_from_pose(pose)
    return sampling_condition(pose) + (_repeat(record) or ("unverified_run", str(pose.run_id)),)


class EnsembleEvidence:
    def __init__(self, poses: list, requested_replicates: int, run_records: list | None = None):
        self.requested = max(1, int(requested_replicates))
        self.records = list(run_records) if run_records is not None else []
        recorded = {r.get("run_id") for r in self.records}
        for p in poses:
            if run_records is None or p.run_id not in recorded:
                self.records.append(record_from_pose(p))
                recorded.add(p.run_id)
        self.conditions = defaultdict(list)
        for r in self.records:
            self.conditions[tuple(r["condition"])].append(r)
        states = [(p.interaction_summary or {}).get("ligand_microstate") or {} for p in poses]
        self.expected_states = max([int(s.get("retained_microstate_count") or 1) for s in states] +
                                   [len({c[0] for c in self.conditions})])
        self.expected_protomers = max([int(s.get("retained_protomer_count") or 1) for s in states] +
            [len({r.get("protomer_id") for r in self.records if r.get("protomer_id") is not None}), 1])

    def summarize(self, members: list, representative: Any) -> dict:
        supported = defaultdict(set)
        from app.modules.analysis.pose_selection import pose_validity_blockers
        for p in members:
            if pose_validity_blockers(p):
                continue
            r = record_from_pose(p)
            token = _repeat(r)
            if token is not None:
                supported[tuple(r["condition"])].add(token)
        rows = []
        for condition, records in sorted(self.conditions.items()):
            completed = {_repeat(r) for r in records if r.get("status") in {"completed", "completed_no_pose"}}
            completed.discard(None)
            support = supported[condition] & completed
            planned = max(self.requested, len({_repeat(r) for r in records if _repeat(r) is not None}))
            rows.append({
                "condition": list(condition), "state_key": condition[0],
                "microstate_id": records[0].get("microstate_id"),
                "protomer_id": records[0].get("protomer_id"),
                "requested_replicates": planned, "completed_replicate_count": len(completed),
                "supporting_replicate_count": len(support),
                "support_fraction": len(support) / planned,
                "completed_replicate_tokens": sorted(completed),
                "supporting_replicate_tokens": sorted(support),
                "independence_basis": "actual_seed" if completed and all(t[0] == "seed" for t in completed) else "declared_replicate_id",
            })
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["state_key"]].append(row)
        robust_states = {key for key, group in grouped.items() if all(
            r["completed_replicate_count"] >= 3 and r["support_fraction"] >= 2 / 3 for r in group
        )}
        robust_protomers = {r["protomer_id"] for r in rows if r["state_key"] in robust_states and r["protomer_id"] is not None}
        selected = grouped.get(state_key(representative), [])
        return {
            "schema_version": "1.0", "scope": "microstate_scorer_receptor_initial_conformer",
            "selected_state_key": state_key(representative), "conditions": rows,
            "completed_replicate_count": min((r["completed_replicate_count"] for r in selected), default=0),
            "supporting_replicate_count": min((r["supporting_replicate_count"] for r in selected), default=0),
            "sampling_convergence": min((r["support_fraction"] for r in selected), default=0.0),
            "robust_microstate_coverage": len(robust_states) / self.expected_states if self.expected_states else 0.0,
            "robust_protomer_coverage": len(robust_protomers) / self.expected_protomers,
            "is_population_estimate": False,
        }
