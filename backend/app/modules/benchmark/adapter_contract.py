# -*- coding: utf-8 -*-
"""WP3 unified adapter contract for every external candidate generator.

Each generator run must be fully identifiable and reproducible before any of
its candidates may enter a scorable pool.  The contract enforces:

* complete method identity (method, version, code commit, weights with
  SHA256, frozen environment) -- missing or mismatched pieces fail closed;
* structured run statuses (timeout / OOM / missing weights / weight hash
  mismatch / preparation failure / no pose / bad output / partial output)
  so failures stay visible in the denominator;
* candidate chemical-identity filtering, so poses that no longer match the
  input ligand state never reach a scoring pool;
* audit fields for the full command, seed, resource caps and actual engine
  identity.  A forced engine may never silently switch.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

ADAPTER_CONTRACT_VERSION = "1.0"

RUN_STATUSES = {
    "executed",
    "timeout",
    "oom",
    "missing_weights",
    "weight_hash_mismatch",
    "preparation_failure",
    "no_pose",
    "bad_output",
    "partial_output",
}

OOM_MARKERS = (
    "out of memory",
    "cuda oom",
    "cannot allocate memory",
    "memoryerror",
)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class WeightSpec:
    name: str
    sha256: str


@dataclass
class AdapterIdentity:
    """Full identity of one generator installation."""

    method: str
    version: str
    code_commit: str
    engine: str
    scoring_function: str
    weights: tuple[WeightSpec, ...] = field(default_factory=tuple)
    environment_freeze_sha256: Optional[str] = None
    runner_sha256: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter_contract_version": ADAPTER_CONTRACT_VERSION,
            "method": self.method, "version": self.version,
            "code_commit": self.code_commit, "engine": self.engine,
            "scoring_function": self.scoring_function,
            "weights": [{"name": w.name, "sha256": w.sha256} for w in self.weights],
            "environment_freeze_sha256": self.environment_freeze_sha256,
            "runner_sha256": self.runner_sha256,
        }


def validate_adapter_identity(identity: AdapterIdentity) -> None:
    """Fail closed unless every identity component is present."""
    for name, value in (("method", identity.method), ("version", identity.version),
                        ("code_commit", identity.code_commit), ("engine", identity.engine),
                        ("scoring_function", identity.scoring_function)):
        if not value or not str(value).strip():
            raise ValueError("adapter_identity_incomplete:" + name)
    if not identity.weights:
        raise ValueError("adapter_identity_weights_required")
    for weight in identity.weights:
        if not weight.name or not weight.sha256 or len(weight.sha256) != 64:
            raise ValueError("adapter_identity_weight_spec_invalid:" + str(weight.name))
    if identity.environment_freeze_sha256 is None or len(identity.environment_freeze_sha256) != 64:
        raise ValueError("adapter_identity_environment_freeze_required")


def verify_weights(identity: AdapterIdentity, resolved_paths: dict[str, str]) -> dict[str, Any]:
    """Verify every declared weight file exists with the declared hash."""
    missing, mismatched, verified = [], [], []
    for weight in identity.weights:
        path = resolved_paths.get(weight.name)
        if path is None:
            missing.append(weight.name)
            continue
        try:
            actual = file_sha256(path)
        except OSError:
            missing.append(weight.name)
            continue
        if actual != weight.sha256:
            mismatched.append({"name": weight.name, "expected": weight.sha256, "actual": actual})
        else:
            verified.append(weight.name)
    if missing:
        raise ValueError("adapter_weights_missing:" + ",".join(sorted(missing)))
    if mismatched:
        raise ValueError("adapter_weight_hash_mismatch:" + hashlib.sha256(
            json_dumps(mismatched).encode()).hexdigest()[:16])
    return {"verified": sorted(verified), "count": len(verified)}


def classify_subprocess_failure(returncode: Optional[int], stderr: str, *,
                                timed_out: bool) -> str:
    """Map an external-runner outcome onto the structured status taxonomy."""
    if timed_out:
        return "timeout"
    lowered = (stderr or "").lower()
    if any(marker in lowered for marker in OOM_MARKERS):
        return "oom"
    if returncode in (-9, 137):
        return "oom"  # SIGKILL is the kernel OOM-killer signature unless proven otherwise
    if returncode not in (0, None):
        return "bad_output"
    return "bad_output"


def filter_candidates_by_identity(
    candidates: Sequence[tuple[str, str]],
    reference_molblock: str,
) -> dict[str, Any]:
    """Split parsed poses into a scorable pool and identity rejections.

    ``candidates`` is a sequence of ``(candidate_id, sdf_molblock)``.  Every
    candidate whose heavy-atom chemical identity differs from the reference
    state is rejected from scoring; it is recorded, never silently dropped.
    """
    from rdkit import Chem
    from app.modules.analysis.pose_metrics import mol_from_sdf
    from app.modules.preparation.ligand_reconstruction import chemical_identity

    reference = mol_from_sdf(reference_molblock)
    if reference is None:
        raise ValueError("reference_molblock_unparseable")
    expected_identity = chemical_identity(reference)
    scorable, rejected = [], []
    for candidate_id, molblock in candidates:
        pose = mol_from_sdf(molblock)
        if pose is None:
            rejected.append({"candidate_id": candidate_id,
                             "reason": "unparseable_pose_molblock"})
            continue
        if chemical_identity(pose) != expected_identity:
            rejected.append({"candidate_id": candidate_id,
                             "reason": "chemical_identity_mismatch"})
            continue
        scorable.append(candidate_id)
    return {"scorable": scorable, "rejected": rejected,
            "expected_identity": expected_identity}


def build_run_record(
    identity: AdapterIdentity,
    *,
    status: str,
    command: list[str],
    seed: int,
    timeout_seconds: int,
    input_hashes: dict[str, str],
    resource_caps: dict[str, Any],
    candidates: Optional[list[dict[str, Any]]] = None,
    failure_reason: Optional[str] = None,
    wall_seconds: Optional[float] = None,
    forced_engine: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble the auditable record for one generator run."""
    if status not in RUN_STATUSES:
        raise ValueError("adapter_run_status_unknown:" + str(status))
    record: dict[str, Any] = {
        "adapter_contract_version": ADAPTER_CONTRACT_VERSION,
        "identity": identity.as_dict(),
        "status": status,
        "command": command,
        "seed": seed,
        "timeout_seconds": timeout_seconds,
        "input_hashes": input_hashes,
        "resource_caps": resource_caps,
        "forced_engine": forced_engine,
        "engine_switched": (
            forced_engine is not None and forced_engine != identity.engine
        ),
        "wall_seconds": wall_seconds,
    }
    if record["engine_switched"]:
        raise ValueError("forced_engine_may_not_switch:"
                         f"{forced_engine}->{identity.engine}")
    if status == "executed" and not candidates:
        record["status"] = "no_pose"
        record["failure_reason"] = "no_pose_candidates_produced"
        return record
    if candidates is not None:
        record["candidates"] = candidates
    if failure_reason is not None:
        record["failure_reason"] = failure_reason
    return record


def json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
