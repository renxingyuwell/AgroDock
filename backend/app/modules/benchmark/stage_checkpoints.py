"""R5.1 D02: artifact-addressed stage checkpoints for research docking.

Each stage records a key derived from the study identity, protocol and the
stage's input configuration, plus the artifact hashes it produced.  A resume is
allowed only when every stage is ``ok`` and its key matches; a failed or
partially completed attempt is never silently skipped.  Retrying a failed
attempt creates a new attempt directory (the CLI's normal behaviour).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "r51_stage_checkpoints_v1"
STAGES = ("preparation", "search", "scoring", "finalize")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def compute_stage_keys(study: dict, config: Any) -> dict[str, str]:
    base = {"study_id": study["study_id"], "protocol_version": study["protocol_version"]}
    payloads = {
        "preparation": {**base, "stage": "preparation",
                        "receptor_sha256": study["input_receptor_sha256"],
                        "ligand": study.get("replay")},
        "search": {**base, "stage": "search",
                   "search": {"exhaustiveness": getattr(config, "exhaustiveness", None),
                              "num_modes": getattr(config, "num_modes", None),
                              "num_conformers": getattr(config, "num_conformers", None),
                              "num_replicates": getattr(config, "num_replicates", None),
                              "seed": getattr(config, "seed", None)}},
        "scoring": {**base, "stage": "scoring",
                    "scoring_function": getattr(config, "scoring_function", None),
                    "selector_id": getattr(config, "selector_id", None)},
        "finalize": {**base, "stage": "finalize",
                     "selector_id": getattr(config, "selector_id", None)},
    }
    return {stage: _digest(payload) for stage, payload in payloads.items()}


def checkpoint_path(root: Path, stage: str) -> Path:
    return Path(root) / "checkpoints" / f"{stage}.json"


def write_stage(root: Path, stage: str, key: str, status: str, attempt_id: str,
                artifacts: dict | None = None, detail: dict | None = None) -> Path:
    if stage not in STAGES:
        raise ValueError(f"unknown_stage:{stage}")
    if status not in {"ok", "failed"}:
        raise ValueError(f"unknown_stage_status:{status}")
    path = checkpoint_path(root, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "stage": stage, "key": key, "status": status,
           "attempt_id": attempt_id, "artifacts": artifacts or {},
           "detail": detail or {},
           "updated_at": datetime.now(timezone.utc).isoformat()}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    tmp.replace(path)
    return path


def read_stage(root: Path, stage: str) -> dict | None:
    path = checkpoint_path(root, stage)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def stage_complete(root: Path, stage: str, key: str) -> bool:
    doc = read_stage(root, stage)
    return bool(doc and doc.get("status") == "ok" and doc.get("key") == key)


def verify_stage_artifacts(root: Path, stage: str) -> bool:
    """N01/S03: re-verify every recorded artifact's existence and hash on read.

    A stage checkpoint only counts as complete when its recorded artifacts are
    still byte-identical; missing or modified files invalidate the stage.
    """
    doc = read_stage(root, stage)
    if not doc:
        return False
    root = Path(root)
    for name, digest in (doc.get("artifacts") or {}).items():
        if not digest:
            continue
        path = Path(name)
        if not path.is_absolute():
            path = root / name
        try:
            if not path.is_file() or _file_sha(path) != digest:
                return False
        except OSError:
            return False
    return True


def all_complete(root: Path, keys: dict[str, str]) -> bool:
    if not (Path(root) / "result.json").is_file():
        return False
    return all(stage_complete(root, stage, keys[stage]) and verify_stage_artifacts(root, stage)
               for stage in STAGES)


def artifact_hashes(root: Path, names: list[str]) -> dict[str, str | None]:
    root = Path(root)
    return {name: _file_sha(root / name) for name in names}


def load_completed_result(root: Path):
    """Load a completed attempt's result.json into a DockingResult."""
    from app.services.docking_service import DockingPose, DockingResult
    raw = json.loads((Path(root) / "result.json").read_text())
    pose_fields = DockingPose.__dataclass_fields__
    result_fields = DockingResult.__dataclass_fields__

    def poses(items):
        return [DockingPose(**{k: v for k, v in item.items() if k in pose_fields})
                for item in (items or []) if isinstance(item, dict)]

    kwargs = {k: v for k, v in raw.items() if k in result_fields}
    kwargs["poses"] = poses(raw.get("poses"))
    kwargs["display_poses"] = poses(raw.get("display_poses"))
    return DockingResult(**kwargs)
