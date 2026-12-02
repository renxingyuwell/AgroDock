# -*- coding: utf-8 -*-
"""PoseBusters runtime integration for the frozen physical-validity gate.

The pinned PoseBusters version (0.3.1, see posebusters-freeze-v1.json) runs
the full redocking rule set on a candidate pose against the crystal
reference ligand and the receptor structure.

Contract semantics:

* ``physical_valid`` is only ``True`` when every applicable physical rule
  passes and nothing errored; it is ``False`` when at least one physical
  rule fails; it is ``None`` (unknown) when PoseBusters could not run.
* PoseBusters' own ``rmsd_<=2A`` row is *excluded* from the physical
  verdict: benchmark geometry is owned exclusively by the frozen
  evaluation protocol's receptor-frame RMSD.  Mixing a ligand-aligned
  RMSD into the geometric endpoint is forbidden.
* Unknown physical validity keeps the joint endpoint false (fail-closed).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

POSEBUSTERS_FROZEN_VERSION = "0.3.1"
POSEBUSTERS_CONFIG = "redock"
# SHA256 of each shipped config YAML and of the canonical runtime config
# object, recorded so the exact rule set is auditable and any drift fails
# closed (ISSUE-005).  The YAML hashes bind the files; the object hash binds
# what PoseBusters actually loads after its own parsing/defaults.
POSEBUSTERS_CONFIG_YAML_SHA256 = {
    "redock.yml": "3cc1d43aec480e77abea92c9",
    "dock.yml": "6b76d53a01fe9f7a8ac503ee",
    "mol.yml": "13a9fe4c2b69918d2ea53a37",
    "gen.yml": "517b36f5ea397083a546bde3",
}
POSEBUSTERS_REDOCK_OBJECT_SHA256 = "3fd721e7ac2b93088c74bbe6fea4ae64132ea8d2f3b88326e943b36bc1711dc2"
GEOMETRY_OWNED_ROWS = {"rmsd_≤_2å"}



def _rule_verdict(value: Any) -> Optional[bool]:
    """Convert one PoseBusters rule cell to True/False/None without raising.

    Pandas represents an inapplicable rule as NA/NaN; ``bool(pd.NA)`` raises
    "boolean value of NA is ambiguous".  Two cases (8v1f, 9bbh) hit that and
    were reported as validator errors rather than as rules that simply do not
    apply.  Missing stays None (unknown), never silently False.
    """
    if value is None:
        return None
    # pandas NA / NaN / NaT: isna on a scalar returns a bool
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    item = value.item() if hasattr(value, "item") else value
    if item is None:
        return None
    try:
        return bool(item)
    except (TypeError, ValueError):
        return None


def _atomic_rule_verdicts(frame) -> dict[str, Any]:
    """Per-rule verdicts from one PoseBusters result frame."""
    row = frame.iloc[0]
    rules: dict[str, Any] = {}
    failed: list[str] = []
    for column, value in row.items():
        if column in GEOMETRY_OWNED_ROWS:
            continue
        key = str(column)
        rules[key] = _rule_verdict(value)
        if rules[key] is False:
            failed.append(key)
    return {"rules": rules, "failed": failed}

UNKNOWN_ENTITY_RESIDUES = ("UNX", "UNK", "UNL")


def receptor_without_unknown_atoms(receptor_pdb_path: str | Path,
                                   work_dir: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Return a receptor file PoseBusters can load, plus a cleanup record.

    Some deposited receptors contain ``UNX``/``UNK`` placeholder atoms
    (unmodelled density).  RDKit refuses the entire file when any atom has an
    undeterminable element, so every protein-contact rule degrades to unknown
    and no pose can be validated (observed on 8v1f and 9bbh).  Removing only
    those placeholder atoms is a recorded condition, exactly like the
    water-removal condition: the original file is never modified, and the
    cleanup is reported with the removed count so the verdict stays attributable.
    """
    source = Path(receptor_pdb_path)
    lines = source.read_text(errors="ignore").splitlines()
    kept, removed = [], []
    for line in lines:
        is_atom = line.startswith(("ATOM", "HETATM"))
        residue = line[17:20].strip().upper() if len(line) >= 20 else ""
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if is_atom and (residue in UNKNOWN_ENTITY_RESIDUES or element == "X"):
            removed.append(line)
            continue
        kept.append(line)
    record = {"applied": bool(removed), "removed_atom_count": len(removed),
              "source_path": str(source),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "policy": "remove_only_UNX_UNK_UNL_placeholder_atoms; keep waters/hetero/metals"}
    if not removed:
        return source, record
    directory = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="receptor_cleanup_"))
    directory.mkdir(parents=True, exist_ok=True)
    cleaned = directory / (source.stem + ".cleaned.pdb")
    cleaned.write_text("\n".join(kept) + "\n")
    record["cleaned_path"] = str(cleaned)
    record["cleaned_sha256"] = hashlib.sha256(cleaned.read_bytes()).hexdigest()
    return cleaned, record


def validate_pose_with_posebusters(
    pose_molblock: str,
    reference_molblock: str,
    receptor_pdb_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    allow_unknown_atom_cleanup: bool = True,
) -> dict[str, Any]:
    """Run the frozen PoseBusters redock rule set on one pose.

    Returns a JSON-safe record with ``physical_valid`` True/False/None plus
    per-rule results and the failure list.  Every exception degrades to an
    unknown-validity record; nothing is fabricated.

    When the receptor carries UNX/UNK placeholder atoms, the loader yields
    nothing and the verdict would be a false failure; the validator then retries
    on a recorded cleanup copy (``receptor_without_unknown_atoms``) and marks the
    record with the applied condition.
    """
    record: dict[str, Any] = {
        "posebusters_version": POSEBUSTERS_FROZEN_VERSION,
        "config": POSEBUSTERS_CONFIG,
        "available": False,
        "physical_valid": None,
        "rules": {},
        "failed_rules": [],
        "geometry_rows_excluded": sorted(GEOMETRY_OWNED_ROWS),
        "error": None,
    }
    import tempfile

    try:
        from posebusters import PoseBusters
        import importlib.metadata

        version = importlib.metadata.version("posebusters")
        if version != POSEBUSTERS_FROZEN_VERSION:
            raise ValueError(
                "posebusters_version_drift:" + version + ":" + POSEBUSTERS_FROZEN_VERSION)
        verify_config_freeze()

        if work_dir is not None:
            # R55/D01 root-cause fix: PB work dirs are created here, once, in
            # the shared validator - not per repair script.  Unwritable targets
            # surface as record error, never a silent unknown.
            Path(work_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work_dir) as directory:
            pose_path = Path(directory) / "pose.sdf"
            reference_path = Path(directory) / "reference.sdf"
            pose_path.write_text(pose_molblock)
            reference_path.write_text(reference_molblock)
            buster = PoseBusters(config=POSEBUSTERS_CONFIG)
            frame = buster.bust(pose_path, reference_path, Path(receptor_pdb_path))
            if frame is None or len(frame) == 0:
                raise ValueError("posebusters_empty_result")
            atomic = _atomic_rule_verdicts(frame)
            # A receptor the loader cannot read (UNX/UNK placeholders) makes every
            # protein rule unknown, which would look like a physical failure.
            # Retry once on a recorded cleanup copy before accepting that verdict.
            # ``mol_cond_loaded`` is not emitted in every configuration, so its
            # absence must read as "no load failure", never as success.
            if allow_unknown_atom_cleanup and atomic["rules"].get("mol_cond_loaded") is False:
                cleaned, cleanup = receptor_without_unknown_atoms(receptor_pdb_path, directory)
                if cleanup["applied"]:
                    frame = buster.bust(pose_path, reference_path, cleaned)
                    if frame is not None and len(frame) > 0:
                        retry = _atomic_rule_verdicts(frame)
                        if retry["rules"].get("mol_cond_loaded") is not False:
                            atomic = retry
                            record["receptor_cleanup"] = cleanup
            rules = atomic["rules"]
            failed = atomic["failed"]
            # A rule reported as NaN/None keeps validity unknown.
            unknown_rules = [key for key, value in rules.items() if value is None]
            if unknown_rules:
                record["unknown_rules"] = unknown_rules
            record.update({
                "available": True,
                "physical_valid": (True if not failed and not unknown_rules
                                   else False if failed else None),
                "rules": rules,
                "failed_rules": failed,
            })
    except Exception as error:  # noqa: BLE001 - fail closed on any fault
        record["available"] = False
        record["physical_valid"] = None
        record["error"] = str(error)[:300]
    return record


def verify_config_freeze() -> dict[str, Any]:
    """Verify the shipped config YAMLs and the loaded redock object match the
    frozen hashes.  Any drift raises, so a changed rule set can never be
    silently used for benchmark evidence (ISSUE-005)."""
    import hashlib
    import json as json_module
    from pathlib import Path as _Path

    import posebusters as _posebusters

    package = _Path(getattr(_posebusters, '__file__', '')).parent
    observed: dict[str, str] = {}
    for name, expected_prefix in POSEBUSTERS_CONFIG_YAML_SHA256.items():
        path = package / "config" / name
        if not path.is_file():
            raise ValueError("posebusters_config_missing:" + name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[: len(expected_prefix)]
        observed[name] = digest
        if digest != expected_prefix:
            raise ValueError("posebusters_config_yaml_drift:" + name)
    from posebusters import PoseBusters as _PoseBusters

    loaded = _PoseBusters(config=POSEBUSTERS_CONFIG).config
    canonical = json_module.dumps(loaded, sort_keys=True, separators=(",", ":"), default=str)
    object_digest = hashlib.sha256(canonical.encode()).hexdigest()
    if object_digest != POSEBUSTERS_REDOCK_OBJECT_SHA256:
        raise ValueError("posebusters_redock_object_drift")
    return {"config_yaml": observed, "redock_object_sha256": object_digest,
            "verified": True}


def posebusters_module_sha256() -> str:
    """Content hash of this integration module for audit binding."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
