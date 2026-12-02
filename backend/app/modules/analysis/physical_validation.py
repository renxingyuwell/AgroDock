"""Four-state, structure-bound physical validation shared by all entry points."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

SCHEMA_VERSION = "1.0"
RULESET = "agrodock-noncovalent-posebusters-0.6.5-v2"
BACKEND = Path(__file__).resolve().parents[3]
REQUIRED_CHECKS = ("chemical_identity", "coordinate_stereochemistry", "search_region", "system_applicability") + tuple(
    "posebusters:" + name for name in (
        "MOL_PRED loaded", "MOL_COND loaded", "Sanitization", "InChI convertible", "All atoms connected", "No radicals",
        "Bond lengths", "Bond angles", "Internal steric clash", "Aromatic ring flatness", "Non-aromatic ring non-flatness",
        "Double bond flatness", "Internal energy", "Protein-ligand maximum distance", "Minimum distance to protein",
        "Minimum distance to organic cofactors", "Minimum distance to inorganic cofactors", "Minimum distance to waters",
        "Volume overlap with protein", "Volume overlap with organic cofactors", "Volume overlap with inorganic cofactors", "Volume overlap with waters"))



def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def runtime_identity(runtime=None):
    """Read the isolated interpreter's complete distribution inventory."""
    import sys
    from app.core.runtime_paths import resolve_python_env
    resolved = resolve_python_env("validation", env_vars=("AGRODOCK_VALIDATION_PYTHON",))
    runtime = str(runtime or resolved or sys.executable)
    code = ("import importlib.metadata as m,json,sys;"
            "print(json.dumps({'python':sys.version.split()[0],"
            "'packages':{d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}}))")
    process = subprocess.run([runtime, "-c", code], text=True, capture_output=True, timeout=20, check=True)
    identity = json.loads(process.stdout)
    return {"executable": runtime, "identity": identity,
            "sha256": digest(json.dumps(identity, sort_keys=True))}


def get(pose, key, default=None):
    return pose.get(key, default) if isinstance(pose, dict) else getattr(pose, key, default)


def structure_key(pose):
    return digest((get(pose, "sdf_content") or "") + "\n" + (get(pose, "pdbqt_content") or ""))


def validation_blockers(pose, *, require=True):
    summary = get(pose, "interaction_summary") or {}
    report = summary.get("physical_validation")
    if not report:
        return ["physical_validation_missing"] if require else []
    blockers = []
    if report.get("schema_version") != SCHEMA_VERSION or report.get("ruleset") != RULESET:
        blockers.append("physical_validation_ruleset_unknown")
    if report.get("structure_sha256") != structure_key(pose):
        blockers.append("physical_validation_stale_structure")
    path = report.get("receptor_path")
    try:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != report.get("receptor_sha256"):
            blockers.append("physical_validation_stale_receptor")
    except (OSError, TypeError):
        blockers.append("physical_validation_receptor_unavailable")
    required = report.get("required_checks") or []
    if set(required) != set(REQUIRED_CHECKS):
        blockers.append("physical_validation_required_checks_missing")
    for name in required:
        check = (report.get("checks") or {}).get(name) or {}
        if check.get("status") == "not_applicable" and check.get("reason"):
            allowed = ("ring flatness" in name or "ring non-flatness" in name or "Double bond flatness" in name
                       or any(role in name for role in ("organic cofactors", "inorganic cofactors", "waters")))
            if allowed:
                continue
        if check.get("status") != "pass":
            blockers.append("physical_validation:" + name + ":" + str(check.get("status", "unknown")))
    return blockers


# PoseBusters is by far the memory-heaviest step of a task (it loads RDKit plus
# the receptor and builds the grid for every candidate).  Two concurrent
# validations on this host pushed the service cgroup to its limit and the
# kernel's oomd killed the whole backend.  Validations are therefore serialized
# inside the process: docking still runs in parallel, only the validation burst
# is serial, which bounds the peak without changing any scientific rule.
_VALIDATION_LOCK = __import__("threading").Lock()


def validate_poses(poses, receptor_path, config, output_dir):
    with _VALIDATION_LOCK:
        return _validate_poses_locked(poses, receptor_path, config, output_dir)


def _validate_poses_locked(poses, receptor_path, config, output_dir):
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor
    from app.modules.preparation.ligand_reconstruction import parse_ligand_records
    pending, objects = [], {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Reuse only evidence bound to exactly the same structure, receptor, box
    # AND identity rule/objects.  the state-identity module content
    # and the frozen per-atom policy are cache dependencies, as are the
    # pre-search PreparedState/PreparedLigand ids.  Reports written before this
    # binding lack the keys and are therefore never reused.
    identity_policy = getattr(config, "identity_policy", None)
    identity_policy_sha = (identity_policy or {}).get("policy_sha256") if isinstance(identity_policy, dict) else None
    context = {"center": [getattr(config, "center_" + a) for a in "xyz"],
               "size": [getattr(config, "size_" + a) for a in "xyz"],
               "system_class": getattr(config, "system_class", "noncovalent_small_molecule"),
               "identity_policy_sha256": identity_policy_sha or "none",
               "state_identity_sha256": hashlib.sha256(
                   (Path(__file__).resolve().parents[1] / "preparation" / "state_identity.py").read_bytes()).hexdigest()}
    context["validator_worker_sha256"] = hashlib.sha256(Path(__file__).with_name("physical_validation_worker.py").read_bytes()).hexdigest()
    # The specified-stereo / authority rules live in prepared_state_authority.
    # Version them and hash the source so a rule change invalidates cached
    # evidence instead of silently reusing an older verdict.
    try:
        from app.modules.preparation import prepared_state_authority as _psa
        context["identity_rule_version"] = getattr(_psa, "IDENTITY_RULE_VERSION", "unversioned")
        context["stereo_rule_sha256"] = hashlib.sha256(Path(_psa.__file__).read_bytes()).hexdigest()
    except Exception:
        context["identity_rule_version"] = "unavailable"
        context["stereo_rule_sha256"] = None
    try:
        runtime = runtime_identity()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        runtime = {"sha256": None, "error": str(exc)}
    context["validator_runtime_sha256"] = runtime["sha256"]
    context_sha = digest(json.dumps(context, sort_keys=True))
    for pose in poses:
        pose.interaction_summary = pose.interaction_summary or {}
        old = pose.interaction_summary.get("physical_validation") or {}
        _stated = pose.interaction_summary.get("prepared_state_id")
        _ligid = pose.interaction_summary.get("prepared_ligand_id")
        base = {"schema_version": SCHEMA_VERSION, "ruleset": RULESET,
                "structure_sha256": structure_key(pose), "context_sha256": context_sha,
                "context": context, "checks": {}, "required_checks": ["validator_execution"],
                "identity_policy_sha256": identity_policy_sha or "none",
                "prepared_state_id": _stated, "prepared_ligand_id": _ligid}
        pose.interaction_summary["physical_validation"] = base
        try:
            rec = resolve_pose_receptor(pose, receptor_path)
            base.update(receptor_path=str(Path(rec).resolve()), receptor_sha256=hashlib.sha256(Path(rec).read_bytes()).hexdigest())
            try:
                expected = parse_ligand_records(pose.pdbqt_content or "").smiles
            except ValueError:
                expected = None
            if not expected:
                state = pose.interaction_summary.get("ligand_microstate") or {}
                expected = state.get("smiles") or state.get("canonical_smiles")
            base["expected_smiles_sha256"] = digest(expected or "")
            # When a batch is about to be recomputed, say WHICH comparison
            # failed for the first pose.  Without this a post-hoc replay of a
            # large pool silently costs hours of PoseBusters with no visible
            # reason (7FRX recovery).
            if old and str(os.environ.get('AGRODOCK_VALIDATION_CACHE_DEBUG', '')).lower() in ('1', 'true', 'yes') \
                    and not any(getattr(pose, '_cache_reason_logged', False) for _ in [0]):
                _cmp = {
                    'runtime_sha': (bool(runtime.get("sha256")),
                                    runtime.get("sha256") == (old.get('context') or {}).get('validator_runtime_sha256')),
                    'context_sha256': (old.get("context_sha256") == context_sha),
                    'structure_sha256': (old.get("structure_sha256") == base["structure_sha256"]),
                    'receptor_sha256': (old.get("receptor_sha256") == base["receptor_sha256"]),
                    'ruleset': (old.get("ruleset") == RULESET),
                    'expected_smiles_sha256': (old.get("expected_smiles_sha256") == base["expected_smiles_sha256"]),
                    'identity_policy_sha256': (old.get("identity_policy_sha256") == base["identity_policy_sha256"]),
                    'prepared_state_id': (old.get("prepared_state_id") == base["prepared_state_id"]),
                    'prepared_ligand_id': (old.get("prepared_ligand_id") == base["prepared_ligand_id"]),
                    'status_terminal': (old.get("status") in {"pass", "fail"}),
                    'required_checks': (set(old.get("required_checks", [])) == set(REQUIRED_CHECKS)),
                    'checks_keys': (set(old.get("checks", {})) == set(REQUIRED_CHECKS)),
                }
                if not all(v for ok, v in _cmp.items() if isinstance(v, bool)) or \
                        any(k in ('runtime_sha', 'status_terminal') and v is False for k, v in _cmp.items()):
                    print('[validation-cache] first rejected pose:', json.dumps(_cmp), file=sys.stderr)
                    pose._cache_reason_logged = True
            if (runtime["sha256"] and old.get("context_sha256") == context_sha and old.get("structure_sha256") == base["structure_sha256"]
                    and old.get("receptor_sha256") == base["receptor_sha256"] and old.get("ruleset") == RULESET
                    and old.get("expected_smiles_sha256") == base["expected_smiles_sha256"]
                    and old.get("identity_policy_sha256") == base["identity_policy_sha256"]
                    and old.get("prepared_state_id") == base["prepared_state_id"]
                    and old.get("prepared_ligand_id") == base["prepared_ligand_id"]
                    and old.get("status") in {"pass", "fail"} and set(old.get("required_checks", [])) == set(REQUIRED_CHECKS)
                    and set(old.get("checks", {})) == set(REQUIRED_CHECKS)):
                pose.interaction_summary["physical_validation"] = old
                continue
            key = digest(base["structure_sha256"] + base["receptor_sha256"] + context_sha
                         + base["expected_smiles_sha256"] + base["identity_policy_sha256"]
                         + str(base["prepared_state_id"] or "") + str(base["prepared_ligand_id"] or ""))
            _sm = getattr(pose, 'interaction_summary', None) or {}
            _ns = (_sm.get('ligand_microstate') or {}) if isinstance(_sm, dict) else {}
            pending.append({"candidate_key": key,
                            # Persist the structure key so a later replay can prove
                            # which report belongs to which pose; without it a
                            # post-hoc replay cannot reconstruct the key and must
                            # re-run PoseBusters on the whole batch (7FRX: 1,920).
                            "structure_sha256": base["structure_sha256"],
                            "sdf": pose.sdf_content or "",
                            "expected_smiles": expected, "receptor_path": str(rec),
                            "identity_policy": identity_policy,
                            "keep_n_stereo": _ns.get('n_stereo_provenance'),
                            "prepared_state_id": base["prepared_state_id"],
                            "prepared_ligand_id": base["prepared_ligand_id"], **context})
            objects.setdefault(key, []).append(pose)
        except (ValueError, OSError, TypeError) as exc:
            base["checks"]["validator_execution"] = {"status": "unknown", "reason": str(exc)}
    if not pending:
        return
    # Batch the isolated worker; do not silently switch validation environments.
    runtime = Path(os.environ.get("AGRODOCK_VALIDATION_PYTHON", BACKEND / ".venvs/validation/bin/python"))
    unique = list({p["candidate_key"]: p for p in pending}.values())
    attempt = Path(tempfile.mkdtemp(prefix="validation_", dir=out))
    request = {"candidates": unique}
    (attempt / "input.json").write_text(json.dumps(request, ensure_ascii=False, allow_nan=False))
    command = [str(runtime), str(Path(__file__).with_name("physical_validation_worker.py"))]
    try:
        result = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True,
                                timeout=max(120, len(unique) * 60))
        (attempt / "stderr.log").write_text(result.stderr)
        (attempt / "output.json").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"validator_exit_{result.returncode}: {result.stderr[-1000:]}")
        rows = json.loads(result.stdout)
        if len(rows) != len(unique) or {r["candidate_key"] for r in rows} != set(objects):
            raise ValueError("validator_candidate_identity_mismatch")
        for row in rows:
            for pose in objects[row["candidate_key"]]:
                report = pose.interaction_summary["physical_validation"]
                report.update(row, artifacts_directory=str(attempt))
                report["status"] = "fail" if any(c["status"] == "fail" for c in report["checks"].values()) else (
                    "unknown" if validation_blockers(pose) else "pass")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        for group in objects.values():
            for pose in group:
                pose.interaction_summary["physical_validation"].update(status="unknown", checks={
                    "validator_execution": {"status": "unknown", "reason": str(exc)}})
        (attempt / "failure.json").write_text(json.dumps({"error": str(exc), "command": command}))
    (attempt / "reports.json").write_text(json.dumps(
        [p.interaction_summary["physical_validation"] for group in objects.values() for p in group],
        ensure_ascii=False, allow_nan=False, indent=2))
