"""Versioned research execution and final decision shared by API, CLI and benchmarks."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import html
import os
import json
import logging
from pathlib import Path
import shutil
import csv
import importlib.metadata
import math
import subprocess
import sys
import tempfile
import time
import zipfile

from app.modules.analysis.docking_protocols import effective_protocol, assess_evidence_readiness
from app.modules.analysis.final_selection import select_final_candidates
from app.modules.analysis.pose_selection import order_final_poses, pose_validity_blockers
from app.modules.analysis.candidate_qualification import (
    DELIVERY_HYPOTHESIS, DELIVERY_POLICY_VERSION, DELIVERY_QUALIFIED,
    DELIVERY_UNAVAILABLE, decide_candidate_delivery,
)
from app.modules.analysis.pose_finalization import finalize_pose_identity

# R51/B: typed outcomes for a user-declared chemical state.
DELIVERY_DECLARED_STATE_UNKNOWN = 'declared_state_unknown'
DELIVERY_DECLARED_STATE_NO_QUALIFIED = 'declared_state_no_qualified_candidate'
from app.modules.analysis.physical_validation import validate_poses, validation_blockers

logger = logging.getLogger("agrodock.research_docking")

PROTOCOL_VERSION = "research-noncovalent-1.0"

# Cross-state arbitration toggle: conservative same-state ranking stays default
# (False), while cross-state arbitration remains an opt-in experimental flag.
CROSS_STATE_ARBITRATION_ENABLED = False


def environment_specifications(backend):
    """Retain lockfiles when exporting from an extracted replay source tree."""
    backend = Path(backend)
    roots = [backend]
    if backend.name == 'backend' and backend.parent.name == 'source':
        roots.append(backend.parent.parent / 'environment')
    for name in ('requirements.txt', 'requirements-validation.txt', 'requirements-validation.lock',
                 'requirements-boltz.lock', 'requirements-protenix.lock'):
        source = next((root / name for root in roots if (root / name).is_file()), None)
        if source is not None:
            yield name, source



def score_scope_from_execution(summary: dict, sdf_content: str) -> dict:
    """Score metadata produced from the EXECUTION record, never from the program name.

    r4h wrote ``scoring_function=gnina`` for arm-B rows because the row builder
    used ``summary['engine']`` (the program) as the potential.  The archived
    argv of those runs is ``gnina ... --scoring vinardo``, so the published
    field named a program as if it were a scoring function.  This helper
    prefers, in order: the ``--scoring`` value parsed out of the executed argv,
    the scoring function recorded at run time, then the legacy engine field
    (marked as such).  Everything unverifiable stays ``None``/``unknown`` -
    a program name is never promoted to a potential.
    """
    argv = list(summary.get("engine_argv") or [])
    potential = None
    source = "unknown"
    for index, token in enumerate(argv):
        if token == "--scoring" and index + 1 < len(argv):
            potential = str(argv[index + 1])
            source = "argv"
            break
    if potential is None:
        recorded = summary.get("scoring_function")
        if recorded:
            potential = str(recorded)
            source = "execution_record"
    if potential is None:
        legacy = summary.get("engine")
        if legacy:
            potential = str(legacy)
            source = "legacy_engine_field"
    return {
        "execution_engine": summary.get("execution_engine") or summary.get("engine"),
        "scoring_function": potential,
        "scoring_function_source": source,
        "engine_binary": summary.get("engine_binary"),
        "engine_binary_sha256": summary.get("engine_binary_sha256"),
        "engine_argv_sha256": (hashlib.sha256(" ".join(argv).encode()).hexdigest()
                               if argv else None),
        "cnn_scoring": summary.get("cnn_scoring"),
        "cnn_model": summary.get("cnn_model"),
        "receptor_state": summary.get("receptor_state_id"),
        "pose_sha256": hashlib.sha256((sdf_content or "").encode("utf-8")).hexdigest(),
    }

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def chemical_state_hypotheses(candidates, selection=None):
    """Select one ordered representative per unresolved ligand chemical state.

    Raw docking scores and sampling frequencies from different charge/protomer
    states are not estimates on a shared thermodynamic scale.  Unless an external
    population model supplies state weights, the report must retain these as
    parallel hypotheses instead of manufacturing a global winner.

    R56/E02 (F04): the representative of a state IS that state's selected
    primary (from the frozen selector), never the list head.  A card showing a
    different conformation than the selected primary is a product defect.
    """
    groups = {}
    population_rank_available = True
    for candidate in candidates:
        state = candidate.get("state") or {}
        # group by the shared canonical chemical-state id when
        # present.  Raw SMILES differences that the frozen identity policy
        # normalizes (e.g. a generated ammonium-N label) must not split one
        # chemical state into several hypotheses.
        key = state.get("chemical_state_id") or canonical_hash({
            "smiles": state.get("smiles"),
            "formal_charge": state.get("formal_charge"),
            "protomer_smiles": state.get("protomer_smiles"),
        })
        groups.setdefault(key, []).append(candidate)
        population_rank_available = population_rank_available and bool(
            state.get("population_rank_available")
        )
    primary_by_member = {}
    for st in ((selection or {}).get("by_state") or []):
        pid = st.get("primary_candidate_id")
        if pid:
            primary_by_member[pid] = st.get("state_key")
    hypotheses = []
    for state_id, members in groups.items():
        member_ids = {m["candidate_id"] for m in members}
        selected = next((m for m in members if m["candidate_id"] in primary_by_member), None)
        representative = selected if selected is not None else members[0]
        state = representative.get("state") or {}
        hypotheses.append({
            "state_id": state_id,
            "smiles": state.get("smiles"),
            "chemical_state_id": state.get("chemical_state_id"),
            "formal_charge": state.get("formal_charge"),
            "protomer_smiles": state.get("protomer_smiles"),
            "representative_candidate_id": representative["candidate_id"],
            "representative_is_selected_primary": selected is not None,
            "candidate_ids": [member["candidate_id"] for member in members],
            "population_rank_available": bool(state.get("population_rank_available")),
            "selection_scope": "within_exact_ligand_state",
        })
    return hypotheses, bool(len(hypotheses) > 1 and not population_rank_available)


def explicit_input_identity(summary: dict, policy=None) -> Any:
    """Explicit preparation-state identity check (N00/S00).

    The pose's reconstructed chemical identity must equal its declared
    preparation-state SMILES (an allowed Dimorphite/tautomer state, itself
    derived from the input).  when the frozen per-atom identity
    policy is available both sides are compared under that ONE policy instead
    of raw canonical SMILES (a generated ammonium-N label is representational
    only at input nitrogens without a declared tag).  Missing/unparsable
    evidence is 'unknown' and must not default to passing.
    """
    reconstruction = summary.get("chemical_reconstruction") or {}
    if reconstruction.get("status") != "verified":
        return "unknown"
    observed = reconstruction.get("chemical_identity")
    state = summary.get("ligand_microstate") or {}
    prepared = state.get("smiles")
    if not observed or not prepared:
        return "unknown"
    try:
        if policy:
            from app.modules.preparation.state_identity import identity_equal
            return bool(identity_equal(observed, prepared, policy=policy))
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        obs_mol = Chem.MolFromSmiles(observed)
        prep_mol = Chem.MolFromSmiles(prepared)
        if obs_mol is None or prep_mol is None:
            return "unknown"
        return Chem.MolToSmiles(obs_mol) == Chem.MolToSmiles(prep_mol)
    except Exception:
        return "unknown"


def receptor_preparation_audit_artifacts(root):
    """Return non-coordinate preparation evidence that a research bundle must retain.

    Coordinate PDB/PDBQT files are collected separately.  Referenced audit files
    are fail-closed: an export must not silently publish a manifest whose log or
    PQR payload has changed or disappeared.
    """
    root = Path(root)
    manifest_path = root / "protein_repair_manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = [(Path("preparation") / manifest_path.name, manifest_path)]
    for path_key, hash_key in (
        ("log_path", "log_sha256"),
        ("pqr_output", "pqr_output_sha256"),
    ):
        value = manifest.get(path_key)
        expected = manifest.get(hash_key)
        if not value and not expected:
            continue
        source = Path(value or "")
        if not source.is_file():
            raise ValueError(f"receptor_preparation_artifact_missing:{path_key}")
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if not expected or actual != expected:
            raise ValueError(f"receptor_preparation_artifact_changed:{path_key}")
        artifacts.append((Path("preparation") / source.name, source))
    return artifacts


def receptor_certification_recheck(service) -> dict:
    """second gate (real callable used by finalize and negative
    controls): recommendations re-check receptor certification AND actual file
    hashes. Returns {'certified': bool, 'reasons': [...]}."""
    gate = {'certified': False, 'reasons': ['not_evaluated']}
    try:
        _mf = (getattr(service, 'receptor_preparation_manifest', None) or {})
        _rc = _mf.get('receptor_certification') or {}
        _cert_path = _mf.get('prepared_receptor_certificate')
        _hash_ok = False
        if _cert_path and Path(_cert_path).is_file():
            _cert = json.loads(Path(_cert_path).read_text(encoding='utf-8'))
            _pp, _pq = _cert.get('prepared_pdb'), _cert.get('prepared_pdbqt')
            _hash_ok = bool(
                _pp and Path(_pp).is_file()
                and hashlib.sha256(Path(_pp).read_bytes()).hexdigest() == _cert.get('prepared_pdb_sha256')
                and _pq and Path(_pq).is_file()
                and hashlib.sha256(Path(_pq).read_bytes()).hexdigest() == _cert.get('prepared_pdbqt_sha256'))
        gate = {
            'certified': bool(_rc.get('certified')) and _hash_ok,
            'reasons': list(_rc.get('reasons') or [])
                       + ([] if _hash_ok else ['certificate_hash_binding_failed'])}
    except Exception as _rg_exc:
        gate = {'certified': False, 'reasons': ['gate_error:' + str(_rg_exc)[:120]]}
    return gate



def prune_publication_staging(root) -> dict:
    """Delete the uncompressed publication staging tree, keeping report.html.

    Called AFTER the zip and its hashed pointer are registered, never from
    ``export`` itself: the staging tree is the package's own working copy and
    is O(candidates) (7FRX: 30 GB for 1,920 poses), but the report route still
    serves ``report.html`` from it.
    """
    from pathlib import Path as _P
    root = _P(root)
    latest = root / "research_latest.json"
    if not latest.is_file():
        return {"status": "skipped", "reason": "no_publication_pointer"}
    try:
        rec = json.loads(latest.read_text())
    except Exception as exc:
        return {"status": "skipped", "reason": f"pointer_unreadable:{exc}"[:120]}
    bundle = _P(rec.get("bundle") or "")
    archive = _P(rec.get("zip") or "")
    if not bundle.is_dir() or not archive.is_file():
        return {"status": "skipped", "reason": "bundle_or_zip_missing"}
    freed = 0
    for entry in sorted(bundle.iterdir()):
        if entry.name == "report.html":
            continue
        try:
            if entry.is_dir() and not entry.is_symlink():
                freed += sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
                shutil.rmtree(entry)
            else:
                freed += entry.stat().st_size
                entry.unlink()
        except Exception as exc:
            return {"status": "partial", "freed_gb": round(freed / 2 ** 30, 3), "error": str(exc)[:120]}
    return {"status": "pruned", "freed_gb": round(freed / 2 ** 30, 3),
            "kept": ["report.html"], "zip": str(archive)}



def stage_validation_batches(candidates, copy_artifact):
    """Copy each validation batch once; return the candidate->batch index."""
    import hashlib as _h
    from pathlib import Path as _P
    validation_index = {}
    batch_ids = {}
    for index, candidate in enumerate(candidates):
        report = (candidate or {}).get("validation") or {}
        directory = report.get("artifacts_directory")
        if not directory:
            continue
        directory = str(_P(directory))
        if directory not in batch_ids:
            digest = _h.sha256(directory.encode()).hexdigest()[:16]
            batch_ids[directory] = digest
            for source in sorted(_P(directory).glob("*")):
                if source.is_file():
                    copy_artifact(source, _P("validation") / "batches" / digest / source.name)
        validation_index[str(index)] = {
            'batch': batch_ids[directory],
            'candidate_key': report.get('structure_sha256') or report.get('candidate_key'),
            'context_sha256': report.get('context_sha256'),
            'status': report.get('status'),
        }
    return {'schema': 'validation-batch-index-v1',
            'batches': {v: k for k, v in batch_ids.items()},
            'candidates': validation_index}


class ResearchDockingPipeline:
    def __init__(self, service):
        self.service = service

    def prepared_context(self):
        """Load the sealed pre-search authority + prepared-ligand registry once.

        identity provenance comes from the frozen manifest (restart /
        replay safe), never from an output-state SMILES.  Returns
        ``(manifest, allowed_keys, identity_policy, prepared_ligands_by_run)``.
        """
        cached = getattr(self, '_prepared_context_cache', None)
        if cached is not None:
            return cached
        from app.modules.preparation.prepared_state_authority import (
            load_prepared_state_manifest, identity_policy_from_authority)
        from app.modules.preparation.prepared_ligand_registry import registry_by_run
        manifest = None
        path = self.service.work_dir / 'prepared_state_authority.json'
        if path.is_file():
            try:
                manifest = load_prepared_state_manifest(path)
            except Exception:
                manifest = None
        allowed = None
        if manifest is not None:
            allowed = {(s.get('canonical') or s.get('smiles'))
                       for s in (manifest.get('allowed_states') or [])} or None
        if allowed is None:
            inst = getattr(self, '_prepared_state_allowed', None)
            allowed = set(inst) if inst else None
        policy = identity_policy_from_authority(manifest) if manifest is not None else None
        ligands = registry_by_run(self.service.work_dir)
        cached = (manifest, allowed, policy, ligands)
        self._prepared_context_cache = cached
        return cached

    def prepare_validation_context(self, result, config):
        """Freeze the formal validation context and bind prepared ids (N2).

        Called by BOTH the router (before its final validation) and finalize, so
        the first expensive pass already runs under the real identity policy and
        the real prepared objects.  Previously the router validated with
        policy=None; finalize then re-validated the same poses with the sealed
        policy, and the cache correctly refused to reuse the wrong-context
        report -- two full batches for one decision.
        """
        manifest, allowed, policy, ligands = self.prepared_context()
        config.identity_policy = policy
        config.prepared_state_authority_sha256 = (manifest or {}).get('authority_sha256')
        config.identity_policy_sha256 = (policy or {}).get('policy_sha256')
        for pose in result.poses:
            pose.interaction_summary = pose.interaction_summary or {}
            record = None
            if pose.run_id is not None:
                try:
                    record = ligands.get(int(pose.run_id))
                except (TypeError, ValueError):
                    record = None
            if record:
                pose.interaction_summary['prepared_ligand_id'] = record.get('prepared_ligand_id')
                pose.interaction_summary['prepared_state_id'] = record.get('prepared_state_id')
                pose.interaction_summary['prepared_ligand_binding'] = {
                    'source': 'pre_search_registry',
                    'pdbqt_sha256': record.get('pdbqt_sha256'),
                    'atom_map_sha256': record.get('atom_map_sha256'),
                    'sdf_sha256': record.get('sdf_sha256'),
                    'preparation_context_sha256': record.get('preparation_context_sha256')}
            else:
                pose.interaction_summary['prepared_ligand_id'] = None
        return manifest, allowed, policy, ligands

    def run(self, **kwargs):
        defer_finalization = kwargs.pop("defer_finalization", False)
        resume = bool(kwargs.pop("resume", False))
        config = kwargs["config"]
        protocol_report = effective_protocol(config)
        # Each top-level attempt is separate; old results remain reproducible.
        study = {"schema_version": "1.0", "protocol_version": config.protocol_version,
                 "research_question": config.research_question, "system_class": config.system_class,
                 "experimental_ph": config.experimental_ph, "ph_tolerance": config.ph_tolerance,
                 "binding_evidence": config.binding_evidence, "effective_config": asdict(config),
                 # job-level policy seal: the delivery semantics and the
                 # resource policy in force for THIS attempt are frozen into the
                 # study record at run start (no process-global drift).
                 "job_policy": {
                     "delivery_policy": ("r67-delivery-v2" if CROSS_STATE_ARBITRATION_ENABLED
                                         else "r67-delivery-v1"),
                     "resource_policy": getattr(config, "resource_policy", "auto"),
                     # The closed-conformer arm is an enhancement.  The sealed
                     # policy decides whether it may add candidates to THIS
                     # attempt; a process-global env switch cannot enable it.
                     "arm_b": {"enabled": bool(getattr(config, "arm_b_enabled", False)),
                               "source": "job_policy"},
                     # N3: the resolved sampling budgets are sealed with the
                     # policy so the executed values can be checked afterwards.
                     "sampling": {
                         "max_sampling_runs": getattr(config, "max_sampling_runs", None),
                         "max_sampling_wall_s": getattr(config, "max_sampling_wall_s", None)}},
                 "protocol_resolution": protocol_report,
                 "input_receptor_sha256": hashlib.sha256(Path(kwargs["receptor_pdb_path"]).read_bytes()).hexdigest(),
                 "ligand_input": kwargs["ligand_input"] if kwargs.get("ligand_is_smiles") else None}
        # ---- input routing: decided and sealed BEFORE any engine call ----
        try:
            from app.modules.analysis import input_routing
            # the router must be able to profile the ligand whether the caller passed
            # SMILES or a ligand FILE (the API normalises to a path in some paths)
            _lig_in = kwargs.get("ligand_input")
            _lig_smiles, _lig_molblock = None, None
            if kwargs.get("ligand_is_smiles"):
                _lig_smiles = _lig_in
            elif _lig_in and Path(str(_lig_in)).is_file():
                _path = Path(str(_lig_in))
                if _path.suffix.lower() in ('.sdf', '.mol', '.mol2'):
                    _lig_molblock = _path.read_text(errors='ignore').split('$$$$')[0]
                try:
                    from rdkit import Chem as _Chem
                    _m = (_Chem.MolFromMolBlock(_lig_molblock, sanitize=False)
                          if _lig_molblock else _Chem.MolFromMolFile(str(_path), removeHs=True))
                    if _m is not None:
                        _lig_smiles = _Chem.MolToSmiles(_m, isomericSmiles=True)
                except Exception:
                    _lig_smiles = None
            _profile = input_routing.build_system_profile(
                receptor_pdb=kwargs["receptor_pdb_path"],
                ligand_smiles=_lig_smiles,
                ligand_molblock=_lig_molblock,
                box={'center_x': getattr(config, 'center_x', None), 'center_y': getattr(config, 'center_y', None),
                     'center_z': getattr(config, 'center_z', None), 'size_x': getattr(config, 'size_x', None),
                     'size_y': getattr(config, 'size_y', None), 'size_z': getattr(config, 'size_z', None)}
                    if getattr(config, 'center_x', None) is not None else None,
                box_source=getattr(config, 'box_source', None),
                research_question=getattr(config, 'research_question', 'binding_mode'),
                config=config)
            _plan = input_routing.plan_methods(_profile)
            _decision = input_routing.decide_route(_profile, _plan)
            study["routing"] = input_routing.persist(
                self.service.work_dir, _profile, _plan, _decision,
                receptor_pdb=kwargs["receptor_pdb_path"],
                ligand=(_lig_smiles if _lig_smiles else (str(_lig_in) if _lig_in else None)))
            # the executor consumes the decision: an unselected structural recipe is
            # never started, whatever flags the request carried
            if _decision.get("selected_recipe") != "structural_template":
                if getattr(config, "joint_prediction_options", None):
                    study["routing"]["suppressed_joint_prediction"] = (
                        "request carried joint prediction options but the routing decision did not "
                        "select the structural recipe; the Boltz call is not started")
                config.joint_prediction_options = None
            else:
                if not getattr(config, "joint_prediction_options", None):
                    config.joint_prediction_options = {'methods': ['boltz2'], 'single_sequence': False,
                                                       'samples': 5, 'sampling_steps': 200,
                                                       'seed': 20261105}
                # the route, not the caller's flag, decides that this task is
                # structural-only; the classical engine is not started at all
                config.structural_only = True
            (self.service.work_dir / "execution_plan.json").write_text(json.dumps(
                dict(json.loads((self.service.work_dir / "execution_plan.json").read_text())
                     if (self.service.work_dir / "execution_plan.json").is_file() else {},
                     routing_decision=_decision), ensure_ascii=False, indent=2))
        except Exception as _route_exc:  # noqa: BLE001
            study["routing"] = {"error": f"{type(_route_exc).__name__}: {_route_exc}"[:300]}
        if not kwargs.get("ligand_is_smiles"):
            study["input_ligand_sha256"] = hashlib.sha256(Path(kwargs["ligand_input"]).read_bytes()).hexdigest()
        inputs = self.service.work_dir / "research_inputs"
        inputs.mkdir(exist_ok=True)
        shutil.copyfile(kwargs["receptor_pdb_path"], inputs / "receptor.pdb")
        ligand_name = "ligand" + Path(kwargs["ligand_input"]).suffix.lower() if not kwargs.get("ligand_is_smiles") else None
        study["replay"] = {"receptor": "inputs/receptor.pdb", "ligand_is_smiles": bool(kwargs.get("ligand_is_smiles")),
                           "ligand": kwargs["ligand_input"] if kwargs.get("ligand_is_smiles") else "inputs/" + ligand_name}
        if not kwargs.get("ligand_is_smiles"):
            shutil.copyfile(kwargs["ligand_input"], inputs / ligand_name)
        if kwargs.get("preoptimized_pdb_path"):
            shutil.copyfile(kwargs["preoptimized_pdb_path"], inputs / "preoptimized.pdb")
            study["replay"]["preoptimized_receptor"] = "inputs/preoptimized.pdb"
        if config.joint_prediction_options and config.joint_prediction_options.get("msa_path"):
            shutil.copyfile(config.joint_prediction_options["msa_path"], inputs / "msa.a3m")
            study["replay"]["joint_prediction_msa"] = "inputs/msa.a3m"
        if config.joint_prediction_options and config.joint_prediction_options.get('msa_paths'):
            study['replay']['joint_prediction_msas'] = {}
            for index, (chain, path) in enumerate(sorted(config.joint_prediction_options['msa_paths'].items())):
                name = f'msa_chain_{index:02d}.a3m'
                shutil.copyfile(path, inputs / name)
                study['replay']['joint_prediction_msas'][chain] = 'inputs/' + name
        if config.joint_prediction_options and config.joint_prediction_options.get('paired_msa_paths'):
            study['replay']['joint_prediction_paired_msas'] = {}
            for index, (chain, path) in enumerate(sorted(config.joint_prediction_options['paired_msa_paths'].items())):
                name = f'paired_msa_chain_{index:02d}.a3m'
                shutil.copyfile(path, inputs / name)
                study['replay']['joint_prediction_paired_msas'][chain] = 'inputs/' + name
        if config.joint_prediction_options and config.joint_prediction_options.get('template_specs'):
            study['replay']['joint_prediction_template_specs'] = []
            for index, spec in enumerate(config.joint_prediction_options['template_specs']):
                copied = dict(spec)
                suffix = Path(spec['path']).suffix.lower()
                name = f'joint_template_{index:02d}{suffix}'
                shutil.copyfile(spec['path'], inputs / name)
                copied['path'] = 'inputs/' + name
                study['replay']['joint_prediction_template_specs'].append(copied)
        study["study_id"] = canonical_hash(study)
        # C00: seal the actual execution plan before search.  The API may have
        # already resolved protocol/selector, and the executor may add a
        # capability-matched engine; both facts are recorded here.
        study["execution_plan"] = {
            "schema": "research-execution-plan-v1",
            "status": "sealed_before_search",
            "requested": {
                "protocol_id": getattr(config, "protocol_id", None),
                "selector_id": getattr(config, "selector_id", None),
                "docking_mode": getattr(config, "docking_mode", None),
                "scoring_function": getattr(config, "scoring_function", None),
                "force_engine": getattr(config, "force_engine", None),
                "exhaustiveness": getattr(config, "exhaustiveness", None),
                "num_modes": getattr(config, "num_modes", None),
                "num_replicates": getattr(config, "num_replicates", None),
                "seed": getattr(config, "seed", None),
            },
            "resolved": protocol_report,
            "effective": {
                "protocol_version": getattr(config, "protocol_version", None),
                "selector_id": getattr(config, "selector_id", None),
                "scoring_function": getattr(config, "scoring_function", None),
                "force_engine": getattr(config, "force_engine", None),
                "engine_policy": getattr(config, "engine_policy", None),
                "exhaustiveness": getattr(config, "exhaustiveness", None),
                "num_modes": getattr(config, "num_modes", None),
                "num_replicates": getattr(config, "num_replicates", None),
                "seed": getattr(config, "seed", None),
            },
        }
        (self.service.work_dir / "execution_plan.json").write_text(
            json.dumps(study["execution_plan"], ensure_ascii=False, indent=2))
        (self.service.work_dir / "research_study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2))
        # R55/D01: prepared-state authority sealed BEFORE search; output SMILES
        # can later only confirm consistency against this frozen set.
        try:
            from app.modules.preparation.prepared_state_authority import (
                freeze_prepared_state_authority, save_prepared_state_manifest)
            _in_smi = study.get('ligand_input')
            if not _in_smi and study.get('input_ligand_sha256'):
                _lig = kwargs.get('ligand_input')
                if _lig and str(_lig).lower().endswith(('.sdf', '.mol')):
                    from rdkit import Chem as _C
                    _m = _C.MolFromMolFile(str(_lig), removeHs=True)
                    _in_smi = _C.MolToSmiles(_m) if _m is not None else None
            if _in_smi:
                _regime = 'fixed_input_state' if (getattr(config, 'fixed_ligand_states', False)
                                                  or not getattr(config, 'ph_protonate', True)) else 'ph_enumerated'
                _auth, _allowed = freeze_prepared_state_authority(
                    _in_smi, regime=_regime,
                    # the ACTUAL experimental pH range is passed in
                    # instead of the old hardcoded 7.2-7.6 defaults.
                    ph_min=max(0.0, float(getattr(config, 'experimental_ph', 7.4))
                               - float(getattr(config, 'ph_tolerance', 0.2))),
                    ph_max=float(getattr(config, 'experimental_ph', 7.4))
                           + float(getattr(config, 'ph_tolerance', 0.2)))
                # R56/E01: record the declared input file hashes at seal time and
                # bind the ACTUAL engine ligand/receptor hashes after preparation
                # (see engine_inputs_actual binding below); an empty engine_inputs
                # is no longer acceptable proof.
                _declared_inputs = {}
                for _k in ('ligand_input', 'receptor_input'):
                    _p = kwargs.get(_k)
                    if _p and Path(str(_p)).is_file():
                        _declared_inputs[_k] = hashlib.sha256(Path(str(_p)).read_bytes()).hexdigest()
                # fallback: study already carries the input file hashes
                for _k, _sk in (('input_ligand', 'input_ligand_sha256'),
                                ('input_receptor', 'input_receptor_sha256')):
                    if _k not in _declared_inputs and study.get(_sk):
                        _declared_inputs[_k] = study[_sk]
                save_prepared_state_manifest(
                    self.service.work_dir / 'prepared_state_authority.json', _auth,
                    engine_inputs=_declared_inputs, receptor_sha256=study.get('input_receptor_sha256'))
                study['prepared_state_authority_sha256'] = _auth['authority_sha256']
                study['prepared_state_declared_inputs'] = _declared_inputs
                self._prepared_state_allowed = _allowed
                self._prepared_state_authority = _auth
            else:
                study['prepared_state_authority_error'] = 'no_smiles_input_available'
        except Exception as _auth_exc:
            study['prepared_state_authority_error'] = str(_auth_exc)[:150]
        from app.modules.benchmark import stage_checkpoints
        stage_keys = stage_checkpoints.compute_stage_keys(study, config)
        attempt_id = f"R51-{study['study_id'][:12]}"
        if resume:
            if stage_checkpoints.all_complete(self.service.work_dir, stage_keys):
                return stage_checkpoints.load_completed_result(self.service.work_dir)
            raise ValueError("resume_checkpoints_incomplete_or_mismatched")
        # No run from a previous attempt may fill a failed new study's ledger.
        previous = self.service.work_dir / "sampling_runs.json"
        if previous.exists():
            history = self.service.work_dir / "ledger_history"
            history.mkdir(exist_ok=True)
            shutil.copyfile(previous, history / (hashlib.sha256(previous.read_bytes()).hexdigest()+".json"))
        previous.write_text("[]")
        # N01/S03: real resource accounting (user+system CPU, wall, peak RSS).
        import resource as _res
        _t0 = time.monotonic()
        _ru0 = _res.getrusage(_res.RUSAGE_SELF).ru_utime + _res.getrusage(_res.RUSAGE_SELF).ru_stime
        _rss0 = _res.getrusage(_res.RUSAGE_SELF).ru_maxrss
        _routing = study.get('routing') or {}
        _decision_path = Path(_routing.get('directory') or '') / 'routing_decision.json'
        _selected = None
        if _decision_path.is_file():
            try:
                _selected = json.loads(_decision_path.read_text()).get('selected_recipe')
            except Exception:
                _selected = None
        if _selected == 'prepare_then_decide':
            # the plan says this system must be prepared or refused BEFORE any engine;
            # it must not silently become a classical run
            _plan = json.loads((Path(_routing.get('directory')) / 'method_plan.json').read_text())
            _why = sorted(set((_plan.get('blockers') or {}).get('classical', []) +
                              (_plan.get('blockers') or {}).get('structural', [])))
            study['execution_plan']['actual'] = {'engine_selection_reason': 'prepare_then_decide',
                                                 'classical_docking_calls': 0,
                                                 'joint_calls': 0, 'blockers': _why}
            (self.service.work_dir / 'research_study.json').write_text(
                json.dumps(study, ensure_ascii=False, indent=2))
            raise ValueError('input_requires_preparation:' + ','.join(_why or ['unspecified']))
        if _selected == 'structural_template' and getattr(config, 'structural_only', False):
            study['execution_plan']['actual'] = {'engine_selection_reason': 'input_routing_structural_only',
                                                 'classical_docking_calls': 0}
            _lig_smi = (kwargs.get('ligand_input') if kwargs.get('ligand_is_smiles') else None)
            _structural = self.run_structural_only(config, kwargs['receptor_pdb_path'], _lig_smi)
            if _structural is not None:
                return _structural
            # declared fallback: the structural recipe failed technically, so the
            # classical recipe runs now and the switch is recorded.  The residual joint
            # options MUST be cleared, otherwise the pipeline would start the structural
            # branch a second time after the classical run.
            study.setdefault('execution_plan', {}).setdefault('actual', {})['fallback'] = {
                'from': 'structural_template', 'to': 'classical_core',
                'reason': 'joint_runtime_technical_failure',
                'joint_options_cleared': True}
            config.structural_only = False
            config.joint_prediction_options = None
            (self.service.work_dir / 'research_study.json').write_text(
                json.dumps(study, ensure_ascii=False, indent=2))
        try:
            result = self.service.run_complete_docking(**kwargs)
        except Exception as exc:
            stage_checkpoints.write_stage(self.service.work_dir, "search", stage_keys["search"],
                                          "failed", attempt_id, detail={"error": str(exc)})
            try:
                import resource as _resf
                _ruf = _resf.getrusage(_resf.RUSAGE_SELF)
                _rcf = _resf.getrusage(_resf.RUSAGE_CHILDREN)
                (self.service.work_dir / "resource_usage_final.json").write_text(json.dumps({
                    "attempt_id": attempt_id, "tag": "failed_during_search",
                    "cpu_user_system_h": round((_ruf.ru_utime + _ruf.ru_stime
                                                + _rcf.ru_utime + _rcf.ru_stime) / 3600.0, 4),
                    "error": str(exc)[:200]}, indent=1))
            except Exception:
                pass
            raise
        _ru1 = _res.getrusage(_res.RUSAGE_SELF).ru_utime + _res.getrusage(_res.RUSAGE_SELF).ru_stime
        (self.service.work_dir / "resource_usage.json").write_text(json.dumps({
            "attempt_id": attempt_id, "cpu_user_system_h": round((_ru1 - _ru0) / 3600.0, 4),
            "wall_s": round(time.monotonic() - _t0, 1),
            "peak_rss_mb": round(_res.getrusage(_res.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "peak_rss_start_mb": round(_rss0 / 1024.0, 1)}, indent=1))
        # C00: bind the actual engine/selector chosen during execution into the
        # sealed plan.  Ordinary and glue routes must not be guessed after the
        # fact from result contents.
        try:
            _engines = sorted({(p.interaction_summary or {}).get('execution_engine')
                               for p in result.poses} - {None, 'unknown'})
            _prev_actual = dict(study['execution_plan'].get('actual') or {})
            _ledger = self.service.work_dir / 'sampling_runs.json'
            try:
                _runs = len(json.loads(_ledger.read_text())) if _ledger.is_file() else 0
            except Exception:
                _runs = 0
            study['execution_plan']['actual'] = {**_prev_actual,
                'classical_docking_calls': _runs,
                # count ATTEMPTED joint calls (including failed ones): a failed
                # structural attempt is still a call that happened
                'joint_calls': len(list((self.service.work_dir / 'joint_predictions').glob('*')))
                               if (self.service.work_dir / 'joint_predictions').is_dir() else 0,
                'joint_records_in_result': len(((result.method_evidence or {}).get('records') or [])),
                'selector_id': getattr(config, 'selector_id', None),
                'engine_selection_reason': getattr(config, 'engine_selection_reason', None),
                'engines': _engines,
                'n_poses': len(result.poses),
                'status': 'bound_after_search',
            }
            (self.service.work_dir / 'execution_plan.json').write_text(
                json.dumps(study['execution_plan'], ensure_ascii=False, indent=2))
            study['execution_plan_sha256'] = hashlib.sha256(json.dumps(
                study['execution_plan'], sort_keys=True, ensure_ascii=False,
                default=str).encode()).hexdigest()
            (self.service.work_dir / 'research_study.json').write_text(
                json.dumps(study, ensure_ascii=False, indent=2))
        except Exception as _plan_exc:
            logger.warning(f"execution plan binding failed: {_plan_exc}")
        prepared = getattr(self.service, "prepared_receptor_pdb_path", None)
        preparation_artifacts = stage_checkpoints.artifact_hashes(
            self.service.work_dir,
            [name for name in ("prepared_receptor.pdb", "receptor_preparation_manifest.json") if (self.service.work_dir / name).is_file()])
        if prepared and Path(prepared).is_file():
            preparation_artifacts["prepared_receptor.pdb"] = hashlib.sha256(Path(prepared).read_bytes()).hexdigest()
        stage_checkpoints.write_stage(self.service.work_dir, "preparation", stage_keys["preparation"],
                                      "ok", attempt_id, artifacts=preparation_artifacts)
        ledger = self.service.work_dir / "sampling_runs.json"
        run_rows = json.loads(ledger.read_text()) if ledger.is_file() else []
        stage_checkpoints.write_stage(
            self.service.work_dir, "search", stage_keys["search"], "ok", attempt_id,
            artifacts=stage_checkpoints.artifact_hashes(self.service.work_dir, ["sampling_runs.json", "sampling_budget.json"]),
            detail={"n_runs": len(run_rows)})
        # R56/E01 (F06): meter the OWNED process tree (SELF + harvested
        # CHILDREN) from preparation to final export and write the terminal
        # resource record in a finally block - failures cost budget too.
        def _write_final_resource(tag: str) -> None:
            try:
                import resource as _res2
                _ru = _res2.getrusage(_res2.RUSAGE_SELF)
                _rc = _res2.getrusage(_res2.RUSAGE_CHILDREN)
                (self.service.work_dir / "resource_usage_final.json").write_text(json.dumps({
                    "attempt_id": attempt_id, "tag": tag,
                    "cpu_user_system_h": round((_ru.ru_utime + _ru.ru_stime
                                                + _rc.ru_utime + _rc.ru_stime) / 3600.0, 4),
                    "accounting": "process-tree SELF+harvested CHILDREN user+system; wall never cpu_s",
                    "wall_s": round(time.monotonic() - _t0, 1),
                    "peak_rss_mb": round(_ru.ru_maxrss / 1024.0, 1)}, indent=1))
            except Exception:
                pass

        try:
            (self.service.work_dir / "result_pre_finalize.json").write_text(
                json.dumps(asdict(result), ensure_ascii=False, default=str))
            stage_checkpoints.write_stage(
                self.service.work_dir, "scoring", stage_keys["scoring"], "ok", attempt_id,
                artifacts=stage_checkpoints.artifact_hashes(self.service.work_dir, ["result_pre_finalize.json"]),
                detail={"n_poses": len(result.poses), "success": bool(result.success)})
            # R56/E01: bind ACTUAL engine input hashes (from execution.json files
            # written at launch) into the sealed manifest as a later record.
            try:
                _mf = self.service.work_dir / 'prepared_state_authority.json'
                if _mf.is_file():
                    _m = json.loads(_mf.read_text())
                    _actual = {}
                    for _ej in sorted(self.service.work_dir.glob('**/execution.json')):
                        try:
                            _e = json.loads(_ej.read_text())
                            _actual[str(_ej.relative_to(self.service.work_dir))] = {
                                'engine_ligand_sha256': _e.get('engine_ligand_sha256'),
                                'engine_receptor_sha256': _e.get('engine_receptor_sha256'),
                                'binary_sha256': _e.get('binary_sha256'), 'command': _e.get('command')}
                        except Exception:
                            continue
                    if _actual:
                        _m['engine_inputs_actual'] = _actual
                        _m['engine_inputs_bound_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
                        _mf.write_text(json.dumps(_m, ensure_ascii=False, indent=1))
            except Exception as _bind_exc:
                logger.warning(f"engine input binding failed: {_bind_exc}")
            if config.joint_prediction_options:
                result.method_evidence = self.run_joint_predictions(
                    result, config, getattr(self.service, 'prepared_receptor_pdb_path', None) or kwargs["receptor_pdb_path"])
            # C00/C01: bind the selector to the ACTUAL executed engine before
            # finalize.  The run_docking config is a separate object, so an
            # 'auto' selector would otherwise reach finalize unresolved.
            if str(getattr(config, 'selector_id', '') or '') in ('', 'auto'):
                _engines = {(p.interaction_summary or {}).get('execution_engine')
                            for p in result.poses}
                _engines.discard(None); _engines.discard('unknown')
                if _engines == {'vina'}:
                    config.selector_id = 'vina_energy_v1'
                    config.engine_selection_reason = 'actual_engine_vina'
                else:
                    config.selector_id = 'r4_cnn_v1'
                    config.engine_selection_reason = 'actual_engine_gnina_or_mixed'
            if not defer_finalization:
                self.finalize(result, config)
                decision = result.research_decision or {}
                stage_checkpoints.write_stage(
                    self.service.work_dir, "finalize", stage_keys["finalize"], "ok", attempt_id,
                    artifacts=stage_checkpoints.artifact_hashes(self.service.work_dir, ["research_latest.json", "result.json"]),
                    detail={"decision_id": decision.get("decision_id"),
                            "primary_candidate_id": decision.get("primary_candidate_id")})
            _write_final_resource("completed_to_final_export")
            return result
        except Exception:
            _write_final_resource("failed_before_final_export")
            raise

    def run_joint_predictions(self, result, config, receptor):
        """Apply an explicitly budgeted method to every attempted chemical state."""
        from app.services.boltz_docking import BoltzDockingAdapter
        from app.services.protenix_docking import ProtenixDockingAdapter
        options = dict(config.joint_prediction_options)
        methods = options.pop("methods", ["boltz2"])
        if (not isinstance(methods, list) or not methods or len(set(methods)) != len(methods)
                or set(methods) - {"boltz2", "protenix_v1", "protenix_v2"}):
            raise ValueError("unsupported_joint_prediction_methods")
        allowed = {"chain_id", "chain_ids", "msa_path", "msa_paths", "paired_msa_paths",
                   "template_specs", "template_cutoff_date", "single_sequence", "samples", "seed", "gpu", "sampling_steps"}
        allowed.add("context_entity_specs")
        if set(options) - allowed:
            raise ValueError("unsupported_joint_prediction_options")
        ledger = self.service.work_dir / "sampling_runs.json"
        states = sorted({json.loads(row["condition"][0])[0] for row in json.loads(ledger.read_text())}) if ledger.exists() else []
        record = {"method": methods[0] if len(methods) == 1 else "multiple", "requested_methods": methods,
                  "selection_role": "supplementary_candidates", "requested_states": states,
                  "state_count": len(states), "records": [], "status": "running"}
        for method in methods:
            adapter = (BoltzDockingAdapter(self.service.work_dir / "joint_predictions") if method == "boltz2" else
                       ProtenixDockingAdapter(self.service.work_dir / "joint_predictions", method=method))
            for smiles in states:
                try:
                    effective_options = dict(options)
                    if method != 'boltz2' and ({'template_specs', 'template_cutoff_date', 'context_entity_specs'} & set(effective_options)):
                        raise ValueError('structure_templates_and_context_entities_currently_validated_for_boltz2_only')
                    if not {'chain_id', 'chain_ids'} & set(effective_options):
                        from Bio.PDB import PDBParser
                        structure = PDBParser(QUIET=True).get_structure('prepared_joint_input', str(receptor))
                        if len(structure) != 1:
                            raise ValueError('explicit_single_receptor_model_required')
                        effective_options['chain_ids'] = [c.id for c in structure[0]
                            if any(r.id[0] == ' ' for r in c)]
                    output = adapter.run(receptor, smiles, config, **effective_options)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    output = {"status":"failed", "error":str(exc), "candidates":[], "samples":options.get("samples",5),
                              "msa_mode":"single_sequence" if options.get("single_sequence") else "local_msa"}
                output["method"] = method
                output["chemical_state_smiles"] = smiles
                record["records"].append(output)
                (self.service.work_dir / "method_evidence.json").write_text(json.dumps(record, indent=2))
        record["status"] = ("completed" if states and all(r["status"] == "completed" for r in record["records"])
                            else "incomplete")
        if result is not None:
            try:
                self.build_supplementary_candidates(result, record, config, receptor)
            except Exception as exc:  # noqa: BLE001
                # the supplementary arm must never break the core delivery
                record["supplementary_error"] = f'{type(exc).__name__}: {exc}'[:300]
                result.supplementary_candidates = []
        (self.service.work_dir / "method_evidence.json").write_text(json.dumps(record, indent=2))
        return record

    def _supplementary_identity(self, sdf_text, declared_smiles, sdf_sha256):
        """Chemical identity measured on the FINAL SDF, not asserted from a string."""
        from rdkit import Chem
        block = (sdf_text or '').split('$$$$')[0].rstrip()
        mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=True)
        if mol is None:
            return {'status': 'unparsable_final_sdf', 'checked_on_sdf_sha256': sdf_sha256}
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        got = Chem.MolToSmiles(mol, isomericSmiles=True)
        want_mol = Chem.MolFromSmiles(declared_smiles) if declared_smiles else None
        want = Chem.MolToSmiles(want_mol, isomericSmiles=True) if want_mol is not None else None
        if want is None:
            return {'status': 'declared_state_unparsable', 'checked_on_sdf_sha256': sdf_sha256,
                    'canonical_smiles': got}
        return {'status': 'pass' if got == want else 'fail',
                'checked_on_sdf_sha256': sdf_sha256,
                'canonical_smiles': got, 'declared_canonical_smiles': want,
                'comparison': 'canonical isomeric SMILES of the final SDF vs the declared state'}

    def _supplementary_authority(self, smiles, policy, prepared_state_id, *, observed_smiles=None):
        """Prepared-state authority: membership in the SEALED allowed set, not a hash.

        ``prepared_state_id_for`` only canonicalises an identity; a non-empty hash does
        not show that this state was authorised for this task.  The candidate is
        certified against the sealed allowed set and the same parent-skeleton rule the
        classical path uses, with the observed (final SDF) and declared SMILES.
        """
        if policy is None:
            return {'certified': False, 'reason': 'identity_policy_missing'}
        if not prepared_state_id:
            return {'certified': False, 'reason': 'prepared_state_id_unresolved'}
        manifest, allowed, _policy, _ligands = self.prepared_context()
        if not allowed:
            return {'certified': False, 'reason': 'sealed_allowed_states_unavailable'}
        try:
            from app.modules.preparation.prepared_state_authority import certify_candidate_identity
            verdict = certify_candidate_identity(observed_smiles or smiles, smiles, set(allowed),
                                                 input_smiles=smiles, policy=policy)
        except Exception as exc:  # noqa: BLE001
            return {'certified': False, 'reason': f'certification_error:{type(exc).__name__}'}
        layers = verdict.get('layers') if isinstance(verdict, dict) else None
        ok = bool(verdict.get('certified')) if isinstance(verdict, dict) else False
        return {'certified': ok, 'prepared_state_id': prepared_state_id,
                'policy_sha256': (policy or {}).get('policy_sha256'),
                'allowed_state_count': len(allowed), 'layers': layers,
                'reason': None if ok else (verdict.get('reason') if isinstance(verdict, dict) else 'not_certified'),
                'source': 'prepared_state_authority.certify_candidate_identity'}

    def _supplementary_registration(self, run_dir):
        """Run registration: the attempt directory and its method record must exist."""
        if not run_dir:
            return {'registered': False, 'reason': 'run_directory_missing'}
        method = Path(run_dir) / 'method.json'
        if not method.is_file():
            return {'registered': False, 'reason': 'method_record_missing', 'run_id': str(run_dir)}
        return {'registered': True, 'run_id': str(run_dir),
                'method_record_sha256': hashlib.sha256(method.read_bytes()).hexdigest()}

    def _original_receptor_validation(self, config, record, candidate, out_dir):
        """Validate a projected pose on the ORIGINAL experimental receptor.

        The predicted complex is mapped onto the source receptor by the protein-CA
        transform, so the ligand is already in the source frame; this check is what
        decides whether the candidate may be called a source-receptor hypothesis.
        The site and the component applicability come from the adapter record and
        are never rebuilt from a default config.
        """
        from types import SimpleNamespace
        from dataclasses import replace
        site = record.get('declared_site') or {}
        if not site.get('center'):
            return {'status': 'unknown', 'reason': 'declared_site_box_required'}
        sdf = Path(candidate['sdf_path']).read_text()
        receptor = record.get('source_receptor_path')
        if not receptor or not Path(receptor).is_file():
            return {'status': 'unknown', 'reason': 'source_receptor_unavailable'}
        cfg = replace(config,
                      center_x=site['center'][0], center_y=site['center'][1], center_z=site['center'][2],
                      size_x=site['size'][0], size_y=site['size'][1], size_z=site['size'][2],
                      system_class=record.get('system_applicability', config.system_class))
        pose = SimpleNamespace(sdf_content=sdf, pdbqt_content='', interaction_summary={
            'ligand_microstate': {'smiles': record.get('chemical_state_smiles')},
            'receptor_conformation': {
                'status': 'ready', 'mode': 'joint_prediction',
                'pose_sdf_sha256': hashlib.sha256(sdf.encode()).hexdigest(),
                'pdb_path': receptor,
                'pdb_sha256': hashlib.sha256(Path(receptor).read_bytes()).hexdigest()}})
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            validate_poses([pose], None, cfg, out_dir)
        except Exception as exc:  # noqa: BLE001
            return {'status': 'unknown', 'reason': f'{type(exc).__name__}: {exc}'[:200]}
        pv = pose.interaction_summary.get('physical_validation') or {}
        return {'status': pv.get('status'),
                'checks': pv.get('checks'),
                'system_applicability': record.get('system_applicability'),
                'receptor': 'original_experimental',
                'receptor_sha256': hashlib.sha256(Path(receptor).read_bytes()).hexdigest(),
                'declared_site': site,
                'artifacts_directory': pv.get('artifacts_directory')}

    def build_supplementary_candidates(self, result, record, config, receptor):
        """Turn completed joint predictions into formally described candidates.

        The core decision is untouched: these entries live in their own section, are
        ranked inside a chemical state by the frozen confidence order, and state
        explicitly which receptor they were validated on.  Each carries its own run,
        state, parent, identity and authority so it can be exported and audited
        without borrowing the classical arm's registration.
        """
        from app.modules.preparation.state_identity import chemical_state_id as _csid
        from app.modules.preparation.prepared_state_authority import prepared_state_id_for
        policy = getattr(config, 'identity_policy', None)
        entries, per_state = [], {}
        for run_index, run in enumerate(record.get('records') or []):
            if run.get('status') != 'completed':
                continue
            smiles = run.get('chemical_state_smiles')
            state_id = _csid(smiles, policy=policy) if smiles else None
            prepared_state_id = prepared_state_id_for(smiles, policy=policy) if (
                smiles and policy is not None) else None
            eligible = [c for c in (run.get('candidates') or [])
                        if c.get('selection_status') == 'supplementary_method_candidate']
            eligible.sort(key=lambda c: (-float((c.get('confidence') or {}).get('ligand_iptm')
                                               or (c.get('confidence') or {}).get('iptm') or 0.0),
                                         str(c.get('model'))))
            for rank, candidate in enumerate(eligible):
                sdf_text = Path(candidate['sdf_path']).read_text()
                sdf_sha256 = hashlib.sha256(sdf_text.encode()).hexdigest()
                candidate_id = hashlib.sha256(
                    (sdf_text + '|' + str(smiles) + '|' + str(candidate.get('receptor_sha256'))
                     + '|joint_prediction').encode()).hexdigest()
                original = self._original_receptor_validation(
                    config, run, candidate,
                    Path(self.service.work_dir) / 'supplementary_validation' / str(run_index) / candidate['model'])
                entry = {
                    'candidate_id': candidate_id,
                    'chemical_state_id': state_id,
                    'prepared_state_id': prepared_state_id,
                    'chemical_state_smiles': smiles,
                    'method': run.get('method', 'boltz2'),
                    'run_id': run.get('artifact_directory'),
                    'parent': {'source': 'joint_prediction', 'artifact_directory': run.get('artifact_directory'),
                               'model': candidate.get('model'),
                               'raw_complex_sha256': candidate.get('raw_complex_sha256')},
                    'frame': candidate.get('frame'),
                    'receptor_scope': 'predicted_own_receptor',
                    'own_receptor': {'path': candidate.get('receptor_path'),
                                     'sha256': candidate.get('receptor_sha256')},
                    'source_receptor': {'path': run.get('source_receptor_path'),
                                        'sha256': run.get('source_receptor_sha256')},
                    'system_applicability': run.get('system_applicability'),
                    'declared_site': run.get('declared_site'),
                    'confidence': candidate.get('confidence'),
                    'confidence_scope': candidate.get('confidence_scope'),
                    'own_receptor_validation': {
                        'status': (candidate.get('physical_validation') or {}).get('status'),
                        'blockers': candidate.get('physical_blockers') or []},
                    'context_validation': candidate.get('context_validation'),
                    'context_blockers': candidate.get('context_blockers') or [],
                    'component_roles': run.get('context_entities') or [],
                    'original_receptor_validation': original,
                    'pose_sdf_sha256': sdf_sha256,
                    'identity': self._supplementary_identity(sdf_text, smiles, sdf_sha256),
                    'authority': self._supplementary_authority(
                        smiles, policy, prepared_state_id,
                        observed_smiles=(self._supplementary_identity(sdf_text, smiles, sdf_sha256)
                                         or {}).get('canonical_smiles')),
                    'run_registration': self._supplementary_registration(run.get('artifact_directory')),
                    'role': 'enhancement_primary' if rank == 0 else 'enhancement_alternate',
                    'rank_in_state': rank + 1,
                    'eligible_as_delivery': (
                        original.get('status') == 'pass'
                        and not (candidate.get('physical_blockers') or [])
                        and ((candidate.get('context_validation') or {}).get('status') in (None, 'pass'))),
                    'sdf_path': candidate.get('sdf_path'),
                }
                entries.append(entry)
                per_state.setdefault(state_id, []).append(entry)
        # formal qualification is decided by the arbitration contract on the final
        # evidence, not by the physical flags alone
        from app.modules.analysis.enhancement_arbitration import _formal_pass
        for entry in entries:
            ok, why = _formal_pass(entry)
            entry['formally_qualified'] = bool(ok)
            entry['formal_rejection'] = why
            entry['qualification_scope'] = ('formal product qualification on the original receptor'
                                            if ok else 'conditional hypothesis')
        # select on the FULL frozen order first, then limit stored alternates
        from app.modules.analysis.supplementary_selection import select_state_primaries
        kept, selected, selection_audit = select_state_primaries(
            entries, max_alternates=2)
        record['supplementary_candidates'] = kept
        record['state_selection'] = selection_audit
        record['state_primaries'] = {state: entry['candidate_id']
                                     for state, entry in selected.items()}
        record['supplementary_policy'] = {
            'core_primary_replaced': False,
            'one_primary_per_state': True,
            'max_alternates_per_state': 2,
            'primary_selection_scope': 'first_formally_qualified_in_full_frozen_order',
            'truncation_after_selection': True,
            'delivery_requires_original_receptor_pass': True,
            'local_optimisation_cannot_substitute': True,
        }
        result.supplementary_candidates = kept
        return kept

    def run_structural_only(self, config, receptor_pdb, declared_smiles):
        """Execute ONLY the structural recipe (no classical docking).

        The declared states come from the sealed pre-engine authority, never from
        ``sampling_runs.json``: this path must work when the classical engine has
        not run at all.  Delivery uses an explicit method contract - the model
        confidence is a ranking signal inside the structural arm and is never
        written as a docking energy.
        """
        import json as _json
        from app.services.boltz_docking import (POLYMER_MODIFICATION_PARENTS, BoltzDockingAdapter,
                                                classify_omitted_components,
                                                omitted_prediction_components)
        from app.services.docking_service import DockingConfig, DockingPose, DockingResult
        from app.modules.preparation.state_identity import chemical_state_id

        manifest, allowed, policy, _ligands = self.prepared_context()
        # the identity policy is the sealed one, exactly as the classical path uses it
        if policy is not None:
            config.identity_policy = policy
            config.identity_policy_sha256 = (policy or {}).get('policy_sha256')
            config.prepared_state_authority_sha256 = (manifest or {}).get('authority_sha256')
        states = sorted(allowed) if allowed else ([declared_smiles] if declared_smiles else [])
        # The sealed authority lists canonical SMILES; selection and decisions are
        # keyed by the chemical state id.  Map once, the same way the adapter does.
        from app.modules.analysis.supplementary_selection import declared_state_ids
        declared_ids = declared_state_ids(states, policy)
        receptor = Path(receptor_pdb)
        box = {'center_x': config.center_x, 'center_y': config.center_y, 'center_z': config.center_z,
               'size_x': config.size_x, 'size_y': config.size_y, 'size_z': config.size_z}
        # optional context entities for essential components (no invented coordinates)
        omitted = omitted_prediction_components(receptor)
        essential, _removable = classify_omitted_components(omitted, config)
        if len(essential) > 16:
            # an explicit boundary, never a silent truncation
            raise ValueError(f'essential_components_exceed_context_limit:{len(essential)}')
        # every protein chain of THIS receptor, by its real chain id
        from Bio.PDB import PDBParser as _PDBParser
        _structure = _PDBParser(QUIET=True).get_structure('routing_input', str(receptor))
        # Functional role and position constraint come from the INPUT receptor:
        # a protein donor shell makes an alkali ion position-constrained, a
        # transition metal is never demoted to an exchangeable salt, and a
        # multi-atom CCD entity is a cofactor.  Explicit declarations must carry
        # their own evidence and can only tighten (never loosen) the role.
        from app.modules.analysis.metal_context_validation import (
            classify_context_entity, source_donor_evidence)
        _declarations = getattr(config, 'component_position_declarations', None) or {}
        _salt_names = {'NA', 'K', 'CL', 'BR', 'IOD', 'LI', 'CS', 'RB', 'F'}
        specs, role_audit = [], []
        for row in essential:
            name = str(row['residue_name']).upper()
            if row.get('entity_class') == 'polymer_modification':
                # covalently represented through the protein sequence, never a free context entity
                continue
            source_residue = None
            if row['chain'] in _structure[0]:
                source_residue = next((r for r in _structure[0][row['chain']]
                                       if r.id[1] == int(row['number'])
                                       and r.id[2] == (row['insertion_code'] or ' ')
                                       and r.resname == name), None)
            source_atoms = ([a for a in source_residue.get_atoms()
                             if str(a.element).strip().upper() != 'H']
                            if source_residue is not None else [])
            base = {'ccd': name, 'source_chain': row['chain'], 'residue_number': int(row['number']),
                    'source_insertion_code': row['insertion_code'] or ' ',
                    'source_id': f"{row['chain']}:{row['number']}",
                    'source_elements': sorted(str(a.element).strip().upper() for a in source_atoms),
                    'source_atom_count': len(source_atoms),
                    'requires_fixed_position': False}
            evidence = source_donor_evidence(_structure, base)
            entity_class, class_evidence = classify_context_entity(base, evidence)
            declaration = _declarations.get(f"{row['chain']}:{row['number']}") or {}
            if declaration and not declaration.get('evidence'):
                raise ValueError('component_position_declaration_requires_evidence')
            inventory_class = row.get('entity_class')
            requires_fixed = bool(declaration.get('fixed')) or entity_class in {
                'coordination_metal', 'position_constrained_ion'}
            if declaration.get('fixed') and entity_class == 'salt_or_halide_ion':
                entity_class = 'position_constrained_ion'
            # the validator re-derives the class from elements; this field carries the
            # input-side functional evidence forward into the record
            if inventory_class in ('metal_cluster', 'metallo_organic'):
                entity_class = inventory_class
            elif inventory_class in ('organic_entity', 'unknown_single_atom'):
                entity_class = 'evidence_pending'
            if entity_class in ('cofactor_or_prosthetic', 'metal_cluster', 'metallo_organic',
                                'evidence_pending') or inventory_class in (
                    'metal_cluster', 'metallo_organic', 'organic_entity', 'unknown_single_atom'):
                role = 'cofactor'
            elif name in _salt_names:
                role = 'ion'
            else:
                role = 'metal'
            specs.append({'ccd': name, 'source_chain': row['chain'], 'residue_number': int(row['number']),
                          'insertion_code': row['insertion_code'] or ' ',
                          'source_id': f"{row['chain']}:{row['number']}", 'role': role,
                          'functional_role': entity_class,
                          'requires_fixed_position': requires_fixed,
                          'role_evidence': {**class_evidence,
                                            'input_declaration': declaration or None}})
            role_audit.append({'source_id': f"{row['chain']}:{row['number']}", 'ccd': name,
                               'role': role, 'functional_role': entity_class,
                               'requires_fixed_position': requires_fixed,
                               'input_donor_evidence': evidence,
                               'input_declaration': declaration or None,
                               'source_coordinates_used_for_inference': False})
        chains = [c.id for c in _structure[0] if any(r.id[0] == ' ' for r in c)]
        # A protein-only template is derived from the input receptor: the raw file
        # may contain crystallization additives or caps (e.g. ACE), and the template
        # sanitiser correctly refuses non-protein residues.  The original receptor
        # is still the validation/context source; this copy conditions the fold only.
        _template_dir = self.service.work_dir / 'structural_templates'
        _template_dir.mkdir(exist_ok=True)
        _receptor_lines = receptor.read_text(errors='ignore').splitlines()
        template = []
        for chain in chains:
            _chain_lines = [line for line in _receptor_lines
                            if line.startswith(('ATOM  ', 'HETATM'))
                            and line[21:22] == chain]
            _protein_only = [line for line in _chain_lines if line.startswith('ATOM  ')]
            if not _protein_only:
                continue
            _template_path = _template_dir / f'template_chain_{chain}.pdb'
            _template_path.write_text('\n'.join(_protein_only) + '\nTER\nEND\n')
            template.append({'path': str(_template_path), 'query_chain': chain,
                             'template_chain': chain,
                             'source_id': f'user_input_receptor:{chain}',
                             'release_date': time.strftime('%Y-%m-%d'),
                             'role': 'provided_receptor_structure'})
        if not template:
            raise ValueError('structural_template_requires_protein_atoms')
        # the budget comes from the sealed plan, never from a hard-coded default
        _plan_path = self.service.work_dir / 'routing' / 'method_plan.json'
        _budget = {'samples': 5, 'sampling_steps': 200, 'seed': 20261105}
        if _plan_path.is_file():
            _budget = (json.loads(_plan_path.read_text()).get('prediction_budget') or _budget)
        adapter = BoltzDockingAdapter(self.service.work_dir / 'joint_predictions')
        record = {'schema_version': '1.0', 'method': 'boltz2', 'selection_role': 'structural_only',
                  'records': [], 'status': 'running', 'declared_states': states,
                  'declared_state_ids': declared_ids,
                  'component_roles': role_audit,
                  'component_role_policy': 'input_receptor_evidence_v1',
                  'prediction_budget': _budget}
        for smiles in states:
            kwargs = dict(samples=int(_budget.get('samples', 5)),
                          sampling_steps=int(_budget.get('sampling_steps', 200)),
                          seed=int(_budget.get('seed', 20261105)),
                          gpu=int(os.environ.get('AGRODOCK_BOLTZ_GPU', '1')),
                          box=box, box_source=getattr(config, 'box_source', None) or 'declared_site',
                          template_specs=template, template_cutoff_date=time.strftime('%Y-%m-%d'),
                          template_source='user_input_experimental_receptor')
            if len(chains) > 1:
                # a multi-chain receptor is modelled as the real assembly; the
                # single-chain default would silently truncate every other chain
                kwargs['chain_ids'] = chains
            if specs:
                kwargs['context_entity_specs'] = specs
            _mods = {line[17:20].strip().upper() for line in receptor.read_text(errors='ignore').splitlines()
                     if line.startswith(('ATOM  ', 'HETATM'))}
            # The allow-list is the adapter's own lossless table, not a second
            # hand-kept copy: MSE (and any future entry) must open the modification
            # path by construction, otherwise the sequence is refused as
            # noncanonical while the CCD is in fact representable.
            if _mods & set(POLYMER_MODIFICATION_PARENTS):
                kwargs['allow_polymer_modifications'] = True
            try:
                # S1 semantics: single sequence + the provided protein-only template
                out = adapter.run(receptor, smiles, config, single_sequence=True, **kwargs)
            except Exception as exc:  # noqa: BLE001
                out = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'[:300], 'candidates': []}
            if out.get('status') == 'failed' and not out.get('failure_class'):
                # the adapter catches its own errors, so classify AFTER the call:
                # environment/runtime faults may fall back, everything else is a
                # typed boundary (wrong parameters, unsupported chemistry, template
                # refusal) and must not be relabelled as a runtime failure
                err = str(out.get('error') or '')
                runtime = any(err.startswith(prefix) for prefix in
                              ('FileNotFoundError', 'OSError', 'PermissionError', 'TimeoutExpired',
                               'CalledProcessError', 'RuntimeError', 'MemoryError'))
                out['failure_class'] = 'runtime_environment' if runtime else 'input_or_support_boundary'
            out['chemical_state_smiles'] = smiles
            out['method'] = 'boltz2'
            record['records'].append(out)
        record['status'] = ('completed' if record['records'] and
                            all(r.get('status') == 'completed' for r in record['records']) else 'incomplete')

        result = DockingResult(success=False, poses=[], log_content='structural_only')
        result.method_evidence = record
        entries = self.build_supplementary_candidates(result, record, config, receptor)

        by_id = {entry['candidate_id']: entry for entry in entries}
        chosen = {}
        for state_id in declared_ids:
            candidate_id = (record.get('state_primaries') or {}).get(state_id)
            if candidate_id and candidate_id in by_id:
                chosen[state_id] = by_id[candidate_id]
        poses, rows = [], []
        for index, (state, entry) in enumerate(chosen.items(), 1):
            sdf = Path(entry['sdf_path']).read_text()
            summary = {'source': 'joint_prediction', 'score_scope': 'model_confidence_not_energy',
                       'ligand_microstate': {'smiles': entry.get('chemical_state_smiles'),
                                             'chemical_state_id': state},
                       'research_candidate_id': entry['candidate_id'],
                       'delivery_status': 'qualified_candidate',
                       'receptor_conformation': {'status': 'ready', 'mode': 'joint_prediction',
                                                 'pose_sdf_sha256': hashlib.sha256(sdf.encode()).hexdigest(),
                                                 'pdb_path': entry['own_receptor']['path'],
                                                 'pdb_sha256': entry['own_receptor']['sha256']},
                       'physical_validation': entry.get('original_receptor_validation'),
                       'method_contract': 'structural-confidence-not-energy-v1'}
            poses.append(DockingPose(mode=index, affinity=None, rmsd_lb=0.0, rmsd_ub=0.0,
                                     pdbqt_content='', sdf_content=sdf, interaction_summary=summary))
            rows.append({'candidate_id': entry['candidate_id'], 'rank': index,
                         'chemical_state_id': state, 'prepared_state_id': entry.get('prepared_state_id'),
                         'identity': entry.get('identity'), 'authority': entry.get('authority'),
                         'score': None, 'score_scope': 'model_confidence_not_energy',
                         'physical_status': 'eligible', 'blockers': [],
                         'validation': entry.get('original_receptor_validation'),
                         'delivery_status': 'qualified_candidate'})
        result.poses = poses
        result.success = bool(poses)
        # Cross-state semantics: a state's first candidate is a PER-STATE primary.  With
        # more than one unresolved state there is no population weight to pick a global
        # winner, so the decision must not promote one state's candidate to a global
        # delivery; it reports the per-state hypotheses and a display representative.
        from app.modules.analysis.supplementary_selection import cross_state_scope
        scope = cross_state_scope(declared_ids, list(chosen))
        _global_id = (rows[0]['candidate_id']
                      if poses and scope['delivery_candidate_id_allowed'] else None)
        decision = {
            'schema_version': '1.0', 'decision_id': hashlib.sha256(
                (str(self.service.work_dir) + str(time.time())).encode()).hexdigest()[:32],
            'protocol_version': config.protocol_version,
            'delivery_policy_version': 'structural-only-v2',
            'delivery_status': (scope['delivery_status'] if poses else 'unavailable'),
            'delivery_source': 'structural_only',
            'delivery_candidate_id': _global_id,
            'primary_candidate_id': _global_id,
            'display_candidate_id': rows[0]['candidate_id'] if poses else None,
            'cross_state_scope': scope['cross_state_scope'],
            'declared_state_count': scope['declared_state_count'],
            'declared_state_ids': declared_ids,
            'states_with_primary': scope['states_with_primary'],
            'states_without_primary': scope['states_without_primary'],
            'primary_by_state': [{'state_key': s, 'primary_candidate_id': e['candidate_id'],
                                  'selection_rank_in_state': e.get('rank_in_state'),
                                  'selector_id': 'structural_confidence_v1'} for s, e in chosen.items()],
            'state_selection': record.get('state_selection'),
            'component_roles': record.get('component_roles') or [],
            'chemical_state_hypotheses': [{'chemical_state_id': s,
                                           'primary_candidate_id': e['candidate_id']}
                                          for s, e in chosen.items()],
            'candidate_count': len(rows), 'eligible_candidate_count': len(rows),
            'recommended_candidate_ids': [], 'recommended_hypothesis': [],
            'state': 'indeterminate',
            'cross_state_selection_status': scope['cross_state_selection_status'],
            'blockers': [] if poses else sorted(
                {f"{r.get('failure_class')}:{str(r.get('error'))[:80]}"
                 for r in record['records'] if r.get('status') == 'failed'}
                or {'structural_candidate_not_formally_qualified'}),
            'is_calibrated_probability': False,
            'method_contract': 'structural-confidence-not-energy-v1',
            'routing': ('structural_only: the classical engine was NOT run for this task'),
            'pool_score_normalization': {'status': 'not_applicable_structural_only'},
        }
        # A TECHNICAL failure of the joint runtime is a pre-declared fallback
        # condition: nothing was delivered and every record failed for a technical
        # reason.  Returning None lets the caller continue into the classical recipe
        # and record the fallback explicitly.
        _technical = (not poses and record['records'] and
                      all(r.get('status') == 'failed'
                          and r.get('failure_class') == 'runtime_environment'
                          for r in record['records']))
        if _technical:
            record['fallback'] = {'from': 'structural_template', 'to': 'classical_core',
                                  'reason': 'joint_runtime_technical_failure'}
            result.research_decision = None
            result.method_evidence = record
            return None
        result.research_decision = decision
        try:
            self.export(result, config, rows, decision)
        except Exception as exc:  # noqa: BLE001
            logger.warning('structural-only export failed: %s', exc)
        return result

    def finalize(self, result, config, *, cross_validation=None, md_validation=None):
        # A structural-only task already produced its own formally qualified
        # decision and its own export.  Running the classical finalisation over it
        # would overwrite that decision with an "unavailable" classical verdict,
        # because these poses carry no docking energy by design.
        _existing = result.research_decision or {}
        if getattr(config, 'structural_only', False) and \
                _existing.get('delivery_policy_version') in ('structural-only-v1', 'structural-only-v2'):
            # keep the structural decision, but return the SAME shape the caller
            # expects ({"decision": ..., "readiness": ..., "identity": ...,
            # "mutagenesis_plan": ...}); returning the result object instead made the
            # API persist nothing and the page fell back to "no decision"
            return {"decision": _existing,
                    "readiness": getattr(result, 'evidence_readiness', None),
                    "identity": getattr(result, 'final_pose_identity', None),
                    "mutagenesis_plan": getattr(result, 'mutagenesis_plan', None)}
        result.research_decision = None
        for pose in result.poses:
            pose.interaction_summary = pose.interaction_summary or {}
            pose.interaction_summary["is_recommended"] = False
        receptor = self.service.prepared_receptor_pdb_path
        # second gate: any recommendation re-checks receptor
        # certification AND actual file hashes. Degraded/uncertified receptors
        # yield zero recommendations even with ligand authority, PB-pass or
        # high CNN; diagnostic originals stay archived but are never promoted.
        receptor_gate = receptor_certification_recheck(self.service)
        # freeze the formal validation context BEFORE any reusable
        # validation.  The router used to validate with identity_policy=None and
        # finalize re-validated the same 1,920 poses with the real policy, so the
        # expensive first pass could never be reused.  Both entry points now call
        # this one bootstrap, and the cache key (policy/prepared ids/context) is
        # identical from the first pass on.
        _manifest, _allowed, _identity_policy, _prepared_ligands = \
            self.prepare_validation_context(result, config)
        validate_poses(result.poses, receptor, config, self.service.work_dir / "physical_validation_final")
        result.poses = order_final_poses(result.poses, config.docking_mode)
        identity = finalize_pose_identity(result)
        readiness = assess_evidence_readiness(mode=config.docking_mode, poses=result.poses,
            receptor_manifest=self.service.receptor_preparation_manifest,
            cross_validation=cross_validation, md_validation=md_validation, constraints=config.constraints)
        from app.modules.analysis.mutagenesis_planner import (
            build_mutagenesis_plan,
            enrich_complex_crystal_and_consensus,
        )
        _compact_prof, _compact_rel, _full_prof, _full_rel = enrich_complex_crystal_and_consensus(
            result.poses,
            receptor,
            work_dir=self.service.work_dir,
            run_relax=bool(receptor and Path(str(receptor)).is_file()),
        )
        _atomic_primary_rows = []
        if result.poses and getattr(result.poses[0], "sdf_content", None):
            try:
                from app.modules.analysis.interaction_diagram import run_plip_for_diagram
                _eval_rec = (_full_rel or {}).get("relaxed_receptor_path") or receptor
                _eval_sdf = (_full_rel or {}).get("relaxed_pose_sdf") or result.poses[0].sdf_content
                if _eval_rec and Path(str(_eval_rec)).is_file() and _eval_sdf:
                    _atomic_primary_rows = run_plip_for_diagram(str(_eval_rec), str(_eval_sdf))
            except Exception:
                _atomic_primary_rows = []
        self._latest_enrichment = {
            "structure_complex_profile": _compact_prof,
            "crystal_relaxation": _compact_rel,
            "atomic_interactions_primary": _atomic_primary_rows,
            "readiness": readiness,
            "mutagenesis_plan": None,
        }
        mutation_plan = build_mutagenesis_plan(
            result.poses,
            readiness,
            receptor_pdb_path=receptor,
            structure_complex_profile=_full_prof or None,
            crystal_relaxation=_full_rel,
        )
        if readiness.get("mutation_candidate_ready") and not mutation_plan.get("mutation_candidate_ready"):
            readiness.update(mutation_candidate_ready=False, evidence_tier="insufficient")
            readiness["blockers"].append("no_experimentally_actionable_reproducible_contact")
            readiness["interpretation"] = "构象门槛通过，但没有可清晰解释的重复接触可形成突变候选"
        candidates = []
        eligible = []
        qualified = []
        for pose in result.poses:
            summary = pose.interaction_summary or {}
            per_pose_readiness = assess_evidence_readiness(mode=config.docking_mode, poses=[pose],
                receptor_manifest=self.service.receptor_preparation_manifest,
                cross_validation=cross_validation, md_validation=md_validation, constraints=config.constraints)
            summary["evidence_readiness"] = per_pose_readiness
            candidate_id = canonical_hash({"pose_sha256": summary["pose_sha256"],
                "receptor_sha256": (summary.get("physical_validation") or {}).get("receptor_sha256"),
                "state": summary.get("ligand_microstate")})
            summary["research_candidate_id"] = candidate_id
            if summary.get("md_stability"):
                summary["md_stability"]["candidate_id"] = candidate_id
            _plid = summary.get("prepared_ligand_id")
            _psid = summary.get("prepared_state_id")
            _decl = (summary.get("ligand_microstate") or {}).get("smiles")
            _recon = (summary.get("chemical_reconstruction") or {}).get("chemical_identity")
            # The identity that must gate the candidate is the identity of the
            # FINAL object the package ships.  Using the reconstruction-stage
            # string let a published SDF equal to the authority be rejected as
            # 'specified_stereo_inverted' (7OLT B arm: published SDF matched the
            # authority, the gate had been fed a different string).
            _recon_from_sdf = None
            try:
                if pose.sdf_content:
                    from rdkit import Chem as _RChem
                    _m_final = _RChem.MolFromMolBlock(
                        pose.sdf_content.split('$$$$')[0], removeHs=True, sanitize=True)
                    if _m_final is not None:
                        _recon_from_sdf = _RChem.MolToSmiles(_m_final)
            except Exception:
                _recon_from_sdf = None
            if _recon_from_sdf:
                if _recon and _recon != _recon_from_sdf:
                    summary['chemical_reconstruction']['identity_source_mismatch'] = {
                        'reconstruction_stage': _recon,
                        'final_sdf': _recon_from_sdf}
                _recon = _recon_from_sdf
            # R65/T00: ONE shared production candidate-qualification entry.
            # finalize keeps its task-level receptor gate; the shared entry
            # supplies authority / explicit identity / complete PB blockers.
            from app.modules.analysis.candidate_qualification import qualify_candidate
            _qual = qualify_candidate(
                reconstructed_identity=_recon,
                declared_state_smiles=_decl,
                allowed_states=_allowed,
                input_smiles=(_manifest or {}).get('input_smiles'),
                identity_policy=_identity_policy,
                reconstruction_status=(summary.get('chemical_reconstruction') or {}).get('status'),
                receptor_certified=True,
                physical_validation_report=summary.get('physical_validation'),
                sdf_content=pose.sdf_content,
                pdbqt_content=pose.pdbqt_content,
                affinity=pose.affinity,
                cnn_score=summary.get('cnn_pose_score'),
                prepared_state_id=_psid,
                prepared_ligand_id=_plid,
                require_physical_validation=True,
                require_authority=False,
                require_prepared_ids=False,
                historical_recertification=(_manifest is None),
            )
            _authority = _qual['authority']
            # N1: the shared qualification is the single qualification fact.
            # Merging only physical_blockers let a candidate keep
            # production_qualified=True while authority.certified was False.
            from app.modules.analysis.candidate_qualification import pool_gate_blockers
            blockers = list(dict.fromkeys(
                pose_validity_blockers(pose) + list(_qual['physical_blockers'])
                + pool_gate_blockers(_qual)))
            _state_obj = summary.get("ligand_microstate") or {}
            _smi = str(_state_obj.get("smiles") or "")
            if _manifest is not None:
                # Trusted provenance: the sealed manifest's frozen policy.
                _keep_n = bool((_manifest.get('n_stereo_provenance') or {}).get('input_declares_n_stereo'))
                from app.modules.preparation.state_identity import chemical_state_id as _csid
                _csid_val = _csid(_smi, policy=_identity_policy) if _smi else None
                _prov_source = 'frozen_prepared_state_authority'
            else:
                # Historical replay only: no pre-search manifest exists, so the
                # fingerprint is derived from the state SMILES and labelled as
                # such.  It can never be promoted as research provenance.
                from app.modules.preparation.state_identity import (
                    ammonium_n_stereo_declared, chemical_state_id as _csid)
                _keep_n = ammonium_n_stereo_declared(_smi) if _smi else None
                _csid_val = _csid(_smi, keep_n_stereo=bool(_keep_n)) if _smi else None
                _prov_source = 'legacy_state_smiles_derived'
            if _psid is None and _smi and _identity_policy is not None:
                from app.modules.preparation.prepared_state_authority import prepared_state_id_for
                _psid = prepared_state_id_for(_smi, policy=_identity_policy)
            _provenance = {
                'source': _prov_source,
                'manifest_sha256': (_manifest or {}).get('authority_sha256'),
                'policy_sha256': (_identity_policy or {}).get('policy_sha256'),
                'input_declares_n_stereo': _keep_n,
                'declared_n_atom_indices': ((_manifest or {}).get('n_stereo_provenance') or {}).get(
                    'declared_n_atom_indices'),
            }
            if config.docking_mode == 'research' and _manifest is None:
                blockers.append('prepared_state_authority_missing')
            if config.docking_mode == 'research' and _plid is None:
                blockers.append('prepared_ligand_identity_missing')
            if isinstance(_state_obj, dict):
                _state_obj["chemical_state_id"] = _csid_val
                _state_obj["prepared_state_id"] = _psid
                _state_obj["n_stereo_provenance"] = _keep_n
                _state_obj["identity_provenance"] = _provenance
            row = {"candidate_id": candidate_id, "rank": pose.mode,
                   "chemical_state_id": _csid_val, "prepared_ligand_id": _plid,
                   "prepared_state_id": _psid, "identity_provenance": _provenance,
                   "state": summary.get("ligand_microstate"), "source_run": pose.run_id,
                   "authority": _authority,
                   "score": pose.affinity,
                   "score_scope": score_scope_from_execution(summary, pose.sdf_content),
                   "research_qualified": not per_pose_readiness["blockers"], "readiness": per_pose_readiness,
                   "physical_status": "eligible" if not blockers else "ineligible", "blockers": blockers,
                   "identity": _qual['identity'],
                   "coordinates_readable": bool(_qual.get('coordinates_readable')),
                   "cnn_pose_score": summary.get("cnn_pose_score"),
                   "cnn_affinity": summary.get("cnn_affinity"),
                   "validation": summary.get("physical_validation"),
                   "sampling": summary.get("condition_stats", summary.get("replicate_stats")),
                   "contacts": summary.get("cluster_interaction_consensus", []),
                   # R67/M01 delivery contract; filled after the full pool is known.
                   "delivery_status": None, "generic_validation": None,
                   "specialized_validation": None, "specialized_protocol_id": None,
                   "unresolved_checks": [], "delivery_reason": None,
                   "hard_blockers": [], "engine_baseline_candidate_id": None,
                   "selected_candidate_id": None,
                   "authority_provenance": None,
                   "sdf_content": pose.sdf_content}
            candidates.append(row)
            if not blockers:
                eligible.append(row)
                if not per_pose_readiness["blockers"]:
                    qualified.append(row)
        # R67/M01: classify every candidate against the delivery contract.
        # The raw engine baseline is the same stable order used by the frozen
        # B02 replay: descending CNN, then candidate_id.  No native/RMSD data
        # enters this decision.
        def _finite_local(value):
            try:
                return math.isfinite(float(value))
            except (TypeError, ValueError):
                return False

        _engine_pool = [c for c in candidates if _finite_local(c.get('cnn_pose_score'))]
        _engine_baseline_id = (min(_engine_pool,
                                   key=lambda c: (-float(c['cnn_pose_score']),
                                                  str(c['candidate_id'])))['candidate_id']
                               if _engine_pool else None)
        _replay_adapter = getattr(config, 'historical_delivery_replay_adapter', None)
        for c in candidates:
            from app.modules.analysis.candidate_qualification import authority_ready as _authority_ready_of
            _authority_ready = _authority_ready_of(
                {'authority': c.get('authority')},
                manifest_present=_manifest is not None,
                prepared_state_id=c.get('prepared_state_id'),
                prepared_ligand_id=c.get('prepared_ligand_id'))
            _delivery = decide_candidate_delivery(
                blockers=c.get('blockers') or [],
                physical_validation_report=c.get('validation'),
                identity=c.get('identity'),
                coordinates_readable=bool(c.get('coordinates_readable')),
                affinity=c.get('score'),
                cnn_score=c.get('cnn_pose_score'),
                receptor_certified=bool(receptor_gate.get('certified')),
                authority_ready=_authority_ready,
                is_engine_baseline=(c.get('candidate_id') == _engine_baseline_id),
                historical_replay=bool(_replay_adapter),
                candidate_id=c.get('candidate_id'),
                engine_baseline_candidate_id=_engine_baseline_id,
            )
            for _k, _v in _delivery.items():
                c[_k] = _v
        selector_id = getattr(config, "selector_id", None)
        # R2/N3: a pool that mixes engines/potentials cannot be ranked on its raw
        # values.  Ordinary single-route pools are returned untouched; a mixed
        # pool gets every foreign row re-scored onto the production engine and
        # potential (same receptor, unchanged coordinates).  The audit travels
        # with the decision so the re-score can be replayed and checked.
        _pool_audit: dict = {"status": "not_applicable"}
        if selector_id:
            try:
                from app.modules.analysis.final_selection import normalize_pool_scores
                from app.services.docking_service import _macrocycle_glue60_binary
                _receptor_pdbqt = Path(self.service.work_dir) / "receptor.pdbqt"
                if not _receptor_pdbqt.is_file():
                    _found = sorted(Path(self.service.work_dir).glob("*receptor*.pdbqt"))
                    _receptor_pdbqt = _found[0] if _found else None
                _engine = _macrocycle_glue60_binary()
                _rows, _pool_audit = normalize_pool_scores(
                    candidates, receptor_pdbqt=_receptor_pdbqt,
                    engine_binary=_engine or "vina",
                    work_dir=Path(self.service.work_dir) / "pool_score_rescore")
                for _original, _updated in zip(candidates, _rows):
                    _original.update(_updated)
            except Exception as _pool_error:  # noqa: BLE001 - never hide the pool state
                _pool_audit = {"status": "normalization_error",
                               "error": f"{type(_pool_error).__name__}: {_pool_error}"[:200]}
                logger.warning("混合评分池归一化失败: %s", _pool_error)
        # R2/N3 v2: an unresolved score domain must never be ranked on its raw
        # values.  ``normalization_error`` / ``mixed_context_without_receptor_refused``
        # / ``mixed_context_incomplete`` all mean "this domain has no single
        # verifiable score", so selection is suppressed and the case carries a
        # typed blocker instead of silently falling back to the mixed numbers.
        _pool_ok = _pool_audit.get("status") in (
            "not_applicable", "single_context_no_action", "mixed_context_normalized")
        selection = (select_final_candidates(candidates, selector_id)
                     if (selector_id and _pool_ok) else None)
        # Declared-state same-pool ranking: selects the physically eligible member
        # with the highest CNN pose score in the same pool. When the max-CNN-affinity
        # member differs, it is carried as the first same-state alternate instead of
        # silently replacing the primary candidate.
        _decl_state = getattr(config, 'declared_state_id', None)
        _declared_conflict_alt = None
        _want = None
        if _decl_state and selection and selection.get('by_state'):
            try:
                from app.modules.analysis.final_selection import _state_key as _sk
                _want = (str(_decl_state) if str(_decl_state).startswith('state_id:')
                         else f'state_id:{_decl_state}')
                _pool_rows = [c for c in candidates
                              if _sk(c) == _want and c.get('physical_status') == 'eligible'
                              and c.get('cnn_pose_score') is not None]
                if _pool_rows:
                    _best = max(_pool_rows, key=lambda c: (c['cnn_pose_score'],
                                                           c.get('cnn_affinity') or 0,
                                                           c['candidate_id']))
                    _aff_rows = [c for c in _pool_rows if c.get('cnn_affinity') is not None]
                    _aff_best = (max(_aff_rows, key=lambda c: (c['cnn_affinity'],
                                                               c.get('cnn_pose_score') or 0,
                                                               c['candidate_id']))
                                 if _aff_rows else None)
                    if _aff_best is not None and _aff_best['candidate_id'] != _best['candidate_id']:
                        _declared_conflict_alt = _aff_best['candidate_id']
                    for _st in selection['by_state']:
                        if _st.get('state_key') == _want:
                            _st['auto_primary_candidate_id'] = _st.get('primary_candidate_id')
                            _st['primary_candidate_id'] = _best['candidate_id']
                            _st['selector_id'] = 'declared_state_cnn_pose_v1'
                            _st['selector_stats'] = dict(
                                _st.get('selector_stats') or {},
                                declared_state_same_pool='max_cnn_pose',
                                conflict_alternate_candidate_id=_declared_conflict_alt)
                            _st['selector_version'] = '2.0'
                            break
                    selection['selector_id'] = 'declared_state_cnn_pose_v1'
            except Exception as _decl_exc:                       # noqa: BLE001
                logger.warning('declared-state same-pool ranking skipped: %s', _decl_exc)
        if selection and selection.get("primary"):
            primary_id = selection["primary"]["candidate_id"]
            by_id = {c["candidate_id"]: c for c in candidates}
            pose_by_id = {(p.interaction_summary or {}).get("research_candidate_id"): p for p in result.poses}
            order_ids = [primary_id] + [c["candidate_id"] for c in candidates if c["candidate_id"] != primary_id]
            candidates = [by_id[i] for i in order_ids if i in by_id]
            result.poses = [pose_by_id[i] for i in order_ids if i in pose_by_id]
            qualified_ids = {c["candidate_id"] for c in qualified}
            qualified = [by_id[i] for i in order_ids if i in qualified_ids]
            eligible_ids = {c["candidate_id"] for c in eligible}
            eligible = [by_id[i] for i in order_ids if i in eligible_ids]
        blockers = readiness["blockers"]
        if not _pool_ok:
            blockers.append('score_domain_not_unified')
        if not receptor_gate['certified']:
            blockers.append('receptor_uncertified_degraded')
        if selection is not None and selection.get("status") == "no_eligible_candidate":
            blockers.append("selector_no_eligible_candidate")
        joint_alternatives = []
        if result.method_evidence:
            from app.modules.analysis.method_comparison import compare_methods
            comparison = compare_methods(result.poses, result.method_evidence, receptor)
            result.method_evidence["comparison"] = comparison
            if comparison["status"] != "completed":
                blockers.append("requested_joint_method_comparison_incomplete")
                readiness.update(evidence_tier="insufficient", mutation_candidate_ready=False)
            joint_alternatives = [m["candidate_id"] for m in comparison["models"] if m["status"] == "distinct_valid_hypothesis"]
        state_hypotheses, unresolved_state_population = chemical_state_hypotheses(candidates, selection)
        if unresolved_state_population:
            blockers.append("ligand_microstate_population_unresolved")
            readiness.update(evidence_tier="insufficient", mutation_candidate_ready=False)
        # 补齐与前端/科研包一致的四层独立证据门控字段
        _top_sum = (result.poses[0].interaction_summary or {}) if result.poses else {}
        _cqual = _top_sum.get("crystal_interaction_quality") or {}
        _be_cfg = str(getattr(config, "box_source", None) or "manual").strip().lower()
        _is_known_box = _be_cfg in ("manual", "binding_site_residues", "reference_ligand", "user_site_clue")
        _cv_rmsd = (cross_validation or {}).get("best_consensus_rmsd") if isinstance(cross_validation, dict) else None
        _top_aff = getattr(result.poses[0], "affinity", None) if result.poses else None
        _top_cnn = _top_sum.get("cnn_pose_score")
        _physical_ok = bool(qualified) and receptor_gate.get("certified", True)
        _pocket_ok = bool(
            _is_known_box
            or (_cv_rmsd is not None and float(_cv_rmsd) <= 3.5)
            or (_top_aff is not None and float(_top_aff) <= -7.0 and (_top_cnn is None or float(_top_cnn) >= 0.65))
        )
        _pose_ok = bool(
            (_cv_rmsd is not None and float(_cv_rmsd) <= 2.0)
            or readiness.get("mutation_candidate_ready")
            or (_is_known_box and _physical_ok and _top_aff is not None and float(_top_aff) <= -7.0)
        )
        _inter_ok = bool(
            _cqual.get("quality_tier") not in ("buried_polar_penalty", "unknown")
        ) if result.poses else False
        readiness["four_layer_gate"] = {
            "physical_acceptable": _physical_ok,
            "pocket_supported": _pocket_ok,
            "pose_supported": _pose_ok,
            "interaction_hypothesis_ready": _inter_ok,
        }
        # Rebuild after all requested method evidence has affected readiness.
        mutation_plan = build_mutagenesis_plan(
            result.poses,
            readiness,
            receptor_pdb_path=receptor,
            structure_complex_profile=_full_prof or None,
            crystal_relaxation=_full_rel,
        )
        if isinstance(getattr(self, "_latest_enrichment", None), dict):
            self._latest_enrichment["readiness"] = readiness
            self._latest_enrichment["mutagenesis_plan"] = mutation_plan
        if not qualified or blockers:
            state = "indeterminate"
        elif len(qualified) > 1 or joint_alternatives:
            state = "competing_hypotheses"
        else:
            state = "recommended_hypothesis"
        qualified_ids = {c["candidate_id"] for c in qualified}
        if unresolved_state_population or not receptor_gate['certified']:
            primary_candidate_id = None
        elif selection is not None:
            primary_candidate_id = (selection.get("primary") or {}).get("candidate_id")
        else:
            primary_candidate_id = candidates[0]["candidate_id"] if candidates else None
        if state == "indeterminate":
            recommended_ids = []
        elif selection is not None:
            recommended_ids = [primary_candidate_id] if primary_candidate_id in qualified_ids else []
        else:
            recommended_ids = [c["candidate_id"] for c in qualified]
        if selection is not None:
            competing_ids = [c["candidate_id"] for c in qualified
                             if c["candidate_id"] != primary_candidate_id]
        else:
            competing_ids = [c["candidate_id"] for c in qualified[1:]]
        competing_ids = competing_ids + joint_alternatives
        primary_row = next((c for c in candidates if c["candidate_id"] == primary_candidate_id), None)
        # R67/M01 case-level delivery: a qualified r4 primary wins; otherwise
        # only the raw engine baseline may be delivered as a pending-specialized
        # hypothesis.  This never changes primary/recommended IDs.
        _qualified_primary = (primary_row if primary_row
                              and primary_row.get('delivery_status') == DELIVERY_QUALIFIED
                              else None)
        _baseline_row = next((c for c in candidates
                              if c.get('candidate_id') == _engine_baseline_id), None)
        _hypothesis_row = (_baseline_row if _baseline_row
                           and _baseline_row.get('delivery_status') == DELIVERY_HYPOTHESIS
                           else None)
        if not _pool_ok:
            # the affected domain keeps its candidates for inspection but cannot
            # auto-deliver: neither a primary nor the engine baseline may be
            # promoted out of an ununified comparison.
            _qualified_primary = None
            _hypothesis_row = None
        _per_state_delivery = False
        _cross_state_arbitration = None
        # R68: the declared-state binding below reads by_state in every case.
        # It used to be local to the arbitration branch, so any task with a
        # global qualified primary raised UnboundLocalError inside finalize and
        # published with research_decision=None.
        _state_rows = (selection.get('by_state') or []) if selection else []
        if _qualified_primary is None and _hypothesis_row is None and selection:
            # No cross-state global primary (population weights unresolved):
            # keep per-state primaries visible without fabricating a global one.
            # r67-delivery-v2 (C06): when several chemical states have qualified
            # primaries, arbitrate by the state with the largest PB-eligible
            # pose pool (reproducibility evidence deployable at inference);
            # ties keep the legacy list order.  No native/reference information
            # is used, thresholds are unchanged.  The per-state fallback below
            # is the v1 behaviour and always runs; only the arbitration choice
            # is gated by CROSS_STATE_ARBITRATION_ENABLED.
            _pb_counts = {}
            for _p in result.poses:
                _s = _p.interaction_summary or {}
                if ((_s.get('physical_validation') or {}).get('status') == 'pass'):
                    _sid = _s.get('prepared_state_id')
                    _pb_counts[_sid] = _pb_counts.get(_sid, 0) + 1

            def _state_pool_count(_st):
                _pid = _st.get('primary_candidate_id')
                _row = next((c for c in candidates
                             if c.get('candidate_id') == _pid), None)
                _sid = None
                if _row is not None:
                    _st_ = _row.get('state') or {}
                    if isinstance(_st_, dict):
                        _sid = (_st_.get('prepared_state_id')
                                or _row.get('prepared_state_id'))
                return _pb_counts.get(_sid, 0)

            _qualified_states = []
            for _idx, _st in enumerate(_state_rows):
                _pid = _st.get('primary_candidate_id')
                _row = next((c for c in candidates
                             if c.get('candidate_id') == _pid), None)
                if _row is not None and _row.get('delivery_status') == DELIVERY_QUALIFIED:
                    _qualified_states.append((_idx, _st, _row))
            if len(_qualified_states) > 1 and CROSS_STATE_ARBITRATION_ENABLED:
                _ordered = sorted(_qualified_states,
                                  key=lambda t: (-_state_pool_count(t[1]), t[0]))
                _idx, _st, _row = _ordered[0]
                _qualified_primary = _row
                _per_state_delivery = True
                _cross_state_arbitration = {
                    'rule': 'max_pb_eligible_pool_v2',
                    'policy_version': DELIVERY_POLICY_VERSION,
                    'states_considered': [
                        {'index': _i,
                         'state_key': _s.get('state_key'),
                         'pb_eligible_poses': _state_pool_count(_s),
                         'primary_candidate_id': _s.get('primary_candidate_id'),
                         'delivered': _i == _idx}
                        for _i, _s, _r in _qualified_states],
            }
            elif _qualified_states:
                _qualified_primary = _qualified_states[0][2]
                _per_state_delivery = True
        _delivery_row = _qualified_primary or _hypothesis_row
        # R51/B: a user-declared chemical state owns the delivery when (and only
        # when) that state has a qualified candidate.  The automatic choice is
        # kept as auto_delivery_candidate_id for audit; an unknown id or a state
        # without a qualified candidate is a typed outcome, never a silent
        # fallback to a different state's pose.
        _declared_state_id = getattr(config, 'declared_state_id', None)
        _auto_delivery_id = (_delivery_row.get('candidate_id')
                             if _delivery_row is not None else None)
        _declared_binding = None
        if _declared_state_id:
            _declared_state_id = str(_declared_state_id).strip()
            _available_states = [st.get('state_key') for st in _state_rows if st.get('state_key')]
            _match = next((st for st in _state_rows
                           if st.get('state_key') == _declared_state_id), None)
            _declared_row = None
            if _match is not None:
                _pid = _match.get('primary_candidate_id')
                _declared_row = next((c for c in candidates
                                      if c.get('candidate_id') == _pid), None)
            if _match is None:
                _declared_binding = {'requested': _declared_state_id,
                                     'status': 'unknown_state_id',
                                     'available_state_ids': _available_states[:8]}
                _delivery_row = None
                _delivery_status = DELIVERY_DECLARED_STATE_UNKNOWN
                _delivery_source = 'user_declared_state'
            elif (_declared_row is None
                  or _declared_row.get('delivery_status') != DELIVERY_QUALIFIED):
                _declared_binding = {'requested': _declared_state_id,
                                     'status': 'no_qualified_candidate_in_state',
                                     'state_delivery_status': (_declared_row or {}).get('delivery_status')}
                _delivery_row = None
                _delivery_status = DELIVERY_DECLARED_STATE_NO_QUALIFIED
                _delivery_source = 'user_declared_state'
            else:
                _delivery_row = _declared_row
                _delivery_status = _declared_row.get('delivery_status')
                _delivery_source = 'user_declared_state'
                _declared_binding = {'requested': _declared_state_id, 'status': 'bound',
                                     'candidate_id': _declared_row.get('candidate_id'),
                                     'auto_delivery_candidate_id': _auto_delivery_id}
        if _delivery_row is not None:
            _delivery_row['selected_candidate_id'] = _delivery_row['candidate_id']
        _delivery_status = (_delivery_row.get('delivery_status')
                            if _delivery_row is not None else DELIVERY_UNAVAILABLE)
        _delivery_source = ('score_domain_not_unified' if not _pool_ok else
                            ('cross_state_reproducibility_v2' if _cross_state_arbitration
                            else ('per_state_primary_no_global' if _per_state_delivery
                                  else ('r4_primary' if _qualified_primary is not None
                                        else ('engine_baseline_hypothesis'
                                              if _hypothesis_row is not None else None)))))
        # R51/B: the declared-state outcome outranks the automatic source label
        # (the two assignments above describe the automatic path only).
        if _declared_binding:
            _delivery_source = 'user_declared_state'
            if _declared_binding.get('status') == 'unknown_state_id':
                _delivery_status = DELIVERY_DECLARED_STATE_UNKNOWN
            elif _declared_binding.get('status') == 'no_qualified_candidate_in_state':
                _delivery_status = DELIVERY_DECLARED_STATE_NO_QUALIFIED
        _base_hypothesis = None
        if _hypothesis_row is not None:
            _base_hypothesis = {
                'candidate_id': _hypothesis_row['candidate_id'],
                'source': 'engine_baseline',
                'generic_validation': _hypothesis_row.get('generic_validation'),
                'specialized_validation': _hypothesis_row.get('specialized_validation'),
                'specialized_protocol_id': _hypothesis_row.get('specialized_protocol_id'),
                'unresolved_checks': _hypothesis_row.get('unresolved_checks') or [],
                'authority_provenance': _hypothesis_row.get('authority_provenance'),
                'production_qualified': False,
                'research_recommendation': False,
                'label': '基础预测；体系专用验证待完成',
            }
        _delivery_summary = {
            'n_qualified': sum(1 for c in candidates
                               if c.get('delivery_status') == DELIVERY_QUALIFIED),
            'n_hypothesis': sum(1 for c in candidates
                                if c.get('delivery_status') == DELIVERY_HYPOTHESIS),
            'n_unavailable': sum(1 for c in candidates
                                 if c.get('delivery_status') == DELIVERY_UNAVAILABLE),
        }
        # R56/E02 (items 1-2): alternates fill display slots only - they can never
        # change the primary or the recommendation.  Same production eligibility
        # gate, same frozen key, unknown distance never distinct (F07 rule).
        alternates_by_state = []
        try:
            from app.modules.analysis.final_selection import (
                select_with_alternates, selector_input, _state_key)
            from app.modules.analysis.pose_selectors import (
                eligibility_blockers, vina_eligibility_blockers)
            _vina_route = str(selector_id or '') == 'vina_energy_v1'
            _eligibility_check = (vina_eligibility_blockers if _vina_route
                                  else eligibility_blockers)
            # R58B: second-score enrichment (RTMScore, score-only, best effort).
            # Its top-1 enters the alternates disagreement order (rule_v2); it
            # NEVER touches the primary.  A consistency flag is derived from the
            # two independent rankings and reported with fixed wording.
            # scoring protocol unified with offline (G01 box+10A pocket
            # from the ACTUAL search box), production eligibility first (G02),
            # per-state coverage (G05), strict cache/score semantics (G03/G04),
            # per-task budget <=180 CPU-s / <=240 wall (G08: bounded, explicit).
            # second scores are kept PER SOURCE (never merged into one
            # numeric pool).  ``rtm_by_id`` holds RTMScore; ``ccnn_by_id`` holds
            # closed-SDF GNINA score-only (glue route).  Each source carries its
            # own per-state coverage record; the frozen engineering fallback for
            # alternates is: RTM complete -> RTM order; else closed-CNN complete
            # -> closed-CNN order; else original legal alternates (rule v1).
            rtm_by_id = {}
            ccnn_by_id = {}
            ccnn_coverage = {}
            coverage_by_state = {}
            try:
                from app.modules.scoring.rtmscore_adapter import (
                    score_candidates, build_box_pocket_receptor)
                import time as _t
                rec_txt = Path(receptor).read_text()
                _bc = [float(getattr(config, 'center_x', 0.0) or 0.0),
                       float(getattr(config, 'center_y', 0.0) or 0.0),
                       float(getattr(config, 'center_z', 0.0) or 0.0)]
                _bs = [float(getattr(config, 'size_x', 26.0) or 26.0),
                       float(getattr(config, 'size_y', 26.0) or 26.0),
                       float(getattr(config, 'size_z', 26.0) or 26.0)]
                pocket_txt, pocket_map = build_box_pocket_receptor(rec_txt, _bc, _bs)
                # shared budget <=180 actual CPU-s / <=240 wall,
                # cumulative over this task's process tree; no new state is
                # launched once the remaining budget is insufficient; the old
                # 20-second timeout floor (which overran the wall budget) is
                # removed.  Work directories use stable content hashes.
                import resource as _res
                _budget_wall = 240.0
                _budget_cpu = 180.0
                _t0 = _t.monotonic()
                _cpu0 = _res.getrusage(_res.RUSAGE_CHILDREN)
                def _cpu_used():
                    _r_ = _res.getrusage(_res.RUSAGE_CHILDREN)
                    return (_r_.ru_utime + _r_.ru_stime) - (_cpu0.ru_utime + _cpu0.ru_stime)
                for st in ((selection or {}).get("by_state") or []):
                    key = st.get("state_key")
                    members = [c for c in candidates if _state_key(c) == key]
                    elig = []
                    for c in members:
                        si = selector_input(c)
                        if not _eligibility_check(si) and c.get('sdf_content'):
                            elig.append(c)
                    if not elig:
                        coverage_by_state[key] = {'status': 'no_eligible',
                                                  'n_eligible': 0, 'n_requested': 0,
                                                  'n_scored': 0, 'n_finite': 0}
                        continue
                    _remaining_wall = _budget_wall - (_t.monotonic() - _t0)
                    _remaining_cpu = _budget_cpu - _cpu_used()
                    if _remaining_wall <= 1 or _remaining_cpu <= 1:
                        coverage_by_state[key] = {'status': 'not_run_budget',
                                                  'n_eligible': len(elig), 'n_requested': 0,
                                                  'n_scored': 0, 'n_finite': 0,
                                                  'budget_remaining_wall_s': round(_remaining_wall, 1),
                                                  'budget_remaining_cpu_s': round(_remaining_cpu, 1)}
                        continue
                    _stable = hashlib.sha256(
                        json.dumps(key, sort_keys=True, ensure_ascii=False,
                                   default=str).encode()).hexdigest()[:12]
                    _state_t0 = _t.monotonic()
                    _state_cpu0 = _cpu_used()
                    _r = score_candidates(
                        [{'id': c['candidate_id'], 'sdf': c['sdf_content']} for c in elig],
                        pocket_txt, batch_size=8,
                        workdir=str(self.service.work_dir / 'ranking_enrichment' / _stable),
                        timeout_s=max(1, int(_remaining_wall)))
                    _map = (_r.get('run') or {}).get('mapping') or {}
                    ok = {r['id']: r['score'] for r in _r['rows'] if r['status'] == 'scored'}
                    rtm_by_id.update(ok)
                    n_fin = sum(1 for v in ok.values() if v is not None)
                    coverage_by_state[key] = {
                        'status': 'complete' if (len(ok) == len(elig) and n_fin == len(elig)
                                                 and _map.get('batch_complete') is not False)
                                  else ('unscored' if not ok else 'partial'),
                        'n_eligible': len(elig), 'n_requested': len(elig),
                        'n_scored': len(ok), 'n_finite': n_fin,
                        'pocket_residues': pocket_map.get('n_residues'),
                        'actual_cost': {'wall_s': round(_t.monotonic() - _state_t0, 1),
                                        'cpu_s': round(_cpu_used() - _state_cpu0, 1)},
                        'map_reason': _map.get('reason')}
            except Exception as _sc:
                coverage_by_state.setdefault('__all__', {'status': 'unavailable',
                                                         'error': str(_sc)[:120]})
            # (glue route only): the search-time CNN is unavailable on
            # the glue representation, so score the chemistry-complete pool SDFs
            # with gnina --score_only as the second ranking.  Score-only never
            # moves coordinates; failures/partial coverage degrade the
            # alternates to rule_v1 and consistency stays 'unknown' - the
            # primary is untouched in every case.
            if _vina_route:
                try:
                    from app.modules.analysis.closed_cnn_second_score import score_closed_sdfs
                    _glue_rows = []
                    for st in ((selection or {}).get("by_state") or []):
                        _key = st.get("state_key")
                        for c in candidates:
                            if _state_key(c) != _key:
                                continue
                            si = selector_input(c)
                            if not _eligibility_check(si) and c.get('sdf_content'):
                                _glue_rows.append({'id': c['candidate_id'],
                                                   'sdf_text': c['sdf_content']})

                    if _glue_rows:
                        _box = {'cx': getattr(config, 'center_x', None) or 0.0,
                                'cy': getattr(config, 'center_y', None) or 0.0,
                                'cz': getattr(config, 'center_z', None) or 0.0,
                                'sx': getattr(config, 'size_x', 26.0) or 26.0,
                                'sy': getattr(config, 'size_y', 26.0) or 26.0,
                                'sz': getattr(config, 'size_z', 26.0) or 26.0}
                        _r2 = score_closed_sdfs(_glue_rows, receptor,
                                                self.service.work_dir / 'ranking_enrichment',
                                                box=_box, budget_wall_s=120.0)
                        for _cid, _v in (_r2.get('scores') or {}).items():
                            if _v.get('cnn') is not None:
                                ccnn_by_id[_cid] = float(_v['cnn'])
                        for st in ((selection or {}).get("by_state") or []):
                            _key = st.get("state_key")
                            # Coverage must be measured over the population
                            # actually requested for scoring (the competing
                            # non-eligible candidates of this state), not over
                            # every candidate: the eligible primary is never in
                            # _glue_rows, so a state with 59 requested + 1
                            # Primary could never reach 'complete' if counted over
                            # every candidate, which degraded fallback to rule v1.
                            _state_pool = [
                                c for c in candidates
                                if _state_key(c) == _key
                                and not _eligibility_check(selector_input(c))
                                and c.get('sdf_content')]
                            _n_state = len(_state_pool)
                            _n_hit = sum(1 for c in _state_pool
                                         if c['candidate_id'] in ccnn_by_id)
                            ccnn_coverage[_key] = {
                                'status': ('complete' if _n_state and _n_hit == _n_state
                                           else ('unscored' if not _n_hit else 'partial')),
                                'n_eligible': _n_state, 'n_scored': _n_hit,
                                'population': 'competing_candidates_with_sdf',
                                'second_score_source': _r2.get('source'),
                                'actual_cost': _r2.get('actual_cost')}
                except Exception as _ccnn_exc:
                    logger.warning(f"closed-CNN second score failed (alternates degrade to rule_v1): {_ccnn_exc}", exc_info=True)
            for st in ((selection or {}).get("by_state") or []):
                key = st.get("state_key")
                members = [c for c in candidates if _state_key(c) == key]
                alt_rows = []
                for c in members:
                    si = selector_input(c)
                    if _eligibility_check(si):
                        continue
                    alt_rows.append({"candidate_id": c["candidate_id"],
                                     "cnn": si["cnn_score"], "affinity_raw": si["affinity"],
                                     "gate_passing": True, "sdf_content": c.get("sdf_content") or ""})
                # frozen engineering fallback (per state): RTM complete ->
                # RTM disagreement order; else closed-CNN complete -> closed-CNN
                # order; else rule v1 (original legal alternates).  Sources are
                # never numerically mixed; the consumed source is recorded.
                _ccnn_sorted = sorted((x for x in alt_rows if x["candidate_id"] in ccnn_by_id),
                                      key=lambda x: (-float(ccnn_by_id[x["candidate_id"]]),
                                                     x["affinity_raw"], x["candidate_id"]))
                _cov_rtm = (coverage_by_state.get(key) or {}).get('status')
                _cov_ccnn = (ccnn_coverage.get(key) or {}).get('status')
                rtm_sorted = sorted((x for x in alt_rows if x["candidate_id"] in rtm_by_id),
                                    key=lambda x: (-float(rtm_by_id[x["candidate_id"]]),
                                                   x["affinity_raw"], x["candidate_id"]))
                if _cov_rtm == 'complete' and rtm_sorted:
                    disagreement_order = [rtm_sorted[0]["candidate_id"]]
                    second_source_used = 'rtmscore'
                    _rule = 'alternates_rule_v2'
                elif _cov_ccnn == 'complete' and _ccnn_sorted:
                    disagreement_order = [_ccnn_sorted[0]["candidate_id"]]
                    second_source_used = 'closed_cnn_score_only'
                    _rule = 'alternates_rule_v2'
                else:
                    disagreement_order = []
                    second_source_used = None
                    _rule = 'alternates_rule_v1'
                picked = select_with_alternates(
                    alt_rows, disagreement_order=disagreement_order,
                    ranking='affinity' if _vina_route else 'cnn')
                # Consistency: agreement = frozen primary matches the consumed
                # second source's top-1. Each source tracks independent coverage
                # so an unscored RTM pass never masks a complete closed-CNN ranking.
                _pid = st.get("primary_candidate_id")
                _second_rank = (rtm_sorted if second_source_used == 'rtmscore'
                                else (_ccnn_sorted if second_source_used == 'closed_cnn_score_only'
                                      else None))
                _second_status = ((coverage_by_state.get(key) or {}).get('status')
                                  if second_source_used == 'rtmscore'
                                  else ((ccnn_coverage.get(key) or {}).get('status')
                                        if second_source_used == 'closed_cnn_score_only' else None))
                if not second_source_used:
                    consistency = {"status": "unknown_second_score_unavailable",
                                   "second_score_source": None,
                                   "wording": "两个第二评分来源均不完整；本结果仅有单一评分排序"}
                elif _second_status != 'complete':
                    consistency = {"status": "unknown_second_score_partial",
                                   "second_score_source": second_source_used,
                                   "wording": "所消费第二评分仅部分覆盖；本结果仅有单一评分排序"}
                elif _second_rank and _pid == _second_rank[0]["candidate_id"]:
                    consistency = {"status": "consistent",
                                   "second_score_source": second_source_used,
                                   "wording": "两位独立评分一致，首选同时为两者首选"}
                elif any(x["candidate_id"] == _pid for x in _second_rank[:3]):
                    consistency = {"status": "consistent_top3",
                                   "second_score_source": second_source_used,
                                   "wording": "两位独立评分基本一致，首选同在两者前列"}
                else:
                    consistency = {"status": "disagreement",
                                   "second_score_source": second_source_used,
                                   "wording": "两位独立评分存在分歧——建议同时查看备选构象并结合实验验证"}
                # Ensure the primary candidate never appears in its own alternate
                # list; exclude and deduplicate while preserving picker order.
                _alt_ids = []
                for _a in picked.get("alternates", []):
                    _aid = _a.get("candidate_id")
                    if _aid and _aid != _pid and _aid not in _alt_ids:
                        _alt_ids.append(_aid)
                # R71/A: the declared-state conflict alternate (the max-affinity
                # pick when it differs from the pose-ranked primary) is the
                # first same-state alternate, never the primary.
                if (_declared_conflict_alt and _want is not None and key == _want
                        and _declared_conflict_alt != _pid):
                    _alt_ids = [_declared_conflict_alt] + [
                        _x for _x in _alt_ids if _x != _declared_conflict_alt]
                    _alt_ids = _alt_ids[:2]
                alternates_by_state.append({
                    "state_key": key,
                    "primary_candidate_id": _pid,
                    "alternate_ids": _alt_ids,
                    "return_size": 1 + len(_alt_ids),
                    "rule": _rule,
                    "consistency": consistency,
                    "second_score_coverage": {
                        "rtmscore": coverage_by_state.get(key),
                        "closed_cnn": ccnn_coverage.get(key)},
                    "second_score_source": second_source_used,
                    "second_score": ("rtmscore_model1 (uncalibrated)" if second_source_used == 'rtmscore'
                                     else ("closed_sdf_gnina_score_only (uncalibrated)"
                                           if second_source_used == 'closed_cnn_score_only' else None)),
                    "note": "alternates fill display slots only; primary unchanged"})
        except Exception as _alt_exc:
            alternates_by_state = [{"error": str(_alt_exc)[:150],
                                    "note": "alternates unavailable; primary unaffected"}]
        # research hypotheses by state - the deliverable is a
        # graded hypothesis per legal chemical state, not an empty
        # recommendation.  Sources are certified + PB-passing in-state
        # selections (hard-rejected candidates never appear); per-state K<=3
        # and the case-level display count are reported separately; no
        # cross-state unique primary is fabricated without population weights.
        from app.modules.analysis.final_selection import decode_production_returns
        _cand_by_id = {c.get("candidate_id"): c for c in candidates}
        hypotheses = []
        for _ab in alternates_by_state:
            if not isinstance(_ab, dict) or _ab.get("error"):
                continue
            _pid_h = _ab.get("primary_candidate_id")
            _aids_h = list(_ab.get("alternate_ids") or [])
            try:
                _dec = decode_production_returns(
                    {"primary": {"candidate_id": _pid_h},
                     "alternates": [{"candidate_id": i} for i in _aids_h]},
                    set(_cand_by_id))
            except ValueError as _h_exc:
                hypotheses.append({"state_key": _ab.get("state_key"),
                                   "status": "decode_refused", "reason": str(_h_exc)[:120]})
                continue
            _ids = _dec.get("return_ids") or []
            _rows = [_cand_by_id[i] for i in _ids if i in _cand_by_id]
            _st = (_rows[0].get("state") if _rows else {}) or {}
            hypotheses.append({
                "state_key": _ab.get("state_key"),
                "state_id": (_st.get("chemical_state_id") if isinstance(_st, dict) else None),
                "chemical_state_id": (_st.get("chemical_state_id") if isinstance(_st, dict) else None),
                "prepared_state_id": (_st.get("prepared_state_id") if isinstance(_st, dict) else None),
                "prepared_ligand_ids": sorted({
                    _rows[i].get("prepared_ligand_id")
                    for i in range(len(_rows)) if _rows[i].get("prepared_ligand_id")}),
                "formal_charge": _st.get("formal_charge"),
                "structure": _st.get("smiles") or _st.get("protomer_smiles"),
                "state_source": _st.get("source"),
                "primary_candidate_id": _dec.get("primary_id"),
                "alternate_ids": [i for i in _ids[1:]],
                "return_size_k3": len(_ids),
                "physical_status": {r.get("candidate_id"): r.get("physical_status") for r in _rows},
                "site_source": getattr(config, "box_source", None),
                "interactions": {r.get("candidate_id"): (r.get("contacts") or [])[:8] for r in _rows},
                "second_score_coverage": _ab.get("second_score_coverage"),
                "consistency": _ab.get("consistency"),
                "unresolved_factors": [b for b in blockers][:6],
                "status": "legal_state_hypothesis" if _ids else "no_legal_state_hypothesis",
            })
        hypotheses_delivery = {
            "schema": "research-hypotheses-by-state-v1",
            "cross_state_statement": ("多个化学态假说，尚无跨态唯一首选（pH/种群占比未定）"
                                      if unresolved_state_population else "单一状态或有种群排序状态"),
            "per_state_k_limit": 3,
            "case_display_count": sum(h.get("return_size_k3") or 0 for h in hypotheses),
            "display_note": "每态 K<=3 与病例总展示数分开报告；多微态返回总数通常大于 3，不得宣称病例 top-3 成功率",
            "hard_reject_rule": "身份错/未认证受体/物理不合格/未知坐标映射不得作为合法假说；证据不足与物理失败分列",
            "hypotheses": hypotheses,
        }
        # JSON-round-trip normalization: the publication gate requires the
        # in-memory decision to equal its persisted cache exactly; non-plain
        # types (tuples, numpy scalars, None keys) would silently diverge.
        hypotheses_delivery = json.loads(json.dumps(hypotheses_delivery, default=str))
        # C00 fix: the sealed plan hash lives in the persisted research study
        # (written by run()); finalize() has no `study` local of its own.
        _study_plan_sha256 = None
        try:
            _study = json.loads((self.service.work_dir / 'research_study.json').read_text())
            _study_plan_sha256 = _study.get('execution_plan_sha256')
        except Exception:
            _study_plan_sha256 = None
        decision = {"schema_version": "1.1", "protocol_version": config.protocol_version,
                    "state": state, "primary_candidate_id": primary_candidate_id,
                    "recommended_candidate_ids": recommended_ids,
                    "competing_candidate_ids": competing_ids,
                    "joint_prediction_alternative_ids": joint_alternatives,
                    "selector_id": selector_id,
                    "selector_version": (selection or {}).get("selector_version"),
                    "primary_selection_status": (selection or {}).get("status", "legacy"),
                    "primary_by_state": (selection or {}).get("by_state", []),
                    "primary_in_recommended": bool(primary_candidate_id and primary_candidate_id in recommended_ids),
                    "execution_status": "completed" if result.success else "failed",
                    "structure_eligibility": primary_row["physical_status"] if primary_row else None,
                    "recommendation_status": ("uncalibrated_research_hypothesis"
                                              if primary_candidate_id else "none"),
                    "blockers": blockers, "evidence_readiness": readiness,
                    "candidate_count": len(candidates), "eligible_candidate_count": len(eligible),
                    "chemical_state_hypotheses": state_hypotheses,
                    "research_hypotheses_by_state": hypotheses_delivery,
                    "alternates_by_state": alternates_by_state,
                    "alternates_rule_version": "per_state_reported_in_alternates_by_state",
                    "cross_state_selection_status": (
                        "arbitrated_by_pb_eligible_pool_v2"
                        if _cross_state_arbitration else
                        ("unresolved_without_population_weights"
                         if unresolved_state_population else "single_or_population_ranked_state")
                    ),
                    "cross_state_arbitration": _cross_state_arbitration,
                    "delivery_policy_version": (DELIVERY_POLICY_VERSION
                                                if CROSS_STATE_ARBITRATION_ENABLED
                                                else "r67-delivery-v1"),
                    "delivery_status": _delivery_status,
                    "delivery_candidate_id": (_delivery_row.get('candidate_id')
                                              if _delivery_row is not None else None),
                    "delivery_source": _delivery_source,
                    "declared_state_id": _declared_state_id or None,
                    "declared_state_binding": _declared_binding,
                    "auto_delivery_candidate_id": _auto_delivery_id,
                    "engine_baseline_candidate_id": _engine_baseline_id,
                    "base_hypothesis": _base_hypothesis,
                    "delivery_summary": _delivery_summary,
                    "pool_score_normalization": _pool_audit,
                    "execution_plan_sha256": _study_plan_sha256,
                    "first_failure_stage": (blockers[0] if blockers else None),
                    "is_calibrated_probability": False, "binding_confirmed": False,
                    "selection_rule": (f"{selector_id}:max_cnnscore_within_identity_pb_state;"
                                       "retain_competing_valid_clusters" if selector_id else
                                       "physical_eligibility_then_conditioned_reproducibility;retain_competing_valid_clusters")}
        decision["decision_id"] = canonical_hash(decision)
        if result.method_evidence:
            (self.service.work_dir / "method_evidence.json").write_text(json.dumps(result.method_evidence, indent=2))
        self.export(result, config, candidates, decision)
        for pose in result.poses:
            summary = pose.interaction_summary
            cid = summary["research_candidate_id"]
            # r67 contract: research recommendation requires the primary to be
            # research-qualified (reproduced, certified); a selector primary that
            # fails the recommendation gate is displayed as primary but is NOT
            # recommended ( attribution: this inconsistency was caught by
            # test_physical_validity_does_not_recommend_unreproduced_alternatives).
            summary["is_recommended"] = cid in recommended_ids
            summary["is_competing"] = cid in set(competing_ids)
            _delivery_row = _cand_by_id.get(cid) or {}
            summary["delivery_status"] = _delivery_row.get("delivery_status")
            summary["delivery_reason"] = _delivery_row.get("delivery_reason")
            summary["generic_validation"] = _delivery_row.get("generic_validation")
            summary["specialized_validation"] = _delivery_row.get("specialized_validation")
            summary["specialized_protocol_id"] = _delivery_row.get("specialized_protocol_id")
            summary["unresolved_checks"] = _delivery_row.get("unresolved_checks") or []
            summary["selected_candidate_id"] = _delivery_row.get("selected_candidate_id")
            summary["engine_baseline_candidate_id"] = _delivery_row.get("engine_baseline_candidate_id")
            summary["research_decision_id"] = decision["decision_id"]
            summary["research_decision_state"] = state
        # R51/B: the declared-state delivery leads the display, 3D viewer and
        # export bundle; the remaining poses keep their order.
        if _declared_binding and _declared_binding.get('status') == 'bound':
            _target = _declared_binding.get('candidate_id')
            result.poses.sort(key=lambda p: 0 if (p.interaction_summary or {}).get(
                'research_candidate_id') == _target else 1)
        result.display_poses = result.poses[:9]
        for index, pose in enumerate(result.display_poses):
            pose.mode = index + 1
        self._rewrite_display_artifacts(result)
        self._refresh_primary_pharmacophore(result)
        result.research_decision = decision
        enr = getattr(self, "_latest_enrichment", None) or {}
        return {
            "decision": decision,
            "readiness": readiness,
            "identity": identity,
            "mutagenesis_plan": mutation_plan,
            "structure_complex_profile": enr.get("structure_complex_profile") or {},
            "crystal_relaxation": enr.get("crystal_relaxation") or {},
            "atomic_interactions_primary": enr.get("atomic_interactions_primary") or [],
        }

    def _rewrite_display_artifacts(self, result):
        """Rewrite legacy display files from the final post-selection order."""
        root = self.service.work_dir
        display = result.display_poses or []
        try:
            pdbqt = "".join(p.pdbqt_content for p in display if p.pdbqt_content)
            if pdbqt:
                (root / "ligand_out.pdbqt").write_text(pdbqt)
            sdf_parts = []
            for pose in display:
                if not pose.sdf_content:
                    continue
                content = pose.sdf_content.rstrip()
                while content.endswith("$$$$"):
                    content = content[:-4].rstrip()
                if content:
                    sdf_parts.append(content + "\n$$$$\n")
            if sdf_parts:
                (root / "ligand.sdf").write_text("".join(sdf_parts))
            from app.modules.analysis.pose_finalization import format_pose_table
            table = format_pose_table(display)
            for name in ("docking.log", "docking_log.txt"):
                (root / name).write_text(table)
        except OSError:
            # Display files are presentation artifacts; the decision and export
            # bundle remain authoritative if a legacy file cannot be rewritten.
            pass

    def _refresh_primary_pharmacophore(self, result):
        """Recompute presentation pharmacophore from the final primary pose."""
        if not result.poses or not result.poses[0].sdf_content:
            return
        try:
            from app.modules.analysis.pharmacophore_extractor import extract_pharmacophore
            primary = result.poses[0]
            result.pharmacophore = extract_pharmacophore(
                ligand_sdf_content=primary.sdf_content,
                interactions=primary.interaction_summary or {})
        except (ImportError, OSError, ValueError, TypeError):
            # Keep the pre-existing pharmacophore if extraction is unavailable;
            # the decision and per-candidate contacts remain authoritative.
            pass

    def export(self, result, config, candidates, decision):
        root = self.service.work_dir
        # A publication copy needs O(candidates) space; refuse to start when the
        # volume cannot hold it instead of failing halfway with ENOSPC (7FRX:
        # a 30 GB staging tree filled the disk and corrupted the cache write).
        try:
            import shutil as _sh
            free_gb = _sh.disk_usage(str(root)).free / 2**30
            needed_gb = max(2.0, len(candidates) * 0.02)   # ~20 MB per candidate upper bound
            if free_gb < needed_gb:
                raise RuntimeError(
                    f'insufficient_disk_for_publication: free={free_gb:.1f}GB '
                    f'needed~{needed_gb:.1f}GB for {len(candidates)} candidates')
        except RuntimeError:
            raise
        except Exception as _space_exc:
            logger.warning('发布前空间检查失败（继续）: %s', _space_exc)
        bundle = Path(tempfile.mkdtemp(prefix="research_bundle_", dir=root))
        def write(name, value):
            (bundle / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
        write("decision.json", decision)
        # R65/T01: no cross-state unique primary => the first displayed pose is
        # a display candidate, labelled with its chemical state and candidate id.
        if not decision.get("primary_candidate_id") and result.poses:
            _delivery_id = decision.get("delivery_candidate_id")
            _delivery_pose = next(
                (p for p in result.poses
                 if (p.interaction_summary or {}).get("research_candidate_id") == _delivery_id),
                None)
            _pose = _delivery_pose or result.poses[0]
            _summary = _pose.interaction_summary or {}
            _state = _summary.get("ligand_microstate") or {}
            _base = decision.get("delivery_status") == "hypothesis_pending_specialized_validation"
            write("top1-label.json", {
                "label": ("BASE_HYPOTHESIS_PENDING_SPECIALIZED_VALIDATION" if _base
                          else "DISPLAY_CANDIDATE_NO_GLOBAL_PRIMARY"),
                "chemical_state_id": _state.get("chemical_state_id"),
                "candidate_id": _summary.get("research_candidate_id"),
                "delivery_status": decision.get("delivery_status"),
                "delivery_reason": _summary.get("delivery_reason"),
                "specialized_validation": _summary.get("specialized_validation"),
                "note": ("base-engine prediction; specialized validation pending; "
                         "not a research recommendation" if _base else
                         "per-state hypothesis only; not a globally most-reliable binding mode"),
            })
        write("candidates.json", candidates)
        from app.modules.benchmark.candidate_evidence import evidence_table
        evidence = evidence_table([asdict(p) for p in result.poses], result.method_evidence)
        write("candidate-evidence.json", evidence)
        write("method-evidence.json", result.method_evidence)
        supplementary = getattr(result, 'supplementary_candidates', None) or []
        if supplementary:
            write("supplementary-candidates.json", supplementary)
            for entry in supplementary:
                source = Path(entry.get('sdf_path') or '')
                if source.is_file():
                    (bundle / f"supplementary-{entry['candidate_id']}.sdf").write_text(
                        source.read_text())
                own = (entry.get('own_receptor') or {}).get('path')
                if own and Path(own).is_file():
                    shutil.copyfile(own, bundle / f"supplementary-receptor-{entry['candidate_id'][:16]}.pdb")
        write("protocol.json", asdict(config))
        write("receptor-preparation.json", self.service.receptor_preparation_manifest)
        for name in ("sampling_budget.json",):
            if (root / name).exists():
                shutil.copyfile(root / name, bundle / name)
        if (root / "research_study.json").exists():
            shutil.copyfile(root / "research_study.json", bundle / "study.json")
        for pose, candidate in zip(result.poses, candidates):
            if pose.sdf_content:
                (bundle / f"candidate-{candidate['candidate_id']}.sdf").write_text(pose.sdf_content)
            report = candidate["validation"] or {}
            rec = report.get("receptor_path")
            if rec and Path(rec).exists():
                shutil.copyfile(rec, bundle / f"receptor-{report['receptor_sha256']}.pdb")
        # The ledger describes all runs, including failures; copy raw artifacts
        # from those run directories, not only the selected candidate.
        ledger = root / "sampling_runs.json"
        artifact_map = {}
        def copy_artifact(source, relative):
            source = Path(source)
            if not source.is_file(): return
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            artifact_map[str(source.resolve())] = {"path": str(relative), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        if ledger.exists():
            shutil.copyfile(ledger, bundle / "sampling_runs.json")
            for index, run in enumerate(json.loads(ledger.read_text())):
                folder = Path(run["artifact_directory"])
                for source in folder.rglob("*"):
                    if source.is_file() and source.suffix in {".pdb", ".pdbqt", ".sdf", ".json", ".log", ".txt"}:
                        copy_artifact(source, Path("runs") / str(index) / source.relative_to(folder))
        # the pre-search prepared-ligand registry and the frozen
        # authority travel with the bundle so candidate ids can be traced back
        # to the exact input object and policy.
        for name, relative in (("prepared_ligands.json", "prepared-ligands.json"),
                               ("prepared_state_authority.json", "prepared-state-authority.json")):
            if (root / name).exists():
                copy_artifact(root / name, relative)
        # Validation evidence is produced per BATCH; store each batch once and
        # let candidates reference it rather than duplicating batch payloads per candidate.
        validation_index = stage_validation_batches(candidates, copy_artifact)
        if validation_index['candidates']:
            write("validation/index.json", validation_index)
        for relative, source in receptor_preparation_audit_artifacts(root):
            copy_artifact(source, relative)
        # Preserve every requested replicate, including failed runs and raw trajectories.
        md_evidence = []
        for pose in result.poses:
            record = (pose.interaction_summary or {}).get("md_stability")
            if not record:
                continue
            md_evidence.append(record)
            for index, replicate in enumerate(record.get("replicates") or [record]):
                directory = replicate.get("md_dir")
                if not directory or not Path(directory).is_dir():
                    continue
                relative = Path("md") / (pose.interaction_summary["research_candidate_id"]) / f"replicate_{index:02d}"
                for source in sorted(Path(directory).rglob("*")):
                    if source.is_file():
                        copy_artifact(source, relative / source.relative_to(directory))
                parameter_file=Path(directory)/'ligand-parameterization.json'
                if parameter_file.is_file():
                    parameters=json.loads(parameter_file.read_text())
                    resources=list(parameters.get('forcefield_artifacts') or [])
                    base_resources=Path(directory)/'forcefield-artifacts.json'
                    if base_resources.is_file():resources.extend(json.loads(base_resources.read_text()))
                    if parameters.get('charge_model_path'):
                        resources.append({'path':parameters['charge_model_path'],'sha256':parameters['charge_model_sha256']})
                    for resource in resources:
                        source=Path(resource['path'])
                        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=resource['sha256']:
                            raise ValueError('MD_parameter_resource_changed')
                        copy_artifact(source,Path('md/parameter-resources')/(resource['sha256']+source.suffix))
        write("md-evidence.json", md_evidence)
        for source in root.glob("*"):
            if source.is_file() and source.suffix in {".pdb", ".pdbqt", ".sdf"}:
                copy_artifact(source, Path("prepared") / source.name)
        for source in (root / "research_inputs").glob("*"):
            copy_artifact(source, Path("inputs") / source.name)
        for source in (root / "joint_predictions").rglob("*"):
            if source.is_file():
                copy_artifact(source, Path("joint-predictions") / source.relative_to(root / "joint_predictions"))
        actual_engines = sorted({(p.interaction_summary or {}).get("execution_engine") for p in result.poses}
                                - {None, "unknown"})
        engine_name = actual_engines[0] if len(actual_engines) == 1 else None
        binary = shutil.which(engine_name) if engine_name else None
        engine_info = {"name": engine_name, "actual_engines": actual_engines, "requested_engine": config.force_engine,
                       "path": binary, "sha256": None, "version": None}
        if binary:
            engine_info["sha256"] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
            try:
                process = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15)
                engine_info["version"] = (process.stdout + process.stderr).strip()
            except (OSError, subprocess.TimeoutExpired) as exc:
                engine_info["version_error"] = str(exc)
        write("engine.json", engine_info)
        write("artifact-map.json", artifact_map)
        with (bundle / "candidates.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "physical_status"])
            writer.writeheader()
            writer.writerows({k: c[k] for k in writer.fieldnames} for c in candidates)
        # A source snapshot plus exact package inventory permits independent review
        # and rebuilding; binary/weight availability is recorded, never invented.
        backend = Path(__file__).resolve().parents[2]
        for folder in ("app", "md_engine"):
            for source in (backend / folder).rglob("*.py"):
                if "__pycache__" not in source.parts:
                    copy_artifact(source, Path("source/backend") / source.relative_to(backend))
        for name, source in environment_specifications(backend):
            copy_artifact(source, Path("environment") / name)
        distributions = [
            {"name": d.metadata.get("Name"), "version": d.version}
            for d in importlib.metadata.distributions()
            if d.metadata is not None and d.metadata.get("Name")
        ]
        # Conda/pip can leave duplicate or broken dist-info folders whose metadata is None.
        packages = {}
        for d_info in distributions:
            name = d_info["name"]
            if name in packages:
                continue
            try:
                packages[name] = importlib.metadata.version(name)
            except Exception:
                packages[name] = d_info["version"]
        packages = dict(sorted(packages.items()))
        from rdkit import rdBase
        write("environment.json", {"python": sys.version, "executable": sys.executable, "packages": packages,
              "distribution_inventory": distributions, "rdkit_runtime_version": rdBase.rdkitVersion})
        from app.modules.analysis.physical_validation import runtime_identity
        try:
            write("validation-environment.json", runtime_identity())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            write("validation-environment.json", {"sha256": None, "error": str(exc)})
        write("artifact-map.json", artifact_map)
        replay = Path(__file__).with_name("research_replay.py")
        if replay.exists(): shutil.copyfile(replay, bundle / "replay.py")
        md_replay=Path(__file__).with_name("md_replay.py")
        if md_replay.exists():shutil.copyfile(md_replay,bundle/"md-replay.py")
        methods = (f"Protocol: {config.protocol_version}\n"
                   f"Requested engine: {config.force_engine}; scoring: {config.scoring_function}.\n"
                   f"Experimental pH assumption: {config.experimental_ph} ± {config.ph_tolerance}.\n"
                   "Physical validation: isolated PoseBusters 0.3.1 dock checks plus prepared-state identity, "
                   "coordinate stereochemistry and search region. Exact versions and raw metrics are in candidates.json.\n"
                   "No experimental pose is used by physical validation. No experimental affinity is inferred from docking scores.\n"
                   "Different ligand charge/protomer states remain parallel hypotheses unless an external population model supplies weights; raw docking scores are compared only within one exact state.\n"
                   "Recommended/competing/indeterminate decisions follow recorded eligibility and repeat evidence.\n"
                   "PoseBusters reference: https://doi.org/10.1039/D3SC04185A\n")
        (bundle / "methods.txt").write_text(methods)
        (bundle / "REPLAY.md").write_text(
            "# Independent replay\n\nUse the recorded preparation interpreter and engine binaries. "
            "Create a separate validation environment from environment/requirements-validation.lock.\n\n"
            "Verify without executing bundled code: `python replay.py`.\n\n"
            "Recompute into a new directory: `python replay.py --run --out NEW_DIRECTORY "
            "--validation-python /absolute/path/to/validation/bin/python`. "
            "The runtime checks source/input hashes, engine hash, preparation packages and validation inventory. "
            "For joint prediction add --boltz-python /absolute/path/to/boltz/bin/python and "
            "--boltz-cache /absolute/path/to/model/cache. Protenix requests additionally require "
            "--protenix-python and --protenix-cache. The saved environment and resource hashes are required. "
            "Inspect the new decision and coordinates; verification alone is not recomputation.\n\n"
            "Docking replay recomputes preparation, classical docking and requested joint predictions. "
            "Recorded MD is a separate stage: `python md-replay.py --replicate md/CANDIDATE/replicate_00 "
            "--run --out NEW_MD_DIRECTORY --gpu 1`. It verifies the original native OpenMM identity "
            "and restores the serialized system and exact initial state. Do not transfer its evidence to a changed pose.\n")
        # Full candidate ids in every human-readable artifact: truncated ids
        # cannot be cross-checked against decision.json / candidates.csv /
        # candidate-<id>.sdf, which the plan requires to agree exactly.
        rows = "".join(f"<tr><td>{c['rank']}</td><td>{html.escape(c['candidate_id'])}</td>"
                       f"<td>{c['score']}</td><td>{c['physical_status']}</td>"
                       f"<td>{html.escape(str(c.get('delivery_status') or ''))}</td>"
                       f"<td>{html.escape('; '.join(c['blockers']))}</td></tr>"
                       for c in candidates)
        comparison = (result.method_evidence or {}).get("comparison") or {}
        method_rows = "".join(f"<tr><td>{html.escape(m['chemical_state_smiles'])}</td>"
            f"<td>{html.escape(m['model'])}</td><td>{html.escape(m['status'])}</td>"
            f"<td>{len(m['agreeing_classical_candidates'])}</td></tr>" for m in comparison.get("models", []))
        method_section = ("<h2>联合预测与同状态比较</h2><p>使用蛋白对齐后的配体 RMSD 与 4 Å 重原子接触指纹；"
            "模型采样数不作为独立重复次数。差异接触记录在 method-evidence.json。</p>"
            "<table><tr><th>化学状态</th><th>模型</th><th>比较结论</th><th>吻合的经典候选数</th></tr>"
            + method_rows + "</table>") if result.method_evidence else ""
        evidence_rows = ''.join('<tr><td>'+html.escape(c['candidate_id'])+'</td><td>'+
            html.escape(str(c.get('chemical_state')))+'</td><td>'+html.escape(c['selection_role'])+'</td><td>'+
            html.escape(str((c.get('ligand_strain') or {}).get('energy_drop')))+'</td><td>'+
            html.escape('; '.join(c.get('missing_evidence',[])))+'</td></tr>' for c in evidence['candidates'])
        evidence_section = ('<h2>候选证据与结构假设</h2><p>局部应变为同状态 MMFF 真空松弛能量下降（kcal/mol），'
            '不是结合自由能或全局构象代价。模型置信度保留原生含义，当前未输出校准正确概率。'
            '完整来源、相关采样组、结构哈希与缺失原因见 candidate-evidence.json。</p>'
            '<table><tr><th>候选</th><th>化学状态</th><th>来源角色</th><th>局部应变诊断</th><th>缺失证据</th></tr>'
            + evidence_rows + '</table>')
        context = self.service.receptor_preparation_manifest or {}
        context_section = '<h2>体系准备与适用范围</h2><pre>'+html.escape(json.dumps({
            'experimental_ph':config.experimental_ph,'ph_tolerance':config.ph_tolerance,
            'heterogen_policy':context.get('heterogen_policy'),'water_policy':context.get('water_policy'),
            'scientific_warnings':context.get('scientific_warnings'),
            'retained_components':(context.get('retained_system_context') or {}).get('components'),
            'assembly_assignment':(context.get('retained_system_context') or {}).get('biological_assembly_assignment')},
            ensure_ascii=False,indent=2))+'</pre>'
        md_rows = ''
        for pose in result.poses:
            md_record = (pose.interaction_summary or {}).get('md_stability') or {}
            for replicate in md_record.get('replicates') or ([md_record] if md_record else []):
                cells = [pose.interaction_summary['research_candidate_id'],md_record.get('solvent_model'),
                    md_record.get('parameterization_protocol'),md_record.get('experimental_ph'),md_record.get('simulation_time_ns'),replicate.get('seed'),
                    replicate.get('verdict'),replicate.get('rmsd_avg_late'),replicate.get('rmsd_max'),
                    replicate.get('contact_retention_avg_late'),replicate.get('rmsd_reference'),replicate.get('error')]
                md_rows += '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in cells)+'</tr>'
        md_section = ('<h2>动力学重复与证据冲突</h2><p>所有重复均保留；位移相对最小化前复合物，'
            '只在蛋白CA上作一次整体对齐。短程轨迹是条件下的不稳定性筛查，'
            '当前阈值尚未校准为实验正确概率。体系参数、种子、失败记录和原始轨迹见 md-evidence.json 与 md/。</p>'
            '<table><tr><th>候选</th><th>溶剂</th><th>配体参数协议</th><th>pH</th><th>每次时长 ns</th><th>种子</th><th>筛查结论</th><th>后半程平均位移 Å</th>'
            '<th>最大位移 Å</th><th>接触保持率</th><th>参照</th><th>错误</th></tr>'+md_rows+'</table>') if md_rows else ''
        # R60/M60.1 evidence surface: same receptor/candidate identity, real added
        # and renamed atoms, local repair warnings and per-state score coverage.
        air = context.get('atom_identity_restore') or {}
        repaired = context.get('pdbfixer_missing_atom_residues_repaired') or []
        cov_rows = ''
        for _a in (decision.get('alternates_by_state') or []):
            try:
                _sk = json.loads(_a.get('state_key') or '{}')
            except Exception:
                _sk = {}
            cov_rows += ('<tr><td>' + html.escape(str(_sk.get('formal_charge'))) +
                         '</td><td>' + html.escape(str(_a.get('primary_candidate_id'))) +
                         '</td><td>' + html.escape(str((_a.get('second_score_coverage') or {}).get('status') or 'unrecorded')) +
                         '</td></tr>')
        rename_rows = ''.join('<tr><td>' + html.escape(str(r.get('source_atom_id'))) +
                              '</td><td>' + html.escape(str(r.get('canonical_name'))) +
                              '</td><td>' + html.escape(str(r.get('method'))) + '</td></tr>'
                              for r in (air.get('renamed_rows') or [])[:40])
        repair_rows = ''.join('<tr><td>' + html.escape(f"{r.get('chain')}:{r.get('resname')}{r.get('residue_id')}") +
                              '</td><td>' + html.escape(', '.join(r.get('atom_names') or [])) + '</td></tr>'
                              for r in repaired)
        identity_section = (
            '<h2>受体与候选身份证据</h2>'
            '<p>受体输入 sha256：' + html.escape(str((context.get('receptor_state_selection') or {}).get('input_sha256'))) +
            '；候选总数：' + str(len(candidates)) + '（完整 ID 见上表与 candidates.json/CSV，逐一可交叉核对）。</p>'
            '<h3>原子身份恢复（重命名）</h3><p>正名 ' + str(air.get('n_renamed') or 0) + ' 个原子（通用名 ' +
            str(air.get('n_generic_before')) + '→' + str(air.get('n_generic_after')) + '；映射行 sha256 ' +
            html.escape(str(air.get('rows_sha256'))) + '）。</p>'
            + ('<table><tr><th>原原子</th><th>正名</th><th>方法</th></tr>' + rename_rows + '</table>'
               if rename_rows else '<p>无需改名（输入已为标准命名或全部逐原子映射确认）。</p>')
            + '<h3>局部修复（真实新增原子）</h3>'
            + ('<table><tr><th>残基</th><th>补入原子</th></tr>' + repair_rows + '</table>'
               if repair_rows else '<p>无补入原子。</p>')
            + '<h3>逐态第二评分覆盖</h3><table><tr><th>化学态电荷</th><th>首选候选</th><th>RTM 覆盖</th></tr>'
            + cov_rows + '</table>')
        (bundle / "report.html").write_text('<!doctype html><meta charset="utf-8"><title>分子互作研究报告</title>'
            '<style>body{font:16px system-ui;margin:3rem;max-width:1200px}td,th{padding:.6rem;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap}</style>'
            f'<h1>分子互作研究报告</h1><p>结论状态：{html.escape(decision["state"])}</p>'
            f'<p>协议：{html.escape(config.protocol_version)}</p><p>交付状态：{html.escape(str(decision.get("delivery_status")))}；'
            f'交付候选：{html.escape(str(decision.get("delivery_candidate_id")))}；'
            f'引擎基线：{html.escape(str(decision.get("engine_baseline_candidate_id")))}。</p>'
            f'<table><tr><th>序号</th><th>候选</th><th>排序分</th><th>物理资格</th><th>交付状态</th><th>未通过项</th></tr>{rows}</table>'
            + identity_section + evidence_section + context_section + method_section + md_section + f'<h2>实际方法与记录</h2><pre>{html.escape(methods)}</pre>')
        # R116 科研闭环补充交付：将结构/复合体置信度、四层证据门控、受控弛豫坐标与逐原子互作一并写入科研包并纳入 SHA256
        enr = getattr(self, "_latest_enrichment", None) or {}
        for folder_name, fname, payload in (
            ("analysis", "structure_complex_profile.json", enr.get("structure_complex_profile")),
            ("analysis", "evidence_readiness.json", enr.get("readiness")),
            ("analysis", "mutagenesis_plan.json", enr.get("mutagenesis_plan")),
            ("analysis", "atomic_interactions_primary.json", enr.get("atomic_interactions_primary")),
            ("relaxation", "crystal_relaxation.json", enr.get("crystal_relaxation")),
        ):
            if payload is not None:
                dest_dir = bundle / folder_name
                dest_dir.mkdir(parents=True, exist_ok=True)
                (dest_dir / fname).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        relax_src_dir = root / "crystal_grade_relax"
        for rel_name in ("relaxed_receptor.pdb", "relaxed_pose.sdf"):
            src_file = relax_src_dir / rel_name
            if src_file.is_file():
                (bundle / "relaxation").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_file, bundle / "relaxation" / rel_name)

        checksums = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.rglob("*") if p.is_file()}
        write("checksums.json", checksums)
        archive = bundle.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in bundle.rglob("*"):
                if p.is_file(): z.write(p, str(p.relative_to(bundle)))
        (root / "research_latest.json").write_text(json.dumps({"decision_id": decision["decision_id"],
            "bundle": str(bundle), "zip": str(archive),
            "zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "report_sha256": hashlib.sha256((bundle / "report.html").read_bytes()).hexdigest()}, indent=2))
