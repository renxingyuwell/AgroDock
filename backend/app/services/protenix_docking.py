"""Locally provisioned Protenix candidates with explicit model and input identity."""
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

from app.services.boltz_docking import BACKEND, protein_input, protein_input_with_modifications, protein_assembly_input, align_to_source, sha, validate_local_msa
from app.services.boltz_docking import omitted_prediction_components
from app.services.boltz_docking import prepare_chain_msas
from app.modules.analysis.physical_validation import runtime_identity, validate_poses, validation_blockers
from app.modules.preparation.paired_msa import prepare_paired_msas
from app.modules.preparation.pdb_hygiene_cofold import sanitize_pdb_for_cofold

MODELS = {"protenix_v1": "protenix_base_default_v1.0.0", "protenix_v2": "protenix-v2"}


def _centered_blind_validation_config(config, sdf_block: str):
    """在全盲共折叠模式（joint_prediction*）下，以预测配体自身重原子质心构造 60 Å 验证盒，
    避免 (0,0,0) 占位盒在 search_region 检查中误杀物理完全合法的共折叠构象。
    """
    sc = str(getattr(config, "system_class", "") or "").lower()
    if not sc.startswith("joint_prediction"):
        return config
    try:
        from rdkit import Chem
        mol = Chem.MolFromMolBlock(str(sdf_block).split("$$$$")[0], removeHs=True, sanitize=False)
        if mol is not None and mol.GetNumConformers() > 0 and mol.GetNumAtoms() > 0:
            conf = mol.GetConformer()
            pts = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
            cx = float(sum(p.x for p in pts) / len(pts))
            cy = float(sum(p.y for p in pts) / len(pts))
            cz = float(sum(p.z for p in pts) / len(pts))
            return replace(config, center_x=cx, center_y=cy, center_z=cz, size_x=60.0, size_y=60.0, size_z=60.0)
    except Exception:
        pass
    return config


def _evaluate_posebusters_valid(physical_validation: dict | None) -> bool:
    """判定除 box/范围外的所有化学身份、立体化学与 PoseBusters 物理化学校验是否全通过。"""
    checks = (physical_validation or {}).get("checks") or {}
    if not checks:
        return False
    pb_seen = 0
    for name, entry in checks.items():
        if name == "chemical_identity" or name == "coordinate_stereochemistry" or name.startswith("posebusters:"):
            st = str((entry or {}).get("status") or "unknown").lower()
            if name.startswith("posebusters:") and st == "pass":
                pb_seen += 1
            if st == "fail":
                return False
            if st == "unknown" and name in ("chemical_identity", "coordinate_stereochemistry"):
                return False
    return pb_seen > 0




class ProtenixDockingAdapter:
    def __init__(self, work_dir, *, method="protenix_v1", runtime=None, cache=None):
        from app.core.runtime_paths import resolve_protenix_cache, resolve_python_env
        if method not in MODELS:
            raise ValueError('unsupported_protenix_model')
        self.method, self.model = method, MODELS[method]
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        resolved_py = resolve_python_env("protenix", env_vars=("AGRODOCK_PROTENIX_PYTHON",), fallback_import="protenix")
        self.runtime = Path(runtime or resolved_py or (BACKEND / '.venvs/protenix/bin/python'))
        self.cache = Path(cache or os.environ.get('AGRODOCK_PROTENIX_CACHE') or resolve_protenix_cache()).resolve()

    # Runs inside the PROTENIX runtime and checks BOTH stages that can silently
    # rewrite declared chemistry:
    # 1. the polymer builder keeps the CCD residue under its own name, and
    # 2. the featurizer does NOT carry an active mse_to_met-style conversion
    # (AF3 SI 2.1 design rewrites MSE -> MET with Se -> S, which the r43
    # bounded run proved end-to-end: output had 0 MSE / 0 Se).
    # A runtime that removes the conversion reopens the path by itself.
    _FIDELITY_PROBE = r'''
import inspect, json, sys
from protenix.data.inference.json_parser import build_polymer
out = {}
for ccd in json.loads(sys.argv[1]):
    info = {'proteinChain': {'sequence': 'AAA', 'count': 1,
            'modifications': [{'ptmType': 'CCD_' + ccd, 'ptmPosition': 2}]}}
    try:
        arr = build_polymer(info)['atom_array']
        names = set(str(x) for x in arr.res_name)
        out[ccd] = {'preserved': ccd in names,
                    'atoms': sorted(set(str(a) for a in arr[arr.res_name == ccd].atom_name))}
    except Exception as exc:
        out[ccd] = {'preserved': False, 'error': f'{type(exc).__name__}: {exc}'[:160]}
try:
    from protenix.data.inference import json_to_feature as _feat
    src = inspect.getsource(_feat)
    # mse_to_met exists AND is actually invoked in the featurization path
    converts = ('def mse_to_met' in src) and ('mse_to_met(' in src.split('def mse_to_met', 1)[1])
    out['_featurizer_converts_mse_to_met'] = converts
except Exception as exc:
    out['_featurizer_converts_mse_to_met'] = f'probe_error:{type(exc).__name__}'
print(json.dumps(out))
'''

    def probe_modification_fidelity(self, ccds, timeout=600):
        """Prove inside the runtime that declared CCDs survive ingestion by name."""
        env = dict(os.environ, PROTENIX_ROOT_DIR=str(self.cache))
        probe = subprocess.run([str(self.runtime), '-c', self._FIDELITY_PROBE, json.dumps(sorted(ccds))],
                               capture_output=True, text=True, timeout=timeout, env=env)
        line = next((l for l in probe.stdout.splitlines() if l.strip().startswith('{')), None)
        if line is None:
            raise ValueError(f'protenix_fidelity_probe_unreadable:{(probe.stderr or "")[:160]}')
        return json.loads(line)

    def run(self, receptor, smiles, config, *, chain_id="A", chain_ids=None, msa_path=None, msa_paths=None,
            paired_msa_paths=None,
            single_sequence=False, samples=5, seed=1701, gpu=1, sampling_steps=200,
            allow_polymer_modifications=False, sanitize_receptor=True):
        if sum(bool(v) for v in (msa_path, msa_paths, single_sequence)) != 1:
            raise ValueError('provide_local_msa_or_explicit_single_sequence')
        if not 1 <= samples <= 32 or seed <= 0 or not 1 <= sampling_steps <= 1000:
            raise ValueError('invalid_protenix_sampling_budget')
        attempt = Path(tempfile.mkdtemp(prefix=self.method + '_', dir=self.work_dir))
        record = {'schema_version': '1.0', 'method': self.method, 'model_name': self.model,
                  'training_data_cutoff': '2021-09-30', 'status': 'running', 'candidates': [],
                  'rejected_samples': [],
                  'polymer_modifications': [], 'polymer_modification_policy': 'lossless_ccd_modification',
                  'seed': seed, 'samples': samples, 'sampling_steps': sampling_steps,
                  'msa_mode': 'single_sequence' if single_sequence else 'local_msa',
                  'templates': [], 'constraints': [], 'sampling_config': asdict(config),
                  'artifact_directory': str(attempt), 'binding_affinity_requested': False}
        start = time.monotonic()
        try:
            if sanitize_receptor and Path(receptor).is_file():
                clean_info = sanitize_pdb_for_cofold(receptor, attempt / 'sanitized_source_receptor.pdb')
                record['sanitized_receptor_info'] = clean_info
                if clean_info.get('sanitized') and Path(str(clean_info['sanitized_pdb'])).is_file():
                    receptor = clean_info['sanitized_pdb']
            if chain_ids is None:
                if allow_polymer_modifications:
                    sequence, mapping, modifications = protein_input_with_modifications(receptor, chain_id)
                else:
                    sequence, mapping = protein_input(receptor, chain_id)
                    modifications = []
                proteins, ligand_chain = [{'prediction_chain':'A','source_chain':chain_id,'sequence':sequence}], 'B'
            else:
                proteins, mapping, ligand_chain = protein_assembly_input(receptor, chain_ids)
                sequence = proteins[0]['sequence']
                modifications = []
                if msa_path and len(proteins) > 1:
                    raise ValueError('multichain_requires_per_chain_msa_or_explicit_single_sequence')
            record['polymer_modifications'] = modifications
            if modifications:
                # Inference fidelity is proven BEFORE the model runs: the runtime's
                # own polymer builder must keep every declared residue under its
                # CCD name.  A "preserved" flag missing here means the runtime
                # would silently re-write the chemistry, exactly the boltz MSE->MET
                # failure this probe exists to prevent.
                fidelity = self.probe_modification_fidelity({m['ccd'] for m in modifications})
                record['modification_fidelity_probe'] = fidelity
                declared = {m['ccd'] for m in modifications}
                if fidelity.get('_featurizer_converts_mse_to_met') is True and 'MSE' in declared:
                    # AF3-design conversion: declared MSE never reaches the model as
                    # MSE (Se becomes SD/S).  Refuse BEFORE inference instead of
                    # shipping a MET model that pretends the chemistry was modelled.
                    raise ValueError('protenix_runtime_cannot_preserve_modification:MSE')
                lost = sorted(c for c, r in fidelity.items()
                              if isinstance(r, dict) and not r.get('preserved'))
                if lost:
                    raise ValueError('protenix_runtime_cannot_preserve_modification:' + ','.join(lost))
            record['residue_map'] = mapping
            record['protein_chains'] = proteins
            record['ligand_chain'] = ligand_chain
            omitted = omitted_prediction_components(receptor)
            record['omitted_source_components'] = omitted
            record['chain_mapping_policy'] = 'global_protein_CA_identical_sequence_permutation_search'
            validation_config = replace(config, system_class='joint_prediction_omits_source_components') if omitted else config
            shutil.copyfile(receptor, attempt / 'source_receptor.pdb')
            record['source_receptor_sha256'] = sha(receptor)
            protein_entities = []
            for p in proteins:
                entity = {'proteinChain': {'sequence': p['sequence'], 'count': 1}}
                # AF3-style CCD modifications: the sequence keeps the canonical
                # parent letter and the CCD replaces it at the declared position,
                # so the modified chemistry (e.g. the Se of MSE) enters the model.
                chain_mods = [m for m in modifications
                              if m.get('source_chain') == p['source_chain']]
                if chain_mods:
                    entity['proteinChain']['modifications'] = [
                        {'ptmType': 'CCD_' + m['ccd'], 'ptmPosition': m['position']}
                        for m in chain_mods]
                protein_entities.append(entity)
            msas = prepare_chain_msas(proteins, attempt, msa_path=msa_path, msa_paths=msa_paths, single_sequence=single_sequence)
            record['chain_msas'] = msas
            pairing_audit = None
            paired_records = []
            if paired_msa_paths is not None:
                if single_sequence or msa_paths is None:
                    raise ValueError('paired_msa_requires_per_chain_unpaired_msa_paths')
                paired_records, pairing_audit = prepare_paired_msas(proteins, attempt, paired_msa_paths)
            record['paired_chain_msas'] = paired_records
            record['msa_pairing_audit'] = pairing_audit
            record['msa_pairing_policy'] = (pairing_audit or {}).get('policy', 'unpaired_per_chain; no_user_paired_alignment')
            for entity, msa in zip(protein_entities, msas):
                if msa['path']: entity['proteinChain']['unpairedMsaPath'] = msa['path']
            for entity, paired in zip(protein_entities, paired_records):
                entity['proteinChain']['pairedMsaPath'] = paired['path']
            if msa_path: record['msa_sha256'] = sha(attempt / 'msa.a3m')
            input_path = attempt / 'study.json'
            input_path.write_text(json.dumps([{'name': 'study', 'sequences': protein_entities + [
                {'ligand': {'ligand': smiles, 'count': 1}}]}], indent=2))
            record['input_sha256'] = sha(input_path)
            record['environment'] = runtime_identity(self.runtime)
            if record['environment']['identity']['packages'].get('protenix') != '2.0.0':
                raise ValueError('protenix_adapter_version_not_validated')
            required = [f'checkpoint/{self.model}.pt', 'common/components.cif',
                        'common/components.cif.rdkit_mol.pkl', 'common/clusters-by-entity-40.txt',
                        'common/obsolete_release_date.csv']
            # Provisioning is separate from inference; a requested model is never
            # silently replaced by another model when its download is unavailable.
            record['weights'] = {}
            for name in required:
                path = self.cache / name
                if not path.is_file():
                    raise ValueError('protenix_resource_not_provisioned: ' + name)
                record['weights'][name] = sha(path)
            command = [str(self.runtime), str(Path(__file__).with_name('protenix_inference_worker.py')),
                       '--input', str(input_path), '--out', str(attempt / 'output'), '--model', self.model,
                       '--seed', str(seed), '--samples', str(samples), '--steps', str(sampling_steps),
                       '--msa', 'true' if msa_path or msa_paths else 'false']
            record['command'] = command
            record['runtime_options'] = {'LAYERNORM_TYPE': 'torch', 'CUDA_VISIBLE_DEVICES': str(gpu),
                                         'PYTHONHASHSEED': str(seed), 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
            (attempt / 'method.json').write_text(json.dumps(record, indent=2))
            env = dict(os.environ, PROTENIX_ROOT_DIR=str(self.cache), **record['runtime_options'])
            with (attempt / 'prediction.log').open('w') as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=7200)
            if process.returncode:
                raise RuntimeError(f'protenix_exit_{process.returncode}')
            folder = attempt / f'output/study/seed_{seed}/predictions'
            cifs = sorted(folder.glob('study_sample_*.cif'))
            if len(cifs) != samples:
                raise ValueError('protenix_output_cardinality_mismatch')
            for cif in cifs:
                output = attempt / cif.stem
                command = [str(self.runtime), str(Path(__file__).with_name('protenix_structure_worker.py')),
                           '--cif', str(cif), '--smiles', smiles, '--out', str(output)]
                command += ['--protein-chains'] + [p['prediction_chain'] for p in proteins] + ['--ligand-chain',ligand_chain]
                try:
                    process = subprocess.run(command, capture_output=True, text=True, timeout=120)
                    (attempt / (cif.stem + '_conversion.log')).write_text(process.stdout + process.stderr)
                    if process.returncode:
                        err_tail = (process.stderr or process.stdout or '')[-1000:].strip()
                        raise RuntimeError('protenix_chemical_conversion_failed: ' + err_tail)
                    alignment = align_to_source(output, receptor, mapping)
                    sdf = (output / 'ligand_aligned.sdf').read_text()
                    receptor_path = output / 'receptor_aligned.pdb'
                    pose = SimpleNamespace(sdf_content=sdf, pdbqt_content='', interaction_summary={
                        'ligand_microstate': {'smiles': smiles}, 'receptor_conformation': {
                            'status': 'ready', 'mode': 'joint_prediction',
                            'pose_sdf_sha256': hashlib.sha256(sdf.encode()).hexdigest(),
                            'pdb_path': str(receptor_path), 'pdb_sha256': sha(receptor_path)}})
                    pose_validation_config = _centered_blind_validation_config(validation_config, sdf)
                    validate_poses([pose], None, pose_validation_config, output / 'validation')
                    pb_valid = _evaluate_posebusters_valid(pose.interaction_summary.get('physical_validation'))
                    confidence = json.loads((folder / cif.name.replace('study_sample_', 'study_summary_confidence_sample_').replace('.cif', '.json')).read_text())
                    record['candidates'].append({'model': cif.stem, 'sdf_path': str(output / 'ligand_aligned.sdf'),
                        'receptor_path': str(receptor_path), 'raw_complex_path': str(cif), 'raw_complex_sha256': sha(cif),
                        'confidence': confidence, 'confidence_scope': 'Protenix internal; not experimental probability',
                        'docking_energy': None, 'alignment': alignment,
                        'posebusters_valid': pb_valid,
                        'physical_validation': pose.interaction_summary['physical_validation'],
                        'physical_blockers': validation_blockers(pose), 'selection_status': 'supplementary_method_candidate'})
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
                    # 单样本转换或理化校验失败仅剔除该采样，避免连坐其余合法样本
                    record['rejected_samples'].append({'model': cif.stem, 'error': str(exc)[-1000:]})
                    continue
            if not record['candidates']:
                last_err = record['rejected_samples'][-1]['error'] if record['rejected_samples'] else 'no_valid_candidates'
                raise RuntimeError(f'protenix_all_samples_failed: {last_err}')
            record['determinism'] = json.loads((attempt / 'determinism.json').read_text())
            record['status'] = 'completed'
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            record.update(status='failed', error=str(exc))
        finally:
            record['elapsed_seconds'] = time.monotonic() - start
            (attempt / 'method.json').write_text(json.dumps(record, indent=2, allow_nan=False))
        return record
