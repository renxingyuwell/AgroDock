"""Bind repeat dynamics to the current pose and prepared receptor."""
import hashlib
from pathlib import Path


REQUIRED_ARTIFACTS={'md_config.json','system.xml','initial-state.xml','prepared-complex.pdb',
                    'trajectory.dcd','forcefield-artifacts.json','ligand-parameterization.json'}
COMMON_PROTOCOL_KEYS={'experimental_ph','ligand_parameterization_protocol','solvent_model','solvent',
                      'simulation_time_ns','equilibrium_time_ns','timestep_fs','temperature_k','pressure_bar',
                      'constraints','protein_position_restraints','output_frequency_ps'}


def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def md_evidence_blockers(pose, *, required=False):
    summary=getattr(pose,'interaction_summary',None) or {}
    record=summary.get('md_stability')
    if not record:return ['selected_pose_md_evidence_missing'] if required else []
    blockers=[]
    if record.get('verdict')!='stable':blockers.append('selected_pose_not_passed_short_md_screen')
    expected=hashlib.sha256((getattr(pose,'sdf_content',None) or '').encode()).hexdigest()
    receptor=(summary.get('physical_validation') or {}).get('receptor_sha256')
    if record.get('pose_sha256')!=expected:blockers.append('selected_pose_md_structure_mismatch')
    if not receptor or record.get('receptor_sha256')!=receptor:blockers.append('selected_pose_md_receptor_mismatch')
    repeats=record.get('replicates') or []
    aggregate_protocol=record.get('md_protocol') or {}
    if set(aggregate_protocol)!=COMMON_PROTOCOL_KEYS:
        blockers.append('selected_pose_md_protocol_declaration_incomplete')
    seeds=[r.get('seed') for r in repeats]
    valid_seeds=all(type(s) is int and 0<s<2**31 for s in seeds)
    if len(repeats)<3 or not valid_seeds or len(set(seeds))!=len(seeds):
        blockers.append('selected_pose_md_independent_replicates_incomplete')
    if record.get('requested_replicates')!=len(repeats) or record.get('completed_replicates')!=len(repeats):
        blockers.append('selected_pose_md_replicates_incomplete')
    for repeat in repeats:
        if repeat.get('verdict')!='stable':blockers.append('selected_pose_md_replicate_not_stable')
        if repeat.get('pose_sha256')!=expected or repeat.get('receptor_sha256')!=receptor:
            blockers.append('selected_pose_md_replicate_identity_mismatch')
        if repeat.get('rmsd_reference')!='prepared_complex_before_minimization':
            blockers.append('selected_pose_md_initial_reference_not_verified')
        protocol=repeat.get('md_protocol') or {}
        if set(protocol)!=COMMON_PROTOCOL_KEYS|{'random_seed'} or protocol.get('random_seed')!=repeat.get('seed'):
            blockers.append('selected_pose_md_replicate_protocol_declaration_incomplete')
        elif any(protocol.get(key)!=aggregate_protocol.get(key) for key in COMMON_PROTOCOL_KEYS):
            blockers.append('selected_pose_md_replicate_protocol_mismatch')
        artifacts=repeat.get('artifact_sha256') or {}
        if set(artifacts)!=REQUIRED_ARTIFACTS or any(
                not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value)
                for value in artifacts.values()):
            blockers.append('selected_pose_md_raw_artifact_identity_incomplete')
        directory=repeat.get('md_dir')
        if directory and Path(directory).is_dir() and any(
                not (Path(directory)/name).is_file() or _sha256(Path(directory)/name)!=digest
                for name,digest in artifacts.items()):
            blockers.append('selected_pose_md_raw_artifact_changed')
    return list(dict.fromkeys(blockers))
