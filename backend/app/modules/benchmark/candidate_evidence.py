"""Reference-free candidate evidence for exports and later selection experiments."""
import hashlib
import math
from pathlib import Path
from app.modules.analysis.ligand_strain import local_strain
from app.modules.analysis.physical_validation import validation_blockers


def joint_candidate_id(method, model):
    return digest(':'.join(str(v) for v in (method.get('method'), model.get('raw_complex_sha256'),
                  method.get('chemical_state_smiles'), model.get('model'), method.get('seed'))))


def raw_registry_entry(*, candidate_id, source_run, receptor_id, structure_sha256,
                       engine, score_definition, chemical_state_id=None,
                       parent_candidate_id=None, physical_status='unknown',
                       lineage=None, extra=None):
    """Canonical raw-candidate registry record (R5.1 D00).

    Raw candidates are append-only: clustering may add member/representative
    relations but never removes or rewrites registry entries.  Evaluation labels
    (joint/RMSD/reference) never live here; they belong to the labels store.
    """
    record = {
        'schema': 'r51_raw_candidate_v1',
        'candidate_id': candidate_id,
        'parent_candidate_id': parent_candidate_id,
        'source_run': source_run,
        'chemical_state_id': chemical_state_id,
        'receptor_id': receptor_id,
        'structure_sha256': structure_sha256,
        'engine': engine,
        'score_definition': score_definition,
        'physical_status': physical_status,
        'lineage': lineage or [],
        'extra': extra or {},
    }
    for key in ('candidate_id', 'source_run', 'receptor_id', 'structure_sha256', 'engine'):
        if record[key] in (None, ''):
            raise ValueError(f'raw_registry_missing_{key}')
    return record


def physical_eligibility(pose):
    validation=(pose.get('interaction_summary') or {}).get('physical_validation') or {}
    blockers=validation_blockers(pose)
    failed=any(c.get('status')=='fail' for c in validation.get('checks',{}).values())
    return {'status':'eligible' if not blockers else 'ineligible' if failed else 'unknown','blockers':blockers}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def measurement(value, units, meaning):
    available = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return {'value': value if available else None, 'units': units, 'meaning': meaning,
            'status': 'observed' if available else 'missing',
            'missing_reason': None if available else 'not_recorded_or_nonfinite'}


def evidence_table(poses, methods=None):
    """Use only prediction evidence, never experimental coordinates or RMSD labels."""
    rows = []
    ids = set()
    for rank, pose in enumerate(poses, 1):
        s = pose.get('interaction_summary') or {}
        structure = digest(pose.get('sdf_content') or '')
        # R56/E01 fix (candidate_structure_hash_mismatch on flexible receptors):
        # the identity chain records pose_coordinate_digest (a composite that
        # also binds the flexible-receptor context), so the claimed-hash check
        # must compare against the SAME function; the plain SDF-text digest is
        # kept separately and still guards ligand_strain records.
        from app.modules.reporting.structure_bundle import pose_coordinate_digest
        expected_identity_digest = pose_coordinate_digest(pose)
        validation = s.get('physical_validation') or {}
        identity = s.get('research_candidate_id') or digest(
            structure + ':' + str(validation.get('receptor_sha256')) + ':' + str(rank))
        if identity in ids:
            raise ValueError('duplicate_candidate_evidence_identity')
        ids.add(identity)
        claimed = s.get('pose_sha256')
        if claimed and claimed != expected_identity_digest:
            raise ValueError('candidate_structure_hash_mismatch')
        strain = s.get('ligand_strain')
        if strain and strain.get('pose_sha256') != structure:
            raise ValueError('ligand_strain_pose_hash_mismatch')
        strain = strain or local_strain(pose.get('sdf_content') or '')
        rows.append({'candidate_id': identity, 'identity_source': 'research_candidate_id' if s.get('research_candidate_id') else 'derived_export_identity',
            'rank': rank, 'pose_sha256': expected_identity_digest,
            'sdf_text_sha256': structure,
            'receptor_sha256': validation.get('receptor_sha256'),
            'chemical_state': s.get('ligand_microstate'),
            'source': {'run_id': pose.get('run_id'), 'execution_engine': s.get('execution_engine'),
                       'scoring_engine': s.get('engine'), 'receptor_state_id': s.get('receptor_state_id'),
                       'provenance': s.get('execution_provenance')},
            'measurements': {
                'docking_score': measurement(pose.get('affinity'), 'kcal/mol', 'engine empirical docking score; not measured binding free energy'),
                'cnn_pose_score': measurement(s.get('cnn_pose_score'), 'dimensionless', 'model internal pose score; not calibrated correctness probability'),
                'cnn_affinity': measurement(s.get('cnn_affinity'), 'model_native', 'model affinity output; interpretation requires engine provenance'),
                'replicate_count': measurement(s.get('replicate_count'), 'count', 'observed support; correlated evidence is not independent experiments'),
                'sampling_convergence': measurement(s.get('sampling_convergence'), 'dimensionless', 'pipeline sampling statistic; not calibrated probability')},
            'physical_validation': validation or None,
            'physical_eligibility':physical_eligibility(pose),
            'contacts': s.get('cluster_interaction_consensus'),
            'sampling': s.get('replicate_statistics_by_condition'),
            'ligand_strain': strain,
            'missing_evidence': [name for name, value in {
                'chemical_state': s.get('ligand_microstate'), 'receptor_identity': validation.get('receptor_sha256'),
                'contacts': s.get('cluster_interaction_consensus'), 'physical_validation': validation,
                'ligand_strain': strain if strain.get('status')=='observed' else None}.items() if value is None or value == {}],
            'selection_role': 'classical_ranked_candidate'})
    classical_count = len(rows)
    for method in (methods or {}).get('records', []):
        for model in method.get('candidates', []):
            identity = joint_candidate_id(method, model)
            if identity in ids: raise ValueError('duplicate_candidate_evidence_identity')
            ids.add(identity)
            validation = model.get('physical_validation') or {}
            hashes, unavailable = {}, []
            joint_sdf = None
            for field, expected in (('sdf_path', None), ('receptor_path', validation.get('receptor_sha256')),
                                    ('raw_complex_path', model.get('raw_complex_sha256'))):
                try:
                    content = Path(model[field]).read_bytes()
                    if field == 'sdf_path': joint_sdf = content.decode()
                    hashes[field] = hashlib.sha256(content).hexdigest()
                    if expected and expected != hashes[field]:
                        raise ValueError('joint_candidate_artifact_hash_mismatch:' + field)
                except (OSError, KeyError):
                    hashes[field] = None; unavailable.append(field)
            strain = local_strain(joint_sdf) if joint_sdf else {'status':'unknown','reason':'missing_ligand_file','energy_drop':None}
            rows.append({'candidate_id':identity,'identity_source':'joint_content_method_model_seed',
                'rank':None,'pose_sha256':hashes['sdf_path'],'receptor_sha256':hashes['receptor_path'],
                'chemical_state':{'smiles':method.get('chemical_state_smiles')},
                'source':{'execution_engine':method.get('method'),'model':model.get('model'),
                    'seed':method.get('seed'),'msa_mode':method.get('msa_mode'),
                    'raw_complex_sha256':hashes['raw_complex_path'],
                    'correlated_draw_group':digest(str(method.get('method'))+str(method.get('seed'))+
                                                 str(method.get('chemical_state_smiles'))+str(method.get('input_sha256')))},
                'measurements':{'docking_score':measurement(None,'kcal/mol','joint prediction does not supply docking energy'),
                    'receptor_ca_rmsd':measurement((model.get('alignment') or {}).get('ca_rmsd_angstrom'),'angstrom',
                        'protein-derived frame consistency; not ligand pose correctness')},
                'model_confidence':model.get('confidence'), 'model_confidence_scope':model.get('confidence_scope'),
                'physical_validation':validation or None,'alignment':model.get('alignment'),
                'physical_eligibility':physical_eligibility({'sdf_content':joint_sdf or '', 'pdbqt_content':'',
                    'interaction_summary':{'physical_validation':validation}}),
                'omitted_source_components':method.get('omitted_source_components'),
                'ligand_strain':strain,
                'missing_evidence':unavailable+(['ligand_strain'] if strain['status']!='observed' else []),
                'selection_role':'supplementary_joint_candidate'})
    return {'schema_version': '1.1', 'reference_labels_included': False,
            'scope': 'exported_classical_and_supplementary_joint_candidates; no_common_energy_order',
            'classical_count':classical_count,'joint_count':len(rows)-classical_count,
            'candidate_count': len(rows), 'candidates': rows}
