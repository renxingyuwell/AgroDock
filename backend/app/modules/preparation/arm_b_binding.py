"""Arm-B prepared-ligand binding ( contract).

The closed-conformer arm docks conformers of ``ligand_prepared.sdf``.  Every
candidate it produces must name the *registered* prepared-ligand object that
produced that file, because finalize resolves ``prepared_ligand_id`` /
``prepared_state_id`` through ``run_id``.

Two mistakes this module makes impossible:

* taking the first record of ``prepared_ligands.json`` -- on a multi-microstate
  case index 0 is the neutral state while the prepared SDF can be the charged
  one, so the candidate would claim a chemical state it never used;
* minting a synthetic run id (1000) that no registry record owns, which finalize
  silently turns into ``prepared_ligand_id = None``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def prepared_state_id_of(prep_sdf_path) -> Tuple[Optional[str], Optional[str]]:
    """(canonical smiles, chemical_state_id) of the prepared input SDF."""
    from rdkit import Chem
    from app.modules.preparation.state_identity import chemical_state_id

    mol = Chem.MolFromMolFile(str(prep_sdf_path))
    if mol is None:
        return None, None
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    policy = None
    man = Path(prep_sdf_path).parent / 'prepared_state_authority.json'
    if man.is_file():
        try:
            policy = (json.loads(man.read_text()) or {}).get('identity_policy')
        except Exception:
            policy = None
    return smiles, chemical_state_id(smiles, policy=policy)


def bind_prepared_record(prep_sdf_path, registry: Dict[int, Dict[str, Any]],
                         receptor_state_id: Optional[str]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Bind the prepared SDF to its registry record.

    Order: chemical state -> receptor context -> input replicate/conformer ->
    oldest run.  Returns ``(record_with__run_id, reason)``; ``(None, reason)``
    means the arm must not produce candidates.
    """
    smiles, want = prepared_state_id_of(prep_sdf_path)
    if not want:
        return None, 'prepared_state_unresolved'
    cands = [dict(rec, _run_id=rid) for rid, rec in sorted(registry.items())
             if isinstance(rec, dict) and rec.get('chemical_state_id') == want]
    if not cands:
        return None, 'no_registry_record_for_prepared_state'
    if receptor_state_id:
        ctx_ok = [r for r in cands
                  if (r.get('preparation_context') or {}).get('receptor_state_id')
                  in (None, receptor_state_id)]
        if ctx_ok:
            cands = ctx_ok
    inputs = [r for r in cands
              if (r.get('preparation_context') or {}).get('replicate_index', 1) == 1
              and (r.get('preparation_context') or {}).get('conformer_index', 1) == 1]
    rec = dict((inputs or cands)[0])
    rec['_binding'] = {'basis': 'chemical_state_id+receptor_context'
                                 + ('+input_replicate' if inputs else ''),
                       'prepared_smiles': smiles,
                       'chemical_state_id': want,
                       'n_records_for_state': len(cands)}
    return rec, rec['_binding']['basis']


def b_run_id_for_row(row: Dict[str, Any], run_ids: Dict[int, int],
                     fallback_index: int) -> Optional[int]:
    """Resolve the run that produced THIS row.

    The arm returns one row per (conformer, model), so several rows share one
    conformer and therefore one registered run.  Keying by the flattened pose
    ordinal mismatched rows 2..n and returned None for every later conformer
    (review: 2 conformers x 3 models -> 101/102/None/None...).
    """
    conf = row.get('conf')
    if conf is None:
        conf = (row.get('extra') or {}).get('conf')
    key = int(conf) if conf is not None else int(fallback_index)
    return run_ids.get(key)


def candidate_provenance(record: Dict[str, Any], *, identity_smiles: Optional[str],
                         identity_verified: bool, prepared_sdf_sha256: Optional[str],
                         closed_conf_id: int, model, engine_fields: Dict[str, Any],
                         arm_smiles: Optional[str]) -> Dict[str, Any]:
    """Build the interaction summary a B candidate carries.

    ``chemical_reconstruction.chemical_identity`` is the field the shared
    qualification entry reads; without it identity stays 'unknown' no matter how
    clean the round-trip was.
    """
    ctx = (record or {}).get('preparation_context') or {}
    out = {
        'generator': 'closed_conformer_gnina',
        'conditional_alternate_source': 'closed_conformer_source_energy',
        'closed_conf_id': closed_conf_id,
        'closed_model': model,
        'engine': engine_fields.get('engine', 'gnina'),
        'execution_engine': engine_fields.get('engine', 'gnina'),
        'scoring_function': engine_fields.get('scoring'),
        'engine_argv': engine_fields.get('argv'),
        'engine_out_sha256': engine_fields.get('engine_out_sha256'),
        # the EXECUTED program and its CNN setting, never a potential name
        'engine_binary': engine_fields.get('engine_binary'),
        'engine_binary_sha256': engine_fields.get('engine_binary_sha256'),
        'cnn_scoring': engine_fields.get('cnn_scoring'),
        'cnn_model': engine_fields.get('cnn_model'),
        'source_run': 'closed_conformer_%02d' % closed_conf_id,
        'receptor_state_id': ctx.get('receptor_state_id'),
        'chemical_reconstruction': {
            'schema_version': '1.0',
            'status': 'verified' if identity_verified else 'failed',
            'method': 'authority_template_restore',
            'chemical_identity': identity_smiles,
            'prepared_sdf_sha256': prepared_sdf_sha256,
            'authority_sha256': (record or {}).get('authority_sha256'),
        },
        'ligand_microstate': {
            'smiles': arm_smiles,
            'chemical_state_id': (record or {}).get('chemical_state_id'),
            'prepared_state_id': (record or {}).get('prepared_state_id'),
            'prepared_ligand_id': (record or {}).get('prepared_ligand_id'),
            'microstate_index': ctx.get('microstate_index', 1),
            'formal_charge': ctx.get('formal_charge'),
            'arm': 'B_closed_conformer',
        },
        'prepared_ligand_binding': {
            'source': 'pre_search_registry',
            'run_id': (record or {}).get('_run_id'),
            'basis': ((record or {}).get('_binding') or {}).get('basis'),
            'sdf_sha256': (record or {}).get('sdf_sha256'),
            'pdbqt_sha256': (record or {}).get('pdbqt_sha256'),
            'atom_map_sha256': (record or {}).get('atom_map_sha256'),
            'preparation_context_sha256': (record or {}).get('preparation_context_sha256'),
        },
    }
    return out
