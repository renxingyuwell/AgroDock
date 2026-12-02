"""pre-search prepared-ligand object registry.

A ``prepared_ligand_id`` names the exact ligand object that STARTED a docking
run: the SDF written before conversion, the PDBQT snapshot handed to the
engine, its atom map (REMARK SMILES / IDX + atom names/types) and the
preparation context.  Output pose coordinates have their own candidate/pose
ids and are never hashed into this id.

Records are appended and persisted atomically BEFORE the engine subprocess is
launched.  ``finalize`` only looks ids up; it never recomputes them from an
output pose SDF.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

REGISTRY_NAME = 'prepared_ligands.json'


def _sha_text(text: str) -> str:
    return hashlib.sha256((text or '').encode()).hexdigest()


def ligand_atom_map_sha256(pdbqt_text: str) -> Optional[str]:
    """Identity-relevant atom map of an engine ligand PDBQT.

    Uses the Meeko REMARK SMILES/IDX lines plus the engine atom names and
    types.  Coordinates are deliberately excluded: the map must not change
    when a conformer is re-embedded."""
    rows: List[str] = []
    for line in (pdbqt_text or '').splitlines():
        if line.startswith('REMARK SMILES'):
            rows.append(line.strip())
        elif line.startswith(('ATOM', 'HETATM')):
            fields = line.split()
            if len(fields) >= 3:
                rows.append(f'{fields[2]}|{line[77:79].strip()}')
    return _sha_text('\n'.join(rows)) if rows else None


def sdf_atom_map_sha256(sdf_text: str) -> Optional[str]:
    """Identity-relevant atom map of an SDF ligand input.

    The previous version sliced fixed columns and ended up hashing coordinates:
    CCO and CCN at the same coordinates produced the same map, and moving an
    O along z changed it.  The map must be the atom sequence the engine sees
    (element per atom, file order), computed from a real SDF parse.
    """
    from rdkit import Chem
    block = (sdf_text or '').split('$$$$')[0]
    if not block.strip():
        return None
    try:
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)
    except Exception:
        mol = None
    if mol is None:
        return None
    # explicit, file-ordered element sequence -- no coordinates, no bond orders
    rows = [atom.GetSymbol().upper() for atom in mol.GetAtoms()]
    return _sha_text('\n'.join(f'{i}:{el}' for i, el in enumerate(rows))) if rows else None


def sdf_graph_sha256(sdf_text: str) -> Optional[str]:
    """Canonical isomeric graph (coordinates excluded)."""
    from rdkit import Chem
    block = (sdf_text or '').split('$$$$')[0]
    try:
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
    except Exception:
        mol = None
    if mol is None:
        return None
    return _sha_text(Chem.MolToSmiles(Chem.RemoveHs(mol)))


def sdf_coordinate_sha256(sdf_text: str) -> Optional[str]:
    """Coordinates only (three decimal places as written), order preserved."""
    rows = []
    for line in (sdf_text or '').split('$$$$')[0].splitlines():
        if len(line) > 34 and line[31:34].strip() and line[34:39].strip():
            rows.append(line[0:30])    # x, y and z (10 chars each, MDL columns 1-30)
    return _sha_text('\n'.join(rows)) if rows else None


def build_record(*, run_id, chemical_state_id, prepared_state_id,
                 authority_sha256, identity_policy_sha256,
                 sdf_path=None, pdbqt_path=None, input_path=None,
                 input_format=None, parent_state_id=None,
                 preparation_context: Dict[str, Any]) -> Dict[str, Any]:
    """Register the ligand object that actually started a search.

    ``pdbqt_path`` is for arms that hand the engine a PDBQT.  An arm that hands
    the engine an SDF (the closed-conformer arm does) registers ``input_path``
    with ``input_format='sdf'``; it must NOT borrow another arm's PDBQT hash.
    """
    sdf_sha = None
    if sdf_path and Path(sdf_path).is_file():
        sdf_sha = hashlib.sha256(Path(sdf_path).read_bytes()).hexdigest()
    pdbqt_sha = None
    atom_map_sha = None
    input_sha = None
    if pdbqt_path:
        pdbqt_bytes = Path(pdbqt_path).read_bytes()
        pdbqt_sha = hashlib.sha256(pdbqt_bytes).hexdigest()
        atom_map_sha = ligand_atom_map_sha256(pdbqt_bytes.decode('utf-8', 'replace'))
    graph_sha = None
    coord_sha = None
    if input_path:
        input_bytes = Path(input_path).read_bytes()
        input_sha = hashlib.sha256(input_bytes).hexdigest()
        text = input_bytes.decode('utf-8', 'replace')
        if (input_format or '').lower() == 'sdf':
            if not atom_map_sha:
                atom_map_sha = sdf_atom_map_sha256(text)
            graph_sha = sdf_graph_sha256(text)
            coord_sha = sdf_coordinate_sha256(text)
    context_sha = _sha_text(json.dumps(preparation_context, sort_keys=True, ensure_ascii=False, default=str))
    body = {
        'schema': 'prepared-ligand-v1',
        'run_id': run_id,
        'chemical_state_id': chemical_state_id,
        'prepared_state_id': prepared_state_id,
        'authority_sha256': authority_sha256,
        'identity_policy_sha256': identity_policy_sha256,
        'sdf_sha256': sdf_sha,
        'sdf_source': 'pre_search_sdf_written_before_pdbqt' if sdf_sha else 'not_archived',
        'pdbqt_sha256': pdbqt_sha,
        'input_path_sha256': input_sha,
        'input_graph_sha256': graph_sha,
        'input_coordinate_sha256': coord_sha,
        'input_format': (input_format or ('pdbqt' if pdbqt_path else None)),
        'parent_state_id': parent_state_id,
        'atom_map_sha256': atom_map_sha,
        'preparation_context': preparation_context,
        'preparation_context_sha256': context_sha,
    }
    body['prepared_ligand_id'] = hashlib.sha256(json.dumps({
        'schema': body['schema'],
        'chemical_state_id': chemical_state_id,
        'prepared_state_id': prepared_state_id,
        'authority_sha256': authority_sha256,
        'identity_policy_sha256': identity_policy_sha256,
        'sdf_sha256': sdf_sha,
        'pdbqt_sha256': pdbqt_sha,
        'atom_map_sha256': atom_map_sha,
        'preparation_context_sha256': context_sha,
    }, sort_keys=True).encode()).hexdigest()[:16]
    return body


def load_registry(work_dir) -> List[Dict[str, Any]]:
    path = Path(work_dir) / REGISTRY_NAME
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def registry_by_run(work_dir) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for record in load_registry(work_dir):
        try:
            out[int(record.get('run_id'))] = record
        except (TypeError, ValueError):
            continue
    return out


def append_record(work_dir, record: Dict[str, Any]) -> None:
    """Persist before engine launch; replace an existing record for the run id."""
    path = Path(work_dir) / REGISTRY_NAME
    rows = [r for r in load_registry(work_dir)
            if str(r.get('run_id')) != str(record.get('run_id'))]
    rows.append(record)
    rows.sort(key=lambda r: int(r.get('run_id') or 0))
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, path)