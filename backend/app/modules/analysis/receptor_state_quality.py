"""R55/D01 receptor-state quality: topology-aware clash gate + context check.

Rules (conservative, documented as a hard error gate - NOT a universal energy
criterion):
  * backbone and residue identities must be preserved across a state change;
    chains / residue numbers / insertion codes preserved verbatim
  * necessary HETATM context (metals, cofactors, structural waters) preserved
  * conformational changes are checked as topology-aware NON-BONDED clashes:
      - exclude intra-residue pairs (1-2/1-3 covalent topology implied)
      - exclude declared disulfide SG-SG pairs
      - exclude declared metal-coordination pairs (heavy atom within 3.0 A of
        a metal HETATM)
      - REJECT when a NEW cross-residue heavy-atom pair comes closer than
        1.6 A relative to the parent state
      - record vdW overlaps and their delta vs parent
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

VDW_RADII = {'H': 1.20, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'P': 1.80,
             'F': 1.47, 'CL': 1.75, 'BR': 1.85, 'I': 1.98, 'FE': 2.05, 'ZN': 1.39,
             'MG': 1.73, 'MN': 1.61, 'CA': 2.31, 'CU': 1.40, 'NI': 1.63, 'CO': 1.50,
             'CD': 1.69, 'NA': 2.27, 'K': 2.75}
METALS = {'FE', 'ZN', 'MG', 'MN', 'CU', 'NI', 'CO', 'CD', 'CA', 'NA', 'K', 'HG'}
HARD_CLASH_A = 1.6
METAL_LIGAND_A = 3.0
DISULFIDE_A = 2.5


def parse_receptor_context(path) -> List[Dict[str, Any]]:
    atoms = []
    for line in Path(path).read_text(errors='ignore').splitlines():
        if line.startswith(('ATOM', 'HETATM')):
            elem = line[76:78].strip().upper() or ''.join(c for c in line[12:16] if c.isalpha())[:2].upper()
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            atoms.append({'name': line[12:16].strip(), 'resname': line[17:20].strip(),
                          'chain': line[21].strip() or 'A', 'resseq': line[22:26].strip(),
                          'icode': line[26].strip(), 'elem': elem, 'xyz': np.asarray(xyz),
                          'het': line.startswith('HETATM')})
    return atoms


def _res_key(a):
    return (a['chain'], a['resseq'], a['icode'], a['resname'])


def _parent_groups(atoms):
    metals = [a for a in atoms if a['elem'] in METALS]
    # disulfide candidates: CYS SG pairs within DISULFIDE_A
    sg = [a for a in atoms if a['resname'] == 'CYS' and a['name'] == 'SG']
    disulfides = set()
    for i in range(len(sg)):
        for j in range(i + 1, len(sg)):
            if float(np.linalg.norm(sg[i]['xyz'] - sg[j]['xyz'])) <= DISULFIDE_A:
                disulfides.add((_res_key(sg[i]), _res_key(sg[j])))
                disulfides.add((_res_key(sg[j]), _res_key(sg[i])))
    return metals, disulfides


def _pair_excluded(a, b, metals, disulfides) -> bool:
    ka, kb = _res_key(a), _res_key(b)
    if ka == kb:
        return True                      # intra-residue topology
    if (ka, kb) in disulfides:
        return True                      # declared covalent
    for m in metals:
        d_a = float(np.linalg.norm(a['xyz'] - m['xyz'])) if a['elem'] not in METALS else 1e9
        d_b = float(np.linalg.norm(b['xyz'] - m['xyz'])) if b['elem'] not in METALS else 1e9
        if d_a <= METAL_LIGAND_A or d_b <= METAL_LIGAND_A:
            if a['elem'] not in METALS and b['elem'] not in METALS:
                return True              # both coordinate the same metal shell
    return False


def _cross_pairs(atoms, metals, disulfides, cutoff):
    """Spatial-grid cross-residue pair search.

    The previous all-pairs implementation was O(N^2) and, for a 4,000-atom
    receptor, also recomputed metal distances for every pair.  This version
    buckets atoms into cutoff-sized cells and precomputes each metal's
    coordination shell.  The scientific exclusions are unchanged.
    """
    shell_sets = []
    for metal in metals:
        shell = set()
        for index, atom in enumerate(atoms):
            if atom['elem'] == 'H' or atom['elem'] in METALS:
                continue
            if float(np.linalg.norm(atom['xyz'] - metal['xyz'])) <= METAL_LIGAND_A:
                shell.add(index)
        shell_sets.append(shell)
    cell_size = max(float(cutoff), 1.0)
    grid = defaultdict(list)
    for index, atom in enumerate(atoms):
        if atom['elem'] == 'H':
            continue
        key = tuple(int(math.floor(float(v) / cell_size)) for v in atom['xyz'])
        grid[key].append(index)
    out = []
    for key, indices in grid.items():
        for i in indices:
            ai = atoms[i]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                            if j <= i:
                                continue
                            bj = atoms[j]
                            if bj['elem'] == 'H':
                                continue
                            ka, kb = _res_key(ai), _res_key(bj)
                            if ka == kb or (ka, kb) in disulfides:
                                continue
                            if any(i in shell and j in shell for shell in shell_sets):
                                continue
                            distance = float(np.linalg.norm(ai['xyz'] - bj['xyz']))
                            if distance <= cutoff:
                                out.append((distance, ka, ai['name'], kb, bj['name']))
    return out

def validate_state_transition(parent_pdb, state_pdb) -> Dict[str, Any]:
    """Compare a derived receptor state against its parent.

    Returns {'valid': bool, 'violations': [...], 'hard_clashes': [...],
             'vdw_overlap': {...}, 'context': {...}}
    """
    p_atoms = parse_receptor_context(parent_pdb)
    s_atoms = parse_receptor_context(state_pdb)
    p_idx = {(a['chain'], a['resseq'], a['icode'], a['name']): a for a in p_atoms}
    s_idx = {(a['chain'], a['resseq'], a['icode'], a['name']): a for a in s_atoms}
    violations: List[str] = []
    if set(p_idx) != set(s_idx):
        missing = len(set(p_idx) - set(s_idx))
        extra = len(set(s_idx) - set(p_idx))
        violations.append(f'atom_set_changed:missing={missing},extra={extra}')
    moved = {k for k in (set(p_idx) & set(s_idx))
             if float(np.linalg.norm(p_idx[k]['xyz'] - s_idx[k]['xyz'])) > 1e-4}
    # residue identity must be preserved
    for k in moved:
        if p_idx[k]['resname'] != s_idx[k]['resname']:
            violations.append(f'residue_identity_changed:{k}')
    metals, disulfides = _parent_groups(s_atoms)
    # NEW hard clashes: cross-residue heavy pairs below 1.6 A that were NOT
    # below 1.6 A in the parent
    parent_close = {(d, a, b) for d, ra, na, rb, nb in _cross_pairs(p_atoms, *_parent_groups(p_atoms), HARD_CLASH_A)
                    for a, b in [(f'{ra}|{na}', f'{rb}|{nb}'), (f'{rb}|{nb}', f'{ra}|{na}')] for d in [round(d, 3)]}
    parent_close_keys = {(x[1], x[2]) for x in parent_close}
    hard = []
    for d, ra, na, rb, nb in _cross_pairs(s_atoms, metals, disulfides, HARD_CLASH_A):
        key = (f'{ra}|{na}', f'{rb}|{nb}')
        rkey = (f'{rb}|{nb}', f'{ra}|{na}')
        if key in parent_close_keys or rkey in parent_close_keys:
            continue  # pre-existing
        hard.append({'distance_A': round(d, 3), 'a': f'{ra}|{na}', 'b': f'{rb}|{nb}'})
    # vdW overlaps among cross-residue pairs (record, not gate)
    vdw_new = []
    atom_by_key = {(_res_key(a), a['name']): a for a in s_atoms}
    for d, ra, na, rb, nb in _cross_pairs(s_atoms, metals, disulfides, 3.6):
        ea = (atom_by_key.get((ra, na)) or {}).get('elem', 'C')
        eb = (atom_by_key.get((rb, nb)) or {}).get('elem', 'C')
        overlap = (VDW_RADII.get(ea, 1.7) + VDW_RADII.get(eb, 1.7)) - d
        if overlap > 0:
            vdw_new.append({'pair': f'{ra}|{na}--{rb}|{nb}', 'overlap_A': round(overlap, 3)})
    vdw_new.sort(key=lambda x: -x['overlap_A'])
    valid = not violations and not hard
    return {
        'valid': valid,
        'violations': violations,
        'hard_clashes': hard[:20],
        'n_hard_clashes': len(hard),
        'vdw_overlap': {'n_pairs': len(vdw_new), 'top': vdw_new[:10]},
        'context': {'parent_atoms': len(p_atoms), 'state_atoms': len(s_atoms),
                    'moved_atoms': len(moved),
                    'n_metals': len(metals), 'n_disulfides': len(disulfides) // 2},
        'gate': f'hard error: new cross-residue heavy-atom distance < {HARD_CLASH_A} A',
    }
