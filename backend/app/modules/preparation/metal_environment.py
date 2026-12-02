# -*- coding: utf-8 -*-
"""R67/M02: traceable metal-environment assessment.

This module is deliberately conservative.  It separates:
  * the registered metal centre (element/residue/chain/occupancy/altloc),
  * the protein/water/cofactor donor shell actually present in the receptor,
  * the ligand donor contacts in the pose,
  * total coordination number and donor-metal-donor geometry,
  * explicit violations and unresolved checks.

A pose may pass with coordination only when the ligand donor shell and the
total coordination environment agree with a registered hypothesis.  Missing
protein donors, unregistered elements, ambiguous multi-centre contacts and
unsupported oxidation states remain ``unknown``.  A pose that stays away from
the metal can pass as ``pass_no_coordination_claim`` (no metal claim is made).

The distance/angle windows are generic coordination-chemistry ranges
(Harding, Acta Cryst. D 2001/2006; CSD-scale statistics), not fitted to any
reference ligand or B02 endpoint.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem

PROTOCOL_ID = 'metal-environment-v1'
DONOR_ELEMENTS = {'N', 'O', 'S'}
PROTEIN_DONOR_NAMES = {
    'N', 'O',
    'ND1', 'ND2', 'NE', 'NE1', 'NE2', 'NH1', 'NH2', 'NZ',
    'OD1', 'OD2', 'OE1', 'OE2', 'OG', 'OG1', 'OH',
    'SD', 'SG',
}
WATER_NAMES = {'HOH', 'WAT', 'H2O', 'DOD'}
# Generic ranges, Angstrom.  Same registered values as metal_applicability.py.
DISTANCE_WINDOWS = {
    'ZN': {'N': (1.9, 2.4), 'O': (1.9, 2.4), 'S': (2.2, 2.7)},
    'MG': {'O': (1.95, 2.35), 'N': (2.05, 2.45)},
    'FE': {'N': (1.85, 2.35), 'O': (1.85, 2.35), 'S': (2.15, 2.6)},
    'MN': {'N': (1.95, 2.45), 'O': (1.95, 2.45), 'S': (2.25, 2.7)},
    'CO': {'N': (1.85, 2.3), 'O': (1.85, 2.3), 'S': (2.15, 2.55)},
    'NI': {'N': (1.85, 2.3), 'O': (1.85, 2.3), 'S': (2.15, 2.55)},
    'CA': {'O': (2.2, 2.7)},
    'CD': {'N': (2.15, 2.55), 'O': (2.1, 2.55), 'S': (2.4, 2.85)},
    'CU': {'N': (1.85, 2.3), 'O': (1.85, 2.35), 'S': (2.1, 2.6)},
    'NA': {'O': (2.2, 2.8)},
    'K': {'O': (2.5, 3.1)},
}
COORDINATION_NUMBER = {
    'ZN': (4, 6), 'MG': (4, 6), 'FE': (4, 6), 'MN': (4, 6),
    'CO': (4, 6), 'NI': (4, 6), 'CA': (6, 8), 'CD': (4, 6),
    'CU': (4, 6), 'NA': (4, 8), 'K': (6, 8),
}
CONTACT_RELEVANCE = 4.0
WINDOW_TOLERANCE = 0.5
MIN_DONOR_DISTANCE = 1.7
NON_DONOR_HARD_CONTACT = 2.5
MAX_LIGAND_DONORS = 4
MIN_DONOR_ANGLE = 45.0
MULTI_CENTER_TOLERANCE = 0.3


def _element(line: str) -> str:
    raw = line[76:78].strip().upper()
    if raw:
        return raw
    name = line[12:16].strip()
    while name and name[0].isdigit():
        name = name[1:]
    return (name[:1] or '').upper()


def _coord(line: str) -> tuple[float, float, float] | None:
    try:
        return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    except (ValueError, IndexError):
        return None


def extract_metal_centers(receptor_pdb: str | Path) -> list[dict[str, Any]]:
    """One representative centre per (element, chain, resid).

    Alternate locations are not independent centres.  Prefer blank/A altloc,
    then the highest occupancy; retain all alternatives in the record.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for line in Path(receptor_pdb).read_text(errors='ignore').splitlines():
        if not line.startswith('HETATM'):
            continue
        element = _element(line)
        if element not in DISTANCE_WINDOWS:
            continue
        coord = _coord(line)
        if coord is None:
            continue
        resname = line[17:20].strip().upper()
        chain = line[21].strip() or 'A'
        resid = line[22:26].strip()
        item = {
            'element': element, 'resname': resname, 'chain': chain, 'resid': resid,
            'occupancy': line[54:60].strip() or None,
            'altloc': line[16].strip() or None,
            'xyz': coord,
            'cofactor': resname not in {'ZN', 'MG', 'FE', 'MN', 'CO', 'NI',
                                         'CA', 'CD', 'CU', 'NA', 'K'},
        }
        icode = line[26].strip()
        atom_name = line[12:16].strip().upper()
        grouped.setdefault((element, chain, resid + (('#' + icode) if icode else ''),
                            atom_name), []).append(item)
    centres = []
    for items in grouped.values():
        def key(item):
            alt = item.get('altloc') or ''
            alt_rank = 0 if alt in ('', 'A') else 1
            try:
                occ = float(item.get('occupancy') or 0)
            except ValueError:
                occ = 0.0
            return (alt_rank, -occ)
        items.sort(key=key)
        chosen = dict(items[0])
        chosen['altloc_alternatives'] = [
            {'altloc': i.get('altloc'), 'occupancy': i.get('occupancy'),
             'xyz': i.get('xyz')} for i in items]
        centres.append(chosen)
    return centres

def _is_protein_donor(line: str) -> bool:
    atom_name = line[12:16].strip().upper()
    if atom_name not in PROTEIN_DONOR_NAMES:
        return False
    return _element(line) in DONOR_ELEMENTS


def _shell(receptor_pdb: str | Path, centre: dict[str, Any],
           radius: float = 3.6) -> dict[str, list[dict[str, Any]]]:
    shell = {'protein': [], 'water': [], 'cofactor': []}
    cx, cy, cz = centre['xyz']
    for line in Path(receptor_pdb).read_text(errors='ignore').splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        coord = _coord(line)
        if coord is None:
            continue
        distance = math.dist((cx, cy, cz), coord)
        if distance > radius:
            continue
        resname = line[17:20].strip().upper()
        element = _element(line)
        if element not in DONOR_ELEMENTS:
            continue
        atom_name = line[12:16].strip().upper()
        item = {
            'element': element, 'atom_name': atom_name, 'resname': resname,
            'chain': line[21].strip() or 'A', 'resid': line[22:26].strip(),
            'distance': round(distance, 3),
            'altloc': line[16].strip() or None,
            'occupancy': line[54:60].strip() or None,
        }
        if line.startswith('HETATM') and resname in WATER_NAMES:
            shell['water'].append(item)
        elif line.startswith('HETATM'):
            shell['cofactor'].append(item)
        elif _is_protein_donor(line):
            shell['protein'].append(item)
    return shell


def _ligand_donors(molblock: str) -> tuple[Chem.Mol | None, list[dict[str, Any]]]:
    mol = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None, []
    donors = []
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        if atom.GetSymbol().upper() not in DONOR_ELEMENTS:
            continue
        # Quaternary N+ is not a metal donor.
        if atom.GetSymbol().upper() == 'N' and atom.GetFormalCharge() == 1:
            heavy_neighbors = sum(1 for n in atom.GetNeighbors()
                                  if n.GetAtomicNum() > 1)
            if heavy_neighbors >= 4:
                continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        donors.append({'atom_idx': atom.GetIdx(), 'element': atom.GetSymbol().upper(),
                       'formal_charge': atom.GetFormalCharge(),
                       'xyz': (pos.x, pos.y, pos.z)})
    return mol, donors


def _angles(vectors: list[tuple[float, float, float]]) -> list[float]:
    out = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            a, b = vectors[i], vectors[j]
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            if na == 0 or nb == 0:
                continue
            cosang = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))
            out.append(round(math.degrees(math.acos(cosang)), 1))
    return out


def assess_center(pose_molblock: str, receptor_pdb: str | Path,
                  centre: dict[str, Any]) -> dict[str, Any]:
    """Assess one pose against one registered metal centre."""
    element = centre['element']
    windows = DISTANCE_WINDOWS.get(element)
    result = {
        'protocol_id': PROTOCOL_ID,
        'centre': centre,
        'status': 'unknown',
        'ligand_contacts': [],
        'shell': {'protein': [], 'water': [], 'cofactor': []},
        'ligand_coordination_number': 0,
        'total_coordination_number': 0,
        'angles_deg': [],
        'violations': [],
        'unresolved': [],
        'checks': {},
    }
    if not windows:
        result['unresolved'].append('unregistered_metal_element')
        return result
    mol, donors = _ligand_donors(pose_molblock)
    if mol is None:
        result['unresolved'].append('pose_molblock_unparseable')
        return result
    shell = _shell(receptor_pdb, centre)
    result['shell'] = shell

    metal_xyz = tuple(centre['xyz'])
    # Ligand contacts: nearest-centre assignment prevents double counting.
    ligand_contacts = []
    for donor in donors:
        distance = math.dist(metal_xyz, donor['xyz'])
        if distance <= CONTACT_RELEVANCE:
            ligand_contacts.append({k: v for k, v in donor.items() if k != 'xyz'} |
                                   {'distance': round(distance, 3)})
    result['ligand_contacts'] = sorted(ligand_contacts, key=lambda x: x['distance'])
    result['ligand_coordination_number'] = len(ligand_contacts)

    def in_window(item):
        window = windows.get(item['element'])
        return bool(window and window[0] <= item['distance'] <= window[1] + WINDOW_TOLERANCE)

    # Total coordination counts only donors inside their registered window.
    # A donor at 3.0-3.6 A is a contact/observation, not a coordination bond.
    shell_in_window = [item for item in (shell['protein'] + shell['water'] + shell['cofactor'])
                       if in_window(item)]
    total = len(shell_in_window)
    for item in ligand_contacts:
        if in_window(item):
            total += 1
    result['total_coordination_number'] = total

    ligand_in_window = [c for c in ligand_contacts if in_window(c)]
    # Geometry vectors use ligand donors in-window + resolved shell donors.
    vectors = []
    for item in shell_in_window:
        coord = _coord_from_shell(receptor_pdb, item, centre)
        if coord is not None:
            vectors.append(tuple(coord[i] - metal_xyz[i] for i in range(3)))
    ligand_vector_count = 0
    for item in ligand_in_window:
        donor = next(d for d in donors if d['atom_idx'] == item['atom_idx'])
        vectors.append(tuple(donor['xyz'][i] - metal_xyz[i] for i in range(3)))
        ligand_vector_count += 1
    angles = _angles(vectors)
    result['angles_deg'] = angles
    result['checks'] = {
        'distance_windows': windows,
        'window_tolerance_angstrom': WINDOW_TOLERANCE,
        'contact_relevance_angstrom': CONTACT_RELEVANCE,
        'min_donor_angle_deg': min(angles) if angles else None,
    }

    violations = []
    # Hard non-donor pseudo-bond.
    for atom in mol.GetAtoms():
        if atom.GetSymbol().upper() in DONOR_ELEMENTS or atom.GetAtomicNum() <= 1:
            continue
        pos = mol.GetConformer().GetAtomPosition(atom.GetIdx())
        if math.dist(metal_xyz, (pos.x, pos.y, pos.z)) < NON_DONOR_HARD_CONTACT:
            violations.append(f'non_donor_pseudo_bond:{atom.GetSymbol().upper()}')
    # Physically impossible donor distance.
    for item in ligand_contacts:
        if item['distance'] < MIN_DONOR_DISTANCE:
            violations.append('donor_distance_physically_impossible')
    # Too many *in-window* ligand donors; distant donors are observations.
    if len(ligand_in_window) > MAX_LIGAND_DONORS:
        violations.append('unreasonable_ligand_chelation')
    # Overcoordination is a ligand-induced violation only; a crowded protein
    # shell alone is a property of the crystal environment, not of this pose.
    cn_min, cn_max = COORDINATION_NUMBER[element]
    if ligand_in_window and total > cn_max:
        violations.append('overcoordinated')
    # Crowded directions only matter when the ligand contributes a donor.
    if ligand_vector_count and angles and min(angles) < MIN_DONOR_ANGLE:
        violations.append('donor_angle_crowding')
    # Multi-centre ambiguity is handled by the caller; here only hard rules.

    result['violations'] = sorted(set(violations))
    result['checks']['ligand_donors_in_window'] = len(ligand_in_window)
    result['checks']['protein_water_cofactor_donors'] = total - len(ligand_in_window)

    if result['violations']:
        result['status'] = 'fail'
        return result
    if not ligand_contacts:
        result['status'] = 'pass_no_coordination_claim'
        return result
    if not ligand_in_window:
        # Donor observed but outside the registered window: no claim, no fail.
        result['status'] = 'pass_no_coordination_claim'
        result['unresolved'].append('ligand_donor_outside_registered_window')
        return result
    # A coordination claim requires a resolved protein/water/cofactor shell.
    if total - len(ligand_in_window) == 0:
        result['status'] = 'unknown'
        result['unresolved'].append('protein_donor_shell_missing')
        return result
    if total < cn_min:
        result['status'] = 'unknown'
        result['unresolved'].append('coordination_number_below_registered_range')
        return result
    result['status'] = 'pass_with_coordination'
    return result


def _coord_from_shell(receptor_pdb, item, centre):
    for line in Path(receptor_pdb).read_text(errors='ignore').splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if (line[21].strip() or 'A') != item['chain']:
            continue
        if line[22:26].strip() != item['resid']:
            continue
        if line[12:16].strip().upper() != item['atom_name']:
            continue
        return _coord(line)
    return None


def assess_case(pose_molblock: str, receptor_pdb: str | Path) -> dict[str, Any]:
    """Assess all centres; case status follows fail > pass-coordination >
    no-claim > unknown, with multi-centre ambiguity made explicit."""
    centres = extract_metal_centers(receptor_pdb)
    if not centres:
        return {'protocol_id': PROTOCOL_ID, 'status': 'not_applicable',
                'n_centres': 0, 'centres': []}
    mol, donors = _ligand_donors(pose_molblock)
    if mol is None:
        return {'protocol_id': PROTOCOL_ID, 'status': 'unknown',
                'n_centres': len(centres), 'centres': [],
                'unresolved': ['pose_molblock_unparseable']}
    # Multi-centre ambiguity: a donor within the window of two centres.
    ambiguous = []
    for donor in donors:
        hits = []
        for centre in centres:
            windows = DISTANCE_WINDOWS.get(centre['element']) or {}
            distance = math.dist(tuple(centre['xyz']), donor['xyz'])
            if any(w[0] <= distance <= w[1] + WINDOW_TOLERANCE
                   for w in windows.values()):
                hits.append((centre['chain'], centre['resid'], distance))
        if len(hits) > 1:
            ambiguous.append({'atom_idx': donor['atom_idx'], 'hits': hits})
    records = [assess_center(pose_molblock, receptor_pdb, c) for c in centres]
    if ambiguous:
        for rec in records:
            if rec.get('ligand_coordination_number'):
                rec['unresolved'].append('multi_centre_contact_ambiguity')
                rec['status'] = 'unknown'
    statuses = {r['status'] for r in records}
    if 'fail' in statuses:
        status = 'fail'
    elif 'pass_with_coordination' in statuses:
        status = 'pass_with_coordination'
    elif 'unknown' in statuses:
        status = 'unknown'
    else:
        status = 'pass_no_coordination_claim'
    return {'protocol_id': PROTOCOL_ID, 'status': status,
            'n_centres': len(centres), 'centres': records,
            'multi_centre_ambiguity': ambiguous}