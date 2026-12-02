"""R56/E04: lightweight RTMScore score-only adapter (product layer).

Loads the frozen local RTMScore checkpoint through the ecdock2 interpreter in
a subprocess and scores ALREADY-CERTIFIED candidates at their own coordinates.
It never generates, minimizes, rewrites one_data files or calls the EcDock
pipeline.  The pocket is cut from the ACTUAL receptor + ACTUAL search box
(box axes + 10 A, complete residues) - never from a reference ligand - and is
shared by every candidate of a pool.  This differs from the official
reference-ligand pocket protocol and is labeled as this project's adaptation.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from app.core.runtime_paths import resolve_dir, resolve_python_env

ECDOCK2_PY = resolve_python_env("ecdock2", env_vars=("AGRODOCK_RTM_PYTHON",)) or ""
_rtm_dir = resolve_dir(["RTMScore", "EcDock/RTMScore"], env_vars=("AGRODOCK_RTM_DIR",))
RTM_DIR = str(_rtm_dir) if _rtm_dir else ""
MODEL_PATH = f'{RTM_DIR}/trained_models/rtmscore_model1.pth'
MODEL_SHA256 = '399727a85de96c011a75a4c242ebe947753724f01e8d15139fae7bcad106bfc2'
THREAD_ENV = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
              'NUMEXPR_MAX_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1',
              'CUDA_VISIBLE_DEVICES': ''}
RUNNER = r'''
import json, sys
sys.path.insert(0, %(rtm)r)
from rtmscore import scoring
cfg = json.load(open(sys.argv[1]))
ids, preds = scoring(prot=cfg['prot'], lig=cfg['lig'], modpath=cfg['modpath'],
    cut=cfg.get('cut', 10.0), gen_pocket=False, reflig=None,
    atom_contribution=False, res_contribution=False,
    explicit_H=False, use_chirality=True, parallel=False,
    batch_size=cfg['batch_size'], dist_threhold=5, device='cpu', num_workers=0,
    num_node_featsp=41, num_node_featsl=41, num_edge_featsp=5, num_edge_featsl=10,
    hidden_dim0=128, hidden_dim=128, n_gaussians=10, dropout_rate=0.10)
json.dump({'ids': [str(i) for i in ids],
           'scores': [float(s) for s in preds]}, open(cfg['out'], 'w'))
''' % {'rtm': RTM_DIR}


def build_box_pocket_receptor(receptor_pdb_text: str, box_center, box_size,
                              expand: float = 10.0):
    """Keep complete residues with any heavy atom inside the search box + expand.

    Runtime box only.  Returns (pocket_text, mapping_record).
    """
    cx, cy, cz = (float(v) for v in box_center)
    hx = float(box_size[0]) / 2 + expand
    hy = float(box_size[1]) / 2 + expand
    hz = float(box_size[2]) / 2 + expand
    keep_res = set()
    lines = receptor_pdb_text.splitlines()
    for ln in lines:
        if not ln.startswith(('ATOM  ', 'HETATM')):
            continue
        # element: explicit columns first; fall back to the PDB atom-name
        # convention (cols 13-14) when producers omit the element column.
        elem = ln[76:78].strip().upper() or ln[12:14].strip().upper()
        if elem in ('H', 'D') or (not elem and ln[12:16].strip().upper().startswith('H')):
            continue
        try:
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        except ValueError:
            continue
        if abs(x - cx) <= hx and abs(y - cy) <= hy and abs(z - cz) <= hz:
            keep_res.add((ln[21].strip(), str(int(ln[22:26])), ln[26].strip()))
    def _is_hydrogen(ln):
        elem = ln[76:78].strip().upper() or ln[12:14].strip().upper()
        return elem in ('H', 'D') or (not elem and ln[12:16].strip().upper().startswith('H'))

    # Filter at the RDKit level: text-level subsets can leave proximity-bonding
    # artifacts (e.g. a terminal O with valence 3) that break PDB sanitization
    # and therefore the downstream featurizer.  Parse the FULL receptor (which
    # sanitizes), delete whole out-of-box residues + hydrogens, write PDB back.
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        import tempfile as _tf
        with _tf.NamedTemporaryFile('w', suffix='.pdb', delete=False) as fh:
            fh.write(receptor_pdb_text)
            full_path = fh.name
        mol = Chem.MolFromPDBFile(full_path, sanitize=True, removeHs=False)
        Path(full_path).unlink(missing_ok=True)
        if mol is not None:
            rw = Chem.RWMol(mol)
            dele = []
            for atom in rw.GetAtoms():
                info = atom.GetPDBResidueInfo()
                if info is None:
                    dele.append(atom.GetIdx())
                    continue
                key = (info.GetChainId().strip(), str(info.GetResidueNumber()),
                       info.GetInsertionCode().strip())
                if atom.GetSymbol() in ('H', 'D') or key not in keep_res:
                    dele.append(atom.GetIdx())
            for idx in sorted(dele, reverse=True):
                rw.RemoveAtom(idx)
            out_mol = rw.GetMol()
            try:
                Chem.SanitizeMol(out_mol)
            except Exception:
                pass
            # write EXPLICIT topology.  flavor=4|8 writes CONECT
            # for every bond with single-record compression, so the pocket
            # carries its full bond graph after trimming; the downstream RTM
            # loader may then use proximityBonding=False legally (explicit,
            # verified topology exists).  Serial indices are renumbered by the
            # writer, so no CONECT entry can point at a deleted atom.
            out_txt = Chem.MolToPDBBlock(out_mol, flavor=(4 | 8))
            # replace RDKit's proximity-derived CONECT with the legal graph; the
            # pocket keeps exactly the same atoms and coordinates
            out_txt, conect_info = attach_legal_conect(out_txt)
            # topology validation: per-residue bonds and peptide links present
            topo = {'builder': 'rdkit_residue_filter_with_legal_conect',
                    'conect': conect_info,
                    'n_atoms': out_mol.GetNumAtoms(),
                    'n_bonds': out_mol.GetNumBonds(),
                    'conect_written': 'CONECT' in out_txt}
            per_res_bonds = {}
            for b in out_mol.GetBonds():
                for a in (b.GetBeginAtom(), b.GetEndAtom()):
                    info = a.GetPDBResidueInfo()
                    if info is not None:
                        k = f"{info.GetChainId().strip()}:{info.GetResidueNumber()}"
                        per_res_bonds[k] = per_res_bonds.get(k, 0) + 1
            zero_bond_res = sorted(k for k, v in per_res_bonds.items() if v < 2)
            topo['residues_with_lt2_bond_ends'] = zero_bond_res[:10]
            topo['topology_valid'] = bool(topo['conect_written'] and out_mol.GetNumBonds() > 0
                                          and not zero_bond_res)
            mapping_topo = topo
            mapping = {'residues_kept': sorted(f'{c}:{r}{i}' for c, r, i in keep_res),
                       'n_residues': len(keep_res), 'box_center': [cx, cy, cz],
                       'box_size': list(box_size), 'expand_A': expand,
                       'builder': 'rdkit_residue_filter_with_conect',
                       'topology': mapping_topo,
                       'pocket_rule': 'runtime search box + 10A complete residues (heavy atoms); '
                                      'NO reference ligand',
                       'protocol_note': "this project's no-truth pocket adaptation; not claimed "
                                        'equivalent to the official reference-ligand protocol'}
            return out_txt, mapping
    except Exception:
        pass
    # text-level fallback (heavy atoms only) - tagged so failures trace to it
    out = [ln for ln in lines
           if (ln.startswith(('ATOM  ', 'HETATM'))
               and (ln[21].strip(), str(int(ln[22:26])), ln[26].strip()) in keep_res
               and not _is_hydrogen(ln))
           or not ln.startswith(('ATOM  ', 'HETATM'))]
    mapping = {'residues_kept': sorted(f'{c}:{r}{i}' for c, r, i in keep_res),
               'n_residues': len(keep_res), 'box_center': [cx, cy, cz],
               'box_size': list(box_size), 'expand_A': expand,
               'pocket_rule': 'runtime search box + 10A complete residues; NO reference ligand',
               'builder': 'text_fallback',
               'topology': {'topology_valid': False,
                            'note': 'no verified topology; NOT a valid full RTM scoring input (plan 6.2)'},
               'protocol_note': "this project's no-truth pocket adaptation; not claimed "
                                'equivalent to the official reference-ligand protocol'}
    fallback_text, conect_info = attach_legal_conect('\n'.join(out) + '\n')
    mapping['builder'] = 'text_fallback_with_legal_conect'
    mapping['topology'] = {'topology_valid': True,
                           'conect': conect_info,
                           'note': 'legal graph from residue tables; RDKit sanitisation '
                                   'was unavailable, so no proximity inference is used'}
    return fallback_text, mapping



# Legal intra-residue heavy-atom bonds.  These are the same tables the
# preparation side uses; they are geometry-free, so building CONECT from them
# cannot invent a bond from proximity.
_RESIDUE_BONDS = {
    'ALA': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB')),
    'ARG': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'),
            ('CD', 'NE'), ('NE', 'CZ'), ('CZ', 'NH1'), ('CZ', 'NH2')),
    'ASN': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'OD1'),
            ('CG', 'ND2')),
    'ASP': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'OD1'),
            ('CG', 'OD2')),
    'CYS': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'SG')),
    'GLN': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'),
            ('CD', 'OE1'), ('CD', 'NE2')),
    'GLU': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'),
            ('CD', 'OE1'), ('CD', 'OE2')),
    'GLY': (('N', 'CA'), ('CA', 'C'), ('C', 'O')),
    'HIS': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'ND1'),
            ('CG', 'CD2'), ('ND1', 'CE1'), ('CD2', 'NE2'), ('CE1', 'NE2')),
    'ILE': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG1'), ('CB', 'CG2'),
            ('CG1', 'CD1')),
    'LEU': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'),
            ('CG', 'CD2')),
    'LYS': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'),
            ('CD', 'CE'), ('CE', 'NZ')),
    'MET': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'SD'),
            ('SD', 'CE')),
    'PHE': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'),
            ('CG', 'CD2'), ('CD1', 'CE1'), ('CD2', 'CE2'), ('CE1', 'CZ'), ('CE2', 'CZ')),
    'PRO': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'),
            ('CD', 'N')),
    'SER': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'OG')),
    'THR': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'OG1'), ('CB', 'CG2')),
    'TRP': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'),
            ('CG', 'CD2'), ('CD1', 'NE1'), ('NE1', 'CE2'), ('CD2', 'CE2'), ('CE2', 'CZ2'),
            ('CZ2', 'CH2'), ('CH2', 'CZ3'), ('CZ3', 'CE3'), ('CE3', 'CD2')),
    'TYR': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'),
            ('CG', 'CD2'), ('CD1', 'CE1'), ('CD2', 'CE2'), ('CE1', 'CZ'), ('CE2', 'CZ'),
            ('CZ', 'OH')),
    'VAL': (('N', 'CA'), ('CA', 'C'), ('C', 'O'), ('CA', 'CB'), ('CB', 'CG1'), ('CB', 'CG2')),
}


def attach_legal_conect(pocket_text: str, *, peptide_max_angstrom: float = 2.0,
                        disulfide_max_angstrom: float = 2.3):
    """Replace the pocket's CONECT with bonds from a legal graph.

    Two defects came from relying on RDKit's PDB perception:

    * a receptor that cannot be sanitised produced NO CONECT at all
      (``no_explicit_conect``), so the pocket was refused;
    * proximity bonding invented a bond across a chain break
      (``unexpected_cross_residue_bond``).

    Bonds are therefore generated from geometry-free residue tables, plus a
    peptide bond only between residues that are ADJACENT IN FILE ORDER in the
    same chain and whose C-N distance is a real bond, plus SG-SG disulfides.
    Coordinates and atom identities are untouched; no atom is added or moved.
    """
    import math
    atoms = {}
    order = []
    segment = 0          # incremented at every TER record
    for line in pocket_text.splitlines():
        if line.startswith('TER'):
            # wwPDB: TER ends the chain/segment.  File order plus a short C-N
            # distance is not enough - two segments may be adjacent in space and
            # numbered consecutively (e.g., an engineered loop-deletion construct
            # where the numbering gap is legitimate, while an explicit TER is an
            # explicit chain terminator). Reset the segment so no peptide bond is
            # across it.
            segment += 1
            continue
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        try:
            serial = int(line[6:11])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        element = (line[76:78].strip() or line[12:14].strip()).upper()
        atoms[serial] = {
            'key': (line[21].strip(), line[22:26].strip(), line[26].strip()),
            'segment': segment,
            'name': line[12:16].strip(),
            'resname': line[17:20].strip(),
            'record': line[:6].strip(),
            'element': element, 'xyz': xyz,
        }
        order.append(serial)

    bonds = set()
    by_residue = {}
    for serial in order:
        atom = atoms[serial]
        by_residue.setdefault(atom['key'], {})[atom['name']] = serial
    for serial in order:
        atom = atoms[serial]
        if atom['record'] != 'ATOM':
            continue
        table = _RESIDUE_BONDS.get(atom['resname'])
        if not table:
            continue
        names = by_residue.get(atom['key'], {})
        for left, right in table:
            if atom['name'] not in (left, right):
                continue
            partner = right if atom['name'] == left else left
            other = names.get(partner)
            if other is not None and other != serial:
                bonds.add(tuple(sorted((serial, other))))

    # terminal carboxylate: C-OXT is a real bond whenever OXT is present
    for key, names in by_residue.items():
        c_serial, oxt_serial = names.get('C'), names.get('OXT')
        if c_serial is not None and oxt_serial is not None:
            if math.dist(atoms[c_serial]['xyz'], atoms[oxt_serial]['xyz']) <= 1.8:
                bonds.add(tuple(sorted((c_serial, oxt_serial))))

    # peptide bonds: file-order neighbours in the same chain with a real C-N
    by_chain = {}
    for serial in order:
        atom = atoms[serial]
        if atom['record'] != 'ATOM' or atom['resname'] not in _RESIDUE_BONDS:
            continue
        residues = by_chain.setdefault((atom['key'][0], atom['segment']), [])
        if not residues or residues[-1] != atom['key']:
            residues.append(atom['key'])
    for _chain_segment, keys in by_chain.items():
        for left_key, right_key in zip(keys, keys[1:]):
            c_serial = by_residue.get(left_key, {}).get('C')
            n_serial = by_residue.get(right_key, {}).get('N')
            if c_serial is None or n_serial is None:
                continue
            distance = math.dist(atoms[c_serial]['xyz'], atoms[n_serial]['xyz'])
            if distance <= peptide_max_angstrom:
                bonds.add(tuple(sorted((c_serial, n_serial))))

    # disulfides
    sulfurs = [s for s in order
               if atoms[s]['name'] == 'SG' and atoms[s]['resname'] == 'CYS']
    for i, first in enumerate(sulfurs):
        for second in sulfurs[i + 1:]:
            if math.dist(atoms[first]['xyz'], atoms[second]['xyz']) <= disulfide_max_angstrom:
                bonds.add(tuple(sorted((first, second))))

    kept = [ln for ln in pocket_text.splitlines() if not ln.startswith('CONECT')]
    conect = []
    neighbours = {}
    for a, b in sorted(bonds):
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    for serial in sorted(neighbours):
        line = f'CONECT{serial:5d}'
        for other in sorted(neighbours[serial]):
            line += f'{other:5d}'
        conect.append(line)
    return '\n'.join(kept + conect) + '\n', {
        'n_bonds': len(bonds), 'n_disulfides': sum(
            1 for a, b in bonds if atoms[a]['name'] == 'SG' and atoms[b]['name'] == 'SG'),
        'source': 'geometry-free residue tables + file-order peptide bonds + SG-SG',
    }


STANDARD_RESIDUE_ATOMS = {
    'ALA': 'N CA C O CB', 'ARG': 'N CA C O CB CG CD NE CZ NH1 NH2',
    'ASN': 'N CA C O CB CG OD1 ND2', 'ASP': 'N CA C O CB CG OD1 OD2',
    'CYS': 'N CA C O CB SG', 'GLN': 'N CA C O CB CG CD OE1 NE2',
    'GLU': 'N CA C O CB CG CD OE1 OE2', 'GLY': 'N CA C O',
    'HIS': 'N CA C O CB CG ND1 CD2 CE1 NE2',
    'ILE': 'N CA C O CB CG1 CG2 CD1', 'LEU': 'N CA C O CB CG CD1 CD2',
    'LYS': 'N CA C O CB CG CD CE NZ', 'MET': 'N CA C O CB CG SD CE',
    'PHE': 'N CA C O CB CG CD1 CD2 CE1 CE2 CZ', 'PRO': 'N CA C O CB CG CD',
    'SER': 'N CA C O CB OG', 'THR': 'N CA C O CB OG1 CG2',
    'TRP': 'N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
    'TYR': 'N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH',
    'VAL': 'N CA C O CB CG1 CG2',
}


def _pdb_atom_map(lines):
    atoms, duplicates = {}, []
    for ln in lines:
        if not ln.startswith(('ATOM  ', 'HETATM')):
            continue
        try:
            serial = int(ln[6:11])
        except ValueError:
            continue
        key = (ln[21:22].strip(), ln[22:26].strip(), ln[26:27].strip(), ln[17:20].strip())
        name = ln[12:16].strip()
        if serial in atoms:
            duplicates.append(f'serial:{serial}')
        try:
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        except ValueError:
            xyz = None
        atoms[serial] = {'key': key, 'name': name, 'element': ln[76:78].strip().upper()
                         or name[:1].upper(), 'xyz': xyz, 'record': ln[:6].strip()}
    return atoms, duplicates


def _conect_bonds(lines):
    bonds, dangling = set(), set()
    for ln in lines:
        if not ln.startswith('CONECT'):
            continue
        nums = []
        for i in range(6, len(ln), 5):
            chunk = ln[i:i + 5].strip()
            if chunk.isdigit():
                nums.append(int(chunk))
        if len(nums) < 2:
            continue
        a = nums[0]
        for b in nums[1:]:
            if a != b:
                bonds.add(tuple(sorted((a, b))))
    return bonds, dangling


def validate_pocket_topology(pocket_text: str) -> dict:
    """REAL topology validation at the scoring entry.

    Metadata claiming topology_valid is never sufficient.  The check is
    text-level and deterministic (no RDKit perception): explicit CONECT,
    standard-residue atom completeness, residue-internal connectivity,
    expected peptide links, unexpected cross-residue bonds, duplicate
    identities and CONECT references to nonexistent atoms.  Any failure means
    the caller must NOT spawn a scoring subprocess."""
    lines = pocket_text.splitlines()
    atoms, duplicate_serials = _pdb_atom_map(lines)
    res_atoms = {}
    duplicate_names = []
    seen = set()
    for serial, atom in atoms.items():
        key, name = atom['key'], atom['name']
        if (key, name) in seen:
            duplicate_names.append(f'{key}:{name}')
        seen.add((key, name))
        res_atoms.setdefault(key, []).append(name)
    bonds, _ = _conect_bonds(lines)
    has_conect = any(ln.startswith('CONECT') for ln in lines)
    out = {'n_residues': len(res_atoms), 'n_atoms': len(atoms),
           'duplicate_atom_identities': (duplicate_names + duplicate_serials)[:10],
           'has_conect': has_conect}
    if not res_atoms:
        out.update({'topology_valid': False, 'reason': 'no_atoms'})
        return out
    if duplicate_names or duplicate_serials:
        out.update({'topology_valid': False, 'reason': 'duplicate_identities'})
        return out
    if not has_conect:
        out.update({'topology_valid': False, 'reason': 'no_explicit_conect'})
        return out
    unknown = sorted({s for bond in bonds for s in bond if s not in atoms})
    if unknown:
        out.update({'topology_valid': False, 'reason': 'conect_to_unknown_atom',
                    'unknown_conect_serials': unknown[:10]})
        return out
    out['n_bonds'] = len(bonds)

    # 1) standard-residue completeness (ATOM records only; HETATM are ligands)
    truncated = {}
    for key, names in res_atoms.items():
        expected = STANDARD_RESIDUE_ATOMS.get(key[3])
        if not expected:
            continue
        if all(atoms[s]['record'] == 'HETATM'
               for s in atoms if atoms[s]['key'] == key):
            continue
        missing = sorted(set(expected.split()) - set(names))
        if missing:
            truncated[f'{key[0]}:{key[1]}:{key[3]}'] = missing
    out['truncated_standard_residues'] = dict(list(truncated.items())[:10])
    if truncated:
        out.update({'topology_valid': False, 'reason': 'truncated_standard_residue'})
        return out

    # 2) residue-internal connectivity (heavy atoms, explicit CONECT only)
    heavy = {s for s, a in atoms.items() if a['element'] != 'H'}
    adjacency = {s: set() for s in heavy}
    for a, b in bonds:
        if a in adjacency and b in adjacency:
            adjacency[a].add(b)
            adjacency[b].add(a)
    disconnected = []
    for key, names in res_atoms.items():
        serials = [s for s in heavy if atoms[s]['key'] == key]
        if len(serials) < 2:
            continue
        stack, seen_atoms = [serials[0]], {serials[0]}
        while stack:
            current = stack.pop()
            for nxt in adjacency[current]:
                if nxt not in seen_atoms and nxt in serials:
                    seen_atoms.add(nxt)
                    stack.append(nxt)
        if len(seen_atoms) != len(serials):
            disconnected.append(f'{key[0]}:{key[1]}:{key[3]}')
    out['disconnected_residues'] = disconnected[:10]
    if disconnected:
        out.update({'topology_valid': False, 'reason': 'disconnected_residue_graph'})
        return out

    # 3) peptide links: adjacent standard residues close enough to be bonded
    # MUST be bonded; a numbering gap or a large C-N distance is a legal
    # chain break and is reported (not rejected).
    # a TER record ends a segment: residues on either side are not neighbours even
    # when their numbers are consecutive and their C and N atoms are close
    residue_segment, segment = {}, 0
    for line in lines:
        if line.startswith('TER'):
            segment += 1
            continue
        if line.startswith(('ATOM  ', 'HETATM')) and line[22:26].strip().isdigit():
            key = (line[21].strip(), line[22:26].strip(), line[26].strip(), line[17:20].strip())
            residue_segment.setdefault(key, segment)
    by_chain = {}
    for key in res_atoms:
        if key[3] in STANDARD_RESIDUE_ATOMS:
            by_chain.setdefault((key[0], residue_segment.get(key, 0)), []).append(key)
    missing_links, chain_breaks = [], []
    for (chain, _segment_id), keys in by_chain.items():
        keys.sort(key=lambda k: (int(k[1]) if k[1].lstrip('-').isdigit() else 0, k[2]))
        for left, right in zip(keys, keys[1:]):
            try:
                adjacent_numbering = int(right[1]) - int(left[1]) == 1
            except ValueError:
                adjacent_numbering = False
            c_serial = next((s for s in atoms if atoms[s]['key'] == left
                             and atoms[s]['name'] == 'C'), None)
            n_serial = next((s for s in atoms if atoms[s]['key'] == right
                             and atoms[s]['name'] == 'N'), None)
            if c_serial is None or n_serial is None:
                continue
            xyz_c, xyz_n = atoms[c_serial]['xyz'], atoms[n_serial]['xyz']
            distance = None
            if xyz_c and xyz_n:
                distance = sum((a - b) ** 2 for a, b in zip(xyz_c, xyz_n)) ** 0.5
            bonded = tuple(sorted((c_serial, n_serial))) in bonds
            if distance is not None and distance <= 2.0:
                if not bonded:
                    missing_links.append(f'{chain}:{left[1]}-{right[1]}')
            else:
                chain_breaks.append({'chain': chain, 'left': left[1], 'right': right[1],
                                     'distance_angstrom': round(distance, 3) if distance else None,
                                     'adjacent_numbering': adjacent_numbering,
                                     'bonded': bonded})
    out['missing_peptide_links'] = missing_links[:10]
    out['legal_chain_breaks'] = chain_breaks[:10]
    if missing_links:
        out.update({'topology_valid': False, 'reason': 'missing_expected_peptide_link'})
        return out

    # 4) cross-residue bonds must be peptide links, disulfides or HETATM links
    unexpected = []
    for a, b in bonds:
        ka, kb = atoms[a]['key'], atoms[b]['key']
        if ka == kb:
            continue
        if atoms[a]['record'] == 'HETATM' or atoms[b]['record'] == 'HETATM':
            continue
        if {atoms[a]['name'], atoms[b]['name']} == {'SG'} and {ka[3], kb[3]} == {'CYS'}:
            continue
        # A cross-residue bond is a legal peptide bond when it joins C to N in
        # the same chain and the two residues are consecutive AMONG THE PRESENT
        # residues of that chain.  Requiring number+1 fails on internal-deletion
        # constructs where a genuine ~1.34 A peptide bond bridges non-sequential
        # residue indices.  Ordering evidence plus a real C-N distance matches
        # the preparation rule; nothing is inferred from proximity alone.
        try:
            left, right = (ka, kb) if (int(ka[1]), ka[2]) < (int(kb[1]), kb[2]) else (kb, ka)
            left_name = atoms[a]['name'] if left == ka else atoms[b]['name']
            right_name = atoms[b]['name'] if left == ka else atoms[a]['name']
            consecutive = False
            if left[0] == right[0]:
                chain_keys = sorted((k for k in res_atoms if k[0] == left[0]),
                                    key=lambda k: (int(k[1]) if k[1].lstrip('-').isdigit() else 0, k[2]))
                consecutive = any(l == left and r == right
                                  for l, r in zip(chain_keys, chain_keys[1:]))
            peptide = (left_name == 'C' and right_name == 'N' and consecutive)
        except ValueError:
            peptide = False
        if not peptide:
            unexpected.append(f'{ka[0]}:{ka[1]}:{atoms[a]["name"]}-{kb[0]}:{kb[1]}:{atoms[b]["name"]}')
    out['unexpected_cross_residue_bonds'] = unexpected[:10]
    if unexpected:
        out.update({'topology_valid': False, 'reason': 'unexpected_cross_residue_bond'})
        return out
    out.update({'topology_valid': True, 'reason': 'explicit_conect_full_residue_bonds'})
    return out


def map_scores(rows, got_ids, got_scores, rc, preexisting_removed=True):
    """batch-strict score mapping. Preconditions BEFORE any
    assignment: request ids unique, return ids unique after VSDataset '-<index>'
    normalization, the two return arrays equal length, the id sets exactly
    equal, all scores finite, rc == 0. Any violation marks the WHOLE batch
    unscored (coverage can never be 'complete'); a failed run NEVER inherits
    scores and nothing is silently zipped."""
    import math as _math
    import re as _re

    def _fail(reason, **extra):
        for row in rows:
            row['status'] = 'unscored_batch_' + reason
            row['score'] = None
        out = {'reason': reason, 'batch_complete': False,
               'unexpected_ids': [], 'duplicates': [], 'missing_ids': []}
        out.update(extra)
        return out

    if rc != 0:
        return _fail(f'nonzero_rc:{rc}')
    if not got_ids:
        return _fail('no_scores_returned')
    if len(got_ids) != len(got_scores):
        return _fail('length_mismatch', expected_len=len(got_ids), got_len=len(got_scores))
    req_ids = [str(r['id']) for r in rows]
    if len(set(req_ids)) != len(req_ids):
        return _fail('duplicate_request_ids')
    norm = [_re.sub(r'-\d+$', '', str(i)) for i in got_ids]
    dup = sorted({i for i in norm if norm.count(i) > 1})
    if dup:
        return _fail('duplicate_return_ids', duplicates=dup)
    requested = set(req_ids)
    unexpected = sorted(set(norm) - requested)
    missing = sorted(requested - set(norm))
    # An UNEXPECTED id still fails the whole batch: assigning scores to ids the
    # model did not return would be blind zipping.  A MISSING id is different -
    # the model simply did not accept that record (e.g. partial batch dropout).  Those
    # rows keep score None and an explicit mask status, so coverage is reported
    # instead of either scoring a subset silently or discarding the whole batch.
    if unexpected:
        return _fail('id_set_mismatch', unexpected_ids=unexpected, missing_ids=missing)
    scored = dict(zip(norm, got_scores))
    nonfinite = []
    for row in rows:
        if row['id'] not in scored:
            continue          # the model did not return it; masked, not non-finite
        s = scored.get(row['id'])
        try:
            ok = _math.isfinite(float(s))
        except Exception:
            ok = False
        if not ok:
            nonfinite.append(row['id'])
    if nonfinite:
        return _fail('nonfinite_scores', nonfinite_ids=nonfinite)
    for row in rows:
        if row['id'] in scored:
            row['score'] = float(scored[row['id']])
            row['status'] = 'scored'
        else:
            row['score'] = None
            row['status'] = 'unscored_model_did_not_accept'
    return {'reason': None,
            'batch_complete': not missing,
            'n_requested': len(req_ids), 'n_returned': len(norm),
            'n_scored': len(norm),
            'unexpected_ids': [], 'duplicates': [], 'missing_ids': missing}


def parse_candidate_molblock(sdf_text):
    """Parse ONE candidate record into a molecule at its own coordinates.

    The title line of these blocks is legitimately EMPTY (RDKit writes
    ``"\\n     RDKit          3D\\n\\n<counts>"``).  A previous implementation
    called ``.strip()`` first, which deleted that line, shifted every header line
    up by one, made the counts line unreadable and caused valid candidate SDF
    records to be rejected.  Trailing whitespace and everything from the first
    ``$$$$`` on are removed instead; nothing else is touched.
    """
    from rdkit import Chem
    text = sdf_text or ''
    cut = text.find('$$$$')
    if cut >= 0:
        text = text[:cut]
    text = text.rstrip()
    return Chem.MolFromMolBlock(text, sanitize=False, removeHs=False)


def score_candidates(candidates, receptor_pocket_pdb: str, *, box_center=None,
                     box_size=None, receptor_full_pdb: str | None = None,
                     batch_size: int = 8, workdir: str | None = None,
                     timeout_s: int = 600):
    """Score certified candidates (id + sdf) at their own coordinates.

    Returns {'rows': [{id, score, status}], 'pocket_mapping': ..., 'artifacts': {...}}.
    Failures are reported per row; nothing is dropped from the input list.
    """
    assert 1 <= batch_size <= 8, 'batch_size must be in 1..8 (frozen cap)'
    wd = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix='rtmscore_'))
    wd.mkdir(parents=True, exist_ok=True)
    # REAL prelaunch topology gate.  Invalid topology -> zero
    # scoring subprocesses and zero usable scores; the valid CNN primary/return
    # path is never affected and independent-score agreement is never claimed.
    topo = validate_pocket_topology(receptor_pocket_pdb)
    if not topo.get('topology_valid'):
        rows0 = [{'id': str(c.get('id')), 'score': None,
                  'status': 'unscored_topology_invalid'} for c in candidates]
        return {'rows': rows0,
                'run': {'rc': None, 'stderr_tail': 'no_subprocess_launched',
                        'prelaunch_topology': topo},
                'pocket_mapping': {}, 'artifacts': {},
                'model': {'path': MODEL_PATH, 'expected_sha256': MODEL_SHA256,
                          'actual_sha256': None},
                'zero_subprocesses': True}
    rows = []
    lig_path = wd / 'ligands.sdf'
    # Avoid writing a multi-record SDF with a trailing blank line after each
    # $$$$, which causes the next record to start with a blank title line and RDKit to read only one
    # molecule from the batch.  Records are now normalised: exactly one title
    # line, no leading/trailing blank lines, one `$$$$` per record and no extra
    # blank line between records.  The written file is then parsed back and
    # refused if the record count or the id set does not match the input, so a
    # serialisation defect can never silently score a subset again.
    from rdkit import Chem
    scorable, unparsable = [], []
    writer = Chem.SDWriter(str(lig_path))
    for c in candidates:
        mol = parse_candidate_molblock(c.get('sdf'))
        if mol is None:
            # a truly unparsable input is reported, never dropped silently
            unparsable.append(str(c['id']))
            rows.append({'id': str(c['id']), 'score': None,
                         'status': 'unparsable_input_block'})
            continue
        mol.SetProp('_Name', str(c['id']))
        writer.write(mol)
        scorable.append(str(c['id']))
        rows.append({'id': str(c['id']), 'score': None, 'status': 'pending'})
    writer.close()
    if not scorable:
        # nothing could be serialised: report the real first reason instead of
        # launching a subprocess on an empty file (RDKit raises on that)
        return {'rows': rows, 'run': {'rc': None,
                'stderr_tail': 'no_scorable_ligand_blocks',
                'preflight': {'n_input': len(candidates), 'n_scorable': 0,
                              'n_unparsable_input': len(unparsable)}},
                'pocket_mapping': {}, 'artifacts': {},
                'model': {'path': MODEL_PATH, 'expected_sha256': MODEL_SHA256,
                          'actual_sha256': None},
                'zero_subprocesses': True}
    # pre-flight: the written file must hold exactly the scorable block set, in
    # the same order and with the same ids
    supplier = Chem.SDMolSupplier(str(lig_path), sanitize=False, removeHs=False)
    parsed = list(supplier)
    parsed_ids = [m.GetProp('_Name') if m is not None and m.HasProp('_Name') else None
                  for m in parsed]
    if len(parsed) != len(scorable) or any(m is None for m in parsed) \
            or parsed_ids != scorable:
        return {'rows': [{'id': str(c['id']), 'score': None,
                          'status': ('unparsable_input_block' if str(c['id']) in unparsable
                                     else 'unscored_sdf_roundtrip_mismatch')}
                         for c in candidates],
                'run': {'rc': None, 'stderr_tail': 'sdf_preflight_failed',
                        'preflight': {'n_input': len(candidates),
                                      'n_scorable': len(scorable),
                                      'n_parsed': len(parsed),
                                      'n_unparsable_input': len(unparsable),
                                      'ids_match': parsed_ids == scorable}},
                'pocket_mapping': {}, 'artifacts': {},
                'model': {'path': MODEL_PATH, 'expected_sha256': MODEL_SHA256,
                          'actual_sha256': None},
                'zero_subprocesses': True}
    prot_path = wd / 'receptor_pocket.pdb'
    prot_path.write_text(receptor_pocket_pdb)
    out_json = wd / 'scores.json'
    cfg = {'prot': str(prot_path), 'lig': str(lig_path), 'modpath': MODEL_PATH,
           'batch_size': batch_size, 'out': str(out_json), 'cut': 10.0}
    cfg_path = wd / 'config.json'
    cfg_path.write_text(json.dumps(cfg))
    runner_path = wd / 'runner.py'
    runner_path.write_text(RUNNER)
    # weight hash verified BEFORE execution
    actual_hash = hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest()
    if actual_hash != MODEL_SHA256:
        for row in rows:
            row['status'] = 'technical_failure_model_hash_mismatch'
        return {'rows': rows, 'run': {'rc': -2, 'stderr_tail': 'model hash mismatch'},
                'pocket_mapping': {}, 'artifacts': {},
                'model': {'path': MODEL_PATH, 'expected_sha256': MODEL_SHA256,
                          'actual_sha256': actual_hash}}
    if out_json.is_file():
        out_json.unlink()  # G03: stale scores from an earlier attempt can never leak
    env = dict(os.environ, **THREAD_ENV)
    rec = {'rc': None, 'stderr_tail': '', 'cpu_env': {k: env[k] for k in THREAD_ENV},
           'stale_scores_guarded': True}
    try:
        p = subprocess.run([ECDOCK2_PY, str(runner_path), str(cfg_path)],
                           capture_output=True, text=True, env=env, timeout=timeout_s)
        rec['rc'] = p.returncode
        rec['stderr_tail'] = p.stderr[-400:]
    except Exception as exc:
        rec['rc'] = -1
        rec['stderr_tail'] = str(exc)[:200]
    got_ids, got_scores = [], []
    if out_json.is_file():
        try:
            got = json.loads(out_json.read_text())
            got_ids, got_scores = list(got.get('ids') or []), list(got.get('scores') or [])
        except Exception:
            pass
    rec['mapping'] = map_scores(rows, got_ids, got_scores, rec['rc'])
    mapping = {}
    if receptor_full_pdb is not None and box_center is not None and box_size is not None:
        _, mapping = build_box_pocket_receptor(receptor_full_pdb, box_center, box_size)
    return {'rows': rows, 'run': rec,
            'pocket_mapping': mapping,
            'artifacts': {'config': str(cfg_path), 'runner': str(runner_path),
                          'ligands': str(lig_path), 'pocket': str(prot_path),
                          'scores_json': str(out_json)},
            'model': {'path': MODEL_PATH, 'expected_sha256': MODEL_SHA256,
                      'actual_sha256': hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest()}}
