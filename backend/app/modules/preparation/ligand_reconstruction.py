"""Reconstruct docked chemistry from explicit atom identity, never guessed bonds.

Meeko SMILES/IDX is authoritative. A complete A{input atom index} map is
accepted for legacy files only when the exact preparation template is supplied.
Coordinates remain in the receptor frame; conversion performs no minimization.
"""

import math
import re
import hashlib
import json
from importlib.metadata import version
from dataclasses import dataclass

from rdkit import Chem


class ReconstructionError(ValueError):
    pass


@dataclass
class LigandRecords:
    atoms: dict
    smiles: str | None
    index_map: dict
    has_metadata: bool
    ligand_text: str
    h_parent: list


def _element(atom_type):
    types = {'A': 'C', 'NA': 'N', 'NS': 'N', 'OA': 'O', 'OS': 'O',
             'SA': 'S', 'HD': 'H', 'HS': 'H', 'HC': 'H'}
    if re.fullmatch(r'G\d+', atom_type):
        return None
    if re.fullmatch(r'CG\d+', atom_type):
        return 'C'
    symbol = types.get(atom_type, atom_type.title())
    try:
        if Chem.GetPeriodicTable().GetAtomicNumber(symbol) > 0:
            return symbol
    except Exception:
        pass
    raise ReconstructionError('unknown_autodock_atom_type')


def parse_ligand_records(text):
    atoms, mapping, smiles, lines, h_parent = {}, {}, None, [], []
    in_flex, model_count, has_metadata = False, 0, False
    for line in text.splitlines():
        if line.startswith('BEGIN_RES'):
            if in_flex:
                raise ReconstructionError('nested_flexible_residue')
            in_flex = True
            continue
        if line.startswith('END_RES'):
            if not in_flex:
                raise ReconstructionError('unmatched_flexible_residue')
            in_flex = False
            continue
        if in_flex:
            continue
        if line.startswith('MODEL'):
            model_count += 1
            if model_count > 1:
                raise ReconstructionError('multiple_models_for_single_pose')
        lines.append(line)
        if line.startswith('REMARK SMILES IDX'):
            has_metadata = True
            try:
                pairs = [int(v) for v in line[len('REMARK SMILES IDX'):].split()]
            except ValueError as exc:
                raise ReconstructionError('invalid_smiles_index_map') from exc
            if len(pairs) % 2:
                raise ReconstructionError('invalid_smiles_index_map')
            for source, target in zip(pairs[::2], pairs[1::2]):
                if source <= 0 or target <= 0 or source in mapping or target in mapping.values():
                    raise ReconstructionError('non_bijective_smiles_index_map')
                mapping[source] = target
        elif line.startswith('REMARK H PARENT'):
            try:
                pairs = [int(v) for v in line[len('REMARK H PARENT'):].split()]
            except ValueError as exc:
                raise ReconstructionError('invalid_hydrogen_parent_map') from exc
            if len(pairs) % 2:
                raise ReconstructionError('invalid_hydrogen_parent_map')
            h_parent.extend(zip(pairs[::2], pairs[1::2]))
        elif line.startswith('REMARK SMILES '):
            has_metadata = True
            if smiles is not None:
                raise ReconstructionError('multiple_ligand_identities')
            smiles = line[len('REMARK SMILES '):].strip()
        elif line.startswith(('ATOM  ', 'HETATM')):
            try:
                serial = int(line[6:11])
                xyz = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
                element = _element(line.split()[-1])
            except (ValueError, IndexError) as exc:
                raise ReconstructionError('invalid_ligand_atom_record') from exc
            if serial in atoms or serial <= 0:
                raise ReconstructionError('duplicate_or_invalid_atom_serial')
            if not all(math.isfinite(v) for v in xyz):
                raise ReconstructionError('nonfinite_ligand_coordinates')
            atoms[serial] = {'name': line[12:16].strip(), 'element': element, 'xyz': xyz}
    if in_flex:
        raise ReconstructionError('unterminated_flexible_residue')
    if not atoms:
        raise ReconstructionError('missing_ligand_coordinates')
    return LigandRecords(atoms, smiles, mapping, has_metadata, '\n'.join(lines) + '\n', h_parent)


def chemical_identity(mol):
    copy = Chem.RemoveHs(Chem.Mol(mol))
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(copy, isomericSmiles=True)


def _validate_mapping(mol, mapping, atoms):
    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    observed = {serial for serial, atom in atoms.items() if atom['element'] not in (None, 'H')}
    if not heavy or set(mapping) != heavy or set(mapping.values()) != observed:
        raise ReconstructionError('incomplete_heavy_atom_mapping')
    if len(set(mapping.values())) != len(mapping):
        raise ReconstructionError('non_bijective_heavy_atom_mapping')
    for idx, serial in mapping.items():
        if mol.GetAtomWithIdx(idx).GetSymbol() != atoms[serial]['element']:
            raise ReconstructionError('mapped_element_mismatch')


def reconstruct_ligand(pdbqt_content, template_mol=None):
    """Return (RDKit molecule or None, JSON-safe audit record)."""
    audit = {'schema_version': '1.0', 'status': 'unavailable', 'method': None, 'reason': None,
             'source_pdbqt_sha256': hashlib.sha256(pdbqt_content.encode()).hexdigest(),
             'heavy_atom_mapping_complete': False, 'coordinates': 'docked_receptor_frame'}
    try:
        records = parse_ligand_records(pdbqt_content)
        if records.has_metadata:
            if not records.smiles or not records.index_map:
                raise ReconstructionError('incomplete_meeko_metadata')
            topology = Chem.MolFromSmiles(records.smiles)
            if topology is None:
                raise ReconstructionError('invalid_ligand_smiles')
            if any(i > topology.GetNumAtoms() for i in records.index_map):
                raise ReconstructionError('smiles_index_out_of_range')
            mapping = {i - 1: serial for i, serial in records.index_map.items()
                       if topology.GetAtomWithIdx(i - 1).GetAtomicNum() > 1}
            _validate_mapping(topology, mapping, records.atoms)
            hydrogen_serials = set()
            parent_counts = {}
            explicit_h = {serial for i, serial in records.index_map.items()
                          if topology.GetAtomWithIdx(i - 1).GetAtomicNum() == 1}
            with_h = Chem.AddHs(topology)
            for parent, serial in records.h_parent:
                if (parent <= 0 or parent > topology.GetNumAtoms() or serial in hydrogen_serials
                        or serial in explicit_h or serial not in records.atoms
                        or records.atoms[serial]['element'] != 'H'):
                    raise ReconstructionError('invalid_hydrogen_parent_map')
                hydrogen_serials.add(serial)
                parent_counts[parent] = parent_counts.get(parent, 0) + 1
                capacity = sum(a.GetAtomicNum() == 1 for a in with_h.GetAtomWithIdx(parent - 1).GetNeighbors())
                if parent_counts[parent] > capacity:
                    raise ReconstructionError('hydrogen_parent_capacity_exceeded')
            observed_h = {serial for serial, atom in records.atoms.items() if atom['element'] == 'H'}
            if hydrogen_serials | explicit_h != observed_h:
                raise ReconstructionError('incomplete_hydrogen_mapping')
            if template_mol is not None and chemical_identity(topology) != chemical_identity(template_mol):
                raise ReconstructionError('preparation_template_identity_mismatch')
            _glue = bool(re.search(r'\s(CG0|G0)\s*$', pdbqt_content, re.MULTILINE))
            if _glue:
                # Vina macrocycle output retains Meeko glue/pseudo atoms.  Do
                # not let RDKitMolCreate guess the graph from those records:
                # build the declared topology and attach mapped real-atom
                # coordinates, then drop every pseudo atom.  This preserves
                # ring closure, stereo and atom identity.
                mol = Chem.Mol(topology)
                mol.RemoveAllConformers()
                conf = Chem.Conformer(mol.GetNumAtoms())
                for idx, serial in mapping.items():
                    x, y, z = records.atoms[serial]['xyz']
                    conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
                mol.AddConformer(conf)
                mol = Chem.AddHs(mol, addCoords=True)
                # Output-level closure gate: every topology bond must be a real
                # covalent bond in the docked coordinates.  A long bond means
                # Vina's glue attraction did not close the ring; refuse with an
                # explicit first cause instead of sending open rings to PB.
                closure_failures = []
                for bond in mol.GetBonds():
                    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    if (mol.GetAtomWithIdx(i).GetAtomicNum() <= 1
                            or mol.GetAtomWithIdx(j).GetAtomicNum() <= 1):
                        continue
                    distance = math.dist(conf.GetAtomPosition(i),
                                         conf.GetAtomPosition(j))
                    if distance > 2.0:
                        closure_failures.append({
                            'topology_atom_indices': [i, j],
                            'elements': [mol.GetAtomWithIdx(i).GetSymbol(),
                                         mol.GetAtomWithIdx(j).GetSymbol()],
                            'distance_angstrom': round(float(distance), 3),
                        })
                if closure_failures:
                    worst = max(closure_failures, key=lambda x: x['distance_angstrom'])
                    audit['closure_failures'] = closure_failures
                    audit['method'] = 'meeko_topology_index_export_no_glue'
                    audit['pseudo_atoms_removed'] = True
                    raise ReconstructionError(
                        'macrocycle_closure_failed:'
                        + ','.join(f"{x['topology_atom_indices'][0]}-{x['topology_atom_indices'][1]}"
                                   for x in closure_failures)
                        + f":{worst['distance_angstrom']}A")
                audit['method'] = 'meeko_topology_index_export_no_glue'
                audit['exporter_version'] = version('meeko')
                audit['hydrogens'] = 'regenerated_after_glue_removal'
                audit['pseudo_atoms_removed'] = True
            else:
                from meeko import PDBQTMolecule, RDKitMolCreate
                molecules = RDKitMolCreate.from_pdbqt_mol(
                    PDBQTMolecule(records.ligand_text, skip_typing=True), keep_flexres=False)
                if len(molecules) != 1 or molecules[0] is None:
                    raise ReconstructionError('meeko_export_failed')
                mol = molecules[0]
                # Meeko export must agree with serial-based input identity even if
                # an engine changes line order or numbering.
                for idx, serial in mapping.items():
                    xyz = mol.GetConformer().GetAtomPosition(idx)
                    if any(abs(xyz[k] - records.atoms[serial]['xyz'][k]) > 1e-4 for k in range(3)):
                        raise ReconstructionError('export_coordinate_mapping_mismatch')
                audit['method'] = 'meeko_smiles_index_export'
                audit['exporter_version'] = version('meeko')
                audit['hydrogens'] = 'meeko_preserved_polar_regenerated_missing'
        else:
            if template_mol is None:
                raise ReconstructionError('missing_chemical_identity')
            mol = Chem.Mol(template_mol)
            mapping = {}
            for serial, atom in records.atoms.items():
                if atom['element'] in (None, 'H'):
                    continue
                match = re.fullmatch(r'A(\d+)', atom['name'])
                if match is None or int(match[1]) in mapping:
                    raise ReconstructionError('invalid_template_atom_names')
                mapping[int(match[1])] = serial
            _validate_mapping(mol, mapping, records.atoms)
            # Tag original indices before removing H; interleaved H must not
            # shift identities. Isotopic H require explicit Meeko metadata.
            if any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in mol.GetAtoms()):
                raise ReconstructionError('isotopic_hydrogen_requires_meeko_metadata')
            for atom in mol.GetAtoms():
                atom.SetIntProp('_input_atom_index', atom.GetIdx())
            mol = Chem.RemoveAllHs(mol)
            mol.RemoveAllConformers()
            conf = Chem.Conformer(mol.GetNumAtoms())
            for atom in mol.GetAtoms():
                source = atom.GetIntProp('_input_atom_index')
                conf.SetAtomPosition(atom.GetIdx(), records.atoms[mapping[source]]['xyz'])
                atom.ClearProp('_input_atom_index')
            mol.AddConformer(conf)
            mol = Chem.AddHs(mol, addCoords=True)
            audit['method'] = 'complete_preparation_template_atom_names'
            audit['hydrogens'] = 'regenerated_after_heavy_atom_assignment'
        if mol.GetNumConformers() != 1 or not all(
            math.isfinite(v) for xyz in mol.GetConformer().GetPositions() for v in xyz
        ):
            raise ReconstructionError('invalid_export_coordinates')
        audit.update(status='verified', heavy_atom_mapping_complete=True,
                     heavy_atom_count=mol.GetNumHeavyAtoms(), chemical_identity=chemical_identity(mol))
        audit['atom_mapping'] = [{'topology_atom_index': idx, 'pdbqt_serial': serial}
                                 for idx, serial in sorted(mapping.items())]
        audit['atom_mapping_index_basis'] = ('smiles_zero_based' if records.has_metadata
                                            else 'preparation_template_zero_based')
        return mol, audit
    except Exception as exc:
        audit['reason'] = str(exc) if isinstance(exc, ReconstructionError) else 'reconstruction_error'
        audit['error_type'] = type(exc).__name__
        return None, audit


def reconstruct_sdf(pdbqt_content, template_mol=None):
    mol, audit = reconstruct_ligand(pdbqt_content, template_mol)
    if mol is None:
        return None, audit
    return (Chem.MolToMolBlock(mol) + '\n> <AGRODOCK_CHEMICAL_RECONSTRUCTION>\n'
            + json.dumps(audit, sort_keys=True) + '\n\n$$$$\n'), audit
