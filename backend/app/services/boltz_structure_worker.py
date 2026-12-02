"""Convert Boltz 2.2.1 SMILES outputs using its exact named chemical graph.

Run inside the Boltz environment. Never infer bonds from predicted distances and
never deserialize a pickle supplied by a user.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem


def named_ligand(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("one_connected_ligand_required")
    mol = Chem.AddHs(mol)
    # Same order of operations as boltz/data/parse/schema.py, SMILES branch.
    ranks = Chem.CanonicalRankAtoms(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    for atom, rank in zip(mol.GetAtoms(), ranks):
        atom.SetProp("name", atom.GetSymbol().upper() + str(rank + 1))
    # Re-sanitize after H removal before SDF kekulization; otherwise stale
    # explicit-H valence caches can change aromatic bond orders on serialization.
    return Chem.RemoveHs(mol, sanitize=True)


def _explicit_stereo_signature(mol):
    """提取分子已显式声明的手性中心拓扑秩标签与双键 E/Z 立体标记集合。"""
    work = Chem.Mol(mol)
    Chem.AssignStereochemistry(work, cleanIt=False, force=False)
    ranks = list(Chem.CanonicalRankAtoms(work, breakTies=False, includeChirality=False))
    explicit_chiral = {}
    for atom in work.GetAtoms():
        tag = atom.GetChiralTag()
        if tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            explicit_chiral[(ranks[atom.GetIdx()], atom.GetSymbol())] = int(tag)
    explicit_bond_stereo = {}
    for bond in work.GetBonds():
        st = bond.GetStereo()
        if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ,
                  Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS):
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            explicit_bond_stereo[tuple(sorted((ranks[a1], ranks[a2])))] = str(st)
    return explicit_chiral, explicit_bond_stereo


def _ligand_identity_preserved(orig_smiles, reread_mol):
    """验证 3D SDF 回读分子与输入 SMILES 的图连通性及显式立体中心完全一致。

    允许输入 SMILES 中原本未指定的消旋/顺反未知中心在 3D 实例化时落定单一构型，
    但严禁分子连接图改变或任何已显式声明的 R/S、E/Z 发生翻转。
    """
    orig = Chem.MolFromSmiles(orig_smiles)
    if orig is None or reread_mol is None:
        return False
    orig_copy = Chem.Mol(orig)
    reread_copy = Chem.Mol(reread_mol)
    try:
        Chem.SanitizeMol(orig_copy)
        Chem.SanitizeMol(reread_copy)
    except Exception:
        return False
    if Chem.MolToSmiles(reread_copy, isomericSmiles=False) != Chem.MolToSmiles(orig_copy, isomericSmiles=False):
        return False
    # 若直接同构SMILES也一致，则立刻通过
    if Chem.MolToSmiles(reread_copy, isomericSmiles=True) == Chem.MolToSmiles(orig_copy, isomericSmiles=True):
        return True
    orig_chiral, orig_bonds = _explicit_stereo_signature(orig_copy)
    re_chiral, re_bonds = _explicit_stereo_signature(reread_copy)
    # 若输入原本就带显式立体声明且均存在于回读中，必须逐一保持不翻转
    for key, val in orig_chiral.items():
        if re_chiral.get(key) != val:
            return False
    for key, val in orig_bonds.items():
        if re_bonds.get(key) != val:
            return False
    return True


def convert(cif, smiles, protein_chain, ligand_chain, output, *, context_chains=None, graph_factory=named_ligand,
            mapping_rule="boltz_2.2.1_explicit_hydrogen_canonical_atom_names",
            packages=("boltz", "rdkit", "gemmi")):
    structure = gemmi.read_structure(str(cif))
    if len(structure) != 1:
        raise ValueError("one_model_per_prediction_required")
    model = structure[0]
    protein_chains = [protein_chain] if isinstance(protein_chain, str) else protein_chain
    context_chains = list(context_chains or [])
    if (len(set(protein_chains)) != len(protein_chains) or ligand_chain in protein_chains or
            len(set(context_chains)) != len(context_chains) or
            set(context_chains) & (set(protein_chains) | {ligand_chain}) or
            set(c.name for c in model) != set(protein_chains) | {ligand_chain} | set(context_chains)):
        raise ValueError("unexpected_prediction_chains")
    ligand = graph_factory(smiles)
    residues = list(model[ligand_chain])
    if len(residues) != 1:
        raise ValueError("one_ligand_residue_required")
    observed = {}
    for atom in residues[0]:
        if atom.element.atomic_number == 1:
            continue
        if atom.name in observed or atom.altloc not in ("\x00", " "):
            raise ValueError("ambiguous_predicted_atom")
        observed[atom.name] = atom
    expected = {atom.GetProp("name") for atom in ligand.GetAtoms()}
    if set(observed) != expected:
        raise ValueError("ligand_atom_name_coverage_mismatch")
    conf = Chem.Conformer(ligand.GetNumAtoms())
    mapping = []
    for atom in ligand.GetAtoms():
        predicted = observed[atom.GetProp("name")]
        if predicted.element.atomic_number != atom.GetAtomicNum():
            raise ValueError("ligand_element_mismatch")
        xyz = [predicted.pos.x, predicted.pos.y, predicted.pos.z]
        if not np.all(np.isfinite(xyz)):
            raise ValueError("nonfinite_prediction_coordinates")
        conf.SetAtomPosition(atom.GetIdx(), xyz)
        mapping.append({"graph_atom_index": atom.GetIdx(), "cif_atom_name": predicted.name,
                        "element": atom.GetSymbol()})
    ligand.RemoveAllConformers()
    ligand.AddConformer(conf)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    block = Chem.MolToMolBlock(ligand)
    reread = Chem.MolFromMolBlock(block, removeHs=False)
    if not _ligand_identity_preserved(smiles, reread):
        raise ValueError("serialized_ligand_identity_changed")
    (output / "ligand.sdf").write_text(block + "\n$$$$\n")
    del model[ligand_chain]
    structure.write_pdb(str(output / "receptor.pdb"))
    record = {"chemical_graph": "input_smiles", "atom_mapping": mapping,
              "mapping_rule": mapping_rule,
              "coordinate_frame": "predicted_complex", "affinity": None,
              "versions": {p: importlib.metadata.version(p) for p in packages}}
    (output / "conversion.json").write_text(json.dumps(record, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif", required=True)
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument('--protein-chains', nargs='+', default=['A'])
    parser.add_argument('--ligand-chain', default='B')
    parser.add_argument('--context-chains', nargs='*', default=[])
    args = parser.parse_args()
    if importlib.metadata.version("boltz") != "2.2.1":
        raise ValueError("boltz_atom_mapping_version_not_validated")
    convert(args.cif, args.smiles, args.protein_chains, args.ligand_chain, args.out,
            context_chains=args.context_chains)


if __name__ == "__main__":
    main()
