"""Map Protenix 2.0.0 SMILES output atoms onto the submitted chemical graph."""
import argparse
from collections import Counter
import importlib.metadata

from rdkit import Chem

try:
    from app.services.boltz_structure_worker import convert
except ModuleNotFoundError:
    from boltz_structure_worker import convert


def named_ligand(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("one_connected_ligand_required")
    mol = Chem.AddHs(mol)
    # protenix/data/inference/json_parser.py::rdkit_mol_to_atom_info.
    counts = Counter()
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol().upper()
        counts[symbol] += 1
        atom.SetProp("name", f"{symbol}{counts[symbol]}")
    return Chem.RemoveHs(mol, sanitize=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif", required=True)
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument('--protein-chains', nargs='+', default=['A'])
    parser.add_argument('--ligand-chain', default='B')
    args = parser.parse_args()
    if importlib.metadata.version("protenix") != "2.0.0":
        raise ValueError("protenix_atom_mapping_version_not_validated")
    convert(args.cif, args.smiles, args.protein_chains, args.ligand_chain, args.out, graph_factory=named_ligand,
            mapping_rule="protenix_2.0.0_element_occurrence_in_input_atom_order",
            packages=("protenix", "rdkit", "gemmi"))


if __name__ == "__main__":
    main()
