"""Version-pinned inference with seeded ligand reference geometry and Torch ops."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem


def write_reference_ligand(smiles, seed, path):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('one_connected_ligand_required')
    mol = Chem.AddHs(mol)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    if AllChem.EmbedMolecule(mol, parameters) != 0:
        raise ValueError('seeded_reference_conformer_failed')
    block = Chem.MolToMolBlock(mol)
    reread = Chem.MolFromMolBlock(block)
    if reread is None or Chem.MolToSmiles(reread) != Chem.MolToSmiles(Chem.MolFromSmiles(smiles)):
        raise ValueError('reference_ligand_identity_changed')
    Path(path).write_text(block + '\n$$$$\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--msa', choices=['true', 'false'], required=True)
    args = parser.parse_args()
    if importlib.metadata.version('protenix') != '2.0.0':
        raise ValueError('unsupported_protenix_runtime')
    import torch
    from protenix.utils.seed import seed_everything
    seed_everything(args.seed, deterministic=True)
    torch.set_num_threads(4)
    root = Path(args.input).parent
    payload = json.loads(Path(args.input).read_text())
    ligands = [entity['ligand'] for entity in payload[0]['sequences'] if 'ligand' in entity]
    if len(ligands) != 1:
        raise ValueError('exactly_one_ligand_entity_required')
    ligand = ligands[0]
    reference = root / 'ligand_reference.sdf'
    write_reference_ligand(ligand['ligand'], args.seed, reference)
    ligand['ligand'] = 'FILE_' + str(reference.resolve())
    engine_input = root / 'engine_input.json'
    engine_input.write_text(json.dumps(payload, indent=2))
    (root / 'determinism.json').write_text(json.dumps({
        'ligand_reference_method': 'RDKit_ETKDGv3', 'ligand_reference_seed': args.seed,
        'ligand_reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
        'torch_deterministic_algorithms': True, 'torch_num_threads': 4,
        'model_seed': args.seed, 'experimental_coordinates_used': False,
    }, indent=2))
    from runner.batch_inference import inference_jsons
    inference_jsons(json_file=str(engine_input), out_dir=args.out, model_name=args.model,
                    use_msa=args.msa == 'true', seeds=[args.seed], n_sample=args.samples,
                    n_cycle=10, n_step=args.steps, trimul_kernel='torch', triatt_kernel='torch',
                    enable_fusion=False, use_template=False)


if __name__ == '__main__':
    main()
