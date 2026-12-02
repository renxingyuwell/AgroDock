"""Local Boltz joint prediction with per-model receptors and common validation.

Model confidence remains a distinct measurement, never a docking energy or an
experimental probability. Inference artifacts remain separate from the ranked
classical ensemble until a registered comparison supports their selection rule.
"""
from dataclasses import asdict, replace
import hashlib
import itertools
import math
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

from Bio.PDB import PDBParser, PDBIO, Superimposer
from Bio.SeqUtils import seq1
import numpy as np
from rdkit import Chem

from app.modules.analysis.physical_validation import validate_poses, validation_blockers, runtime_identity
from app.modules.preparation.paired_msa import boltz_paired_csv, prepare_paired_msas
from app.modules.preparation.structure_templates import (POLYMER_MODIFICATION_PARENTS,
                                                        prepare_boltz_templates)
from app.modules.preparation.context_entities import prepare_boltz_context_entities
from app.modules.analysis.metal_context_validation import context_validation_blockers, validate_metal_contexts
from app.modules.analysis.joint_sampling_diagnostics import summarize_joint_sampling

BACKEND = Path(__file__).resolve().parents[2]


def omitted_prediction_components(path):
    """Non-water HET groups of the input, each with its system-inventory class."""
    from app.modules.preparation.system_inventory import classify_component
    structure = PDBParser(QUIET=True).get_structure('source_components', str(path))
    rows = []
    for r in structure.get_residues():
        if r.id[0] in (' ', 'W'):
            continue
        entity_class, evidence = classify_component(r.resname, list(r.get_atoms()))
        rows.append({'chain': r.parent.id, 'number': r.id[1], 'insertion_code': r.id[2],
                     'residue_name': r.resname, 'entity_class': entity_class,
                     'entity_evidence': evidence})
    return rows


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def validate_local_msa(path, sequence):
    """The query sequence must match the exact observed receptor sequence."""
    records, current = [], None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('>'):
            if current is not None:
                records.append(current)
            current = ''
        elif current is None:
            raise ValueError('invalid_a3m_header')
        else:
            current += line
    if current is not None:
        records.append(current)
    if not records or records[0] != sequence:
        raise ValueError('msa_query_sequence_mismatch')
    for row in records:
        aligned = ''.join(c for c in row if not c.islower() and c != '.')
        if len(aligned) != len(sequence) or any(c not in 'ACDEFGHIKLMNPQRSTVWYBXZJUO-' for c in aligned):
            raise ValueError('invalid_a3m_alignment_columns')
    return len(records)


# Modified polymer residues that can be represented LOSSLESSLY as a Boltz
# modification: the sequence keeps the canonical parent and the CCD code replaces it
# at that position, so the phosphate (PTR) and the polymer connectivity both survive.
# The table itself lives with the template builder, which has to agree with this
# builder residue-for-residue; anything outside it is refused, never converted.


def protein_input_with_modifications(path, chain_id, *, allowed=None):
    """Sequence + CCD modifications, refusing anything that is not lossless.

    ``allowed`` limits which modified residues may be represented; the default is the
    table above.  A residue outside it keeps the old typed refusal, so a run can never
    silently turn a modified residue into its parent.
    """
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    structure = PDBParser(QUIET=True).get_structure("input", str(path))
    if len(structure) != 1:
        raise ValueError("explicit_single_receptor_model_required")
    protein_chains = [c.id for c in structure[0] if any(r.id[0] == " " for r in c)]
    if protein_chains != [chain_id]:
        raise ValueError("joint_prediction_requires_explicit_single_chain_receptor_input")
    chain = structure[0][chain_id]
    residues = [r for r in chain if r.id[0] == " "]
    allowed_names = {k.upper() for k in (allowed or POLYMER_MODIFICATION_PARENTS)}
    sequence, mapping, modifications = [], [], []
    for index, residue in enumerate(residues, 1):
        name = residue.resname.strip().upper()
        code = seq1(residue.resname)
        if name in allowed_names and name in POLYMER_MODIFICATION_PARENTS:
            if "CA" not in residue:
                raise ValueError("incomplete_or_noncanonical_sequence_requires_explicit_mapping")
            parent_code, parent_name = POLYMER_MODIFICATION_PARENTS[name]
            sequence.append(parent_code)
            modifications.append({"position": index, "ccd": name,
                                  "source_residue_name": residue.resname.strip(),
                                  "canonical_parent": parent_name})
        else:
            if code == "X" or "CA" not in residue:
                raise ValueError("incomplete_or_noncanonical_sequence_requires_explicit_mapping")
            sequence.append(code)
        mapping.append({"prediction_index": index, "source_chain": chain_id,
                        "source_number": residue.id[1], "source_insertion_code": residue.id[2],
                        "residue_name": residue.resname})
    if len(sequence) < 3:
        raise ValueError("insufficient_receptor_sequence")
    return "".join(sequence), mapping, modifications


def protein_input(path, chain_id):
    structure = PDBParser(QUIET=True).get_structure("input", str(path))
    if len(structure) != 1:
        raise ValueError("explicit_single_receptor_model_required")
    protein_chains = [c.id for c in structure[0] if any(r.id[0] == " " for r in c)]
    if protein_chains != [chain_id]:
        raise ValueError("joint_prediction_requires_explicit_single_chain_receptor_input")
    chain = structure[0][chain_id]
    residues = [r for r in chain if r.id[0] == " "]
    sequence, mapping = [], []
    for index, residue in enumerate(residues, 1):
        code = seq1(residue.resname)
        if code == "X" or "CA" not in residue:
            raise ValueError("incomplete_or_noncanonical_sequence_requires_explicit_mapping")
        sequence.append(code)
        mapping.append({"prediction_index": index, "source_chain": chain_id,
                        "source_number": residue.id[1], "source_insertion_code": residue.id[2],
                        "residue_name": residue.resname})
    if len(sequence) < 3:
        raise ValueError("insufficient_receptor_sequence")
    return "".join(sequence), mapping


def prepare_chain_msas(proteins, directory, *, msa_path=None, msa_paths=None, single_sequence=False):
    if sum(bool(v) for v in (msa_path, msa_paths, single_sequence)) != 1:
        raise ValueError('provide_one_local_msa_mode_or_explicit_single_sequence')
    if msa_path and len(proteins) != 1:
        raise ValueError('multichain_requires_per_chain_msa_or_explicit_single_sequence')
    sources = {p['source_chain'] for p in proteins}
    if msa_paths is not None and (not isinstance(msa_paths, dict) or set(msa_paths) != sources):
        raise ValueError('msa_paths_require_complete_source_chain_keys')
    records, sequence_msas = [], {}
    for index, protein in enumerate(proteins):
        row = {'source_chain':protein['source_chain'], 'prediction_chain':protein['prediction_chain'],
               'path':None,'sha256':None,'sequence_count':1,'mode':'single_sequence'}
        if not single_sequence:
            original = msa_path or msa_paths[protein['source_chain']]
            count = validate_local_msa(original, protein['sequence'])
            target = Path(directory) / ('msa.a3m' if msa_path else f'msa_chain_{index:02d}.a3m')
            shutil.copyfile(original, target)
            row.update(path=str(target.resolve()),sha256=sha(target),sequence_count=count,mode='local_a3m')
            previous=sequence_msas.get(protein['sequence'])
            if previous:
                if previous['sha256']!=row['sha256']:
                    raise ValueError('identical_sequence_msa_conflict')
                row['path']=previous['path']
                row['shared_identical_sequence_msa']=True
            else:sequence_msas[protein['sequence']]=row
        records.append(row)
    return records


def protein_assembly_input(path, chain_ids):
    """Map every explicitly supplied protein chain without dropping partners."""
    structure = PDBParser(QUIET=True).get_structure('input', str(path))
    if len(structure) != 1:
        raise ValueError('explicit_single_receptor_model_required')
    observed = [c.id for c in structure[0] if any(r.id[0] == ' ' for r in c)]
    if (not isinstance(chain_ids, list) or not 1 <= len(chain_ids) <= 25 or
            len(set(chain_ids)) != len(chain_ids) or set(chain_ids) != set(observed)):
        raise ValueError('explicit_complete_unique_protein_chain_list_required')
    proteins, mapping = [], []
    for chain_id, predicted_id in zip(chain_ids, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        residues = [r for r in structure[0][chain_id] if r.id[0] == ' ']
        sequence = ''.join(seq1(r.resname) for r in residues)
        if len(sequence) < 3 or 'X' in sequence or any('CA' not in r for r in residues):
            raise ValueError('incomplete_or_noncanonical_sequence_requires_explicit_mapping')
        proteins.append({'source_chain':chain_id, 'prediction_chain':predicted_id, 'sequence':sequence})
        for index, residue in enumerate(residues, 1):
            mapping.append({'prediction_chain':predicted_id,'prediction_index':index,'source_chain':chain_id,
                            'source_number':residue.id[1],'source_insertion_code':residue.id[2],
                            'residue_name':residue.resname})
    return proteins, mapping, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[len(proteins)]


def align_to_source(directory, receptor, mapping, context_chains=None):
    """Apply one protein-derived rigid transform to the whole predicted complex."""
    directory = Path(directory)
    reference = PDBParser(QUIET=True).get_structure("reference", str(receptor))
    predicted = PDBParser(QUIET=True).get_structure("prediction", str(directory / "receptor.pdb"))
    # Identical-sequence chain labels are arbitrary model entities. Choose a
    # whole-protein assignment using only CA geometry, never the ligand answer.
    by_chain = {}
    for row in mapping:by_chain.setdefault(row.get('prediction_chain','A'),[]).append(row)
    equivalent = {}
    for chain, rows in by_chain.items():
        rows.sort(key=lambda r:r['prediction_index'])
        equivalent.setdefault(tuple(r['residue_name'] for r in rows),[]).append(chain)
    permutation_count=math.prod(math.factorial(len(group)) for group in equivalent.values())
    def fit(rows):
        fixed=[reference[0][r['source_chain']][(' ',r['source_number'],r['source_insertion_code'])]['CA'] for r in rows]
        moving=[predicted[0][r.get('prediction_chain','A')][(' ',r['prediction_index'],' ')]['CA'] for r in rows]
        superposition=Superimposer();superposition.set_atoms(fixed,moving)
        return superposition.rms
    original_rmsd=fit(mapping);best_rmsd=original_rmsd;best_mapping=mapping
    if permutation_count<=720:
        groups=list(equivalent.values())
        for assignments in itertools.product(*(itertools.permutations(g) for g in groups)):
            candidate=[]
            for group, assignment in zip(groups,assignments):
                for target,source in zip(group,assignment):
                    for row, identity in zip(by_chain[target],by_chain[source]):
                        candidate.append(dict(row,source_chain=identity['source_chain'],
                            source_number=identity['source_number'],source_insertion_code=identity['source_insertion_code']))
            rmsd=fit(candidate)
            if rmsd < best_rmsd-1e-8:best_rmsd=rmsd;best_mapping=candidate
    mapping=best_mapping
    fixed, moving = [], []
    for record in mapping:
        original = reference[0][record["source_chain"]][(" ", record["source_number"], record["source_insertion_code"])]
        residue = predicted[0][record.get('prediction_chain', 'A')][(" ", record["prediction_index"], " ")]
        if residue.resname != record["residue_name"]:
            # A declared lossless modification that the prediction wrote back as its
            # canonical parent is not a generic sequence mismatch: the model ran, but
            # the output does not carry the declared chemistry (no Se for MSE).  Name
            # the modification and its position so the boundary is actionable instead
            # of looking like a corrupt prediction.
            declared = str(record["residue_name"]).strip().upper()
            predicted = str(residue.resname).strip().upper()
            if declared in POLYMER_MODIFICATION_PARENTS:
                parent = POLYMER_MODIFICATION_PARENTS[declared][1]
                if predicted == parent:
                    raise ValueError(
                        "predicted_structure_dropped_declared_modification:"
                        f"{declared}@{record['source_chain']}:{record['source_number']}")
            raise ValueError("predicted_receptor_sequence_mismatch")
        fixed.append(original["CA"])
        moving.append(residue["CA"])
    sup = Superimposer()
    sup.set_atoms(fixed, moving)
    global_ca_rmsd = float(sup.rms)
    eff_sup = sup
    align_method = "all_mapped_protein_CA_Kabsch"
    local_ca_count = None
    if global_ca_rmsd > 2.5:
        lig_raw = Chem.MolFromMolFile(str(directory / "ligand.sdf"), removeHs=False)
        if lig_raw is not None and lig_raw.GetNumConformers() > 0:
            lconf = lig_raw.GetConformer()
            lig_pts = np.asarray(
                [
                    [lconf.GetAtomPosition(i).x, lconf.GetAtomPosition(i).y, lconf.GetAtomPosition(i).z]
                    for i in range(lig_raw.GetNumAtoms())
                    if lig_raw.GetAtomWithIdx(i).GetAtomicNum() > 1
                ],
                dtype=float,
            )
            if len(lig_pts) == 0:
                lig_pts = np.asarray(lconf.GetPositions(), dtype=float)
            if len(lig_pts) > 0:
                loc_fixed, loc_moving = [], []
                for f_ca, m_ca in zip(fixed, moving):
                    ca_xyz = np.asarray(m_ca.get_coord(), dtype=float)
                    if float(np.min(np.linalg.norm(lig_pts - ca_xyz[None, :], axis=1))) <= 10.0:
                        loc_fixed.append(f_ca)
                        loc_moving.append(m_ca)
                if len(loc_fixed) >= 12:
                    sup_loc = Superimposer()
                    sup_loc.set_atoms(loc_fixed, loc_moving)
                    if float(sup_loc.rms) < 0.75 * global_ca_rmsd and float(sup_loc.rms) <= 2.5:
                        eff_sup = sup_loc
                        align_method = "pocket_local_CA_Kabsch_fallback"
                        local_ca_count = len(loc_fixed)
    eff_sup.apply(list(predicted.get_atoms()))
    # Restore source chain IDs, residue numbering and insertion codes only after
    # one common transform; independently fitting chains would distort interfaces.
    chain_map = {r.get('prediction_chain','A'): r['source_chain'] for r in mapping}
    context_chains = set(context_chains or [])
    if set(c.id for c in predicted[0]) != set(chain_map) | context_chains:
        raise ValueError('predicted_protein_chain_coverage_mismatch')
    residues_to_restore = [(predicted[0][r.get('prediction_chain','A')][(' ',r['prediction_index'],' ')], r)
                           for r in mapping]
    if len(residues_to_restore) != sum(len(predicted[0][chain]) for chain in chain_map):
        raise ValueError('predicted_protein_residue_coverage_mismatch')
    for index, (residue, _) in enumerate(residues_to_restore):
        residue.id = (' ', -1000000-index, ' ')
    for residue, r in residues_to_restore:
        residue.id = (' ', r['source_number'], r['source_insertion_code'])
    chains_to_restore = [(predicted[0][key], value) for key, value in chain_map.items()]
    for index, (chain, _) in enumerate(chains_to_restore):
        chain.id = 'temporary_' + str(index)
    for chain, source_id in chains_to_restore:
        chain.id = source_id
    io = PDBIO()
    io.set_structure(predicted)
    io.save(str(directory / "receptor_aligned.pdb"))
    mol = Chem.MolFromMolFile(str(directory / "ligand.sdf"), removeHs=False)
    rotation, translation = eff_sup.rotran
    coords = mol.GetConformer().GetPositions() @ rotation + translation
    for i, coord in enumerate(coords):
        mol.GetConformer().SetAtomPosition(i, coord)
    (directory / "ligand_aligned.sdf").write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n")
    record = {"method": align_method, "ligand_used_for_alignment": False,
              "predicted_ligand_pocket_roi_used": (align_method == "pocket_local_CA_Kabsch_fallback"),
              "output_residue_identity": "source",
              "context_prediction_chains": sorted(context_chains),
              "chain_assignment": {"method":"identical_sequence_CA_only_permutation_search",
                  "possible_assignments":permutation_count,"search_complete":permutation_count<=720,
                  "assignment_budget":720,"original_order_ca_rmsd_angstrom":float(original_rmsd),
                  "ligand_used":False,"experimental_chain_identity_resolved":False},
              "ca_count": len(fixed), "ca_rmsd_angstrom": float(eff_sup.rms),
              "global_ca_rmsd_angstrom": float(global_ca_rmsd),
              "local_pocket_ca_count": local_ca_count,
              "row_vector_rotation": rotation.tolist(), "translation": translation.tolist(),
              "residue_map": mapping}
    (directory / "alignment.json").write_text(json.dumps(record, indent=2))
    return record


# The same metal/ion set the preparation policy keeps under auto_safe.  A component
# in this set is part of the declared system; an organic additive is not.
METAL_ION_NAMES = {
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
    "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG",
    "AL", "GA", "CL", "BR", "IOD", "I",
}


def classify_omitted_components(omitted, config):
    """Split omitted source components into essential and policy-removable.

    The project already decides this for the classical arms: ``auto_safe`` keeps
    metals and inorganic ions and removes undeclared organic HETATM.  The structural
    arm must use the same policy instead of treating every non-water component as
    essential (which would make almost every crystal system unpassable) or ignoring
    all of them (which could let essential metal cofactors pass unflagged).
    """
    from app.modules.preparation.system_inventory import split_by_policy
    policy = (getattr(config, 'heterogen_policy', None) or 'auto_safe').strip().lower()
    kept = {str(x).strip().upper() for x in (getattr(config, 'keep_heterogens', None) or [])}
    if all('entity_class' in row for row in omitted):
        return split_by_policy(omitted, policy=policy, keep_heterogens=kept)
    # legacy rows (old records without inventory classes) keep the name-list rule
    essential, removable = [], []
    for row in omitted:
        name = str(row['residue_name']).strip().upper()
        if policy == 'preserve_all':
            essential.append(row)
        elif policy == 'remove_all':
            removable.append(row)
        elif policy == 'selected':
            (essential if name in kept else removable).append(row)
        elif name in kept or name in METAL_ION_NAMES:
            essential.append(row)
        else:
            removable.append(row)
    return essential, removable


def system_applicability_for(omitted, represented, config):
    """Keep the component-applicability state with the candidate.

    A prediction that omits an ESSENTIAL source component cannot be validated as an
    ordinary noncovalent system: the omitted entity is a system-level unknown, not a
    pass.  Re-validation elsewhere must carry this value instead of rebuilding a
    plain ``DockingConfig()`` whose ``status`` says ready.
    """
    unrepresented = [row for row in omitted if
                     (row['chain'], row['number'], row['insertion_code'].strip(), row['residue_name'])
                     not in represented]
    essential, removable = classify_omitted_components(unrepresented, config)
    system_class = ('joint_prediction_omits_source_components' if essential
                    else getattr(config, 'system_class', 'noncovalent_small_molecule'))
    return system_class, essential


def declared_site_context(config, box=None, box_source=None):
    """Bind the declared site, or refuse.  A default box is never used.

    ``DockingConfig`` defaults to center (0,0,0) / size 20 A.  Passing that to
    ``validate_poses`` makes ``search_region`` compare every pose with a box at the
    origin: on the 12-case structural batch that turned all 55 samples into
    ``search_region:fail``.  A supplementary arm must therefore state where its site
    came from; when it cannot, the run stops with a typed reason instead of being
    validated against a box nobody declared.
    """
    source = (box_source or getattr(config, "box_source", None) or "").strip().lower()
    if source in ('', 'blind_receptor_bbox'):
        # no declared site, or a receptor-bbox fallback: refuse with a typed reason
        raise ValueError("declared_site_box_required")
    if box is not None:
        center = [float(box["center_x"]), float(box["center_y"]), float(box["center_z"])]
        size = [float(box["size_x"]), float(box["size_y"]), float(box["size_z"])]
    else:
        center = [float(getattr(config, "center_" + axis, 0.0) or 0.0) for axis in "xyz"]
        size = [float(getattr(config, "size_" + axis, 20.0) or 20.0) for axis in "xyz"]
        # an untouched DockingConfig is not a declaration: center (0,0,0) with the
        # default 20 A box and the default 'manual' label means nobody chose a site
        if source == 'manual' and center == [0.0, 0.0, 0.0] and size == [20.0, 20.0, 20.0]:
            raise ValueError("declared_site_box_required")
    if any(v <= 0 for v in size):
        raise ValueError("declared_site_box_required")
    return {"center": center, "size": size, "box_source": str(source)}


class BoltzDockingAdapter:
    def __init__(self, work_dir, runtime=None, cache=None):
        from app.core.runtime_paths import resolve_boltz_cache, resolve_python_env
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        resolved_py = resolve_python_env("boltz", env_vars=("AGRODOCK_BOLTZ_PYTHON",), fallback_import="boltz")
        self.runtime = Path(runtime or resolved_py or (BACKEND / ".venvs/boltz/bin/python"))
        self.cache = Path(cache or os.environ.get("AGRODOCK_BOLTZ_CACHE") or resolve_boltz_cache()).resolve()

    # Runs inside the BOLTZ runtime (its own venv), where the ingestion code lives.
    # Detects any silent `x if token != "CCD" else "PARENT"` normalization in the
    # schema parser: that line is exactly what turned declared MSE into MET.
    _INGESTION_PROBE = r'''
import inspect, json, re
try:
    from boltz.data.parse import schema as _schema
    src = inspect.getsource(_schema)
    lossy = {}
    for var, token, name, parent in re.findall(
            r'(\w+)\s*=\s*(\w+)\s+if\s+\2\s*!=\s*"([A-Z0-9]{1,3})"\s*else\s*"([A-Z0-9]{1,3})"', src):
        if name != parent:
            lossy[name] = parent
    print(json.dumps({"ok": True, "lossy": lossy, "module": _schema.__file__}))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
'''

    def probe_runtime_modification_normalizations(self, timeout=120):
        """CCDs the installed ingestion silently maps to a canonical parent."""
        probe = subprocess.run(
            [str(self.runtime), '-c', self._INGESTION_PROBE],
            capture_output=True, text=True, timeout=timeout)
        line = next((l for l in probe.stdout.splitlines() if l.strip().startswith('{')), None)
        if line is None:
            raise ValueError(f"boltz_modification_probe_unreadable:{(probe.stderr or '')[:160]}")
        payload = json.loads(line)
        if not payload.get('ok'):
            raise ValueError(f"boltz_modification_probe_failed:{payload.get('error', '')[:160]}")
        return payload.get('lossy') or {}

    def run(self, receptor, smiles, config, *, chain_id="A", chain_ids=None, msa_path=None, msa_paths=None,
            paired_msa_paths=None,
            template_specs=None, template_cutoff_date=None,
            context_entity_specs=None,
            single_sequence=False, samples=5, seed=1701, gpu=1, sampling_steps=200,
            box=None, box_source=None,
            msa_mode=None, public_sequence_declared=False,
            template_source=None, allow_polymer_modifications=False):
        site = declared_site_context(config, box=box, box_source=box_source)
        # S2: a server-side MSA may only be requested for a sequence that has been
        # explicitly declared public; an unpublished user protein must never leave
        # the host through this path.
        use_msa_server = (msa_mode == 'server')
        if use_msa_server:
            if not public_sequence_declared:
                raise ValueError('msa_server_requires_public_sequence_declaration')
            if msa_path or msa_paths or single_sequence:
                raise ValueError('msa_server_mode_is_exclusive')
        elif sum(bool(v) for v in (msa_path, msa_paths, single_sequence)) != 1:
            raise ValueError("provide_local_msa_or_explicit_single_sequence")
        if not 1 <= samples <= 32 or seed <= 0 or not 1 <= sampling_steps <= 1000:
            raise ValueError("invalid_boltz_sampling_budget")
        attempt = Path(tempfile.mkdtemp(prefix="boltz_", dir=self.work_dir))
        modifications = []
        if chain_ids is None:
            if allow_polymer_modifications:
                sequence, mapping, modifications = protein_input_with_modifications(receptor, chain_id)
            else:
                sequence, mapping = protein_input(receptor, chain_id)
            proteins, ligand_chain = [{'prediction_chain':'A','source_chain':chain_id,'sequence':sequence}], 'B'
        else:
            proteins, mapping, ligand_chain = protein_assembly_input(receptor, chain_ids)
            sequence = proteins[0]['sequence']
            if msa_path and len(proteins) > 1:
                raise ValueError('multichain_requires_per_chain_msa_or_explicit_single_sequence')
        # Fidelity gate BEFORE any inference: the installed Boltz ingestion may
        # silently normalize a declared modification back to its canonical parent
        # (the r41/r42 7JNB runs proved MSE -> MET with zero Se in the processed
        # npz and every raw output).  Declaring a modification the runtime cannot
        # preserve would burn GPU time and then fail the alignment guard — or
        # worse, ship a parent-residue model as if the chemistry were modelled.
        # The check reads the INSTALLED parser source, so a future runtime that
        # really preserves the CCD reopens the path by itself.
        if modifications:
            _lossy = self.probe_runtime_modification_normalizations()
            _blocked = sorted({m['ccd'] for m in modifications if m['ccd'] in _lossy})
            if _blocked:
                _positions = sorted(m['position'] for m in modifications if m['ccd'] in _blocked)
                raise ValueError(
                    'boltz_runtime_cannot_preserve_modification:'
                    + ','.join(f"{ccd}@{'/'.join(str(p) for p in _positions)}"
                               for ccd in _blocked))
        omitted = omitted_prediction_components(receptor)
        shutil.copyfile(receptor, attempt / "source_receptor.pdb")
        if use_msa_server:
            msas = [{'source_chain': p['source_chain'], 'prediction_chain': p['prediction_chain'],
                     'path': None, 'sha256': None, 'sequence_count': None, 'mode': 'server_msa'} for p in proteins]
        else:
            msas = prepare_chain_msas(proteins, attempt, msa_path=msa_path, msa_paths=msa_paths,
                                      single_sequence=single_sequence)
        pairing_audit = None
        paired_records = []
        if paired_msa_paths is not None:
            if single_sequence or msa_paths is None:
                raise ValueError('paired_msa_requires_per_chain_unpaired_msa_paths')
            paired_records, pairing_audit = prepare_paired_msas(proteins, attempt, paired_msa_paths)
            combined = []
            for index, (protein, msa, paired) in enumerate(zip(proteins, msas, paired_records)):
                combined.append(boltz_paired_csv(
                    protein, msa['path'], paired, attempt / f'boltz_msa_chain_{index:02d}.csv'))
            msa_by_chain = {p['prediction_chain']: row['path'] for p, row in zip(proteins, combined)}
        else:
            combined = []
            msa_by_chain = ({r['prediction_chain']: None for r in msas} if use_msa_server
                            else {r['prediction_chain']: r['path'] or 'empty' for r in msas})
        if (template_specs is None) != (template_cutoff_date is None):
            raise ValueError('template_specs_and_cutoff_date_must_be_declared_together')
        template_payload, template_audit = ([], [])
        if template_specs is not None:
            template_payload, template_audit = prepare_boltz_templates(
                proteins, attempt, template_specs, cutoff_date=template_cutoff_date)
        context_payload, context_audit = ([], [])
        if context_entity_specs is not None:
            context_payload, context_audit = prepare_boltz_context_entities(
                receptor, proteins, ligand_chain, context_entity_specs, self.cache / "mols",
                graph_python=str(self.runtime))
        represented = {(row['source_chain'], row['source_residue_number'], row['source_insertion_code'].strip(), row['ccd'])
                       for row in context_audit}
        # polymer modifications are represented IN the protein sequence, not as
        # free context entities; without this they would read as omitted components
        for modification in (modifications or []):
            source = mapping[modification['position'] - 1]
            represented.add((source['source_chain'], source['source_number'],
                             str(source['source_insertion_code']).strip(), modification['ccd']))
        unrepresented = [row for row in omitted if
            (row['chain'], row['number'], row['insertion_code'].strip(), row['residue_name']) not in represented]
        # The site and the system applicability travel WITH the candidate.  The
        # component state is never reset to a plain noncovalent pass: when the
        # prediction omits source components the applicability stays unknown.
        omitted_system_class, essential_omitted = system_applicability_for(omitted, represented, config)
        _removable_all = [row for row in omitted if row not in essential_omitted]
        removable_omitted = [row for row in _removable_all
                             if (row['chain'], row['number'], row['insertion_code'].strip(), row['residue_name'])
                             not in represented]
        validation_config = replace(config,
                                    system_class=omitted_system_class,
                                    center_x=site['center'][0], center_y=site['center'][1],
                                    center_z=site['center'][2],
                                    size_x=site['size'][0], size_y=site['size'][1], size_z=site['size'][2])
        # JSON is a YAML subset; avoids string interpolation in YAML or commands.
        protein_entries = []
        for p in proteins:
            entry = {"id": p['prediction_chain'], "sequence": p['sequence']}
            msa_value = msa_by_chain[p['prediction_chain']]
            if msa_value:
                entry["msa"] = msa_value
            if modifications and p['prediction_chain'] == proteins[0]['prediction_chain']:
                entry["modifications"] = [{"position": m["position"], "ccd": m["ccd"]}
                                          for m in modifications]
            protein_entries.append({"protein": entry})
        payload = {"version": 1, "sequences": protein_entries
                   + [{"ligand": {"id": ligand_chain, "smiles": smiles}}] + context_payload}
        if template_payload:
            payload["templates"] = template_payload
        input_path = attempt / "study.yaml"
        input_path.write_text(json.dumps(payload, indent=2))
        command = [str(self.runtime.with_name("boltz")), "predict", str(input_path), "--out_dir", str(attempt / "output"),
                   "--cache", str(self.cache), "--model", "boltz2", "--seed", str(seed),
                   "--diffusion_samples", str(samples), "--sampling_steps", str(sampling_steps),
                   "--devices", "1", "--no_kernels", "--use_potentials"]
        if use_msa_server:
            command += ["--use_msa_server"]
        environment = runtime_identity(self.runtime)
        if environment["identity"]["packages"].get("boltz") != "2.2.1":
            raise ValueError("boltz_adapter_version_not_validated")
        record = {"schema_version": "1.0", "method": "boltz2", "command": command,
                  "msa_mode_requested": msa_mode or ('single_sequence' if single_sequence else 'local_a3m'),
                  "public_sequence_declared": bool(public_sequence_declared),
                  "template_source": template_source,
                  "polymer_modifications": modifications,
                  "polymer_modification_policy": ("lossless_ccd_modification" if modifications
                                                  else "no_modified_residues"),
                  "declared_site": site,
                  "source_receptor_path": str(receptor),
                  "system_applicability": omitted_system_class,
                  "environment": environment, "seed": seed, "samples": samples,
                  "msa_mode": "single_sequence" if single_sequence else "local_msa",
                  "templates": template_audit,
                  "template_policy": ("explicit_protein_only_structure_conditioning"
                                      if template_audit else "no_structure_template"),
                  "template_cutoff_date": template_cutoff_date,
                  "processed_templates": [],
                  "context_entities": context_audit,
                  "context_entity_policy": ("explicit_CCD_identity_without_source_coordinates"
                                            if context_audit else "no_context_entities"),
                  "constraints": [], "binding_affinity_requested": False, "residue_map": mapping,
                  "protein_chains": proteins, 'ligand_chain': ligand_chain,
                  "source_nonwater_components": omitted,
                  "omitted_source_components": unrepresented,
                  "omitted_essential_components": (locals().get('essential_omitted') or []),
                  "omitted_policy_removable": (locals().get('removable_omitted') or []),
                  "chain_mapping_policy": "global_protein_CA_identical_sequence_permutation_search",
                  "source_receptor_sha256": sha(receptor), "input_sha256": sha(input_path),
                  "msa_sha256": sha(msa_path) if msa_path else None,
                  "chain_msas": msas, "paired_chain_msas": paired_records,
                  "boltz_combined_msas": combined, "msa_pairing_audit": pairing_audit,
                  "msa_pairing_policy": (pairing_audit or {}).get("policy", "unpaired_per_chain; no_user_paired_alignment"),
                  "sampling_config": asdict(config), "status": "running", "candidates": []}
        record_path = attempt / "method.json"
        record_path.write_text(json.dumps(record, indent=2))
        start = time.monotonic()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with (attempt / "prediction.log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=7200)
            if result.returncode:
                raise RuntimeError(f"boltz_exit_{result.returncode}")
            processed_templates = sorted(
                (attempt / "output/boltz_results_study/processed/templates").glob("study_*.npz"))
            if template_payload and len(processed_templates) != len(template_payload):
                raise ValueError("boltz_processed_template_cardinality_mismatch")
            record["processed_templates"] = [
                {"path": str(path), "sha256": sha(path)} for path in processed_templates]
            folder = attempt / "output/boltz_results_study/predictions/study"
            cifs = sorted(folder.glob("study_model_*.cif"))
            if len(cifs) != samples:
                raise ValueError("boltz_output_cardinality_mismatch")
            for cif in cifs:
                output = attempt / cif.stem
                conversion = [str(self.runtime), str(Path(__file__).with_name("boltz_structure_worker.py")),
                              "--cif", str(cif), "--smiles", smiles, "--out", str(output)]
                conversion += ['--protein-chains'] + [p['prediction_chain'] for p in proteins] + ['--ligand-chain',ligand_chain]
                if context_audit:
                    conversion += ['--context-chains'] + [row['prediction_chain'] for row in context_audit]
                process = subprocess.run(conversion, capture_output=True, text=True, timeout=120)
                (attempt / (cif.stem + "_conversion.log")).write_text(process.stdout + process.stderr)
                if process.returncode:
                    raise RuntimeError("boltz_chemical_conversion_failed: " + process.stderr[-1000:])
                alignment = align_to_source(output, receptor, mapping,
                    context_chains=[row['prediction_chain'] for row in context_audit])
                context_validation = validate_metal_contexts(
                    output / "receptor_aligned.pdb", receptor, context_audit) if context_audit else None
                sdf = (output / "ligand_aligned.sdf").read_text()
                receptor_path = output / "receptor_aligned.pdb"
                pose = SimpleNamespace(sdf_content=sdf, pdbqt_content="", interaction_summary={
                    "ligand_microstate": {"smiles": smiles}, "receptor_conformation": {
                        "status": "ready", "mode": "joint_prediction", "pose_sdf_sha256": hashlib.sha256(sdf.encode()).hexdigest(),
                        "pdb_path": str(receptor_path), "pdb_sha256": sha(receptor_path)}})
                validate_poses([pose], None, validation_config, output / "validation")
                confidence = json.loads((folder / ("confidence_" + cif.stem + ".json")).read_text())
                physical_blockers = validation_blockers(pose)
                context_blockers = context_validation_blockers(
                    context_validation, required=any(row["role"] in {"metal", "ion"} for row in context_audit))
                record["candidates"].append({"model": cif.stem, "sdf_path": str(output / "ligand_aligned.sdf"),
                    "receptor_path": str(receptor_path), "receptor_sha256": sha(receptor_path),
                    "source_receptor_sha256": record["source_receptor_sha256"],
                    "frame": "protein_CA_global_transform_predicted_to_source",
                    "declared_site": site,
                    "system_applicability": record["system_applicability"],
                    "validation_receptor": "predicted_own_receptor",
                    "raw_complex_path": str(cif), "raw_complex_sha256": sha(cif),
                    "confidence": confidence, "confidence_scope": "Boltz model internal; not calibrated experimental probability",
                    "docking_energy": None, "alignment": alignment,
                    "context_validation": context_validation,
                    "context_blockers": context_blockers,
                    "physical_validation": pose.interaction_summary["physical_validation"],
                    "physical_blockers": physical_blockers,
                    "selection_blockers": list(dict.fromkeys(physical_blockers + context_blockers)),
                    "selection_status": ("ineligible_context" if context_blockers else
                                         "physically_ineligible" if physical_blockers else
                                         "supplementary_method_candidate")})
            record["weights"] = {str(p.relative_to(self.cache)): sha(p) for p in self.cache.glob("*.ckpt")}
            if "boltz2_conf.ckpt" not in record["weights"]:
                raise ValueError("prediction_weight_identity_unavailable")
            record["sampling_diversity"] = summarize_joint_sampling(record["candidates"], invocation_count=1)
            record["status"] = "completed"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            record.update(status="failed", error=str(exc))
        finally:
            record["elapsed_seconds"] = time.monotonic() - start
            record["artifact_directory"] = str(attempt)
            record_path.write_text(json.dumps(record, indent=2, allow_nan=False))
        return record
