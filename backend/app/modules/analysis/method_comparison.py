"""Same-chemical-state method comparison in a protein-defined coordinate frame.

Residue proximity is a geometric contact fingerprint, not a hydrogen-bond or
binding-energy classifier. Draws from one model/seed are not independent runs.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from app.modules.analysis.pose_metrics import receptor_frame_rmsd_sdf
from app.modules.analysis.physical_validation import validation_blockers
from app.modules.analysis.metal_context_validation import context_validation_blockers
from app.modules.preparation.flexible_receptor import resolve_pose_receptor
from app.modules.preparation.ligand_reconstruction import chemical_identity
from app.modules.benchmark.candidate_evidence import joint_candidate_id


def residue_contacts(sdf, receptor, *, residue_map=None, cutoff=4.0):
    mol = Chem.MolFromMolBlock(sdf, removeHs=True)
    if mol is None or not mol.GetNumConformers():
        raise ValueError("contact_ligand_unreadable")
    coords = mol.GetConformer().GetPositions()
    contacts = {}
    mapping = {(r.get('prediction_chain', 'A'), r["prediction_index"]): r for r in (residue_map or [])}
    for line in Path(receptor).read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        element = line[76:78].strip().upper()
        if not element or element in {"H", "D"}:
            continue
        position = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        distance = float(np.linalg.norm(coords - position, axis=1).min())
        if not np.isfinite(distance):
            raise ValueError("nonfinite_contact_coordinate")
        if distance > cutoff:
            continue
        chain, number, insertion, name = line[21:22].strip(), int(line[22:26]), line[26:27].strip(), line[17:20].strip()
        if residue_map is not None:
            if (chain, number) not in mapping:
                raise ValueError("prediction_contact_residue_mapping_missing")
            row = mapping[(chain, number)]
            if name != row["residue_name"]:
                raise ValueError("prediction_contact_residue_identity_mismatch")
            chain, number, insertion = row["source_chain"], row["source_number"], row["source_insertion_code"].strip()
        key = f"{chain}:{name}:{number}:{insertion}"
        if key not in contacts or distance < contacts[key]["minimum_heavy_atom_distance_angstrom"]:
            contacts[key] = {"residue_id": key, "minimum_heavy_atom_distance_angstrom": distance,
                             "nearest_receptor_atom": line[12:16].strip()}
    return {"definition": "protein_ligand_heavy_atom_proximity", "cutoff_angstrom": cutoff,
            "contacts": contacts, "receptor_sha256": hashlib.sha256(Path(receptor).read_bytes()).hexdigest()}


def compare_methods(poses, methods, receptor, rmsd_threshold=2.0, contact_threshold=0.5):
    prepared = []
    for pose in poses:
        try:
            if validation_blockers(pose):
                continue
            mol = Chem.MolFromMolBlock(pose.sdf_content, removeHs=True)
            fingerprint = residue_contacts(pose.sdf_content, resolve_pose_receptor(pose, receptor))
            prepared.append((pose, chemical_identity(mol), fingerprint))
        except (OSError, ValueError, TypeError):
            continue
    comparison = {"schema_version": "1.0", "frame": "whole_complex_protein_CA_alignment",
                  "rmsd_threshold_angstrom": rmsd_threshold, "contact_jaccard_threshold": contact_threshold,
                  "thresholds_are_calibrated": False, "counts_are_independent_replicates": False,
                  "pairs": [], "models": [], "status": "completed"}
    for method in methods.get("records", []):
        for model in method.get("candidates", []):
            method_name = method.get("method", methods.get("method", "boltz2"))
            row = {"method": method_name, "model": model["model"], "chemical_state_smiles": method["chemical_state_smiles"],
                   "candidate_id": joint_candidate_id(dict(method, method=method_name), model),
                   "artifact_directory": method["artifact_directory"], "agreeing_classical_candidates": [],
                   "status": "unknown"}
            try:
                sdf = Path(model["sdf_path"]).read_text()
                pred = SimpleNamespace(sdf_content=sdf, pdbqt_content="", interaction_summary={
                    "physical_validation": model["physical_validation"]})
                context_report = model.get("context_validation")
                blockers = validation_blockers(pred) + context_validation_blockers(
                    context_report, required=bool((context_report or {}).get("contexts")))
                blockers = list(dict.fromkeys(blockers))
                if blockers:
                    row.update(status="physically_ineligible", blockers=blockers)
                else:
                    identity = chemical_identity(Chem.MolFromMolBlock(sdf, removeHs=True))
                    alignment = model["alignment"]
                    fingerprint = residue_contacts(sdf, model["receptor_path"], residue_map=(
                        None if alignment.get('output_residue_identity') == 'source' else alignment['residue_map']))
                    matches = []
                    for pose, chemical, contact in prepared:
                        if identity != chemical:
                            continue
                        metric = receptor_frame_rmsd_sdf(pose.sdf_content, sdf, require_same_identity=True)
                        if metric is None:
                            continue
                        first, second = set(contact["contacts"]), set(fingerprint["contacts"])
                        union = first | second
                        jaccard = len(first & second) / len(union) if union else None
                        agrees = metric.rmsd <= rmsd_threshold and jaccard is not None and jaccard >= contact_threshold
                        candidate = pose.interaction_summary["research_candidate_id"]
                        comparison["pairs"].append({"method": method_name, "model": model["model"], "artifact_directory": method["artifact_directory"],
                            "classical_candidate_id": candidate, "rmsd_angstrom": metric.rmsd,
                            "atom_mapping_method": metric.mapping_method, "contact_jaccard": jaccard,
                            "classical_only_contacts": sorted(first-second), "prediction_only_contacts": sorted(second-first),
                            "shared_contacts": sorted(first & second), "spatial_and_contact_agreement": agrees})
                        matches.append(candidate)
                        if agrees:
                            row["agreeing_classical_candidates"].append(candidate)
                    row["status"] = ("agreement" if row["agreeing_classical_candidates"] else
                                     "distinct_valid_hypothesis" if matches else "same_state_comparison_unavailable")
                    row["fingerprint"] = fingerprint
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row.update(status="unknown", error=str(exc))
            comparison["models"].append(row)
    if methods.get("status") != "completed" or any(m["status"] in {"unknown", "same_state_comparison_unavailable"} for m in comparison["models"]):
        comparison["status"] = "incomplete"
    return comparison
