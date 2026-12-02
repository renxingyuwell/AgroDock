"""Explicit source-to-prediction mapping for retained non-water CCD entities."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from Bio.PDB import PDBParser


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_boltz_context_entities(receptor, proteins, ligand_chain, specs, ccd_directory,
                                   graph_python=None):
    if not isinstance(specs, list) or not specs or len(specs) > 16:
        raise ValueError("context_entity_specs_require_one_to_sixteen_records")
    permitted = {"ccd", "source_chain", "residue_number", "insertion_code", "source_id", "role",
                 "functional_role", "requires_fixed_position", "role_evidence"}
    roles = {"cofactor", "metal", "ion", "prosthetic_group"}
    structure = PDBParser(QUIET=True).get_structure("context", str(receptor))
    if len(structure) != 1:
        raise ValueError("context_entities_require_one_receptor_model")
    used_source = set()
    protein_prediction_ids = {p["prediction_chain"] for p in proteins}
    protein_source_ids = {p["source_chain"] for p in proteins}
    # Protein labels are restored to source IDs after alignment; reserve both
    # namespaces so a predicted context chain cannot collide at serialization.
    available_ids = [x for x in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                     if x not in protein_prediction_ids | protein_source_ids | {ligand_chain}]
    if len(available_ids) < len(specs):
        raise ValueError("insufficient_prediction_chain_ids_for_context_entities")
    payload, audit = [], []
    for prediction_chain, spec in zip(available_ids, specs):
        if not isinstance(spec, dict) or set(spec) - permitted:
            raise ValueError("unsupported_context_entity_fields")
        required = {"ccd", "source_chain", "residue_number", "source_id", "role"}
        if not required <= set(spec) or spec["role"] not in roles:
            raise ValueError("context_entity_specification_incomplete")
        ccd = str(spec["ccd"]).upper()
        if not re.fullmatch(r"[A-Z0-9]{1,5}", ccd):
            raise ValueError("invalid_context_ccd_identifier")
        insertion = str(spec.get("insertion_code", " ") or " ")
        if len(insertion) != 1:
            raise ValueError("invalid_context_insertion_code")
        key = (str(spec["source_chain"]), int(spec["residue_number"]), insertion, ccd)
        if key in used_source:
            raise ValueError("duplicate_context_source_residue")
        used_source.add(key)
        chain = structure[0][key[0]] if key[0] in structure[0] else None
        matches = [] if chain is None else [r for r in chain
            if r.id[1] == key[1] and r.id[2] == key[2] and r.resname == ccd and r.id[0] != " "]
        if len(matches) != 1:
            raise ValueError("context_source_residue_identity_mismatch")
        resource = Path(ccd_directory) / f"{ccd}.pkl"
        if not resource.is_file():
            raise ValueError("context_ccd_resource_unavailable")
        # a verified portable chemical graph is REQUIRED for cofactor identity:
        # without it the validator could only report 'unknown' for this entity
        from app.modules.preparation.ccd_graph import (ensure_ccd_graph, graph_path_for,
                                                        load_ccd_graph)
        if graph_python:
            graph_path, _generated = ensure_ccd_graph(resource, graph_python)
        else:
            graph_path = graph_path_for(resource)
            graph, why = load_ccd_graph(resource)
            if graph is None:
                raise ValueError(f"ccd_graph_unavailable:{why}")
        residue = matches[0]
        elements = sorted(atom.element.strip().upper() for atom in residue.get_atoms())
        payload.append({"ligand": {"id": prediction_chain, "ccd": ccd}})
        functional_role = str(spec.get("functional_role") or "")
        if functional_role and functional_role not in {
                "coordination_metal", "position_constrained_ion",
                "salt_or_halide_ion", "cofactor_or_prosthetic", "metal_cluster",
                "metallo_organic", "evidence_pending"}:
            raise ValueError("invalid_context_functional_role")
        fixed = bool(spec.get("requires_fixed_position"))
        if fixed and functional_role == "salt_or_halide_ion" and not spec.get("role_evidence"):
            # a free salt must never be silently pinned without a stated source
            raise ValueError("fixed_position_requires_role_evidence")
        audit.append({
            "source_id": str(spec["source_id"]), "role": spec["role"], "ccd": ccd,
            "source_chain": key[0], "source_residue_number": key[1],
            "source_insertion_code": key[2], "prediction_chain": prediction_chain,
            "source_atom_count": len(elements), "source_elements": elements,
            "functional_role": functional_role or "unclassified",
            "requires_fixed_position": fixed,
            "role_evidence": spec.get("role_evidence"),
            "ccd_resource_path": str(resource.resolve()), "ccd_resource_sha256": _sha(resource),
            "ccd_graph_path": str(graph_path), "ccd_graph_sha256": _sha(graph_path),
            "source_coordinates_used_for_inference": False,
            "identity_policy": "exact_source_residue_and_pinned_Boltz_CCD_resource",
        })
    return payload, audit
