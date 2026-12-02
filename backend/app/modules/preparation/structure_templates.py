"""Audited protein-only structure templates for joint prediction.

Templates can provide the known receptor conformation to a sequence-based joint
predictor.  They must not carry the crystallographic ligand, water, ions or
cofactors into a docking benchmark.  This module therefore creates a new,
protein-only file for each explicit query/template chain mapping and records the
identity of both the raw and sanitized inputs.
"""
from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path

from Bio import Align
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1
import gemmi


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parse_date(value, field):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"invalid_{field}_iso_date") from None


def _structure(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return MMCIFParser(QUIET=True).get_structure("template", str(path))
    if suffix in {".pdb", ".ent"}:
        return PDBParser(QUIET=True).get_structure("template", str(path))
    raise ValueError("template_format_must_be_pdb_or_mmcif")


def _residue_key(chain_id, residue):
    insertion = residue.id[2].strip()
    return f"{chain_id}:{residue.id[1]}" + (f":{insertion}" if insertion else "")


# Modified polymer residues that can be represented LOSSLESSLY in a predicted
# sequence: the position keeps the canonical parent code and the CCD replaces the
# residue, so the modification chemistry (the Se of MSE, the phosphate of PTR)
# survives.  This is the ONE table: the template builder, the joint-prediction
# input builder and the routing profile all read it.  Separate hand-kept copies
# are how MSE ended up "noncanonical" in the template while the adapter already
# knew how to represent it.
POLYMER_MODIFICATION_PARENTS = {
    'PTR': ('Y', 'TYR'),   # phosphotyrosine -> Tyr + CCD PTR
    'SEP': ('S', 'SER'),
    'TPO': ('T', 'THR'),
    'MLY': ('K', 'LYS'),
    'KCX': ('K', 'LYS'),
    'CSO': ('C', 'CYS'),
    'PCA': ('E', 'GLU'),
    'CSD': ('C', 'CYS'),   # 3-sulfinoalanine (cysteine sulfinic acid) -> Cys + CCD CSD
    'CSX': ('C', 'CYS'),
    'OCS': ('C', 'CYS'),
    'CME': ('C', 'CYS'),
    'MSE': ('M', 'MET'),   # selenomethionine -> Met + CCD MSE (SE retained)
}


def polymer_sequence_code(resname):
    """One-letter code for a residue, or 'X' when it is not a lossless entry."""
    name = str(resname).strip().upper()
    if name in POLYMER_MODIFICATION_PARENTS:
        return POLYMER_MODIFICATION_PARENTS[name][0]
    return seq1(name)


def _write_sanitized_cif(source, target, chain_ids, altloc_choices):
    """Write a self-contained mmCIF with an explicit observed polymer sequence.

    Boltz 2.2.1 cannot reliably recover ``entity_poly_seq`` from coordinate-only
    PDB files.  Building that sequence explicitly also makes missing-residue
    policy visible: the template contains exactly the observed receptor residues.
    """
    structure = gemmi.read_structure(str(source))
    if len(structure) != 1:
        raise ValueError("template_requires_exactly_one_model")
    structure.setup_entities()
    model = structure[0]
    selected = set(chain_ids)
    for index in range(len(model) - 1, -1, -1):
        if model[index].name not in selected:
            del model[index]
    model.remove_ligands_and_waters()
    entity_subchains = {}
    for chain in model:
        polymer_residues = [residue for residue in chain if residue.entity_type == gemmi.EntityType.Polymer]
        entity = (structure.get_entity_of(model.get_subchain(polymer_residues[0].subchain))
                  if polymer_residues else None)
        for residue in polymer_residues:
            insertion = str(residue.seqid.icode).strip()
            key = f"{chain.name}:{residue.seqid.num}" + (f":{insertion}" if insertion else "")
            for atom_index in range(len(residue) - 1, -1, -1):
                atom = residue[atom_index]
                altloc = str(atom.altloc).replace("\x00", "").strip()
                if altloc and altloc != altloc_choices.get(key):
                    del residue[atom_index]
                elif altloc:
                    atom.altloc = "\x00"
            residue.subchain = chain.name
        if polymer_residues:
            entity.full_sequence = [residue.name for residue in polymer_residues]
            entity_subchains.setdefault(entity.name, []).append(chain.name)
    for entity in structure.entities:
        entity.subchains = entity_subchains.get(entity.name, [])
    structure.make_mmcif_document().write_file(str(target))


def _alignment_metrics(query, template):
    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "local"
    alignment = aligner.align(query, template)[0]
    aligned = 0
    matches = 0
    for (q0, q1), (t0, t1) in zip(*alignment.aligned):
        size = min(q1 - q0, t1 - t0)
        aligned += size
        matches += sum(query[q0 + i] == template[t0 + i] for i in range(size))
    return {
        "query_coverage": aligned / len(query),
        "aligned_identity": matches / aligned if aligned else 0.0,
        "aligned_residue_count": int(aligned),
        "identical_residue_count": int(matches),
    }


def prepare_boltz_templates(
    proteins,
    directory,
    specs,
    *,
    cutoff_date,
    minimum_query_coverage=0.70,
    minimum_aligned_identity=0.30,
):
    """Validate and sanitize explicit Boltz protein template mappings.

    ``query_chain`` names a source receptor chain and is translated to the
    corresponding prediction chain.  ``template_chain`` names the protein chain
    in the supplied PDB/mmCIF.  Release dates later than the predeclared cutoff
    fail closed.  Forced template restraints are deliberately unsupported.
    """
    if not isinstance(specs, list) or not specs or len(specs) > 8:
        raise ValueError("template_specs_require_one_to_eight_records")
    cutoff = _parse_date(cutoff_date, "template_cutoff")
    protein_by_source = {p["source_chain"]: p for p in proteins}
    permitted = {
        "path", "query_chain", "template_chain", "chain_map", "source_id", "release_date",
        "role", "provenance_url", "altloc_choices",
    }
    roles = {"provided_receptor_structure", "homology_template"}
    directory = Path(directory)
    payload, audit = [], []
    identities = set()
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict) or set(spec) - permitted:
            raise ValueError("unsupported_template_specification_fields")
        required = {"path", "source_id", "release_date", "role"}
        if not required <= set(spec):
            raise ValueError("template_specification_incomplete")
        source_id = spec["source_id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("template_source_id_required")
        if spec["role"] not in roles:
            raise ValueError("unsupported_template_role")
        released = _parse_date(spec["release_date"], "template_release")
        if released > cutoff:
            raise ValueError("template_released_after_predeclared_cutoff")
        has_single = "query_chain" in spec or "template_chain" in spec
        has_map = "chain_map" in spec
        if has_single == has_map:
            raise ValueError("provide_one_template_chain_mapping_form")
        if has_single:
            if not {"query_chain", "template_chain"} <= set(spec):
                raise ValueError("template_specification_incomplete")
            chain_map = {spec["query_chain"]: spec["template_chain"]}
        else:
            chain_map = spec["chain_map"]
            if (not isinstance(chain_map, dict) or not chain_map or len(chain_map) > 25
                    or len(set(chain_map.values())) != len(chain_map)):
                raise ValueError("template_chain_map_must_be_nonempty_one_to_one")
        if set(chain_map) - set(protein_by_source):
            raise ValueError("template_query_chain_not_in_receptor")
        identity = (tuple(sorted(chain_map.items())), str(Path(spec["path"]).resolve()))
        if identity in identities:
            raise ValueError("duplicate_template_mapping")
        identities.add(identity)

        source = Path(spec["path"]).resolve()
        if not source.is_file():
            raise ValueError("template_source_file_missing")
        structure = _structure(source)
        if len(structure) != 1:
            raise ValueError("template_requires_exactly_one_model")
        template_chains = list(chain_map.values())
        if any(chain_id not in structure[0] for chain_id in template_chains):
            raise ValueError("template_chain_missing")
        metrics_by_chain = {}
        selected_altlocs = []
        ambiguous_residue_keys = set()
        altloc_choices = spec.get("altloc_choices", {})
        if not isinstance(altloc_choices, dict) or any(
                not isinstance(key, str) or not isinstance(value, str) or len(value) != 1
                for key, value in altloc_choices.items()):
            raise ValueError("invalid_template_altloc_choices")
        residue_count = 0
        for query_chain, template_chain in chain_map.items():
            residues = [r for r in structure[0][template_chain] if r.id[0] == " "]
            if len(residues) < 3:
                raise ValueError("template_protein_chain_too_short")
            for residue in residues:
                for atom in residue.child_dict.values():
                    if atom.is_disordered() == 2:
                        key = _residue_key(template_chain, residue)
                        ambiguous_residue_keys.add(key)
                        selected = altloc_choices.get(key)
                        if selected not in atom.child_dict:
                            raise ValueError("template_altloc_requires_explicit_preparation")
                        child = atom.child_dict[selected]
                        selected_altlocs.append({
                            "template_chain": template_chain,
                            "residue_number": residue.id[1],
                            "insertion_code": residue.id[2],
                            "atom_name": atom.id,
                            "selected_altloc": child.get_altloc(),
                            "occupancy": child.get_occupancy(),
                        })
            codes = []
            for residue in residues:
                code = polymer_sequence_code(residue.resname)
                if code == "X" or "CA" not in residue:
                    raise ValueError("template_noncanonical_or_incomplete_sequence")
                codes.append(code)
            sequence = "".join(codes)
            metrics = _alignment_metrics(protein_by_source[query_chain]["sequence"], sequence)
            if metrics["query_coverage"] < minimum_query_coverage:
                raise ValueError("template_query_coverage_below_protocol_minimum")
            if metrics["aligned_identity"] < minimum_aligned_identity:
                raise ValueError("template_identity_below_protocol_minimum")
            metrics_by_chain[query_chain] = metrics
            residue_count += len(residues)

        # The generated mmCIF includes the observed polymer sequence explicitly;
        # a coordinate-only PDB triggers a Boltz 2.2.1 entity-sequence parser bug.
        if set(altloc_choices) != ambiguous_residue_keys:
            raise ValueError("template_altloc_choices_do_not_exactly_match_ambiguous_residues")
        target = directory / f"template_{index:02d}.cif"
        _write_sanitized_cif(source, target, template_chains, altloc_choices)
        sanitized = _structure(target)
        kept = list(sanitized.get_residues())
        if not kept or any(r.id[0] != " " for r in kept):
            raise ValueError("sanitized_template_contains_nonprotein_residue")
        omitted = [r for r in structure[0].get_residues() if r.id[0] != " "]
        prediction_chains = [protein_by_source[query]["prediction_chain"] for query in chain_map]
        payload_row = {
            "cif": str(target.resolve()),
            "force": False,
        }
        payload_row["chain_id"] = prediction_chains[0] if len(chain_map) == 1 else prediction_chains
        payload_row["template_id"] = template_chains[0] if len(chain_map) == 1 else template_chains
        payload.append(payload_row)
        all_protein_chains = [c.id for c in structure[0] if any(r.id[0] == " " for r in c)]
        audit.append({
            "source_id": source_id,
            "source_path": str(source),
            "source_sha256": _sha256(source),
            "sanitized_path": str(target.resolve()),
            "sanitized_sha256": _sha256(target),
            "chain_mapping": [{"query_source_chain": query,
                               "query_prediction_chain": protein_by_source[query]["prediction_chain"],
                               "template_chain": template}
                              for query, template in chain_map.items()],
            "release_date": released.isoformat(),
            "predeclared_cutoff_date": cutoff.isoformat(),
            "role": spec["role"],
            "provenance_url": spec.get("provenance_url"),
            "force": False,
            "protein_residue_count": residue_count,
            "excluded_protein_chains": sorted(set(all_protein_chains) - set(template_chains)),
            "selected_single_altloc_atoms": selected_altlocs,
            "ambiguous_altlocs_available_to_predictor": False,
            "omitted_nonprotein_residue_count": len(omitted),
            "omitted_nonprotein_residue_names": sorted({r.resname for r in omitted}),
            "ligand_coordinates_available_to_predictor": False,
            "water_coordinates_available_to_predictor": False,
            "heterogen_coordinates_available_to_predictor": False,
            "alignment_by_query_chain": metrics_by_chain,
        })
    return payload, audit
