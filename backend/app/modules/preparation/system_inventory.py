"""Shared input-system inventory: one decision about every non-water entity.

The structural path used to classify components by a residue-name list
(``METAL_ION_NAMES``), so FE2 and the SF4 iron-sulfur cluster were silently listed
as removable while the classical preparation refused the same entities as
unsupported metal cofactors.  Both paths must consume ONE inventory that reads the
actual atoms: element composition decides ion / cluster / organic entity, a
conservative additive whitelist decides crystallization additives, and unknown
entities stay unresolved (not silently removable).

Entity classes:
  ion                 single-atom metal or halide
  metal_cluster       multi-atom entity whose heavy atoms are >=50% metals (SF4, FES, 3NI...)
  metallo_organic     multi-atom entity containing metal plus organic atoms (heme-type)
  polymer_modification known covalent polymer modification (PTR, MSE, CSD...)
  organic_entity      multi-atom organic entity with no functional evidence yet
  additive            well-established crystallization/buffer component
"""
from __future__ import annotations

from collections import Counter

from Bio.PDB import PDBParser

RULE_VERSION = "system-inventory-v1"

METAL_ELEMENTS = {"MG", "CA", "SR", "BA", "MN", "FE", "CO", "NI", "CU", "ZN",
                  "CD", "HG", "LI", "NA", "K", "RB", "CS", "AL", "GA", "MO",
                  "W", "V", "CR", "RU", "PD", "PT", "AU", "AG", "PB", "SN",
                  "TI", "Y", "LA", "GD", "SM", "EU", "HO", "LU", "TB", "IN"}
HALIDE_ELEMENTS = {"F", "CL", "BR", "I"}
NONWATER_SKIP = {"HOH", "WAT", "DOD"}
# Conservative crystallization/buffer whitelist.  A CCD outside this set is NOT
# declared removable just because it is organic: it becomes an unresolved entity.
ADDITIVE_CCDS = {"EDO", "GOL", "SO4", "PO4", "MPD", "DMS", "PG4", "PGE", "PEG",
                 "FMT", "ACT", "TRS", "EPE", "MES", "ACES", "BES", "MOPS",
                 "BME", "MRD", "IPA", "ETH", "ACN", "MOH", "NO3", "TMA",
                 "PE5", "P6G", "1PE", "2PE", "N8E", "N9E", "P33", "P4G"}
# Covalent polymer modifications (superset of the adapter's lossless table).
POLYMER_MODIFICATION_CCDS = {"PTR", "SEP", "TPO", "MLY", "KCX", "CSO", "PCA",
                             "CSD", "CSX", "OCS", "CME", "MSE", "ALY", "M3L",
                             "LLP", "HYP", "FME", "CGU", "CSS", "SEP", "TPO",
                             "NEP", "HIC", "ASX", "GLX", "MVA", "ABA", "DAL",
                             "DLE", "DNE", "DPR", "DVA"}


def _element(atom):
    return str(atom.element or atom.id or "").strip().upper()


def classify_component(residue_name, atoms):
    """Classify one HETATM entity from its own atoms; never from an outcome."""
    heavy = [a for a in atoms if _element(a) not in ("", "H")]
    elements = Counter(_element(a) for a in heavy)
    name = str(residue_name).strip().upper()
    evidence = {"ccd": name, "rule_version": RULE_VERSION,
                "elements": dict(sorted(elements.items())),
                "heavy_atom_count": len(heavy)}
    if name in NONWATER_SKIP:
        evidence["entity_class"] = "water"
        return "water", evidence
    if name in POLYMER_MODIFICATION_CCDS:
        evidence["entity_class"] = "polymer_modification"
        evidence["representation"] = "covalent_polymer_modification_not_free_ligand"
        return "polymer_modification", evidence
    if len(heavy) == 1:
        element = next(iter(elements))
        if element in METAL_ELEMENTS or element in HALIDE_ELEMENTS:
            evidence["entity_class"] = "ion"
            return "ion", evidence
        evidence["entity_class"] = "unknown_single_atom"
        return "unknown_single_atom", evidence
    metal_count = sum(count for element, count in elements.items() if element in METAL_ELEMENTS)
    if metal_count and metal_count * 2 >= len(heavy):
        evidence["entity_class"] = "metal_cluster"
        evidence["cluster_note"] = "coordination_graph_validation_separate_from_organic_covalent"
        return "metal_cluster", evidence
    if metal_count:
        evidence["entity_class"] = "metallo_organic"
        return "metallo_organic", evidence
    if name in ADDITIVE_CCDS:
        evidence["entity_class"] = "additive"
        evidence["basis"] = "established_crystallization_or_buffer_component"
        return "additive", evidence
    evidence["entity_class"] = "organic_entity"
    evidence["basis"] = "no_functional_evidence_recorded_yet"
    return "organic_entity", evidence


def inventory_rows(receptor_pdb):
    """One inventory row per non-water HETATM entity of the INPUT receptor."""
    structure = PDBParser(QUIET=True).get_structure("system_inventory", str(receptor_pdb))
    if len(structure) != 1:
        raise ValueError("system_inventory_requires_single_receptor_model")
    rows = []
    for residue in structure.get_residues():
        if residue.id[0] in (" ", "W"):
            continue
        entity_class, evidence = classify_component(residue.resname, list(residue.get_atoms()))
        rows.append({"chain": residue.parent.id, "number": residue.id[1],
                     "insertion_code": residue.id[2], "residue_name": residue.resname.strip(),
                     "entity_class": entity_class, "evidence": evidence})
    return rows


ESSENTIAL_CLASSES = {"ion", "metal_cluster", "metallo_organic", "organic_entity",
                     "unknown_single_atom", "polymer_modification"}


def split_by_policy(rows, *, policy="auto_safe", keep_heterogens=None):
    """Apply the heterogen policy to inventory rows (same contract as before).

    auto_safe: ions, clusters, organics, unresolved entities and polymer
    modifications are ESSENTIAL; only whitelisted additives are removable.  An
    explicitly kept name is essential in every policy; an unknown entity is never
    silently dropped.
    """
    kept = {str(x).strip().upper() for x in (keep_heterogens or [])}
    essential, removable = [], []
    for row in rows:
        entity_class = row.get("entity_class") or "organic_entity"
        name = str(row.get("residue_name", "")).strip().upper()
        policy_case = (policy or "auto_safe").strip().lower()
        if policy_case == "preserve_all" or name in kept:
            essential.append(row)
        elif policy_case == "remove_all":
            removable.append(row)
        elif policy_case == "selected":
            (essential if name in kept else removable).append(row)
        elif entity_class in ESSENTIAL_CLASSES:
            essential.append(row)
        elif entity_class == "additive":
            removable.append(row)
        else:
            # an unclassified entity is a boundary, never a silent removal
            essential.append(row)
    return essential, removable


def summarize(rows):
    from collections import Counter
    return dict(Counter(row.get("entity_class") for row in rows))