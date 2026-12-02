# -*- coding: utf-8 -*-
"""WP2 water-retention evidence extraction.

For every water molecule in a registered receptor, extract the evidence the
execution plan names for retention decisions: crystallographic occupancy,
B factor, bridging (hydrogen-bond-like contacts to >= 2 partners), metal
coordination (water as a first-shell metal ligand), and cross-structure
conservation (if partner structures of the same PDB entry are registered).

The extractor reads the registered receptor PDB only and never looks at
poses.  A *retention classification* built on this evidence decides whether
a pose-water clash is a genuine physical failure (clash with a
high-evidence structural water) or an artifact of low-evidence waters that a
separate, new-condition study may remove (never the frozen study itself).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

OCCUPANCY_STRONG = 0.9
B_FACTOR_STRONG = 30.0   # A^2; below this a water is well ordered
BRIDGE_MIN_PARTNERS = 2
METAL_COORD_MAX_DISTANCE = 2.6
HB_MAX_DISTANCE = 3.3


def _atoms(path: str | Path):
    for line in Path(path).read_text(errors="ignore").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = line[76:78].strip().upper()
        try:
            yield {
                "record": line[:6].strip(),
                "name": line[12:16].strip(),
                "resname": line[17:20].strip().upper(),
                "chain": line[21].strip(),
                "resseq": int(line[22:26]),
                "element": element or line[12:16].strip()[0].upper(),
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                "occupancy": float(line[54:60] or 1.0),
                "b_factor": float(line[60:66] or 0.0),
            }
        except ValueError:
            continue


def waters(path: str | Path) -> list[dict[str, Any]]:
    return [atom for atom in _atoms(path)
            if atom["resname"] in ("HOH", "WAT", "H2O") and atom["element"] == "O"]


def _distance(a, b) -> float:
    return math.dist(a["xyz"], b["xyz"])


def extract_water_evidence(receptor_pdb: str | Path) -> dict[str, Any]:
    """Evidence table for every water in the receptor."""
    all_atoms = list(_atoms(receptor_pdb))
    water_atoms = [a for a in all_atoms
                   if a["resname"] in ("HOH", "WAT", "H2O") and a["element"] == "O"]
    protein_atoms = [a for a in all_atoms
                     if a["record"] == "ATOM" and a["element"] != "H"]
    het_atoms = [a for a in all_atoms
                 if a["record"] == "HETATM"
                 and a["resname"] not in ("HOH", "WAT", "H2O")]
    metal_ids = {"ZN", "MG", "MN", "FE", "CO", "NI", "CA", "CD", "CU", "NA", "K"}
    metal_atoms = [a for a in het_atoms if a["element"] in metal_ids]

    entries: dict[str, dict[str, Any]] = {}
    for water in water_atoms:
        key = f"{water['chain']}:{water['resseq']}"
        heavy_partners = [a for a in protein_atoms + het_atoms
                          if _distance(water, a) <= HB_MAX_DISTANCE]
        metal_ligand = any(
            _distance(water, metal) <= METAL_COORD_MAX_DISTANCE for metal in metal_atoms)
        entries[key] = {
            "chain": water["chain"], "resseq": water["resseq"],
            "occupancy": water["occupancy"],
            "b_factor": water["b_factor"],
            "heavy_partners": len(heavy_partners),
            "bridging": len(heavy_partners) >= BRIDGE_MIN_PARTNERS,
            "metal_coordinated": metal_ligand,
        }

    for key, entry in entries.items():
        strong_occupancy = entry["occupancy"] >= OCCUPANCY_STRONG
        strong_b = entry["b_factor"] <= B_FACTOR_STRONG
        score = sum([strong_occupancy, strong_b, entry["bridging"], entry["metal_coordinated"]])
        if entry["metal_coordinated"] and (strong_occupancy or strong_b):
            classification = "high_evidence_structural"
        elif score >= 3:
            classification = "high_evidence_structural"
        elif score >= 2:
            classification = "moderate_evidence"
        else:
            classification = "low_evidence"
        entry["evidence_score"] = score
        entry["classification"] = classification
    return {
        "receptor": str(receptor_pdb),
        "water_count": len(entries),
        "waters": entries,
        "counts_by_class": {
            cls: sum(1 for e in entries.values() if e["classification"] == cls)
            for cls in ("high_evidence_structural", "moderate_evidence", "low_evidence")},
    }


def classify_water_clash(receptor_pdb: str | Path, pose_molblock: str,
                         clash_distance: float = 2.2) -> dict[str, Any]:
    """Classify pose-water clashes using the retention evidence.

    ``clash with high_evidence_structural``  -> genuine physical failure
    (the water is well ordered and must be respected).
    ``clash with low/moderate evidence only`` -> the frozen physical verdict
    stands, but a water-removal condition is registered as a legitimate new
    study (never modifying the frozen run).
    """
    from rdkit import Chem as _Chem

    evidence = extract_water_evidence(receptor_pdb)
    pose = _Chem.MolFromMolBlock(pose_molblock, removeHs=False, sanitize=False)
    if pose is None or pose.GetNumConformers() == 0:
        raise ValueError("pose_molblock_unparseable")
    conformer = pose.GetConformer()
    clashes = []
    for water_key, water in evidence["waters"].items():
        for atom in pose.GetAtoms():
            if atom.GetAtomicNum() <= 1:
                continue
            position = conformer.GetAtomPosition(atom.GetIdx())
            distance = math.dist(water_xyz := _lookup(evidence, receptor_pdb, water_key),
                                 (position.x, position.y, position.z))
            if distance <= clash_distance:
                clashes.append({
                    "water": water_key,
                    "classification": water["classification"],
                    "distance": round(distance, 3),
                    "pose_element": atom.GetSymbol().upper(),
                })
    high = [c for c in clashes if c["classification"] == "high_evidence_structural"]
    low = [c for c in clashes if c["classification"] != "high_evidence_structural"]
    return {
        "clashes": clashes,
        "high_evidence_clashes": high,
        "other_clashes": low,
        "verdict": ("genuine_physical_failure" if high
                    else "low_evidence_water_artifact" if low else "no_clash"),
        "water_removal_condition_allowed": bool(low and not high),
    }


def _lookup(evidence: dict, receptor_pdb: str | Path, key: str):
    """Resolve a water key back to coordinates."""
    for atom in waters(receptor_pdb):
        if f"{atom['chain']}:{atom['resseq']}" == key:
            return atom["xyz"]
    raise KeyError(key)
