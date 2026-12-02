# -*- coding: utf-8 -*-
"""System profiling: know the case before choosing the method.

No docking method wins everywhere.  The measured evidence behind this module:

  * classical tools are near-perfect on internal geometry by construction
    (rigid fragments + torsions cannot distort a bond) and place at 0.52-0.58;
  * learned tools place better on some strata (DiffDock reaches 0.718 RMSD on
    Astex) but draw unphysical molecules (physical pass 0.24-0.55) and degrade
    outside their training distribution (0.370 on the PoseBusters Benchmark);
  * failure causes are case-specific: 30 of 56 measured near-miss failures were
    water contacts in the receptor model, 12 were protein contacts, and only 6
    were the ligand's own geometry.

So the way to get the best result out of the existing method zoo is to
characterise the instance first and route accordingly.  This module produces
that characterisation.  It reads only the inputs - receptor, ligand and the
binding-site box - and never the reference outcome.

Every axis here has a downstream consequence in ``recommend_route``: if an axis
does not change what the system should do, it does not belong in the profile.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

METAL_ELEMENTS = {
    "ZN", "FE", "MG", "MN", "CA", "CU", "CO", "NI", "CD", "HG", "NA", "K",
    "AL", "BA", "SR", "CS", "YB", "GD", "SM", "EU", "TB", "HO", "ER", "LU", "FE2",
}
WATER_RESIDUES = {"HOH", "DOD", "WAT"}
UNKNOWN_ATOM_RESIDUES = {"UNX", "UNK", "UNL"}
STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
# Electrophilic patterns that make a ligand a covalent binder rather than a
# reversible one.  A noncovalent redocking endpoint does not apply to these.
COVALENT_WARHEAD_SMARTS = (
    "[CX3](=O)[CX3]=[CX3]",        # acrylamide / enone / Michael acceptor
    "[CX3H1](=O)",                  # aldehyde
    "[OX2r3]1[CX4r3][CX4r3]1",      # epoxide: a three-membered ring that CONTAINS O.
                                    # The old pattern "[#6]1[#6][#6]1" matched any
                                    # carbocycle, so cyclopropane (C1CC1) was reported
                                    # as a covalent ligand.
    "[CX3](=O)Cl",                  # acyl chloride
    "[SX2][CX3](=O)",               # thioester
    "[NX3][CX3]=[CX2]",             # vinyl amide / enamines
)
METAL_BINDING_SMARTS = (
    "[SX2H]", "[SX1-]",             # thiolate / thiol
    "[OX1][CX3]=[OX1]",             # carboxylate
    "[OX1][PX4]",                   # phosphate
    "[NX3][OX1]",                   # hydroxamate / oxime
    "[OX2H]c1ccccc1[OX2H]",         # catechol (chelating); a bare alcohol is NOT
)

PROFILE_SCHEMA_VERSION = "1.0"


def _element_of(line: str) -> str:
    if len(line) >= 78 and line[76:78].strip():
        return line[76:78].strip().upper()
    return "".join(c for c in line[12:16] if c.isalpha()).upper()[:2]


def _receptor_axes(receptor_pdb: str | Path, box: Optional[dict]) -> dict[str, Any]:
    text = (Path(receptor_pdb).read_text(errors="ignore")
            if isinstance(receptor_pdb, Path) or "\n" not in str(receptor_pdb)
            else str(receptor_pdb))
    metals: set[str] = set()
    modified: set[str] = set()
    unknown_atoms = 0
    heterogens: set[str] = set()
    water_total = 0
    water_in_box = 0
    atom_count = 0
    chains: set[str] = set()
    centre = None
    if box:
        centre = (box.get("center_x"), box.get("center_y"), box.get("center_z"))
        half = (box.get("size_x", 0) / 2, box.get("size_y", 0) / 2, box.get("size_z", 0) / 2)

    def in_box(xyz) -> bool:
        if centre is None or centre[0] is None:
            return True
        return all(abs(xyz[i] - centre[i]) <= half[i] for i in range(3))

    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
            continue
        atom_count += 1
        chains.add(line[21])
        residue = line[17:20].strip().upper()
        element = _element_of(line)
        if residue in UNKNOWN_ATOM_RESIDUES or element == "X":
            unknown_atoms += 1
            continue
        if residue in WATER_RESIDUES:
            water_total += 1
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except (TypeError, ValueError):
                continue
            if in_box(xyz):
                water_in_box += 1
            continue
        if line.startswith("HETATM"):
            if element in METAL_ELEMENTS:
                metals.add(element)
            else:
                heterogens.add(residue)
        elif residue not in STANDARD_RESIDUES:
            modified.add(residue)
    return {
        "receptor_atom_count": atom_count,
        "receptor_chain_count": len(chains),
        "metal_elements": sorted(metals),
        "metal_present": bool(metals),
        "modified_residues": sorted(modified),
        "modified_residue_present": bool(modified),
        "unknown_atom_count": unknown_atoms,
        "unknown_atoms_need_cleanup": unknown_atoms > 0,
        "cofactor_heterogens": sorted(heterogens),
        "cofactor_present": bool(heterogens),
        "water_count_total": water_total,
        "water_count_near_site": water_in_box,
        "water_dense_site": water_in_box >= 15,
    }


def _ligand_axes(smiles: Optional[str], molblock: Optional[str] = None) -> dict[str, Any]:
    from rdkit import Chem

    mol = None
    if molblock:
        mol = Chem.MolFromMolBlock(molblock, sanitize=False)
    if mol is None and smiles:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ligand_readable": False}
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
    except Exception:  # noqa: BLE001 - profile what is readable
        pass

    def matches(patterns: Iterable[str]) -> list[str]:
        hits = []
        for smarts in patterns:
            try:
                query = Chem.MolFromSmarts(smarts)
                if query is not None and mol.HasSubstructMatch(query):
                    hits.append(smarts)
            except Exception:  # noqa: BLE001
                continue
        return hits

    rings = [len(ring) for ring in mol.GetRingInfo().AtomRings()] if mol.GetRingInfo() else []
    rotatable = 0
    try:
        from rdkit.Chem import Descriptors
        rotatable = int(Descriptors.NumRotatableBonds(mol))
    except Exception:  # noqa: BLE001
        pass
    warheads = matches(COVALENT_WARHEAD_SMARTS)
    metal_groups = matches(METAL_BINDING_SMARTS)
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    return {
        "ligand_readable": True,
        "ligand_heavy_atoms": sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1),
        "ligand_rotatable_bonds": rotatable,
        "ligand_ring_count": len(rings),
        "ligand_largest_ring": max(rings, default=0),
        "ligand_is_macrocycle": max(rings, default=0) >= 8,
        "ligand_formal_charge": charge,
        "ligand_is_charged": charge != 0,
        # a reactive group is a POSSIBILITY, not an established covalent bond: the
        # scope decision needs an explicit condition or structural link evidence
        "reactive_group_smarts": warheads,
        "reactive_group_possible": bool(warheads),
        "covalent_binding_declared": None,
        "metal_binding_smarts": metal_groups,
        "ligand_can_coordinate_metal": bool(metal_groups),
    }


def _site_axes(box: Optional[dict], box_source: Optional[str]) -> dict[str, Any]:
    """How much the binding site is already known.

    The information level is a first-class axis because success rates must not
    be compared across levels: a crystal-derived box hands the answer's location
    to the method, and a blind run does not.
    """
    if box is None:
        return {"site_known": False, "site_information_level": "blind"}
    volume = 0.0
    try:
        volume = float(box["size_x"]) * float(box["size_y"]) * float(box["size_z"])
    except (KeyError, TypeError, ValueError):
        volume = 0.0
    source = (box_source or "manual").lower()
    level = ("reference_derived" if source in ("reference_ligand", "key_residues")
             else "predicted" if source in ("p2rank", "fpocket", "deepsite", "pocketeer")
             else "user_supplied" if source == "manual" else "unknown")
    return {
        "site_known": True,
        "site_box_source": source,
        "site_information_level": level,
        "site_box_volume": round(volume, 1),
        "site_box_large": volume > 25000.0,
    }


def profile_system(
    receptor_pdb: str | Path,
    *,
    ligand_smiles: Optional[str] = None,
    ligand_molblock: Optional[str] = None,
    box: Optional[dict] = None,
    box_source: Optional[str] = None,
) -> dict[str, Any]:
    """Characterise one receptor-ligand instance.  Reads inputs only."""
    profile: dict[str, Any] = {"profile_schema_version": PROFILE_SCHEMA_VERSION}
    profile.update(_receptor_axes(receptor_pdb, box))
    profile.update(_ligand_axes(ligand_smiles, ligand_molblock))
    profile.update(_site_axes(box, box_source))
    profile["route"] = recommend_route(profile)
    return profile


def recommend_route(profile: dict[str, Any]) -> dict[str, Any]:
    """Turn a characterisation into concrete method and condition choices.

    The rules are ordered by how much they constrain the answer: an out-of-scope
    system class is refused outright, then a geometry that forces one engine,
    then the conditions that the measured failure modes call for.
    """
    blockers: list[str] = []
    conditions: dict[str, Any] = {}
    engines: list[str] = []                      # no engine is enabled by default
    expected: list[str] = []
    system_class = "noncovalent_small_molecule"

    # 1. scope gates - refuse rather than mis-handle
    # only a DECLARED covalent condition takes the ligand out of noncovalent scope;
    # a reactive group alone is recorded (reactive_group_possible) and reported
    if profile.get("covalent_binding_declared") is True:
        system_class = "covalent_ligand"
        blockers.append("covalent_ligand_out_of_noncovalent_scope")
        expected.append("covalent_endpoint_required")
    elif profile.get("reactive_group_possible"):
        expected.append("reactive_group_reported_not_assumed_bound")
    if profile.get("ligand_is_macrocycle"):
        system_class = "macrocycle" if system_class == "noncovalent_small_molecule" else system_class
        engines.insert(0, "vina_glue_atoms")
        expected.append("macrocycle_glue_atom_sampling_required")
    if profile.get("metal_present") or profile.get("ligand_can_coordinate_metal"):
        expected.append("metal_track_applicability_required")
        if system_class == "noncovalent_small_molecule":
            system_class = "metal_coordination_possible"

    # 2. receptor conditions the measured failure modes call for
    if profile.get("unknown_atoms_need_cleanup"):
        conditions["receptor_cleanup"] = "remove_UNX_UNK_UNL_placeholder_atoms"
    if profile.get("modified_residue_present"):
        # modified chemistry is preserved (PTR/CSD stay what they are); nothing is
        # rewritten to the standard parent
        conditions["modification_policy"] = "preserve_modified_residue_chemistry"
        expected.append("modified_residue_preserved")
    if profile.get("water_dense_site"):
        conditions["water_policy"] = "classify_then_conditionally_remove"
        expected.append("water_evidence_condition")

    # 3. search budget by ligand difficulty
    rotors = int(profile.get("ligand_rotatable_bonds") or 0)
    if rotors >= 10 or profile.get("ligand_is_macrocycle"):
        conditions["exhaustiveness_floor"] = 48
        expected.append("deep_conformational_search")
    elif rotors >= 5:
        conditions["exhaustiveness_floor"] = 32
    else:
        conditions["exhaustiveness_floor"] = 24

    # 4. which sources add value for this instance
    if profile.get("site_known"):
        engines.insert(0, "gnina")               # known pocket: exhaustive classical search
        if profile.get("site_information_level") != "reference_derived":
            # a predicted or user-supplied box is uncertain: keep a blind source
            # in the pool so a misplaced box cannot silently decide the answer
            expected.append("blind_source_retained_for_uncertain_site")
    else:
        expected.append("blind_only_site_unknown")

    # 5. flexibility signals that no rigid-receptor run can settle
    if profile.get("site_box_large") or rotors >= 8:
        expected.append("consider_flexible_receptor_methods")
    if profile.get("modified_residue_present") and profile.get("metal_present"):
        expected.append("complex_chemistry_verify_preparation_by_hand")

    return {
        "system_class": system_class,
        "engines": engines,
        "conditions": conditions,
        "blockers": blockers,
        "expected_difficulties": sorted(set(expected)),
        "site_information_level": profile.get("site_information_level"),
    }


def summarise_routes(profiles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How the population splits across routes - report per stratum, never pooled.

    Pooling across strata is exactly how a hard subgroup disappears into an
    average, which the project's own rules forbid.
    """
    counts: dict[str, int] = {}
    classes: dict[str, int] = {}
    expected: dict[str, int] = {}
    for profile in profiles:
        route = profile.get("route") or {}
        classes[route.get("system_class", "unknown")] = (
            classes.get(route.get("system_class", "unknown"), 0) + 1)
        key = ",".join(route.get("engines") or []) or "none"
        counts[key] = counts.get(key, 0) + 1
        for flag in route.get("expected_difficulties") or []:
            expected[flag] = expected.get(flag, 0) + 1
    return {
        "cases": len(profiles),
        "system_classes": classes,
        "engine_sets": counts,
        "expected_difficulties": expected,
        "reporting_rule": ("results must be reported per system_class and per site_information_level; "
                           "a pooled number is not a permitted accuracy claim"),
    }


# Side chains that are allowed to move.  Backbone is never flexible: a flexible
# backbone is a different method (loop modelling), not a docking refinement.
FLEXIBLE_RESIDUE_NAMES = {
    "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "SER", "THR", "TRP", "TYR", "VAL",
}
FLEXIBILITY_CONTACT_ANGSTROM = 6.0
DEFAULT_MAX_FLEXIBLE_RESIDUES = 6



METAL_SHELL_ANGSTROM = 3.0


def _metal_ion_positions(text: str) -> list:
    """Coordinates of metal ions in the receptor."""
    sites = []
    for line in text.splitlines():
        if not line.startswith("HETATM") or len(line) < 54:
            continue
        if _element_of(line) not in METAL_ELEMENTS:
            continue
        try:
            sites.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except (TypeError, ValueError):
            continue
    return sites
def select_flexible_residues(
    receptor_pdb: str | Path,
    box: Optional[dict] = None,
    *,
    ligand_molblock: Optional[str] = None,
    contact: float = FLEXIBILITY_CONTACT_ANGSTROM,
    max_residues: int = DEFAULT_MAX_FLEXIBLE_RESIDUES,
    exclude_residues: Sequence[str] = (),
) -> dict[str, Any]:
    """Side chains to treat as flexible, chosen by contact with the binding site.

    Selection is evidence-based: a residue is a candidate only if one of its side
    chain atoms sits within ``contact`` of the box (or of the reference ligand
    when no box is given).  Residues coordinating a metal are excluded - moving
    them would break a coordination geometry that must hold.

    This is the input ``FlexPDBQTGenerator`` needs; without it the prepared
    receptor is rigid and every induced-fit case is answered with the wrong
    receptor model.
    """
    text = (Path(receptor_pdb).read_text(errors="ignore")
            if isinstance(receptor_pdb, Path) or "\n" not in str(receptor_pdb)
            else str(receptor_pdb))
    excluded = {str(r).strip().upper() for r in (exclude_residues or [])}
    metal_sites = _metal_ion_positions(text)

    site_points: list = []
    half = None
    if box and all(box.get(k) is not None for k in
                   ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")):
        half = (box["size_x"] / 2, box["size_y"] / 2, box["size_z"] / 2)
    if half is None and ligand_molblock:
        try:
            from rdkit import Chem
            import numpy as np

            molecule = Chem.MolFromMolBlock(ligand_molblock, sanitize=False)
            if molecule is not None and molecule.GetNumConformers():
                conformer = molecule.GetConformer()
                site_points = [(conformer.GetAtomPosition(i).x,
                                conformer.GetAtomPosition(i).y,
                                conformer.GetAtomPosition(i).z)
                               for i in range(molecule.GetNumAtoms())]
        except Exception:  # noqa: BLE001 - fall through to "no site"
            site_points = []

    def near_site(xyz) -> bool:
        if half is not None:
            centre = (box["center_x"], box["center_y"], box["center_z"])
            return all(abs(xyz[i] - centre[i]) <= half[i] + contact for i in range(3))
        return any(math.dist(xyz, point) <= contact for point in site_points)

    candidates: dict[tuple, dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM") or len(line) < 27:
            continue
        residue = line[17:20].strip().upper()
        if residue not in FLEXIBLE_RESIDUE_NAMES:
            continue
        atom = line[12:16].strip().upper()
        key = (line[21], line[22:27].strip(), residue)
        if key in excluded:
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except (TypeError, ValueError):
            continue
        entry = candidates.setdefault(key, {"chain": key[0], "resid": key[1],
                                            "resname": key[2], "near_site": False,
                                            "has_metal_contact": False,
                                            "key": f"{key[0]}:{key[1]}"})
        if near_site(xyz):
            entry["near_site"] = True
        # A residue whose side chain sits at coordination distance of a metal ion
        # holds a coordination geometry that must not be relaxed away.  The
        # residue's own atoms are C/N/O/S and never a metal, so the test is a
        # distance to the receptor's metal sites.
        if any(math.dist(xyz, site) <= METAL_SHELL_ANGSTROM for site in metal_sites):
            entry["has_metal_contact"] = True

    eligible = [entry for entry in candidates.values()
                if entry["near_site"] and not entry["has_metal_contact"]
                and entry["key"] not in excluded
                and f"{entry['chain']}{entry['resid']}" not in excluded]
    eligible.sort(key=lambda e: (e["chain"], int(e["resid"]) if e["resid"].lstrip("-").isdigit() else 0))
    chosen = eligible[:max_residues]
    return {
        "available": True,
        "candidates_near_site": len(eligible),
        "chosen": chosen,
        "chosen_count": len(chosen),
        "max_residues": max_residues,
        "contact_angstrom": contact,
        "excluded_metal_coordinating": [e for e in candidates.values() if e["has_metal_contact"]],
        "rule": ("side chains within contact of the site and not coordinating a metal; "
                 "backbone is never flexible - that would be loop modelling, not docking"),
    }
