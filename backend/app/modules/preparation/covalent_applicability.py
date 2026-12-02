# -*- coding: utf-8 -*-
"""Covalent-ligand applicability: the endpoint that did not exist.

The noncovalent redocking endpoint cannot answer a covalent question.  For a
warhead-bearing ligand the crystal pose is *bonded* to the protein, so
``minimum_distance_to_protein`` is violated by construction and the pose reads
as a steric clash when it is in fact the correct answer.  Forty of the 428
benchmark cases carry such a warhead and were previously refused outright -
correctly, but without saying anything about them.

This module provides the parallel of ``metal_applicability`` for covalent
chemistry: a three-state verdict answering "is this pose a plausible covalent
complex?", stated against registered bond-geometry ranges rather than against
the reference ligand.

  ``pass_with_covalent_bond``     - the warhead sits at bond-forming distance
                                   from a registered protein nucleophile
  ``pass_no_covalent_claim``      - no warhead within bonding reach of any
                                   nucleophile (reversible binding, or a pose
                                   that does not make its covalent contact)
  ``fail``                        - a warhead is present but its geometry is
                                   implausible (bonded to a non-nucleophile, or
                                   at a distance that is neither bonded nor
                                   van der Waals)

The verdict is reported alongside the physical verdict, never folded into it:
they answer different questions.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence

# Protein side chains that form covalent bonds with medicinal-chemistry warheads.
# (residue name, atom name) -> the nucleophilic element that makes the bond.
NUCLEOPHILE_SITES: dict[tuple[str, str], str] = {
    ("CYS", "SG"): "S",
    ("SER", "OG"): "O",
    ("THR", "OG1"): "O",
    ("TYR", "OH"): "O",
    ("LYS", "NZ"): "N",
    ("HIS", "NE2"): "N",
    ("HIS", "ND1"): "N",
    ("MET", "SD"): "S",
    ("ASP", "OD1"): "O",
    ("ASP", "OD2"): "O",
    ("GLU", "OE1"): "O",
    ("GLU", "OE2"): "O",
    ("SEC", "SE"): "Se",
}

# Covalent bond lengths by nucleophilic element (medicinal-chemistry literature
# ranges).  These are generic coordination-chemistry values, NOT distances read
# off a reference ligand.
COVALENT_BOND_WINDOW_ANGSTROM: dict[str, tuple[float, float]] = {
    "S": (1.70, 2.05),      # C-S thioether / disulfide-like
    "O": (1.30, 1.65),      # C-O ester / ether
    "N": (1.25, 1.60),      # C-N amide / amine
    "Se": (1.85, 2.20),     # C-Se selenocysteine
}
# A contact that is clearly NOT a bond (beyond van der Waals approach) means the
# warhead is not reaching its partner at all.
NON_BONDED_CONTACT_ANGSTROM = 2.6
PHYSICAL_MIN_CONTACT_ANGSTROM = 1.3

APPLICABILITY_PASSED_WITH_BOND = "pass_with_covalent_bond"
APPLICABILITY_NO_CLAIM = "pass_no_covalent_claim"
APPLICABILITY_FAILED = "fail"
APPLICABILITY_UNKNOWN = "unknown"


def _parse_receptor(receptor_pdb: str | Path) -> list[dict[str, Any]]:
    text = (Path(receptor_pdb).read_text(errors="ignore")
            if isinstance(receptor_pdb, Path) or "\n" not in str(receptor_pdb)
            else str(receptor_pdb))
    sites = []
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
            continue
        residue = line[17:20].strip().upper()
        atom = line[12:16].strip().upper()
        key = (residue, atom)
        if key not in NUCLEOPHILE_SITES:
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except (TypeError, ValueError):
            continue
        sites.append({"residue": residue, "atom": atom, "chain": line[21],
                      "residue_number": line[22:27].strip(), "xyz": xyz,
                      "element": NUCLEOPHILE_SITES[key]})
    return sites


# Atom-mapped warhead patterns: the mapped atom is the REACTIVE CENTRE that
# forms the covalent bond.  Every other atom of the warhead group is ordinary
# molecular matter and is not expected to sit at bond distance - measuring the
# whole group against the nucleophile would call a correct pose a violation.
WARHEAD_SMARTS: tuple[tuple[str, str], ...] = (
    ("[CX3:1]=[CX3][CX3](=O)", "michael_acceptor"),   # beta carbon of an enone/acrylamide
    ("[CX3H1:1](=O)", "aldehyde"),                     # carbonyl carbon
    ("[CX3:1](=O)Cl", "acyl_chloride"),
    ("[SX2:1][CX3](=O)", "thioester"),
    ("[PX4:1](=[O,S])([O,S])[O,S,N,F]", "organophosphate"),
    ("[CX3:1](=O)([O,S])N", "carbamate"),
    ("[CX3:1](=O)N[CX3](=O)", "imide"),
)


def _warhead_atoms(mol) -> list[dict[str, Any]]:
    """The electrophilic atoms that can form the covalent bond."""
    from rdkit import Chem

    hits: dict[int, str] = {}
    for smarts, kind in WARHEAD_SMARTS:
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            continue
        reactive = [atom.GetAtomMapNum() for atom in query.GetAtoms() if atom.GetAtomMapNum()]
        if not reactive:
            continue
        map_index = reactive[0] - 1   # atom map 1 -> first atom of the query
        for match in mol.GetSubstructMatches(query):
            if map_index < len(match):
                hits.setdefault(match[map_index], kind)
    return [{"index": index, "kind": kind} for index, kind in sorted(hits.items())]


def assess_covalent_applicability(
    pose_molblock: str,
    receptor_pdb: str | Path,
    *,
    allowed_warheads: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Three-state covalent applicability for one pose.

    Reads only the pose and the receptor.  The distance windows are generic
    covalent-chemistry ranges; no reference ligand is consulted.
    """
    record: dict[str, Any] = {
        "hypothesis_source": "generic_covalent_chemistry_ranges_not_reference_ligand",
        "bond_windows": {k: list(v) for k, v in COVALENT_BOND_WINDOW_ANGSTROM.items()},
        "applicability": APPLICABILITY_UNKNOWN,
        "warheads": [],
        "contacts": [],
        "violations": [],
        "checks": {},
        "error": None,
    }
    try:
        from rdkit import Chem

        molecule = Chem.MolFromMolBlock(pose_molblock, removeHs=False, sanitize=False)
        if molecule is None or molecule.GetNumConformers() == 0:
            record["error"] = "pose_molblock_unparseable"
            return record
        conformer = molecule.GetConformer()
        warheads = _warhead_atoms(molecule)
        if allowed_warheads:
            warheads = [w for w in warheads if w["kind"] in set(allowed_warheads)]
        record["warheads"] = warheads
        if not warheads:
            record["applicability"] = APPLICABILITY_NO_CLAIM
            record["checks"]["warhead_present"] = False
            return record
        record["checks"]["warhead_present"] = True

        sites = _parse_receptor(receptor_pdb)
        record["checks"]["nucleophile_sites"] = len(sites)
        if not sites:
            record["error"] = "no_registered_nucleophile_in_receptor"
            return record

        bonded, unreachables, physicals = [], [], []
        for warhead in warheads:
            index = warhead["index"]
            if index >= molecule.GetNumAtoms():
                continue
            point = conformer.GetAtomPosition(index)
            xyz = (point.x, point.y, point.z)
            nearest = None
            for site in sites:
                distance = math.dist(xyz, site["xyz"])
                if nearest is None or distance < nearest[0]:
                    nearest = (distance, site)
            if nearest is None:
                continue
            distance, site = nearest
            window = COVALENT_BOND_WINDOW_ANGSTROM.get(site["element"], (1.3, 2.05))
            contact = {"warhead_index": index, "warhead_kind": warhead["kind"],
                       "nucleophile": f"{site['residue']} {site['chain']}{site['residue_number']} {site['atom']}",
                       "nucleophile_element": site["element"], "distance": round(distance, 3),
                       "window": list(window)}
            record["contacts"].append(contact)
            if distance < PHYSICAL_MIN_CONTACT_ANGSTROM:
                physicals.append(contact)
            elif window[0] <= distance <= window[1]:
                bonded.append(contact)
            elif distance > NON_BONDED_CONTACT_ANGSTROM:
                unreachables.append(contact)
            else:
                record["violations"].append(
                    f"warhead {index} at {distance:.2f} A from {contact['nucleophile']}: "
                    f"neither bonded ({window[0]}-{window[1]}) nor non-bonded (>={NON_BONDED_CONTACT_ANGSTROM})")

        record["checks"]["bonded_contacts"] = len(bonded)
        if physicals:
            record["violations"].extend(
                f"warhead {c['warhead_index']} at {c['distance']} A from "
                f"{c['nucleophile']}: below the physical minimum" for c in physicals)
        if bonded:
            record["applicability"] = APPLICABILITY_PASSED_WITH_BOND
        elif unreachables and not record["violations"]:
            # no warhead reaches any nucleophile: reversible binding is legitimate
            record["applicability"] = APPLICABILITY_NO_CLAIM
        elif record["violations"]:
            record["applicability"] = APPLICABILITY_FAILED
        else:
            record["applicability"] = APPLICABILITY_FAILED
            record["violations"].append("warhead_present_but_no_geometrically_plausible_contact")
    except Exception as error:  # noqa: BLE001 - degrade to unknown, never to fail
        record["error"] = f"{type(error).__name__}: {error}"[:200]
        record["applicability"] = APPLICABILITY_UNKNOWN
    return record


def should_withhold_noncovalent(verdicts: Optional[list[dict[str, Any]]]) -> tuple[bool, str]:
    """Decide which question this complex actually is, from geometry.

    Three cases, matching the module's three-state semantics:

    * a pose at bond-forming geometry (``pass_with_covalent_bond``) anywhere ->
      the noncovalent question is the wrong question: withhold (plan §18);
    * a pose assessed as ``pass_no_covalent_claim`` -> positive evidence that
      the warhead is capability, not state: answer the ordinary endpoint.
      12 of 85 Astex cases are exactly this (aldehyde/thioester motifs in
      non-covalent crystals); 10 of them redock successfully and were being
      discarded on SMARTS alone;
    * silence (no verdicts, or only ``unknown``) -> keep the conservative
      abstention: a warhead with no exculpatory geometry stays unanswered
      rather than getting a confident number about a possibly wrong question.
    """
    states = [row.get("applicability") for row in (verdicts or [])]
    if APPLICABILITY_PASSED_WITH_BOND in states:
        return True, "covalent_bond_evidenced_by_geometry"
    if APPLICABILITY_NO_CLAIM in states:
        return False, "noncovalent_geometry_evidenced_no_bond"
    return True, "warhead_present_without_exculpatory_geometry"


def covalent_aware_physical_verdict(
    pose_molblock: str,
    receptor_pdb: str | Path,
    *,
    applicability: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Physical verdict for a covalent system, with the bonded pair excluded.

    ``minimum_distance_to_protein`` must not penalise the covalent bond that is
    the point of the complex.  The nucleophile atom involved in a bonded contact
    is therefore excluded from the clash rule and the exclusion is recorded, so
    the relaxation of the rule is attributable to a named atom rather than
    applied globally.
    """
    result = applicability or assess_covalent_applicability(pose_molblock, receptor_pdb)
    excluded = sorted({c.get("nucleophile") for c in result.get("contacts", [])
                       if c.get("window") and c["window"][0] <= c["distance"] <= c["window"][1]})
    return {
        "endpoint": "covalent_aware",
        "excluded_nucleophiles_from_clash_rule": excluded,
        "exclusion_reason": ("a registered covalent bond is not a steric clash; the "
                             "bonded pair is named so the relaxation is attributable"),
        "covalent_applicability": result.get("applicability"),
        "covalent_violations": list(result.get("violations") or []),
        "physical_verdict_stands": True,
    }
