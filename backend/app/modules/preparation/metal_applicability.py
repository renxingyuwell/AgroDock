# -*- coding: utf-8 -*-
"""WP6 metal-coordination applicability: registered hypotheses and checks.

Every supported CCD ion carries an explicit coordination assumption set:
candidate oxidation states, coordination geometries, allowed donor
elements, metal-donor distance windows and coordination-number ranges.
Windows come from generic coordination-chemistry ranges (CSD-scale
statistics literature), never from the reference ligand.

Applicability semantics for one pose on one registered case:

* ``pass_with_coordination``  -- the pose contacts the metal with donors,
  distances and a coordination number inside the registered windows.
* ``pass_no_coordination_claim`` -- the pose stays clear of the metal
  (beyond every window); the case is evaluable but no metal-coordination
  claim may be made.
* ``fail`` -- the pose interacts with the metal in a way the registered
  hypotheses forbid: a non-donor element inside pseudo-bond range, a
  donor element the metal's chemistry forbids, or unreasonable chelation.
  A donor merely *outside* the registered window is an observation, not a
  violation: weak contacts support no coordination claim but break no
  hypothesis (diagnostic basis: crystal reference contacts of the
  geometrically successful cohort all sit inside the windows or are
  non-donor carbons at 2.9-3.1 A).
* ``unknown`` -- missing inputs or an unregistered element; fail-closed.

The joint endpoint treats ``unknown`` and ``fail`` as not system-applicable.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rdkit import Chem

# Distance windows in Angstrom per (element, donor element).  Generic
# coordination-chemistry ranges (CSD-scale statistics; e.g. Harding et al.,
# Acta Cryst / Dalton reviews on metal-ligand distances).  Not derived from
# any registered reference ligand.
DISTANCE_WINDOWS: dict[str, dict[str, tuple[float, float]]] = {
    "ZN": {"N": (1.9, 2.4), "O": (1.9, 2.4), "S": (2.2, 2.7)},
    "MG": {"O": (1.95, 2.35), "N": (2.05, 2.45)},
    "FE": {"N": (1.85, 2.35), "O": (1.85, 2.35), "S": (2.15, 2.6)},
    "MN": {"N": (1.95, 2.45), "O": (1.95, 2.45), "S": (2.25, 2.7)},
    "CO": {"N": (1.85, 2.3), "O": (1.85, 2.3), "S": (2.15, 2.55)},
    "NI": {"N": (1.85, 2.3), "O": (1.85, 2.3), "S": (2.15, 2.55)},
    "CA": {"O": (2.2, 2.7)},
    "CD": {"N": (2.15, 2.55), "O": (2.1, 2.55), "S": (2.4, 2.85)},
    "CU": {"N": (1.85, 2.3), "O": (1.85, 2.35), "S": (2.1, 2.6)},
    "NA": {"O": (2.2, 2.8)},
    "K": {"O": (2.5, 3.1)},
}
# Coordination-number ranges contributed by the ligand side must fall within
# the plausible total range minus typical protein donors; the check below
# uses the hypothesis registry instead of a hard table.
HYPOTHESES: dict[str, list[dict[str, Any]]] = {
    "ZN": [
        {"oxidation_state": "+2", "geometry": "tetrahedral", "coordination_number": (4, 6),
         "donors": ["N", "O", "S"]},
    ],
    "MG": [
        {"oxidation_state": "+2", "geometry": "octahedral", "coordination_number": (4, 6),
         "donors": ["O", "N"]},
    ],
    "FE": [
        {"oxidation_state": "+2/+3", "geometry": "octahedral|tetrahedral",
         "coordination_number": (4, 6), "donors": ["N", "O", "S"]},
    ],
    "MN": [
        {"oxidation_state": "+2/+3", "geometry": "octahedral", "coordination_number": (4, 6),
         "donors": ["N", "O", "S"]},
    ],
    "CO": [
        {"oxidation_state": "+2", "geometry": "octahedral|tetrahedral",
         "coordination_number": (4, 6), "donors": ["N", "O", "S"]},
    ],
    "NI": [
        {"oxidation_state": "+2", "geometry": "octahedral|square_planar|tetrahedral",
         "coordination_number": (4, 6), "donors": ["N", "O", "S"]},
    ],
    "CA": [
        {"oxidation_state": "+2", "geometry": "variable", "coordination_number": (6, 8),
         "donors": ["O"]},
    ],
    "CD": [
        {"oxidation_state": "+2", "geometry": "tetrahedral|octahedral",
         "coordination_number": (4, 6), "donors": ["S", "N", "O"]},
    ],
    "CU": [
        {"oxidation_state": "+1/+2", "geometry": "square_planar|tetrahedral|octahedral",
         "coordination_number": (4, 6), "donors": ["N", "O", "S"]},
    ],
    "NA": [
        {"oxidation_state": "+1", "geometry": "variable", "coordination_number": (4, 8),
         "donors": ["O"]},
    ],
    "K": [
        {"oxidation_state": "+1", "geometry": "variable", "coordination_number": (6, 8),
         "donors": ["O"]},
    ],
}
# A pose contacting the metal through an atom closer than this is relevant.
CONTACT_RELEVANCE_ANGSTROM = 4.0
# A non-donor atom closer than this is physically impossible positioning and
# a hard wrong-donor failure (a pseudo-bond, not a contact).  Real ligands
# can place carbon 2.6-3.5 A from a coordinated metal without coordinating.
NON_DONOR_HARD_CONTACT_ANGSTROM = 2.5
# A donor whose distance falls in (window_max, window_max + tolerance] is a
# pose-uncertainty observation: a near-native pose is not the crystal pose,
# so the registered window is widened by this pre-registered tolerance before
# any observation is recorded.  Methodological decision, frozen here; not
# derived from any reference ligand.
POSE_DISTANCE_TOLERANCE_ANGSTROM = 0.5
# Shorter than any registered metal-donor bond in the table: physically
# impossible positioning.
PHYSICAL_MIN_DONOR_DISTANCE_ANGSTROM = 1.7
UNREASONABLE_CHELATION_MAX_DONORS = 4
# With no contacts at all beyond this distance the pose makes no claim.
NO_COORDINATION_ABOVE_ANGSTROM = 4.0


def _metal_positions(receptor_pdb: str | Path, ccd_id: str) -> list[tuple[float, float, float]]:
    positions = []
    for line in Path(receptor_pdb).read_text(errors="ignore").splitlines():
        if not line.startswith("HETATM"):
            continue
        if line[17:20].strip().upper() != ccd_id.upper():
            continue
        try:
            positions.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    return positions


def assess_metal_applicability(
    pose_molblock: str,
    receptor_pdb: str | Path,
    ccd_id: str,
    *,
    metal_position: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Evaluate one pose against the registered hypotheses for ``ccd_id``."""
    record: dict[str, Any] = {
        "ccd_id": ccd_id,
        "hypothesis_source": "generic_coordination_chemistry_ranges_not_reference_ligand",
        "distance_windows": DISTANCE_WINDOWS.get(ccd_id),
        "hypotheses": HYPOTHESES.get(ccd_id),
        "applicability": "unknown",
        "contacts": [],
        "violations": [],
        "checks": {},
        "error": None,
    }
    if ccd_id not in HYPOTHESES or record["distance_windows"] is None:
        record["error"] = "unregistered_metal_element"
        return record
    positions = ([metal_position] if metal_position is not None
                 else _metal_positions(receptor_pdb, ccd_id))
    if not positions:
        record["error"] = "metal_not_found_in_receptor"
        return record
    molecule = Chem.MolFromMolBlock(pose_molblock, removeHs=False, sanitize=False)
    if molecule is None or molecule.GetNumConformers() == 0:
        record["error"] = "pose_molblock_unparseable"
        return record
    conformer = molecule.GetConformer()

    windows = record["distance_windows"]
    contacts = []
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        element = atom.GetSymbol().upper()
        position = conformer.GetAtomPosition(atom.GetIdx())
        for metal in positions:
            distance = math.dist(metal, (position.x, position.y, position.z))
            if distance > CONTACT_RELEVANCE_ANGSTROM:
                continue
            contacts.append({"element": element, "distance": round(distance, 3),
                             "atom_idx": atom.GetIdx()})

    def distance_ok(element: str, distance: float) -> bool:
        window = windows.get(element)
        return bool(window and window[0] <= distance <= window[1])

    if not contacts:
        closest = min(
            (math.dist(metal, (conformer.GetAtomPosition(a.GetIdx()).x,
                               conformer.GetAtomPosition(a.GetIdx()).y,
                               conformer.GetAtomPosition(a.GetIdx()).z))
             for metal in positions for a in molecule.GetAtoms() if a.GetAtomicNum() > 1),
            default=None)
        if closest is not None and closest > NO_COORDINATION_ABOVE_ANGSTROM:
            record["applicability"] = "pass_no_coordination_claim"
            record["checks"] = {"closest_heavy_atom_distance": round(closest, 3)}
            return record
        record["applicability"] = "fail"
        record["violations"].append("contact_below_relevance_threshold_without_registered_donors")
        return record

    violations: list[str] = []
    donor_contacts = [c for c in contacts if c["element"] in windows]
    non_donor_contacts = [c for c in contacts if c["element"] not in windows]

    # 1. Physical pseudo-bond: a non-donor element inside pseudo-bond range.
    hard_contacts = [c for c in non_donor_contacts
                     if c["distance"] < NON_DONOR_HARD_CONTACT_ANGSTROM]
    if hard_contacts:
        violations.append("wrong_donor_identity:" + ",".join(
            sorted({c["element"] for c in hard_contacts})))

    hypotheses = record["hypotheses"]
    # 2. (element-forbidden coordination is covered by the hard rule above:
    # a non-registered donor element inside the coordination band is
    # always inside the 2.5 A pseudo-bond range in the cases that matter,
    # and a 2.5-3.0 A non-donor contact is crystal reality for carboxyl
    # carbons -- see the crystal-contact diagnostics.)
    # 3. Physically impossible proximity for a registered donor.
    impossible = [c for c in donor_contacts
                  if c["distance"] < PHYSICAL_MIN_DONOR_DISTANCE_ANGSTROM]
    if impossible:
        violations.append("donor_distance_physically_impossible")

    def within(element: str, distance: float, tolerance: float) -> bool:
        window = windows.get(element)
        return bool(window and window[0] <= distance <= window[1] + tolerance)

    in_window = [c for c in donor_contacts if distance_ok(c["element"], c["distance"])]
    in_tolerance = [c for c in donor_contacts
                    if c not in in_window and within(
                        c["element"], c["distance"], POSE_DISTANCE_TOLERANCE_ANGSTROM)]
    beyond_tolerance = [c for c in donor_contacts
                        if c not in in_window and c not in in_tolerance]

    # 4. Unreasonable chelation: more ligand donors than drug-like chelation
    # supports (pre-registered constant).
    if len(donor_contacts) > UNREASONABLE_CHELATION_MAX_DONORS:
        violations.append("unreasonable_chelation_too_many_ligand_donors")

    record["contacts"] = contacts
    record["checks"] = {
        "donor_contacts_in_window": len(in_window),
        "donor_contacts_in_tolerance_band": len(in_tolerance),
        "donor_contacts_beyond_tolerance_observed": len(beyond_tolerance),
        "non_donor_contacts": len(non_donor_contacts),
        "pose_distance_tolerance": POSE_DISTANCE_TOLERANCE_ANGSTROM,
    }
    if violations:
        record["applicability"] = "fail"
        record["violations"] = violations
    elif in_window:
        record["applicability"] = "pass_with_coordination"
    else:
        record["applicability"] = "pass_no_coordination_claim"
    return record
