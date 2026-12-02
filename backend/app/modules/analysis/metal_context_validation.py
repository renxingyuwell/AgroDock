"""Protein-frame structural validation for explicitly predicted context entities.

The previous implementation treated every ``role=metal|ion`` entity with the same
coordination-shell rule.  That is correct for a transition metal (Ni, Zn) and wrong
for a halide or an alkali salt ion: Br- and Cl- do not form an N/O/S donor shell, so
requiring one rejects chemically fine predictions.  On 7OLT that is exactly what
happened - 10/10 Ni checks passed while Cl failed 10/10 for "not reproducing the
experimental position".

The validator now classifies each entity by its CCD chemistry and input evidence and
applies the rule that belongs to that class.  Classification never grants a pass on
its own: identity, count, placement and (for real metals) the donor shell are still
checked, and an entity whose class cannot be established stays ``unknown``.
"""
from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path

from Bio.PDB import PDBParser

RULE_VERSION = "context-typing-v3"

DONOR_ELEMENTS = {"N", "O", "S"}
#: metals that form a coordination shell and must keep their donor geometry
COORDINATION_METALS = {"MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG"}
#: single-atom cations/anions that behave as salt or halogen-bonding ions
SALT_CATIONS = {"LI", "NA", "K", "RB", "CS"}
HALIDE_ANIONS = {"F", "CL", "BR", "IOD", "I"}


def classify_context_entity(context, donor_evidence=None):
    """Return (class, evidence) for one context entity.

    Only the entity's own CCD record, the input receptor's local chemistry and the
    input declaration are used; the ligand, a reference structure and any outcome
    are not consulted.

    ``donor_evidence`` (protein N/O/S atoms within the coordination radius of the
    entity in the *input* receptor) separates an alkali ion that occupies a real
    protein site from one that is merely a crystallization salt.  Without that
    evidence an alkali/halide keeps the exchangeable classification; with at least
    one protein donor it is position-constrained instead.  Transition metals are
    never demoted to exchangeable salts: their donor shell is the functional test.
    """
    ccd = str(context.get("ccd") or "").upper()
    elements = [str(e).upper() for e in (context.get("source_elements") or [])]
    count = context.get("source_atom_count")
    evidence = {"ccd": ccd, "elements": elements, "source_atom_count": count,
                "declared_fixed_position": bool(context.get("requires_fixed_position"))}
    if donor_evidence is not None:
        evidence["source_protein_donor_shell"] = donor_evidence
    if count is None:
        count = 1 if len(elements) == 1 else (len(elements) or None)
        evidence["source_atom_count"] = count
    if count == 1 and len(elements) == 1:
        element = elements[0]
        if element in COORDINATION_METALS:
            return "coordination_metal", evidence
        if element in SALT_CATIONS or element in HALIDE_ANIONS or ccd in (SALT_CATIONS | HALIDE_ANIONS):
            donors = (donor_evidence or {}).get("donor_count")
            if element in SALT_CATIONS and donors:
                evidence["functional_role_evidence"] = "alkali_ion_with_protein_donor_shell"
                return "position_constrained_ion", evidence
            evidence["functional_role_evidence"] = (
                "no_protein_donor_shell_within_radius" if donor_evidence is not None
                else "no_source_structure_evidence")
            return "salt_or_halide_ion", evidence
    if count and count > 1:
        metal_names = COORDINATION_METALS | SALT_CATIONS
        metal_count = sum(1 for e in elements if e in metal_names)
        if metal_count and metal_count * 2 >= count:
            evidence["entity_class"] = "metal_cluster"
            evidence["cluster_note"] = "coordination_graph_validation_separate_from_organic_covalent"
            return "metal_cluster", evidence
        return "cofactor_or_prosthetic", evidence
    evidence["reason"] = "ccd_chemistry_not_established"
    return "unknown", evidence


def source_donor_evidence(source_structure, context, *, radius=3.2):
    """Protein donor shell of one single-atom entity in the INPUT receptor.

    This reads only the user-provided receptor; it never looks at the ligand or a
    reference complex.  A missing source residue returns ``None`` so the caller
    keeps the entity unresolved instead of inventing a role.
    """
    number = context.get("source_residue_number", context.get("residue_number"))
    if number is None:
        return None
    residue = _residue(source_structure, context["source_chain"], number,
                       context.get("source_insertion_code", " "), context["ccd"])
    atom = _single_heavy_atom(residue)
    if atom is None:
        return None
    donors = _donors(source_structure, atom, radius)
    return {"donor_count": len(donors),
            "donor_radius_angstrom": radius,
            "donors": [{"identity": list(key), "distance_angstrom": distance}
                       for key, distance in sorted(donors.items())],
            "nearest_protein_heavy_atom_distance_angstrom":
                _nearest_protein_distance(source_structure, atom)}


def context_validation_blockers(report, *, required=False):
    """Translate structural context evidence into fail-closed selection blockers."""
    if not report:
        return ["context_validation_missing"] if required else []
    blockers = []
    if report.get("schema_version") != "2.0":
        blockers.append("context_validation_schema_unknown")
    if report.get("rule_version") != RULE_VERSION:
        blockers.append("context_validation_rule_version_unknown")
    status = report.get("status", "unknown")
    if status != "pass":
        blockers.append("context_validation:" + str(status))
    return blockers


def _residue(structure, chain_id, number, insertion, name):
    if chain_id not in structure[0]:
        return None
    rows = [r for r in structure[0][chain_id]
            if r.id[1] == number and r.id[2] == insertion and r.resname == name]
    return rows[0] if len(rows) == 1 else None


def _predicted_context_residues(structure, chain_id):
    if chain_id not in structure[0]:
        return []
    return [r for r in structure[0][chain_id] if r.id[0] != " " or r.resname not in ("HOH", "WAT")]


def _heavy_atoms(residue):
    return [a for a in residue.get_atoms() if a.element.strip().upper() != "H"] if residue else []


def _single_heavy_atom(residue):
    atoms = _heavy_atoms(residue)
    return atoms[0] if len(atoms) == 1 else None


def _donors(structure, metal, radius):
    rows = {}
    for residue in structure[0].get_residues():
        if residue.id[0] != " ":
            continue
        for atom in residue.get_atoms():
            if atom.element.strip().upper() not in DONOR_ELEMENTS:
                continue
            distance = float(atom - metal)
            if distance <= radius:
                key = (residue.parent.id, residue.id[1], residue.id[2].strip(), residue.resname, atom.id)
                rows[key] = distance
    return rows


def _nearest_protein_distance(structure, point):
    best = None
    for residue in structure[0].get_residues():
        if residue.id[0] != " ":
            continue
        for atom in residue.get_atoms():
            if atom.element.strip().upper() == "H":
                continue
            distance = float(atom - point)
            best = distance if best is None or distance < best else best
    return best


class _Point:
    """Distance-carrying centroid stand-in for a multi-atom entity."""
    __slots__ = ("coord",)

    def __init__(self, coord):
        self.coord = list(coord)

    def __sub__(self, other):
        return sum((a - b) ** 2 for a, b in zip(self.coord, other.coord)) ** 0.5


def _centroid(atoms):
    if not atoms:
        return None
    return _Point([sum(atom.coord[i] for atom in atoms) / len(atoms) for i in range(3)])


def _match_one_to_one(source_rows, predicted_rows):
    """Greedy nearest matching inside an equivalent group (same CCD/element).

    Crystal ions are labelled arbitrarily along the chain, so comparing "the second
    Na of the source" with "the second Na of the prediction" invents displacements.
    Matching is done on geometry only, never on the ligand or any answer.
    """
    remaining = list(predicted_rows)
    pairs = []
    for source in source_rows:
        if not remaining:
            pairs.append((source, None))
            continue
        best = min(remaining, key=lambda p: float(source["atom"] - p["atom"]))
        remaining.remove(best)
        pairs.append((source, best))
    return pairs


def _metal_row(context, source, predicted, *, donor_radius, maximum_metal_displacement,
               minimum_donor_retention, minimum_predicted_donor_precision,
               maximum_donor_count_difference, maximum_common_donor_mae):
    source_atom, predicted_atom = source["atom"], predicted["atom"]
    row = {"source_id": context["source_id"], "ccd": context["ccd"],
           "prediction_chain": context["prediction_chain"], "entity_class": "coordination_metal"}
    if predicted_atom is None or source_atom.element != predicted_atom.element:
        row.update(status="fail", reason="single_metal_identity_or_coverage_mismatch")
        return row
    displacement = float(source_atom - predicted_atom)
    source_donors = _donors(source["structure"], source_atom, donor_radius)
    predicted_donors = _donors(predicted["structure"], predicted_atom, donor_radius)
    common = set(source_donors) & set(predicted_donors)
    retention = len(common) / len(source_donors) if source_donors else None
    precision = len(common) / len(predicted_donors) if predicted_donors else (
        1.0 if not source_donors else 0.0)
    count_difference = abs(len(predicted_donors) - len(source_donors))
    mae = (sum(abs(source_donors[key] - predicted_donors[key]) for key in common) / len(common)
           if common else None)
    if not source_donors:
        if displacement <= maximum_metal_displacement and not predicted_donors:
            status, reason = "pass", "registered_metal_position_reproduced;source_protein_donor_shell_not_applicable"
        elif displacement <= maximum_metal_displacement:
            status, reason = "fail", "unexpected_predicted_protein_donors;source_protein_donor_shell_not_applicable"
        else:
            status, reason = "fail", "registered_metal_position_not_reproduced;source_protein_donor_shell_not_applicable"
    else:
        passed = (displacement <= maximum_metal_displacement and retention >= minimum_donor_retention
                  and precision >= minimum_predicted_donor_precision
                  and count_difference <= maximum_donor_count_difference
                  and mae is not None and mae <= maximum_common_donor_mae)
        status, reason = ("pass", None) if passed else ("fail", "registered_metal_context_geometry_not_reproduced")
    row.update({
        "status": status, "reason": reason,
        "metal_displacement_angstrom": displacement,
        "source_donor_count": len(source_donors), "predicted_donor_count": len(predicted_donors),
        "common_donor_count": len(common), "source_donor_retention": retention,
        "predicted_donor_precision": precision,
        "donor_count_absolute_difference": count_difference,
        "common_donor_distance_mae_angstrom": mae,
        "source_donors": [{"identity": list(key), "distance_angstrom": source_donors[key]}
                          for key in sorted(source_donors)],
        "predicted_donors": [{"identity": list(key), "distance_angstrom": predicted_donors[key]}
                             for key in sorted(predicted_donors)],
        "registered_thresholds": {"donor_radius_angstrom": donor_radius,
            "maximum_metal_displacement_angstrom": maximum_metal_displacement,
            "minimum_source_donor_retention": minimum_donor_retention,
            "minimum_predicted_donor_precision": minimum_predicted_donor_precision,
            "maximum_donor_count_absolute_difference": maximum_donor_count_difference,
            "maximum_common_donor_distance_mae_angstrom": maximum_common_donor_mae},
        "maximum_claim": "structural_context_reproduction_not_oxidation_state_or_force_field_parameter_validation",
    })
    return row


def _salt_or_halide_row(context, source, predicted, *, maximum_free_displacement,
                        maximum_fixed_displacement, minimum_protein_distance,
                        maximum_solvent_distance=12.0):
    """Identity/count/placement for a halide or alkali salt ion.

    These ions do not form an N/O/S donor shell, so the donor test is not applied.
    A declared fixed position is enforced (2 A).  Without that declaration the crystal
    position is NOT required - a salt ion may legitimately sit elsewhere in the same
    system - so the check is: present, right element, no protein overlap, and still
    inside the solvated system rather than floating away.  The displacement is
    reported as information, not as a failure condition.
    """
    source_atom, predicted_atom = source["atom"], predicted["atom"]
    row = {"source_id": context["source_id"], "ccd": context["ccd"],
           "prediction_chain": context["prediction_chain"], "entity_class": "salt_or_halide_ion"}
    if predicted_atom is None:
        row.update(status="fail", reason="salt_ion_missing_from_prediction")
        return row
    if source_atom.element != predicted_atom.element:
        row.update(status="fail", reason="salt_ion_element_mismatch",
                   source_element=source_atom.element, predicted_element=predicted_atom.element)
        return row
    displacement = float(source_atom - predicted_atom)
    nearest = _nearest_protein_distance(predicted["structure"], predicted_atom)
    fixed = bool(context.get("requires_fixed_position"))
    limit = maximum_fixed_displacement if fixed else maximum_free_displacement
    if nearest is not None and nearest < minimum_protein_distance:
        status, reason = "fail", "salt_ion_overlaps_protein"
    elif fixed and displacement > maximum_fixed_displacement:
        status, reason = "fail", "salt_ion_declared_position_not_reproduced"
    elif nearest is None or nearest > maximum_solvent_distance:
        status, reason = "fail", "salt_ion_outside_solvated_system"
    else:
        status, reason = "pass", None
    row.update({"status": status, "reason": reason, "displacement_angstrom": displacement,
                "nearest_protein_atom_distance_angstrom": nearest,
                "position_policy": "declared_fixed" if fixed else "free_placement",
                "position_reproduction_required": fixed,
                "maximum_solvent_distance_angstrom": maximum_solvent_distance,
                "rule": "identity/count/placement only; no coordination-shell requirement",
                "maximum_claim": "salt_or_halide_presence_and_placement_not_functional_validation"})
    return row


_COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "CL": 1.02, "BR": 1.20, "I": 1.39, "SE": 1.20,
    "MG": 1.41, "CA": 1.76, "MN": 1.39, "FE": 1.32, "CO": 1.26, "NI": 1.24,
    "CU": 1.32, "ZN": 1.22, "NA": 1.66, "K": 2.03,
}
_DEFAULT_COVALENT_RADIUS = 0.77
_BOND_TOLERANCE = 0.45
_COVALENT_LINK_MAX = 2.1


def _element(atom):
    return str(atom.element or atom.id or "").strip().upper()


def _heavy_composition(atoms):
    return Counter(_element(atom) for atom in atoms)


def _infer_bonds(atoms):
    """Element-pair bond multiset from geometry (no reference answer involved)."""
    bonds = Counter()
    bonded = set()
    for index, left in enumerate(atoms):
        left_element = _element(left)
        for right in atoms[index + 1:]:
            distance = float(left - right)
            limit = (_COVALENT_RADII.get(left_element, _DEFAULT_COVALENT_RADIUS)
                     + _COVALENT_RADII.get(_element(right), _DEFAULT_COVALENT_RADIUS)
                     + _BOND_TOLERANCE)
            if distance <= limit:
                pair = tuple(sorted((left_element, _element(right))))
                bonds[pair] += 1
                bonded.add((left.id, right.id))
    return bonds, bonded


def _graph_from_rdkit_mol(mol):
    atoms, index_map = [], {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        index_map[atom.GetIdx()] = len(atoms)
        atoms.append({"index": len(atoms),
                      "name": atom.GetProp("name") if atom.HasProp("name") else None,
                      "element": atom.GetSymbol().upper(),
                      "formal_charge": atom.GetFormalCharge(),
                      "aromatic": atom.GetIsAromatic()})
    bonds = []
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in index_map and right in index_map:
            bonds.append({"i": index_map[left], "j": index_map[right],
                          "order": str(bond.GetBondType()).upper()})
    return {"atoms": atoms, "bonds": bonds}


def _load_ccd_graph(context):
    """Verified portable CCD graph (or a locally readable pickle), plus the reason."""
    from pathlib import Path as _Path
    from app.modules.preparation.ccd_graph import load_ccd_graph, sha256_file
    pkl = context.get("ccd_resource_path")
    if not pkl or not _Path(pkl).is_file():
        return None, "ccd_pkl_missing"
    declared = context.get("ccd_resource_sha256")
    if isinstance(declared, str) and len(declared) == 64 and declared != sha256_file(pkl):
        return None, "ccd_resource_hash_mismatch"
    graph, why = load_ccd_graph(pkl)
    if graph is not None:
        return graph, None
    # fallback: the local RDKit may be able to read the pickle directly (tests)
    try:
        mol = _load_ccd_mol(context)
    except Exception:  # noqa: BLE001 - unreadable resource is a typed boundary
        mol = None
    if mol is None:
        return None, why
    return _graph_from_rdkit_mol(mol), None


def _graph_mol(elements, bonds):
    """Element-labelled single-bond molecule for isomorphism checking."""
    from rdkit import Chem
    mol = Chem.RWMol()
    for element in elements:
        atom = Chem.Atom(str(element).strip().capitalize())
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetFormalCharge(0)
        mol.AddAtom(atom)
    for left, right in bonds:
        mol.AddBond(int(left), int(right), Chem.BondType.SINGLE)
    molecule = mol.GetMol()
    Chem.FastFindRings(molecule)
    return molecule


def _isomorphic(reference, predicted):
    """Element-labelled graph isomorphism (equal atom counts, full coverage)."""
    from rdkit import Chem
    if reference.GetNumAtoms() != predicted.GetNumAtoms():
        return False
    matches = predicted.GetSubstructMatches(reference, uniquify=True, useChirality=False,
                                            maxMatches=1)
    return bool(matches) and len(matches[0]) == reference.GetNumAtoms()


def _load_ccd_mol(context):
    """Pinned CCD chemical graph for the entity, or ``None`` when unavailable."""
    path = context.get("ccd_resource_path")
    if not path or not Path(path).is_file():
        return None
    try:
        with Path(path).open("rb") as handle:
            mol = pickle.load(handle)
        from rdkit import Chem
        return mol if isinstance(mol, Chem.Mol) else None
    except Exception:  # noqa: BLE001 - an unreadable resource is a fail-closed boundary
        return None


def _ccd_graph(mol):
    atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    composition = Counter(atom.GetSymbol().upper() for atom in atoms)
    bonds = Counter()
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtom(), bond.GetEndAtom()
        if left.GetAtomicNum() > 1 and right.GetAtomicNum() > 1:
            bonds[tuple(sorted((left.GetSymbol().upper(), right.GetSymbol().upper())))] += 1
    return composition, bonds


def _min_atom_pair(source_atoms, target_atoms):
    best = None
    for left in source_atoms:
        for right in target_atoms:
            distance = float(left - right)
            if best is None or distance < best[0]:
                best = (distance, left.id, right.id)
    return best


def _link_records(path):
    """Author LINK records with both endpoints, altLocs and symmetry operators.

    A LINK record is the author's explicit statement that atom1 of residue1 is
    connected to atom2 of residue2.  PDB LINK carries no connection type: the
    same record is used for covalent bonds and for metal coordination, so the
    caller must decide from the declared distance and the symmetry operators
    whether this is a covalent claim we can check in the asymmetric unit.
    """
    records = []
    if not path:
        return records
    try:
        handle = open(path, errors="ignore")
    except OSError:
        return records
    with handle:
        for line in handle:
            if not line.startswith("LINK"):
                continue
            try:
                records.append({
                    "atom1": line[12:16].strip(), "altloc1": line[16:17].strip(),
                    "resname1": line[17:20].strip(),
                    "chain1": line[21:22].strip(), "residue_number1": int(line[22:26]),
                    "insertion_code1": line[26:27].strip(),
                    "atom2": line[42:46].strip(), "altloc2": line[46:47].strip(),
                    "resname2": line[47:50].strip(),
                    "chain2": line[51:52].strip(), "residue_number2": int(line[52:56]),
                    "insertion_code2": line[56:57].strip(),
                    "symmetry1": line[59:65].strip(), "symmetry2": line[66:72].strip(),
                    "declared_distance_angstrom": (
                        float(line[73:78]) if line[73:78].strip() else None),
                })
            except (ValueError, IndexError):
                continue
    return records


def _declared_attachments(context, path):
    """Every LINK record that touches this cofactor residue, both endpoints kept."""
    found = []
    for index, record in enumerate(_link_records(path)):
        for side, other in ((1, 2), (2, 1)):
            if (record[f"resname{side}"].strip() == str(context["ccd"]).strip()
                    and record[f"chain{side}"].strip() == str(context["source_chain"]).strip()
                    and record[f"residue_number{side}"] == context["source_residue_number"]
                    and record[f"insertion_code{side}"].strip()
                    == str(context.get("source_insertion_code") or "").strip()):
                symmetry = [value for value in (record["symmetry1"], record["symmetry2"])
                            if value and value not in {".", "1_555", "1555"}]
                found.append({
                    "record_index": index,
                    "chain": record[f"chain{other}"],
                    "residue_number": record[f"residue_number{other}"],
                    "insertion_code": record[f"insertion_code{other}"],
                    "residue_name": record[f"resname{other}"],
                    "altloc": record[f"altloc{other}"],
                    "atom": record[f"atom{other}"],
                    "cofactor_atom": record[f"atom{side}"],
                    "cofactor_altloc": record[f"altloc{side}"],
                    "declared_distance_angstrom": record["declared_distance_angstrom"],
                    "symmetry_operators": symmetry,
                    "symmetry_related": bool(symmetry),
                })
                break
    return found


def _exact_atom(structure, chain, residue_number, insertion_code, altloc, atom_name,
                *, allow_hetero=False):
    """One atom by its full identity; altLoc blank matches a blank altLoc only."""
    for residue in structure[0].get_residues():
        if ((not allow_hetero and residue.id[0] != " ")
                or (allow_hetero and residue.id[0] == " ")
                or residue.parent.id != chain
                or residue.id[1] != residue_number
                or residue.id[2].strip() != (insertion_code or "").strip()):
            continue
        for atom in residue.get_atoms():
            if atom.id != atom_name:
                continue
            atom_altloc = (getattr(atom, "get_altloc", lambda: " ")() or " ").strip()
            if altloc and atom_altloc and altloc != atom_altloc:
                continue
            if not altloc and atom_altloc:
                continue
            return atom
    return None


def _cofactor_row(context, source, predicted, *, minimum_protein_distance,
                  covalent_link_max=_COVALENT_LINK_MAX):
    """Atom-level cofactor identity against the pinned CCD chemical graph.

    Composition, element-pair bond counts and degree histograms are necessary but
    NOT sufficient: a six-carbon ring and two separate three-carbon rings share all
    of them.  This check therefore (a) verifies the pinned resource hash, (b) maps
    predicted atoms to CCD atoms by chemical-component atom name when that mapping
    is unambiguous, (c) requires full element-labelled graph isomorphism, (d) keeps
    per-atom protein contacts, and (e) verifies declared covalent attachments as
    the exact protein-atom <-> cofactor-atom pair the author linked.  Nearest
    geometry alone is reported as proximity, never promoted to a covalent claim.
    """
    predicted_atoms = predicted["atoms"]
    row = {"source_id": context["source_id"], "ccd": context["ccd"],
           "prediction_chain": context["prediction_chain"],
           "entity_class": "cofactor_or_prosthetic",
           "requires_fixed_position": bool(context.get("requires_fixed_position"))}
    if not predicted["residue"]:
        row.update(status="fail", reason="cofactor_missing_from_prediction")
        return row
    if predicted["residue"].resname != context["ccd"]:
        row.update(status="fail", reason="cofactor_ccd_identity_mismatch",
                   predicted_resname=predicted["residue"].resname)
        return row
    graph, why = _load_ccd_graph(context)
    if graph is None:
        row.update(status="unknown", reason=f"cofactor_ccd_graph_unavailable:{why}")
        return row
    ref_atoms = graph["atoms"]
    ref_bonds = graph["bonds"]
    reference_composition = Counter(a["element"] for a in ref_atoms)
    predicted_composition = _heavy_composition(predicted_atoms)
    row.update({"source_heavy_atoms": len(ref_atoms),
                "predicted_heavy_atoms": len(predicted_atoms),
                "composition_reference": "pinned_ccd_chemical_graph",
                "ccd_resource_sha256": context.get("ccd_resource_sha256"),
                "ccd_graph_atom_count": len(ref_atoms),
                "ccd_graph_bond_count": len(ref_bonds)})
    if predicted_composition != reference_composition:
        missing = reference_composition - predicted_composition
        extra = predicted_composition - reference_composition
        row.update(status="fail", reason="cofactor_elemental_composition_mismatch",
                   missing_elements=dict(missing), extra_elements=dict(extra))
        return row
    # atom-name mapping (only when it is complete and unambiguous)
    name_by_ref = {a.get("name"): a["index"] for a in ref_atoms if a.get("name")}
    predicted_names = [atom.id for atom in predicted_atoms]
    atom_mapping = None
    if (name_by_ref and len(predicted_names) == len(ref_atoms)
            and len(set(predicted_names)) == len(predicted_names)
            and all(n in name_by_ref for n in predicted_names)):
        for atom, name in zip(predicted_atoms, predicted_names):
            if ref_atoms[name_by_ref[name]]["element"] != _element(atom):
                row.update(status="fail", reason="cofactor_atom_mapping_element_mismatch",
                           atom_name=name,
                           expected_element=ref_atoms[name_by_ref[name]]["element"],
                           predicted_element=_element(atom))
                return row
        atom_mapping = "ccd_atom_name"
    row["atom_mapping"] = atom_mapping or "graph_isomorphism_only"
    # element-pair bond multiset
    reference_bonds = Counter(tuple(sorted((ref_atoms[b["i"]]["element"],
                                            ref_atoms[b["j"]]["element"])))
                              for b in ref_bonds)
    predicted_bonds, bonded = _infer_bonds(predicted_atoms)
    row["reference_bonds"] = {"-".join(pair): count for pair, count in sorted(reference_bonds.items())}
    row["predicted_bonds"] = {"-".join(pair): count for pair, count in sorted(predicted_bonds.items())}
    if predicted_bonds != reference_bonds:
        row.update(status="fail", reason="cofactor_bond_graph_mismatch",
                   missing_bonds={"-".join(pair): count for pair, count in (reference_bonds - predicted_bonds).items()},
                   extra_bonds={"-".join(pair): count for pair, count in (predicted_bonds - reference_bonds).items()})
        return row
    # full element-labelled isomorphism (connectivity + topology, not just counts)
    name_to_index = {atom.id: index for index, atom in enumerate(predicted_atoms)}
    predicted_edges = [(name_to_index[left], name_to_index[right])
                       for left, right in bonded]
    reference_mol = _graph_mol([a["element"] for a in ref_atoms],
                               [(b["i"], b["j"]) for b in ref_bonds])
    predicted_mol = _graph_mol([_element(a) for a in predicted_atoms], predicted_edges)
    if not _isomorphic(reference_mol, predicted_mol):
        row.update(status="fail", reason="cofactor_graph_not_isomorphic",
                   note="composition/bonds/degree may match while connectivity differs")
        return row
    # bond orders: adopted from the pinned CCD only through the verified name mapping
    if atom_mapping == "ccd_atom_name":
        worst = None
        for bond in ref_bonds:
            left = predicted_atoms[name_by_ref[ref_atoms[bond["i"]]["name"]]]
            right = predicted_atoms[name_by_ref[ref_atoms[bond["j"]]["name"]]]
            distance = float(left - right)
            limit = (_COVALENT_RADII.get(_element(left), _DEFAULT_COVALENT_RADIUS)
                     + _COVALENT_RADII.get(_element(right), _DEFAULT_COVALENT_RADIUS)
                     + _BOND_TOLERANCE + 0.30)
            if worst is None or distance - limit > worst[0]:
                worst = (distance - limit, distance, limit,
                         f"{_element(left)}-{_element(right)}")
        if worst is not None and worst[0] > 0:
            row.update(status="fail", reason="cofactor_reference_bond_geometry_inconsistent",
                       worst_bond={"pair": worst[3], "distance_angstrom": round(worst[1], 3),
                                   "limit_angstrom": round(worst[2], 3)},
                       bond_orders="adopted_from_pinned_ccd")
            return row
        row["bond_orders"] = "adopted_from_pinned_ccd_geometry_compatible"
    else:
        row["bond_orders"] = "unresolved_distance_inferred_topology_only"
    # internal overlap
    internal_best = None
    for index, left in enumerate(predicted_atoms):
        for right in predicted_atoms[index + 1:]:
            distance = float(left - right)
            if internal_best is None or distance < internal_best[0]:
                internal_best = (distance, left.id, right.id)
    if internal_best is not None and internal_best[0] < 0.75:
        row.update(status="fail", reason="cofactor_internal_atom_overlap",
                   minimum_internal_distance_angstrom=internal_best[0])
        return row
    protein_atoms = [atom for residue in predicted["structure"][0].get_residues()
                     if residue.id[0] == " " for atom in residue.get_atoms()
                     if _element(atom) != "H"]
    nearest = _min_atom_pair(predicted_atoms, protein_atoms)
    if nearest is not None and nearest[0] < minimum_protein_distance:
        row.update(status="fail", reason="cofactor_atom_overlaps_protein",
                   minimum_protein_distance_angstrom=nearest[0],
                   cofactor_atom=nearest[1], protein_atom=nearest[2])
        return row
    source_atoms = source["atoms"]
    source_protein_atoms = [atom for residue in source["structure"][0].get_residues()
                            if residue.id[0] == " " for atom in residue.get_atoms()
                            if _element(atom) != "H"]
    source_attachment = None
    for cofactor_atom in source_atoms:
        for protein_atom in source_protein_atoms:
            distance = float(cofactor_atom - protein_atom)
            if source_attachment is None or distance < source_attachment[0]:
                source_attachment = (distance, cofactor_atom, protein_atom)
    # An author LINK record states BOTH endpoints.  Each declared record is
    # checked as that exact pair (protein atom <-> named cofactor atom); the
    # nearest other cofactor atom can never satisfy it.
    declared = _declared_attachments(context, source.get("path"))
    attachment_required = False
    attachment_identities = []
    unverified_links = []
    conflict = None
    for link in declared:
        protein_atom = _exact_atom(source["structure"], link["chain"],
                                   link["residue_number"], link["insertion_code"],
                                   link.get("altloc", ""), link["atom"])
        cofactor_atom = _exact_atom(source["structure"], context["source_chain"],
                                    context["source_residue_number"],
                                    context.get("source_insertion_code", ""),
                                    link.get("cofactor_altloc", ""), link["cofactor_atom"],
                                    allow_hetero=True)
        if protein_atom is None or cofactor_atom is None:
            unverified_links.append({**link, "reason": "endpoint_unmapped_in_source"})
            continue
        if link.get("symmetry_related"):
            unverified_links.append({**link, "reason": "symmetry_related_partner",
                                     "symmetry_operators": link["symmetry_operators"]})
            continue
        exact_distance = float(protein_atom - cofactor_atom)
        declared_distance = link.get("declared_distance_angstrom")
        if declared_distance is not None and abs(exact_distance - declared_distance) > 0.5:
            conflict = {**link, "reason": "declared_distance_disagrees_with_source_geometry",
                        "source_pair_distance_angstrom": round(exact_distance, 3)}
            break
        if exact_distance > covalent_link_max:
            unverified_links.append({
                **link, "reason": "declared_link_beyond_covalent_range",
                "source_pair_distance_angstrom": round(exact_distance, 3)})
            continue
        attachment_required = True
        attachment_identities.append({
            "chain": link["chain"],
            "residue_number": link["residue_number"],
            "insertion_code": link["insertion_code"],
            "residue_name": link["residue_name"],
            "altloc": link.get("altloc", ""),
            "atom": link["atom"],
            "element": _element(protein_atom),
            "cofactor_atom": link["cofactor_atom"],
            "cofactor_altloc": link.get("cofactor_altloc", ""),
            "source_pair_distance_angstrom": round(exact_distance, 3),
            "declared_distance_angstrom": declared_distance,
            "attachment_source": "author_link_record"})
    if conflict is not None:
        row.update(status="fail", reason="cofactor_link_record_geometry_conflict",
                   declared_link=conflict,
                   nearest_protein_atom_distance_angstrom=(
                       round(source_attachment[0], 3) if source_attachment else None))
        return row
    if declared and not attachment_required and not unverified_links:
        row["declared_link_unresolved"] = True
    if attachment_required:
        predicted_by_name = {}
        for atom in predicted_atoms:
            predicted_by_name.setdefault(atom.id, []).append(atom)
        for position, identity in enumerate(attachment_identities):
            target_residue = None
            for residue in predicted["structure"][0].get_residues():
                if (residue.id[0] == " " and residue.parent.id == identity["chain"]
                        and residue.id[1] == identity["residue_number"]
                        and residue.id[2].strip() == identity["insertion_code"]):
                    target_residue = residue
                    break
            target_atom = None
            if target_residue is not None:
                matches = [atom for atom in target_residue.get_atoms()
                           if atom.id == identity["atom"]
                           and _element(atom) == identity["element"]]
                target_atom = matches[0] if len(matches) == 1 else None
            if target_atom is None:
                row.update(status="fail", reason="cofactor_attachment_wrong_residue",
                           attachment_identity=identity,
                           predicted_attachment_atom="missing_or_ambiguous")
                return row
            cofactor_matches = predicted_by_name.get(identity["cofactor_atom"], [])
            if len(cofactor_matches) != 1:
                row.update(status="fail", reason="cofactor_declared_atom_missing_in_prediction",
                           attachment_identity=identity,
                           predicted_cofactor_atoms=len(cofactor_matches))
                return row
            pair_distance = float(target_atom - cofactor_matches[0])
            identity = {**identity, "predicted_pair_distance_angstrom": round(pair_distance, 3)}
            if pair_distance > covalent_link_max + 0.4:
                row.update(status="fail", reason="cofactor_attachment_wrong_residue",
                           attachment_identity=identity,
                           predicted_pair_distance_angstrom=round(pair_distance, 3))
                return row
            attachment_identities[position] = identity
        row["attachment_identity"] = attachment_identities[0]
        row["attachment_identities"] = attachment_identities
        row["attachment_source"] = "author_link_record"
        row["attachment_minimum_distance_angstrom"] = min(
            identity["predicted_pair_distance_angstrom"] for identity in attachment_identities)
    elif declared:
        row["attachment_source"] = "author_link_record"
        row["attachment_status"] = "declared_links_not_covalently_verified"
    else:
        row["attachment_source"] = "geometry_proximity_only"
        row["attachment_status"] = "proximity_only"
    if unverified_links:
        row["declared_links_unverified"] = unverified_links
    row.update({"status": "pass", "reason": None,
                "nearest_protein_atom_distance_angstrom": nearest[0] if nearest else None,
                "covalent_attachment_required": attachment_required,
                "rule": ("pinned CCD hash + atom mapping + full graph isomorphism + "
                         "per-atom contact + same-residue covalent attachment"),
                "maximum_claim": ("cofactor_identity_composition_topology_and_contact; "
                                  "bond orders only through verified atom-name mapping; "
                                  "coordination clusters need coordination-specific validation")})
    return row


def validate_metal_contexts(predicted_receptor, source_receptor, contexts, *, donor_radius=3.0,
                            maximum_metal_displacement=2.0, minimum_donor_retention=0.5,
                            minimum_predicted_donor_precision=0.5,
                            maximum_donor_count_difference=2,
                            maximum_common_donor_mae=0.5,
                            maximum_free_salt_displacement=4.0,
                            maximum_fixed_salt_displacement=2.0,
                            minimum_protein_distance=1.5):
    source = PDBParser(QUIET=True).get_structure("source", str(source_receptor))
    predicted = PDBParser(QUIET=True).get_structure("predicted", str(predicted_receptor))
    prepared = []
    for context in contexts:
        if context.get("role") not in {"metal", "ion", "cofactor", "prosthetic_group"}:
            continue
        donor_evidence = source_donor_evidence(source, context)
        entity_class, evidence = classify_context_entity(context, donor_evidence)
        source_residue = _residue(source, context["source_chain"], context["source_residue_number"],
                                  context["source_insertion_code"], context["ccd"])
        predicted_rows = _predicted_context_residues(predicted, context["prediction_chain"])
        predicted_residue = next((r for r in predicted_rows if r.resname == context["ccd"]), None)
        prepared.append({"context": context, "class": entity_class, "evidence": evidence,
                         "source_residue": source_residue,
                         "predicted_residue": predicted_residue,
                         "source": {"structure": source, "residue": source_residue,
                                    "atom": _single_heavy_atom(source_residue),
                                    "atoms": _heavy_atoms(source_residue),
                                    "atom_count": len(_heavy_atoms(source_residue))},
                         "predicted": {"structure": predicted, "residue": predicted_residue,
                                       "atom": _single_heavy_atom(predicted_residue),
                                       "atoms": _heavy_atoms(predicted_residue)}})
    # One-to-one matching inside each equivalent group.  Single-atom ions of the
    # same CCD stay one group even when their functional role differs: chain labels
    # are arbitrary and the role is a property of the site, not of the label.
    _single_atom_classes = {"coordination_metal", "position_constrained_ion", "salt_or_halide_ion"}
    groups = {}
    for item in prepared:
        family = "single_atom_ion" if item["class"] in _single_atom_classes else item["class"]
        groups.setdefault((item["context"]["ccd"], family), []).append(item)
    for key, items in groups.items():
        if len(items) <= 1:
            continue
        sources = [{"atom": it["source"]["atom"] or _centroid(it["source"]["atoms"]), "item": it}
                   for it in items if (it["source"]["atom"] is not None or it["source"]["atoms"])]
        predicted_rows = [{"atom": it["predicted"]["atom"] or _centroid(it["predicted"]["atoms"]),
                           "item": it} for it in items
                          if (it["predicted"]["atom"] is not None or it["predicted"]["atoms"])]
        for source_row, predicted_row in _match_one_to_one(sources, predicted_rows):
            source_row["item"]["_matched_predicted"] = predicted_row
    results = []
    for item in prepared:
        context = item["context"]
        matched = item.get("_matched_predicted")
        predicted = dict(item["predicted"])
        if matched is not None:
            predicted.update(matched["item"]["predicted"])
        elif len(groups[(context["ccd"],
                          "single_atom_ion" if item["class"] in _single_atom_classes else item["class"])]) > 1:
            predicted.update({"atom": None, "residue": None})
        row = {"source_id": context["source_id"], "ccd": context["ccd"],
               "prediction_chain": context["prediction_chain"], "entity_class": item["class"],
               "classification_evidence": item["evidence"], "rule_version": RULE_VERSION}
        if item["class"] in {"coordination_metal", "position_constrained_ion"}:
            row = _metal_row(context, {"structure": source, **item["source"]}, predicted,
                             donor_radius=(donor_radius if item["class"] == "coordination_metal"
                                           else max(donor_radius, 3.2)),
                             maximum_metal_displacement=maximum_metal_displacement,
                             minimum_donor_retention=minimum_donor_retention,
                             minimum_predicted_donor_precision=minimum_predicted_donor_precision,
                             maximum_donor_count_difference=maximum_donor_count_difference,
                             maximum_common_donor_mae=maximum_common_donor_mae)
            row.update(entity_class=item["class"],
                       requires_fixed_position=bool(context.get("requires_fixed_position")),
                       rule_version=RULE_VERSION, classification_evidence=item["evidence"])
        elif item["class"] == "salt_or_halide_ion":
            row = _salt_or_halide_row(context, {"structure": source, **item["source"]}, predicted,
                                      maximum_free_displacement=maximum_free_salt_displacement,
                                      maximum_fixed_displacement=maximum_fixed_salt_displacement,
                                      minimum_protein_distance=minimum_protein_distance)
            row.update(rule_version=RULE_VERSION, classification_evidence=item["evidence"])
        elif item["class"] in ("cofactor_or_prosthetic", "metal_cluster"):
            row = _cofactor_row(context, {"structure": source, **item["source"],
                                          "path": str(source_receptor)}, predicted,
                                minimum_protein_distance=minimum_protein_distance)
            row.update(entity_class=item["class"],
                       rule_version=RULE_VERSION, classification_evidence=item["evidence"])
        else:
            row.update(status="unknown", reason="context_entity_class_not_established",
                       rule_version=RULE_VERSION, classification_evidence=item["evidence"])
        results.append(row)
    # a group with fewer predictions than sources is a cardinality failure, not a
    # silent single-instance pass
    for key, items in groups.items():
        if len(items) <= 1:
            continue
        missing = sum(1 for it in items if it.get("_matched_predicted") is None)
        if missing:
            results.append({"ccd": key[0], "entity_class": key[1], "status": "fail",
                            "reason": "equivalent_ion_cardinality_mismatch",
                            "missing_instances": missing, "rule_version": RULE_VERSION})
    overall = ("fail" if any(r["status"] == "fail" for r in results) else
               "unknown" if any(r["status"] == "unknown" for r in results) else
               "pass" if results and all(r["status"] == "pass" for r in results) else "unknown")
    return {"schema_version": "2.0", "rule_version": RULE_VERSION, "status": overall,
            "contexts": results,
            "interpretation": ("Per-class protein-frame context audit: coordination metals keep the donor-shell "
                               "test, salt/halide ions are checked for identity, presence and placement, cofactors "
                               "for CCD identity and composition. Does not establish oxidation state, function or "
                               "simulation parameters.")}
