"""Isolated PoseBusters worker. JSON on stdin/stdout; logs on stderr.

Run with the dedicated validation environment, not the preparation environment.
"""
import hashlib
import importlib.metadata
import json
import sys

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from posebusters import PoseBusters


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


_STATE_IDENTITY = None
try:
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[3]))
    from app.modules.preparation import state_identity as _si
    _STATE_IDENTITY = _si
except Exception:
    _STATE_IDENTITY = None


_KEEP_N = None
_IDENTITY_POLICY = None


def identity(mol):
    mol = Chem.RemoveHs(Chem.Mol(mol))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def metal_requires_protocol(metal_xyz, ligand_xyz, center, size):
    """Site applicability must not improve by moving a pose away from its metal."""
    near_pose = np.linalg.norm(ligand_xyz - metal_xyz, axis=1).min() < 4.0
    in_declared_site = (center is not None and size is not None and
                        np.all(np.abs(metal_xyz - np.asarray(center)) <= np.asarray(size) / 2))
    return bool(near_pose or in_declared_site)


def search_region_check(xyz, atomic_numbers, center, size, tolerance=0.002):
    """Return a status/reason pair whose explanation agrees with the box result."""
    if center is None or size is None:
        return "unknown", "search_region_not_recorded"
    xyz = np.asarray(xyz, dtype=float)
    atomic_numbers = np.asarray(atomic_numbers)
    center = np.asarray(center, dtype=float)
    size = np.asarray(size, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1:] != (3,) or center.shape != (3,) or size.shape != (3,)
            or atomic_numbers.ndim != 1 or len(atomic_numbers) != len(xyz)
            or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(size)) or np.any(size <= 0)):
        return "unknown", "invalid_or_empty_search_region_geometry"
    heavy_xyz = xyz[atomic_numbers > 1]
    if not len(heavy_xyz):
        return "unknown", "invalid_or_empty_search_region_geometry"
    excess = np.abs(heavy_xyz - center) - size / 2 - tolerance
    outside = np.any(excess > 0, axis=1)
    if not np.any(outside):
        return "pass", "all_ligand_heavy_atoms_inside_requested_box"
    maximum = float(np.max(excess[outside]))
    return "fail", (f"ligand_heavy_atoms_outside_requested_box:outside_count={int(np.sum(outside))};"
                    f"maximum_axis_excursion_angstrom={maximum:.6f}")


def evaluate(item, buster):
    pred = Chem.MolFromMolBlock(item["sdf"].split("$$$$")[0], removeHs=False, sanitize=True)
    if pred is None or pred.GetNumConformers() != 1:
        raise ValueError("ligand_structure_unreadable")
    expected = Chem.MolFromSmiles(item.get("expected_smiles") or "")
    checks = {}
    def put(name, state, reason=None):
        checks[name] = {"status": state, "reason": reason}
    globals()["_KEEP_N"] = item.get("keep_n_stereo")
    globals()["_IDENTITY_POLICY"] = item.get("identity_policy")
    put("chemical_identity", "unknown" if expected is None or not expected.GetNumAtoms()
        else "pass" if (_STATE_IDENTITY.identity_equal(
                        identity(pred), identity(expected),
                        keep_n_stereo=item.get("keep_n_stereo"),
                        policy=item.get("identity_policy"))
                        if _STATE_IDENTITY else identity(pred) == identity(expected)) else "fail",
        "compared_to_prepared_state_not_crystal_pose")
    # Explicitly reassign stereochemistry from 3D, retaining the original graph
    # separately: an SDF tag must not hide inversion of the coordinates.
    inferred = Chem.Mol(pred)
    Chem.RemoveStereochemistry(inferred)
    Chem.AssignStereochemistryFrom3D(inferred, replaceExistingTags=True)
    specified = [a.GetIdx() for a in pred.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]
    stereo_ok = all(pred.GetAtomWithIdx(i).GetChiralTag() == inferred.GetAtomWithIdx(i).GetChiralTag()
                    for i in specified)
    for bond in pred.GetBonds():
        if bond.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            stereo_ok = stereo_ok and bond.GetStereo() == inferred.GetBondWithIdx(bond.GetIdx()).GetStereo()
    put("coordinate_stereochemistry", "pass" if stereo_ok else "fail")
    receptor = Path(item["receptor_path"])
    df = buster.bust(pred, mol_cond=receptor, full_report=True)
    if len(df) != 1:
        raise ValueError("validator_result_cardinality_mismatch")
    raw = clean(df.iloc[0].to_dict())
    for module in buster.config["modules"]:
        for key in module.get("chosen_binary_test_output", []):
            name = module.get("rename_outputs", {}).get(key, key + module.get("rename_suffix", ""))
            value = raw.get(name.lower().replace(" ", "_"))
            put("posebusters:" + name, "pass" if value is True else "fail" if value is False else "unknown")
    absent_features = {
        "posebusters:Aromatic ring flatness": "number_aromatic_rings_checked",
        "posebusters:Non-aromatic ring non-flatness": "number_non-aromatic_rings_checked",
        "posebusters:Double bond flatness": "number_double_bonds_checked",
    }
    for name, count_name in absent_features.items():
        if raw.get(count_name) == 0:
            put(name, "not_applicable", "no_matching_chemical_features")
    for role in ("organic_cofactors", "inorganic_cofactors", "waters"):
        if raw.get("mol_cond_loaded") is True and raw.get("smallest_distance_" + role) is None and raw.get("num_pairwise_clashes_" + role) == 0:
            label = role.replace("_", " ")
            put("posebusters:Minimum distance to " + label, "not_applicable", "no_matching_receptor_atoms")
            put("posebusters:Volume overlap with " + label, "not_applicable", "no_matching_receptor_atoms")
    # A rectangular search boundary is distinct from proximity to protein.
    center, size = item.get("center"), item.get("size")
    search_status, search_reason = search_region_check(
        pred.GetConformer().GetPositions(), [a.GetAtomicNum() for a in pred.GetAtoms()], center, size)
    put("search_region", search_status, search_reason)
    # Generic noncovalent rules do not establish metal/covalent parameter validity.
    special = item.get("system_class", "noncovalent_small_molecule")
    metals = {"ZN", "FE", "MG", "MN", "CA", "CU", "CO", "NI", "CD", "HG"}
    lig_xyz = pred.GetConformer().GetPositions()
    for line in receptor.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[76:78].strip().upper() in metals:
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                if metal_requires_protocol(xyz, lig_xyz, center, size):
                    special = "metal_site_requires_parameter_validation"
            except ValueError:
                special = "unreadable_metal_environment"
    if any(a.GetAtomicNum() in {12,20,25,26,27,28,29,30,48,80} for a in pred.GetAtoms()):
        special = "metal_containing_ligand"

    specialized = None
    if special == "noncovalent_small_molecule":
        put("system_applicability", "pass")
    else:
        # R67/M02: use the traceable environment protocol instead of a blanket
        # unknown.  Fail/unknown never becomes pass.
        try:
            from app.modules.preparation.metal_environment import assess_case
            env = assess_case(Chem.MolToMolBlock(pred), receptor)
            env_status = env.get("status")
            system_status = ("pass" if env_status in ("pass_with_coordination",
                                                      "pass_no_coordination_claim")
                             else ("fail" if env_status == "fail" else "unknown"))
            put("system_applicability", system_status,
                None if system_status == "pass" else "metal_environment_" + str(env_status))
            put("specialized:metal_environment",
                "pass" if env_status in ("pass_with_coordination", "pass_no_coordination_claim")
                else ("fail" if env_status == "fail" else "unknown"),
                env_status)
            specialized = {
                "protocol_id": env.get("protocol_id"),
                "status": env_status,
                "n_centres": env.get("n_centres"),
                "multi_centre_ambiguity": bool(env.get("multi_centre_ambiguity")),
                "centre_statuses": [c.get("status") for c in (env.get("centres") or [])],
                "unresolved": sorted({u for c in (env.get("centres") or [])
                                      for u in (c.get("unresolved") or [])}),
                "violations": sorted({v for c in (env.get("centres") or [])
                                      for v in (c.get("violations") or [])}),
            }
        except Exception as exc:
            put("system_applicability", "unknown", "metal_environment_error:" + str(exc)[:120])
            put("specialized:metal_environment", "unknown", "metal_environment_error")
            specialized = {"protocol_id": "metal-environment-v1", "status": "unknown",
                           "error": str(exc)[:160]}
    return {"checks": checks,
            "required_checks": [k for k in checks if not k.startswith("specialized:")],
            "raw_metrics": raw, "specialized_validation": specialized}


def main():
    payload = json.load(sys.stdin)
    buster = PoseBusters(config="dock", max_workers=0)
    config_sha = hashlib.sha256(json.dumps(buster.config, sort_keys=True).encode()).hexdigest()
    result = []
    for item in payload["candidates"]:
        try:
            row = evaluate(item, buster)
        except Exception as exc:
            row = {"checks": {"validator_execution": {"status": "unknown", "reason": str(exc)}},
                   "required_checks": ["validator_execution"], "raw_metrics": {}}
        row.update({"candidate_key": item["candidate_key"], "validator_config_sha256": config_sha,
                    "versions": {p: importlib.metadata.version(p) for p in ("posebusters", "rdkit", "numpy")}})
        result.append(row)
    json.dump(clean(result), sys.stdout, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
