"""Residue-level water decisions, preserving chain, insertion code and model."""
import math

WATER_NAMES = {"HOH", "WAT", "SOL", "TIP3", "TP3"}


def plan_waters(lines, policy, center=None, selected=None):
    if policy not in {"remove_all", "keep_all", "keep_binding_site", "keep_selected"}:
        raise ValueError("unsupported_water_policy")
    selected = set(selected or [])
    if policy == "keep_selected" and not selected:
        raise ValueError("keep_selected_requires_individual_water_ids")
    if policy == "keep_binding_site" and (center is None or len(center) != 3 or not all(math.isfinite(x) for x in center)):
        raise ValueError("binding_site_water_selection_requires_finite_center")
    groups, line_ids, model = {}, {}, 1
    for index, line in enumerate(lines):
        if line.startswith("MODEL "):
            model = int(line[10:14].strip())
        if not line.startswith("HETATM") or line[17:20].strip().upper() not in WATER_NAMES:
            continue
        chain, name, number, insertion = line[21:22].strip(), line[17:20].strip(), int(line[22:26]), line[26:27].strip()
        key = f"{model}:{chain}:{name}:{number}:{insertion}"
        line_ids[index] = key
        row = groups.setdefault(key, {"water_id": key, "model": model, "chain": chain,
            "residue_name": name, "residue_number": number, "insertion_code": insertion, "atoms": []})
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if not all(math.isfinite(x) for x in xyz):
            raise ValueError("nonfinite_water_coordinates")
        row["atoms"].append({"serial": int(line[6:11]), "name": line[12:16].strip(),
            "altloc": line[16:17].strip(), "coordinates": xyz,
            "occupancy": float(line[54:60].strip() or 1), "b_factor": float(line[60:66].strip() or 0)})
    if selected - set(groups):
        raise ValueError("selected_water_ids_not_found: " + ", ".join(sorted(selected - set(groups))))
    for key, row in groups.items():
        oxygen = [a for a in row["atoms"] if a["name"].upper().startswith("O")]
        if not oxygen:
            raise ValueError("water_oxygen_missing: " + key)
        distance = min(math.dist(a["coordinates"], center) for a in oxygen) if center is not None else None
        row["distance_to_search_center_angstrom"] = distance
        row["within_center_10A"] = distance is not None and distance <= 10
        row["retained"] = (policy == "keep_all" or (policy == "keep_selected" and key in selected)
                           or (policy == "keep_binding_site" and row["within_center_10A"]))
        row["decision_rule"] = policy
        row["role"] = "retained_structural_water" if row["retained"] else "removed_water"
        row["displaceability_assessed"] = False
    return groups, line_ids
