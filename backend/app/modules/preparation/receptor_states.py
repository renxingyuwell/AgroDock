"""Explicit PDB model and alternate-location selection without coordinate mixing."""
import hashlib
import json
import math


def select_receptor_state(lines, selected_model=None, altloc_choices=None,
                          auto_select_altloc=False, binding_site_center=None,
                          binding_site_radius_angstrom=10.0):
    choices = dict(altloc_choices or {})
    model_ids = [int(line[10:14].strip()) for line in lines if line.startswith("MODEL ")]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("duplicate_receptor_model_ids")
    if len(model_ids) > 1 and selected_model is None:
        raise ValueError("multiple_receptor_models_require_explicit_selection")
    selected = selected_model if selected_model is not None else (model_ids[0] if model_ids else 1)
    if selected not in (model_ids or [1]):
        raise ValueError("selected_receptor_model_not_found")
    model, groups, indexed = (None if model_ids else 1), {}, []
    for index, line in enumerate(lines):
        if line.startswith("MODEL "):
            model = int(line[10:14].strip())
        if line.startswith(("ATOM  ", "HETATM")) and model == selected:
            key = f"{selected}:{line[21:22].strip()}:{line[17:20].strip()}:{int(line[22:26])}:{line[26:27].strip()}"
            row = groups.setdefault(key, {})
            label = line[16:17].strip()
            row.setdefault(label, []).append((index,line))
            indexed.append((index,key,label))
        if line.startswith("ENDMDL"):
            model = None
    if set(choices) - set(groups):
        raise ValueError("alternate_location_residue_not_found")
    keep, replacements, decisions, resolved_partial = set(), {}, [], []
    for key, labels in groups.items():
        alternates = set(labels) - {""}
        chosen = choices.get(key)
        if chosen is not None and chosen not in alternates:
            raise ValueError("selected_alternate_location_not_found: " + key)
        selection_basis = "explicit" if chosen else None
        occupancy_totals = {
            label: sum(float(line[54:60].strip() or 1) for _, line in records)
            for label, records in labels.items() if label
        }
        atom_names = lambda records: {
            line[12:16].strip() for _, line in records
            if line[76:78].strip().upper() not in {"H", "D"}
        }
        union = set().union(*(atom_names(rows) for rows in labels.values()))
        if chosen is None and alternates and auto_select_altloc:
            complete = [
                label for label in alternates
                if atom_names(labels.get("", []) + labels[label]) == union
            ]
            if complete:
                chosen = sorted(
                    complete, key=lambda label: (-occupancy_totals[label], label)
                )[0]
                selection_basis = "automatic_highest_total_occupancy_then_label"
        if chosen:
            covered = atom_names(labels.get("",[])+labels[chosen])
            if union != covered:
                raise ValueError("selected_altloc_missing_heavy_atoms: " + key)
        for label, records in labels.items():
            if chosen and label not in {"",chosen}:
                continue
            for index,line in records:
                keep.add(index)
                if chosen and label == chosen:
                    replacements[index] = line[:16] + " " + line[17:]
                    if float(line[54:60].strip() or 1) < .999:
                        resolved_partial.append(int(line[6:11]))
        if alternates:
            distances = []
            if binding_site_center is not None:
                for records in labels.values():
                    for _, line in records:
                        try:
                            xyz = tuple(float(line[start:end]) for start, end in ((30, 38), (38, 46), (46, 54)))
                            distances.append(math.dist(xyz, binding_site_center))
                        except (TypeError, ValueError):
                            pass
            ranked_occupancies = sorted(occupancy_totals.values(), reverse=True)
            decisions.append({"residue_id": key, "selected_altloc": chosen,
                "alternatives": {label:{"atom_count":len(rows),
                    "occupancies":sorted({float(line[54:60].strip() or 1) for _,line in rows}),
                    "occupancy_total": occupancy_totals[label],
                    "sha256":hashlib.sha256("".join(line for _,line in rows).encode()).hexdigest()}
                    for label,rows in labels.items() if label},
                "status":"selected" if chosen else "unresolved",
                "selection_basis": selection_basis,
                "minimum_distance_to_binding_site_center_angstrom": min(distances) if distances else None,
                "within_binding_site": (
                    min(distances) <= binding_site_radius_angstrom if distances else None
                ),
                "binding_site_radius_angstrom": binding_site_radius_angstrom,
                "top_two_occupancy_total_margin": (
                    ranked_occupancies[0] - ranked_occupancies[1]
                    if len(ranked_occupancies) >= 2 else None
                ),
                "sensitivity_evaluated":False})
    output=[]
    retained_serials = {int(lines[index][6:11]) for index in keep}
    model = None if model_ids else 1
    for index,line in enumerate(lines):
        if line.startswith("MODEL "):
            model=int(line[10:14].strip())
        record=line[:6].strip()
        if record in {"ATOM","HETATM"}:
            if index in keep:
                output.append(replacements.get(index,line))
        elif record in {"MODEL","ENDMDL","TER"}:
            if model == selected:
                output.append(line)
        elif record == "CONECT":
            serials = [int(line[i:i+5]) for i in range(6,len(line.rstrip()),5) if line[i:i+5].strip()]
            if serials and serials[0] in retained_serials:
                targets = [n for n in serials[1:] if n in retained_serials]
                if targets:
                    output.append("CONECT"+"".join(f"{n:5d}" for n in [serials[0]]+targets)+"\n")
        else:
            output.append(line)
        # Connectivity from discarded atoms must not be carried into preparation.
        if record == "ENDMDL":
            model=None
    audit={"schema_version":"1.0", "input_model_ids":model_ids or [1], "selected_model":selected,
        "model_explicitly_selected":selected_model is not None, "altloc_decisions":decisions,
        "resolved_partial_atom_serials":resolved_partial,
        "unresolved_altloc_residues": [d["residue_id"] for d in decisions if d["status"]=="unresolved"],
        "input_sha256":hashlib.sha256("".join(lines).encode()).hexdigest(),
        "selected_sha256":hashlib.sha256("".join(output).encode()).hexdigest()}
    audit["state_id"] = hashlib.sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest()
    return output,audit
