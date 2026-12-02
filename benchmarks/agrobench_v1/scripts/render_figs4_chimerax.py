#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render paired 3D resistance-mutation structural overlays for Fig. S4f in UCSF ChimeraX."""
from __future__ import annotations

import os

import json
import subprocess
from pathlib import Path
from PIL import Image

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
OUT_BENCH04 = Path(os.environ.get("AGROBENCH_DEV_PANELS_DIR", str(Path(__file__).resolve().parents[1] / "inputs/mut/dev_panels")))
ASSETS_DIR = AGRO_V1 / "manuscript/figures/assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
CHIMERAX_BIN = os.environ.get("CHIMERAX_BIN", "chimerax")

CASES = [
    {
        "key": "cytb_g143a",
        "mode": "dual_ligand",
        "receptor": str(OUT_BENCH04 / "mod1_cytb_qo/muts/azoxystrobin_G143A.pdb"),
        "lig_res": str(OUT_BENCH04 / "mod1_cytb_qo/azoxystrobin/eval_G143A/wt_fixed_pose.sdf"),
        "lig_sens": str(OUT_BENCH04 / "mod1_cytb_qo/metyltetraprole/eval_G143A/wt_fixed_pose.sdf"),
        "mut_resnum": 143,
        "pocket_sel": "(#1 & :126,129,272,273,275,280)",
        "view_cmds": [
            "turn y 125",
            "turn x 18",
            "turn z -15",
            "view (#1 & :143) | #2 | #3",
            "zoom 0.62",
        ],
        "anchors": {
            "Ala143": {"resnum": 143, "atoms": ["CB", "CA"]},
            "Phe129": {"resnum": 129, "atoms": ["CZ", "CE1", "CE2"]},
            "Glu273": {"resnum": 273, "atoms": ["OE1", "OE2", "CD"]},
            "Tyr275": {"resnum": 275, "atoms": ["OH", "CZ"]},
            "Tyr280": {"resnum": 280, "atoms": ["OH", "CZ"]},
        },
        "dist_probes": [
            {"key": "clash_res", "model_idx": 1, "resnum": 143},
            {"key": "clear_sens", "model_idx": 2, "resnum": 143},
        ],
    },
    {
        "key": "ryr_g4946e",
        "mode": "single_mutant",
        "receptor": str(AGRO_V1 / "mut/mutants/RyR_6M2W/A_G4819E_eqG4946E__chlorantraniliprole.pdb"),
        "lig_res": str(AGRO_V1 / "mut/ligands/wt_poses/RyR_6M2W__chlorantraniliprole.sdf"),
        "lig_sens": "",
        "mut_resnum": 4819,
        "pocket_sel": "(#1 & :4563,4567,4791,4795,4815)",
        "view_cmds": [
            "turn y -28",
            "turn x 16",
            "turn z -8",
            "view (#1 & :4819) | #2",
            "zoom 0.62",
        ],
        "anchors": {
            "Glu4819": {"resnum": 4819, "atoms": ["OE1", "OE2", "CD"]},
            "Asp4815": {"resnum": 4815, "atoms": ["OD1", "OD2", "CG"]},
            "Arg4563": {"resnum": 4563, "atoms": ["NH1", "NH2", "CZ"]},
            "Tyr4791": {"resnum": 4791, "atoms": ["OH", "CZ"]},
            "Tyr4795": {"resnum": 4795, "atoms": ["OH", "CZ"]},
        },
        "dist_probes": [
            {"key": "clash_mut", "model_idx": 1, "resnum": 4819},
        ],
    },
]


def make_chimerax_py(case: dict, raw_png: Path, proj_json: Path) -> str:
    mnum = case["mut_resnum"]
    psel = case["pocket_sel"]
    cmds = [
        f'open "{case["receptor"]}"',
        f'open "{case["lig_res"]}"',
    ]
    if case["mode"] == "dual_ligand":
        cmds.append(f'open "{case["lig_sens"]}"')

    cmds.extend([
        "windowsize 1600 1600",
        "set bgColor white",
        "camera ortho",
        "lighting soft ambientIntensity 0.68 intensity 0.62 fillIntensity 0.40",
        "lighting shadows true qualityOfShadows finer",
        "lighting depthCue false",
        "material reflectivity 0.22 specularReflectivity 0.20 exponent 32",
        "graphics silhouettes true color #8A919C width 0.36",
        "hide #1 atoms",
        "hide #1 cartoons",
        "show (#1 & protein & (#2 :< 17.0)) cartoons",
        "cartoon style #1 width 1.28 thickness 0.28",
        "color #1 #DFDCD4 cartoons",
        "transparency #1 0 cartoons",
        # Key pocket reference residues
        f"select {psel}",
        "show (sel & ~@N,C,O) atoms",
        "style sel stick",
        "size sel stickRadius 0.095",
        "color sel #98A0AD atoms,bonds",
        "color (sel & N) #3B6FB5 atoms,bonds",
        "color (sel & O) #D1494E atoms,bonds",
        "color (sel & S) #C89B3C atoms,bonds",
        "transparency sel 15 atoms",
        "select clear",
        # Highlight mutation site in brick red with translucent CB sphere
        f"select (#1 & :{mnum})",
        "show (sel & ~@N,C,O) atoms",
        f"show (#1 & :{mnum}@CA,CB) atoms",
        "style sel stick",
        "size sel stickRadius 0.16",
        f"style (#1 & :{mnum}@CB,OE1,OE2) sphere",
        f"size (#1 & :{mnum}@CB) atomRadius 0.65",
        f"size (#1 & :{mnum}@OE1,OE2) atomRadius 0.42",
        "color sel #B83539 atoms,bonds",
        "color (sel & O) #D62828 atoms,bonds",
        f"transparency (#1 & :{mnum}@CB,OE1,OE2) 38 atoms",
        "select clear",
    ])

    if case["mode"] == "dual_ligand":
        cmds.extend([
            # #2 Resistant ligand Azoxystrobin: translucent warm amber gold sticks
            "show #2 atoms",
            "hide (#2 & H) atoms",
            "style #2 stick",
            "size #2 stickRadius 0.175",
            "color #2 #E89D32 atoms,bonds",
            "transparency #2 22 atoms",
            # #3 Resistance-breaking ligand Metyltetraprole: steel blue with heteroatoms
            "show #3 atoms",
            "hide (#3 & H) atoms",
            "style #3 stick",
            "size #3 stickRadius 0.165",
            "color #3 #168A7B atoms,bonds",
            "color (#3 & N) #2B6BC4 atoms,bonds",
            "color (#3 & O) #D63E42 atoms,bonds",
            "color (#3 & Cl) #4B7F8C atoms,bonds",
            "color (#3 & F) #4B7F8C atoms,bonds",
        ])
    else:
        cmds.extend([
            # #2 RyR ligand Chlorantraniliprole: steel blue with heteroatoms
            "show #2 atoms",
            "hide (#2 & H) atoms",
            "style #2 stick",
            "size #2 stickRadius 0.175",
            "color #2 #168A7B atoms,bonds",
            "color (#2 & N) #2B6BC4 atoms,bonds",
            "color (#2 & O) #D63E42 atoms,bonds",
            "color (#2 & Cl) #4B7F8C atoms,bonds",
            "color (#2 & Br) #9E634C atoms,bonds",
        ])

    cmds.extend(case["view_cmds"])
    cmds.append(f'save "{raw_png}" width 1600 height 1600 supersample 4 transparentBackground false')

    payload_json = json.dumps({
        "mode": case["mode"],
        "anchors": case["anchors"],
        "dist_probes": case["dist_probes"],
    }, ensure_ascii=False)
    cmds_json = json.dumps(cmds, ensure_ascii=False)

    return f"""import json
import numpy as np
from chimerax.core.commands import run

CMDS = {cmds_json}
SPEC = {payload_json}

for c in CMDS:
    run(session, c)

# Filter top-level atomic models #1, #2, #3 (skip PseudobondGroup submodels)
top_structs = {{m.id[0]: m for m in session.models.list() if hasattr(m, "atoms") and len(getattr(m, "id", ())) == 1}}
rec = top_structs[1]
res_map = {{}}
for r in rec.residues:
    res_map[(r.number, r.name)] = r

cam = session.main_view.camera
w = float(cam.field_width)
inv_pos = cam.position.inverse()

def project_pt(pt):
    p = inv_pos * np.asarray(pt, dtype=float)
    return [round(float(0.5 + p[0] / w), 4), round(float(0.5 + p[1] / w), 4)]

dist_out = {{}}
for dp in SPEC["dist_probes"]:
    m_id = dp["model_idx"] + 1
    lig = top_structs[m_id]
    target_res = None
    for (rnum, rname), r in res_map.items():
        if rnum == dp["resnum"]:
            target_res = r
            break
    if target_res is None:
        continue
    r_atoms = [a for a in target_res.atoms if a.element.name != "H"]
    l_atoms = [a for a in lig.atoms if a.element.name != "H"]
    best = None
    for ra in r_atoms:
        rc = np.asarray(ra.scene_coord, dtype=float)
        for la in l_atoms:
            lc = np.asarray(la.scene_coord, dtype=float)
            d = float(np.linalg.norm(rc - lc))
            if best is None or d < best[0]:
                best = (d, ra, la, rc, lc)
    if best is not None:
        d, ra, la, rc, lc = best
        mid = 0.5 * (rc + lc)
        col = "#B83539" if d < 3.0 else "#2F4B6E"
        run(session, f"distance #1:{{target_res.number}}@{{ra.name}} #{{m_id}}@{{la.name}}")
        run(session, f"distance style #1:{{target_res.number}}@{{ra.name}} #{{m_id}}@{{la.name}} color {{col}} radius 0.055 dashes 6")
        dist_out[dp["key"]] = {{
            "uv": project_pt(mid),
            "dist_A": round(d, 2),
            "pair": f"{{target_res.name}}{{target_res.number}}.{{ra.name}} - {{la.name}}",
        }}

# Hide native ChimeraX distance labels and re-save PNG for vector overlay
run(session, "label delete")
run(session, r'save "{raw_png}" width 1600 height 1600 supersample 4 transparentBackground false')

anchors_out = {{}}
for name, info in SPEC["anchors"].items():
    target_res = None
    for (rnum, rname), r in res_map.items():
        if rnum == info["resnum"]:
            target_res = r
            break
    if target_res is None:
        continue
    pts = []
    for an in info["atoms"]:
        a = target_res.find_atom(an)
        if a is not None:
            pts.append(np.asarray(a.scene_coord, dtype=float))
    if not pts:
        pts = [np.asarray(a.scene_coord, dtype=float) for a in target_res.atoms if a.name not in ("N", "CA", "C", "O")]
    center = np.mean(pts, axis=0)
    anchors_out[name] = {{"uv": project_pt(center)}}

# Export ligand centroid projections for molecule labels
lig_centers = {{}}
lig_centers["lig_res"] = {{"uv": project_pt(np.mean([np.asarray(a.scene_coord, dtype=float) for a in top_structs[2].atoms if a.element.name != "H"], axis=0))}}
if SPEC["mode"] == "dual_ligand":
    lig_centers["lig_sens"] = {{"uv": project_pt(np.mean([np.asarray(a.scene_coord, dtype=float) for a in top_structs[3].atoms if a.element.name != "H"], axis=0))}}

out = {{"field_width": w, "anchors": anchors_out, "dists": dist_out, "ligs": lig_centers}}
with open(r"{proj_json}", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

run(session, "exit")
"""


def save_square_1_1(raw_png: Path, out_png: Path, out_rgba: Path) -> dict:
    im = Image.open(raw_png).convert("RGBA")
    resized = im.resize((1400, 1400), Image.Resampling.LANCZOS)
    resized.save(out_png)
    out_rgba.write_bytes(resized.tobytes())
    return {"w": resized.size[0], "h": resized.size[1], "png": str(out_png), "rgba": str(out_rgba)}


def main() -> int:
    meta = {}
    for case in CASES:
        key = case["key"]
        py_path = ASSETS_DIR / f"figs4_chimerax_{key}.py"
        raw_png = ASSETS_DIR / f"figs4_chimerax_{key}_raw.png"
        out_png = ASSETS_DIR / f"figs4_chimerax_{key}.png"
        out_rgba = ASSETS_DIR / f"figs4_chimerax_{key}.rgba"
        proj_json = ASSETS_DIR / f"figs4_chimerax_{key}_proj.json"

        py_path.write_text(make_chimerax_py(case, raw_png, proj_json), encoding="utf-8")
        cmd = ["env", "DISPLAY=:1", CHIMERAX_BIN, "--offscreen", "--nogui", "--script", str(py_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(f"=== ChimeraX {key} rc={res.returncode} ===")
        if res.returncode != 0 or not raw_png.exists() or not proj_json.exists():
            print(res.stdout[-1200:])
            print("STDERR:", res.stderr[-1000:])
            raise RuntimeError(f"ChimeraX failed for {key}")

        item = save_square_1_1(raw_png, out_png, out_rgba)
        item["proj"] = json.loads(proj_json.read_text(encoding="utf-8"))
        meta[key] = item
        raw_png.unlink(missing_ok=True)

    (ASSETS_DIR / "figs4_3d_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("META SAVED:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY