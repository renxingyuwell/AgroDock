#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render 3D crystal pose superposition scenes (1YBH and 8Y40) in UCSF ChimeraX and export screen projections."""
from __future__ import annotations

import os

import json
import subprocess
from pathlib import Path

from PIL import Image

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
ASSETS_DIR = AGRO_V1 / "manuscript/figures/assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
CHIMERAX_BIN = os.environ.get("CHIMERAX_BIN", "chimerax")


CASES = [
    {
        "key": "1ybh",
        "pdb_id": "1YBH",
        "receptor": str(AGRO_V1 / "pose/inputs/herb_1ybh_als_cie/receptor.pdb"),
        "ref_sdf": str(AGRO_V1 / "pose/blind_references/herb_1ybh_als_cie/reference_copies.sdf"),
        "agro_sdf": str(AGRO_V1 / "final_eval_outputs/agrobench_pose/predictions/agrodock/herb_1ybh_als_cie/top1_selected.sdf"),
        "has_fad": True,
        "pocket_sel": "(#1 & :377,570,574)",
        "extra_cmd": "hide (#1 & :648-655) cartoons",
        "view_cmds": [
            "turn y 34",
            "turn x -16",
            "turn z 14",
            "view #2 | #3",
            "zoom 0.68",
            "move x -2.4",
            "move y -1.6",
        ],
        "anchors": {
            "Arg377": {"resnum": 377, "atoms": ["NH1", "NH2", "CZ"]},
            "Trp574": {"resnum": 574, "atoms": ["CH2", "CZ3", "CE3"]},
            "Met570": {"resnum": 570, "atoms": ["SD", "CE", "CG"]},
            "FAD": {"resname": "FAD", "atoms": ["C7M", "C8M", "N5", "C4X"]},
        },
        "hbonds_probe": [
            {"key": "hb_arg", "resnum": 377, "res_atoms": ["NH2", "NH1", "NE"], "lig_elems": ["O", "N"]},
        ],
    },
    {
        "key": "8y40",
        "pdb_id": "8Y40",
        "receptor": str(AGRO_V1 / "pose/inputs/ins_8y40_ryr_f0u/receptor.pdb"),
        "ref_sdf": str(AGRO_V1 / "pose/blind_references/ins_8y40_ryr_f0u/reference_copies.sdf"),
        "agro_sdf": str(AGRO_V1 / "final_eval_outputs/agrobench_pose/predictions/agrodock/ins_8y40_ryr_f0u/top1_selected.sdf"),
        "has_fad": False,
        "pocket_sel": "(#1 & :4563,4564,4657,4791,4815,4819)",
        "extra_cmd": "",
        "view_cmds": [
            "turn y -22",
            "turn x 12",
            "view #2 | #3",
            "zoom 0.68",
        ],
        "anchors": {
            "Asp4815": {"resnum": 4815, "atoms": ["CG", "OD1", "OD2"]},
            "Lys4563": {"resnum": 4563, "atoms": ["NZ", "CE"]},
            "Met4657": {"resnum": 4657, "atoms": ["SD", "CE", "CG"]},
            "Glu4819": {"resnum": 4819, "atoms": ["CD", "OE1", "OE2"]},
            "Tyr4564": {"resnum": 4564, "atoms": ["OH", "CZ"]},
            "Tyr4791": {"resnum": 4791, "atoms": ["OH", "CZ"]},
        },
        "hbonds_probe": [
            {"key": "hb_asp", "resnum": 4815, "res_atoms": ["OD2", "OD1"], "lig_elems": ["N", "O"]},
            {"key": "hb_lys", "resnum": 4563, "res_atoms": ["NZ"], "lig_elems": ["N", "O"]},
        ],
    },
]


def make_chimerax_py(case: dict, raw_png: Path, proj_json: Path) -> str:
    fad_cmds = []
    if case["has_fad"]:
        fad_cmds = [
            "show #1:FAD atoms",
            "style #1:FAD stick",
            "size #1:FAD stickRadius 0.135",
            "color #1:FAD #8C77B5 atoms,bonds",
            "color (#1:FAD & N) #4768A8 atoms,bonds",
            "color (#1:FAD & O) #D1494E atoms,bonds",
            "color (#1:FAD & P) #D99B36 atoms,bonds",
        ]

    psel = case["pocket_sel"]
    cmds = [
        f'open "{case["receptor"]}"',
        f'open "{case["ref_sdf"]}"',
        f'open "{case["agro_sdf"]}"',
        "windowsize 1600 1600",
        "set bgColor white",
        "camera ortho",
        "lighting soft ambientIntensity 0.68 intensity 0.62 fillIntensity 0.40",
        "lighting shadows true qualityOfShadows finer",
        "lighting depthCue false",
        "material reflectivity 0.22 specularReflectivity 0.20 exponent 32",
        "graphics silhouettes true color #8A919C width 0.38",
        "hide #1 atoms",
        "hide #1 cartoons",
        "show (#1 & protein & (#2 :< 26.0)) cartoons",
        "cartoon style #1 width 1.32 thickness 0.30",
        "color #1 #DFDCD4 cartoons",
        "transparency #1 0 cartoons",
    ]
    if case["extra_cmd"]:
        cmds.append(case["extra_cmd"])

    cmds.extend([
        f"select {psel}",
        "show (sel & ~@N,C,O) atoms",
        "style sel stick",
        "size sel stickRadius 0.095",
        "color sel #98A0AD atoms,bonds",
        "color (sel & N) #3B6FB5 atoms,bonds",
        "color (sel & O) #D1494E atoms,bonds",
        "color (sel & S) #C89B3C atoms,bonds",
        "transparency sel 12 atoms",
        "select clear",
    ])
    cmds.extend(fad_cmds)
    cmds.extend([
        # Experimental reference ligand: translucent amber gold
        "show #2 atoms",
        "hide (#2 & H) atoms",
        "style #2 stick",
        "size #2 stickRadius 0.215",
        "color #2 #E89D32 atoms,bonds",
        "transparency #2 36 atoms",
        # AgroDock Top-1 predicted pose: steel blue carbons with heteroatoms
        "show #3 atoms",
        "hide (#3 & H) atoms",
        "style #3 stick",
        "size #3 stickRadius 0.148",
        "color #3 #168A7B atoms,bonds",
        "color (#3 & N) #2B6BC4 atoms,bonds",
        "color (#3 & O) #D63E42 atoms,bonds",
        "color (#3 & Cl) #4B7F8C atoms,bonds",
        "color (#3 & F) #4B7F8C atoms,bonds",
        "color (#3 & Br) #9E634C atoms,bonds",
        "color (#3 & S) #D9A426 atoms,bonds",
        "hbonds #3 restrict (#1 & (#2 :< 5.5)) reveal true color #1F5A7A dashes 6 radius 0.044",
    ])
    cmds.extend(case["view_cmds"])
    cmds.append(f'save "{raw_png}" width 1600 height 1600 supersample 4 transparentBackground false')

    payload_json = json.dumps({"anchors": case["anchors"], "hbonds_probe": case["hbonds_probe"]}, ensure_ascii=False)
    cmds_json = json.dumps(cmds, ensure_ascii=False)

    return f"""import json
import numpy as np
from chimerax.core.commands import run

CMDS = {cmds_json}
SPEC = {payload_json}

for c in CMDS:
    run(session, c)

models = session.models.list()
rec = models[0]
lig = models[2]

cam = session.main_view.camera
w = float(cam.field_width)
inv_pos = cam.position.inverse()

def project_pt(pt):
    p = inv_pos * np.asarray(pt, dtype=float)
    return [round(float(0.5 + p[0] / w), 4), round(float(0.5 + p[1] / w), 4)]

res_map = {{}}
for r in rec.residues:
    res_map[(r.number, r.name)] = r

anchors_out = {{}}
for name, info in SPEC["anchors"].items():
    target_res = None
    if "resnum" in info:
        for (rnum, rname), r in res_map.items():
            if rnum == info["resnum"]:
                target_res = r
                break
    elif "resname" in info:
        for (rnum, rname), r in res_map.items():
            if rname == info["resname"]:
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

lig_atoms = [a for a in lig.atoms if a.element.name != "H"]
hb_out = {{}}
for hb in SPEC["hbonds_probe"]:
    target_res = None
    for (rnum, rname), r in res_map.items():
        if rnum == hb["resnum"]:
            target_res = r
            break
    if target_res is None:
        continue
    best = None
    for an in hb["res_atoms"]:
        ra = target_res.find_atom(an)
        if ra is None:
            continue
        rc = np.asarray(ra.scene_coord, dtype=float)
        for la in lig_atoms:
            if la.element.name not in hb["lig_elems"]:
                continue
            lc = np.asarray(la.scene_coord, dtype=float)
            d = float(np.linalg.norm(rc - lc))
            if best is None or d < best[0]:
                best = (d, rc, lc, an, la.name)
    if best is not None:
        d, rc, lc, an, lan = best
        mid = 0.5 * (rc + lc)
        hb_out[hb["key"]] = {{
            "uv": project_pt(mid),
            "dist_A": round(d, 2),
            "pair": f"{{an}}-{{lan}}",
        }}

out = {{"field_width": w, "anchors": anchors_out, "hbonds": hb_out}}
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
        py_path = ASSETS_DIR / f"fig3_chimerax_{key}.py"
        raw_png = ASSETS_DIR / f"fig3_chimerax_{key}_raw.png"
        out_png = ASSETS_DIR / f"fig3_chimerax_{key}.png"
        out_rgba = ASSETS_DIR / f"fig3_chimerax_{key}.rgba"
        proj_json = ASSETS_DIR / f"fig3_chimerax_{key}_proj.json"

        py_path.write_text(make_chimerax_py(case, raw_png, proj_json), encoding="utf-8")
        cmd = [CHIMERAX_BIN, "--offscreen", "--nogui", "--script", str(py_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(f"=== ChimeraX {key} rc={res.returncode} ===")
        if res.returncode != 0 or not raw_png.exists() or not proj_json.exists():
            print(res.stdout[-1500:])
            print("STDERR:", res.stderr[-1000:])
            raise RuntimeError(f"ChimeraX failed for {key}")

        item = save_square_1_1(raw_png, out_png, out_rgba)
        item["proj"] = json.loads(proj_json.read_text(encoding="utf-8"))
        meta[key] = item
        raw_png.unlink(missing_ok=True)

    (ASSETS_DIR / "fig3_3d_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("META:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
