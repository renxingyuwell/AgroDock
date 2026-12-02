#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render the 3D local-sphere pocket scene for Fig. 4a in UCSF ChimeraX and export physical scale coordinates."""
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

RECEPTOR = str(OUT_BENCH04 / "mod1_cytb_qo/muts/azoxystrobin_G143A.pdb")
LIGAND = str(OUT_BENCH04 / "mod1_cytb_qo/azoxystrobin/eval_G143A/wt_fixed_pose.sdf")


def build_chimerax_script(raw_png: Path, meta_json: Path) -> str:
    cmds = [
        f'open "{RECEPTOR}"',
        f'open "{LIGAND}"',
        "windowsize 1523 1400",
        "set bgColor white",
        "camera ortho",
        "lighting soft ambientIntensity 0.56 intensity 0.72 fillIntensity 0.34",
        "lighting shadows true qualityOfShadows finer",
        "lighting multishadow 64",
        "lighting depthCue false",
        "material reflectivity 0.28 specularReflectivity 0.26 exponent 42",
        "graphics silhouettes true color #434B56 width 0.36",
        "hide #1 atoms",
        "hide #1 cartoons",
        # Distal scaffold (>16 A -> 32 A): translucent light silver-gray
        "show (#1 & protein & (#1 & :143 :< 32.0)) cartoons",
        "cartoon style #1 width 1.26 thickness 0.28",
        "color #1 #BDC4CE cartoons",
        "transparency #1 26 cartoons",
        # Buffer shell (16 A): opaque dark graphite carbons
        "color (#1 & protein & (#1 & :143 :< 16.0)) #646E7B cartoons",
        "transparency (#1 & protein & (#1 & :143 :< 16.0)) 0 cartoons",
        # Flexible inner core (5 A): charcoal carbons with heteroatoms
        "select (#1 & protein & (#1 & :143 :< 5.5) & ~:143)",
        "show (sel & ~@N,C,O) atoms",
        "hide (sel & H) atoms",
        "style (sel & ~@N,C,O) stick",
        "size (sel & ~@N,C,O) stickRadius 0.105",
        "color (sel & ~@N,C,O) #363E48 atoms,bonds",
        "color (sel & N) #2E66B8 atoms,bonds",
        "color (sel & O) #D63B3F atoms,bonds",
        "color (sel & S) #C89B3C atoms,bonds",
        "transparency (sel & ~@N,C,O) 0 atoms",
        "select clear",
        # Mutant core :143 highlighted in brick red with translucent CB sphere
        "select (#1 & :143)",
        "show (sel & ~@N,C,O) atoms",
        "show (#1 & :143@CA,CB) atoms",
        "hide (sel & H) atoms",
        "style sel stick",
        "size sel stickRadius 0.175",
        "style (#1 & :143@CB) sphere",
        "size (#1 & :143@CB) atomRadius 0.68",
        "color sel #C43137 atoms,bonds",
        "color (sel & O) #D62828 atoms,bonds",
        "transparency (#1 & :143@CB) 22 atoms",
        "select clear",
        # Ligand #2 (Azoxystrobin): warm amber gold carbons with heteroatoms
        "show #2 atoms",
        "hide (#2 & H) atoms",
        "style #2 stick",
        "size #2 stickRadius 0.17",
        "color #2 #E09222 atoms,bonds",
        "color (#2 & O) #D63B3F atoms,bonds",
        "color (#2 & N) #2E66B8 atoms,bonds",
        # Orient ribbon across the 1.088:1 viewport
        "turn y 108",
        "turn x 22",
        "turn z 64",
        "view (#1 & :143 :< 20.0)",
    ]
    cmds_json = json.dumps(cmds, ensure_ascii=False)
    return f"""import json
import numpy as np
from chimerax.core.commands import run

CMDS = {cmds_json}
for c in CMDS:
    try:
        run(session, c)
    except Exception as exc:
        if "multishadow" in c:
            print("Note: skipping unsupported multishadow:", exc)
        else:
            raise

top_structs = {{m.id[0]: m for m in session.models.list() if hasattr(m, "atoms") and len(getattr(m, "id", ())) == 1}}
rec = top_structs[1]
lig = top_structs[2]

res143 = next(r for r in rec.residues if r.number == 143)
cb = res143.find_atom("CB")
mut_pt = np.asarray((cb if cb is not None else res143.find_atom("CA")).scene_coord, dtype=float)
lig_pt = np.mean([np.asarray(a.scene_coord, dtype=float) for a in lig.atoms if a.element.name != "H"], axis=0)

# Center Ala143 CB horizontally and at vertical 0.54 with 43.0 A field height
cam = session.main_view.camera
inv_pos = cam.position.inverse()
local_mut = inv_pos * mut_pt
run(session, f"move x {{-float(local_mut[0]):.4f}}")
run(session, f"move y {{-float(local_mut[1]):.4f}}")

w_now = float(session.main_view.camera.field_width)
target_h = 43.0
target_w = target_h * (1523.0 / 1400.0)
zoom_fac = w_now / target_w
run(session, f"zoom {{zoom_fac:.4f}}")

# Refine camera shift to place mut_uv at [0.50, 0.54]
cam = session.main_view.camera
inv_pos = cam.position.inverse()
local_mut2 = inv_pos * mut_pt
dy_shift = float(local_mut2[1]) - (0.04 * target_h)
run(session, f"move x {{-float(local_mut2[0]):.4f}}")
run(session, f"move y {{-dy_shift:.4f}}")

cam = session.main_view.camera
w_final = float(cam.field_width)
h_final = w_final * (1400.0 / 1523.0)
inv_pos = cam.position.inverse()

def proj(pt):
    p = inv_pos * np.asarray(pt, dtype=float)
    return [round(float(0.5 + p[0] / w_final), 4), round(float(0.5 + p[1] / h_final), 4)]

mut_uv = proj(mut_pt)
lig_uv = proj(lig_pt)

run(session, r'save "{raw_png}" width 1523 height 1400 supersample 4 transparentBackground false')

out = {{
    "field_width": round(w_final, 4),
    "field_height": round(h_final, 4),
    "mut_uv": mut_uv,
    "lig_uv": lig_uv,
}}
with open(r"{meta_json}", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

run(session, "exit")
"""


def main() -> int:
    py_path = ASSETS_DIR / "fig4a_microsphere_chimerax.py"
    raw_png = ASSETS_DIR / "fig4a_microsphere_3d_raw.png"
    out_png = ASSETS_DIR / "fig4a_microsphere_3d.png"
    out_rgba = ASSETS_DIR / "fig4a_microsphere_3d.rgba"
    tmp_meta = ASSETS_DIR / "fig4a_microsphere_3d_proj.json"
    final_meta = ASSETS_DIR / "fig4a_microsphere_3d_meta.json"

    py_path.write_text(build_chimerax_script(raw_png, tmp_meta), encoding="utf-8")
    cmd = ["env", "DISPLAY=:1", CHIMERAX_BIN, "--offscreen", "--nogui", "--script", str(py_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(f"=== ChimeraX fig4a rc={res.returncode} ===")
    if res.returncode != 0 or not raw_png.exists() or not tmp_meta.exists():
        print(res.stdout[-1200:])
        print("STDERR:", res.stderr[-1000:])
        raise RuntimeError("ChimeraX fig4a failed")

    im = Image.open(raw_png).convert("RGBA")
    resized = im.resize((1305, 1200), Image.Resampling.LANCZOS)
    resized.save(out_png)
    out_rgba.write_bytes(resized.tobytes())
    raw_png.unlink(missing_ok=True)

    proj_data = json.loads(tmp_meta.read_text(encoding="utf-8"))
    meta = {
        "w": resized.size[0],
        "h": resized.size[1],
        "png": str(out_png),
        "rgba": str(out_rgba),
        "field_width": proj_data["field_width"],
        "field_height": proj_data["field_height"],
        "mut_uv": proj_data["mut_uv"],
        "lig_uv": proj_data["lig_uv"],
    }
    final_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.unlink(missing_ok=True)
    print("META:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
