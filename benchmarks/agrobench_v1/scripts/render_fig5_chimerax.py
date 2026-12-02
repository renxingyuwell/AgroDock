#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render three 1:1 3D mechanistic structural panels for Fig. S5e in UCSF ChimeraX."""
from __future__ import annotations

import os

import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
MECH_REC = AGRO_V1 / "mech/receptors"
MECH_WORK = AGRO_V1 / "final_eval_outputs/agrobench_mech/work"
ASSETS_DIR = AGRO_V1 / "manuscript/figures/assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
CHIMERAX_BIN = os.environ.get("CHIMERAX_BIN", "chimerax")


def extract_single_sdf(src_sdf: Path, mode_idx: int, out_sdf: Path) -> None:
    txt = src_sdf.read_text(encoding="utf-8", errors="replace")
    blocks = [b.strip() for b in txt.split("$$$$") if b.strip()]
    assert 0 <= mode_idx < len(blocks), f"Mode {mode_idx} out of range for {src_sdf} ({len(blocks)})"
    out_sdf.write_text(blocks[mode_idx] + "\n$$$$\n", encoding="utf-8")


def prepare_pose_sdfs() -> dict:
    poses = {
        "temb_enolate":  (MECH_WORK / "m2_03_hppd_tembotrione_enolate_vs_neutral/active/gnina_modes.sdf", 0),
        "temb_neutral":  (MECH_WORK / "m2_03_hppd_tembotrione_enolate_vs_neutral/control/gnina_modes.sdf", 0),
        "methomyl_cov":  (MECH_WORK / "m3_05_dmache_methomyl_cov/agro_best_nac_pose.sdf", 0),
        "propiconazole": (MECH_WORK / "m4_09_cyp3a4_propiconazole_inhibitor/agro_best_cyp_pose.sdf", 0),
        "permethrin":    (MECH_WORK / "m4_02_cyp3a4_permethrin_som/agro_best_cyp_pose.sdf", 0),
    }
    out = {}
    for k, (src, idx) in poses.items():
        dst = ASSETS_DIR / f"fig5_pose_{k}.sdf"
        extract_single_sdf(src, idx, dst)
        out[k] = str(dst)
    return out


def build_cases(poses: dict) -> list:
    return [
        # 1. Fig. S5e left: HPPD (5YWG) bidentate metal chelation and pH 7.4 enolate switch
        {
            "key": "hppd_chelation",
            "receptor": str(MECH_REC / "hppd_5ywg.pdb"),
            "ligands": [
                {"path": poses["temb_enolate"], "style": "teal_solid"},
                {"path": poses["temb_neutral"], "style": "amber_ghost"},
            ],
            "cartoon_sel": "(#1 & protein & (#2 :< 14.5))",
            "chains_color": [("#1", "#C9D9E8")],
            "pocket_sel": "(#1 & :226,308,381,394,424)",
            "accent_cmds": [
                "show (#1 & :501@CO) atoms",
                "style (#1 & :501@CO) sphere",
                "size (#1 & :501@CO) atomRadius 0.92",
                "color (#1 & :501@CO) #B23A3E atoms",
                "transparency (#1 & :501@CO) 8 atoms",
                "hide (#1 & :374-396,220-232) cartoons",
            ],
            "view_cmds": [
                "turn y 165",
                "turn x 18",
                "turn z -10",
                "view (#1 & :501,381,424) | #2",
                "zoom 0.80",
            ],
            "anchors": {
                "Co2":    {"chain": "A", "resnum": 501, "atoms": ["CO"]},
                "His226": {"chain": "A", "resnum": 226, "atoms": ["NE2", "CE1"]},
                "His308": {"chain": "A", "resnum": 308, "atoms": ["NE2", "CE1"]},
                "Phe381": {"chain": "A", "resnum": 381, "atoms": ["CZ", "CE1"]},
                "Phe424": {"chain": "A", "resnum": 424, "atoms": ["CZ", "CE2"]},
            },
            "dist_specs": [
                {"key": "chelate1", "type": "top_n_lig_elem_to_rec", "model": 2, "lig_elem": "O", "rank": 0, "chain": "A", "resnum": 501, "rec_atom": "CO", "color": "#B23A3E"},
                {"key": "chelate2", "type": "top_n_lig_elem_to_rec", "model": 2, "lig_elem": "O", "rank": 1, "chain": "A", "resnum": 501, "rec_atom": "CO", "color": "#2F4B6E"},
            ],
        },
        # 2. Fig. S5e center: DmAChE (6XYU) catalytic triad Ser238-His480 covalent NAC (Methomyl)
        {
            "key": "dmache_nac",
            "receptor": str(MECH_REC / "dmache_6xyu.pdb"),
            "ligands": [
                {"path": poses["methomyl_cov"], "style": "teal_solid"},
            ],
            "cartoon_sel": "(#1 & protein & (#2 :< 14.5))",
            "chains_color": [("#1", "#C9D9E8")],
            "pocket_sel": "(#1 & :150,238,271,440,480)",
            "accent_cmds": [
                "show (#1 & :238,480 & ~@N,C,O) atoms",
                "style (#1 & :238,480 & ~@N,C,O) stick",
                "size (#1 & :238,480 & ~@N,C,O) stickRadius 0.14",
                "color (#1 & :238 & ~@N,C,O) #B23A3E atoms,bonds",
                "color (#1 & :480 & ~@N,C,O) #4A77A8 atoms,bonds",
                "style (#1 & :238@OG) sphere",
                "size (#1 & :238@OG) atomRadius 0.44",
                "hide (#1 & :234-242,476-484) cartoons",
            ],
            "view_cmds": [
                "turn y 35",
                "turn x 24",
                "turn z 8",
                "view (#1 & :238,480) | #2",
                "zoom 0.80",
            ],
            "anchors": {
                "Ser238": {"chain": "A", "resnum": 238, "atoms": ["OG", "CB"]},
                "His480": {"chain": "A", "resnum": 480, "atoms": ["NE2", "CE1"]},
            },
            "dist_specs": [
                {"key": "ser_nac", "type": "lig_idx_to_rec", "model": 2, "lig_atom_idx": 3, "chain": "A", "resnum": 238, "rec_atom": "OG", "color": "#B23A3E"},
            ],
        },
        # 3. Fig. S5e right: CYP3A4 (1TQN) heme-Fe azole inhibition (Propiconazole) vs pyrethroid SoM (Permethrin)
        {
            "key": "cyp3a4_metabolic",
            "receptor": str(MECH_REC / "cyp3a4_1tqn.pdb"),
            "ligands": [
                {"path": poses["propiconazole"], "style": "amber_solid"},
                {"path": poses["permethrin"],    "style": "teal_solid"},
            ],
            "cartoon_sel": "(#1 & protein & ((#2 | #3) :< 16.5))",
            "chains_color": [("#1", "#C9D9E8")],
            "pocket_sel": "(#1 & :305,309,442)",
            "accent_cmds": [
                "show (#1 & :508) atoms",
                "hide (#1 & :508 & H) atoms",
                "style (#1 & :508 & ~@FE) stick",
                "size (#1 & :508 & ~@FE) stickRadius 0.13",
                "color (#1 & :508 & C) #5E768F atoms,bonds",
                "color (#1 & :508 & N) #2B6BC4 atoms,bonds",
                "color (#1 & :508 & O) #D1494E atoms,bonds",
                "style (#1 & :508@FE) sphere",
                "size (#1 & :508@FE) atomRadius 0.88",
                "color (#1 & :508@FE) #B23A3E atoms",
                "hide (#1 & :304-312,438-446) cartoons",
            ],
            "view_cmds": [
                "turn y -65",
                "turn x 15",
                "turn z -8",
                "view (#1 & :508) | #2 | #3",
                "zoom 0.80",
            ],
            "anchors": {
                "HemeFe": {"chain": "A", "resnum": 508, "atoms": ["FE"]},
                "Cys442": {"chain": "A", "resnum": 442, "atoms": ["SG", "CB"]},
                "Ala305": {"chain": "A", "resnum": 305, "atoms": ["CB", "CA"]},
            },
            "dist_specs": [
                {"key": "azole_fe", "type": "top_n_lig_elem_to_rec", "model": 2, "lig_elem": "N", "rank": 0, "chain": "A", "resnum": 508, "rec_atom": "FE", "color": "#B23A3E"},
                {"key": "som_fe",   "type": "lig_idx_to_rec", "model": 3, "lig_atom_idx": 3, "chain": "A", "resnum": 508, "rec_atom": "FE", "color": "#2F4B6E"},
            ],
        },
    ]


def make_script(case: dict, raw_png: Path, proj_json: Path) -> str:
    cmds = [f'open "{case["receptor"]}"']
    for lig in case["ligands"]:
        cmds.append(f'open "{lig["path"]}"')

    cmds.extend([
        "windowsize 1600 1600",
        "set bgColor white",
        "camera ortho",
        "lighting soft ambientIntensity 0.72 intensity 0.58 fillIntensity 0.44",
        "lighting shadows true qualityOfShadows finer",
        "lighting depthCue false",
        "material reflectivity 0.20 specularReflectivity 0.18 exponent 32",
        "graphics silhouettes true color #738AA3 width 0.32",
        "hide #1 atoms",
        "hide #1 cartoons",
        f'show {case["cartoon_sel"]} cartoons',
        "cartoon style #1 width 1.24 thickness 0.27",
    ])
    for sel, col in case["chains_color"]:
        cmds.append(f"color {sel} {col} cartoons")
    cmds.extend([
        "transparency #1 14 cartoons",
        f'select {case["pocket_sel"]}',
        "show (sel & ~@N,C,O) atoms",
        "style sel stick",
        "size sel stickRadius 0.105",
        "color sel #7D9EC0 atoms,bonds",
        "color (sel & N) #2F5EA8 atoms,bonds",
        "color (sel & O) #C44A4E atoms,bonds",
        "color (sel & S) #C88A32 atoms,bonds",
        "transparency sel 10 atoms",
        "select clear",
    ])
    cmds.extend(case["accent_cmds"])

    for idx, lig in enumerate(case["ligands"], start=2):
        st = lig["style"]
        cmds.extend([f"show #{idx} atoms", f"hide (#{idx} & H) atoms", f"style #{idx} stick"])
        if st == "teal_solid":
            cmds.extend([
                f"size #{idx} stickRadius 0.175",
                f"color #{idx} #1E7A78 atoms,bonds",
                f"color (#{idx} & N) #2B6BC4 atoms,bonds",
                f"color (#{idx} & O) #D63E42 atoms,bonds",
                f"color (#{idx} & S) #C88A32 atoms,bonds",
                f"color (#{idx} & F) #4A77A8 atoms,bonds",
                f"color (#{idx} & Cl) #4A77A8 atoms,bonds",
                f"color (#{idx} & Br) #8C564B atoms,bonds",
            ])
        elif st == "amber_ghost":
            cmds.extend([
                f"size #{idx} stickRadius 0.145",
                f"color #{idx} #C88A32 atoms,bonds",
                f"transparency #{idx} 44 atoms",
            ])
        elif st == "amber_solid":
            cmds.extend([
                f"size #{idx} stickRadius 0.170",
                f"color #{idx} #C88A32 atoms,bonds",
                f"color (#{idx} & N) #2B6BC4 atoms,bonds",
                f"color (#{idx} & O) #D63E42 atoms,bonds",
                f"color (#{idx} & Cl) #4A77A8 atoms,bonds",
                f"transparency #{idx} 12 atoms",
            ])

    cmds.extend(case["view_cmds"])
    cmds.append(f'save "{raw_png}" width 1600 height 1600 supersample 4 transparentBackground false')

    payload = json.dumps({
        "anchors": case["anchors"],
        "dist_specs": case["dist_specs"],
        "n_ligands": len(case["ligands"]),
    }, ensure_ascii=False)
    cmds_json = json.dumps(cmds, ensure_ascii=False)

    return f"""import json
import numpy as np
from chimerax.core.commands import run

CMDS = {cmds_json}
SPEC = {payload}

for c in CMDS:
    run(session, c)

top_structs = {{m.id[0]: m for m in session.models.list() if hasattr(m, "atoms") and len(getattr(m, "id", ())) == 1}}
rec = top_structs[1]
res_map = {{}}
for r in rec.residues:
    res_map[(r.chain_id, r.number)] = r

cam = session.main_view.camera
w = float(cam.field_width)
inv_pos = cam.position.inverse()

def project_pt(pt):
    p = inv_pos * np.asarray(pt, dtype=float)
    return [round(float(0.5 + p[0] / w), 4), round(float(0.5 + p[1] / w), 4)]

dist_out = {{}}
for ds in SPEC["dist_specs"]:
    lig = top_structs[ds["model"]]
    r = res_map.get((ds["chain"], ds["resnum"]))
    if r is None:
        continue
    l_atoms = [a for a in lig.atoms if a.element.name != "H"]
    ra = None
    la = None
    if ds["type"] == "top_n_lig_elem_to_rec":
        ra = r.find_atom(ds["rec_atom"])
        cands = [a for a in l_atoms if a.element.name.upper() == ds["lig_elem"].upper()]
        cands.sort(key=lambda a: float(np.linalg.norm(np.asarray(a.scene_coord) - np.asarray(ra.scene_coord))))
        if len(cands) > ds["rank"]:
            la = cands[ds["rank"]]
    elif ds["type"] == "lig_idx_to_rec":
        ra = r.find_atom(ds["rec_atom"])
        all_lig_atoms = list(lig.atoms)
        la = all_lig_atoms[ds["lig_atom_idx"]]
    if ra is not None and la is not None:
        rc = np.asarray(ra.scene_coord, dtype=float)
        lc = np.asarray(la.scene_coord, dtype=float)
        d = float(np.linalg.norm(rc - lc))
        mid = 0.5 * (rc + lc)
        ch = ds["chain"]
        rnum = ds["resnum"]
        m_id = ds["model"]
        sel_r = f"#1/{{ch}}:{{rnum}}@{{ra.name}}"
        sel_l = f"#{{m_id}}@{{la.name}}"
        run(session, f"distance {{sel_r}} {{sel_l}}")
        run(session, f"distance style {{sel_r}} {{sel_l}} color {{ds['color']}} radius 0.06 dashes 6")
        dist_out[ds["key"]] = {{
            "uv": project_pt(mid),
            "dist_A": round(d, 2),
            "pair": f"{{ch}}:{{r.name}}{{rnum}}.{{ra.name}} - {{la.name}}",
        }}

run(session, "label delete")
run(session, r'save "{raw_png}" width 1600 height 1600 supersample 4 transparentBackground false')

anchors_out = {{}}
for name, info in SPEC["anchors"].items():
    r = res_map.get((info["chain"], info["resnum"]))
    if r is None:
        continue
    pts = []
    for an in info["atoms"]:
        a = r.find_atom(an)
        if a is not None:
            pts.append(np.asarray(a.scene_coord, dtype=float))
    if not pts:
        pts = [np.asarray(a.scene_coord, dtype=float) for a in r.atoms if a.name not in ("N", "CA", "C", "O")]
    anchors_out[name] = {{"uv": project_pt(np.mean(pts, axis=0))}}

with open(r"{proj_json}", "w", encoding="utf-8") as f:
    json.dump({{"field_width": w, "anchors": anchors_out, "dists": dist_out}}, f, indent=2)

run(session, "exit")
"""


def save_square(raw_png: Path, out_png: Path, out_rgba: Path) -> dict:
    im = Image.open(raw_png).convert("RGBA").resize((1400, 1400), Image.Resampling.LANCZOS)
    im.save(out_png)
    out_rgba.write_bytes(im.tobytes())
    return {"w": im.size[0], "h": im.size[1], "png": str(out_png), "rgba": str(out_rgba)}


def main() -> int:
    poses = prepare_pose_sdfs()
    cases = build_cases(poses)
    meta = {}
    for case in cases:
        key = case["key"]
        py_p = ASSETS_DIR / f"fig5_chimerax_{key}.py"
        raw_png = ASSETS_DIR / f"fig5_chimerax_{key}_raw.png"
        out_png = ASSETS_DIR / f"fig5_chimerax_{key}.png"
        out_rgba = ASSETS_DIR / f"fig5_chimerax_{key}.rgba"
        proj_json = ASSETS_DIR / f"fig5_chimerax_{key}_proj.json"

        py_p.write_text(make_script(case, raw_png, proj_json), encoding="utf-8")
        res = subprocess.run(["env", "DISPLAY=:1", CHIMERAX_BIN, "--offscreen", "--nogui", "--script", str(py_p)],
                             capture_output=True, text=True, check=False)
        print(f"=== ChimeraX {key} rc={res.returncode} ===")
        if res.returncode != 0 or not raw_png.exists() or not proj_json.exists():
            print(res.stdout[-1000:])
            print("STDERR:", res.stderr[-1000:])
            raise RuntimeError(f"ChimeraX failed for {key}")
        item = save_square(raw_png, out_png, out_rgba)
        item["proj"] = json.loads(proj_json.read_text(encoding="utf-8"))
        meta[key] = item
        raw_png.unlink(missing_ok=True)
        print(f"  dists: {item['proj']['dists']}")

    (ASSETS_DIR / "fig5_3d_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("ALL 3 MIST-ICE-BLUE CHIMERAX PANELS SAVED -> fig5_3d_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
