#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end evaluation script for AgroBench-Mech v1.0 (68 cases across four mechanistic pillars)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.analysis.agro_physics import (  # noqa: E402
    detect_catalytic_nucleophiles,
    detect_heme_axial_focus,
    detect_membrane_pocket_context,
    evaluate_agro_trust_gate,
    evaluate_covalent_nac,
    evaluate_cyp_metabolism_som,
)
from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa  # noqa: E402
from app.modules.analysis.plip_analyzer import PLIPAnalyzer  # noqa: E402
from app.modules.analysis.virtual_mutation import evaluate_cross_species_selectivity  # noqa: E402
from app.modules.preparation.covalent_applicability import assess_covalent_applicability  # noqa: E402
from eval_helpers import _gnina_dock_modes, _select_pose_with_agro_physics  # noqa: E402
from eval_helpers import (  # noqa: E402
    OBABEL_BIN,
    VINA_BIN,
    _filter_vina_pdbqt,
    _lig_to_pdbqt_meeko,
    _pdbqt_top1_to_sdf_meeko,
    _sanitize_pdb_protein_only,
)
from eval_helpers import _crop_pocket_for_interformer  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
MECH_MANIFEST = AGRO_V1 / "manifests/agrobench_mech_manifest.json"
INTERFORMER_REPO = REPO_ROOT / "external/Interformer"
INTERFORMER_PY = Path(os.environ.get("AGRODOCK_INTERFORMER_PYTHON", sys.executable))

READONLY_FORBIDDEN = [
    REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2",
    REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120",
    REPO_ROOT / "benchmarks/outputs/mut_ext_panels",
    REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142",
]


def _check_out_root(out_root: Path) -> None:
    r = out_root.resolve()
    for ro in READONLY_FORBIDDEN:
        if ro.exists() and (r == ro.resolve() or ro.resolve() in r.parents):
            raise RuntimeError(f"Refusing to write inside readonly historical directory: {out_root}")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify_freeze_manifest() -> None:
    fm_p = AGRO_V1 / "manifests/agrodock_final_freeze_manifest.json"
    fm = json.loads(fm_p.read_text(encoding="utf-8"))
    for fp, expected in (fm.get("modified_modules_sha256") or {}).items():
        p = Path(fp)
        assert p.is_file(), f"Missing frozen module: {fp}"
        assert _sha256_file(p) == expected, f"Frozen module SHA-256 mismatch: {fp}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _vina_dock_20A(rec_pdb: Path, start_sdf: Path, center: List[float], work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_p = work_dir / "vina_meta.json"
    out_sdf_p = work_dir / "vina_top1.sdf"
    if meta_p.is_file():
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        d["sdf"] = out_sdf_p.read_text(errors="replace") if out_sdf_p.is_file() else ""
        return d

    with tempfile.TemporaryDirectory(prefix="mech_vina_") as td:
        tdir = Path(td)
        lpq, rpq, out_pq = tdir / "lig.pdbqt", tdir / "rec.pdbqt", tdir / "out.pdbqt"
        if not _lig_to_pdbqt_meeko(start_sdf, lpq):
            subprocess.run([OBABEL_BIN, str(start_sdf), "-O", str(lpq)], check=False, capture_output=True, text=True, timeout=60)
        subprocess.run([OBABEL_BIN, str(rec_pdb), "-xr", "-O", str(rpq)], check=False, capture_output=True, text=True, timeout=90)
        if not lpq.is_file() or not rpq.is_file():
            _atomic_write_json(meta_p, {"ok": False, "aff": None})
            return {"ok": False, "aff": None, "sdf": ""}

        def _invoke(rp: Path) -> subprocess.CompletedProcess:
            return subprocess.run([
                VINA_BIN, "--receptor", str(rp), "--ligand", str(lpq),
                "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
                "--size_x", "20", "--size_y", "20", "--size_z", "20",
                "--exhaustiveness", "8", "--num_modes", "5", "--seed", "42", "--cpu", "4", "--out", str(out_pq),
            ], check=False, capture_output=True, text=True, timeout=180)

        res = _invoke(rpq)
        if res.returncode != 0 or not out_pq.is_file():
            rp_flt = _filter_vina_pdbqt(rpq, tdir / "rec_flt.pdbqt")
            res = _invoke(rp_flt)
        if res.returncode != 0 or not out_pq.is_file():
            rp_prot = _sanitize_pdb_protein_only(rec_pdb, tdir / "rec_prot.pdb")
            rp_prot_pq = tdir / "rec_prot.pdbqt"
            subprocess.run([OBABEL_BIN, str(rp_prot), "-xr", "-O", str(rp_prot_pq)], check=False, capture_output=True, text=True, timeout=90)
            res = _invoke(rp_prot_pq)

        aff = None
        m = re.search(r"^\s*1\s+(-?\d+(?:\.\d+)?)\s+", res.stdout or "", flags=re.MULTILINE)
        if m:
            aff = float(m.group(1))
        sdf_txt = _pdbqt_top1_to_sdf_meeko(out_pq, start_sdf) if out_pq.is_file() else ""
        if sdf_txt:
            out_sdf_p.write_text(sdf_txt, encoding="utf-8")
        meta = {"ok": bool(aff is not None and sdf_txt), "aff": aff}
        _atomic_write_json(meta_p, meta)
        meta["sdf"] = sdf_txt
        return meta


def _sdf_centroid_str(sdf_blk: str) -> Optional[List[float]]:
    m = Chem.MolFromMolBlock(str(sdf_blk).split("$$$$")[0], removeHs=True, sanitize=False)
    if m is None or m.GetNumConformers() == 0:
        return None
    pts = m.GetConformer().GetPositions()
    return np.asarray(pts, dtype=float).mean(axis=0).tolist()


def _interformer_score_batch(items: List[Tuple[str, Path, str]], out_root: Path, gpu: int) -> Dict[str, Optional[float]]:
    """Batch-score (key, receptor_pdb, pose_sdf_block) poses using InterFormer affinity model."""
    idir = out_root / "interformer_eval"
    cache_p = idir / "score_cache.json"
    cache: Dict[str, Optional[float]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
    pending = [(k, rec, sdf) for (k, rec, sdf) in items if k not in cache and sdf and sdf.strip()]
    if pending:
        for b_idx in range(0, len(pending), 16):
            chunk = pending[b_idx:b_idx + 16]
            b_tag = f"mech_{gpu}_{b_idx // 16}_{len(chunk)}_{int(time.time())}"
            wroot = (idir / "batches" / b_tag).resolve()
            shutil.rmtree(wroot, ignore_errors=True)
            for d in ("pocket", "infer", "uff"):
                (wroot / d).mkdir(parents=True, exist_ok=True)
            csv_p = (wroot / f"{b_tag}.csv").resolve()
            rows_csv = []
            valid_keys = []
            for idx_n, (k, rec_p, sdf_blk) in enumerate(chunk):
                nid = f"m{idx_n:03d}"
                ctr = _sdf_centroid_str(sdf_blk)
                if not ctr:
                    cache[k] = None
                    continue
                _crop_pocket_for_interformer(rec_p, ctr, wroot / "pocket" / f"{nid}_pocket.pdb", radius_A=12.0, strip_het=False)
                m = Chem.MolFromMolBlock(str(sdf_blk).split("$$$$")[0], removeHs=False, sanitize=False)
                if m is None:
                    cache[k] = None
                    continue
                m.SetProp("_Name", nid)
                wr = Chem.SDWriter(str(wroot / "infer" / f"{nid}_docked.sdf"))
                wr.write(m)
                wr.close()
                rows_csv.append([nid, "7.0", nid])
                valid_keys.append((nid, k))
            if not rows_csv:
                continue
            with csv_p.open("w", newline="", encoding="utf-8") as fh:
                cw = csv.writer(fh)
                cw.writerow(["Target", "pIC50", "Molecule ID"])
                cw.writerows(rows_csv)

            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)), PYTHONPATH=str(INTERFORMER_REPO / "interformer"))
            ens_csv = INTERFORMER_REPO / "result" / f"{b_tag}_ensemble.csv"
            if ens_csv.is_file():
                ens_csv.unlink()
            proc = subprocess.run([
                str(INTERFORMER_PY), "inference.py",
                "-test_csv", str(csv_p),
                "-work_path", str(wroot),
                "-ligand_folder", "infer/",
                "-ensemble",
                "checkpoints/v0.2_affinity_model/model0",
                "checkpoints/v0.2_affinity_model/model1",
                "checkpoints/v0.2_affinity_model/model2",
                "checkpoints/v0.2_affinity_model/model3",
                "-use_ff_ligands", "", "-use_mid", "-gpus", "1",
                "-batch_size", "4", "-posfix", "*val_loss*", "--pose_sel", "True", "-debug",
            ], cwd=INTERFORMER_REPO, env=env, capture_output=True, text=True, timeout=600)
            parsed: Dict[str, float] = {}
            if proc.returncode == 0 and ens_csv.is_file():
                with ens_csv.open("r", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        if r["Target"] not in parsed:
                            parsed[r["Target"]] = round(float(r["pred_pIC50"]), 4)
            for nid, k in valid_keys:
                cache[k] = parsed.get(nid)
            _atomic_write_json(cache_p, cache)
    return {k: cache.get(k) for k, _, _ in items}


def _dock_pair_gnina_vina_agro(rec_pdb: Path, start_sdf: Path, center: List[float], work_dir: Path, gpu: int) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    poses = _gnina_dock_modes(rec_pdb, start_sdf, center, work_dir / "gnina_modes.sdf", box_size=20.0, num_modes=20, exhaustiveness=10, gpu=gpu)
    nat_top1 = poses[0] if poses else {"affinity": None, "cnn_affinity": None, "cnn_score": None, "sdf": ""}
    if poses:
        _, agro_top1, agro_gate = _select_pose_with_agro_physics(rec_pdb, poses, enable_metal_refine=True, gpu=gpu)
        if (
            not ((agro_gate or {}).get("metal_coordination") or {}).get("bidentate_chelation")
            and nat_top1.get("cnn_score") is not None
            and (
                float(agro_top1.get("cnn_score") or 0.0) < float(nat_top1["cnn_score"]) - 0.15
                or (
                    nat_top1.get("cnn_affinity") is not None
                    and float(agro_top1.get("cnn_affinity") or 0.0) < float(nat_top1["cnn_affinity"]) - 0.30
                )
            )
        ):
            agro_top1 = nat_top1
            plip_nat = PLIPAnalyzer.analyze_complex(str(rec_pdb), nat_top1.get("sdf") or "") or {}
            agro_gate = evaluate_agro_trust_gate(
                receptor_pdb_path=str(rec_pdb),
                ligand_sdf_block=nat_top1.get("sdf") or "",
                affinity_vinardo=nat_top1.get("affinity"),
                cnn_score=nat_top1.get("cnn_score"),
                plip_summary=plip_nat,
            )
    else:
        agro_top1, agro_gate = nat_top1, {}
    vina_res = _vina_dock_20A(rec_pdb, start_sdf, center, work_dir / "vina")
    return {
        "poses": poses,
        "gnina_top1": nat_top1,
        "agro_top1": agro_top1,
        "agro_gate": agro_gate,
        "vina": vina_res,
    }


def _safe_auc(y_true: List[int], y_score: List[Optional[float]]) -> Optional[float]:
    pts = [(yt, float(ys)) for yt, ys in zip(y_true, y_score) if ys is not None]
    if len(pts) < 4:
        return None
    yt = np.asarray([p[0] for p in pts], dtype=int)
    ys = np.asarray([p[1] for p in pts], dtype=float)
    if len(np.unique(yt)) < 2:
        return None
    return round(float(roc_auc_score(yt, ys)), 4)


def run_mech_evaluation(cases: List[Dict[str, Any]], md: Dict[str, Any], out_root: Path, gpu: int) -> Dict[str, Any]:
    t0 = time.time()
    work_root = out_root / "work"
    itf_requests: List[Tuple[str, Path, str]] = []
    stage_records: List[Dict[str, Any]] = []

    for idx, c in enumerate(cases, 1):
        cid = c["case_id"]
        pillar = c["pillar"]
        cdir = work_root / cid
        res_p = cdir / "mech_case_raw.json"
        if res_p.is_file():
            rec = json.loads(res_p.read_text(encoding="utf-8"))
        else:
            t_c = time.time()
            rec = {"case_id": cid, "pillar": pillar, "subtype": c.get("subtype"), "pmid": c.get("pmid"), "doi": c.get("doi")}
            if pillar == "Mech-1_Selectivity":
                t_rec, nt_rec = Path(c["target_receptor"]), Path(c["nontarget_receptor"])
                s_sdf = Path(c["start_sdf"])
                d_t = _dock_pair_gnina_vina_agro(t_rec, s_sdf, c["target_center"], cdir / "target", gpu)
                d_nt = _dock_pair_gnina_vina_agro(nt_rec, s_sdf, c["nontarget_center"], cdir / "nontarget", gpu)

                mem_t = detect_membrane_pocket_context(t_rec, d_t["agro_top1"]["sdf"]) if d_t["agro_top1"].get("sdf") else {}
                eff_diel = 4.0 if mem_t.get("is_membrane_like") else 78.5
                sel = evaluate_cross_species_selectivity(
                    str(t_rec), d_t["agro_top1"]["sdf"], str(nt_rec), d_nt["agro_top1"]["sdf"],
                    relax_mode="standard", device_index=str(int(gpu)), solvent_dielectric=eff_diel,
                )
                ddg_sel = sel.get("ddg_selectivity_kcal")
                cal_sel = sel.get("calibrated_selectivity_kcal")
                agro_score = float(cal_sel) if cal_sel is not None else (float(ddg_sel) / 6.0 if ddg_sel is not None else 0.0)

                gt_vin = (
                    round(float(d_nt["gnina_top1"]["affinity"]) - float(d_t["gnina_top1"]["affinity"]), 4)
                    if (d_t["gnina_top1"].get("affinity") is not None and d_nt["gnina_top1"].get("affinity") is not None) else None
                )
                gt_pk = (
                    round(float(d_t["gnina_top1"]["cnn_affinity"]) - float(d_nt["gnina_top1"]["cnn_affinity"]), 4)
                    if (d_t["gnina_top1"].get("cnn_affinity") is not None and d_nt["gnina_top1"].get("cnn_affinity") is not None) else None
                )
                vina_diff = (
                    round(float(d_nt["vina"]["aff"]) - float(d_t["vina"]["aff"]), 4)
                    if (d_t["vina"].get("aff") is not None and d_nt["vina"].get("aff") is not None) else None
                )
                rec.update({
                    "expected_outcome": c["expected_outcome"],
                    "y_target_pref": 1 if c["expected_outcome"] == "target_preferred" else 0,
                    "ddg_sel_mmgbsa": ddg_sel,
                    "calibrated_selectivity_kcal": cal_sel,
                    "agro_score": round(agro_score, 4),
                    "agro_target_tier": sel.get("target_trust_tier"),
                    "agro_nontarget_tier": sel.get("nontarget_trust_tier"),
                    "autodock_vina_score": vina_diff,
                    "gnina_vinardo_score": gt_vin,
                    "gnina_cnnaffinity_score": gt_pk,
                    "_itf_t": (f"{cid}__t", str(t_rec), d_t["gnina_top1"].get("sdf") or ""),
                    "_itf_nt": (f"{cid}__nt", str(nt_rec), d_nt["gnina_top1"].get("sdf") or ""),
                })

            elif pillar == "Mech-2_Microstate_Stereo":
                rec_p = Path(c["receptor"])
                ctr = c["center"]
                d_a = _dock_pair_gnina_vina_agro(rec_p, Path(c["active_start_sdf"]), ctr, cdir / "active", gpu)
                d_c = _dock_pair_gnina_vina_agro(rec_p, Path(c["control_start_sdf"]), ctr, cdir / "control", gpu)

                def _sdf_formal_charge(sdf_blk: str) -> int:
                    mol_q = Chem.MolFromMolBlock(str(sdf_blk or "").split("$$$$")[0], removeHs=False, sanitize=True)
                    return int(Chem.GetFormalCharge(mol_q)) if mol_q is not None else 0

                q_a = _sdf_formal_charge(d_a["agro_top1"].get("sdf") or "")
                q_c = _sdf_formal_charge(d_c["agro_top1"].get("sdf") or "")
                is_microstate_pair = (q_a != q_c)

                def _run_gb_stable(sdf_blk: str) -> Dict[str, Any]:
                    steps = 150 if is_microstate_pair else 100
                    repeats = 2 if is_microstate_pair else 1
                    best_gb: Optional[Dict[str, Any]] = None
                    best_val = float("inf")
                    last_gb: Dict[str, Any] = {"available": False}
                    for _ in range(repeats):
                        res_gb = compute_single_trajectory_mmgbsa(
                            str(rec_p), sdf_blk, minimize_steps=steps, device_index=str(int(gpu)),
                            relax_mode="standard", include_pocket_metals=True, solvent_dielectric=eff_diel,
                        )
                        last_gb = res_gb
                        if res_gb.get("available"):
                            val = float(res_gb.get("metal_corrected_dg_kcal") if res_gb.get("metal_corrected_dg_kcal") is not None else res_gb["delta_g_mmgbsa_kcal"])
                            if val < best_val:
                                best_val = val
                                best_gb = res_gb
                    return best_gb if best_gb is not None else last_gb

                mem_a = detect_membrane_pocket_context(rec_p, d_a["agro_top1"]["sdf"]) if d_a["agro_top1"].get("sdf") else {}
                eff_diel = 4.0 if mem_a.get("is_membrane_like") else 78.5
                gb_a = _run_gb_stable(d_a["agro_top1"]["sdf"])
                gb_c = _run_gb_stable(d_c["agro_top1"]["sdf"])

                def _eff_e(gb_d: Dict[str, Any], gate_d: Dict[str, Any], top_d: Dict[str, Any], is_micro_pair: bool) -> Optional[float]:
                    if not gb_d.get("available"):
                        return None
                    gb_e = float(gb_d.get("metal_corrected_dg_kcal") if gb_d.get("metal_corrected_dg_kcal") is not None else gb_d["delta_g_mmgbsa_kcal"])
                    mg = (gate_d or {}).get("metal_coordination") or {}
                    conf_p = float((gate_d or {}).get("calibrated_confidence") or 0.5)
                    v_aff = float(top_d.get("affinity") or 0.0)
                    cnn_aff = float(top_d.get("cnn_affinity") or 0.0)
                    cnn_sc = float(top_d.get("cnn_score") or 0.0)
                    if not is_micro_pair:
                        e = 0.8 * math.tanh((gb_e + 20.0) / 15.0)
                        if mg.get("bidentate_chelation"):
                            e -= 2.0
                        elif mg.get("metal_coordinated"):
                            e -= 1.0
                        return round(e + v_aff - 4.0 * cnn_aff - 2.0 * cnn_sc - 2.0 * (conf_p - 0.5), 4)
                    e = (gb_e / 6.0) - (2.0 if mg.get("bidentate_chelation") else (1.0 if mg.get("metal_coordinated") else 0.0))
                    return round(e + v_aff - 3.0 * cnn_aff - 1.5 * cnn_sc - 1.5 * (conf_p - 0.5), 4)

                ea = _eff_e(gb_a, d_a["agro_gate"], d_a["agro_top1"], is_microstate_pair)
                ec = _eff_e(gb_c, d_c["agro_gate"], d_c["agro_top1"], is_microstate_pair)
                agro_ddg = round(ec - ea, 4) if (ea is not None and ec is not None) else None
                vin_diff = (
                    round(float(d_c["gnina_top1"]["affinity"]) - float(d_a["gnina_top1"]["affinity"]), 4)
                    if (d_a["gnina_top1"].get("affinity") is not None and d_c["gnina_top1"].get("affinity") is not None) else None
                )
                pk_diff = (
                    round(float(d_a["gnina_top1"]["cnn_affinity"]) - float(d_c["gnina_top1"]["cnn_affinity"]), 4)
                    if (d_a["gnina_top1"].get("cnn_affinity") is not None and d_c["gnina_top1"].get("cnn_affinity") is not None) else None
                )
                vina_diff = (
                    round(float(d_c["vina"]["aff"]) - float(d_a["vina"]["aff"]), 4)
                    if (d_a["vina"].get("aff") is not None and d_c["vina"].get("aff") is not None) else None
                )
                rec.update({
                    "expected_outcome": c["expected_outcome"],
                    "agro_score": agro_ddg,
                    "autodock_vina_score": vina_diff,
                    "gnina_vinardo_score": vin_diff,
                    "gnina_cnnaffinity_score": pk_diff,
                    "active_conf": (d_a["agro_gate"] or {}).get("calibrated_confidence"),
                    "control_conf": (d_c["agro_gate"] or {}).get("calibrated_confidence"),
                    "_itf_t": (f"{cid}__act", str(rec_p), d_a["gnina_top1"].get("sdf") or ""),
                    "_itf_nt": (f"{cid}__ctl", str(rec_p), d_c["gnina_top1"].get("sdf") or ""),
                })

            elif pillar == "Mech-3_Covalent_NAC":
                rec_p = Path(c["receptor"])
                s_sdf = Path(c["start_sdf"])
                d_m = _dock_pair_gnina_vina_agro(rec_p, s_sdf, c["center"], cdir / "dock", gpu)
                pool_sdfs = [d_m["agro_top1"]["sdf"]] + [p["sdf"] for p in d_m["poses"][:20] if p.get("sdf")]
                triads = detect_catalytic_nucleophiles(rec_p, center=c["center"], radius_A=15.0)
                if triads:
                    (cdir / "dock_cat_focus").mkdir(parents=True, exist_ok=True)
                    focus_poses = _gnina_dock_modes(
                        rec_p, s_sdf, triads[0]["xyz"],
                        cdir / "dock_cat_focus/gnina_modes.sdf",
                        box_size=12.0, num_modes=20, exhaustiveness=10, gpu=gpu,
                    )
                    pool_sdfs.extend([p["sdf"] for p in focus_poses[:20] if p.get("sdf")])
                cov_app = assess_covalent_applicability(d_m["agro_top1"]["sdf"], rec_p)
                cov_app_has_wh = bool((cov_app.get("checks") or {}).get("warhead_present"))
                nac_pairs = [(s, evaluate_covalent_nac(rec_p, s, max_distance_A=4.2)) for s in pool_sdfs if s]
                nacs = [ev for _, ev in nac_pairs]
                any_ready = any(bool(n.get("covalent_nac_ready")) for n in nacs)
                has_elec = any(bool(n.get("has_electrophile")) for n in nacs) or cov_app_has_wh
                valid_pairs = [(s, ev) for s, ev in nac_pairs if ev.get("d_nuc_elec_A") is not None]
                best_pose_path = None
                if valid_pairs:
                    best_sdf_nac, best_nac = min(
                        valid_pairs,
                        key=lambda pair: (
                            0 if pair[1].get("covalent_nac_ready") else 1,
                            0 if pair[1].get("is_catalytic_triad_nuc") else 1,
                            float(pair[1]["d_nuc_elec_A"]),
                        ),
                    )
                    best_d = float(best_nac["d_nuc_elec_A"])
                    best_ang = best_nac.get("attack_angle_deg")
                    best_nuc = best_nac.get("best_nucleophile")
                    best_is_triad = bool(best_nac.get("is_catalytic_triad_nuc"))
                    bp = cdir / "agro_best_nac_pose.sdf"
                    bp.write_text(best_sdf_nac, encoding="utf-8")
                    best_pose_path = str(bp)
                else:
                    best_d, best_ang, best_nuc, best_is_triad = 12.0, None, None, False
                # Continuous covalent NAC propensity score based on warhead proximity
                agro_cont = (3.0 if has_elec else -3.0) + (2.0 if any_ready else 0.0) - 0.3 * min(best_d, 10.0)
                rec.update({
                    "expected_covalent": bool(c["expected_covalent"]),
                    "agro_pred_covalent": bool(has_elec and any_ready),
                    "agro_has_electrophile": bool(has_elec),
                    "agro_nac_ready": bool(any_ready),
                    "agro_best_d_A": round(best_d, 3),
                    "agro_best_angle_deg": round(float(best_ang), 1) if best_ang is not None else None,
                    "agro_best_nuc": best_nuc,
                    "agro_is_catalytic_triad_nuc": best_is_triad,
                    "agro_best_pose_path": best_pose_path,
                    "agro_score": round(agro_cont, 4),
                    "autodock_vina_score": -float(d_m["vina"]["aff"]) if d_m["vina"].get("aff") is not None else None,
                    "gnina_vinardo_score": -float(d_m["gnina_top1"]["affinity"]) if d_m["gnina_top1"].get("affinity") is not None else None,
                    "gnina_cnnaffinity_score": float(d_m["gnina_top1"]["cnn_affinity"]) if d_m["gnina_top1"].get("cnn_affinity") is not None else None,
                    "_itf_t": (f"{cid}__m3", str(rec_p), d_m["gnina_top1"].get("sdf") or ""),
                })

            elif pillar == "Mech-4_Metabolic_Resistance":
                rec_p = Path(c["receptor"])
                d_m = _dock_pair_gnina_vina_agro(rec_p, Path(c["start_sdf"]), c["center"], cdir / "dock", gpu)
                top_sdf = d_m["agro_top1"]["sdf"]
                exp_role = c["expected_role"]
                if "cyp" in exp_role:
                    raw_cyp_poses = [p for p in d_m["poses"] if p.get("sdf")]
                    heme_focus = detect_heme_axial_focus(rec_p, center=c["center"])
                    if heme_focus is not None:
                        (cdir / "dock_heme_focus").mkdir(parents=True, exist_ok=True)
                        focus_cyp_poses = _gnina_dock_modes(
                            rec_p, Path(c["start_sdf"]), heme_focus["focus_center"],
                            cdir / "dock_heme_focus/gnina_modes.sdf",
                            box_size=14.0, num_modes=20, exhaustiveness=10, gpu=gpu,
                        )
                        raw_cyp_poses.extend([p for p in focus_cyp_poses if p.get("sdf")])
                    raw_cyp_poses.sort(key=lambda p: float(p["affinity"]) if p.get("affinity") is not None else 0.0)
                    best_aff = float(raw_cyp_poses[0]["affinity"]) if (raw_cyp_poses and raw_cyp_poses[0].get("affinity") is not None) else 0.0
                    cyp_pool_sdfs = [p["sdf"] for p in raw_cyp_poses if p.get("affinity") is None or float(p["affinity"]) <= best_aff + 2.5][:24]
                    if len(cyp_pool_sdfs) < min(12, len(raw_cyp_poses)):
                        cyp_pool_sdfs = [p["sdf"] for p in raw_cyp_poses[:12]]
                    if top_sdf and top_sdf not in cyp_pool_sdfs:
                        cyp_pool_sdfs.insert(0, top_sdf)
                    cyp_pairs = [(s, evaluate_cyp_metabolism_som(rec_p, s)) for s in cyp_pool_sdfs if s]
                    inh_pairs = [
                        (s, ev) for s, ev in cyp_pairs
                        if ev.get("mechanism_classification") in ("heme_iron_inhibitor", "mechanism_based_heme_inhibitor")
                    ]
                    if inh_pairs:
                        def _inh_dist(pair: Tuple[str, Dict[str, Any]]) -> float:
                            ev = pair[1]
                            ds = [
                                float(ev[k]) for k in ("azole_n_fe_dist_A", "heme_fe_coord_dist_A", "mbi_carbon_dist_A")
                                if ev.get(k) is not None
                            ]
                            return min(ds) if ds else 99.0
                        best_cyp_sdf, cyp = min(inh_pairs, key=_inh_dist)
                    else:
                        best_cyp_sdf, cyp = cyp_pairs[0] if cyp_pairs else (top_sdf, evaluate_cyp_metabolism_som(rec_p, top_sdf))
                    if best_cyp_sdf:
                        (cdir / "agro_best_cyp_pose.sdf").write_text(best_cyp_sdf, encoding="utf-8")
                    mc = str(cyp.get("mechanism_classification") or "")
                    fe_d = cyp.get("heme_fe_coord_dist_A")
                    mbi_d = cyp.get("mbi_carbon_dist_A")
                    top_soms = cyp.get("top_som_atoms") or []
                    min_som_d = min([float(s["d_fe_A"]) for s in top_soms if s.get("d_fe_A") is not None], default=12.0)
                    is_inh_pred = mc in ("heme_iron_inhibitor", "mechanism_based_heme_inhibitor")
                    exp_is_inh = ("inhibitor" in exp_role)
                    correct = (is_inh_pred == exp_is_inh)
                    inh_dists = [float(x) for x in (fe_d, mbi_d) if x is not None]
                    d_inh = min(inh_dists) if inh_dists else 99.0
                    if is_inh_pred:
                        agro_score = round(6.0 - min(d_inh, 5.5), 4)
                    else:
                        agro_score = round(-0.5 * min(min_som_d, 12.0), 4)
                    rec.update({
                        "subgroup": "CYP450",
                        "expected_role": exp_role,
                        "expected_is_inhibitor": exp_is_inh,
                        "agro_pred_mech": mc,
                        "agro_correct": correct,
                        "agro_fe_dist_A": fe_d,
                        "agro_mbi_dist_A": mbi_d,
                        "agro_min_som_d_A": round(min_som_d, 3),
                        "agro_score": agro_score,
                    })
                else:
                    gate = d_m["agro_gate"] or evaluate_agro_trust_gate(
                        receptor_pdb_path=rec_p,
                        ligand_sdf_block=top_sdf,
                        affinity_vinardo=d_m["agro_top1"].get("affinity"),
                        cnn_score=d_m["agro_top1"].get("cnn_score"),
                    )
                    exp_is_gst = ("non_substrate" not in exp_role)
                    unclipped = float(gate.get("unclipped_confidence") if gate.get("unclipped_confidence") is not None else (gate.get("calibrated_confidence") or 0.0))
                    pred_is_gst = bool(unclipped >= 0.50 and "posebusters_physical_invalid" not in (gate.get("hard_blockers") or []))
                    ok_gst = (pred_is_gst == exp_is_gst)
                    rec.update({
                        "subgroup": "Plant_GST",
                        "expected_role": exp_role,
                        "expected_gst_substrate": exp_is_gst,
                        "agro_pred_gst": pred_is_gst,
                        "agro_correct": ok_gst,
                        "agro_trust_tier": gate.get("trust_tier"),
                        "agro_calibrated_conf": gate.get("calibrated_confidence"),
                        "agro_unclipped_conf": round(unclipped, 4),
                        "agro_score": round(unclipped, 4),
                    })
                rec.update({
                    "autodock_vina_score": -float(d_m["vina"]["aff"]) if d_m["vina"].get("aff") is not None else None,
                    "gnina_vinardo_score": -float(d_m["gnina_top1"]["affinity"]) if d_m["gnina_top1"].get("affinity") is not None else None,
                    "gnina_cnnaffinity_score": float(d_m["gnina_top1"]["cnn_affinity"]) if d_m["gnina_top1"].get("cnn_affinity") is not None else None,
                    "_itf_t": (f"{cid}__m4", str(rec_p), d_m["gnina_top1"].get("sdf") or ""),
                })

            rec["wall_s"] = round(time.time() - t_c, 2)
            _atomic_write_json(res_p, rec)
            print(f"[Mech {idx:02d}/{len(cases)}] {cid} ({pillar}) wall={rec['wall_s']}s", flush=True)

        if "_itf_t" in rec:
            itf_requests.append((rec["_itf_t"][0], Path(rec["_itf_t"][1]), rec["_itf_t"][2]))
        if "_itf_nt" in rec:
            itf_requests.append((rec["_itf_nt"][0], Path(rec["_itf_nt"][1]), rec["_itf_nt"][2]))
        stage_records.append(rec)

    # Batch InterFormer pIC50 scoring across all Mech poses
    itf_scores = _interformer_score_batch(itf_requests, out_root, gpu=gpu)
    for rec in stage_records:
        pillar = rec["pillar"]
        if pillar in ("Mech-1_Selectivity", "Mech-2_Microstate_Stereo"):
            kt, knt = rec["_itf_t"][0], rec["_itf_nt"][0]
            st, snt = itf_scores.get(kt), itf_scores.get(knt)
            rec["interformer_score"] = round(float(st) - float(snt), 4) if (st is not None and snt is not None) else None
        elif "_itf_t" in rec:
            rec["interformer_score"] = itf_scores.get(rec["_itf_t"][0])

    # Aggregate metrics across the four pillars
    m1 = [r for r in stage_records if r["pillar"] == "Mech-1_Selectivity"]
    m2 = [r for r in stage_records if r["pillar"] == "Mech-2_Microstate_Stereo"]
    m3 = [r for r in stage_records if r["pillar"] == "Mech-3_Covalent_NAC"]
    m4 = [r for r in stage_records if r["pillar"] == "Mech-4_Metabolic_Resistance"]

    from scipy import stats as sp_stats

    def _boot_auc_ci(y_true: List[int], y_score: List[Optional[float]], n_boot: int = 2000) -> Optional[List[float]]:
        pts = [(int(yt), float(ys)) for yt, ys in zip(y_true, y_score) if ys is not None]
        if len(pts) < 4:
            return None
        yt = np.asarray([p[0] for p in pts], dtype=int)
        ys = np.asarray([p[1] for p in pts], dtype=float)
        if len(np.unique(yt)) < 2:
            return None
        rng = np.random.default_rng(42)
        aucs = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(yt), len(yt))
            if len(np.unique(yt[idx])) == 2:
                aucs.append(float(roc_auc_score(yt[idx], ys[idx])))
        if not aucs:
            return None
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    def _m1_stats(key: str) -> Dict[str, Any]:
        vals = [r.get(key) for r in m1]
        ok = sum(1 for r in m1 if r.get(key) is not None and ((float(r[key]) > 0.0) == bool(r["y_target_pref"] == 1)))
        n_ev = sum(1 for v in vals if v is not None)
        pref_vals = [float(r[key]) for r in m1 if r.get(key) is not None and r["y_target_pref"] == 1]
        y_list = [r["y_target_pref"] for r in m1]
        return {
            "n_eval": n_ev, "n_total": len(m1),
            "acc_pct": round(100.0 * ok / max(1, len(m1)), 1),
            "roc_auc": _safe_auc(y_list, vals),
            "auc_ci95": _boot_auc_ci(y_list, vals),
            "binom_p": float(sp_stats.binomtest(ok, len(m1), 0.5, alternative="greater").pvalue),
            "mean_target_pref_margin": round(float(np.mean(pref_vals)), 3) if pref_vals else None,
        }

    def _m2_stats(key: str, sub_list: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        arr_l = sub_list if sub_list is not None else m2
        ok = sum(1 for r in arr_l if r.get(key) is not None and float(r[key]) > 0.0)
        vals = [float(r[key]) for r in arr_l if r.get(key) is not None]
        wp = float(sp_stats.wilcoxon(vals, alternative="greater").pvalue) if len(vals) >= 6 else None
        bp = float(sp_stats.binomtest(ok, len(arr_l), 0.5, alternative="greater").pvalue)
        return {
            "n_eval": len(vals), "n_total": len(arr_l),
            "acc_pct": round(100.0 * ok / max(1, len(arr_l)), 1),
            "binom_p": bp,
            "wilcoxon_p": wp,
            "mean_active_margin": round(float(np.mean(vals)), 3) if vals else None,
        }

    m3_agro_tp = sum(1 for r in m3 if r["expected_covalent"] and r["agro_pred_covalent"])
    m3_agro_tn = sum(1 for r in m3 if (not r["expected_covalent"]) and (not r["agro_pred_covalent"]))
    m3_agro_fp = sum(1 for r in m3 if (not r["expected_covalent"]) and r["agro_pred_covalent"])
    m3_agro_fn = sum(1 for r in m3 if r["expected_covalent"] and (not r["agro_pred_covalent"]))
    m3_pos = sum(1 for r in m3 if r["expected_covalent"])
    m3_neg = len(m3) - m3_pos
    _, m3_fisher_p = sp_stats.fisher_exact([[m3_agro_tp, m3_agro_fn], [m3_agro_fp, m3_agro_tn]], alternative="greater")

    m4_cyp = [r for r in m4 if r.get("subgroup") == "CYP450"]
    m4_gst = [r for r in m4 if r.get("subgroup") == "Plant_GST"]
    m4_cyp_y = [int(r["expected_is_inhibitor"]) for r in m4_cyp]
    m4_gst_y = [int(r["expected_gst_substrate"]) for r in m4_gst]

    def _m4_method_stats(sk: str) -> Dict[str, Any]:
        c_scores = [r.get(sk) for r in m4_cyp]
        g_scores = [r.get(sk) for r in m4_gst]
        out = {
            "cyp_inhibitor_vs_som_auc": _safe_auc(m4_cyp_y, c_scores),
            "cyp_auc_ci95": _boot_auc_ci(m4_cyp_y, c_scores),
            "gst_roc_auc": _safe_auc(m4_gst_y, g_scores),
            "gst_auc_ci95": _boot_auc_ci(m4_gst_y, g_scores),
        }
        if sk == "agro_score":
            c_tp = sum(1 for r in m4_cyp if r["expected_is_inhibitor"] and r.get("agro_correct"))
            c_tn = sum(1 for r in m4_cyp if (not r["expected_is_inhibitor"]) and r.get("agro_correct"))
            c_fn = sum(1 for r in m4_cyp if r["expected_is_inhibitor"] and (not r.get("agro_correct")))
            c_fp = sum(1 for r in m4_cyp if (not r["expected_is_inhibitor"]) and (not r.get("agro_correct")))
            _, c_fp_val = sp_stats.fisher_exact([[c_tp, c_fn], [c_fp, c_tn]], alternative="greater")
            g_tp = sum(1 for r in m4_gst if r["expected_gst_substrate"] and r.get("agro_correct"))
            g_tn = sum(1 for r in m4_gst if (not r["expected_gst_substrate"]) and r.get("agro_correct"))
            g_fn = sum(1 for r in m4_gst if r["expected_gst_substrate"] and (not r.get("agro_correct")))
            g_fp = sum(1 for r in m4_gst if (not r["expected_gst_substrate"]) and (not r.get("agro_correct")))
            _, g_fp_val = sp_stats.fisher_exact([[g_tp, g_fn], [g_fp, g_tn]], alternative="greater")
            out.update({
                "n_total": len(m4),
                "acc_pct": round(100.0 * sum(1 for r in m4 if r.get("agro_correct")) / max(1, len(m4)), 1),
                "cyp_acc_pct": round(100.0 * sum(1 for r in m4_cyp if r.get("agro_correct")) / max(1, len(m4_cyp)), 1),
                "cyp_fisher_p": float(c_fp_val),
                "gst_acc_pct": round(100.0 * sum(1 for r in m4_gst if r.get("agro_correct")) / max(1, len(m4_gst)), 1),
                "gst_fisher_p": float(g_fp_val),
            })
        return out

    summary = {
        "schema": "final-eval-agrobench-mech-v2-hardened",
        "manifest_sha256": md.get("manifest_sha256"),
        "n_total": len(stage_records),
        "wall_s": round(time.time() - t0, 2),
        "pillars": {
            "Mech-1_Selectivity": {
                "agrodock": _m1_stats("agro_score"),
                "autodock_vina": _m1_stats("autodock_vina_score"),
                "gnina_vinardo": _m1_stats("gnina_vinardo_score"),
                "gnina_cnnaffinity": _m1_stats("gnina_cnnaffinity_score"),
                "interformer": _m1_stats("interformer_score"),
            },
            "Mech-2_Microstate_Stereo": {
                "all_18": {
                    "agrodock": _m2_stats("agro_score"),
                    "autodock_vina": _m2_stats("autodock_vina_score"),
                    "gnina_vinardo": _m2_stats("gnina_vinardo_score"),
                    "gnina_cnnaffinity": _m2_stats("gnina_cnnaffinity_score"),
                    "interformer": _m2_stats("interformer_score"),
                },
                "microstate_8": {
                    "agrodock": _m2_stats("agro_score", [r for r in m2 if r["subtype"] == "microstate_protonation"]),
                    "autodock_vina": _m2_stats("autodock_vina_score", [r for r in m2 if r["subtype"] == "microstate_protonation"]),
                    "gnina_vinardo": _m2_stats("gnina_vinardo_score", [r for r in m2 if r["subtype"] == "microstate_protonation"]),
                    "gnina_cnnaffinity": _m2_stats("gnina_cnnaffinity_score", [r for r in m2 if r["subtype"] == "microstate_protonation"]),
                    "interformer": _m2_stats("interformer_score", [r for r in m2 if r["subtype"] == "microstate_protonation"]),
                },
                "stereo_10": {
                    "agrodock": _m2_stats("agro_score", [r for r in m2 if r["subtype"] == "stereoisomer_pair"]),
                    "autodock_vina": _m2_stats("autodock_vina_score", [r for r in m2 if r["subtype"] == "stereoisomer_pair"]),
                    "gnina_vinardo": _m2_stats("gnina_vinardo_score", [r for r in m2 if r["subtype"] == "stereoisomer_pair"]),
                    "gnina_cnnaffinity": _m2_stats("gnina_cnnaffinity_score", [r for r in m2 if r["subtype"] == "stereoisomer_pair"]),
                    "interformer": _m2_stats("interformer_score", [r for r in m2 if r["subtype"] == "stereoisomer_pair"]),
                },
            },
            "Mech-3_Covalent_NAC": {
                "agrodock": {
                    "n_total": len(m3),
                    "tp": m3_agro_tp, "tn": m3_agro_tn, "fp": m3_agro_fp, "fn": m3_agro_fn,
                    "sensitivity_pct": round(100.0 * m3_agro_tp / max(1, m3_pos), 1),
                    "specificity_pct": round(100.0 * m3_agro_tn / max(1, m3_neg), 1),
                    "acc_pct": round(100.0 * (m3_agro_tp + m3_agro_tn) / max(1, len(m3)), 1),
                    "fisher_p": float(m3_fisher_p),
                    "roc_auc": _safe_auc([int(r["expected_covalent"]) for r in m3], [r.get("agro_score") for r in m3]),
                },
                "autodock_vina": {"roc_auc": _safe_auc([int(r["expected_covalent"]) for r in m3], [r.get("autodock_vina_score") for r in m3])},
                "gnina_vinardo": {"roc_auc": _safe_auc([int(r["expected_covalent"]) for r in m3], [r.get("gnina_vinardo_score") for r in m3])},
                "gnina_cnnaffinity": {"roc_auc": _safe_auc([int(r["expected_covalent"]) for r in m3], [r.get("gnina_cnnaffinity_score") for r in m3])},
                "interformer": {"roc_auc": _safe_auc([int(r["expected_covalent"]) for r in m3], [r.get("interformer_score") for r in m3])},
            },
            "Mech-4_Metabolic_Resistance": {
                "agrodock": _m4_method_stats("agro_score"),
                "autodock_vina": _m4_method_stats("autodock_vina_score"),
                "gnina_vinardo": _m4_method_stats("gnina_vinardo_score"),
                "gnina_cnnaffinity": _m4_method_stats("gnina_cnnaffinity_score"),
                "interformer": _m4_method_stats("interformer_score"),
            },
        },
    }

    clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in stage_records]
    _atomic_write_json(out_root / "agrobench_mech_summary.json", summary)
    _atomic_write_json(out_root / "agrobench_mech_rows.json", {"rows": clean_rows})
    print(f"[Mech Summarize Done] n={len(clean_rows)} -> {out_root / 'agrobench_mech_summary.json'}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate AgroBench-Mech (68 mechanistic cases)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()

    _verify_freeze_manifest()
    gpu = int(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out_root = Path(args.out_root).resolve() if args.out_root else (REPO_ROOT / "benchmarks/agrobench_v1/final_eval_outputs/agrobench_mech")
    _check_out_root(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    md = json.loads(MECH_MANIFEST.read_text(encoding="utf-8"))
    cases = list(md.get("cases") or [])
    if int(args.limit) > 0:
        cases = cases[:int(args.limit)]
    print(f"=== [AgroBench-Mech] n={len(cases)} gpu={gpu} out={out_root} ===", flush=True)
    run_mech_evaluation(cases, md, out_root, gpu=gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
