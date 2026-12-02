#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark AgroDock-Fast pose accuracy and Fast/Standard/Pro mutation wall-clock timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
RELEASE_DIR = REPO_ROOT / "review_outputs/2026-11-02-r2-closure/versions/rc-route-r116-release"
OUT_ROOT = AGRO_V1 / "final_eval_outputs/ablation_tiers/fast_and_mut_timing"

READONLY_FORBIDDEN = [
    REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2",
    REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120",
    REPO_ROOT / "benchmarks/outputs/mut_ext_panels",
    REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142",
]

# Configure deterministic Fast-tier binary environment variables
os.environ.setdefault("AGRODOCK_GNINA_BIN", "/usr/local/bin/gnina")
os.environ.setdefault("AGRODOCK_VALIDATION_PYTHON", str(BACKEND_DIR / ".venvs/validation/bin/python"))
os.environ.setdefault("AGRODOCK_REQUIRE_GLUE60", "1")
os.environ.setdefault("AGRODOCK_GLUE60_VINA", str(RELEASE_DIR / "bin/vina-glue60/vina"))
os.environ.setdefault("AGRODOCK_GLUE60_SHA256", "1eebd4fdc263bd9e394fbd6ae1581b0d6afabdd06040674e249f4a8e9b3938f6")
os.environ.setdefault("AGRODOCK_CACHE_DIR", str(OUT_ROOT / "isolated_cache"))
os.environ.setdefault("AGRODOCK_SITE_CACHE_DIR", str(OUT_ROOT / "isolated_site_cache"))

from app.modules.analysis.agro_physics import evaluate_agro_trust_gate  # noqa: E402
from app.modules.analysis.evolutionary_catalytic_axis import (  # noqa: E402
    compute_esm2_zero_shot_constraint,
    detect_catalytic_geometry_disruption,
)
from app.modules.analysis.virtual_mutation import (  # noqa: E402
    _gnina_score_only,
    _heavy_atom_min_distances,
    compute_calibrated_mutation_scores,
)
from app.services.agrodock_fast_pipeline import run_agrodock_fast_docking  # noqa: E402
from app.services.docking_service import DockingConfig  # noqa: E402
from benchmarks.agrobench_v1.scripts.eval_agrobench_mut_suite import _load_boltz2_pair_features, _safe_name  # noqa: E402
from benchmarks.agrobench_v1.scripts.eval_blind_pose_suite import (  # noqa: E402
    _bootstrap_ci,
    _calc_min_copy_rmsd,
    _eval_pb_cached_detail,
    _exact_mcnemar,
    _load_systems,
)
from eval_helpers import _select_shard  # noqa: E402


def _assert_safe_dir(p: Path) -> None:
    rp = p.resolve()
    for ro in READONLY_FORBIDDEN:
        if ro.exists() and (rp == ro.resolve() or ro.resolve() in rp.parents):
            raise RuntimeError(f"Refusing to write inside readonly historical directory: {p}")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _pick_delivered_pose(res: Any) -> Tuple[Any, float, bool]:
    rd = getattr(res, "research_decision", None) or {}
    poses = list(getattr(res, "poses", None) or [])
    del_cid = rd.get("delivery_candidate_id") or rd.get("primary_candidate_id")
    pri = next(
        (p for p in poses if (getattr(p, "interaction_summary", None) or {}).get("research_candidate_id") == del_cid),
        poses[0] if poses else None,
    )
    cnn = 0.0
    if pri is not None:
        ps = getattr(pri, "interaction_summary", None) or {}
        try:
            cnn = float(ps.get("cnn_pose_score") or ps.get("cnn_score") or 0.0)
        except (TypeError, ValueError):
            cnn = 0.0
    rule_d = rd.get("native_selection_trigger") == "same_box_dominant_cnn_pose_qualified"
    return pri, cnn, rule_d


def run_pose_fast_dataset(dataset: str, gpu: int, shard: str, limit: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu))
    _assert_safe_dir(OUT_ROOT)
    _, systems, _ = _load_systems(dataset, limit=limit)
    case_dir = OUT_ROOT / "pose_fast_v3" / dataset / "per_case"
    case_dir.mkdir(parents=True, exist_ok=True)

    shard_systems = _select_shard(systems, shard, mode="even_odd") if shard else systems
    pending = [s for s in shard_systems if not (case_dir / f"{s['case_id']}.json").is_file()]
    print(f"[Pose-Fast-v2 {dataset} GPU{gpu} shard={shard or 'all'}] pending={len(pending)}/{len(systems)}", flush=True)

    for idx, item in enumerate(pending, 1):
        cid = item["case_id"]
        out_p = case_dir / f"{cid}.json"
        if out_p.is_file():
            continue

        rec_path = str(item["receptor"])
        start_sdf = str(item["start_sdf"])
        work_dir = OUT_ROOT / "pose_fast_v3" / dataset / "work" / cid
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        cfg = DockingConfig(
            center_x=0.0, center_y=0.0, center_z=0.0,
            size_x=26.0, size_y=26.0, size_z=26.0,
            seed=42, num_modes=20, docking_mode="research",
            binding_evidence="unknown",
        )
        fast_out = run_agrodock_fast_docking(
            receptor_path=rec_path,
            start_sdf_path=start_sdf,
            work_dir=work_dir,
            config=cfg,
            input_kind="sdf",
            force_cpu=False,
        )
        best_res = fast_out["best_result"]
        best_run = fast_out["best_run"]
        best_pri = best_run["primary"]
        agro_gate = fast_out.get("agro_gate") or {}
        top_sdf = str(getattr(best_pri, "sdf_content", "") or "")
        pool_poses = [
            {
                "mode": getattr(p, "mode", None),
                "affinity": getattr(p, "affinity", None),
                "sdf_content": getattr(p, "sdf_content", ""),
                "interaction_summary": getattr(p, "interaction_summary", None) or {},
            }
            for p in list(getattr(best_res, "poses", None) or [])[:20]
        ]

        wall_s = round(time.time() - t0, 3)
        rec_out = {
            "case_id": cid,
            "tier": "fast",
            "wall_s": wall_s,
            "n_boxes_searched": int(fast_out["n_boxes_searched"]),
            "rule_d_promoted": bool(fast_out["rule_d_promoted"]),
            "pb_local_repaired": bool(fast_out["pb_local_repaired"]),
            "delivery_status": (best_res.research_decision or {}).get("delivery_status"),
            "winning_box_center": fast_out["winning_box_center"],
            "trust_tier": agro_gate.get("trust_tier"),
            "calibrated_confidence": agro_gate.get("calibrated_confidence"),
            "agro_ciq": (agro_gate.get("agro_ciq") or {}).get("agro_ciq_score"),
            "top_affinity": getattr(best_pri, "affinity", None),
            "top_cnn_score": float(best_run.get("cnn_score") or 0.0),
            "sdf_block": top_sdf,
            "pool_poses": pool_poses,
        }
        _atomic_write_json(out_p, rec_out)
        print(
            f"[Fast-v2 {dataset} GPU{gpu} {idx:03d}/{len(pending)}] {cid}: "
            f"wall={wall_s}s boxes={rec_out['n_boxes_searched']} pb_rep={rec_out['pb_local_repaired']} cnn={rec_out['top_cnn_score']:.3f}",
            flush=True,
        )


def _deterministic_sample(items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    if len(items) <= k:
        return list(items)
    step = len(items) / float(k)
    return [items[int(i * step)] for i in range(k)]


def run_cpu_pc_timing() -> Dict[str, Any]:
    """Measure single-process CPU-only wall-clock timing on 20 pose and 20 mutation cases."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["AGRODOCK_FAST_CPU"] = "1"
    _assert_safe_dir(OUT_ROOT)

    pose_records: List[Dict[str, Any]] = []
    cpu_pose_dir = OUT_ROOT / "cpu_pc_pose_v3"
    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        picked = _deterministic_sample(systems, 10)
        ds_out = cpu_pose_dir / ds
        ds_out.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(picked, 1):
            cid = item["case_id"]
            rec_p = ds_out / f"{cid}.json"
            if rec_p.is_file():
                pose_records.append(json.loads(rec_p.read_text(encoding="utf-8")))
                continue
            work_dir = ds_out / "work" / cid
            work_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            cfg = DockingConfig(
                center_x=0.0, center_y=0.0, center_z=0.0,
                size_x=26.0, size_y=26.0, size_z=26.0,
                seed=42, num_modes=20, docking_mode="research",
                binding_evidence="unknown",
            )
            fast_out = run_agrodock_fast_docking(
                receptor_path=str(item["receptor"]),
                start_sdf_path=str(item["start_sdf"]),
                work_dir=work_dir,
                config=cfg,
                input_kind="sdf",
                force_cpu=True,
            )
            wall_s = round(time.time() - t0, 2)
            pri = fast_out["best_run"]["primary"]
            top_sdf = str(getattr(pri, "sdf_content", "") or "")
            ref_mols = [m for m in Chem.SDMolSupplier(str(item["reference_copies_sdf"]), removeHs=True, sanitize=True) if m is not None]
            rmsd = _calc_min_copy_rmsd(top_sdf, ref_mols)
            pv, _ = _eval_pb_cached_detail(Path(item["clean_receptor"]), top_sdf, Path(item["start_sdf"]), work_dir / "pb")
            rec = {
                "dataset": ds,
                "case_id": cid,
                "wall_s": wall_s,
                "n_boxes": int(fast_out["n_boxes_searched"]),
                "use_cpu_two_stage": bool(fast_out["use_cpu_two_stage"]),
                "rmsd": rmsd,
                "pb_valid": bool(pv),
                "hit": bool(rmsd is not None and rmsd < 2.0 and pv),
            }
            _atomic_write_json(rec_p, rec)
            pose_records.append(rec)
            print(f"[CPU-PC Pose {ds} {idx:02d}/10] {cid}: wall={wall_s}s boxes={rec['n_boxes']} hit={rec['hit']}", flush=True)

    # CPU-only wall-clock timing for 20 mutation pairs
    md = json.loads((AGRO_V1 / "manifests/agrobench_mut_manifest.json").read_text(encoding="utf-8"))
    test_muts = [c for c in md["cases"] if c["split"] != "dev"]
    picked_muts = _deterministic_sample(test_muts, 20)
    mut_cpu_dir = OUT_ROOT / "cpu_pc_mut"
    mut_cpu_dir.mkdir(parents=True, exist_ok=True)
    mut_walls: List[float] = []
    for idx, c in enumerate(picked_muts, 1):
        res = _run_mut_fast_or_standard_worker((c, "fast", str(OUT_ROOT / "isolated_cache_mut_cpu"), str(mut_cpu_dir)))
        mut_walls.append(float(res["wall_s"]))
        if idx % 5 == 0:
            print(f"[CPU-PC Mut {idx:02d}/20] {c['pair_id']}: wall={res['wall_s']}s", flush=True)

    pose_walls = [float(r["wall_s"]) for r in pose_records]
    cpu_summary = {
        "n_pose": len(pose_records),
        "cpu_cores": os.cpu_count(),
        "pose_median_wall_s": round(float(statistics.median(pose_walls)), 2) if pose_walls else None,
        "pose_mean_wall_s": round(float(statistics.mean(pose_walls)), 2) if pose_walls else None,
        "pose_hit_n": sum(1 for r in pose_records if r["hit"]),
        "n_mut": len(mut_walls),
        "mut_median_wall_s": round(float(statistics.median(mut_walls)), 3) if mut_walls else None,
        "mut_mean_wall_s": round(float(statistics.mean(mut_walls)), 3) if mut_walls else None,
        "pose_records": pose_records,
    }
    _atomic_write_json(OUT_ROOT / "cpu_pc_timing.json", cpu_summary)
    print("[CPU PC Timing Summary]", json.dumps({k: v for k, v in cpu_summary.items() if k != "pose_records"}, ensure_ascii=False, indent=2), flush=True)
    return cpu_summary


def _eval_pb_job(args: Tuple[str, str, str, str, str]) -> Tuple[str, bool, List[str]]:
    cid, rec_s, sdf_blk, start_s, work_s = args
    pv, fl = _eval_pb_cached_detail(Path(rec_s), sdf_blk, Path(start_s), Path(work_s))
    return cid, pv, fl


def eval_pose_fast_summary(limit: int) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"schema": "agrodock-fast-pose-eval-v1", "datasets": {}}
    main_eval_root = AGRO_V1 / "final_eval_outputs"
    pb_eval_root = OUT_ROOT / "pose_fast_pb_eval_v3"
    all_wall: List[float] = []
    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=limit)
        case_dir = OUT_ROOT / "pose_fast_v3" / ds / "per_case"
        # Load Pro per-case records for paired McNemar comparison if present
        prev_eval_p = main_eval_root / ds / f"{ds}_rows.json"
        if not prev_eval_p.is_file():
            prev_eval_p = main_eval_root / ds / f"{ds}_per_case.json"
        prev_map: Dict[str, Dict[str, Any]] = {}
        if prev_eval_p.is_file():
            raw_prev = json.loads(prev_eval_p.read_text(encoding="utf-8"))
            rows_prev = raw_prev.get("rows") if isinstance(raw_prev, dict) else raw_prev
            if isinstance(rows_prev, dict):
                rows_prev = list(rows_prev.values())
            for pr in (rows_prev or []):
                if isinstance(pr, dict) and "case_id" in pr:
                    prev_map[str(pr["case_id"])] = pr

        pb_jobs = []
        fast_map: Dict[str, Dict[str, Any]] = {}
        for item in systems:
            cid = item["case_id"]
            fp = case_dir / f"{cid}.json"
            if not fp.is_file():
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            fast_map[cid] = d
            pb_jobs.append((cid, str(item["clean_receptor"]), str(d.get("sdf_block") or ""), str(item["start_sdf"]), str(pb_eval_root / ds / cid)))

        pb_res: Dict[str, Tuple[bool, List[str]]] = {}
        if pb_jobs:
            with ProcessPoolExecutor(max_workers=8) as ex:
                for cid, pv, fl in ex.map(_eval_pb_job, pb_jobs):
                    pb_res[cid] = (pv, fl)

        rows: List[Dict[str, Any]] = []
        ds_walls: List[float] = []
        fast_hits: List[bool] = []
        vina_hits: List[bool] = []
        gnina_hits: List[bool] = []
        boltz2_hits: List[bool] = []
        pro_hits: List[bool] = []
        rmsds: List[float] = []
        pbs: List[bool] = []
        for item in systems:
            cid = item["case_id"]
            if cid not in fast_map:
                continue
            d = fast_map[cid]
            ref_mols = [m for m in Chem.SDMolSupplier(str(item["reference_copies_sdf"]), removeHs=True, sanitize=True) if m is not None]
            rmsd = _calc_min_copy_rmsd(str(d.get("sdf_block") or ""), ref_mols)
            pv, fl = pb_res.get(cid, (False, ["not_evaluated"]))
            hit = bool(rmsd is not None and rmsd < 2.0 and pv)
            w = float(d.get("wall_s") or 0.0)
            ds_walls.append(w)
            all_wall.append(w)
            fast_hits.append(hit)
            pbs.append(pv)
            if rmsd is not None:
                rmsds.append(rmsd)
            pr = prev_map.get(cid) or {}
            if "autodock_vina_hit" in pr:
                vina_hits.append(bool(pr["autodock_vina_hit"]))
            if "st_gnina_hit" in pr:
                gnina_hits.append(bool(pr["st_gnina_hit"]))
            if "boltz2_hit" in pr:
                boltz2_hits.append(bool(pr["boltz2_hit"]))
            if "agrodock_hit" in pr:
                pro_hits.append(bool(pr["agrodock_hit"]))
            rows.append({
                "case_id": cid,
                "domain": item.get("domain"),
                "wall_s": w,
                "n_boxes_searched": d.get("n_boxes_searched"),
                "rule_d_promoted": d.get("rule_d_promoted"),
                "pb_local_repaired": d.get("pb_local_repaired"),
                "rmsd": rmsd,
                "pb_valid": pv,
                "hit": hit,
            })

        n = len(rows)
        n_hit = sum(fast_hits)
        n_pb = sum(pbs)
        mcn_vina = _exact_mcnemar(fast_hits, vina_hits) if len(vina_hits) == n and n > 0 else None
        mcn_gnina = _exact_mcnemar(fast_hits, gnina_hits) if len(gnina_hits) == n and n > 0 else None
        mcn_boltz = _exact_mcnemar(boltz2_hits, fast_hits) if len(boltz2_hits) == n and n > 0 else None
        mcn_pro = _exact_mcnemar(pro_hits, fast_hits) if len(pro_hits) == n and n > 0 else None
        summary["datasets"][ds] = {
            "n_total": len(systems),
            "n_evaluated": n,
            "top1_hit_n": n_hit,
            "top1_hit_pct": round(100.0 * n_hit / max(1, n), 1),
            "top1_hit_ci95_pct": _bootstrap_ci(fast_hits),
            "pb_valid_n": n_pb,
            "pb_valid_pct": round(100.0 * n_pb / max(1, n), 1),
            "median_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
            "pose_median_wall_s": round(float(statistics.median(ds_walls)), 2) if ds_walls else None,
            "pose_mean_wall_s": round(float(statistics.mean(ds_walls)), 2) if ds_walls else None,
            "mcnemar_fast_vs_vina": mcn_vina,
            "mcnemar_fast_vs_st_gnina": mcn_gnina,
            "mcnemar_boltz2_vs_fast": mcn_boltz,
            "mcnemar_pro_vs_fast": mcn_pro,
        }
        _atomic_write_json(OUT_ROOT / "pose_fast_v3" / ds / f"{ds}_fast_per_case.json", rows)

    summary["overall_pose_median_wall_s"] = round(float(statistics.median(all_wall)), 2) if all_wall else None
    summary["overall_pose_mean_wall_s"] = round(float(statistics.mean(all_wall)), 2) if all_wall else None
    summary["overall_n_evaluated"] = len(all_wall)
    cpu_p = OUT_ROOT / "cpu_pc_timing.json"
    if cpu_p.is_file():
        summary["cpu_pc_profile"] = json.loads(cpu_p.read_text(encoding="utf-8"))
    _atomic_write_json(OUT_ROOT / "fast_pose_summary.json", summary)
    print("[Fast Pose Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def _compute_mut_metrics(rows: List[Dict[str, Any]], score_key: str) -> Dict[str, Any]:
    valid = [r for r in rows if r.get(score_key) is not None]
    y = np.asarray([int(r["y_binary"]) for r in valid], dtype=int)
    x = np.asarray([float(r[score_key]) for r in valid], dtype=float)
    ws = [float(r["wall_s"]) for r in valid if r.get("wall_s") is not None]
    auc = round(float(roc_auc_score(y, x)), 4) if len(np.unique(y)) >= 2 else None
    pr_auc = round(float(average_precision_score(y, x)), 4) if len(np.unique(y)) >= 2 else None
    return {
        "n_eval": len(valid),
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "mut_median_wall_s": round(float(statistics.median(ws)), 3) if ws else None,
        "mut_mean_wall_s": round(float(statistics.mean(ws)), 3) if ws else None,
    }


def _run_mut_fast_or_standard_worker(task: Tuple[Dict[str, Any], str, str, str]) -> Dict[str, Any]:
    c, mode, cache_dir_s, mut_root_s = task
    pid = c["pair_id"]
    spid = _safe_name(pid)
    out_p = Path(mut_root_s) / mode / f"{spid}.json"
    if out_p.is_file():
        cached = json.loads(out_p.read_text(encoding="utf-8"))
        cached["y_binary"] = int(c["y_binary"])
        return cached

    os.environ["AGRODOCK_CACHE_DIR"] = cache_dir_s
    t0 = time.time()
    wt_pdb = Path(c["wt_pdb"])
    mut_pdb = Path(c["mut_pdb"])
    pose_p = Path(c["wt_pose_sdf"])
    pose_txt = pose_p.read_text(encoding="utf-8", errors="replace")
    specs = c["specs"]
    target_keys = {(s["chain"], int(s["residue_number"])) for s in specs}

    mol = Chem.MolFromMolBlock(pose_txt.split("$$$$")[0], removeHs=True, sanitize=False)
    lig_pts = (
        np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        if (mol is not None and mol.GetNumConformers() > 0)
        else np.zeros((0, 3), dtype=float)
    )
    wt_d, _ = _heavy_atom_min_distances(wt_pdb, lig_pts, target_keys)
    mut_d, _ = _heavy_atom_min_distances(mut_pdb, lig_pts, target_keys)
    wt_sc = _gnina_score_only(wt_pdb, pose_p)
    mut_sc = _gnina_score_only(mut_pdb, pose_p)

    d_vin = round(mut_sc["vinardo"] - wt_sc["vinardo"], 4) if (wt_sc.get("vinardo") is not None and mut_sc.get("vinardo") is not None) else None
    d_cnn = round(mut_sc["cnnscore"] - wt_sc["cnnscore"], 4) if (wt_sc.get("cnnscore") is not None and mut_sc.get("cnnscore") is not None) else None
    d_cnna = round(float(wt_sc["cnnaffinity"]) - float(mut_sc["cnnaffinity"]), 4) if (wt_sc.get("cnnaffinity") is not None and mut_sc.get("cnnaffinity") is not None) else None
    d_eff_list = [float(x) for x in (wt_d, mut_d) if x is not None]
    d_min_eff = min(d_eff_list) if d_eff_list else c.get("min_dist_to_ref_A")

    if wt_d is not None and float(wt_d) <= 5.5:
        shell_tier = "first_shell"
    elif d_min_eff is not None and float(d_min_eff) <= 8.5:
        shell_tier = "first_shell"
    elif d_min_eff is not None and float(d_min_eff) <= 15.0:
        shell_tier = "second_shell_allosteric"
    else:
        shell_tier = "distal"

    esm_nllr = None
    bz_aff, bz_iptm = None, None
    if mode == "standard":
        detect_catalytic_geometry_disruption(wt_pdb, mut_pdb, pose_txt, specs)
        esm_ax = compute_esm2_zero_shot_constraint(wt_pdb, specs, device="cuda:0")
        if esm_ax.get("available") and esm_ax.get("max_negative_llr") is not None:
            esm_nllr = float(esm_ax["max_negative_llr"])
        elif esm_ax.get("available") and esm_ax.get("esm2_neg_llr") is not None:
            esm_nllr = float(esm_ax["esm2_neg_llr"])
        bz_aff, bz_iptm = _load_boltz2_pair_features(AGRO_V1 / "final_eval_outputs/agrobench_mut", c)

    b_ddg, int_score, _ = compute_calibrated_mutation_scores(
        d_vinardo=d_vin,
        d_cnnaff_pk=d_cnna,
        delta_cnnscore_wt_minus_mut=(-float(d_cnn)) if d_cnn is not None else None,
        ddg_inplace_kcal=None,
        d_min_eff=d_min_eff,
        cofold_affinity_ddg=bz_aff,
        cofold_min_iptm=bz_iptm,
        esm2_neg_llr=esm_nllr,
        shell_tier=shell_tier,
        enable_catalytic_axis=(mode == "standard"),
        use_vinardo_term=True,
        use_cnn_term=True,
        use_mmgbsa_term=False,
    )
    wall_s = round(time.time() - t0, 3)
    res = {
        "pair_id": pid,
        "split": c["split"],
        "y_binary": int(c["y_binary"]),
        "score": int_score,
        "binding_axis_ddg_kcal": b_ddg,
        "wall_s": wall_s,
    }
    _atomic_write_json(out_p, res)
    return res


def run_mut_tiers_benchmark(limit: int, workers: int = 4) -> Dict[str, Any]:
    _assert_safe_dir(OUT_ROOT)
    md = json.loads((AGRO_V1 / "manifests/agrobench_mut_manifest.json").read_text(encoding="utf-8"))
    all_cases = list(md["cases"])
    test_cases = [c for c in all_cases if c["split"] != "dev"]
    if limit > 0:
        test_cases = test_cases[:limit]

    mut_root = OUT_ROOT / "mut_tiers"
    # Benchmark sequential per-pair timing with isolated caches
    esm_cache_std = str(OUT_ROOT / "isolated_cache_mut_std")

    tier_results: Dict[str, Any] = {"n_test": len(test_cases), "tiers": {}}

    for tier_key in ("fast", "standard"):
        tasks = [(c, tier_key, esm_cache_std, str(mut_root)) for c in test_cases]
        rows: List[Dict[str, Any]] = []
        # Run sequential execution (max_workers=1) for uncontended per-pair timing
        t_batch = time.time()
        for idx, t in enumerate(tasks, 1):
            row = _run_mut_fast_or_standard_worker(t)
            rows.append(row)
            if idx % 40 == 0 or idx == len(tasks):
                print(f"[Mut {tier_key.upper()}] {idx:03d}/{len(tasks)} last_wall={row['wall_s']}s", flush=True)
        total_w = round(time.time() - t_batch, 2)
        unseen_rows = [r for r in rows if r["split"] == "test_unseen_targets"]
        hardneg_rows = [r for r in rows if r["split"] == "test_seen_target_hard_neg"]
        tier_results["tiers"][tier_key] = {
            "test_164": _compute_mut_metrics(rows, "score"),
            "unseen_116": _compute_mut_metrics(unseen_rows, "score"),
            "hardneg_48": _compute_mut_metrics(hardneg_rows, "score"),
            "batch_wall_s": total_w,
        }

    # Pro tier: read calibrated scores and wall-clock timings from agrobench_mut_rows.json
    per_dir = AGRO_V1 / "final_eval_outputs/agrobench_mut/agrodock_per_case"
    mut_rows_main = {
        r["pair_id"]: r
        for r in json.loads((AGRO_V1 / "final_eval_outputs/agrobench_mut/agrobench_mut_rows.json").read_text(encoding="utf-8"))["rows"]
    }
    pro_rows: List[Dict[str, Any]] = []
    for c in test_cases:
        spid = _safe_name(c["pair_id"])
        ag_p = per_dir / spid / "agrodock_result.json"
        rm = mut_rows_main.get(c["pair_id"])
        if not ag_p.is_file() or rm is None:
            continue
        ag = json.loads(ag_p.read_text(encoding="utf-8"))
        pro_rows.append({
            "pair_id": c["pair_id"],
            "split": c["split"],
            "y_binary": int(rm["y_binary"]),
            "score": rm.get("agrodock"),
            "wall_s": ag.get("wall_s"),
        })
    pro_unseen = [r for r in pro_rows if r["split"] == "test_unseen_targets"]
    pro_hardneg = [r for r in pro_rows if r["split"] == "test_seen_target_hard_neg"]
    tier_results["tiers"]["pro"] = {
        "test_164": _compute_mut_metrics(pro_rows, "score"),
        "unseen_116": _compute_mut_metrics(pro_unseen, "score"),
        "hardneg_48": _compute_mut_metrics(pro_hardneg, "score"),
    }

    _atomic_write_json(OUT_ROOT / "mut_tiers_timing_summary.json", tier_results)
    cpu_p = OUT_ROOT / "cpu_pc_timing.json"
    if cpu_p.is_file():
        cp = json.loads(cpu_p.read_text(encoding="utf-8"))
        tier_results["tiers"]["fast"]["cpu_pc_timing"] = {
            "n_mut": cp.get("n_mut"),
            "mut_median_wall_s": cp.get("mut_median_wall_s"),
            "mut_mean_wall_s": cp.get("mut_mean_wall_s"),
        }
        _atomic_write_json(OUT_ROOT / "mut_tiers_timing_summary.json", tier_results)
    print("[Mut Tiers Summary]", json.dumps(tier_results, ensure_ascii=False, indent=2), flush=True)
    return tier_results


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Benchmark AgroDock-Fast pose and Fast/Standard/Pro mutation timing")
    ap.add_argument("--phase", choices=("pose_fast", "pose_eval", "cpu_pc_timing", "mut_tiers", "all"), default="all")
    ap.add_argument("--dataset", choices=("pb_unseen160", "agrobench_pose", "all"), default="all")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="", help="Optional shard spec, e.g. 0/2 or 1/2")
    ap.add_argument("--pose-limit", type=int, default=0)
    ap.add_argument("--mut-limit", type=int, default=0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    datasets = ("pb_unseen160", "agrobench_pose") if args.dataset == "all" else (args.dataset,)
    if args.phase in ("pose_fast", "all"):
        for ds in datasets:
            run_pose_fast_dataset(ds, gpu=args.gpu, shard=args.shard, limit=args.pose_limit)
    if args.phase == "cpu_pc_timing" and not args.shard:
        run_cpu_pc_timing()
    if args.phase in ("pose_eval", "all") and not args.shard:
        eval_pose_fast_summary(limit=args.pose_limit)
    if args.phase in ("mut_tiers", "all") and not args.shard:
        run_mut_tiers_benchmark(limit=args.mut_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
