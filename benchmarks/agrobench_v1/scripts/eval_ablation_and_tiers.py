#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate AgroDock internal ablation variants and deployment tiers (Fast / Standard / Pro)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"


def _median_or_none(vals: List[Any]) -> Optional[float]:
    arr = [float(v) for v in vals if v is not None]
    return round(float(np.median(arr)), 2) if arr else None


def _mean_or_none(vals: List[Any]) -> Optional[float]:
    arr = [float(v) for v in vals if v is not None]
    return round(float(np.mean(arr)), 2) if arr else None


def build_ablation_and_tiers(eval_root: Path) -> Dict[str, Any]:
    pb160_sum = json.loads((eval_root / "pb_unseen160/pb_unseen160_summary.json").read_text(encoding="utf-8"))
    pb160_rows = json.loads((eval_root / "pb_unseen160/pb_unseen160_rows.json").read_text(encoding="utf-8"))["rows"]
    pose_sum = json.loads((eval_root / "agrobench_pose/agrobench_pose_summary.json").read_text(encoding="utf-8"))
    pose_rows = json.loads((eval_root / "agrobench_pose/agrobench_pose_rows.json").read_text(encoding="utf-8"))["rows"]
    mut_sum = json.loads((eval_root / "agrobench_mut/agrobench_mut_summary.json").read_text(encoding="utf-8"))
    mut_rows = json.loads((eval_root / "agrobench_mut/agrobench_mut_rows.json").read_text(encoding="utf-8"))["rows"]

    # 1. Pose stepwise architectural ablations (PB-Unseen-160 & AgroBench-Pose)
    pb_abl = pb160_sum["ablation_and_tiers_isolated"]["all"]["methods"]
    pose_abl = pose_sum["ablation_and_tiers_isolated"]["all"]["methods"]
    pose_ablation_steps = [
        ("native_raw", "Single-Engine Native Base"),
        ("phys_upgraded", "+ Multi-Box Conservative Base"),
        ("naive_gnina", "Naive GNINA-CNN Rescore (Control)"),
        ("naive_cascade", "Naive Cofold Cascade (Control)"),
        ("standard_dual", "AgroDock-Standard"),
        ("agrodock", "AgroDock-Pro"),
    ]
    pose_ablation_matrix: List[Dict[str, Any]] = []
    for mk, label in pose_ablation_steps:
        p160_m = pb_abl.get(mk) or {}
        ag_m = pose_abl.get(mk) or {}
        n160 = int(p160_m.get("top1_hit_n") or 0)
        n82 = int(ag_m.get("top1_hit_n") or 0)
        comb_n = n160 + n82
        comb_tot = int(p160_m.get("n_total") or 160) + int(ag_m.get("n_total") or 82)
        pose_ablation_matrix.append({
            "variant_key": mk,
            "variant_label": label,
            "pb_unseen160_hit_n": n160,
            "pb_unseen160_hit_pct": p160_m.get("top1_hit_pct"),
            "pb_unseen160_ci95": p160_m.get("top1_hit_ci95_pct"),
            "pb_unseen160_pb_valid_pct": p160_m.get("pb_valid_pct"),
            "pb_unseen160_median_rmsd": p160_m.get("median_rmsd"),
            "agrobench_pose_hit_n": n82,
            "agrobench_pose_hit_pct": ag_m.get("top1_hit_pct"),
            "agrobench_pose_ci95": ag_m.get("top1_hit_ci95_pct"),
            "agrobench_pose_pb_valid_pct": ag_m.get("pb_valid_pct"),
            "agrobench_pose_median_rmsd": ag_m.get("median_rmsd"),
            "combined_242_hit_n": comb_n,
            "combined_242_hit_pct": round(100.0 * comb_n / max(1, comb_tot), 1),
        })

    # 2. Mutation ablations (AgroBench-Mut Test n=164 & Unseen n=116)
    mut_test_abl = mut_sum["ablation_isolated"]["test_all_164"]
    mut_unseen_abl = mut_sum["ablation_isolated"]["test_unseen_targets_116"]
    mut_steps = [
        ("openmm_mmgbsa", "Standard In-place MM/GBSA"),
        ("abl_no_boltz2_aff", "w/o ipTM-Gated Cofold Affinity"),
        ("abl_no_cnn", "w/o GNINA 3D-CNN Term"),
        ("abl_no_vinardo", "w/o Vinardo Force-Field Term"),
        ("abl_no_mmgbsa", "w/o OpenMM MM/GBSA Term"),
        ("abl_no_catalytic_axis", "Binding Axis Only (w/o Evo Micro-Adj)"),
        ("agrodock", "AgroDock"),
    ]
    mut_ablation_matrix: List[Dict[str, Any]] = []
    for mk, label in mut_steps:
        tm = mut_test_abl.get(mk) or {}
        um = mut_unseen_abl.get(mk) or {}
        mut_ablation_matrix.append({
            "variant_key": mk,
            "variant_label": label,
            "mut_test164_auc": tm.get("roc_auc"),
            "mut_test164_ci95": tm.get("roc_auc_95ci"),
            "mut_test164_pr_auc": tm.get("pr_auc"),
            "mut_test164_p_vs_final": tm.get("paired_bootstrap_p"),
            "mut_unseen116_auc": um.get("roc_auc"),
            "mut_unseen116_pr_auc": um.get("pr_auc"),
        })

    # 3. AgroDock-Fast / Standard / Pro deployment tier summaries
    all_pose_rows = pb160_rows + pose_rows
    nat_med_s = _median_or_none([r.get("native_wall_s") for r in all_pose_rows]) or 0.0
    nat_mean_s = _mean_or_none([r.get("native_wall_s") for r in all_pose_rows]) or 0.0
    bz_med_s = _median_or_none([r.get("boltz2_wall_s") for r in all_pose_rows]) or 0.0
    bz_mean_s = _mean_or_none([r.get("boltz2_wall_s") for r in all_pose_rows]) or 0.0
    ptx_walls = [float(r["protenix_wall_s"]) for r in all_pose_rows if r.get("protenix_wall_s") is not None]
    ptx_amort_s = round(sum(ptx_walls) / max(1, len(all_pose_rows)), 2)

    mut_med_s = _median_or_none([r.get("wall_s") for r in mut_rows]) or 0.0
    mut_mean_s = _mean_or_none([r.get("wall_s") for r in mut_rows]) or 0.0

    fast_pose_p = eval_root / "ablation_tiers/fast_and_mut_timing/fast_pose_summary.json"
    fast_pose = json.loads(fast_pose_p.read_text(encoding="utf-8")) if fast_pose_p.is_file() else {}
    std_dual_p = eval_root / "ablation_tiers/standard_dual/standard_dual_summary.json"
    std_dual = json.loads(std_dual_p.read_text(encoding="utf-8")) if std_dual_p.is_file() else {}
    pro_full_p = eval_root / "ablation_tiers/pro_full_mech_v3/pro_full_mech_v3_summary.json"
    pro_full = json.loads(pro_full_p.read_text(encoding="utf-8")) if pro_full_p.is_file() else {}
    mut_timing_p = eval_root / "ablation_tiers/fast_and_mut_timing/mut_tiers_timing_summary.json"
    mut_timing = json.loads(mut_timing_p.read_text(encoding="utf-8")) if mut_timing_p.is_file() else {}

    fp_ds = fast_pose.get("datasets") or {}
    fp_pb = fp_ds.get("pb_unseen160") or {}
    fp_ag = fp_ds.get("agrobench_pose") or {}
    fp_cpu = fast_pose.get("cpu_pc_profile") or {}
    sd_ds = std_dual.get("datasets") or {}
    sd_pb = sd_ds.get("pb_unseen160") or {}
    sd_ag = sd_ds.get("agrobench_pose") or {}
    pf_ds = pro_full.get("datasets") or {}
    pf_pb = pf_ds.get("pb_unseen160") or {}
    pf_ag = pf_ds.get("agrobench_pose") or {}
    mt_tiers = mut_timing.get("tiers") or {}
    mt_fast_all = mt_tiers.get("fast") or {}
    mt_fast = mt_fast_all.get("test_164") or {}
    mt_fast_cpu = mt_fast_all.get("cpu_pc_timing") or {}
    mt_std = (mt_tiers.get("standard") or {}).get("test_164") or {}
    mt_pro = (mt_tiers.get("pro") or {}).get("test_164") or {}

    pro_pose_med = pro_full.get("overall_pose_median_wall_s") or round(nat_med_s + bz_med_s + ptx_amort_s, 2)
    pro_pose_mean = pro_full.get("overall_pose_mean_wall_s") or round(nat_mean_s + bz_mean_s + ptx_amort_s, 2)

    fast_n160 = int(fp_pb.get("top1_hit_n") if fp_pb.get("top1_hit_n") is not None else (pb_abl.get("fast_tier") or {}).get("top1_hit_n") or 0)
    fast_n82 = int(fp_ag.get("top1_hit_n") if fp_ag.get("top1_hit_n") is not None else (pose_abl.get("fast_tier") or {}).get("top1_hit_n") or 0)
    std_n160 = int(sd_pb.get("top1_hit_n") if sd_pb.get("top1_hit_n") is not None else (pb_abl.get("standard_dual") or {}).get("top1_hit_n") or 0)
    std_n82 = int(sd_ag.get("top1_hit_n") if sd_ag.get("top1_hit_n") is not None else (pose_abl.get("standard_dual") or {}).get("top1_hit_n") or 0)
    pro_n160 = int((pb_abl.get("agrodock") or {}).get("top1_hit_n") or pf_pb.get("top1_hit_n") or 0)
    pro_n82 = int((pose_abl.get("agrodock") or {}).get("top1_hit_n") or pf_ag.get("top1_hit_n") or 0)

    tiers_pareto = [
        {
            "tier_id": "Fast",
            "tier_alias": "AgroDock-Fast",
            "hardware_target": "CPU-only PC (0 GB VRAM)",
            "components": "CPU-Friendly Multi-Box GNINA + Conservative Physics-ML Score + Constrained MMFF94s + AgroTrustGate",
            "pose_median_wall_s": fp_cpu.get("pose_median_wall_s") or fast_pose.get("overall_pose_median_wall_s") or nat_med_s,
            "pose_mean_wall_s": fp_cpu.get("pose_mean_wall_s") or fast_pose.get("overall_pose_mean_wall_s") or nat_mean_s,
            "pose_gpu_median_wall_s": fast_pose.get("overall_pose_median_wall_s"),
            "pb_unseen160_hit_n": fast_n160,
            "pb_unseen160_hit_pct": fp_pb.get("top1_hit_pct") if fp_pb.get("top1_hit_pct") is not None else (pb_abl.get("fast_tier") or {}).get("top1_hit_pct"),
            "pb_unseen160_pb_valid_pct": fp_pb.get("pb_valid_pct") if fp_pb.get("pb_valid_pct") is not None else (pb_abl.get("fast_tier") or {}).get("pb_valid_pct"),
            "agrobench_pose_hit_n": fast_n82,
            "agrobench_pose_hit_pct": fp_ag.get("top1_hit_pct") if fp_ag.get("top1_hit_pct") is not None else (pose_abl.get("fast_tier") or {}).get("top1_hit_pct"),
            "agrobench_pose_pb_valid_pct": fp_ag.get("pb_valid_pct") if fp_ag.get("pb_valid_pct") is not None else (pose_abl.get("fast_tier") or {}).get("pb_valid_pct"),
            "combined_242_hit_n": fast_n160 + fast_n82,
            "combined_242_hit_pct": round(100.0 * (fast_n160 + fast_n82) / 242.0, 1),
            "mut_test164_auc": mt_fast.get("roc_auc") if mt_fast.get("roc_auc") is not None else (mut_test_abl.get("abl_no_boltz2_aff") or {}).get("roc_auc"),
            "mut_test164_pr_auc": mt_fast.get("pr_auc"),
            "mut_median_wall_s": mt_fast_cpu.get("mut_median_wall_s") if mt_fast_cpu.get("mut_median_wall_s") is not None else mt_fast.get("mut_median_wall_s"),
            "mut_mean_wall_s": mt_fast_cpu.get("mut_mean_wall_s") if mt_fast_cpu.get("mut_mean_wall_s") is not None else mt_fast.get("mut_mean_wall_s"),
        },
        {
            "tier_id": "Standard",
            "tier_alias": "AgroDock-Standard",
            "hardware_target": "Single GPU (>=12 GB VRAM)",
            "components": "Multi-Box Physics + Boltz-2 Dual-Paradigm Consensus + Dual-Axis (ESM-2 + Cofold) Mut",
            "pose_median_wall_s": std_dual.get("overall_pose_median_wall_s") or round(nat_med_s + bz_med_s, 2),
            "pose_mean_wall_s": std_dual.get("overall_pose_mean_wall_s") or round(nat_mean_s + bz_mean_s, 2),
            "pose_gpu_median_wall_s": std_dual.get("overall_pose_median_wall_s") or round(nat_med_s + bz_med_s, 2),
            "pb_unseen160_hit_n": std_n160,
            "pb_unseen160_hit_pct": sd_pb.get("top1_hit_pct") if sd_pb.get("top1_hit_pct") is not None else (pb_abl.get("standard_dual") or {}).get("top1_hit_pct"),
            "pb_unseen160_pb_valid_pct": sd_pb.get("pb_valid_pct") if sd_pb.get("pb_valid_pct") is not None else (pb_abl.get("standard_dual") or {}).get("pb_valid_pct"),
            "agrobench_pose_hit_n": std_n82,
            "agrobench_pose_hit_pct": sd_ag.get("top1_hit_pct") if sd_ag.get("top1_hit_pct") is not None else (pose_abl.get("standard_dual") or {}).get("top1_hit_pct"),
            "agrobench_pose_pb_valid_pct": sd_ag.get("pb_valid_pct") if sd_ag.get("pb_valid_pct") is not None else (pose_abl.get("standard_dual") or {}).get("pb_valid_pct"),
            "combined_242_hit_n": std_n160 + std_n82,
            "combined_242_hit_pct": round(100.0 * (std_n160 + std_n82) / 242.0, 1),
            "mut_test164_auc": mt_std.get("roc_auc") if mt_std.get("roc_auc") is not None else (mut_test_abl.get("abl_no_mmgbsa") or {}).get("roc_auc"),
            "mut_test164_pr_auc": mt_std.get("pr_auc"),
            "mut_median_wall_s": mt_std.get("mut_median_wall_s"),
            "mut_mean_wall_s": mt_std.get("mut_mean_wall_s"),
        },
        {
            "tier_id": "Pro",
            "tier_alias": "AgroDock-Pro",
            "hardware_target": "Workstation GPU (>=20 GB VRAM)",
            "components": "Full-Mechanism Multi-Box Base + Quad-Paradigm (DiffDock-L + Boltz-2 + Protenix Ch0-Ch7) + OpenMM IFD Dual-Axis Mut",
            "pose_median_wall_s": pro_pose_med,
            "pose_mean_wall_s": pro_pose_mean,
            "pose_gpu_median_wall_s": pro_pose_med,
            "pb_unseen160_hit_n": pro_n160,
            "pb_unseen160_hit_pct": (pb_abl.get("agrodock") or {}).get("top1_hit_pct"),
            "pb_unseen160_pb_valid_pct": (pb_abl.get("agrodock") or {}).get("pb_valid_pct"),
            "agrobench_pose_hit_n": pro_n82,
            "agrobench_pose_hit_pct": (pose_abl.get("agrodock") or {}).get("top1_hit_pct"),
            "agrobench_pose_pb_valid_pct": (pose_abl.get("agrodock") or {}).get("pb_valid_pct"),
            "combined_242_hit_n": pro_n160 + pro_n82,
            "combined_242_hit_pct": round(100.0 * (pro_n160 + pro_n82) / 242.0, 1),
            "mut_test164_auc": (mut_test_abl.get("agrodock") or {}).get("roc_auc"),
            "mut_test164_pr_auc": (mut_test_abl.get("agrodock") or {}).get("pr_auc"),
            "mut_median_wall_s": mt_pro.get("mut_median_wall_s") if mt_pro.get("mut_median_wall_s") is not None else mut_med_s,
            "mut_mean_wall_s": mt_pro.get("mut_mean_wall_s") if mt_pro.get("mut_mean_wall_s") is not None else mut_mean_s,
        },
    ]

    summary = {
        "schema": "agrodock-ablation-tiers-isolated-v1",
        "batch_id": pb160_sum.get("batch_id") or "agrodock-unified-final-batch-2026-11-25",
        "pose_ablation_matrix": pose_ablation_matrix,
        "mut_ablation_matrix": mut_ablation_matrix,
        "tiers_pareto": tiers_pareto,
        "runtime_profile": {
            "n_pose_total": len(all_pose_rows),
            "native_median_s": nat_med_s,
            "boltz2_median_s": bz_med_s,
            "protenix_evaluated_n": len(ptx_walls),
            "protenix_amortized_mean_s": ptx_amort_s,
            "pro_overall_pose_median_s": pro_pose_med,
            "pro_overall_pose_mean_s": pro_pose_mean,
            "mut_median_s": mut_med_s,
            "mut_mean_s": mut_mean_s,
        },
    }
    out_dir = eval_root / "ablation_tiers"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "ablation_tiers_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Ablation & Tiers Isolated] Saved -> {out_p}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate AgroDock ablations and Fast/Standard/Pro tiers")
    ap.add_argument("--eval-root", default=str(AGRO_V1 / "final_eval_outputs"))
    args = ap.parse_args()
    build_ablation_and_tiers(Path(args.eval_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
