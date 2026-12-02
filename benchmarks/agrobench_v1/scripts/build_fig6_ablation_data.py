#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export source data CSVs and verified summary JSON for Fig. 6 and Fig. S6."""
from __future__ import annotations

import os

import csv
import glob
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from math import comb
from pathlib import Path

import numpy as np

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
FINAL = AGRO_V1 / "final_eval_outputs"
OUT_DIR = AGRO_V1 / "manuscript/source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mcnemar_exact_p(hits_a: list[bool], hits_b: list[bool]) -> dict:
    assert len(hits_a) == len(hits_b)
    a_only = sum(1 for a, b in zip(hits_a, hits_b) if a and not b)
    b_only = sum(1 for a, b in zip(hits_a, hits_b) if b and not a)
    n_disc = a_only + b_only
    if n_disc == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc))
    return {"a_only": a_only, "b_only": b_only, "n_discordant": n_disc, "exact_p": p}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def quantiles(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(arr.size),
        "median_s": float(np.median(arr)),
        "mean_s": float(np.mean(arr)),
        "p25_s": float(np.percentile(arr, 25)),
        "p75_s": float(np.percentile(arr, 75)),
        "p90_s": float(np.percentile(arr, 90)),
    }


def main() -> int:
    ablation = json.loads((FINAL / "ablation_tiers/ablation_tiers_summary.json").read_text(encoding="utf-8"))
    pb_raw = json.loads((FINAL / "pb_unseen160/pb_unseen160_rows.json").read_text(encoding="utf-8"))
    ag_raw = json.loads((FINAL / "agrobench_pose/agrobench_pose_rows.json").read_text(encoding="utf-8"))
    pb_rows = pb_raw["rows"] if isinstance(pb_raw, dict) else pb_raw
    ag_rows = ag_raw["rows"] if isinstance(ag_raw, dict) else ag_raw
    assert len(pb_rows) == 160 and len(ag_rows) == 82
    comb_rows = pb_rows + ag_rows

    mut_rows = json.loads((FINAL / "agrobench_mut/agrobench_mut_rows.json").read_text(encoding="utf-8"))["rows"]
    mut_tiers = json.loads(
        (FINAL / "ablation_tiers/fast_and_mut_timing/mut_tiers_timing_summary.json").read_text(encoding="utf-8")
    )
    cpu_pc = json.loads(
        (FINAL / "ablation_tiers/fast_and_mut_timing/cpu_pc_timing.json").read_text(encoding="utf-8")
    )

    # 1. fig6_a_pose_ablation.csv
    short_pose = {
        "native_raw": "Single-Engine Base",
        "phys_upgraded": "+ Multi-Box Base",
        "naive_gnina": "Naive GNINA (Ctrl)",
        "naive_cascade": "Naive Cofold (Ctrl)",
        "standard_dual": "AgroDock-Standard",
        "agrodock": "AgroDock-Pro",
    }
    pose_rows_out = []
    for idx, item in enumerate(ablation["pose_ablation_matrix"], start=1):
        pose_rows_out.append(
            {
                "order": idx,
                "variant_key": item["variant_key"],
                "variant_short": short_pose[item["variant_key"]],
                "variant_label": item["variant_label"],
                "pb160_hit_n": item["pb_unseen160_hit_n"],
                "pb160_hit_pct": item["pb_unseen160_hit_pct"],
                "pb160_ci_lo": item["pb_unseen160_ci95"][0],
                "pb160_ci_hi": item["pb_unseen160_ci95"][1],
                "pb160_pb_valid_pct": item["pb_unseen160_pb_valid_pct"],
                "pb160_median_rmsd": item["pb_unseen160_median_rmsd"],
                "agro82_hit_n": item["agrobench_pose_hit_n"],
                "agro82_hit_pct": item["agrobench_pose_hit_pct"],
                "agro82_ci_lo": item["agrobench_pose_ci95"][0],
                "agro82_ci_hi": item["agrobench_pose_ci95"][1],
                "agro82_pb_valid_pct": item["agrobench_pose_pb_valid_pct"],
                "agro82_median_rmsd": item["agrobench_pose_median_rmsd"],
                "comb242_hit_n": item["combined_242_hit_n"],
                "comb242_hit_pct": item["combined_242_hit_pct"],
            }
        )
    write_csv(OUT_DIR / "fig6_a_pose_ablation.csv", list(pose_rows_out[0].keys()), pose_rows_out)

    # McNemar P values computed directly from paired rows
    mc_pro_vs_std_pb160 = mcnemar_exact_p(
        [bool(r["agrodock_hit"]) for r in pb_rows],
        [bool(r["standard_dual_hit"]) for r in pb_rows],
    )
    mc_pro_vs_std_comb = mcnemar_exact_p(
        [bool(r["agrodock_hit"]) for r in comb_rows],
        [bool(r["standard_dual_hit"]) for r in comb_rows],
    )
    mc_std_vs_cascade_comb = mcnemar_exact_p(
        [bool(r["standard_dual_hit"]) for r in comb_rows],
        [bool(r["naive_cascade_hit"]) for r in comb_rows],
    )
    mc_pro_vs_cascade_comb = mcnemar_exact_p(
        [bool(r["agrodock_hit"]) for r in comb_rows],
        [bool(r["naive_cascade_hit"]) for r in comb_rows],
    )

    # 2. fig6_b_mut_ablation.csv
    mut_meta = {
        "openmm_mmgbsa": (1, "Standard In-place MM/GBSA", "baseline"),
        "abl_no_boltz2_aff": (2, "w/o ipTM-Gated Cofold", "ablation"),
        "abl_no_cnn": (3, "w/o GNINA 3D-CNN", "ablation"),
        "abl_no_vinardo": (4, "w/o Vinardo Force Field", "ablation"),
        "abl_no_catalytic_axis": (5, "Binding Axis Only (w/o Evo)", "ablation"),
        "agrodock": (6, "AgroDock-Pro (Full)", "pro"),
        "abl_no_mmgbsa": (7, "AgroDock-Standard (w/o MM/GBSA)", "standard_opt"),
    }
    mut_ab_out = []
    for item in ablation["mut_ablation_matrix"]:
        order, short_lbl, gtag = mut_meta[item["variant_key"]]
        mut_ab_out.append(
            {
                "order": order,
                "variant_key": item["variant_key"],
                "variant_short": short_lbl,
                "test164_auc": item["mut_test164_auc"],
                "test164_ci_lo": item["mut_test164_ci95"][0],
                "test164_ci_hi": item["mut_test164_ci95"][1],
                "test164_pr_auc": item["mut_test164_pr_auc"],
                "p_vs_pro": "" if item["mut_test164_p_vs_final"] is None else item["mut_test164_p_vs_final"],
                "unseen116_auc": item["mut_unseen116_auc"],
                "unseen116_pr_auc": item["mut_unseen116_pr_auc"],
                "group_tag": gtag,
            }
        )
    mut_ab_out.sort(key=lambda x: x["order"])
    write_csv(OUT_DIR / "fig6_b_mut_ablation.csv", list(mut_ab_out[0].keys()), mut_ab_out)

    # 3. fig6_c_channels_7grp.csv & figs6_c_channels_subtypes.csv
    def map_group(src: str) -> tuple[int, str, str]:
        if src == "baseline_native":
            return (1, "Baseline Native", "Physics-retained")
        if src == "native_rule_d":
            return (2, "Rule-D Pocket-Sphere", "Physics-retained")
        if src.startswith("ch0_"):
            return (3, "Ch0 Same-Pocket Repair", "High-order arbitration")
        if src.startswith("ch1_"):
            return (4, "Ch1 Phys-Cofold Cons.", "High-order arbitration")
        if src.startswith("ch3_"):
            return (5, "Ch3 Exploratory Rescue", "High-order arbitration")
        if src.startswith("ch6_"):
            return (6, "Ch6 Dual-Cofold (PTX)", "High-order arbitration")
        if src.startswith("ch4_") or src.startswith("ch7_"):
            return (7, "Other (Ch4 / Ch7)", "High-order arbitration")
        raise ValueError(f"Unmapped source: {src}")

    grp_stats: dict[tuple[int, str, str], dict] = defaultdict(
        lambda: {"n_total": 0, "n_hit": 0, "pb160_n": 0, "pb160_hit": 0, "agro82_n": 0, "agro82_hit": 0}
    )
    sub_stats: dict[str, dict] = defaultdict(
        lambda: {"pb160_n": 0, "pb160_hit": 0, "agro82_n": 0, "agro82_hit": 0}
    )

    for ds_name, rows in [("pb160", pb_rows), ("agro82", ag_rows)]:
        for r in rows:
            src = r["source"]
            hit = int(bool(r["agrodock_hit"]))
            gkey = map_group(src)
            grp_stats[gkey]["n_total"] += 1
            grp_stats[gkey]["n_hit"] += hit
            grp_stats[gkey][f"{ds_name}_n"] += 1
            grp_stats[gkey][f"{ds_name}_hit"] += hit
            sub_stats[src][f"{ds_name}_n"] += 1
            sub_stats[src][f"{ds_name}_hit"] += hit

    assert sum(v["n_total"] for v in grp_stats.values()) == 242
    assert sum(v["n_hit"] for v in grp_stats.values()) == 189

    ch7_rows = []
    for (order, glabel, fam), v in sorted(grp_stats.items()):
        ch7_rows.append(
            {
                "order": order,
                "group_label": glabel,
                "tier_family": fam,
                "n_total": v["n_total"],
                "n_hit": v["n_hit"],
                "n_miss": v["n_total"] - v["n_hit"],
                "hit_pct": round(100.0 * v["n_hit"] / v["n_total"], 1),
                "share_pct": round(100.0 * v["n_total"] / 242.0, 1),
                "pb160_n": v["pb160_n"],
                "pb160_hit": v["pb160_hit"],
                "agro82_n": v["agro82_n"],
                "agro82_hit": v["agro82_hit"],
            }
        )
    write_csv(OUT_DIR / "fig6_c_channels_7grp.csv", list(ch7_rows[0].keys()), ch7_rows)

    sub_labels = {
        "baseline_native": "Baseline native",
        "native_rule_d": "Rule-D pocket-sphere",
        "ch0_boltz_same_pocket_refined": "Ch0: Boltz same-pocket refined",
        "ch0_primary_openmm_pb_repair": "Ch0: Primary OpenMM PB repair",
        "ch1_boltz_crystal_seeded": "Ch1: Boltz crystal-seeded",
        "ch1_boltz_holo_induced_fit": "Ch1: Boltz holo induced-fit",
        "ch1_gnina_pool_consensus": "Ch1: GNINA pool consensus",
        "ch3_boltz_crystal_seeded": "Ch3: Boltz crystal-seeded rescue",
        "ch3_boltz_holo_exploratory_rescue": "Ch3: Boltz holo exploratory",
        "ch4_gnina_pool_dd_consensus": "Ch4: GNINA-DiffDock consensus",
        "ch6_boltz_ptx_consensus": "Ch6: Boltz-PTX consensus",
        "ch6_protenix_crystal_seeded": "Ch6: Protenix crystal-seeded",
        "ch6_boltz_holo_dual_cofold": "Ch6: Boltz holo dual-cofold",
        "ch6_protenix_holo_consensus": "Ch6: Protenix holo consensus",
        "ch6_gnina_pool_ptx_consensus": "Ch6: GNINA-PTX consensus",
        "ch7_veto_switched_bz": "Ch7: Veto-switched Boltz",
    }
    sub_rows = []
    for src, v in sorted(sub_stats.items(), key=lambda kv: (map_group(kv[0])[0], -(kv[1]["pb160_n"] + kv[1]["agro82_n"]), kv[0])):
        g_order, g_label, fam = map_group(src)
        comb_n = v["pb160_n"] + v["agro82_n"]
        comb_hit = v["pb160_hit"] + v["agro82_hit"]
        sub_rows.append(
            {
                "group_order": g_order,
                "group_label": g_label,
                "tier_family": fam,
                "source_key": src,
                "source_label": sub_labels[src],
                "pb160_n": v["pb160_n"],
                "pb160_hit": v["pb160_hit"],
                "pb160_hit_pct": round(100.0 * v["pb160_hit"] / v["pb160_n"], 1) if v["pb160_n"] else "",
                "agro82_n": v["agro82_n"],
                "agro82_hit": v["agro82_hit"],
                "agro82_hit_pct": round(100.0 * v["agro82_hit"] / v["agro82_n"], 1) if v["agro82_n"] else "",
                "comb_n": comb_n,
                "comb_hit": comb_hit,
                "comb_hit_pct": round(100.0 * comb_hit / comb_n, 1),
            }
        )
    assert len(sub_rows) == 16 and sum(r["comb_n"] for r in sub_rows) == 242 and sum(r["comb_hit"] for r in sub_rows) == 189
    write_csv(OUT_DIR / "figs6_c_channels_subtypes.csv", list(sub_rows[0].keys()), sub_rows)

    # 4. fig6_d_pose_pareto.csv, fig6_d_external_refs.csv & fig6_e_mut_pareto.csv
    pose_pareto_out = []
    mut_pareto_out = []
    for idx, t in enumerate(ablation["tiers_pareto"], start=1):
        pose_pareto_out.append(
            {
                "order": idx,
                "tier_id": t["tier_id"],
                "tier_alias": t["tier_alias"],
                "hardware_target": t["hardware_target"],
                "pose_median_wall_s": t["pose_median_wall_s"],
                "pose_mean_wall_s": t["pose_mean_wall_s"],
                "pose_gpu_median_wall_s": t["pose_gpu_median_wall_s"],
                "pb160_hit_pct": t["pb_unseen160_hit_pct"],
                "pb160_pb_valid_pct": t["pb_unseen160_pb_valid_pct"],
                "agro82_hit_pct": t["agrobench_pose_hit_pct"],
                "agro82_pb_valid_pct": t["agrobench_pose_pb_valid_pct"],
                "comb242_hit_n": t["combined_242_hit_n"],
                "comb242_hit_pct": t["combined_242_hit_pct"],
            }
        )
        mut_pareto_out.append(
            {
                "order": idx,
                "tier_id": t["tier_id"],
                "tier_alias": t["tier_alias"],
                "hardware_target": t["hardware_target"],
                "mut_median_wall_s": t["mut_median_wall_s"],
                "mut_mean_wall_s": t["mut_mean_wall_s"],
                "mut_test164_roc_auc": t["mut_test164_auc"],
                "mut_test164_pr_auc": t["mut_test164_pr_auc"],
            }
        )
    write_csv(OUT_DIR / "fig6_d_pose_pareto.csv", list(pose_pareto_out[0].keys()), pose_pareto_out)
    write_csv(OUT_DIR / "fig6_e_mut_pareto.csv", list(mut_pareto_out[0].keys()), mut_pareto_out)

    ext_engines = [
        ("boltz2", "Boltz-2 (Single engine)"),
        ("protenix", "Protenix (Single engine)"),
        ("st_gnina", "Standalone GNINA"),
        ("interformer", "InterFormer"),
        ("diffdock", "DiffDock-L"),
        ("autodock_vina", "AutoDock Vina"),
    ]
    ext_rows_out = []
    for k, lbl in ext_engines:
        pb_h = sum(1 for r in pb_rows if r.get(f"{k}_hit"))
        ag_h = sum(1 for r in ag_rows if r.get(f"{k}_hit"))
        c_h = pb_h + ag_h
        ext_rows_out.append(
            {
                "engine_key": k,
                "engine_label": lbl,
                "pb160_hit_n": pb_h,
                "pb160_hit_pct": round(100.0 * pb_h / 160.0, 1),
                "agro82_hit_n": ag_h,
                "agro82_hit_pct": round(100.0 * ag_h / 82.0, 1),
                "comb242_hit_n": c_h,
                "comb242_hit_pct": round(100.0 * c_h / 242.0, 1),
            }
        )
    write_csv(OUT_DIR / "fig6_d_external_refs.csv", list(ext_rows_out[0].keys()), ext_rows_out)

    # 5. Per-case runtimes for Fig. 6f & Fig. S6d
    fast_cpu_pose = [float(r["wall_s"]) for r in cpu_pc["pose_records"]]
    assert len(fast_cpu_pose) == 20

    fast_gpu_pose_files = sorted(glob.glob(str(FINAL / "ablation_tiers/fast_and_mut_timing/pose_fast_v3/**/per_case/*.json"), recursive=True))
    std_gpu_pose_files = sorted(glob.glob(str(FINAL / "ablation_tiers/standard_dual/**/per_case/*.json"), recursive=True))
    pro_gpu_pose_files = sorted(glob.glob(str(FINAL / "ablation_tiers/pro_full_mech_v3/**/per_case/*.json"), recursive=True))
    assert len(fast_gpu_pose_files) == 242 and len(std_gpu_pose_files) == 242 and len(pro_gpu_pose_files) == 242

    fast_gpu_pose = [float(json.loads(Path(p).read_text())["wall_s"]) for p in fast_gpu_pose_files]
    std_gpu_pose = [float(json.loads(Path(p).read_text())["total_wall_s"]) for p in std_gpu_pose_files]

    pro_native, pro_boltz, pro_ptx_trig, pro_ptx_all, pro_total = [], [], [], [], []
    ptx_trig_count = 0
    for p in pro_gpu_pose_files:
        d = json.loads(Path(p).read_text())
        pro_native.append(float(d["native_wall_s"]))
        pro_boltz.append(float(d["boltz2_wall_s"]))
        ptx_w = float(d["protenix_wall_s"])
        pro_ptx_all.append(ptx_w)
        if ptx_w > 0.0:
            ptx_trig_count += 1
            pro_ptx_trig.append(ptx_w)
        pro_total.append(float(d["total_wall_s"]))

    assert ptx_trig_count == 63

    cpu_mut_files = sorted(glob.glob(str(FINAL / "ablation_tiers/fast_and_mut_timing/cpu_pc_mut/fast/*.json")))
    std_mut_files = sorted(glob.glob(str(FINAL / "ablation_tiers/fast_and_mut_timing/mut_tiers/standard/*.json")))
    assert len(cpu_mut_files) == 20 and len(std_mut_files) == 164
    cpu_mut_vals = [float(json.loads(Path(p).read_text())["wall_s"]) for p in cpu_mut_files]
    std_mut_vals = [float(json.loads(Path(p).read_text())["wall_s"]) for p in std_mut_files]
    pro_mut_vals = [float(r["wall_s"]) for r in mut_rows]
    assert len(pro_mut_vals) == 264

    module_rows = [
        {"order": 1, "category": "End-to-End Tiers", "item_label": "Mut: AgroDock-Pro (GPU)", "trigger_rate_pct": 100.0, **quantiles(pro_mut_vals)},
        {"order": 2, "category": "End-to-End Tiers", "item_label": "Pose: AgroDock-Fast (CPU PC)", "trigger_rate_pct": 100.0, **quantiles(fast_cpu_pose)},
        {"order": 3, "category": "End-to-End Tiers", "item_label": "Pose: AgroDock-Standard (GPU)", "trigger_rate_pct": 100.0, **quantiles(std_gpu_pose)},
        {"order": 4, "category": "End-to-End Tiers", "item_label": "Pose: AgroDock-Pro (GPU)", "trigger_rate_pct": 100.0, **quantiles(pro_total)},
        {"order": 5, "category": "Pro Module Stages", "item_label": "Native multi-box physics", "trigger_rate_pct": 100.0, **quantiles(pro_native)},
        {"order": 6, "category": "Pro Module Stages", "item_label": "Boltz-2 cofolding", "trigger_rate_pct": 100.0, **quantiles(pro_boltz)},
        {"order": 7, "category": "Pro Module Stages", "item_label": "Protenix (when triggered)", "trigger_rate_pct": round(100.0 * 63 / 242, 1), **quantiles(pro_ptx_trig)},
        {"order": 8, "category": "Pro Module Stages", "item_label": "Protenix (amortized 242)", "trigger_rate_pct": round(100.0 * 63 / 242, 1), **quantiles(pro_ptx_all)},
    ]
    write_csv(OUT_DIR / "fig6_f_module_runtime.csv", list(module_rows[0].keys()), module_rows)

    # 6. figs6_b_mut_tiers_3splits.csv
    s6b_rows = []
    split_names = [
        ("test_164", "Test All (n = 164)", 1),
        ("unseen_116", "Unseen Targets (n = 116)", 2),
        ("hardneg_48", "Hard Negatives (n = 48)", 3),
    ]
    for tid, tlabel, tord in [("fast", "Fast", 1), ("standard", "Standard", 2), ("pro", "Pro", 3)]:
        for skey, sname, sord in split_names:
            d = mut_tiers["tiers"][tid][skey]
            s6b_rows.append(
                {
                    "tier_order": tord,
                    "tier_label": tlabel,
                    "split_order": sord,
                    "split_key": skey,
                    "split_label": sname,
                    "n_eval": d["n_eval"],
                    "roc_auc": d["roc_auc"],
                    "pr_auc": d["pr_auc"],
                    "median_wall_s": d["mut_median_wall_s"],
                    "mean_wall_s": d["mut_mean_wall_s"],
                }
            )
    write_csv(OUT_DIR / "figs6_b_mut_tiers_3splits.csv", list(s6b_rows[0].keys()), s6b_rows)

    # 7. figs6_d_per_case_runtime.csv
    per_case_groups = [
        (1, "Mut: Fast (CPU PC, n = 20)", "CPU PC", "Mutation", cpu_mut_vals),
        (2, "Mut: Standard (GPU, n = 164)", "GPU", "Mutation", std_mut_vals),
        (3, "Mut: Pro (GPU, n = 264)", "GPU", "Mutation", pro_mut_vals),
        (4, "Pose: Fast (CPU PC, n = 20)", "CPU PC", "Pose", fast_cpu_pose),
        (5, "Pose: Fast (GPU, n = 242)", "GPU", "Pose", fast_gpu_pose),
        (6, "Pose: Standard (GPU, n = 242)", "GPU", "Pose", std_gpu_pose),
        (7, "Pose: Pro (GPU, n = 242)", "GPU", "Pose", pro_total),
    ]
    s6d_rows = []
    for g_ord, g_lbl, hw, task, vals in per_case_groups:
        for i, v in enumerate(vals):
            s6d_rows.append(
                {
                    "group_order": g_ord,
                    "group_label": g_lbl,
                    "hardware": hw,
                    "task_type": task,
                    "idx": i,
                    "wall_s": round(v, 4),
                }
            )
    write_csv(OUT_DIR / "figs6_d_per_case_runtime.csv", list(s6d_rows[0].keys()), s6d_rows)

    # 8. fig6_e_capability_matrix.csv (7 core metrics x 3 tiers, including Pro-exclusive AgroBench-Mech)
    fig5_stats = json.loads((OUT_DIR / "fig5_summary_stats.json").read_text(encoding="utf-8"))
    mech68_pro_pct = float(fig5_stats["overall_acc_pct"])
    pb_valid_242 = {
        "Fast": round(100.0 * sum(1 for r in comb_rows if bool(r["fast_tier_pb"])) / 242.0, 1),
        "Standard": round(100.0 * sum(1 for r in comb_rows if bool(r["standard_dual_pb"])) / 242.0, 1),
        "Pro": round(100.0 * sum(1 for r in comb_rows if bool(r["agrodock_pb"])) / 242.0, 1),
    }
    p_map = {r["tier_id"]: r for r in pose_pareto_out}
    cap_specs = [
        (1, "PB-Unseen-160 hit (%)", "pct",
         {"Fast": p_map["Fast"]["pb160_hit_pct"], "Standard": p_map["Standard"]["pb160_hit_pct"], "Pro": p_map["Pro"]["pb160_hit_pct"]},
         35.0, 90.0),
        (2, "AgroBench-Pose hit (%)", "pct",
         {"Fast": p_map["Fast"]["agro82_hit_pct"], "Standard": p_map["Standard"]["agro82_hit_pct"], "Pro": p_map["Pro"]["agro82_hit_pct"]},
         35.0, 90.0),
        (3, "PB-valid safety (242, %)", "pct", pb_valid_242, 85.0, 100.0),
        (4, "Mut Test-164 (ROC-AUC)", "auc",
         {t: mut_tiers["tiers"][t.lower()]["test_164"]["roc_auc"] for t in ("Fast", "Standard", "Pro")},
         0.55, 0.78),
        (5, "Mut Unseen-116 (ROC-AUC)", "auc",
         {t: mut_tiers["tiers"][t.lower()]["unseen_116"]["roc_auc"] for t in ("Fast", "Standard", "Pro")},
         0.55, 0.78),
        (6, "Mut Hard-Neg-48 (ROC-AUC)", "auc",
         {t: mut_tiers["tiers"][t.lower()]["hardneg_48"]["roc_auc"] for t in ("Fast", "Standard", "Pro")},
         0.55, 0.78),
        (7, "AgroBench-Mech (68, %)", "pct",
         {"Fast": None, "Standard": None, "Pro": mech68_pro_pct},
         35.0, 90.0),
    ]
    cap_rows = []
    for m_ord, m_lbl, fmt, vals, lo, hi in cap_specs:
        non_null = [float(v) for v in vals.values() if v is not None]
        max_v = max(non_null)
        for t_ord, tid in enumerate(("Fast", "Standard", "Pro"), start=1):
            raw_v = vals[tid]
            if raw_v is None:
                cap_rows.append(
                    {
                        "metric_order": m_ord,
                        "metric_label": m_lbl,
                        "tier_order": t_ord,
                        "tier_id": tid,
                        "raw_value": "",
                        "display_label": "-",
                        "norm_score": "",
                        "is_best": 0,
                    }
                )
                continue
            v = float(raw_v)
            is_best = abs(v - max_v) < 1e-6
            norm = max(0.0, min(1.0, (v - lo) / (hi - lo)))
            disp = (
                f"{Decimal(str(v)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"
                if fmt == "pct"
                else f"{Decimal(str(v)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)}"
            )
            if is_best:
                disp = f"{disp}*"
            cap_rows.append(
                {
                    "metric_order": m_ord,
                    "metric_label": m_lbl,
                    "tier_order": t_ord,
                    "tier_id": tid,
                    "raw_value": round(v, 4),
                    "display_label": disp,
                    "norm_score": round(norm, 4),
                    "is_best": int(is_best),
                }
            )
    write_csv(OUT_DIR / "fig6_e_capability_matrix.csv", list(cap_rows[0].keys()), cap_rows)

    # 9. Summary stats JSON
    phys_fast_n = sum(r["n_total"] for r in ch7_rows if r["tier_family"] == "Physics-retained")
    phys_fast_hit = sum(r["n_hit"] for r in ch7_rows if r["tier_family"] == "Physics-retained")
    high_arb_n = sum(r["n_total"] for r in ch7_rows if r["tier_family"] == "High-order arbitration")
    high_arb_hit = sum(r["n_hit"] for r in ch7_rows if r["tier_family"] == "High-order arbitration")
    summary = {
        "n_pose_total": 242,
        "n_pose_hit": 189,
        "comb242_pro_pct": round(100.0 * 189 / 242, 1),
        "mech68_pro_pct": mech68_pro_pct,
        "pb242_valid_pct": pb_valid_242,
        "mcnemar_pro_vs_std_pb160": mc_pro_vs_std_pb160,
        "mcnemar_pro_vs_std_comb242": mc_pro_vs_std_comb,
        "mcnemar_std_vs_cascade_comb242": mc_std_vs_cascade_comb,
        "mcnemar_pro_vs_cascade_comb242": mc_pro_vs_cascade_comb,
        "channels_summary": {
            "physical_fast_path_n": phys_fast_n,
            "physical_fast_path_hit": phys_fast_hit,
            "physical_fast_path_pct_of_242": round(100.0 * phys_fast_n / 242, 1),
            "physical_fast_path_acc_pct": round(100.0 * phys_fast_hit / phys_fast_n, 1),
            "high_order_arb_n": high_arb_n,
            "high_order_arb_hit": high_arb_hit,
            "high_order_arb_pct_of_242": round(100.0 * high_arb_n / 242, 1),
            "high_order_arb_acc_pct": round(100.0 * high_arb_hit / high_arb_n, 1),
        },
        "runtime_summary": {r["item_label"]: r for r in module_rows},
        "ptx_trigger_count": ptx_trig_count,
        "ptx_trigger_pct": round(100.0 * ptx_trig_count / 242, 1),
        "ptx_compute_saved_pct": round(100.0 * (1.0 - ptx_trig_count / 242), 1),
    }
    (OUT_DIR / "fig6_summary_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
