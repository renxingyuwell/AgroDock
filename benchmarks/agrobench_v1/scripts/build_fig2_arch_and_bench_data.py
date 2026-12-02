#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build source data CSV/JSON files for Fig. 2 and Fig. S2 from manifests and mechanism summaries."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
OUT_SD = AGRO_V1 / "manuscript/source_data"


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    pb160_m = json.loads((REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json").read_text())
    pose_m = json.loads((AGRO_V1 / "manifests/agrobench_pose_manifest.json").read_text())
    mut_m = json.loads((AGRO_V1 / "manifests/agrobench_mut_manifest.json").read_text())
    mech_m = json.loads((AGRO_V1 / "manifests/agrobench_mech_manifest.json").read_text())

    # 1. fig2_bench_overview.csv (574 benchmark cases)
    pb_sel = pb160_m["selected"]
    n_pb = len(pb_sel)
    n_pose = len(pose_m["cases"])
    n_mut = len(mut_m["cases"])
    n_mech = len(mech_m["cases"])
    assert n_pb + n_pose + n_mut + n_mech == 574

    overview_rows = [
        {
            "benchmark": "PB-Unseen-160",
            "layer": "Universal core",
            "n": n_pb,
            "unique_pdbs": len({c["pdb_id"].lower() for c in pb_sel}),
            "summary_note": "72.5% SeqID <30% · single 76 / multi 84",
        },
        {
            "benchmark": "AgroBench-Pose",
            "layer": "Agro-specialized",
            "n": n_pose,
            "unique_pdbs": len({c["pdb_id"].lower() for c in pose_m["cases"]}),
            "summary_note": "5 domains · 70 holo + 12 apo-holo pairs",
        },
        {
            "benchmark": "AgroBench-Mut",
            "layer": "Agro-specialized",
            "n": n_mut,
            "unique_pdbs": 21,
            "summary_note": "dev 100 · unseen 116 (13 fams) · hard-neg 48",
        },
        {
            "benchmark": "AgroBench-Mech",
            "layer": "Agro-specialized",
            "n": n_mech,
            "unique_pdbs": len({
                Path(v).name
                for c in mech_m["cases"]
                for k, v in c.items()
                if isinstance(v, str) and v.endswith(".pdb")
            }),
            "summary_note": "4 pillars: 18 + 18 + 16 + 16",
        },
    ]
    _write_csv(OUT_SD / "fig2_bench_overview.csv", list(overview_rows[0].keys()), overview_rows)

    # 2. fig2_seqid_ecdf.csv (MMseqs2 sequence-identity ECDF)
    ecdf_rows: List[Dict[str, Any]] = []
    pb_sids = sorted(float(c["max_seqid_vs_prior_pct"]) for c in pb_sel)
    pose_sids = sorted(float(c["max_seqid_vs_general_bench_pct"]) for c in pose_m["cases"])
    for ds_name, vals in [("PB-Unseen-160 (n = 160)", pb_sids), ("AgroBench-Pose (n = 82)", pose_sids)]:
        n_v = len(vals)
        ecdf_rows.append({"dataset": ds_name, "seqid_pct": 0.0, "cum_pct": 0.0})
        for i, v in enumerate(vals, start=1):
            ecdf_rows.append({"dataset": ds_name, "seqid_pct": round(v, 2), "cum_pct": round(i / n_v * 100.0, 2)})
        ecdf_rows.append({"dataset": ds_name, "seqid_pct": 100.0, "cum_pct": 100.0})
    _write_csv(OUT_SD / "fig2_seqid_ecdf.csv", ["dataset", "seqid_pct", "cum_pct"], ecdf_rows)

    # 3. figs2_pb160_strata.csv
    strata_rows: List[Dict[str, Any]] = []
    for k, cnt in pb160_m["selected_strata_counts"].items():
        ch_b, cof_b, rot_b = k.split("|")
        strata_rows.append({
            "stratum_key": k,
            "chain_bucket": "Single-chain" if ch_b == "single" else "Multi-chain",
            "cofactor_bucket": "With cofactor" if cof_b == "cof" else "No cofactor",
            "rot_bucket": rot_b,
            "count": int(cnt),
        })
    _write_csv(OUT_SD / "figs2_pb160_strata.csv", list(strata_rows[0].keys()), strata_rows)

    # 4. figs2_pose_challenges.csv & figs2_pose_resolutions.csv
    ch_map = {
        "conserved_water_bridge": "Conserved water bridge",
        "cofactor_ternary": "Cofactor ternary",
        "metal_heme": "Metal / heme coordination",
        "apo_holo_induced_fit": "Apo-Holo induced fit",
        "membrane_channel": "Membrane ion channel",
    }
    ch_rows = [
        {"challenge_key": k, "challenge_label": ch_map[k], "count": int(v), "pct": round(v / n_pose * 100.0, 1)}
        for k, v in pose_m["challenge_counts"].items()
    ]
    _write_csv(OUT_SD / "figs2_pose_challenges.csv", list(ch_rows[0].keys()), ch_rows)

    res_rows = [
        {
            "case_id": c["case_id"],
            "pdb_id": c["pdb_id"],
            "domain": c["domain"],
            "experimental_method": c.get("experimental_method") or "Unknown",
            "resolution_A": c.get("resolution_A") if c.get("resolution_A") is not None else "",
            "is_apo": bool(c.get("is_apo")),
        }
        for c in pose_m["cases"]
    ]
    _write_csv(OUT_SD / "figs2_pose_resolutions.csv", list(res_rows[0].keys()), res_rows)

    # 5. figs2_mut_targets_sites.csv
    tgt_counter: Dict[str, Counter] = defaultdict(Counter)
    tgt_section: Dict[str, str] = {}
    for c in mut_m["cases"]:
        t = c["target"]
        tgt_section[t] = c["section"]
        tgt_counter[t][c["split"]] += 1
        tgt_counter[t][f"site_{c['site_class']}"] += 1
        tgt_counter[t]["total"] += 1

    mut_rows = []
    for t, cnt in sorted(tgt_counter.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
        role = "Dev (8 targets)" if cnt["dev"] > 0 else "Unseen test (13 targets)"
        mut_rows.append({
            "target": t,
            "section": tgt_section[t],
            "target_role": role,
            "total": cnt["total"],
            "dev": cnt["dev"],
            "test_unseen_targets": cnt["test_unseen_targets"],
            "test_seen_target_hard_neg": cnt["test_seen_target_hard_neg"],
            "direct_pocket": cnt["site_direct_pocket"],
            "second_shell": cnt["site_second_shell"],
            "allosteric_distal": cnt["site_allosteric_distal"],
        })
    _write_csv(OUT_SD / "figs2_mut_targets_sites.csv", list(mut_rows[0].keys()), mut_rows)

    # 6. figs2_mech_subtypes.csv (mechanistic subtype breakdown)
    mech_hard_rows = json.loads(
        (AGRO_V1 / "final_eval_outputs/agrobench_mech_hardened/agrobench_mech_rows.json").read_text(encoding="utf-8")
    )["rows"]
    mech_c = Counter((c["pillar"], c["subtype"]) for c in mech_hard_rows)
    mech_rows = [
        {"pillar": pil, "subtype": sub, "count": cnt}
        for (pil, sub), cnt in sorted(mech_c.items())
    ]
    _write_csv(OUT_SD / "figs2_mech_subtypes.csv", ["pillar", "subtype", "count"], mech_rows)

    # 7. Layer 1 alignment and channel attribution data (PB-120 + PLINDER-95)
    b1_pb = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_pb120/stageB1plus_pb120_summary.json").read_text())
    b1_pl = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_plinder95/stageB1plus_plinder95_summary.json").read_text())

    kabsch_rows: List[Dict[str, Any]] = []
    for ds_lbl, obj in [("PB-120", b1_pb), ("PLINDER-95", b1_pl)]:
        for c in obj["boltz_diagnostics"]["boltz_realigned_cases"]:
            if c.get("global_ca_rmsd") is None or c.get("local_ca_rmsd") is None:
                continue
            kabsch_rows.append({
                "id": c["id"],
                "dataset": ds_lbl,
                "global_ca_rmsd": round(float(c["global_ca_rmsd"]), 4),
                "local_ca_rmsd": round(float(c["local_ca_rmsd"]), 4),
            })
    _write_csv(OUT_SD / "fig2_mech_b1_kabsch_align.csv", list(kabsch_rows[0].keys()), kabsch_rows)

    rows215 = b1_pb["rows"] + b1_pl["rows"]
    raw_bz_pb_n = sum(1 for r in rows215 if r.get("old_boltz2_pb"))
    agro_pb_n = sum(1 for r in rows215 if r.get("agrodock_pb"))

    grp_tot: Counter = Counter()
    grp_hit: Counter = Counter()
    for r in rows215:
        s = str(r.get("source") or "")
        if s.startswith("ch0"):
            g = "Ch0 Repair"
        elif s.startswith("ch1"):
            g = "Ch1 Phys-DL"
        elif s.startswith("ch2") or s.startswith("ch3"):
            g = "Ch2/3 Rescue"
        elif s.startswith("ch6"):
            g = "Ch6 Dual-CF"
        elif s.startswith("ch7"):
            g = "Ch7 Veto-Sw"
        elif "cofactor" in s:
            g = "Cofactor-CF"
        else:
            g = "Native Base"
        grp_tot[g] += 1
        if r.get("agrodock_hit"):
            grp_hit[g] += 1

    ch_order = ["Native Base", "Cofactor-CF", "Ch7 Veto-Sw", "Ch1 Phys-DL", "Ch0 Repair", "Ch2/3 Rescue", "Ch6 Dual-CF"]
    b2_rows = [
        {
            "channel_group": g,
            "hit_n": grp_hit[g],
            "total_n": grp_tot[g],
            "hit_pct": round(grp_hit[g] / grp_tot[g] * 100.0, 1) if grp_tot[g] else 0.0,
        }
        for g in ch_order if grp_tot[g] > 0
    ]
    _write_csv(OUT_SD / "fig2_mech_b2_channels_215.csv", list(b2_rows[0].keys()), b2_rows)

    # 8. Layer 2 Apo-16 IFD and mutant-IFD validation data
    apo_d = json.loads((REPO_ROOT / "benchmarks/agrobench_v1/frozen_eval_results/apo_16_summary.json").read_text())
    c1_rows: List[Dict[str, Any]] = []
    for r in apo_d["rows"]:
        rg = float(r["rigid_apo_rmsd"])
        sf = float(r["sprintD_final"]["rmsd"])
        c1_rows.append({
            "dev_case": r["dev_case"],
            "rigid_rmsd": round(rg, 4),
            "ifd_rmsd": round(sf, 4),
            "rigid_rmsd_cap": round(min(rg, 16.0), 4),
            "ifd_rmsd_cap": round(min(sf, 16.0), 4),
            "rigid_hit": bool(rg <= 2.0),
            "ifd_hit": bool(r["sprintD_final"]["hit"]),
        })
    _write_csv(OUT_SD / "fig2_mech_c1_apo16_ifd.csv", list(c1_rows[0].keys()), c1_rows)

    b4 = json.loads((REPO_ROOT / "benchmarks/agrobench_v1/frozen_eval_results/dev_mut_summary.json").read_text())
    act = b4["active_site_divergence_only_metrics"]
    c2_specs = [
        ("mmgbsa_inplace_ddg", "In-place MM/GBSA"),
        ("rigid_vinardo_delta", "Rigid Vinardo"),
        ("mmgbsa_mutant_ifd_ddg", "Mutant-IFD MM/GBSA"),
        ("agrodock_fused_ddg", "Dual-axis fused"),
    ]
    c2_rows = [
        {
            "variant_key": k,
            "method": lbl,
            "roc_auc": round(float(act[k]["roc_auc"]), 4),
            "spearman_rho": round(float(act[k]["spearman_rho"]), 4),
        }
        for k, lbl in c2_specs
    ]
    _write_csv(OUT_SD / "fig2_mech_c2_mut_ifd_auc.csv", list(c2_rows[0].keys()), c2_rows)

    # 9. fig2_bench_stats.json
    res_vals = [float(c["resolution_A"]) for c in pose_m["cases"] if c.get("resolution_A") is not None]
    stats_out = {
        "n_total": 574,
        "mech_layer1": {
            "kabsch_n": len(kabsch_rows),
            "global_ca_median": round(statistics.median(r["global_ca_rmsd"] for r in kabsch_rows), 2),
            "local_ca_median": round(statistics.median(r["local_ca_rmsd"] for r in kabsch_rows), 2),
            "pb215_raw_boltz_pb_pct": round(raw_bz_pb_n / len(rows215) * 100.0, 1),
            "pb215_agrodock_pb_pct": round(agro_pb_n / len(rows215) * 100.0, 1),
        },
        "mech_layer2": {
            "apo16_n": len(c1_rows),
            "apo16_rigid_hits": int(apo_d["rigid_apo_hits"]),
            "apo16_rigid_hit_pct": round(apo_d["rigid_apo_hits"] / len(c1_rows) * 100.0, 1),
            "apo16_ifd_hits": int(apo_d["sprintD_final_hits"]),
            "apo16_ifd_hit_pct": round(apo_d["sprintD_final_hits"] / len(c1_rows) * 100.0, 1),
            "apo16_rigid_med_rmsd": round(statistics.median(r["rigid_rmsd"] for r in c1_rows), 2),
            "apo16_ifd_med_rmsd": round(statistics.median(r["ifd_rmsd"] for r in c1_rows), 2),
            "bench04_active_n": int(b4["n_active_site_divergence_pairs"]),
            "bench04_distal_n": int(b4["n_distal_control_pairs"]),
            "bench04_distal_zero_drift_n": int(b4["distal_control_zero_drift"]["ddg_sprintd_kcal"]["exact_zero"]),
        },
        "pb_unseen160": {
            "n": n_pb,
            "overlap_pb120_pdb": int(pb160_m["overlap_pb120_pdb_n"]),
            "overlap_plinder95_pdb": int(pb160_m["overlap_plinder95_pdb_n"]),
            "overlap_dev53_pdb": int(pb160_m["overlap_dev53_pdb_n"]),
            "seq_lt_30_n": sum(x < 30.0 for x in pb_sids),
            "seq_lt_30_pct": round(sum(x < 30.0 for x in pb_sids) / n_pb * 100.0, 1),
            "seq_lt_40_n": sum(x < 40.0 for x in pb_sids),
            "seq_lt_40_pct": round(sum(x < 40.0 for x in pb_sids) / n_pb * 100.0, 1),
            "median_seqid_pct": round(statistics.median(pb_sids), 1),
        },
        "agrobench_pose": {
            "n": n_pose,
            "unique_pdbs": len({c["pdb_id"].lower() for c in pose_m["cases"]}),
            "in_prior_general_bench_n": int(pose_m["in_prior_general_bench_n"]),
            "seq_lt_30_n": sum(x < 30.0 for x in pose_sids),
            "seq_lt_30_pct": round(sum(x < 30.0 for x in pose_sids) / n_pose * 100.0, 1),
            "seq_lt_40_n": sum(x < 40.0 for x in pose_sids),
            "seq_lt_40_pct": round(sum(x < 40.0 for x in pose_sids) / n_pose * 100.0, 1),
            "median_seqid_pct": round(statistics.median(pose_sids), 1),
            "n_holo": int(pose_m["n_holo"]),
            "n_apo_holo": int(pose_m["n_apo_holo_pairs"]),
            "res_n": len(res_vals),
            "res_median": round(statistics.median(res_vals), 2),
            "res_min": round(min(res_vals), 2),
            "res_max": round(max(res_vals), 2),
        },
        "agrobench_mut": {
            "n": n_mut,
            "n_dev": int(mut_m["n_dev"]),
            "n_test_unseen": int(mut_m["n_test_unseen_targets"]),
            "n_test_hard_neg": int(mut_m["n_test_seen_target_hard_neg"]),
            "dev_targets_n": len(mut_m["dev_targets"]),
            "test_unseen_targets_n": len(mut_m["test_unseen_targets"]),
            "dev_test_key_overlap": int(mut_m["dev_test_key_overlap"]),
            "site_counts": mut_m["counts_by_site_class"],
        },
        "agrobench_mech": {
            "n": n_mech,
            "pillars": mech_m["pillar_counts"],
        },
    }
    (OUT_SD / "fig2_bench_stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FIG2_MECH_DATA_OK:", json.dumps({"mech_layer1": stats_out["mech_layer1"], "mech_layer2": stats_out["mech_layer2"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
