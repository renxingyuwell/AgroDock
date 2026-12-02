#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build derived source CSV and summary JSON files for Fig. 3 and Fig. S3."""
from __future__ import annotations

import os

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
SRC_DIR = AGRO_V1 / "manuscript/source_data"
SUP_DIR = AGRO_V1 / "manuscript/supplementary"
FIG_DIR = AGRO_V1 / "manuscript/figures"
DOCX_DIR = AGRO_V1 / "manuscript/docx"

METHOD_ORDER = [
    ("agrodock", "AgroDock"),
    ("boltz2", "Boltz-2"),
    ("st_gnina", "GNINA v1.3.2"),
    ("autodock_vina", "AutoDock Vina v1.2.5"),
    ("interformer", "InterFormer"),
    ("diffdock", "DiffDock-L"),
]


def archive_old_fig3() -> list[str]:
    moved: list[str] = []
    fig_arch = FIG_DIR / "_archive_v1"
    docx_arch = DOCX_DIR / "_archive_v1"
    fig_arch.mkdir(parents=True, exist_ok=True)
    docx_arch.mkdir(parents=True, exist_ok=True)

    for ext in (".pdf", ".svg", ".png", ".tiff"):
        p = FIG_DIR / f"Fig3_agrobench_pose{ext}"
        if p.exists():
            dst = fig_arch / p.name
            shutil.move(str(p), str(dst))
            moved.append(str(dst))

    old_docx = DOCX_DIR / "Fig3_agrobench_pose_cn.docx"
    if old_docx.exists():
        dst = docx_arch / old_docx.name
        shutil.move(str(old_docx), str(dst))
        moved.append(str(dst))
    return moved


def build_fig3e_accuracy_vs_pbvalid() -> pd.DataFrame:
    df_pb = pd.read_csv(SRC_DIR / "fig2a_pb_unseen160_main.csv")
    df_pb = df_pb[(df_pb["cohort"] == "all") & (df_pb["method"] != "protenix")].copy()

    df_agro = pd.read_csv(SRC_DIR / "fig3a_agro_pose_domains.csv")
    df_agro = df_agro[(df_agro["slice"] == "all") & (df_agro["method"] != "protenix")].copy()

    df_chk = pd.read_csv(SRC_DIR / "ed_fig5_pb_checks.csv")
    pb_val_map = (
        df_chk[["dataset", "method", "pb_valid_pct"]]
        .drop_duplicates()
        .set_index(["dataset", "method"])["pb_valid_pct"]
        .to_dict()
    )

    rows = []
    for method, label in METHOD_ORDER:
        r_pb = df_pb[df_pb["method"] == method].iloc[0]
        r_ag = df_agro[df_agro["method"] == method].iloc[0]
        pb_hit_n = int(r_pb["top1_hit_n"])
        ag_hit_n = int(r_ag["top1_hit_n"])
        comb_hit_n = pb_hit_n + ag_hit_n
        comb_pct = round(100.0 * comb_hit_n / 242.0, 2)

        rows.append(
            {
                "dataset": "PB-Unseen-160",
                "dataset_label": "PB-Unseen-160 (n=160)",
                "n_total": 160,
                "method": method,
                "method_label": label,
                "top1_hit_n": pb_hit_n,
                "top1_hit_pct": float(r_pb["top1_hit_pct"]),
                "pb_valid_pct": float(pb_val_map[("PB-Unseen-160", method)]),
                "median_rmsd": float(r_pb["median_rmsd"]),
                "combined_242_hit_n": comb_hit_n,
                "combined_242_hit_pct": comb_pct,
            }
        )
        rows.append(
            {
                "dataset": "AgroBench-Pose",
                "dataset_label": "AgroBench-Pose (n=82)",
                "n_total": 82,
                "method": method,
                "method_label": label,
                "top1_hit_n": ag_hit_n,
                "top1_hit_pct": float(r_ag["top1_hit_pct"]),
                "pb_valid_pct": float(pb_val_map[("AgroBench-Pose", method)]),
                "median_rmsd": float(r_ag["median_rmsd"]),
                "combined_242_hit_n": comb_hit_n,
                "combined_242_hit_pct": comb_pct,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(SRC_DIR / "fig3e_accuracy_vs_pbvalid.csv", index=False)
    return out


def build_figs3d_paired_242() -> tuple[pd.DataFrame, dict]:
    pb = pd.read_csv(SUP_DIR / "Table_S5_PB_Unseen160_and_Ch0_Ch7_Consensus_Audit.csv")
    ag = pd.read_csv(SUP_DIR / "Table_S1_AgroBench_Pose_82_Complexes_and_Results.csv")

    pb_sub = pb[["case_id", "pdb_id", "agrodock_rmsd", "agrodock_hit", "boltz2_rmsd", "boltz2_hit"]].copy()
    pb_sub.insert(0, "dataset", "PB-Unseen-160")

    ag_sub = ag[["case_id", "pdb_id", "agrodock_rmsd", "agrodock_hit", "boltz2_rmsd", "boltz2_hit"]].copy()
    ag_sub.insert(0, "dataset", "AgroBench-Pose")

    df = pd.concat([pb_sub, ag_sub], ignore_index=True)
    df["agrodock_hit"] = df["agrodock_hit"].astype(bool)
    df["boltz2_hit"] = df["boltz2_hit"].astype(bool)
    df["agrodock_empty"] = df["agrodock_rmsd"].isna()
    df["boltz2_empty"] = df["boltz2_rmsd"].isna()

    def _grp(r):
        if r["agrodock_hit"] and r["boltz2_hit"]:
            return "Both hit"
        if r["agrodock_hit"] and not r["boltz2_hit"]:
            return "AgroDock-only"
        if not r["agrodock_hit"] and r["boltz2_hit"]:
            return "Boltz-2-only"
        return "Both miss"

    df["outcome_group"] = df.apply(_grp, axis=1)
    df.to_csv(SRC_DIR / "figs3d_paired_242.csv", index=False)

    agro_only = int((df["outcome_group"] == "AgroDock-only").sum())
    bz_only = int((df["outcome_group"] == "Boltz-2-only").sum())
    both_hit = int((df["outcome_group"] == "Both hit").sum())
    both_miss = int((df["outcome_group"] == "Both miss").sum())
    mcnemar_242_p = float(binomtest(agro_only, agro_only + bz_only, 0.5).pvalue)

    bz_empty_total = int(df["boltz2_empty"].sum())
    bz_empty_rescued = int((df["boltz2_empty"] & df["agrodock_hit"]).sum())
    agro_empty_total = int(df["agrodock_empty"].sum())

    # Subset consistency checks
    pb_a_only = int(((pb_sub["agrodock_hit"] == True) & (pb_sub["boltz2_hit"] != True)).sum())
    pb_b_only = int(((pb_sub["agrodock_hit"] != True) & (pb_sub["boltz2_hit"] == True)).sum())

    ag_holo = ag[ag["is_apo"] == False]
    ag_holo_a_only = int(((ag_holo["agrodock_hit"] == True) & (ag_holo["boltz2_hit"] != True)).sum())
    ag_holo_b_only = int(((ag_holo["agrodock_hit"] != True) & (ag_holo["boltz2_hit"] == True)).sum())
    holo_p = float(binomtest(ag_holo_a_only, ag_holo_a_only + ag_holo_b_only, 0.5).pvalue)

    # 3D showcase complex metrics
    row_1ybh = ag[ag["pdb_id"] == "1YBH"].iloc[0]
    row_8y40 = ag[ag["pdb_id"] == "8Y40"].iloc[0]

    stats = {
        "combined_242": {
            "n_total": int(len(df)),
            "agrodock_hit_n": int(df["agrodock_hit"].sum()),
            "agrodock_hit_pct": round(100.0 * df["agrodock_hit"].sum() / len(df), 2),
            "boltz2_hit_n": int(df["boltz2_hit"].sum()),
            "boltz2_hit_pct": round(100.0 * df["boltz2_hit"].sum() / len(df), 2),
            "both_hit_n": both_hit,
            "agrodock_only_n": agro_only,
            "boltz2_only_n": bz_only,
            "both_miss_n": both_miss,
            "mcnemar_exact_p": mcnemar_242_p,
            "boltz2_empty_total": bz_empty_total,
            "boltz2_empty_rescued_by_agrodock": bz_empty_rescued,
            "agrodock_empty_total": agro_empty_total,
        },
        "pb_unseen_160": {
            "n": 160,
            "agrodock_only_vs_boltz2": pb_a_only,
            "boltz2_only_vs_agrodock": pb_b_only,
            "mcnemar_exact_p": float(binomtest(pb_a_only, pb_a_only + pb_b_only, 0.5).pvalue),
        },
        "agrobench_pose_82": {
            "n": 82,
            "holo_n": int(len(ag_holo)),
            "holo_agrodock_hit_n": int(ag_holo["agrodock_hit"].sum()),
            "holo_agrodock_hit_pct": round(100.0 * ag_holo["agrodock_hit"].sum() / len(ag_holo), 1),
            "holo_boltz2_hit_n": int(ag_holo["boltz2_hit"].sum()),
            "holo_boltz2_hit_pct": round(100.0 * ag_holo["boltz2_hit"].sum() / len(ag_holo), 1),
            "holo_mcnemar_exact_p": holo_p,
        },
        "cases_3d": {
            "1YBH": {
                "case_id": str(row_1ybh["case_id"]),
                "target": str(row_1ybh["target"]),
                "agrodock_rmsd": round(float(row_1ybh["agrodock_rmsd"]), 2),
                "boltz2_rmsd": round(float(row_1ybh["boltz2_rmsd"]), 2),
                "gnina_rmsd": round(float(row_1ybh["st_gnina_rmsd"]), 2),
                "vina_rmsd": round(float(row_1ybh["autodock_vina_rmsd"]), 2),
                "interformer_rmsd": round(float(row_1ybh["interformer_rmsd"]), 2),
                "diffdock_rmsd": round(float(row_1ybh["diffdock_rmsd"]), 2),
                "channel": str(row_1ybh["agrodock_channel"]),
            },
            "8Y40": {
                "case_id": str(row_8y40["case_id"]),
                "target": str(row_8y40["target"]),
                "agrodock_rmsd": round(float(row_8y40["agrodock_rmsd"]), 2),
                "boltz2_rmsd": round(float(row_8y40["boltz2_rmsd"]), 2),
                "gnina_rmsd": round(float(row_8y40["st_gnina_rmsd"]), 2),
                "vina_rmsd": round(float(row_8y40["autodock_vina_rmsd"]), 2),
                "interformer_rmsd": round(float(row_8y40["interformer_rmsd"]), 2),
                "diffdock_rmsd": round(float(row_8y40["diffdock_rmsd"]), 2),
                "channel": str(row_8y40["agrodock_channel"]),
            },
        },
    }
    return df, stats


def main() -> int:
    moved = archive_old_fig3()
    df_e = build_fig3e_accuracy_vs_pbvalid()
    _, stats = build_figs3d_paired_242()
    stats["archived_files"] = moved
    (SRC_DIR / "fig3_pose_summary_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nfig3e rows:", len(df_e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
