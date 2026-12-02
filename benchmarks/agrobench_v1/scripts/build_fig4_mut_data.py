#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build source CSV and summary JSON files for Fig. 4 and Fig. S4 from AgroBench-Mut (n = 264)."""
from __future__ import annotations

import os

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
SRC_DIR = AGRO_V1 / "manuscript/source_data"
SUPP_DIR = AGRO_V1 / "manuscript/supplementary"
FE_MUT = AGRO_V1 / "final_eval_outputs/agrobench_mut"


def _bootstrap_ci_auc_pr(y: np.ndarray, x: np.ndarray, n_boot: int = 10000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, xb = y[idx], x[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        aucs.append(roc_auc_score(yb, xb))
        prs.append(average_precision_score(yb, xb))
    return (
        (round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)),
        (round(float(np.percentile(prs, 2.5)), 4), round(float(np.percentile(prs, 97.5)), 4)),
    )


def main() -> int:
    t2 = pd.read_csv(SUPP_DIR / "Table_S2_AgroBench_Mut_264_Pairs_DOIs_and_DualAxis_Scores.csv")
    rows_json = json.loads((FE_MUT / "agrobench_mut_rows.json").read_text(encoding="utf-8"))["rows"]
    rows_df = pd.DataFrame(rows_json)

    # Attach per-case dual-axis scores from agrodock_result.json
    extra = []
    for pid in rows_df["pair_id"]:
        spid = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(pid))[:120]
        p = FE_MUT / "agrodock_per_case" / spid / "agrodock_result.json"
        if not p.is_file():
            p = FE_MUT / "agrodock_per_case" / str(pid) / "agrodock_result.json"
        d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        extra.append({
            "pair_id": pid,
            "binding_axis": d.get("binding_axis_ddg_kcal"),
            "cat_axis": d.get("catalytic_risk_score"),
            "wt_dist_A": d.get("wt_target_min_dist_A"),
            "mut_dist_A": d.get("mutant_target_min_dist_A"),
            "shell_tier": d.get("shell_tier"),
            "mech_cls": d.get("mechanism_classification"),
            "min_ligand_iptm": d.get("cofold_min_iptm"),
        })
    df = rows_df.merge(pd.DataFrame(extra), on="pair_id", how="left")
    assert len(df) == 264, f"Expected 264 rows, got {len(df)}"

    # ------------------------------------------------------------------
    # 1. fig4_panel_b_cohorts.csv (four cohorts x 10 methods)
    # ------------------------------------------------------------------
    f4a = pd.read_csv(SRC_DIR / "fig4a_mut_test_roc_pr.csv")
    f4a["cov_pct"] = f4a["coverage_pct"].round(1)
    f4a["requires_cocrystal"] = f4a["method"].eq("autodock_vina_so")
    f4a["oom_limited_24gb"] = (f4a["method"].eq("boltz2_aff")) & (f4a["n_eval"] < f4a["n_total"])
    f4a.to_csv(SRC_DIR / "fig4_panel_b_cohorts.csv", index=False)

    # ------------------------------------------------------------------
    # 2. fig4_panel_c_test164_heatmap.csv (Test-164 family breakdown)
    # ------------------------------------------------------------------
    t_test = df[df["split"] != "dev"].copy()
    assert len(t_test) == 164

    hm_methods = [
        ("agrodock", "AgroDock"),
        ("boltz2_aff", "Boltz-2"),
        ("gnina_cnnaffinity", "CNNaff"),
        ("gnina_vinardo", "Vinardo"),
        ("autodock_vina_so", "Vina-SO*"),
        ("esm2_650m", "ESM-2"),
    ]
    strata_defs = [
        ("Site depth", "direct_pocket", "Direct pocket (n = 107)", t_test[t_test["site_class"] == "direct_pocket"]),
        ("Site depth", "second_shell", "Second shell (n = 31)", t_test[t_test["site_class"] == "second_shell"]),
        ("Site depth", "allosteric_distal", "Allosteric distal (n = 26)", t_test[t_test["site_class"] == "allosteric_distal"]),
        ("Agro domain", "3A", "3A Fungicide (n = 36)", t_test[t_test["section"] == "3A"]),
        ("Agro domain", "3B", "3B Herbicide (n = 18)", t_test[t_test["section"] == "3B"]),
        ("Agro domain", "3C", "3C Horm./For. (n = 13)", t_test[t_test["section"] == "3C"]),
        ("Agro domain", "3D", "3D Cat./Allo. (n = 23)", t_test[t_test["section"] == "3D"]),
        ("Agro domain", "3E_Insecticide", "3E Insecticide (n = 74)", t_test[t_test["section"] == "3E_Insecticide"]),
    ]
    hm_rows = []
    for grp, skey, slbl, gsub in strata_defs:
        n_tot = len(gsub)
        for mcol, mlbl in hm_methods:
            sub = gsub.dropna(subset=[mcol])
            n_cov = len(sub)
            auc = float(roc_auc_score(sub["y_binary"], sub[mcol])) if sub["y_binary"].nunique() == 2 else np.nan
            ap = float(average_precision_score(sub["y_binary"], sub[mcol])) if sub["y_binary"].nunique() == 2 else np.nan
            hm_rows.append({
                "group": grp,
                "stratum_key": skey,
                "stratum_label": slbl,
                "method": mcol,
                "method_label": mlbl,
                "roc_auc": round(auc, 4) if not np.isnan(auc) else np.nan,
                "pr_auc": round(ap, 4) if not np.isnan(ap) else np.nan,
                "n_cov": int(n_cov),
                "n_total": int(n_tot),
                "cov_pct": round(n_cov / n_tot * 100.0, 1),
            })
    pd.DataFrame(hm_rows).to_csv(SRC_DIR / "fig4_panel_c_test164_heatmap.csv", index=False)

    # ------------------------------------------------------------------
    # 3. fig4_panel_d_flips_summary.csv & fig4_panel_d_flips_showcase.csv
    # ------------------------------------------------------------------
    f4c = pd.read_csv(SRC_DIR / "fig4c_specificity_flip_cases.csv")
    split_map = dict(zip(df["pair_id"], df["split"]))
    esm_map = dict(zip(df["pair_id"], df["esm2_650m"]))
    f4c["pos_split"] = f4c["pos_pair_id"].map(split_map)
    f4c["neg_split"] = f4c["neg_pair_id"].map(split_map)
    f4c["any_test"] = (f4c["pos_split"] != "dev") | (f4c["neg_split"] != "dev")
    f4c["pos_esm2"] = f4c["pos_pair_id"].map(esm_map)
    f4c["neg_esm2"] = f4c["neg_pair_id"].map(esm_map)

    flip_summ = []
    for sname, sdf in [("ALL_99", f4c), ("ANY_TEST_67", f4c[f4c["any_test"]])]:
        n_all = len(sdf)
        for mlbl, pc, nc in [
            ("AgroDock", "pos_agro", "neg_agro"),
            ("Boltz-2†", "pos_boltz2", "neg_boltz2"),
            ("Vina-SO*", "pos_vina_so", "neg_vina_so"),
            ("Vinardo", "pos_gnina_vinardo", "neg_gnina_vinardo"),
            ("ESM-2", "pos_esm2", "neg_esm2"),
        ]:
            sub = sdf.dropna(subset=[pc, nc])
            diff = sub[pc] - sub[nc]
            wins = int((diff > 0).sum())
            ties = int((diff == 0).sum())
            n_cov = len(sub)
            p_val = float(stats.binomtest(wins, n_cov, 0.5, alternative="greater").pvalue) if n_cov > 0 else 1.0
            flip_summ.append({
                "subset": sname,
                "method_label": mlbl,
                "n_total": n_all,
                "n_cov": n_cov,
                "cov_pct": round(n_cov / n_all * 100.0, 1),
                "wins": wins,
                "ties": ties,
                "acc_pct": round(wins / n_cov * 100.0, 1) if n_cov else 0.0,
                "binom_p": p_val,
            })
    pd.DataFrame(flip_summ).to_csv(SRC_DIR / "fig4_panel_d_flips_summary.csv", index=False)

    # Curated cross-resistance flip showcase pairs
    showcase_specs = [
        ("b4_06_cytb__pyraclostrobin__G143A", "b4_12_cytb__metyltetraprole__G143A", "Cytb G143A", "Pyraclostrobin", "Metyltetraprole", "Fungicide"),
        ("mut_090_Cytb_Qo__picoxystrobin__G143A", "b4_12_cytb__metyltetraprole__G143A", "Cytb G143A", "Picoxystrobin*", "Metyltetraprole", "Fungicide"),
        ("b4_01_cytb__azoxystrobin__G143A", "b4_12_cytb__metyltetraprole__G143A", "Cytb G143A", "Azoxystrobin", "Metyltetraprole", "Fungicide"),
        ("b4_38_sdh__fluxapyroxad__B_H216Y_eqH272Y", "mut_075_SDH_2FBW__isofetamid__B_H216Y_eqH272Y", "SDH H216Y", "Fluxapyroxad", "Isofetamid*", "Fungicide"),
        ("b4_34_sdh__boscalid__B_H216Y_eqH272Y", "mut_075_SDH_2FBW__isofetamid__B_H216Y_eqH272Y", "SDH H216Y", "Boscalid", "Isofetamid*", "Fungicide"),
        ("b4_35_sdh__boscalid__B_H216R_eqH272R", "b4_42_sdh__fluopyram__B_H216R_eqH272R", "SDH H216R", "Boscalid", "Fluopyram", "Fungicide"),
        ("b4_29_als__imazethapyr__S653N", "mut_109_ALS_1YBH__flumetsulam__A_S653N", "ALS S653N", "Imazethapyr", "Flumetsulam*", "Herbicide"),
        ("mut_110_ALS_1YBH__bispyribac_sodium__A_S653N", "mut_109_ALS_1YBH__flumetsulam__A_S653N", "ALS S653N", "Bispyribac*", "Flumetsulam*", "Herbicide"),
        ("mut_019_AgAChE_5X61B__paraoxon__B_F449Y", "mut_025_AgAChE_5X61B__bt7__B_F449Y", "AgAChE F449Y", "Paraoxon*", "BT7*", "Insecticide"),
    ]
    sh_rows = []
    for idx, (pid_p, pid_n, m_lbl, lig_p, lig_n, dom) in enumerate(showcase_specs, 1):
        m = f4c[(f4c["pos_pair_id"] == pid_p) & (f4c["neg_pair_id"] == pid_n)]
        assert len(m) == 1, f"Missing showcase pair: {pid_p} vs {pid_n}"
        r = m.iloc[0]
        assert r["agro_margin"] > 0, f"Showcase margin not positive: {pid_p} vs {pid_n}"
        sh_rows.append({
            "order": idx,
            "domain": dom,
            "mutant_label": m_lbl,
            "pos_ligand_label": lig_p,
            "neg_ligand_label": lig_n,
            "pair_label": f"{m_lbl} | {lig_p} vs {lig_n}",
            "pos_agro": float(r["pos_agro"]),
            "neg_agro": float(r["neg_agro"]),
            "agro_margin": float(r["agro_margin"]),
            "pos_boltz2": r["pos_boltz2"],
            "neg_boltz2": r["neg_boltz2"],
            "pos_vinardo": float(r["pos_gnina_vinardo"]),
            "neg_vinardo": float(r["neg_gnina_vinardo"]),
            "esm2_val": float(r["pos_esm2"]),
            "pos_split": str(r["pos_split"]),
            "neg_split": str(r["neg_split"]),
        })
    pd.DataFrame(sh_rows).to_csv(SRC_DIR / "fig4_panel_d_flips_showcase.csv", index=False)

    # ------------------------------------------------------------------
    # 4. fig4_panel_e_quant_points.csv & fig4_panel_e_quant_methods.csv
    # ------------------------------------------------------------------
    f4d = pd.read_csv(SRC_DIR / "fig4d_quant_correlation.csv")
    f4d = f4d.merge(df[["pair_id", "esm2_650m", "interformer", "gnina_cnnaffinity", "binding_axis", "cat_axis"]], on="pair_id", how="left")
    f4d["split_group"] = np.where(f4d["split"] == "dev", "Dev (n = 56)", "Test (n = 122)")
    f4d.to_csv(SRC_DIR / "fig4_panel_e_quant_points.csv", index=False)

    q_methods = [
        ("agrodock_score", "AgroDock"),
        ("gnina_cnnscore", "CNNscore"),
        ("autodock_vina_so", "Vina-SO*"),
        ("gnina_vinardo", "Vinardo"),
        ("interformer", "InterFormer"),
        ("boltz2_aff", "Boltz-2†"),
        ("openmm_mmgbsa", "MM/GBSA"),
        ("esm2_650m", "ESM-2"),
    ]
    qm_rows = []
    for sname, sdf in [("All (n = 178)", f4d), ("Test-only (n = 122)", f4d[f4d["split"] != "dev"])]:
        for col, mlbl in q_methods:
            sub = sdf.dropna(subset=["lit_log10_rf", col])
            rho, sp_p = stats.spearmanr(sub["lit_log10_rf"], sub[col])
            pr, pr_p = stats.pearsonr(sub["lit_log10_rf"], sub[col])
            qm_rows.append({
                "subset": sname,
                "method": col,
                "method_label": mlbl,
                "n_cov": int(len(sub)),
                "n_total": int(len(sdf)),
                "cov_pct": round(len(sub) / len(sdf) * 100.0, 1),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(sp_p),
                "pearson_r": round(float(pr), 4),
                "pearson_p": float(pr_p),
            })
    pd.DataFrame(qm_rows).to_csv(SRC_DIR / "fig4_panel_e_quant_methods.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Supplementary Fig. S4 source data
    # ------------------------------------------------------------------
    # S4b: Dual-axis ablation metrics
    da_rows = []
    for cname, cdf in [("Test (n = 164)", t_test), ("All (n = 264)", df)]:
        for sc_key, sc_lbl in [
            ("all", "Overall"),
            ("direct_pocket", "Direct pocket"),
            ("second_shell", "Second shell"),
            ("allosteric_distal", "Allosteric distal"),
        ]:
            sub = cdf if sc_key == "all" else cdf[cdf["site_class"] == sc_key]
            for col, mlbl in [
                ("agrodock", "AgroDock (Dual-axis)"),
                ("binding_axis", "Binding axis only"),
                ("cat_axis", "Catalytic/Evo axis only"),
                ("esm2_650m", "ESM-2 650M"),
            ]:
                s = sub.dropna(subset=[col])
                auc = float(roc_auc_score(s["y_binary"], s[col]))
                ap = float(average_precision_score(s["y_binary"], s[col]))
                da_rows.append({
                    "cohort": cname,
                    "site_class": sc_key,
                    "site_label": f"{sc_lbl} ({len(sub)})",
                    "axis": mlbl,
                    "n_total": int(len(sub)),
                    "roc_auc": round(auc, 4),
                    "pr_auc": round(ap, 4),
                })
    pd.DataFrame(da_rows).to_csv(SRC_DIR / "figs4_panel_b_dual_axis.csv", index=False)

    # S4c: Unseen insecticide family breakdown across six targets
    ed3 = pd.read_csv(SRC_DIR / "ed_fig3_mut_tiers_domains.csv")
    s4c = ed3[ed3["group"] == "by_insecticide_target_3E"].copy()
    # Compute ESM-2 per-target ROC-AUC
    esm_rows = []
    for sec_lbl, tgt_key in [
        ("3E DmAChE (n=16)", "ache_dm"),
        ("3E AgAChE (n=12)", "ache_ag"),
        ("3E nAChR (n=16)", "nachr"),
        ("3E RyR (n=14)", "ryr"),
        ("3E GABA-Rdl (n=8)", "gaba"),
        ("3E VGSC (n=8)", "vgsc"),
    ]:
        sub = t_test[t_test["target"] == tgt_key]
        esm_rows.append({
            "group": "by_insecticide_target_3E",
            "section_label": sec_lbl,
            "method": "esm2_650m",
            "roc_auc": round(float(roc_auc_score(sub["y_binary"], sub["esm2_650m"])), 4),
            "pr_auc": round(float(average_precision_score(sub["y_binary"], sub["esm2_650m"])), 4),
            "n_total": int(len(sub)),
        })
    s4c_all = pd.concat([s4c, pd.DataFrame(esm_rows)], ignore_index=True)
    s4c_all.to_csv(SRC_DIR / "figs4_panel_c_insecticide_targets.csv", index=False)

    # S4e: Cross-resistance reversal breakdown across 12 target families
    tgt_name_map = {
        "cytb": "Cytb Qo", "sdh": "SDH", "epsps": "EPSPS", "cyp51": "CYP51",
        "als": "ALS", "nachr": "nAChR", "ppo2": "PPO2", "ache_ag": "AgAChE",
        "ryr": "RyR", "ache_dm": "DmAChE", "accase": "ACCase", "gaba": "GABA-Rdl",
    }
    ft_rows = []
    for tgt, g in f4c.groupby("target"):
        n_p = len(g)
        w_agro = int((g["agro_margin"] > 0).sum())
        w_vin = int(((g["pos_gnina_vinardo"] - g["neg_gnina_vinardo"]) > 0).sum())
        gb = g.dropna(subset=["pos_boltz2", "neg_boltz2"])
        w_bz = int(((gb["pos_boltz2"] - gb["neg_boltz2"]) > 0).sum()) if len(gb) else 0
        ft_rows.append({
            "target": tgt,
            "target_label": tgt_name_map.get(tgt, tgt),
            "n_pairs": int(n_p),
            "agro_wins": w_agro,
            "agro_acc_pct": round(w_agro / n_p * 100.0, 1),
            "vinardo_wins": w_vin,
            "vinardo_acc_pct": round(w_vin / n_p * 100.0, 1),
            "boltz2_cov": int(len(gb)),
            "boltz2_wins": w_bz,
            "boltz2_acc_pct": round(w_bz / len(gb) * 100.0, 1) if len(gb) else np.nan,
            "has_test_pair": bool(g["any_test"].any()),
        })
    pd.DataFrame(ft_rows).sort_values(["agro_acc_pct", "n_pairs"], ascending=[False, False]).to_csv(
        SRC_DIR / "figs4_panel_e_flips_by_target.csv", index=False
    )

    # ------------------------------------------------------------------
    # 6. fig4_summary_stats.json
    # ------------------------------------------------------------------
    summary_stats = {
        "n_total": 264,
        "n_dev": int((df["split"] == "dev").sum()),
        "n_test": int((df["split"] != "dev").sum()),
        "n_unseen": int((df["split"] == "test_unseen_targets").sum()),
        "n_hardneg": int((df["split"] == "test_seen_target_hard_neg").sum()),
        "boltz2_missing_test": int(t_test["boltz2_aff"].isna().sum()),
        "boltz2_missing_targets_gt700aa": ["COMT (1KYZ_AE, 711 aa)", "ALS (1YBH_AD, 1,162 aa)", "ACCase (1UYR_AB, 1,355–1,393 aa)"],
        "test_all_agro": f4a[(f4a["cohort"] == "test_all_164") & (f4a["method"] == "agrodock")].iloc[0].to_dict(),
        "unseen_agro": f4a[(f4a["cohort"] == "test_unseen_targets_116") & (f4a["method"] == "agrodock")].iloc[0].to_dict(),
        "flips_summary": flip_summ,
        "quant_summary": qm_rows,
        "dual_axis_allosteric_test": [
            r for r in da_rows if r["cohort"] == "Test (n = 164)" and r["site_class"] == "allosteric_distal"
        ],
    }
    (SRC_DIR / "fig4_summary_stats.json").write_text(json.dumps(summary_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("BUILD_FIG4_DATA_OK")
    print("flips ALL_99:", [r for r in flip_summ if r["subset"] == "ALL_99"])
    print("quant Test-122 top3:", [r for r in qm_rows if r["subset"] == "Test-only (n = 122)"][:4])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY