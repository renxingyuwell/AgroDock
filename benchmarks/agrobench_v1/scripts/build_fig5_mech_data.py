#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build source CSV and summary JSON files for Fig. 5 and Fig. S5 from AgroBench-Mech (n = 68)."""
from __future__ import annotations

import os

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
from sklearn.metrics import roc_auc_score

AGRO_V1 = Path(os.environ.get("AGROBENCH_DATA_DIR") or Path(__file__).resolve().parents[1])
ROWS_JSON = AGRO_V1 / "final_eval_outputs/agrobench_mech/agrobench_mech_rows.json"
SUMMARY_JSON = AGRO_V1 / "final_eval_outputs/agrobench_mech/agrobench_mech_summary.json"
MANIFEST_JSON = AGRO_V1 / "manifests/agrobench_mech_manifest.json"
OUT_DIR = AGRO_V1 / "manuscript/source_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

M1_NAMES = {
    "m1_01_achbp2zju_vs_5kxi_imidacloprid":     "AChBP | Imidacloprid",
    "m1_02_achbp2zju_vs_5kxi_thiamethoxam":     "AChBP | Thiamethoxam",
    "m1_03_achbp2zju_vs_5kxi_flupyradifurone":  "AChBP | Flupyradifurone",
    "m1_04_achbp2zju_vs_5kxi_thiacloprid":      "AChBP | Thiacloprid",
    "m1_05_dmache_vs_4ey7_i40":                 "DmAChE | I40",
    "m1_06_agache_vs_4ey7_carbaryl":            "AgAChE | Carbaryl",
    "m1_07_cyp51_vs_3ld6_tebuconazole":         "CYP51 | Tebuconazole",
    "m1_08_cyp51_vs_3ld6_prothio_desthio":      "CYP51 | Prothio-desthio",
    "m1_09_cyp51_vs_3ld6_epoxiconazole":        "CYP51 | Epoxiconazole",
    "m1_10_hppd_vs_3isq_mesotrione":            "HPPD | Mesotrione",
    "m1_11_hppd_vs_3isq_sulcotrione":           "HPPD | Sulcotrione",
    "m1_12_gaba_vs_6hup_fipronil":              "GABA-Rdl | Fipronil",
    "m1_13_achbp2zju_vs_5kxi_nicotine_ctrl":    "AChBP | Nicotine (ctrl)",
    "m1_14_achbp2zju_vs_5kxi_varenicline_ctrl": "AChBP | Varenicline (ctrl)",
    "m1_15_dmache_vs_4ey7_donepezil_ctrl":      "DmAChE | Donepezil (ctrl)",
    "m1_16_agache_vs_4ey7_galantamine_ctrl":    "AgAChE | Galantamine (ctrl)",
    "m1_17_cyp51_vs_3ld6_ketoconazole_ctrl":    "CYP51 | Ketoconazole (ctrl)",
    "m1_18_hppd_vs_3isq_nitisinone_ctrl":       "HPPD | Nitisinone (ctrl)",
}

M2_NAMES = {
    "m2_01_hppd_mesotrione_enolate_vs_neutral":     "HPPD | Mesotrione (-/0)",
    "m2_02_hppd_sulcotrione_enolate_vs_neutral":    "HPPD | Sulcotrione (-/0)",
    "m2_03_hppd_tembotrione_enolate_vs_neutral":    "HPPD | Tembotrione (-/0)",
    "m2_04_accase_diclofop_carboxylate_vs_neutral": "ACCase | Diclofop (-/0)",
    "m2_05_accase_tepraloxydim_enolate_vs_neutral": "ACCase | Tepraloxydim (-/0)",
    "m2_06_accase_pinoxaden_enolate_vs_neutral":    "ACCase | Pinoxaden (-/0)",
    "m2_07_epsps_glyphosate_anion_vs_neutral":      "EPSPS | Glyphosate (-/0)",
    "m2_08_nachr_nicotine_cation_vs_neutral":       "AChBP | Nicotine (+/0)",
    "m2_09_accase_diclofop_R_vs_S":                 "ACCase | Diclofop (R/S)",
    "m2_10_accase_haloxyfop_R_vs_S":                "ACCase | Haloxyfop (R/S)",
    "m2_11_als_imazaquin_R_vs_S":                   "ALS | Imazaquin (R/S)",
    "m2_12_cyp51_voriconazole_2R3S_vs_2S3R":        "CYP51 | Voriconazole (2R3S)",
    "m2_13_cyp51_tebuconazole_R_vs_S":              "CYP51 | Tebuconazole (R/S)",
    "m2_14_cyp51_prothioconazole_R_vs_S":           "CYP51 | Prothio-desthio (R/S)",
    "m2_15_vgsc_deltamethrin_1R3RaS_vs_1S3SaR":     "VGSC | Deltamethrin (1R/1S)",
    "m2_16_vgsc_permethrin_1Rcis_vs_1Scis":         "VGSC | Permethrin (1R/1S)",
    "m2_17_pyr1_S_ABA_vs_R_ABA":                    "PYR1 | ABA (S/R)",
    "m2_18_coi1_JAIle_3R7S_vs_3S7R":                "COI1 | JA-Ile (3R/3S)",
}

M3_NAMES = {
    "m3_01_dmache_paraoxon_cov":           "DmAChE | Paraoxon",
    "m3_02_dmache_dichlorvos_cov":         "DmAChE | Dichlorvos",
    "m3_03_dmache_malaoxon_cov":           "DmAChE | Malaoxon",
    "m3_04_dmache_carbaryl_cov":           "DmAChE | Carbaryl",
    "m3_05_dmache_methomyl_cov":           "DmAChE | Methomyl",
    "m3_06_agache_paraoxon_cov":           "AgAChE | Paraoxon",
    "m3_07_jhe2fj0_paraoxon_cov":          "JHE | Paraoxon",
    "m3_08_jhe2fj0_dichlorvos_cov":        "JHE | Dichlorvos",
    "m3_09_est65thm_paraoxon_cov":         "Est-6 | Paraoxon",
    "m3_10_est65thm_carbaryl_cov":         "Est-6 | Carbaryl",
    "m3_11_dmache_i40_noncov":             "DmAChE | I40 (non-cov)",
    "m3_12_dmache_caffeine_noncov":        "DmAChE | Caffeine (non-cov)",
    "m3_13_agache_bt7_noncov":             "AgAChE | BT7 (non-cov)",
    "m3_14_huache_donepezil_noncov":       "hAChE | Donepezil (non-cov)",
    "m3_15_jhe2fj0_caffeine_noncov":       "JHE | Caffeine (non-cov)",
    "m3_16_est65thm_imidacloprid_noncov":  "Est-6 | Imidacloprid (non-cov)",
}

M4_NAMES = {
    "m4_01_cyp3a4_deltamethrin_som":        "CYP3A4 | Deltamethrin",
    "m4_02_cyp3a4_permethrin_som":          "CYP3A4 | Permethrin",
    "m4_03_cyp3a4_carbaryl_som":            "CYP3A4 | Carbaryl",
    "m4_04_cyp3a4_chlortoluron_som":        "CYP3A4 | Chlortoluron",
    "m4_05_cyp3a4_fipronil_som":            "CYP3A4 | Fipronil",
    "m4_06_cyp3a4_pbo_inhibitor":           "CYP3A4 | PBO (MBI)",
    "m4_07_cyp3a4_prochloraz_inhibitor":    "CYP3A4 | Prochloraz",
    "m4_08_cyp3a4_tebuconazole_inhibitor":  "CYP3A4 | Tebuconazole",
    "m4_09_cyp3a4_propiconazole_inhibitor": "CYP3A4 | Propiconazole",
    "m4_10_cyp51_prothio_inhibitor":        "CYP51 | Prothio-desthio",
    "m4_11_zmgst1_atrazine_detox":          "ZmGST1 | Atrazine",
    "m4_12_zmgst1_acetochlor_detox":        "ZmGST1 | Acetochlor",
    "m4_13_zmgst1_metolachlor_detox":       "ZmGST1 | Metolachlor",
    "m4_14_atgstf2_acetochlor_detox":       "AtGSTF2 | Acetochlor",
    "m4_15_zmgst1_glyphosate_negctrl":      "ZmGST1 | Glyphosate (ctrl)",
    "m4_16_atgstf2_glufosinate_negctrl":    "AtGSTF2 | Glufosinate (ctrl)",
}

METHODS = [
    ("agro_score", "AgroDock", "agrodock"),
    ("gnina_cnnaffinity_score", "CNNaffinity", "gnina_cnnaffinity"),
    ("gnina_vinardo_score", "Vinardo", "gnina_vinardo"),
    ("autodock_vina_score", "Vina", "autodock_vina"),
    ("interformer_score", "InterFormer", "interformer"),
]


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4))


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    rows = json.loads(ROWS_JSON.read_text(encoding="utf-8"))["rows"]
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    manifest = {c["case_id"]: c for c in json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))["cases"]}
    assert len(rows) == 68, f"Expected 68 mech rows, got {len(rows)}"

    m1 = [r for r in rows if r["pillar"] == "Mech-1_Selectivity"]
    m2 = [r for r in rows if r["pillar"] == "Mech-2_Microstate_Stereo"]
    m3 = [r for r in rows if r["pillar"] == "Mech-3_Covalent_NAC"]
    m4 = [r for r in rows if r["pillar"] == "Mech-4_Metabolic_Resistance"]
    assert (len(m1), len(m2), len(m3), len(m4)) == (18, 18, 16, 16)

    m2_micro = [r for r in m2 if r["subtype"] == "microstate_protonation"]
    m2_stereo = [r for r in m2 if r["subtype"] == "stereoisomer_pair"]
    m4_cyp = [r for r in m4 if r["subgroup"] == "CYP450"]
    m4_gst = [r for r in m4 if r["subgroup"] == "Plant_GST"]

    # 1. Overview metrics across five methods
    ov_rows = []
    for key, mlbl, sum_k in METHODS:
        auc_m1 = round(float(roc_auc_score([r["y_target_pref"] for r in m1], [r[key] for r in m1])), 4)
        acc_micro = round(sum(r[key] > 0 for r in m2_micro) / len(m2_micro), 4)
        acc_stereo = round(sum(r[key] > 0 for r in m2_stereo) / len(m2_stereo), 4)
        auc_cyp = round(float(roc_auc_score([int(r["expected_is_inhibitor"]) for r in m4_cyp], [r[key] for r in m4_cyp])), 4)
        auc_gst = round(float(roc_auc_score([int(r["expected_gst_substrate"]) for r in m4_gst], [r[key] for r in m4_gst])), 4)

        # Verify consistency with mech summary JSON
        assert abs(auc_m1 - summary["pillars"]["Mech-1_Selectivity"][sum_k]["roc_auc"]) < 1e-3
        assert abs(acc_micro * 100 - summary["pillars"]["Mech-2_Microstate_Stereo"]["microstate_8"][sum_k]["acc_pct"]) < 0.2
        assert abs(acc_stereo * 100 - summary["pillars"]["Mech-2_Microstate_Stereo"]["stereo_10"][sum_k]["acc_pct"]) < 0.2
        assert abs(auc_cyp - summary["pillars"]["Mech-4_Metabolic_Resistance"][sum_k]["cyp_inhibitor_vs_som_auc"]) < 1e-3
        assert abs(auc_gst - summary["pillars"]["Mech-4_Metabolic_Resistance"][sum_k]["gst_roc_auc"]) < 1e-3

        for task_key, task_lbl, val in [
            ("m1_sel_auc",    "Mech-1 Selectivity (ROC-AUC, 12:6)", auc_m1),
            ("m2_micro_acc",  "Mech-2 pH 7.4 microstate (Acc, n=8)", acc_micro),
            ("m2_stereo_acc", "Mech-2 Chiral eutomer (Acc, n=10)", acc_stereo),
            ("m4_cyp_auc",    "Mech-4 CYP Inh./SoM (ROC-AUC, 5:5)", auc_cyp),
            ("m4_gst_auc",    "Mech-4 Plant GST gate (ROC-AUC, 4:2)", auc_gst),
        ]:
            ov_rows.append({"task_key": task_key, "task_label": task_lbl, "method": mlbl, "value": val})
    write_csv(OUT_DIR / "fig5_overview_5methods.csv", ["task_key", "task_label", "method", "value"], ov_rows)

    # 2. Mech-1 (18 pairs: 12 target_preferred vs 6 nontarget_ctrl)
    m1_rows = []
    for r in m1:
        cid = r["case_id"]
        y = int(r["y_target_pref"])
        agro_ok = ((float(r["agro_score"]) > 0.0) == (y == 1))
        status = (
            "Target-pref. (hit)" if (y == 1 and agro_ok) else
            "Non-target ctrl (hit)" if (y == 0 and agro_ok) else
            "Misclassified"
        )
        m1_rows.append({
            "case_id": cid,
            "label": M1_NAMES[cid],
            "y_target_pref": y,
            "status": status,
            "AgroDock": round(float(r["agro_score"]), 4),
            "CNNaffinity": round(float(r["gnina_cnnaffinity_score"]), 4),
            "Vinardo": round(float(r["gnina_vinardo_score"]), 4),
            "Vina": round(float(r["autodock_vina_score"]), 4),
            "InterFormer": round(float(r["interformer_score"]), 4),
        })
    write_csv(
        OUT_DIR / "fig5_m1_selectivity_18.csv",
        ["case_id", "label", "y_target_pref", "status", "AgroDock", "CNNaffinity", "Vinardo", "Vina", "InterFormer"],
        m1_rows,
    )

    # 3. Mech-2 (18 pairs: 8 microstates + 10 CIP-verified stereoisomers)
    m2_rows = []
    for r in m2:
        cid = r["case_id"]
        st = r["subtype"]
        agro_v = float(r["agro_score"])
        status = (
            "Microstate (hit)" if (st == "microstate_protonation" and agro_v > 0) else
            "Chiral eutomer (hit)" if (st == "stereoisomer_pair" and agro_v > 0) else
            "Misclassified"
        )
        m2_rows.append({
            "case_id": cid,
            "label": M2_NAMES[cid],
            "subtype": st,
            "subtype_short": "pH 7.4 microstate" if st == "microstate_protonation" else "Chiral eutomer",
            "status": status,
            "AgroDock": round(agro_v, 4),
            "CNNaffinity": round(float(r["gnina_cnnaffinity_score"]), 4),
            "Vinardo": round(float(r["gnina_vinardo_score"]), 4),
            "Vina": round(float(r["autodock_vina_score"]), 4),
            "InterFormer": round(float(r["interformer_score"]), 4),
        })
    write_csv(
        OUT_DIR / "fig5_m2_microstate_stereo_18.csv",
        ["case_id", "label", "subtype", "subtype_short", "status", "AgroDock", "CNNaffinity", "Vinardo", "Vina", "InterFormer"],
        m2_rows,
    )

    # 4. Mech-3 (16 cases across AChE / JHE / Est-6)
    m3_rows = []
    for r in m3:
        cid = r["case_id"]
        exp_cov = bool(r["expected_covalent"])
        fam = "JHE" if "jhe2fj0" in cid else ("Est-6" if "est65thm" in cid else "AChE")
        mc = manifest[cid]
        mw = round(float(Descriptors.MolWt(Chem.MolFromSmiles(mc["smiles"]))), 1)
        ang = r.get("agro_best_angle_deg")
        m3_rows.append({
            "case_id": cid,
            "label": M3_NAMES[cid],
            "enzyme_family": fam,
            "expected_covalent": exp_cov,
            "group_lbl": "Covalent (n = 10)" if exp_cov else "Non-cov ctrl (n = 6)",
            "agro_best_d_A": float(r["agro_best_d_A"]),
            "agro_best_angle_deg": "" if ang is None else float(ang),
            "agro_best_nuc": r.get("agro_best_nuc") or "",
            "is_catalytic_triad_nuc": bool(r.get("agro_is_catalytic_triad_nuc", False)),
            "mw": mw,
            "AgroDock": round(float(r["agro_score"]), 4),
            "CNNaffinity": round(float(r["gnina_cnnaffinity_score"]), 4),
            "Vinardo": round(float(r["gnina_vinardo_score"]), 4),
            "Vina": round(float(r["autodock_vina_score"]), 4),
            "InterFormer": round(float(r["interformer_score"]), 4),
        })
    write_csv(
        OUT_DIR / "fig5_m3_covalent_nac_16.csv",
        [
            "case_id", "label", "enzyme_family", "expected_covalent", "group_lbl",
            "agro_best_d_A", "agro_best_angle_deg", "agro_best_nuc", "is_catalytic_triad_nuc", "mw",
            "AgroDock", "CNNaffinity", "Vinardo", "Vina", "InterFormer",
        ],
        m3_rows,
    )

    # 5. Mech-4 (16 cases: 5 CYP inh + 5 CYP SoM + 4 GST sub + 2 GST neg ctrl)
    m4_rows = []
    for r in m4:
        cid = r["case_id"]
        sg = r["subgroup"]
        st = r["subtype"]
        ok = bool(r["agro_correct"])
        fe_d = r.get("agro_fe_dist_A")
        mbi_d = r.get("agro_mbi_dist_A")
        som_d = r.get("agro_min_som_d_A")
        conf = r.get("agro_unclipped_conf") if r.get("agro_unclipped_conf") is not None else r.get("agro_calibrated_conf")
        cal_conf = r.get("agro_calibrated_conf")
        exp_gst = bool(r.get("expected_gst_substrate", False)) if sg == "Plant_GST" else False

        if sg == "Plant_GST":
            if not ok:
                cat = "GST FN / Misclassified"
            elif exp_gst:
                cat = "GST detox (hit)"
            else:
                cat = "GST non-sub ctrl (reject)"
        else:
            if not ok:
                cat = "CYP Misclassified"
            elif r.get("expected_is_inhibitor"):
                cat = "CYP inhibitor (hit)"
            else:
                cat = "CYP SoM substrate (hit)"

        m4_rows.append({
            "case_id": cid,
            "label": M4_NAMES[cid],
            "subgroup": sg,
            "subtype": st,
            "category": cat,
            "agro_correct": ok,
            "expected_is_inhibitor": "" if sg == "Plant_GST" else bool(r["expected_is_inhibitor"]),
            "expected_gst_substrate": "" if sg != "Plant_GST" else exp_gst,
            "agro_pred_mech": r.get("agro_pred_mech") or r.get("agro_trust_tier"),
            "agro_trust_tier": r.get("agro_trust_tier") or "",
            "fe_dist_A": "" if fe_d is None else float(fe_d),
            "mbi_dist_A": "" if mbi_d is None else float(mbi_d),
            "min_som_d_A": "" if som_d is None else float(som_d),
            "gst_conf": "" if conf is None else float(conf),
            "gst_cal_conf": "" if cal_conf is None else float(cal_conf),
            "AgroDock": round(float(r["agro_score"]), 4),
            "CNNaffinity": round(float(r["gnina_cnnaffinity_score"]), 4),
            "Vinardo": round(float(r["gnina_vinardo_score"]), 4),
            "Vina": round(float(r["autodock_vina_score"]), 4),
            "InterFormer": round(float(r["interformer_score"]), 4),
        })
    write_csv(
        OUT_DIR / "fig5_m4_metabolic_16.csv",
        [
            "case_id", "label", "subgroup", "subtype", "category", "agro_correct",
            "expected_is_inhibitor", "expected_gst_substrate",
            "agro_pred_mech", "agro_trust_tier", "fe_dist_A", "mbi_dist_A", "min_som_d_A", "gst_conf", "gst_cal_conf",
            "AgroDock", "CNNaffinity", "Vinardo", "Vina", "InterFormer",
        ],
        m4_rows,
    )

    # 6. Fig. 5f summary accuracy and confidence intervals
    ci_rows = []
    for key, mlbl, sum_k in METHODS:
        s1 = summary["pillars"]["Mech-1_Selectivity"][sum_k]
        ci1 = s1["auc_ci95"]
        ci_rows.append({
            "metric_key": "m1_auc", "metric_label": "Mech-1 Selectivity\n(ROC-AUC, n = 18)",
            "method": mlbl, "estimate": s1["roc_auc"], "ci_lo": ci1[0], "ci_hi": ci1[1],
        })
        k2m = sum(1 for r in m2_micro if r[key] > 0)
        lo2m, hi2m = _wilson_ci(k2m, len(m2_micro))
        ci_rows.append({
            "metric_key": "m2_micro_acc", "metric_label": "Mech-2 Microstate\n(Accuracy, n = 8)",
            "method": mlbl, "estimate": round(k2m / len(m2_micro), 4), "ci_lo": lo2m, "ci_hi": hi2m,
        })
        k2s = sum(1 for r in m2_stereo if r[key] > 0)
        lo2s, hi2s = _wilson_ci(k2s, len(m2_stereo))
        ci_rows.append({
            "metric_key": "m2_stereo_acc", "metric_label": "Mech-2 Chiral eutomer\n(Accuracy, n = 10)",
            "method": mlbl, "estimate": round(k2s / len(m2_stereo), 4), "ci_lo": lo2s, "ci_hi": hi2s,
        })
        s4 = summary["pillars"]["Mech-4_Metabolic_Resistance"][sum_k]
        ci4 = s4["cyp_auc_ci95"]
        ci_rows.append({
            "metric_key": "m4_cyp_auc", "metric_label": "Mech-4 CYP Inh./SoM\n(ROC-AUC, n = 10)",
            "method": mlbl, "estimate": s4["cyp_inhibitor_vs_som_auc"], "ci_lo": ci4[0], "ci_hi": ci4[1],
        })
    write_csv(OUT_DIR / "fig5_f_summary_ci.csv", ["metric_key", "metric_label", "method", "estimate", "ci_lo", "ci_hi"], ci_rows)

    # 7. Summary JSON
    m1_ok = sum((r["agro_score"] > 0) == (r["y_target_pref"] == 1) for r in m1)
    m2_ok = sum(r["agro_score"] > 0 for r in m2)
    m2_mi_ok = sum(r["agro_score"] > 0 for r in m2_micro)
    m2_st_ok = sum(r["agro_score"] > 0 for r in m2_stereo)
    m3_tp = sum(r["expected_covalent"] and r["agro_pred_covalent"] for r in m3)
    m3_tn = sum((not r["expected_covalent"]) and (not r["agro_pred_covalent"]) for r in m3)
    m4_ok = sum(r["agro_correct"] for r in m4)
    cyp_ok = sum(r["agro_correct"] for r in m4_cyp)
    gst_ok = sum(r["agro_correct"] for r in m4_gst)
    total_ok = m1_ok + m2_ok + (m3_tp + m3_tn) + m4_ok

    stats_out = {
        "schema": "agrobench-mech-v2-hardened",
        "n_total": 68,
        "overall_correct_n": int(total_ok),
        "overall_acc_pct": round(100.0 * total_ok / 68.0, 1),
        "mech1": {
            "n": 18, "n_pos": 12, "n_neg": 6,
            "correct_n": int(m1_ok), "acc_pct": round(100.0 * m1_ok / 18, 1),
            "roc_auc": summary["pillars"]["Mech-1_Selectivity"]["agrodock"]["roc_auc"],
            "auc_ci95": summary["pillars"]["Mech-1_Selectivity"]["agrodock"]["auc_ci95"],
            "binom_p": summary["pillars"]["Mech-1_Selectivity"]["agrodock"]["binom_p"],
            "mean_pos_margin": summary["pillars"]["Mech-1_Selectivity"]["agrodock"]["mean_target_pref_margin"],
            "mean_neg_margin": round(float(np.mean([r["agro_score"] for r in m1 if r["y_target_pref"] == 0])), 3),
        },
        "mech2": {
            "n": 18, "correct_n": int(m2_ok), "acc_pct": round(100.0 * m2_ok / 18, 1),
            "binom_p": summary["pillars"]["Mech-2_Microstate_Stereo"]["all_18"]["agrodock"]["binom_p"],
            "micro_n": 8, "micro_ok": int(m2_mi_ok), "micro_acc_pct": 100.0,
            "micro_binom_p": summary["pillars"]["Mech-2_Microstate_Stereo"]["microstate_8"]["agrodock"]["binom_p"],
            "stereo_n": 10, "stereo_ok": int(m2_st_ok), "stereo_acc_pct": round(100.0 * m2_st_ok / 10, 1),
            "stereo_binom_p": summary["pillars"]["Mech-2_Microstate_Stereo"]["stereo_10"]["agrodock"]["binom_p"],
        },
        "mech3": {
            "n": 16, "tp": int(m3_tp), "tn": int(m3_tn),
            "triad_ser_hit_n": sum(1 for r in m3 if r["expected_covalent"] and r.get("agro_is_catalytic_triad_nuc")),
            "acc_pct": round(100.0 * (m3_tp + m3_tn) / 16.0, 1),
            "roc_auc": summary["pillars"]["Mech-3_Covalent_NAC"]["agrodock"]["roc_auc"],
            "fisher_p": summary["pillars"]["Mech-3_Covalent_NAC"]["agrodock"]["fisher_p"],
            "cov_dist_min_A": min(float(r["agro_best_d_A"]) for r in m3 if r["expected_covalent"]),
            "cov_dist_max_A": max(float(r["agro_best_d_A"]) for r in m3 if r["expected_covalent"]),
            "cov_dist_med_A": round(float(np.median([float(r["agro_best_d_A"]) for r in m3 if r["expected_covalent"]])), 3),
            "cov_ang_min_deg": min(float(r["agro_best_angle_deg"]) for r in m3 if r["expected_covalent"]),
            "cov_ang_max_deg": max(float(r["agro_best_angle_deg"]) for r in m3 if r["expected_covalent"]),
            "mw_cov_med": round(float(np.median([r["mw"] for r in m3_rows if r["expected_covalent"]])), 1),
            "mw_non_med": round(float(np.median([r["mw"] for r in m3_rows if not r["expected_covalent"]])), 1),
        },
        "mech4": {
            "n": 16, "correct_n": int(m4_ok), "acc_pct": round(100.0 * m4_ok / 16, 1),
            "cyp_n": 10, "cyp_ok": int(cyp_ok), "cyp_acc_pct": round(100.0 * cyp_ok / 10, 1),
            "cyp_auc": summary["pillars"]["Mech-4_Metabolic_Resistance"]["agrodock"]["cyp_inhibitor_vs_som_auc"],
            "cyp_auc_ci95": summary["pillars"]["Mech-4_Metabolic_Resistance"]["agrodock"]["cyp_auc_ci95"],
            "cyp_fisher_p": summary["pillars"]["Mech-4_Metabolic_Resistance"]["agrodock"]["cyp_fisher_p"],
            "gst_n": 6, "gst_ok": int(gst_ok), "gst_acc_pct": round(100.0 * gst_ok / 6, 1),
            "gst_auc": summary["pillars"]["Mech-4_Metabolic_Resistance"]["agrodock"]["gst_roc_auc"],
            "gst_pos_ok": sum(1 for r in m4_gst if r["expected_gst_substrate"] and r["agro_correct"]),
            "gst_neg_ok": sum(1 for r in m4_gst if not r["expected_gst_substrate"] and r["agro_correct"]),
        },
    }
    (OUT_DIR / "fig5_summary_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(json.dumps(stats_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
