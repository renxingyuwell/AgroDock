#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build zero-leakage source data CSV/JSON files for Fig. 1 and Fig. S1."""
from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
OUT_SD = AGRO_V1 / "manuscript/source_data"
GNINA_BIN = "/usr/local/bin/gnina.real" if Path("/usr/local/bin/gnina.real").is_file() else "/usr/local/bin/gnina"
GNINA_LIB = os.environ.get("AGRODOCK_LIB_DIR", "")


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def assert_zero_overlap() -> Dict[str, Any]:
    pb160_m = json.loads((REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json").read_text())
    pose_m = json.loads((AGRO_V1 / "manifests/agrobench_pose_manifest.json").read_text())
    final_pdbs = {x["pdb_id"].lower() for x in pb160_m["selected"]} | {x["pdb_id"].lower() for x in pose_m["cases"]}

    pb120 = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120/stage2b_pb120_summary.json").read_text())["rows"]
    pl95 = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2/stage2a_plinder95_summary.json").read_text())["rows"]
    apo16 = json.loads((REPO_ROOT / "benchmarks/agrobench_v1/frozen_eval_results/apo_16_pairs_summary.json").read_text())["rows"]

    prior_pdbs = {r["pdb_id"].lower() for r in pb120 + pl95}
    apo_pdbs = set()
    for r in apo16:
        for k in ("dev_case", "apo_entry"):
            val = str(r.get(k) or "").lower()[:4]
            if len(val) == 4:
                apo_pdbs.add(val)

    ov_prior = prior_pdbs & final_pdbs
    ov_apo = apo_pdbs & final_pdbs
    assert len(ov_prior) == 0, f"Leakage detected between Prior-215 and FinalTest: {ov_prior}"
    assert len(ov_apo) == 0, f"Leakage detected between Apo-16 and FinalTest: {ov_apo}"
    return {
        "final_test_unique_pdbs": len(final_pdbs),
        "prior_215_unique_pdbs": len(prior_pdbs),
        "apo_16_unique_pdbs": len(apo_pdbs),
        "overlap_prior_vs_final": len(ov_prior),
        "overlap_apo16_vs_final": len(ov_apo),
    }


def build_panel_a_and_b() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    pb120 = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120/stage2b_pb120_summary.json").read_text())["rows"]
    pl95 = json.loads((REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2/stage2a_plinder95_summary.json").read_text())["rows"]
    pl78 = [r for r in pl95 if not r.get("in_53_pdb")]
    prior215 = pb120 + pl95

    methods = [
        ("vina", "AutoDock Vina"),
        ("st_gnina", "GNINA"),
        ("diffdock", "DiffDock-L"),
        ("interformer", "InterFormer"),
        ("boltz2", "Boltz-2"),
    ]
    cohorts = [
        ("PB-120", "PB-120 (Standard, n=120)", pb120),
        ("PLINDER-78", "PLINDER-78 (Low-sim, n=78)", pl78),
        ("Prior-215", "Prior-215 (Combined, n=215)", prior215),
    ]

    rows_a: List[Dict[str, Any]] = []
    for cid, clabel, subset in cohorts:
        n = len(subset)
        for mkey, mlabel in methods:
            counts = {
                "Hit (RMSD<=2A & PB)": 0,
                "PB-invalid (RMSD<=2A)": 0,
                "Wrong pose (PB-valid)": 0,
                "Wrong pose & PB-invalid": 0,
                "Empty / Failed": 0,
            }
            for r in subset:
                rmsd = r.get(f"{mkey}_rmsd")
                pb = r.get(f"{mkey}_pb")
                hit = bool(r.get(f"{mkey}_hit"))
                if hit:
                    counts["Hit (RMSD<=2A & PB)"] += 1
                elif rmsd is None:
                    counts["Empty / Failed"] += 1
                elif rmsd <= 2.0 and not pb:
                    counts["PB-invalid (RMSD<=2A)"] += 1
                elif rmsd > 2.0 and pb:
                    counts["Wrong pose (PB-valid)"] += 1
                else:
                    counts["Wrong pose & PB-invalid"] += 1
            for okey, cnt in counts.items():
                rows_a.append({
                    "cohort": cid,
                    "cohort_label": clabel,
                    "method": mkey,
                    "method_label": mlabel,
                    "outcome": okey,
                    "count": cnt,
                    "n_total": n,
                    "pct": round(cnt / n * 100.0, 2),
                })
    _write_csv(OUT_SD / "fig1_diag_a_failure_anatomy.csv", list(rows_a[0].keys()), rows_a)

    n215 = len(prior215)
    both_h = phys_only = bz_only = neither = oracle = 0
    for r in prior215:
        p = bool(r.get("vina_hit")) or bool(r.get("st_gnina_hit"))
        b = bool(r.get("boltz2_hit"))
        if p or b or bool(r.get("diffdock_hit")) or bool(r.get("interformer_hit")):
            oracle += 1
        if p and b:
            both_h += 1
        elif p and not b:
            phys_only += 1
        elif b and not p:
            bz_only += 1
        else:
            neither += 1

    nc_hit = sum(1 for r in prior215 if r.get("naive_cascade_hit"))
    nc_overwrote_gnina = sum(1 for r in prior215 if r.get("st_gnina_hit") and not r.get("naive_cascade_hit"))
    vina_hit = sum(1 for r in prior215 if r.get("vina_hit"))
    gnina_hit = sum(1 for r in prior215 if r.get("st_gnina_hit"))
    boltz_hit = sum(1 for r in prior215 if r.get("boltz2_hit"))

    rows_b = [
        {"section": "partition", "label": "Both Physics & Boltz-2", "count": both_h, "n_total": n215, "pct": round(both_h / n215 * 100, 2), "note": ""},
        {"section": "partition", "label": "Physics only (Boltz-2 fails)", "count": phys_only, "n_total": n215, "pct": round(phys_only / n215 * 100, 2), "note": ""},
        {"section": "partition", "label": "Boltz-2 only (Physics fails)", "count": bz_only, "n_total": n215, "pct": round(bz_only / n215 * 100, 2), "note": ""},
        {"section": "partition", "label": "Neither hits", "count": neither, "n_total": n215, "pct": round(neither / n215 * 100, 2), "note": ""},
        {"section": "comparison", "label": "AutoDock Vina", "count": vina_hit, "n_total": n215, "pct": round(vina_hit / n215 * 100, 2), "note": "Single classical"},
        {"section": "comparison", "label": "GNINA", "count": gnina_hit, "n_total": n215, "pct": round(gnina_hit / n215 * 100, 2), "note": "Single hybrid"},
        {"section": "comparison", "label": "Boltz-2", "count": boltz_hit, "n_total": n215, "pct": round(boltz_hit / n215 * 100, 2), "note": "Single co-fold"},
        {"section": "comparison", "label": "Naive Cofold Cascade", "count": nc_hit, "n_total": n215, "pct": round(nc_hit / n215 * 100, 2), "note": f"Overwrites {nc_overwrote_gnina} GNINA hits"},
        {"section": "comparison", "label": "Oracle Union (4 engines)", "count": oracle, "n_total": n215, "pct": round(oracle / n215 * 100, 2), "note": "Theoretical ceiling"},
    ]
    _write_csv(OUT_SD / "fig1_diag_b_complementarity.csv", list(rows_b[0].keys()), rows_b)

    stats_ab = {
        "prior215_n": n215,
        "exclusive_disagreement_n": phys_only + bz_only,
        "exclusive_disagreement_pct": round((phys_only + bz_only) / n215 * 100, 1),
        "phys_only_n": phys_only,
        "bz_only_n": bz_only,
        "both_n": both_h,
        "vina_pct": round(vina_hit / n215 * 100, 1),
        "gnina_pct": round(gnina_hit / n215 * 100, 1),
        "boltz2_pct": round(boltz_hit / n215 * 100, 1),
        "oracle_union_n": oracle,
        "oracle_union_pct": round(oracle / n215 * 100, 1),
        "naive_cascade_pct": round(nc_hit / n215 * 100, 1),
        "naive_cascade_overwrote_gnina_n": nc_overwrote_gnina,
    }
    return rows_a, rows_b, stats_ab


def _score_vina_case(args: Tuple[str, str, str]) -> Tuple[str, Optional[float]]:
    cid, rec_pdb, lig_sdf = args
    env = dict(os.environ)
    ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{GNINA_LIB}:{ld}" if ld else GNINA_LIB
    cmd = [
        GNINA_BIN,
        "--receptor", rec_pdb,
        "--ligand", lig_sdf,
        "--score_only",
        "--scoring", "vina",
        "--cnn_scoring", "none",
    ]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=45)
        if proc.returncode == 0:
            m = re.search(r"Affinity:\s*([-\d\.]+)", proc.stdout)
            if m:
                return cid, float(m.group(1))
    except Exception:
        pass
    return cid, None


def build_panel_c() -> Dict[str, Any]:
    pb120_dir = REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120"
    pl95_dir = REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2"
    pb120 = json.loads((pb120_dir / "stage2b_pb120_summary.json").read_text())["rows"]
    pl95 = json.loads((pl95_dir / "stage2a_plinder95_summary.json").read_text())["rows"]

    rows_c: List[Dict[str, Any]] = []
    bz_by_ds: Dict[str, Dict[str, List[float]]] = {
        "PB-120": {"hit": [], "miss": [], "far5": []},
        "PLINDER-95": {"hit": [], "miss": [], "far5": []},
    }
    for ds_name, base_dir, subset in [("PB-120", pb120_dir, pb120), ("PLINDER-95", pl95_dir, pl95)]:
        bd = base_dir / "phases/boltz2_clean"
        for r in subset:
            cid = r.get("case_id") or r.get("system_id")
            p_candidates = [bd / cid / "boltz2_pred.json", bd / f"{cid}.json"]
            if not any(x.exists() for x in p_candidates):
                p_candidates.extend(sorted(bd.glob(f"{cid}*/boltz2_pred.json")))
            jp = next((x for x in p_candidates if x.exists()), None)
            if jp is None:
                continue
            obj = json.loads(jp.read_text())
            iptm = obj.get("iptm") or obj.get("confidence_score")
            rmsd = r.get("boltz2_rmsd")
            if iptm is None or rmsd is None:
                continue
            iptm = float(iptm)
            rmsd = float(rmsd)
            hit = bool(r.get("boltz2_hit"))
            rows_c.append({
                "engine": "Boltz-2",
                "cohort": ds_name,
                "case_id": cid,
                "rmsd": round(rmsd, 4),
                "rmsd_capped": round(min(rmsd, 15.0), 4),
                "metric_name": "ipTM",
                "metric_value": round(iptm, 4),
                "hit": hit,
                "pb_valid": bool(r.get("boltz2_pb")),
            })
            if hit:
                bz_by_ds[ds_name]["hit"].append(iptm)
            else:
                bz_by_ds[ds_name]["miss"].append(iptm)
                if rmsd > 5.0:
                    bz_by_ds[ds_name]["far5"].append(iptm)

    tasks = []
    pb120_by_id = {r["case_id"]: r for r in pb120}
    for r in pb120:
        cid = r["case_id"]
        rec = pb120_dir / "inputs" / cid / "clean_receptor.pdb"
        lig = pb120_dir / "phases/vina" / cid / "vina_top1.sdf"
        if rec.exists() and lig.exists():
            tasks.append((cid, str(rec), str(lig)))

    vina_scores: Dict[str, Optional[float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for cid, val in ex.map(_score_vina_case, tasks):
            vina_scores[cid] = val

    vina_hit_aff, vina_miss_aff, vina_far_aff = [], [], []
    y_true_v, y_score_v = [], []
    for cid, aff in vina_scores.items():
        if aff is None:
            continue
        r = pb120_by_id[cid]
        rmsd = float(r["vina_rmsd"])
        hit = bool(r["vina_hit"])
        rows_c.append({
            "engine": "AutoDock Vina",
            "cohort": "PB-120",
            "case_id": cid,
            "rmsd": round(rmsd, 4),
            "rmsd_capped": round(min(rmsd, 15.0), 4),
            "metric_name": "Vina affinity (kcal/mol)",
            "metric_value": round(aff, 3),
            "hit": hit,
            "pb_valid": bool(r.get("vina_pb")),
        })
        y_true_v.append(1 if hit else 0)
        y_score_v.append(-aff)
        if hit:
            vina_hit_aff.append(aff)
        else:
            vina_miss_aff.append(aff)
            if rmsd > 5.0:
                vina_far_aff.append(aff)

    _write_csv(OUT_SD / "fig1_diag_c_confidence_trap.csv", list(rows_c[0].keys()), rows_c)

    _, p_vina_far = mannwhitneyu(vina_hit_aff, vina_far_aff)
    _, p_vina_all = mannwhitneyu(vina_hit_aff, vina_miss_aff)
    vina_auc = roc_auc_score(y_true_v, y_score_v)

    all_hit = bz_by_ds["PB-120"]["hit"] + bz_by_ds["PLINDER-95"]["hit"]
    all_miss = bz_by_ds["PB-120"]["miss"] + bz_by_ds["PLINDER-95"]["miss"]
    all_far5 = bz_by_ds["PB-120"]["far5"] + bz_by_ds["PLINDER-95"]["far5"]
    pb_miss = bz_by_ds["PB-120"]["miss"]
    pl_miss = bz_by_ds["PLINDER-95"]["miss"]

    return {
        "boltz2_pb120_n": len(bz_by_ds["PB-120"]["hit"]) + len(pb_miss),
        "boltz2_pb120_miss_n": len(pb_miss),
        "boltz2_pb120_miss_high_conf_n": sum(1 for x in pb_miss if x >= 0.70),
        "boltz2_pb120_miss_high_conf_pct": round(sum(1 for x in pb_miss if x >= 0.70) / len(pb_miss) * 100, 1),
        "boltz2_pb120_miss_med_iptm": round(statistics.median(pb_miss), 3),
        "boltz2_pl95_n": len(bz_by_ds["PLINDER-95"]["hit"]) + len(pl_miss),
        "boltz2_pl95_miss_n": len(pl_miss),
        "boltz2_pl95_miss_high_conf_n": sum(1 for x in pl_miss if x >= 0.70),
        "boltz2_pl95_miss_high_conf_pct": round(sum(1 for x in pl_miss if x >= 0.70) / len(pl_miss) * 100, 1),
        "boltz2_n": len(all_hit) + len(all_miss),
        "boltz2_miss_n": len(all_miss),
        "boltz2_miss_high_conf_n": sum(1 for x in all_miss if x >= 0.70),
        "boltz2_miss_high_conf_pct": round(sum(1 for x in all_miss if x >= 0.70) / len(all_miss) * 100, 1),
        "boltz2_far5_n": len(all_far5),
        "boltz2_far5_high_conf_n": sum(1 for x in all_far5 if x >= 0.70),
        "boltz2_miss_med_iptm": round(statistics.median(all_miss), 3),
        "vina_n": len(y_true_v),
        "vina_hit_med_kcal": round(statistics.median(vina_hit_aff), 2),
        "vina_miss_med_kcal": round(statistics.median(vina_miss_aff), 2),
        "vina_far5_med_kcal": round(statistics.median(vina_far_aff), 2),
        "vina_mwu_p_hit_vs_all_miss": float(p_vina_all),
        "vina_mwu_p_hit_vs_far5": float(p_vina_far),
        "vina_score_auroc_hit_vs_miss": round(float(vina_auc), 3),
        "vina_miss_le_neg7_pct": round(sum(1 for x in vina_miss_aff if x <= -7.0) / len(vina_miss_aff) * 100, 1),
        "vina_miss_le_neg6_pct": round(sum(1 for x in vina_miss_aff if x <= -6.0) / len(vina_miss_aff) * 100, 1),
    }


def _rcsb_organic_ligand_count(tid: Optional[str]) -> int:
    nodes = [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_entity_polymer_type", "operator": "exact_match", "value": "Protein"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.type", "operator": "exact_match", "value": "NON-POLYMER"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "range", "value": {"from": 150, "to": 900, "include_lower": True, "include_upper": True}}},
    ]
    if tid is not None:
        nodes.append({"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entity_source_organism.taxonomy_lineage.id", "operator": "exact_match", "value": str(tid)}})
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "entry", "request_options": {"return_counts": True}}
    payload = json.dumps(q).encode()
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=payload, headers={"Content-Type": "application/json", "Connection": "close"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return int(json.loads(r.read().decode())["total_count"])
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"RCSB query failed after retries for tid={tid}: {last_err}")


def build_panel_d() -> Dict[str, Any]:
    total_all = _rcsb_organic_ligand_count(None)
    specs = [
        ("9606", "Homo sapiens", "Human", "Human benchmark", False),
        ("4932", "Saccharomyces cerevisiae", "Model yeast", "Model organism", False),
        ("3702", "Arabidopsis thaliana", "Model plant", "Model organism", False),
        ("7227", "Drosophila melanogaster", "Model fly", "Model organism", False),
        ("4530", "Oryza sativa", "Rice", "Crops & Forestry", False),
        ("4577", "Zea mays", "Maize", "Crops & Forestry", False),
        ("4565", "Triticum aestivum", "Wheat", "Crops & Forestry", False),
        ("3689", "Populus spp.", "Poplar", "Crops & Forestry", True),
        ("3337", "Pinus spp.", "Pine", "Crops & Forestry", True),
        ("5518", "Fusarium graminearum", "Wheat blight", "Agro-pathogens & Pests", False),
        ("318829", "Magnaporthe oryzae", "Rice blast", "Agro-pathogens & Pests", False),
        ("5296", "Puccinia spp.", "Rust fungi", "Agro-pathogens & Pests", True),
        ("40559", "Botrytis cinerea", "Gray mold", "Agro-pathogens & Pests", False),
        ("1047171", "Zymoseptoria tritici", "Wheat blotch", "Agro-pathogens & Pests", False),
        ("7108", "Spodoptera frugiperda", "Fall armyworm", "Agro-pathogens & Pests", False),
        ("51655", "Plutella xylostella", "Diamondback moth", "Agro-pathogens & Pests", False),
        ("29058", "Helicoverpa armigera", "Cotton bollworm", "Agro-pathogens & Pests", False),
        ("108931", "Nilaparvata lugens", "Brown planthopper", "Agro-pathogens & Pests", False),
    ]
    rows_d = []
    for tid, sci, common, group, is_genus in specs:
        cnt = _rcsb_organic_ligand_count(tid)
        rows_d.append({
            "tax_id": tid,
            "scientific_name": sci,
            "common_name": common,
            "group": group,
            "is_genus": is_genus,
            "pdb_lig_entries": cnt,
            "share_pct_of_all": round(cnt / total_all * 100.0, 4),
        })
    plants_n = _rcsb_organic_ligand_count("33090")
    fungi_n = _rcsb_organic_ligand_count("4751")
    insects_n = _rcsb_organic_ligand_count("50557")
    human_n = next(r["pdb_lig_entries"] for r in rows_d if r["tax_id"] == "9606")
    _write_csv(OUT_SD / "fig1_diag_d_pdb_taxonomy.csv", list(rows_d[0].keys()), rows_d)
    return {
        "filter": "Protein + NON-POLYMER 150-900 Da",
        "All PDB organic protein-ligand": total_all,
        "Homo sapiens": human_n,
        "Viridiplantae": plants_n,
        "Fungi": fungi_n,
        "Insecta": insects_n,
        "shares_pct": {
            "Homo sapiens": round(human_n / total_all * 100.0, 1),
            "Viridiplantae": round(plants_n / total_all * 100.0, 1),
            "Fungi": round(fungi_n / total_all * 100.0, 1),
            "Insecta": round(insects_n / total_all * 100.0, 2),
        },
    }


def build_panel_e() -> Dict[str, Any]:
    apo16 = json.loads((REPO_ROOT / "benchmarks/agrobench_v1/frozen_eval_results/apo_16_pairs_summary.json").read_text())
    rows_e = []
    rmsds, ca_rmsds = [], []
    for r in apo16["rows"]:
        rig = r["rigid_apo_gnina"]
        rm = float(rig["rmsd"])
        ca = float(r["holo_ca_vs_apo_rmsd"])
        rmsds.append(rm)
        ca_rmsds.append(ca)
        rows_e.append({
            "dev_case": r["dev_case"],
            "apo_entry": r["apo_entry"],
            "holo_ca_vs_apo_rmsd": round(ca, 3),
            "rigid_apo_rmsd": round(rm, 4),
            "rigid_apo_rmsd_capped": round(min(rm, 15.0), 4),
            "rigid_apo_hit": bool(rig["hit"]),
        })
    _write_csv(OUT_SD / "fig1_diag_e_apo16_collapse.csv", list(rows_e[0].keys()), rows_e)
    return {
        "engine": "Rigid GNINA",
        "apo16_n": len(rows_e),
        "apo16_rigid_hits": sum(1 for r in rows_e if r["rigid_apo_hit"]),
        "apo16_rigid_hit_pct": round(sum(1 for r in rows_e if r["rigid_apo_hit"]) / len(rows_e) * 100, 1),
        "apo16_rigid_median_rmsd": round(statistics.median(rmsds), 2),
        "apo16_median_ca_rmsd": round(statistics.median(ca_rmsds), 2),
        "apo16_ca_lt1_n": sum(1 for x in ca_rmsds if x < 1.0),
    }


def _fetch_json(url: str, timeout: int = 25) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AgroDock-Research/1.0", "Connection": "close"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after retries for {url}: {last_err}")


def _calc_rdkit_desc(smi: str, cls_name: str, mol_id: str) -> Optional[Dict[str, Any]]:
    if not smi:
        return None
    if "." in smi:
        parts = sorted(str(smi).split("."), key=len, reverse=True)
        smi = parts[0]
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None
    mw = Descriptors.MolWt(mol)
    # Enforce symmetric molecular weight window (150-900 Da)
    if mw < 150.0 or mw > 900.0:
        return None
    ik = Chem.MolToInchiKey(mol)
    return {
        "inchikey": ik,
        "class": cls_name,
        "mol_id": mol_id,
        "MW": round(mw, 2),
        "cLogP": round(Descriptors.MolLogP(mol), 3),
        "TPSA": round(rdMolDescriptors.CalcTPSA(mol), 2),
        "HBD": int(Lipinski.NumHDonors(mol)),
        "HBA": int(Lipinski.NumHAcceptors(mol)),
        "RotB": int(Lipinski.NumRotatableBonds(mol)),
        "has_halogen": int(any(a.GetAtomicNum() in (9, 17, 35, 53) for a in mol.GetAtoms())),
        "is_chiral": int(len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)) > 0),
    }


def _pubchem_fetch_smiles_by_cids(cids: List[int], cls_name: str) -> List[Dict[str, Any]]:
    seen = set()
    rows: List[Dict[str, Any]] = []
    for i in range(0, len(cids), 150):
        chunk = ",".join(str(x) for x in cids[i:i+150])
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{chunk}/property/IsomericSMILES,CanonicalSMILES/JSON"
        try:
            obj = _fetch_json(url, timeout=25)
        except Exception:
            continue
        props = (obj.get("PropertyTable") or {}).get("Properties") or []
        for pr in props:
            smi = pr.get("IsomericSMILES") or pr.get("CanonicalSMILES") or pr.get("ConnectivitySMILES") or pr.get("SMILES")
            if not smi:
                continue
            d = _calc_rdkit_desc(smi, cls_name, f"CID_{pr.get('CID')}")
            if d and d["inchikey"] not in seen:
                seen.add(d["inchikey"])
                rows.append(d)
    return rows


def build_panel_f() -> Dict[str, Any]:
    # 1) Approved small-molecule drugs from PubChem FDA Orange Book
    drug_cids: List[int] = []
    drug_cid_seen = set()
    page = 1
    while True:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON/?heading=FDA%20Orange%20Book&page={page}"
        obj = _fetch_json(url, timeout=25)
        anns_obj = obj.get("Annotations") or {}
        anns = anns_obj.get("Annotation") or []
        total_pages = int(anns_obj.get("TotalPages") or 1)
        for a in anns:
            # Keep single active-ingredient entities
            nm = str(a.get("Name") or "").strip()
            if not nm or ";" in nm:
                continue
            for c in (a.get("LinkedRecords") or {}).get("CID", []):
                ci = int(c)
                if ci not in drug_cid_seen:
                    drug_cid_seen.add(ci)
                    drug_cids.append(ci)
        if page >= total_pages:
            break
        page += 1
    drug_rows = _pubchem_fetch_smiles_by_cids(drug_cids, "FDA Orange Book drugs")

    # 2) Registered pesticides from EU Pesticides Database and USDA PDP
    allowed_sources = {"EU Pesticides Database", "USDA Pesticide Data Program"}
    pest_cids: List[int] = []
    cid_seen = set()
    page = 1
    while True:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON/?heading=Pesticides&page={page}"
        obj = _fetch_json(url, timeout=25)
        anns_obj = obj.get("Annotations") or {}
        anns = anns_obj.get("Annotation") or []
        total_pages = int(anns_obj.get("TotalPages") or 1)
        for a in anns:
            if a.get("SourceName") not in allowed_sources:
                continue
            for c in (a.get("LinkedRecords") or {}).get("CID", []):
                ci = int(c)
                if ci not in cid_seen:
                    cid_seen.add(ci)
                    pest_cids.append(ci)
        if page >= total_pages:
            break
        page += 1
    pest_rows = _pubchem_fetch_smiles_by_cids(pest_cids, "EU/USDA pesticides")

    all_rows = drug_rows + pest_rows
    for r in all_rows:
        r.pop("inchikey", None)
    _write_csv(OUT_SD / "fig1_diag_f_chemical_space.csv", list(all_rows[0].keys()), all_rows)

    summary_rows = []
    stats_f: Dict[str, Any] = {
        "drug_source": "PubChem FDA Orange Book (full corpus, single-ingredient small molecules)",
        "agro_source": "PubChem Pesticides filtered to EU Pesticides DB & USDA PDP (full corpus)",
        "mw_filter": "150-900 Da organic",
        "drugs_n": len(drug_rows),
        "agrochemicals_n": len(pest_rows),
    }
    for feat in ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotB"):
        dv = [r[feat] for r in drug_rows]
        pv = [r[feat] for r in pest_rows]
        _, pval = mannwhitneyu(dv, pv)
        summary_rows.append({
            "feature": feat,
            "drug_median": round(statistics.median(dv), 2),
            "drug_iqr_low": round(statistics.quantiles(dv)[0], 2),
            "drug_iqr_high": round(statistics.quantiles(dv)[2], 2),
            "agro_median": round(statistics.median(pv), 2),
            "agro_iqr_low": round(statistics.quantiles(pv)[0], 2),
            "agro_iqr_high": round(statistics.quantiles(pv)[2], 2),
            "mwu_p": float(pval),
        })
        stats_f[feat] = {
            "drug_med": round(statistics.median(dv), 2),
            "drug_mean": round(statistics.mean(dv), 2),
            "agro_med": round(statistics.median(pv), 2),
            "agro_mean": round(statistics.mean(pv), 2),
            "p": float(pval),
        }

    for fname, fn in [
        ("HBD_le2_pct", lambda r: 1 if r["HBD"] <= 2 else 0),
        ("HBD_le1_pct", lambda r: 1 if r["HBD"] <= 1 else 0),
        ("halogen_pct", lambda r: r["has_halogen"]),
        ("chiral_pct", lambda r: r["is_chiral"]),
    ]:
        da = sum(fn(r) for r in drug_rows)
        pa = sum(fn(r) for r in pest_rows)
        _, p_fi = fisher_exact([[pa, len(pest_rows) - pa], [da, len(drug_rows) - da]])
        summary_rows.append({
            "feature": fname,
            "drug_median": round(da / len(drug_rows) * 100, 1),
            "drug_iqr_low": "",
            "drug_iqr_high": "",
            "agro_median": round(pa / len(pest_rows) * 100, 1),
            "agro_iqr_low": "",
            "agro_iqr_high": "",
            "mwu_p": float(p_fi),
        })
        stats_f[fname] = {
            "drug_pct": round(da / len(drug_rows) * 100, 1),
            "agro_pct": round(pa / len(pest_rows) * 100, 1),
            "fisher_p": float(p_fi),
        }
    _write_csv(OUT_SD / "fig1_diag_f_chemical_space_summary.csv", list(summary_rows[0].keys()), summary_rows)
    return stats_f


def build_panel_g() -> List[Dict[str, Any]]:
    mut_sum = json.loads((AGRO_V1 / "final_eval_outputs/agrobench_mut/agrobench_mut_summary.json").read_text())
    dev100 = mut_sum["main_cohorts"]["dev_100"]
    rows_g = []
    for mkey, mv in dev100.items():
        if mkey == "agrodock":
            continue
        ci = mv.get("roc_auc_95ci") or [None, None]
        rows_g.append({
            "method": mkey,
            "method_label": mv.get("label", mkey),
            "requires_crystal_pose": (mkey == "autodock_vina_so"),
            "n_eval": mv.get("n_eval"),
            "n_total": mv.get("n_total"),
            "coverage_pct": mv.get("coverage_pct"),
            "roc_auc": mv.get("roc_auc"),
            "ci95_low": ci[0],
            "ci95_high": ci[1],
            "pr_auc": mv.get("pr_auc"),
        })
    rows_g.sort(key=lambda x: x["roc_auc"])
    _write_csv(OUT_SD / "fig1_diag_g_mut_dev100.csv", list(rows_g[0].keys()), rows_g)
    return rows_g


def main() -> int:
    ov = assert_zero_overlap()
    print("[1/7] Zero-overlap audit PASSED:", ov, flush=True)

    _, _, stats_ab = build_panel_a_and_b()
    print("[2/7] Panel A & B built:", stats_ab, flush=True)

    stats_c = build_panel_c()
    print("[3/7] Panel C built:", stats_c, flush=True)

    stats_d = build_panel_d()
    print("[4/7] Panel D built:", stats_d, flush=True)

    stats_e = build_panel_e()
    print("[5/7] Panel E built:", stats_e, flush=True)

    stats_f = build_panel_f()
    print("[6/7] Panel F built:", stats_f, flush=True)

    rows_g = build_panel_g()
    print(f"[7/7] Panel G built: {len(rows_g)} external baselines on Mut Dev-100", flush=True)

    all_stats = {
        "zero_overlap_audit": ov,
        "panel_ab": stats_ab,
        "panel_c": stats_c,
        "panel_d_kingdoms": stats_d,
        "panel_e": stats_e,
        "panel_f": stats_f,
        "panel_g_dev100": rows_g,
    }
    stats_path = OUT_SD / "fig1_diag_stats.json"
    stats_path.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved all summary stats ->", stats_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY