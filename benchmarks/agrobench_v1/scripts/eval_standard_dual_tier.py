#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated evaluation of AgroDock-Standard (multi-box physics + Boltz-2 dual-paradigm arbitration)."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.analysis.mutagenesis_planner import assess_two_call_evidence_readiness  # noqa: E402
from app.services.docking_service import DockingPose  # noqa: E402
from benchmarks.agrobench_v1.scripts.eval_blind_pose_suite import (  # noqa: E402
    _arbitrate_single_case,
    _bootstrap_ci,
    _calc_min_copy_rmsd,
    _eval_pb_cached_detail,
    _exact_mcnemar,
    _load_systems,
)

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
EVAL_ROOT = AGRO_V1 / "final_eval_outputs"
FAST_V2_ROOT = EVAL_ROOT / "ablation_tiers/fast_and_mut_timing/pose_fast_v3"
STD_OUT_ROOT = EVAL_ROOT / "ablation_tiers/standard_dual"


def _eval_pb_worker(args: Tuple[str, str, str, str, str]) -> Tuple[str, bool, List[str]]:
    cid, rec_s, sdf_blk, start_s, work_s = args
    pv, fl = _eval_pb_cached_detail(Path(rec_s), sdf_blk, Path(start_s), Path(work_s))
    return cid, pv, fl


def _canon_smiles_from_sdf(sdf_text: str) -> str:
    txt = str(sdf_text or "").split("$$$$")[0]
    m = Chem.MolFromMolBlock(txt, removeHs=True, sanitize=True)
    if m is None:
        m = Chem.MolFromMolBlock(txt, removeHs=True, sanitize=False)
    if m is None:
        return ""
    try:
        return Chem.MolToSmiles(m, isomericSmiles=True)
    except Exception:
        return ""


def _build_fast_v2_state(item: Dict[str, Any], fast_case: Dict[str, Any], clean_rec: Path, pb_pre_root: Path) -> Dict[str, Any]:
    cid = item["case_id"]
    pool_raw = list(fast_case.get("pool_poses") or [])
    all_poses: List[DockingPose] = []
    for i, pp in enumerate(pool_raw, 1):
        inf = dict(pp.get("interaction_summary") or {})
        inf.setdefault("native_record_index", i)
        all_poses.append(
            DockingPose(
                mode=int(pp.get("mode") or i),
                affinity=pp.get("affinity"),
                rmsd_lb=0.0,
                rmsd_ub=0.0,
                pdbqt_content="",
                sdf_content=str(pp.get("sdf_content") or ""),
                interaction_summary=inf,
            )
        )
    cur_sdf = str(fast_case.get("sdf_block") or "")
    if not all_poses and cur_sdf:
        all_poses.append(
            DockingPose(
                mode=1,
                affinity=fast_case.get("top_affinity"),
                rmsd_lb=0.0,
                rmsd_ub=0.0,
                pdbqt_content="",
                sdf_content=cur_sdf,
                interaction_summary={
                    "native_record_index": 1,
                    "cnn_pose_score": fast_case.get("top_cnn_score"),
                    "delivery_status": fast_case.get("delivery_status"),
                },
            )
        )
    pri_pose = all_poses[0] if all_poses else None
    pb_ok, _ = _eval_pb_cached_detail(clean_rec, cur_sdf, Path(item["start_sdf"]), pb_pre_root / cid / "fast_v2")
    ev = assess_two_call_evidence_readiness(
        {},
        {"delivery_status": fast_case.get("delivery_status") or ("qualified_candidate" if pb_ok else "exploratory")},
        pri_pose,
    )
    tier = str(ev.get("evidence_tier") or "exploratory")
    if tier == "insufficient":
        tier = "exploratory"
    admitted = bool(pb_ok and ev.get("mutation_candidate_ready"))
    declared = _canon_smiles_from_sdf(Path(item["start_sdf"]).read_text(encoding="utf-8", errors="ignore"))
    return {
        "all_poses": all_poses,
        "orig_pri_pose": pri_pose,
        "orig_sdf": cur_sdf,
        "pri_pose": pri_pose,
        "cur_sdf": cur_sdf,
        "cur_aff": fast_case.get("top_affinity"),
        "cur_cnn": float(fast_case.get("top_cnn_score") or 0.0),
        "tier": tier,
        "orig_tier": tier,
        "admitted": admitted,
        "declared": declared,
        "rule_d_promoted": bool(fast_case.get("rule_d_promoted")),
        "native_wall_s": float(fast_case.get("wall_s") or 0.0),
    }


def run_standard_dual_eval(gpu: int = 0) -> Dict[str, Any]:
    STD_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"schema": "agrodock-standard-dual-eval-v1", "datasets": {}}
    all_walls: List[float] = []

    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        ds_eval_root = EVAL_ROOT / ds
        bz_root = ds_eval_root / "phases/boltz2_clean"
        pb_pre_root = ds_eval_root / "phases/eval_pb_pre"
        cons_root = STD_OUT_ROOT / ds / "cons_work"
        pb_out_root = STD_OUT_ROOT / ds / "pb_eval"
        cons_root.mkdir(parents=True, exist_ok=True)

        prev_rows_p = ds_eval_root / f"{ds}_rows.json"
        prev_map: Dict[str, Dict[str, Any]] = {}
        if prev_rows_p.is_file():
            for r in json.loads(prev_rows_p.read_text(encoding="utf-8")).get("rows") or []:
                prev_map[str(r["case_id"])] = r

        fast_rows_p = FAST_V2_ROOT / ds / f"{ds}_fast_per_case.json"
        fast_hit_map: Dict[str, bool] = {}
        if fast_rows_p.is_file():
            for fr in json.loads(fast_rows_p.read_text(encoding="utf-8")):
                fast_hit_map[str(fr["case_id"])] = bool(fr.get("hit"))

        per_case_cache_dir = STD_OUT_ROOT / ds / "per_case"
        per_case_cache_dir.mkdir(parents=True, exist_ok=True)

        arb_records: Dict[str, Dict[str, Any]] = {}
        pb_jobs: List[Tuple[str, str, str, str, str]] = []

        for idx, item in enumerate(systems, 1):
            cid = item["case_id"]
            fast_p = FAST_V2_ROOT / ds / "per_case" / f"{cid}.json"
            if not fast_p.is_file():
                raise FileNotFoundError(f"Missing Fast-v2 result for {ds}/{cid}: {fast_p}")
            fast_case = json.loads(fast_p.read_text(encoding="utf-8"))
            clean_rec = Path(item["clean_receptor"])

            bz_meta_p = bz_root / cid / "boltz2_pred.json"
            bz_meta = json.loads(bz_meta_p.read_text(encoding="utf-8")) if bz_meta_p.is_file() else {"ok": False, "sdf_path": "", "iptm": 0.0}
            bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
            if not bz_rec_p.is_file():
                bz_rec_p = clean_rec

            pc_cache = per_case_cache_dir / f"{cid}.json"
            if pc_cache.is_file():
                res_case = json.loads(pc_cache.read_text(encoding="utf-8"))
            else:
                st = _build_fast_v2_state(item, fast_case, clean_rec, pb_pre_root)
                arb = _arbitrate_single_case(
                    cid,
                    item,
                    st,
                    bz_meta,
                    "",
                    None,
                    None,
                    None,
                    False,
                    cons_root,
                    pb_pre_root,
                    gpu,
                    tag_suffix="std_dual",
                )
                prev_r = prev_map.get(cid) or {}
                bz_w = float(prev_r.get("boltz2_wall_s") or bz_meta.get("wall_s") or 0.0)
                fast_w = float(fast_case.get("wall_s") or 0.0)
                res_case = {
                    "case_id": cid,
                    "sdf": arb["sdf"],
                    "source": arb["source"],
                    "reason": arb["reason"],
                    "evidence_tier": arb["evidence_tier"],
                    "admitted": arb["admitted"],
                    "consensus_engines": arb["consensus_engines"],
                    "receptor_mode": arb["receptor_mode"],
                    "eval_rec_path": str(bz_rec_p if arb.get("receptor_mode") == "boltz2_holo" else clean_rec),
                    "fast_wall_s": round(fast_w, 2),
                    "boltz2_wall_s": round(bz_w, 2),
                    "total_wall_s": round(fast_w + bz_w, 2),
                }
                pc_cache.write_text(json.dumps(res_case, ensure_ascii=False, indent=2), encoding="utf-8")

            arb_records[cid] = res_case
            pb_jobs.append((cid, res_case["eval_rec_path"], str(res_case.get("sdf") or ""), str(item["start_sdf"]), str(pb_out_root / cid)))
            if idx % 40 == 0 or idx == len(systems):
                print(f"[Standard-Dual {ds}] arbitrated {idx}/{len(systems)}", flush=True)

        pb_res: Dict[str, Tuple[bool, List[str]]] = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for cid, pv, fl in ex.map(_eval_pb_worker, pb_jobs):
                pb_res[cid] = (pv, fl)

        rows: List[Dict[str, Any]] = []
        ds_walls: List[float] = []
        std_hits: List[bool] = []
        fast_hits: List[bool] = []
        bz_hits: List[bool] = []
        pro_hits: List[bool] = []
        gnina_hits: List[bool] = []
        rmsds: List[float] = []
        pbs: List[bool] = []

        for item in systems:
            cid = item["case_id"]
            rc = arb_records[cid]
            ref_mols = [m for m in Chem.SDMolSupplier(str(item["reference_copies_sdf"]), removeHs=True, sanitize=True) if m is not None]
            rmsd = _calc_min_copy_rmsd(str(rc.get("sdf") or ""), ref_mols)
            pv, fl = pb_res.get(cid, (False, ["not_evaluated"]))
            hit = bool(rmsd is not None and rmsd < 2.0 and pv)
            w = float(rc["total_wall_s"])
            ds_walls.append(w)
            all_walls.append(w)
            std_hits.append(hit)
            pbs.append(pv)
            if rmsd is not None:
                rmsds.append(rmsd)

            prev_r = prev_map.get(cid) or {}
            fast_hits.append(fast_hit_map.get(cid, False))
            if "boltz2_hit" in prev_r:
                bz_hits.append(bool(prev_r["boltz2_hit"]))
            if "agrodock_hit" in prev_r:
                pro_hits.append(bool(prev_r["agrodock_hit"]))
            if "st_gnina_hit" in prev_r:
                gnina_hits.append(bool(prev_r["st_gnina_hit"]))

            rows.append({
                "case_id": cid,
                "domain": item.get("domain"),
                "source": rc["source"],
                "reason": rc["reason"],
                "receptor_mode": rc["receptor_mode"],
                "fast_wall_s": rc["fast_wall_s"],
                "boltz2_wall_s": rc["boltz2_wall_s"],
                "total_wall_s": w,
                "rmsd": rmsd,
                "pb_valid": pv,
                "hit": hit,
            })

        n = len(rows)
        n_hit = sum(std_hits)
        n_pb = sum(pbs)
        summary["datasets"][ds] = {
            "n_total": n,
            "n_evaluated": n,
            "top1_hit_n": n_hit,
            "top1_hit_pct": round(100.0 * n_hit / max(1, n), 1),
            "top1_hit_ci95_pct": _bootstrap_ci(std_hits),
            "pb_valid_n": n_pb,
            "pb_valid_pct": round(100.0 * n_pb / max(1, n), 1),
            "median_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
            "pose_median_wall_s": round(float(statistics.median(ds_walls)), 2) if ds_walls else None,
            "pose_mean_wall_s": round(float(statistics.mean(ds_walls)), 2) if ds_walls else None,
            "mcnemar_std_vs_fast": _exact_mcnemar(std_hits, fast_hits) if len(fast_hits) == n else None,
            "mcnemar_std_vs_st_gnina": _exact_mcnemar(std_hits, gnina_hits) if len(gnina_hits) == n else None,
            "mcnemar_std_vs_boltz2": _exact_mcnemar(std_hits, bz_hits) if len(bz_hits) == n else None,
            "mcnemar_pro_vs_std": _exact_mcnemar(pro_hits, std_hits) if len(pro_hits) == n else None,
        }
        (STD_OUT_ROOT / ds).mkdir(parents=True, exist_ok=True)
        (STD_OUT_ROOT / ds / f"{ds}_standard_dual_rows.json").write_text(
            json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary["overall_pose_median_wall_s"] = round(float(statistics.median(all_walls)), 2) if all_walls else None
    summary["overall_pose_mean_wall_s"] = round(float(statistics.mean(all_walls)), 2) if all_walls else None
    summary["overall_n_evaluated"] = len(all_walls)
    out_sum = STD_OUT_ROOT / "standard_dual_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Standard Dual Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate AgroDock-Standard dual-paradigm tier")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    run_standard_dual_eval(gpu=args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
