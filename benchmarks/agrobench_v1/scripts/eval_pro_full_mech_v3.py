#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated full-mechanism AgroDock-Pro evaluation with conditional P3 search, PB repair, and Ch0-Ch7 arbitration."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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

from app.modules.analysis.cross_engine_consensus import arbitrate_tri_paradigm_3d_consensus  # noqa: E402
from app.modules.analysis.mutagenesis_planner import assess_two_call_evidence_readiness  # noqa: E402
from app.services.agrodock_fast_pipeline import (  # noqa: E402
    _compute_fast_conservative_score,
    _ensure_pose_pb_validation,
    _extract_ledger_props,
    _relax_ligand_internal_strain,
    _run_gnina_local_pb_repair,
)
from app.services.docking_service import DockingConfig, DockingService  # noqa: E402
from app.services.native_baseline import run_native_baseline  # noqa: E402
from app.services.p2rank_service import P2RankService  # noqa: E402
from app.services.protenix_docking import ProtenixDockingAdapter  # noqa: E402
from eval_helpers import _dict_to_pose_ns  # noqa: E402
from benchmarks.agrobench_v1.scripts.eval_blind_pose_suite import (  # noqa: E402
    _arbitrate_single_case,
    _atomic_write_json,
    _batch_fetch_mmseqs2_msas,
    _bootstrap_ci,
    _calc_min_copy_rmsd,
    _eval_pb_cached_detail,
    _exact_mcnemar,
    _load_systems,
    _pick_proximal_protein_chain,
)
from benchmarks.agrobench_v1.scripts.eval_pro_upgraded_tier import (  # noqa: E402
    _load_diffdock_case,
    _load_protenix_record,
    _seed_isolated_pb_cache,
)
from routers.docking import _prioritize_multichain_and_cofactor_pockets  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
EVAL_ROOT = AGRO_V1 / "final_eval_outputs"
FAST_V3_ROOT = EVAL_ROOT / "ablation_tiers/fast_and_mut_timing/pose_fast_v3"
STD_DUAL_ROOT = EVAL_ROOT / "ablation_tiers/standard_dual"
PREV_PRO_UP_ROOT = EVAL_ROOT / "ablation_tiers/pro_upgraded"
PRO_FULL_OUT_ROOT = EVAL_ROOT / "ablation_tiers/pro_full_mech_v3"


def _eval_pb_worker(args: Tuple[str, str, str, str, str]) -> Tuple[str, bool, List[str]]:
    cid, rec_s, sdf_blk, start_s, work_s = args
    pv, fl = _eval_pb_cached_detail(Path(rec_s), sdf_blk, Path(start_s), Path(work_s))
    return cid, pv, fl


def _get_cnn_score(pose_obj: Any) -> float:
    inf = getattr(pose_obj, "interaction_summary", None) or {}
    val = inf.get("cnn_pose_score")
    if val is None:
        val = inf.get("cnn_score")
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _inject_ledger_scores(poses: List[Any], work_dir: Path, forced_pid: Optional[str] = None) -> None:
    ledger_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for p in poses:
        inf = getattr(p, "interaction_summary", None)
        if not isinstance(inf, dict):
            inf = {}
            p.interaction_summary = inf
        pid = forced_pid or str(inf.get("pocket_id") or "")
        if forced_pid and not inf.get("pocket_id"):
            inf["pocket_id"] = forced_pid
        rec_idx = inf.get("native_record_index")
        if pid and rec_idx is not None:
            if pid not in ledger_cache:
                ledger_cache[pid] = _extract_ledger_props(work_dir, pid)
            lprops = ledger_cache[pid].get(int(rec_idx), {})
            if inf.get("cnn_pose_score") is None and lprops.get("CNNscore") is not None:
                try:
                    inf["cnn_pose_score"] = float(lprops["CNNscore"])
                except (TypeError, ValueError):
                    pass
            if inf.get("cnn_affinity") is None and lprops.get("CNNaffinity") is not None:
                try:
                    inf["cnn_affinity"] = float(lprops["CNNaffinity"])
                except (TypeError, ValueError):
                    pass
            if getattr(p, "affinity", None) is None and lprops.get("minimizedAffinity") is not None:
                try:
                    p.affinity = float(lprops["minimizedAffinity"])
                except (TypeError, ValueError):
                    pass


def _select_p3_candidate(clean_rec: Path, searched_centers: List[List[float]]) -> Optional[Dict[str, Any]]:
    if not P2RankService.is_available():
        return None
    pr = P2RankService.predict_pockets(str(clean_rec))
    if not (pr.get("success") and pr.get("pockets")):
        return None
    pockets: List[Dict[str, Any]] = []
    for predicted in pr.get("pockets") or []:
        try:
            ctr = [float(predicted[f"center_{ax}"]) for ax in "xyz"]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(map(math.isfinite, ctr)) or any(math.dist(ctr, p["center"]) <= 5.0 for p in pockets):
            continue
        pockets.append({**predicted, "center": ctr})
        if len(pockets) == 4:
            break
    if len(pockets) >= 3:
        pockets, _ = _prioritize_multichain_and_cofactor_pockets(pockets, str(clean_rec))
    for idx_pk, pk in enumerate(pockets):
        ctr = pk["center"]
        if any(math.dist(ctr, sc) <= 5.0 for sc in searched_centers):
            continue
        prob = float(pk.get("probability") or 0.0)
        rk_raw = pk.get("rank")
        rk_num = int(rk_raw) if str(rk_raw or "").isdigit() else (idx_pk + 1)
        if prob >= 0.30 or rk_num <= 3:
            return pk
    return None


def _is_valid_physical_candidate(pose_obj: Any) -> bool:
    inf = getattr(pose_obj, "interaction_summary", None) or {}
    pv = inf.get("physical_validation") or {}
    if str(pv.get("status") or "").lower() != "pass":
        return False
    chk = pv.get("checks") or {}
    chem_st = str((chk.get("chemical_identity") or {}).get("status") or "").lower()
    ste_st = str((chk.get("coordinate_stereochemistry") or {}).get("status") or "").lower()
    if chem_st == "fail" or ste_st == "fail" or inf.get("state_matched") is False:
        return False
    return bool(str(getattr(pose_obj, "sdf_content", "") or "").strip())


def _box_cfg_for_pocket(calls: List[Dict[str, Any]], p_pid: str, p3_center: Optional[List[float]]) -> DockingConfig:
    if p_pid == "p3" and p3_center:
        return DockingConfig(
            center_x=float(p3_center[0]),
            center_y=float(p3_center[1]),
            center_z=float(p3_center[2]),
            size_x=26.0,
            size_y=26.0,
            size_z=26.0,
            exhaustiveness=16,
            num_modes=20,
        )
    match = next((c for c in calls if str(c.get("pocket_id") or "") == p_pid and c.get("box_center")), None)
    if match is None and calls:
        match = next((c for c in calls if c.get("box_center")), None)
    ctr = (match or {}).get("box_center") or [0.0, 0.0, 0.0]
    bs = (match or {}).get("box_size") or [26.0, 26.0, 26.0]
    return DockingConfig(
        center_x=float(ctr[0]),
        center_y=float(ctr[1]),
        center_z=float(ctr[2]),
        size_x=max(26.0, float(bs[0])),
        size_y=max(26.0, float(bs[1])),
        size_z=max(26.0, float(bs[2])),
        exhaustiveness=16,
        num_modes=20,
    )


def _prepare_full_mech_v3_state(
    ds: str,
    item: Dict[str, Any],
    ds_eval_root: Path,
    ds_out: Path,
    iso_pb_pre_root: Path,
) -> Dict[str, Any]:
    cid = item["case_id"]
    clean_rec = Path(item["clean_receptor"])
    start_sdf = Path(item["start_sdf"])
    nmeta_p = ds_eval_root / "phases/native" / f"{cid}.json"
    nmeta = json.loads(nmeta_p.read_text(encoding="utf-8"))
    rc_p = Path(str(nmeta.get("result_cache_path") or ""))
    rc = json.loads(rc_p.read_text(encoding="utf-8"))
    orig_work_dir = rc_p.parent

    all_poses: List[Any] = [_dict_to_pose_ns(p) for p in (rc.get("poses") or [])]
    _inject_ledger_scores(all_poses, orig_work_dir)

    mp = rc.get("multi_pocket_summary") or {}
    formal = dict(mp.get("formal_decision") or {})
    rd = dict(rc.get("research_decision") or {})
    ev_old = rc.get("evidence_readiness") or {}
    aux_receipt = mp.get("aux_auto_admission") or {}
    calls = list(mp.get("calls") or [])
    orig_pri_cid = formal.get("primary_candidate_id") or rd.get("primary_candidate_id")
    orig_pri_pose = next(
        (p for p in all_poses if (p.interaction_summary or {}).get("research_candidate_id") == orig_pri_cid),
        all_poses[0] if all_poses else None,
    )
    orig_tier = str(ev_old.get("evidence_tier") or formal.get("evidence_tier") or rd.get("evidence_tier") or "exploratory")
    if orig_tier == "insufficient":
        orig_tier = "exploratory"
    declared = str(rd.get("declared_start_smiles") or item["smiles"])

    # 1. Conditional third-pocket full-mechanism search (exhaustiveness=16)
    qual_calls = [c for c in calls if c.get("delivery_status") == "qualified_candidate"]
    max_cnn = max((_get_cnn_score(p) for p in all_poses), default=0.0)
    p3_triggered = bool((not qual_calls) or (max_cnn < 0.65))
    p3_searched = False
    p3_wall_s = 0.0
    p3_center: Optional[List[float]] = None

    p3_root = ds_out / "p3_runs" / cid
    p3_meta_p = p3_root / "p3_meta.json"
    if p3_triggered:
        if p3_meta_p.is_file():
            p3_meta = json.loads(p3_meta_p.read_text(encoding="utf-8"))
            p3_searched = bool(p3_meta.get("searched"))
            p3_wall_s = float(p3_meta.get("wall_s") or 0.0)
            p3_center = p3_meta.get("p3_center")
            if p3_searched and p3_meta.get("poses"):
                p3_poses = [_dict_to_pose_ns(p) for p in p3_meta["poses"]]
                _inject_ledger_scores(p3_poses, p3_root, forced_pid="p3")
                all_poses.extend(p3_poses)
        else:
            searched_centers = [c["box_center"] for c in calls if c.get("box_center")]
            cand_p3 = _select_p3_candidate(clean_rec, searched_centers)
            if cand_p3 is not None:
                p3_center = [float(v) for v in cand_p3["center"][:3]]
                svc = DockingService()
                svc.work_dir = p3_root / "native_two_call_p3"
                p3_cfg = DockingConfig(
                    center_x=p3_center[0],
                    center_y=p3_center[1],
                    center_z=p3_center[2],
                    size_x=26.0,
                    size_y=26.0,
                    size_z=26.0,
                    exhaustiveness=16,
                    num_modes=20,
                    box_source="p2rank",
                )
                t0_p3 = time.time()
                p3_poses_dicts: List[Dict[str, Any]] = []
                p3_ok = False
                p3_err = None
                try:
                    p3_res = run_native_baseline(
                        svc, p3_cfg, str(clean_rec), str(start_sdf),
                        declared_smiles_hint=declared, input_kind="sdf",
                        export_bundle=False, fast_mode=False, force_cpu=False,
                    )
                    for pp in (getattr(p3_res, "poses", None) or []):
                        p_d = asdict(pp)
                        inf_d = dict(p_d.get("interaction_summary") or {})
                        inf_d["pocket_id"] = "p3"
                        p_d["interaction_summary"] = inf_d
                        p3_poses_dicts.append(p_d)
                    p3_ok = True
                    p3_searched = True
                except Exception as exc:
                    p3_err = str(exc)[:200]
                p3_wall_s = round(time.time() - t0_p3, 2)
                _atomic_write_json(p3_meta_p, {
                    "case_id": cid,
                    "searched": p3_searched,
                    "ok": p3_ok,
                    "error": p3_err,
                    "p3_center": p3_center,
                    "wall_s": p3_wall_s,
                    "n_poses": len(p3_poses_dicts),
                    "poses": p3_poses_dicts,
                })
                if p3_searched and p3_poses_dicts:
                    p3_poses = [_dict_to_pose_ns(p) for p in p3_poses_dicts]
                    _inject_ledger_scores(p3_poses, p3_root, forced_pid="p3")
                    all_poses.extend(p3_poses)
            else:
                _atomic_write_json(p3_meta_p, {"case_id": cid, "searched": False, "ok": False, "reason": "no_distinct_p3_pocket", "wall_s": 0.0})

    # 2. Filter physically valid poses or apply local PoseBusters-minimized repair
    rep_dir = ds_out / "pb_repair" / cid
    passing_pool = [p for p in all_poses if _is_valid_physical_candidate(p)]
    if not passing_pool and all_poses:
        unval = [
            p for p in all_poses
            if str(((getattr(p, "interaction_summary", None) or {}).get("physical_validation") or {}).get("status") or "").lower() not in ("pass", "fail")
        ]
        unval.sort(key=lambda p: (_compute_fast_conservative_score(p), _get_cnn_score(p)), reverse=True)
        for idx_u, u_pose in enumerate(unval[:5]):
            u_pid = str((u_pose.interaction_summary or {}).get("pocket_id") or "p1")
            bcfg = _box_cfg_for_pocket(calls, u_pid, p3_center)
            _ensure_pose_pb_validation(u_pose, clean_rec, bcfg, rep_dir / f"lazy_pb_{idx_u}")
        passing_pool = [p for p in all_poses if _is_valid_physical_candidate(p)]

    pb_local_repaired = False
    if not passing_pool and all_poses:
        cand_rep = sorted(
            [p for p in all_poses if str(getattr(p, "sdf_content", "") or "").strip()],
            key=lambda p: (_compute_fast_conservative_score(p), _get_cnn_score(p)),
            reverse=True,
        )
        for r_pose in cand_rep[:3]:
            r_pid = str((r_pose.interaction_summary or {}).get("pocket_id") or "p1")
            bcfg = _box_cfg_for_pocket(calls, r_pid, p3_center)
            repaired = _run_gnina_local_pb_repair(clean_rec, r_pose, bcfg, rep_dir, use_cpu=False)
            if repaired is not None:
                r_inf = r_pose.interaction_summary or {}
                r_pose.interaction_summary = r_inf
                r_pose.sdf_content = repaired["sdf_block"]
                if repaired.get("affinity") is not None:
                    r_pose.affinity = repaired["affinity"]
                r_inf["physical_validation"] = repaired["physical_validation"]
                if repaired.get("cnn_score") is not None:
                    r_inf["cnn_pose_score"] = repaired["cnn_score"]
                if repaired.get("cnn_affinity") is not None:
                    r_inf["cnn_affinity"] = repaired["cnn_affinity"]
                r_inf["pb_local_repaired"] = True
                r_inf["pb_local_repair_shift_A"] = repaired["repair_shift_A"]
                pb_local_repaired = True
                passing_pool = [r_pose]
                break

    # 3. Conservative physics-ML lower-bound selection and restrained MMFF94s relaxation
    strain_relaxed = False
    if passing_pool:
        passing_pool.sort(
            key=lambda p: (
                _compute_fast_conservative_score(p),
                _get_cnn_score(p),
                -float(getattr(p, "affinity", 0.0) or 0.0),
            ),
            reverse=True,
        )
        pri_pose = passing_pool[0]
    else:
        pri_pose = orig_pri_pose

    if pri_pose is not None:
        pri_inf = pri_pose.interaction_summary or {}
        pri_pose.interaction_summary = pri_inf
        pri_pid = str(pri_inf.get("pocket_id") or formal.get("primary") or "p1")
        win_cfg = _box_cfg_for_pocket(calls, pri_pid, p3_center)
        pv_cur = dict(pri_inf.get("physical_validation") or {})
        rel_dir = ds_out / "strain_relax" / cid
        if getattr(pri_pose, "sdf_content", None):
            relaxed = _relax_ligand_internal_strain(
                str(pri_pose.sdf_content),
                clean_rec,
                win_cfg,
                rel_dir,
                existing_pv=pv_cur,
                pose_summary=pri_inf,
            )
            if relaxed is not None:
                pri_pose.sdf_content = relaxed["sdf_block"]
                pri_inf["physical_validation"] = relaxed["physical_validation"]
                pri_inf["strain_relaxed"] = True
                pri_inf["strain_relax_rmsd_A"] = relaxed["relax_rmsd_A"]
                strain_relaxed = True
        all_poses = [pri_pose] + [p for p in all_poses if p is not pri_pose]

    cur_sdf = str(getattr(pri_pose, "sdf_content", "") or "") if pri_pose is not None else ""
    pri_inf = (pri_pose.interaction_summary or {}) if pri_pose is not None else {}
    pri_cid = pri_inf.get("research_candidate_id") or orig_pri_cid
    pri_pid = pri_inf.get("pocket_id") or formal.get("primary") or "p1"
    pv_pass = _is_valid_physical_candidate(pri_pose) if pri_pose is not None else False
    if not pv_pass and cur_sdf:
        nat_pb_ok, _ = _eval_pb_cached_detail(clean_rec, cur_sdf, start_sdf, iso_pb_pre_root / cid / "nat")
        if nat_pb_ok:
            pv_pass = True
            pri_inf["physical_validation"] = {"status": "pass", "rechecked_v3": True}

    formal_eval = dict(formal)
    formal_eval["primary"] = pri_pid
    formal_eval["primary_candidate_id"] = pri_cid
    rd_eval = dict(rd)
    if pv_pass:
        rd_eval["delivery_status"] = "qualified_candidate"
        rd_eval["delivery_candidate_id"] = pri_cid
        rd_eval["primary_candidate_id"] = pri_cid

    # Retain orig_work_dir for evidence-readiness assessment
    new_ev = assess_two_call_evidence_readiness(
        formal_eval,
        rd_eval,
        pri_pose,
        aux_receipt=aux_receipt,
        work_dir=orig_work_dir if orig_work_dir.is_dir() else None,
    )
    tier = str(new_ev.get("evidence_tier") or orig_tier or "exploratory")
    if tier == "insufficient":
        tier = "exploratory"
    admitted = bool(pv_pass and new_ev.get("mutation_candidate_ready"))
    rule_d_promoted = (rd.get("native_selection_trigger") == "same_box_dominant_cnn_pose_qualified") or (pri_cid != orig_pri_cid)

    return {
        "all_poses": all_poses,
        "orig_pri_pose": orig_pri_pose,
        "orig_sdf": str(getattr(orig_pri_pose, "sdf_content", "") or "") if orig_pri_pose else "",
        "pri_pose": pri_pose,
        "cur_sdf": cur_sdf,
        "cur_aff": getattr(pri_pose, "affinity", None) if pri_pose else None,
        "cur_cnn": _get_cnn_score(pri_pose) if pri_pose else 0.0,
        "tier": tier,
        "orig_tier": orig_tier,
        "admitted": admitted,
        "declared": declared,
        "rule_d_promoted": rule_d_promoted,
        "native_wall_s": round(float(nmeta.get("wall_s") or 0.0) + p3_wall_s, 2),
        "p3_triggered": p3_triggered,
        "p3_searched": p3_searched,
        "p3_wall_s": p3_wall_s,
        "pb_local_repaired": pb_local_repaired,
        "strain_relaxed": strain_relaxed,
        "winner_pocket": pri_pid,
        "phys_pb_valid": pv_pass,
    }


def dry_run_preflight() -> Dict[str, Any]:
    """Read-only preflight check for native pools, cached runs, and P3 trigger counts."""
    ds_report: Dict[str, Any] = {}
    all_ready = True
    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        ds_eval_root = EVAL_ROOT / ds
        p3_list: List[str] = []
        missing_native: List[str] = []
        missing_bz: List[str] = []
        ptx_cached = 0
        for item in systems:
            cid = item["case_id"]
            nm_p = ds_eval_root / "phases/native" / f"{cid}.json"
            rc_ok = False
            if nm_p.is_file():
                nm = json.loads(nm_p.read_text(encoding="utf-8"))
                rc_p = Path(str(nm.get("result_cache_path") or ""))
                if rc_p.is_file():
                    rc_ok = True
                    rc = json.loads(rc_p.read_text(encoding="utf-8"))
                    mp = rc.get("multi_pocket_summary") or {}
                    calls = mp.get("calls") or []
                    qual_calls = [c for c in calls if c.get("delivery_status") == "qualified_candidate"]
                    poses = [_dict_to_pose_ns(p) for p in (rc.get("poses") or [])]
                    max_cnn = max((_get_cnn_score(p) for p in poses), default=0.0)
                    if (not qual_calls) or (max_cnn < 0.65):
                        p3_list.append(cid)
            if not rc_ok:
                missing_native.append(cid)
            if not (ds_eval_root / "phases/boltz2_clean" / cid / "boltz2_pred.json").is_file():
                missing_bz.append(cid)
            if (
                (ds_eval_root / "phases/protenix_v2" / f"{cid}_ptx.json").is_file()
                or (PREV_PRO_UP_ROOT / ds / "protenix_extra" / f"{cid}_ptx.json").is_file()
                or (PRO_FULL_OUT_ROOT / ds / "protenix_extra" / f"{cid}_ptx.json").is_file()
            ):
                ptx_cached += 1
        if missing_native or missing_bz:
            all_ready = False
        ds_report[ds] = {
            "n_systems": len(systems),
            "full_mech_native_ready": len(systems) - len(missing_native),
            "missing_native": missing_native,
            "boltz2_ready": len(systems) - len(missing_bz),
            "protenix_total_cached": ptx_cached,
            "p3_conditional_trigger_count": len(p3_list),
            "p3_conditional_trigger_cases": p3_list,
        }
    rep = {
        "schema": "agrodock-pro-full-mech-v3-dry-run-v1",
        "dry_run": True,
        "all_required_inputs_ready": all_ready,
        "isolated_output_root": str(PRO_FULL_OUT_ROOT),
        "datasets": ds_report,
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    return rep


def run_pro_full_mech_v3(gpu: int = 0) -> Dict[str, Any]:
    PRO_FULL_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "schema": "agrodock-pro-full-mech-v3-eval-v1",
        "physical_base": "full_mech_exh16_p3_conserv_pb_mmff94s",
        "datasets": {},
    }
    all_walls: List[float] = []

    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        ds_eval_root = EVAL_ROOT / ds
        bz_root = ds_eval_root / "phases/boltz2_clean"
        dd_res_dir = ds_eval_root / "phases/diffdock_clean/results"
        ptx_v2_dir = ds_eval_root / "phases/protenix_v2"
        prev_ptx_extra_dir = PREV_PRO_UP_ROOT / ds / "protenix_extra"
        ro_pb_pre_root = ds_eval_root / "phases/eval_pb_pre"

        ds_out = PRO_FULL_OUT_ROOT / ds
        cons_root = ds_out / "cons_work"
        iso_pb_pre_root = ds_out / "pb_pre_work"
        pb_out_root = ds_out / "pb_eval"
        ptx_extra_dir = ds_out / "protenix_extra"
        per_case_cache_dir = ds_out / "per_case"
        for d in (cons_root, iso_pb_pre_root, pb_out_root, ptx_extra_dir, per_case_cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        prev_rows_p = ds_eval_root / f"{ds}_rows.json"
        prev_map: Dict[str, Dict[str, Any]] = {}
        if prev_rows_p.is_file():
            for r in json.loads(prev_rows_p.read_text(encoding="utf-8")).get("rows") or []:
                prev_map[str(r["case_id"])] = r

        std_rows_p = STD_DUAL_ROOT / ds / f"{ds}_standard_dual_rows.json"
        std_hit_map: Dict[str, bool] = {}
        if std_rows_p.is_file():
            for sr in json.loads(std_rows_p.read_text(encoding="utf-8")).get("rows") or []:
                std_hit_map[str(sr["case_id"])] = bool(sr.get("hit"))

        fast_rows_p = FAST_V3_ROOT / ds / f"{ds}_fast_per_case.json"
        fast_hit_map: Dict[str, bool] = {}
        if fast_rows_p.is_file():
            for fr in json.loads(fast_rows_p.read_text(encoding="utf-8")):
                fast_hit_map[str(fr["case_id"])] = bool(fr.get("hit"))

        states: Dict[str, Dict[str, Any]] = {}
        bz_map: Dict[str, Dict[str, Any]] = {}
        dd_map: Dict[str, Tuple[str, Optional[float]]] = {}
        ptx_eligible: Dict[str, Tuple[str, str, Path, str]] = {}
        ptx_outputs: Dict[str, Tuple[Optional[str], Optional[float], bool, str, Optional[float], bool]] = {}

        for idx, item in enumerate(systems, 1):
            cid = item["case_id"]
            clean_rec = Path(item["clean_receptor"])
            start_sdf = Path(item["start_sdf"])
            _seed_isolated_pb_cache(ro_pb_pre_root, iso_pb_pre_root, cid, ("bz", "cf"))

            st = _prepare_full_mech_v3_state(ds, item, ds_eval_root, ds_out, iso_pb_pre_root)
            states[cid] = st

            bz_meta_p = bz_root / cid / "boltz2_pred.json"
            bz_meta = json.loads(bz_meta_p.read_text(encoding="utf-8")) if bz_meta_p.is_file() else {"ok": False, "sdf_path": "", "iptm": 0.0}
            bz_map[cid] = bz_meta
            bz_sdf = Path(bz_meta["sdf_path"]).read_text(errors="replace") if bz_meta.get("sdf_path") and Path(bz_meta["sdf_path"]).is_file() else ""
            bz_iptm = float(bz_meta.get("iptm") or 0.0)
            bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
            if not bz_rec_p.is_file():
                bz_rec_p = clean_rec

            dd_sdf, dd_conf = _load_diffdock_case(dd_res_dir, cid)
            dd_map[cid] = (dd_sdf, dd_conf)

            bz_pb_valid, _ = _eval_pb_cached_detail(bz_rec_p, bz_sdf, start_sdf, iso_pb_pre_root / cid / "bz")
            nat_pb_valid, _ = _eval_pb_cached_detail(clean_rec, st["cur_sdf"], start_sdf, iso_pb_pre_root / cid / "nat")

            ce = 0
            d_bz = None
            tier_eff = st["tier"]
            if st["pri_pose"] is not None and st["cur_sdf"] and (bz_sdf or dd_sdf):
                arb_tri = arbitrate_tri_paradigm_3d_consensus(
                    clean_rec,
                    st["pri_pose"],
                    st["all_poses"],
                    boltz_sdf=bz_sdf,
                    boltz_lig_iptm=bz_iptm,
                    boltz_pb_valid=bz_pb_valid,
                    diffdock_sdf=dd_sdf,
                    diffdock_confidence=dd_conf,
                    primary_evidence_tier=st["tier"],
                    primary_pb_valid=bool(nat_pb_valid),
                    work_dir=cons_root / f"{cid}_pre",
                    declared_smiles=st["declared"],
                    enable_sprint_c=True,
                )
                ce = int(arb_tri.get("consensus_engines") or 0)
                if arb_tri.get("action") == "promote_consensus" and ce >= 2:
                    tier_eff = "high"
                d_bz = (arb_tri.get("cross_engine_distances") or {}).get("d_pri_bz")

            ptx_needed = (
                (tier_eff != "high" and ce == 0 and (d_bz is None or float(d_bz) > 2.0))
                or (d_bz is not None and float(d_bz) > 3.5 and bz_iptm >= 0.80)
            )
            ptx_rec_tup = _load_protenix_record([ptx_v2_dir, prev_ptx_extra_dir, ptx_extra_dir], cid)
            if ptx_needed:
                ch, n_res, seq = _pick_proximal_protein_chain(clean_rec, bz_sdf)
                if n_res <= 800 and seq and st["declared"]:
                    ptx_eligible[cid] = (ch, seq, clean_rec, st["declared"])
            ptx_outputs[cid] = ptx_rec_tup
            if idx % 40 == 0 or idx == len(systems):
                print(f"[Full-Mech-v3 {ds}] prepared physical state {idx}/{len(systems)}", flush=True)

        missing_ptx = {cid: val for cid, val in ptx_eligible.items() if not ptx_outputs[cid][5]}
        if missing_ptx:
            print(f"[Full-Mech-v3 {ds}] Running {len(missing_ptx)} missing Protenix systems...", flush=True)
            need_msa = [(cid, v[1]) for cid, v in missing_ptx.items()]
            msa_map = _batch_fetch_mmseqs2_msas(need_msa, ptx_extra_dir)
            for idx_p, (cid, (ch, _, clean_rec, smi)) in enumerate(missing_ptx.items(), 1):
                p_meta = ptx_extra_dir / f"{cid}_ptx.json"
                t_p = time.time()
                adapter = ProtenixDockingAdapter(ptx_extra_dir / cid / "work")
                cfg = DockingConfig(
                    center_x=0.0, center_y=0.0, center_z=0.0,
                    size_x=30.0, size_y=30.0, size_z=30.0,
                    system_class="joint_prediction",
                )
                msa_p = msa_map.get(cid)
                if not msa_p or not msa_p.is_file():
                    _atomic_write_json(p_meta, {"ok": False, "reason": "no_msa", "wall_s": round(time.time() - t_p, 2)})
                else:
                    try:
                        res = adapter.run(
                            str(clean_rec), smi, cfg,
                            chain_id=ch, msa_path=str(msa_p),
                            single_sequence=False, samples=4, sampling_steps=100, seed=2027,
                            gpu=int(gpu), sanitize_receptor=False,
                        )
                        if res.get("status") != "completed" or not res.get("candidates"):
                            _atomic_write_json(p_meta, {
                                "ok": False,
                                "reason": res.get("error") or "failed",
                                "rejected_samples": res.get("rejected_samples") or [],
                                "wall_s": round(time.time() - t_p, 2),
                            })
                        else:
                            cands = sorted(
                                res["candidates"],
                                key=lambda c: float((c.get("confidence") or {}).get("iptm") or (c.get("confidence") or {}).get("ranking_score") or 0.0),
                                reverse=True,
                            )
                            best = cands[0]
                            sdf_p = Path(str(best.get("sdf_path") or ""))
                            ptx_rec_s = str(best.get("receptor_path") or "")
                            cf_v = round(float((best.get("confidence") or {}).get("iptm") or (best.get("confidence") or {}).get("ranking_score") or 0.0), 4)
                            pb_ok = bool(best.get("posebusters_valid", False))
                            if sdf_p.is_file():
                                _atomic_write_json(p_meta, {
                                    "ok": True,
                                    "sdf_path": str(sdf_p),
                                    "rec_path": ptx_rec_s,
                                    "conf": cf_v,
                                    "pb_valid": pb_ok,
                                    "n_candidates": len(cands),
                                    "wall_s": round(time.time() - t_p, 2),
                                })
                            else:
                                _atomic_write_json(p_meta, {"ok": False, "reason": "missing_sdf", "wall_s": round(time.time() - t_p, 2)})
                    except Exception as exc:
                        _atomic_write_json(p_meta, {"ok": False, "reason": f"err:{str(exc)[:180]}", "wall_s": round(time.time() - t_p, 2)})
                ptx_outputs[cid] = _load_protenix_record([ptx_v2_dir, prev_ptx_extra_dir, ptx_extra_dir], cid)
                print(f"[Full-Mech-v3 Protenix {idx_p:02d}/{len(missing_ptx)}] {cid} done", flush=True)

        arb_records: Dict[str, Dict[str, Any]] = {}
        pb_jobs: List[Tuple[str, str, str, str, str]] = []
        n_ptx_trig = len(ptx_eligible)
        n_ptx_cache_hit = sum(1 for c in ptx_eligible if ptx_outputs[c][5])

        for idx, item in enumerate(systems, 1):
            cid = item["case_id"]
            clean_rec = Path(item["clean_receptor"])
            st = states[cid]
            bz_meta = bz_map[cid]
            bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
            if not bz_rec_p.is_file():
                bz_rec_p = clean_rec
            dd_sdf, dd_conf = dd_map[cid]

            if cid in ptx_eligible:
                ptx_sdf, ptx_conf, ptx_pb, ptx_rec_path, ptx_wall, ptx_cached = ptx_outputs[cid]
            else:
                ptx_sdf, ptx_conf, ptx_pb, ptx_rec_path, ptx_wall, ptx_cached = (None, None, False, "", None, False)

            pc_cache = per_case_cache_dir / f"{cid}.json"
            if pc_cache.is_file():
                res_case = json.loads(pc_cache.read_text(encoding="utf-8"))
            else:
                item_eval = dict(item)
                if ptx_rec_path:
                    item_eval["protenix_rec_path"] = ptx_rec_path
                arb = _arbitrate_single_case(
                    cid,
                    item_eval,
                    st,
                    bz_meta,
                    dd_sdf,
                    dd_conf,
                    ptx_sdf,
                    ptx_conf,
                    ptx_pb,
                    cons_root,
                    iso_pb_pre_root,
                    gpu,
                    tag_suffix="pro_full_v3",
                )
                prev_r = prev_map.get(cid) or {}
                nat_w = float(st.get("native_wall_s") or 0.0)
                dd_w = float(prev_r.get("diffdock_wall_s") or 0.0)
                bz_w = float(prev_r.get("boltz2_wall_s") or bz_meta.get("wall_s") or 0.0)
                ptx_w_used = float(ptx_wall if ptx_wall is not None else (prev_r.get("protenix_wall_s") or 0.0)) if (cid in ptx_eligible and ptx_cached) else 0.0

                rmode = str(arb.get("receptor_mode") or "crystal")
                if rmode == "boltz2_holo":
                    eval_rec = bz_rec_p
                elif rmode == "protenix_holo" and ptx_rec_path and Path(ptx_rec_path).is_file():
                    eval_rec = Path(ptx_rec_path)
                else:
                    eval_rec = clean_rec

                res_case = {
                    "case_id": cid,
                    "sdf": arb["sdf"],
                    "source": arb["source"],
                    "reason": arb["reason"],
                    "evidence_tier": arb["evidence_tier"],
                    "admitted": arb["admitted"],
                    "div_action": arb["div_action"],
                    "consensus_engines": arb["consensus_engines"],
                    "receptor_mode": rmode,
                    "eval_rec_path": str(eval_rec),
                    "ptx_needed": bool(cid in ptx_eligible),
                    "ptx_cache_hit": bool(ptx_cached),
                    "p3_triggered": bool(st["p3_triggered"]),
                    "p3_searched": bool(st["p3_searched"]),
                    "pb_local_repaired": bool(st["pb_local_repaired"]),
                    "strain_relaxed": bool(st["strain_relaxed"]),
                    "winner_pocket": st["winner_pocket"],
                    "phys_pb_valid": bool(st["phys_pb_valid"]),
                    "phys_sdf": st["cur_sdf"],
                    "native_wall_s": round(nat_w, 2),
                    "diffdock_wall_s": round(dd_w, 2),
                    "boltz2_wall_s": round(bz_w, 2),
                    "protenix_wall_s": round(ptx_w_used, 2),
                    "total_wall_s": round(nat_w + dd_w + bz_w + ptx_w_used, 2),
                }
                pc_cache.write_text(json.dumps(res_case, ensure_ascii=False, indent=2), encoding="utf-8")

            arb_records[cid] = res_case
            pb_jobs.append((cid, res_case["eval_rec_path"], str(res_case.get("sdf") or ""), str(item["start_sdf"]), str(pb_out_root / cid)))
            if idx % 40 == 0 or idx == len(systems):
                print(f"[Full-Mech-v3 {ds}] arbitrated {idx}/{len(systems)}", flush=True)

        pb_res: Dict[str, Tuple[bool, List[str]]] = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for cid, pv, fl in ex.map(_eval_pb_worker, pb_jobs):
                pb_res[cid] = (pv, fl)

        rows: List[Dict[str, Any]] = []
        ds_walls: List[float] = []
        v3_hits: List[bool] = []
        phys_v3_hits: List[bool] = []
        old_nat_hits: List[bool] = []
        old_pro_hits: List[bool] = []
        std_hits: List[bool] = []
        fast_hits: List[bool] = []
        bz_hits: List[bool] = []
        gnina_hits: List[bool] = []
        rmsds: List[float] = []
        pbs: List[bool] = []

        for item in systems:
            cid = item["case_id"]
            rc = arb_records[cid]
            ref_mols = [m for m in Chem.SDMolSupplier(str(item["reference_copies_sdf"]), removeHs=True, sanitize=True) if m is not None]
            rmsd = _calc_min_copy_rmsd(str(rc.get("sdf") or ""), ref_mols)
            phys_rmsd = _calc_min_copy_rmsd(str(rc.get("phys_sdf") or ""), ref_mols)
            pv, fl = pb_res.get(cid, (False, ["not_evaluated"]))
            hit = bool(rmsd is not None and rmsd < 2.0 and pv)
            phys_hit = bool(phys_rmsd is not None and phys_rmsd < 2.0 and bool(rc.get("phys_pb_valid")))

            w = float(rc["total_wall_s"])
            ds_walls.append(w)
            all_walls.append(w)
            v3_hits.append(hit)
            phys_v3_hits.append(phys_hit)
            pbs.append(pv)
            if rmsd is not None:
                rmsds.append(rmsd)

            prev_r = prev_map.get(cid) or {}
            fast_hits.append(fast_hit_map.get(cid, False))
            if cid in std_hit_map:
                std_hits.append(std_hit_map[cid])
            if "native_rule_d_hit" in prev_r:
                old_nat_hits.append(bool(prev_r["native_rule_d_hit"]))
            if "agrodock_hit" in prev_r:
                old_pro_hits.append(bool(prev_r["agrodock_hit"]))
            if "boltz2_hit" in prev_r:
                bz_hits.append(bool(prev_r["boltz2_hit"]))
            if "st_gnina_hit" in prev_r:
                gnina_hits.append(bool(prev_r["st_gnina_hit"]))

            rows.append({
                "case_id": cid,
                "domain": item.get("domain"),
                "source": rc["source"],
                "reason": rc["reason"],
                "receptor_mode": rc["receptor_mode"],
                "winner_pocket": rc["winner_pocket"],
                "p3_triggered": rc["p3_triggered"],
                "p3_searched": rc["p3_searched"],
                "pb_local_repaired": rc["pb_local_repaired"],
                "strain_relaxed": rc["strain_relaxed"],
                "ptx_needed": rc["ptx_needed"],
                "ptx_cache_hit": rc["ptx_cache_hit"],
                "phys_rmsd": phys_rmsd,
                "phys_pb_valid": rc["phys_pb_valid"],
                "phys_hit": phys_hit,
                "native_wall_s": rc["native_wall_s"],
                "diffdock_wall_s": rc["diffdock_wall_s"],
                "boltz2_wall_s": rc["boltz2_wall_s"],
                "protenix_wall_s": rc["protenix_wall_s"],
                "total_wall_s": w,
                "rmsd": rmsd,
                "pb_valid": pv,
                "pb_failed_rules": fl,
                "hit": hit,
            })

        n = len(rows)
        n_hit = sum(v3_hits)
        n_phys_hit = sum(phys_v3_hits)
        n_pb = sum(pbs)
        summary["datasets"][ds] = {
            "n_total": n,
            "n_evaluated": n,
            "phys_top1_hit_n": n_phys_hit,
            "phys_top1_hit_pct": round(100.0 * n_phys_hit / max(1, n), 1),
            "top1_hit_n": n_hit,
            "top1_hit_pct": round(100.0 * n_hit / max(1, n), 1),
            "top1_hit_ci95_pct": _bootstrap_ci(v3_hits),
            "pb_valid_n": n_pb,
            "pb_valid_pct": round(100.0 * n_pb / max(1, n), 1),
            "median_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
            "pose_median_wall_s": round(float(statistics.median(ds_walls)), 2) if ds_walls else None,
            "pose_mean_wall_s": round(float(statistics.mean(ds_walls)), 2) if ds_walls else None,
            "p3_triggered_n": sum(1 for r in rows if r["p3_triggered"]),
            "p3_searched_n": sum(1 for r in rows if r["p3_searched"]),
            "p3_won_n": sum(1 for r in rows if r["winner_pocket"] == "p3"),
            "pb_local_repaired_n": sum(1 for r in rows if r["pb_local_repaired"]),
            "strain_relaxed_n": sum(1 for r in rows if r["strain_relaxed"]),
            "ptx_triggered_n": n_ptx_trig,
            "ptx_cache_hit_n": n_ptx_cache_hit,
            "ptx_cache_miss_n": n_ptx_trig - n_ptx_cache_hit,
            "mcnemar_phys_v3_vs_old_native": _exact_mcnemar(phys_v3_hits, old_nat_hits) if len(old_nat_hits) == n else None,
            "mcnemar_full_v3_vs_frozen_pro": _exact_mcnemar(v3_hits, old_pro_hits) if len(old_pro_hits) == n else None,
            "mcnemar_full_v3_vs_standard": _exact_mcnemar(v3_hits, std_hits) if len(std_hits) == n else None,
            "mcnemar_full_v3_vs_fast": _exact_mcnemar(v3_hits, fast_hits) if len(fast_hits) == n else None,
            "mcnemar_full_v3_vs_boltz2": _exact_mcnemar(v3_hits, bz_hits) if len(bz_hits) == n else None,
            "mcnemar_full_v3_vs_st_gnina": _exact_mcnemar(v3_hits, gnina_hits) if len(gnina_hits) == n else None,
        }
        (ds_out / f"{ds}_pro_full_v3_rows.json").write_text(
            json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary["overall_pose_median_wall_s"] = round(float(statistics.median(all_walls)), 2) if all_walls else None
    summary["overall_pose_mean_wall_s"] = round(float(statistics.mean(all_walls)), 2) if all_walls else None
    summary["overall_n_evaluated"] = len(all_walls)
    out_sum = PRO_FULL_OUT_ROOT / "pro_full_mech_v3_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Full-Mech-v3 Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Isolated AgroDock-Pro full-mechanism pose evaluation"
    )
    ap.add_argument("--dry-run", action="store_true", help="Read-only preflight check of caches and P3 triggers")
    ap.add_argument("--gpu", type=int, default=0, help="Logical GPU index")
    args = ap.parse_args()
    if args.dry_run:
        rep = dry_run_preflight()
        return 0 if rep.get("all_required_inputs_ready") else 1
    run_pro_full_mech_v3(gpu=args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
