#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated AgroDock-Pro evaluation sharing the multi-box Fast-v3 physical base and Ch0-Ch7 arbitration."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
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
from benchmarks.agrobench_v1.scripts.eval_standard_dual_tier import _build_fast_v2_state  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
EVAL_ROOT = AGRO_V1 / "final_eval_outputs"
FAST_V3_ROOT = EVAL_ROOT / "ablation_tiers/fast_and_mut_timing/pose_fast_v3"
STD_DUAL_ROOT = EVAL_ROOT / "ablation_tiers/standard_dual"
PRO_UP_OUT_ROOT = EVAL_ROOT / "ablation_tiers/pro_upgraded"


def _eval_pb_worker(args: Tuple[str, str, str, str, str]) -> Tuple[str, bool, List[str]]:
    cid, rec_s, sdf_blk, start_s, work_s = args
    pv, fl = _eval_pb_cached_detail(Path(rec_s), sdf_blk, Path(start_s), Path(work_s))
    return cid, pv, fl


def _load_diffdock_case(dd_res_dir: Path, cid: str) -> Tuple[str, Optional[float]]:
    dd_cdir = dd_res_dir / cid
    dd_r1 = dd_cdir / "rank1.sdf"
    dd_sdf = dd_r1.read_text(errors="replace") if dd_r1.is_file() else ""
    dd_conf: Optional[float] = None
    if dd_cdir.is_dir():
        for fp in sorted(dd_cdir.glob("rank1_confidence*.sdf")):
            m = re.search(r"confidence(-?\d+(?:\.\d+)?)", fp.name)
            if m:
                dd_conf = float(m.group(1))
                break
    return dd_sdf, dd_conf


def _load_protenix_record(ptx_dirs: List[Path], cid: str) -> Tuple[Optional[str], Optional[float], bool, str, Optional[float], bool]:
    for p_dir in ptx_dirs:
        p_meta = p_dir / f"{cid}_ptx.json"
        if not p_meta.is_file():
            continue
        try:
            pm = json.loads(p_meta.read_text(encoding="utf-8"))
        except Exception:
            continue
        sdf_f = Path(str(pm.get("sdf_path") or ""))
        sdf_txt = sdf_f.read_text(errors="replace") if pm.get("ok") and sdf_f.is_file() else None
        return (
            sdf_txt,
            pm.get("conf"),
            bool(pm.get("pb_valid", False)),
            str(pm.get("rec_path") or ""),
            pm.get("wall_s"),
            True,
        )
    return None, None, False, "", None, False


def _seed_isolated_pb_cache(readonly_pb_pre: Path, iso_pb_pre: Path, cid: str, tags: Tuple[str, ...]) -> None:
    """Copy cached Boltz-2/Cofold PB records into an isolated directory without modifying phases/."""
    for tag in tags:
        src = readonly_pb_pre / cid / tag / "pb_res.json"
        dst = iso_pb_pre / cid / tag / "pb_res.json"
        if src.is_file() and not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def dry_run_preflight() -> Dict[str, Any]:
    """Read-only preflight validation of all 242 cached inputs and output directory isolation."""
    datasets_report: Dict[str, Any] = {}
    all_ready = True
    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        ds_eval_root = EVAL_ROOT / ds
        bz_root = ds_eval_root / "phases/boltz2_clean"
        dd_res_dir = ds_eval_root / "phases/diffdock_clean/results"
        ptx_dir = ds_eval_root / "phases/protenix_v2"
        ptx_extra_dir = PRO_UP_OUT_ROOT / ds / "protenix_extra"

        missing_fast: List[str] = []
        missing_bz: List[str] = []
        missing_dd: List[str] = []
        ptx_cached = 0
        for item in systems:
            cid = item["case_id"]
            if not (FAST_V3_ROOT / ds / "per_case" / f"{cid}.json").is_file():
                missing_fast.append(cid)
            if not (bz_root / cid / "boltz2_pred.json").is_file():
                missing_bz.append(cid)
            if not (dd_res_dir / cid / "rank1.sdf").is_file():
                missing_dd.append(cid)
            if (ptx_dir / f"{cid}_ptx.json").is_file() or (ptx_extra_dir / f"{cid}_ptx.json").is_file():
                ptx_cached += 1

        if missing_fast or missing_bz:
            all_ready = False

        n_sys = len(systems)
        datasets_report[ds] = {
            "n_systems": n_sys,
            "pose_fast_v3_ready": n_sys - len(missing_fast),
            "pose_fast_v3_missing": missing_fast,
            "boltz2_clean_ready": n_sys - len(missing_bz),
            "boltz2_clean_missing": missing_bz,
            "diffdock_clean_rank1_ready": n_sys - len(missing_dd),
            "diffdock_clean_rank1_missing": missing_dd,
            "protenix_v2_cached": ptx_cached,
        }

    report = {
        "schema": "agrodock-pro-upgraded-dry-run-v1",
        "dry_run": True,
        "all_required_inputs_ready": all_ready,
        "isolated_output_root": str(PRO_UP_OUT_ROOT),
        "writes_to_frozen_tables": False,
        "estimated_wall_time": {
            "reuse_protenix_cache_only": "~3-5 min (reuse cached DiffDock/Boltz2/Protenix outputs + Ch0-Ch7 + PoseBusters)",
            "run_missing_protenix": "~15-35 min depending on newly triggered Protenix cases (~90-140 s each)",
        },
        "datasets": datasets_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def run_pro_upgraded_eval(gpu: int = 0, *, run_missing_protenix: bool = False) -> Dict[str, Any]:
    """Run isolated AgroDock-Pro evaluation and write outputs under ablation_tiers/pro_upgraded/."""
    from app.modules.analysis.cross_engine_consensus import arbitrate_tri_paradigm_3d_consensus
    from app.services.docking_service import DockingConfig
    from app.services.protenix_docking import ProtenixDockingAdapter

    PRO_UP_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "schema": "agrodock-pro-upgraded-eval-v1",
        "physical_base": "pose_fast_v3",
        "protenix_mode": "run_missing_protenix" if run_missing_protenix else "reuse_protenix_cache_only",
        "datasets": {},
    }
    all_walls: List[float] = []

    for ds in ("pb_unseen160", "agrobench_pose"):
        _, systems, _ = _load_systems(ds, limit=0)
        ds_eval_root = EVAL_ROOT / ds
        bz_root = ds_eval_root / "phases/boltz2_clean"
        dd_res_dir = ds_eval_root / "phases/diffdock_clean/results"
        ptx_v2_dir = ds_eval_root / "phases/protenix_v2"
        ro_pb_pre_root = ds_eval_root / "phases/eval_pb_pre"

        ds_out = PRO_UP_OUT_ROOT / ds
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
            for sr in (json.loads(std_rows_p.read_text(encoding="utf-8")).get("rows") or []):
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

        # Pass 1: Load Fast-v3 native states, Boltz-2/DiffDock caches, and Protenix trigger status
        for item in systems:
            cid = item["case_id"]
            fast_p = FAST_V3_ROOT / ds / "per_case" / f"{cid}.json"
            if not fast_p.is_file():
                raise FileNotFoundError(f"Missing Fast-v3 result for {ds}/{cid}: {fast_p}")
            fast_case = json.loads(fast_p.read_text(encoding="utf-8"))
            clean_rec = Path(item["clean_receptor"])
            start_sdf = Path(item["start_sdf"])

            _seed_isolated_pb_cache(ro_pb_pre_root, iso_pb_pre_root, cid, ("bz", "cf"))
            st = _build_fast_v2_state(item, fast_case, clean_rec, iso_pb_pre_root)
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
            nat_pb_valid, _ = _eval_pb_cached_detail(clean_rec, st["cur_sdf"], start_sdf, iso_pb_pre_root / cid / "fast_v2")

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
            ptx_rec_tup = _load_protenix_record([ptx_v2_dir, ptx_extra_dir], cid)
            if ptx_needed:
                ch, n_res, seq = _pick_proximal_protein_chain(clean_rec, bz_sdf)
                if n_res <= 800 and seq and st["declared"]:
                    ptx_eligible[cid] = (ch, seq, clean_rec, st["declared"])
            ptx_outputs[cid] = ptx_rec_tup

        # Run missing newly triggered Protenix jobs in isolated ptx_extra_dir if enabled
        missing_ptx = {
            cid: val for cid, val in ptx_eligible.items()
            if not ptx_outputs[cid][5]
        }
        if run_missing_protenix and missing_ptx:
            print(f"[Pro-Upgraded {ds}] Running {len(missing_ptx)} missing Protenix systems...", flush=True)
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
                ptx_outputs[cid] = _load_protenix_record([ptx_v2_dir, ptx_extra_dir], cid)
                print(f"[Pro-Upgraded Protenix {idx_p:02d}/{len(missing_ptx)}] {cid} done", flush=True)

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
                    tag_suffix="pro_upgraded_quad",
                )
                prev_r = prev_map.get(cid) or {}
                fast_w = float(st.get("native_wall_s") or 0.0)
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
                    "fast_wall_s": round(fast_w, 2),
                    "diffdock_wall_s": round(dd_w, 2),
                    "boltz2_wall_s": round(bz_w, 2),
                    "protenix_wall_s": round(ptx_w_used, 2),
                    "total_wall_s": round(fast_w + dd_w + bz_w + ptx_w_used, 2),
                }
                pc_cache.write_text(json.dumps(res_case, ensure_ascii=False, indent=2), encoding="utf-8")

            arb_records[cid] = res_case
            pb_jobs.append((cid, res_case["eval_rec_path"], str(res_case.get("sdf") or ""), str(item["start_sdf"]), str(pb_out_root / cid)))
            if idx % 40 == 0 or idx == len(systems):
                print(f"[Pro-Upgraded {ds}] arbitrated {idx}/{len(systems)}", flush=True)

        pb_res: Dict[str, Tuple[bool, List[str]]] = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for cid, pv, fl in ex.map(_eval_pb_worker, pb_jobs):
                pb_res[cid] = (pv, fl)

        rows: List[Dict[str, Any]] = []
        ds_walls: List[float] = []
        up_hits: List[bool] = []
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
            pv, fl = pb_res.get(cid, (False, ["not_evaluated"]))
            hit = bool(rmsd is not None and rmsd < 2.0 and pv)
            w = float(rc["total_wall_s"])
            ds_walls.append(w)
            all_walls.append(w)
            up_hits.append(hit)
            pbs.append(pv)
            if rmsd is not None:
                rmsds.append(rmsd)

            prev_r = prev_map.get(cid) or {}
            fast_hits.append(fast_hit_map.get(cid, False))
            if cid in std_hit_map:
                std_hits.append(std_hit_map[cid])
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
                "ptx_needed": rc["ptx_needed"],
                "ptx_cache_hit": rc["ptx_cache_hit"],
                "fast_wall_s": rc["fast_wall_s"],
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
        n_hit = sum(up_hits)
        n_pb = sum(pbs)
        summary["datasets"][ds] = {
            "n_total": n,
            "n_evaluated": n,
            "top1_hit_n": n_hit,
            "top1_hit_pct": round(100.0 * n_hit / max(1, n), 1),
            "top1_hit_ci95_pct": _bootstrap_ci(up_hits),
            "pb_valid_n": n_pb,
            "pb_valid_pct": round(100.0 * n_pb / max(1, n), 1),
            "median_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
            "pose_median_wall_s": round(float(statistics.median(ds_walls)), 2) if ds_walls else None,
            "pose_mean_wall_s": round(float(statistics.mean(ds_walls)), 2) if ds_walls else None,
            "ptx_triggered_n": n_ptx_trig,
            "ptx_cache_hit_n": n_ptx_cache_hit,
            "ptx_cache_miss_n": n_ptx_trig - n_ptx_cache_hit,
            "mcnemar_up_pro_vs_frozen_pro": _exact_mcnemar(up_hits, old_pro_hits) if len(old_pro_hits) == n else None,
            "mcnemar_up_pro_vs_standard": _exact_mcnemar(up_hits, std_hits) if len(std_hits) == n else None,
            "mcnemar_up_pro_vs_fast": _exact_mcnemar(up_hits, fast_hits) if len(fast_hits) == n else None,
            "mcnemar_up_pro_vs_boltz2": _exact_mcnemar(up_hits, bz_hits) if len(bz_hits) == n else None,
            "mcnemar_up_pro_vs_st_gnina": _exact_mcnemar(up_hits, gnina_hits) if len(gnina_hits) == n else None,
        }
        (ds_out / f"{ds}_pro_upgraded_rows.json").write_text(
            json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary["overall_pose_median_wall_s"] = round(float(statistics.median(all_walls)), 2) if all_walls else None
    summary["overall_pose_mean_wall_s"] = round(float(statistics.mean(all_walls)), 2) if all_walls else None
    summary["overall_n_evaluated"] = len(all_walls)
    out_sum = PRO_UP_OUT_ROOT / "pro_upgraded_summary.json"
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Pro-Upgraded Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Isolated AgroDock-Pro tier evaluation (Fast-v3 base + Ch0-Ch7 arbitration)"
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate cached inputs and exit without running inference")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index for missing Protenix runs")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--reuse-protenix-cache-only",
        action="store_true",
        help="Reuse existing phases/protenix_v2 caches only (default)",
    )
    grp.add_argument(
        "--run-missing-protenix",
        action="store_true",
        help="Run missing Protenix jobs into pro_upgraded/{ds}/protenix_extra/",
    )
    args = ap.parse_args()
    if args.dry_run:
        rep = dry_run_preflight()
        return 0 if rep.get("all_required_inputs_ready") else 1
    run_pro_upgraded_eval(gpu=args.gpu, run_missing_protenix=bool(args.run_missing_protenix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
