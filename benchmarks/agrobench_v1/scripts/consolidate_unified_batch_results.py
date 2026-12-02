#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Consolidate unified AgroDock batch evaluation outputs into eval_summary.json."""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from benchmarks.agrobench_v1.scripts.eval_blind_pose_suite import (  # noqa: E402
    _atomic_write_json,
    _summarize_slice,
    _verify_freeze_manifest,
)

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
EVAL_ROOT = AGRO_V1 / "final_eval_outputs"
V3_ROOT = EVAL_ROOT / "ablation_tiers/pro_full_mech_v3"
STD_ROOT = EVAL_ROOT / "ablation_tiers/standard_dual"
FAST_ROOT = EVAL_ROOT / "ablation_tiers/fast_and_mut_timing/pose_fast_v3"
ARCHIVE_DIR = EVAL_ROOT / "_archive_prev_batch"

UNIFIED_BATCH_ID = "agrodock-unified-final-batch-2026-11-25"


def _backup_existing_snapshots() -> None:
    targets = [
        "pb_unseen160/pb_unseen160_rows.json",
        "pb_unseen160/pb_unseen160_summary.json",
        "agrobench_pose/agrobench_pose_rows.json",
        "agrobench_pose/agrobench_pose_summary.json",
        "ablation_tiers/ablation_tiers_summary.json",
        "eval_summary.json",
        "final_evaluation_report_cn.md",
    ]
    for rel in targets:
        src = EVAL_ROOT / rel
        dst = ARCHIVE_DIR / rel
        if src.is_file() and not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def consolidate_dataset(ds: str) -> Dict[str, Any]:
    ds_dir = EVAL_ROOT / ds
    orig_rows = json.loads((ds_dir / f"{ds}_rows.json").read_text(encoding="utf-8"))["rows"]
    orig_sum = json.loads((ds_dir / f"{ds}_summary.json").read_text(encoding="utf-8"))

    v3_rows = {
        str(r["case_id"]): r
        for r in json.loads((V3_ROOT / ds / f"{ds}_pro_full_v3_rows.json").read_text(encoding="utf-8"))["rows"]
    }
    std_rows = {
        str(r["case_id"]): r
        for r in json.loads((STD_ROOT / ds / f"{ds}_standard_dual_rows.json").read_text(encoding="utf-8"))["rows"]
    }
    fast_rows = {
        str(r["case_id"]): r
        for r in json.loads((FAST_ROOT / ds / f"{ds}_fast_per_case.json").read_text(encoding="utf-8"))
    }

    updated_rows: List[Dict[str, Any]] = []
    for row in orig_rows:
        cid = str(row["case_id"])
        vr = v3_rows[cid]
        sr = std_rows[cid]
        fr = fast_rows[cid]

        pc_p = V3_ROOT / ds / "per_case" / f"{cid}.json"
        pc = json.loads(pc_p.read_text(encoding="utf-8")) if pc_p.is_file() else {}

        new_r = dict(row)
        # 1. Primary AgroDock full-stack results
        new_r["source"] = vr.get("source")
        new_r["reason"] = vr.get("reason")
        if pc:
            new_r["admitted"] = bool(pc.get("admitted"))
            new_r["evidence_tier"] = pc.get("evidence_tier")
            new_r["consensus_engines"] = pc.get("consensus_engines")
            new_r["protenix_evaluated"] = bool(pc.get("ptx_needed"))
            new_r["protenix_used"] = str(vr.get("source") or "").startswith("ch6") or (
                str(vr.get("receptor_mode") or "") == "protenix_holo"
            )
        new_r["native_wall_s"] = vr.get("native_wall_s", row.get("native_wall_s"))
        new_r["boltz2_wall_s"] = vr.get("boltz2_wall_s", row.get("boltz2_wall_s"))
        new_r["protenix_wall_s"] = vr.get("protenix_wall_s") if vr.get("protenix_wall_s") else None
        new_r["agrodock_rmsd"] = vr.get("rmsd")
        new_r["agrodock_pb"] = bool(vr.get("pb_valid"))
        new_r["agrodock_pb_failed_rules"] = list(vr.get("pb_failed_rules") or [])
        new_r["agrodock_hit"] = bool(vr.get("hit"))

        # 2. Matched ablation and tier outputs
        new_r["phys_upgraded_rmsd"] = vr.get("phys_rmsd")
        new_r["phys_upgraded_pb"] = bool(vr.get("phys_pb_valid"))
        new_r["phys_upgraded_hit"] = bool(vr.get("phys_hit"))

        new_r["fast_tier_rmsd"] = fr.get("rmsd")
        new_r["fast_tier_pb"] = bool(fr.get("pb_valid"))
        new_r["fast_tier_hit"] = bool(fr.get("hit"))

        new_r["standard_dual_rmsd"] = sr.get("rmsd")
        new_r["standard_dual_pb"] = bool(sr.get("pb_valid"))
        new_r["standard_dual_hit"] = bool(sr.get("hit"))

        updated_rows.append(new_r)

    main_methods = [
        ("autodock_vina", "AutoDock Vina v1.2.5"),
        ("st_gnina", "Standalone GNINA v1.3.2"),
        ("diffdock", "DiffDock-L"),
        ("interformer", "InterFormer"),
        ("boltz2", "Boltz-2"),
        ("protenix", "Protenix (Difficult Subset)"),
        ("agrodock", "AgroDock"),
    ]
    ablation_methods = [
        ("native_raw", "Single-Engine Native Base"),
        ("native_rule_d", "Base + Rule D"),
        ("phys_upgraded", "+ Multi-Box Conservative Base"),
        ("fast_tier", "AgroDock-Fast"),
        ("naive_gnina", "Naive GNINA-CNN Rescore"),
        ("naive_cascade", "Naive Cofold Cascade"),
        ("standard_dual", "AgroDock-Standard"),
        ("studio_tri", "Tri-Paradigm (-Protenix, Legacy Base)"),
        ("agrodock", "AgroDock-Pro"),
    ]

    slices: Dict[str, Any] = {
        "all": _summarize_slice(updated_rows, f"{ds} Full Blind Set (n={len(updated_rows)})", main_methods),
    }
    if ds == "pb_unseen160":
        slices["seq_lt_30"] = _summarize_slice([r for r in updated_rows if r.get("is_seq_unseen_30pct")], "Sequence Identity < 30%", main_methods)
        slices["seq_lt_40"] = _summarize_slice([r for r in updated_rows if r.get("is_seq_unseen_40pct")], "Sequence Identity < 40%", main_methods)
        slices["single_chain"] = _summarize_slice([r for r in updated_rows if r.get("chain_bucket") == "single"], "Single-Chain", main_methods)
        slices["multi_chain"] = _summarize_slice([r for r in updated_rows if r.get("chain_bucket") == "multi"], "Multi-Chain", main_methods)
        slices["cofactor"] = _summarize_slice([r for r in updated_rows if r.get("raw_cofactor_family") == "cof"], "Cofactor-Bearing", main_methods)
        slices["no_cofactor"] = _summarize_slice([r for r in updated_rows if r.get("raw_cofactor_family") == "nocof"], "No Cofactor", main_methods)
        slices["rigid_le4"] = _summarize_slice([r for r in updated_rows if r.get("rot_bucket") == "rigid(<=4)"], "Rigid (<=4 rot)", main_methods)
        slices["med_5_9"] = _summarize_slice([r for r in updated_rows if r.get("rot_bucket") == "med(5-9)"], "Medium (5-9 rot)", main_methods)
        slices["flex_ge10"] = _summarize_slice([r for r in updated_rows if r.get("rot_bucket") == "flex(>=10)"], "Flexible (>=10 rot)", main_methods)
    else:
        for dom in ("herbicide", "fungicide", "insecticide", "phytohormone", "forestry_detox"):
            slices[f"domain_{dom}"] = _summarize_slice([r for r in updated_rows if r.get("domain") == dom], f"Domain: {dom}", main_methods)
        for ch in ("metal_heme", "cofactor_ternary", "conserved_water_bridge", "apo_holo_induced_fit", "membrane_channel"):
            slices[f"challenge_{ch}"] = _summarize_slice(
                [r for r in updated_rows if ch in (r.get("challenges") or [])],
                f"Challenge: {ch}",
                main_methods,
            )
        slices["holo_only"] = _summarize_slice([r for r in updated_rows if not r.get("is_apo")], "Holo Crystal", main_methods)
        slices["apo_only"] = _summarize_slice([r for r in updated_rows if r.get("is_apo")], "Apo-Holo Induced Fit", main_methods)

    pb_rules_summary: Dict[str, Dict[str, int]] = {}
    for mk, _ in main_methods:
        ctr: Counter = Counter()
        for r in updated_rows:
            for rule in (r.get(f"{mk}_pb_failed_rules") or []):
                ctr[str(rule)] += 1
        pb_rules_summary[mk] = dict(ctr.most_common(12))

    new_summary = {
        "schema": orig_sum.get("schema") or f"final-eval-{ds}-v1",
        "batch_id": UNIFIED_BATCH_ID,
        "dataset": ds,
        "manifest_sha256": orig_sum.get("manifest_sha256"),
        "n_evaluated": len(updated_rows),
        "wall_s": orig_sum.get("wall_s"),
        "main_slices": slices,
        "ablation_and_tiers_isolated": {
            "all": _summarize_slice(updated_rows, f"{ds} Internal Ablation & Tiers", ablation_methods),
        },
        "source_breakdown": dict(Counter(str(r.get("source") or "unknown") for r in updated_rows)),
        "pb_failed_rules_breakdown": pb_rules_summary,
    }

    _atomic_write_json(ds_dir / f"{ds}_rows.json", {"batch_id": UNIFIED_BATCH_ID, "rows": updated_rows})
    _atomic_write_json(ds_dir / f"{ds}_summary.json", new_summary)
    ag_m = slices["all"]["methods"]["agrodock"]
    return {
        "dataset": ds,
        "n_evaluated": len(updated_rows),
        "agrodock_hit_n": ag_m["top1_hit_n"],
        "agrodock_hit_pct": ag_m["top1_hit_pct"],
        "agrodock_pb_valid_pct": ag_m["pb_valid_pct"],
        "agrodock_median_rmsd": ag_m["median_rmsd"],
    }


def main() -> int:
    _verify_freeze_manifest()
    _backup_existing_snapshots()
    res = {ds: consolidate_dataset(ds) for ds in ("pb_unseen160", "agrobench_pose")}
    print(json.dumps({"batch_id": UNIFIED_BATCH_ID, "consolidated": res}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
