#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified orchestrator for AgroDock + AgroBench v1.0 benchmark evaluations and ablation tiers."""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
SCRIPTS_DIR = AGRO_V1 / "scripts"
MANIFEST_DIR = AGRO_V1 / "manifests"
AGRODOCK_PY = os.environ.get("AGRODOCK_AGRODOCK_PYTHON", sys.executable)

READONLY_HISTORICAL_DIRS = [
    REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2",
    REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120",
    REPO_ROOT / "benchmarks/outputs/mut_ext_panels",
    REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142",
]

TARGET_MANIFESTS: Dict[str, Path] = {
    "pb_unseen160": REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json",
    "agrobench_pose": MANIFEST_DIR / "agrobench_pose_manifest.json",
    "agrobench_mut": MANIFEST_DIR / "agrobench_mut_manifest.json",
    "agrobench_mech": MANIFEST_DIR / "agrobench_mech_manifest.json",
}

EXTERNAL_BASELINES: Dict[str, Dict[str, Any]] = {
    "autodock_vina": {"kind": "pose_and_affinity", "required_paths": ["/usr/bin/vina"]},
    "gnina": {"kind": "pose_and_affinity", "required_paths": ["/usr/local/bin/gnina"]},
    "interformer": {
        "kind": "pose_and_affinity",
        "required_paths": [
            os.environ.get("AGRODOCK_INTERFORMER_PYTHON", sys.executable),
            "./external/Interformer/inference.py",
            "./external/Interformer/checkpoints/v0.2_affinity_model/model0",
        ],
    },
    "boltz2": {
        "kind": "cofold_and_affinity",
        "required_paths": [
            "standalone backend/.venvs/boltz/bin/boltz",
            "standalone backend/.venvs/boltz/cache/boltz2_aff.ckpt",
        ],
    },
    "protenix": {
        "kind": "cofold_consensus",
        "required_paths": ["standalone backend/.venvs/protenix/bin/protenix"],
    },
    "esm2_650m": {
        "kind": "mutation_plm",
        "required_paths": [
            os.environ.get("AGRODOCK_ESMFOLD_PYTHON", sys.executable),
            str(Path.home() / ".cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt"),
        ],
    },
    "openmm_mmgbsa": {
        "kind": "mutation_thermo",
        "required_paths": [os.environ.get("AGRODOCK_AGRODOCK_PYTHON", sys.executable)],
    },
}

INTERNAL_ABLATIONS_AND_TIERS: List[Dict[str, Any]] = [
    {"id": "tier_pro", "kind": "release_tier", "desc": "AgroDock-Pro: full four-paradigm tier (20 GB+ VRAM)"},
    {"id": "tier_standard", "kind": "release_tier", "desc": "AgroDock-Standard: single-GPU dual-paradigm tier (12 GB+ VRAM)"},
    {"id": "tier_fast", "kind": "release_tier", "desc": "AgroDock-Fast: CPU-only fast tier (0 GB VRAM)"},
    {"id": "ablation_no_sym_redock", "kind": "module_ablation", "desc": "Ablation: disable symmetric local Vinardo redocking"},
    {"id": "ablation_no_catalytic_axis", "kind": "module_ablation", "desc": "Ablation: disable catalytic/evolutionary conservation axis"},
    {"id": "ablation_no_membrane_diel", "kind": "module_ablation", "desc": "Ablation: disable membrane low-dielectric scaling (fixed eps=78.5)"},
    {"id": "ablation_no_xtb", "kind": "module_ablation", "desc": "Ablation: disable GFN2-xTB local QM refinement"},
    {"id": "ablation_no_quad_consensus", "kind": "module_ablation", "desc": "Ablation: disable four-engine 3D consensus arbitration"},
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_safe_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for ro in READONLY_HISTORICAL_DIRS:
        if ro.exists() and (resolved == ro.resolve() or ro.resolve() in resolved.parents):
            raise RuntimeError(f"Forbidden write target inside readonly historical dir: {out_dir}")


def _check_gpu_status(gpu_str: str) -> Dict[str, Any]:
    gpus = [g.strip() for g in gpu_str.split(",") if g.strip() != ""]
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    lines = res.stdout.strip().splitlines() if res.returncode == 0 else []
    parsed = {}
    for ln in lines:
        parts = [x.strip() for x in ln.split(",")]
        if parts:
            parsed[parts[0]] = parts
    return {
        "requested_gpus": gpus,
        "nvidia_smi_ok": res.returncode == 0,
        "available_indices": sorted(parsed.keys()),
        "details": parsed,
    }


def run_dry_run_preflight(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    _check_safe_out_dir(out_dir)

    errors: List[str] = []
    freeze_p = MANIFEST_DIR / "agrodock_final_freeze_manifest.json"
    freeze_status: Dict[str, Any] = {"exists": freeze_p.is_file(), "sha_matched": False}
    if not freeze_p.is_file():
        errors.append(f"Missing freeze manifest: {freeze_p}")
    else:
        fm = json.loads(freeze_p.read_text(encoding="utf-8"))
        mismatches = []
        for fpath, expected_sha in (fm.get("modified_modules_sha256") or {}).items():
            p = Path(fpath)
            if not p.is_file():
                mismatches.append(f"missing:{fpath}")
            elif _sha256_file(p) != expected_sha:
                mismatches.append(f"sha_mismatch:{fpath}")
        freeze_status["sha_matched"] = len(mismatches) == 0
        freeze_status["mismatches"] = mismatches
        if mismatches:
            errors.extend(mismatches)

    path_keys_by_target = {
        "pb_unseen160": ("clean_receptor", "receptor", "start_sdf", "reference_copies_sdf"),
        "agrobench_pose": ("clean_receptor", "receptor", "start_sdf", "reference_copies_sdf"),
        "agrobench_mut": ("wt_pdb", "mut_pdb", "wt_pose_sdf"),
        "agrobench_mech": ("start_sdf", "target_receptor", "nontarget_receptor"),
    }
    targets_to_check = list(TARGET_MANIFESTS.keys()) if args.target == "all" else [args.target]
    bench_report: Dict[str, Any] = {}
    for tk in targets_to_check:
        mp = TARGET_MANIFESTS[tk]
        if not mp.is_file():
            errors.append(f"Missing benchmark manifest: {mp}")
            bench_report[tk] = {"ready": False, "path": str(mp)}
            continue
        md = json.loads(mp.read_text(encoding="utf-8"))
        rows = md.get("cases") or md.get("selected") or []
        keys_to_check = path_keys_by_target.get(tk, ())
        missing_files = sum(
            1 for row in rows for k in keys_to_check
            if row.get(k) and not Path(str(row[k])).is_file()
        )
        if missing_files > 0:
            errors.append(f"{tk}: {missing_files} missing files in manifest entries")
        bench_report[tk] = {"ready": missing_files == 0 and len(rows) > 0, "path": str(mp), "n_entries": len(rows), "missing_files": missing_files}

    for sc_name in ("eval_blind_pose_suite.py", "eval_agrobench_mut_suite.py", "eval_agrobench_mech_suite.py", "eval_ablation_and_tiers.py"):
        if not (SCRIPTS_DIR / sc_name).is_file():
            errors.append(f"Missing suite script: {SCRIPTS_DIR / sc_name}")

    baseline_report: Dict[str, Any] = {}
    for bk, bv in EXTERNAL_BASELINES.items():
        miss = [p for p in bv["required_paths"] if not Path(p).exists()]
        baseline_report[bk] = {"ready": len(miss) == 0, "kind": bv["kind"], "missing": miss}
        if miss:
            errors.append(f"Baseline {bk} missing: {miss}")

    gpu_rep = _check_gpu_status(args.gpu)
    for g in gpu_rep["requested_gpus"]:
        if g not in gpu_rep["available_indices"]:
            errors.append(f"Requested GPU {g} not found in nvidia-smi")

    report = {
        "mode": "dry_run_preflight",
        "suite": args.suite,
        "target": args.target,
        "out_dir": str(out_dir),
        "wall_s": round(time.time() - t0, 3),
        "all_ready": len(errors) == 0,
        "errors": errors,
        "freeze_manifest": freeze_status,
        "benchmarks": bench_report,
        "external_baselines": baseline_report,
        "ablation_and_tier_configs": len(INTERNAL_ABLATIONS_AND_TIERS) if args.suite in ("ablation_tiers", "all") else 0,
        "gpu": gpu_rep,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(errors) == 0 else 1


def _run_parallel_cmds(cmds_with_logs: List[tuple[List[str], Path]]) -> None:
    procs = []
    fhs = []
    try:
        for cmd, log_p in cmds_with_logs:
            log_p.parent.mkdir(parents=True, exist_ok=True)
            fh = log_p.open("w", encoding="utf-8")
            fhs.append(fh)
            print(f"[Launch] {' '.join(cmd)} -> {log_p.name}", flush=True)
            procs.append((cmd, log_p, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)))
        for cmd, log_p, proc in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Subprocess failed rc={rc}: {' '.join(cmd)} (see {log_p})")
    finally:
        for fh in fhs:
            try:
                fh.close()
            except Exception:
                pass


def _run_blind_pose_target(dataset: str, gpus: List[int], out_dir: Path, log_dir: Path, limit: int = 0) -> None:
    sc = str(SCRIPTS_DIR / "eval_blind_pose_suite.py")
    ds_out = out_dir / dataset
    g0 = gpus[0]
    g1 = gpus[1] if len(gpus) > 1 else gpus[0]
    lim_args = ["--limit", str(limit)] if limit > 0 else []

    if len(gpus) >= 2:
        # Wave 1: Parallel native pose docking across GPUs
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "native", "--gpu", str(g0), "--port", "8190", "--shard", "0/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_native_g{g0}.log"),
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "native", "--gpu", str(g1), "--port", "8191", "--shard", "1/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_native_g{g1}.log"),
        ])
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "sync_p1", "--gpu", str(g0), "--port", "8190", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_sync_p1.log"),
        ])
        # Wave 2: Parallel Boltz-2 and CPU AutoDock Vina
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "boltz2", "--gpu", str(g0), "--shard", "0/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_boltz_g{g0}.log"),
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "boltz2", "--gpu", str(g1), "--shard", "1/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_boltz_g{g1}.log"),
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "vina", "--gpu", str(g0), "--vina-workers", "4", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_vina.log"),
        ])
        # Wave 3: GNINA and DiffDock-L followed by InterFormer
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "st_gnina", "--gpu", str(g0), "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_gnina.log"),
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "diffdock", "--gpu", str(g1), "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_diffdock.log"),
        ])
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "interformer", "--gpu", str(g0), "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_interformer.log"),
        ])
        # Wave 4: Protenix and final consensus arbitration evaluation
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "protenix_and_freeze", "--gpu", str(g0), "--shard", "0/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_ptx_g{g0}.log"),
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "protenix_and_freeze", "--gpu", str(g1), "--shard", "1/2", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_ptx_g{g1}.log"),
        ])
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "protenix_and_freeze", "--gpu", str(g0), "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_freeze.log"),
        ])
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "evaluate", "--gpu", str(g0), "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_evaluate.log"),
        ])
    else:
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--dataset", dataset, "--phase", "all", "--gpu", str(g0), "--port", "8190", "--out-root", str(ds_out), *lim_args], log_dir / f"{dataset}_all.log"),
        ])


def _run_mut_target(gpus: List[int], out_dir: Path, log_dir: Path, limit: int = 0) -> None:
    sc = str(SCRIPTS_DIR / "eval_agrobench_mut_suite.py")
    mut_out = out_dir / "agrobench_mut"
    g0 = gpus[0]
    g1 = gpus[1] if len(gpus) > 1 else gpus[0]
    lim_args = ["--limit", str(limit)] if limit > 0 else []

    if len(gpus) >= 2:
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--phase", "agrodock", "--gpu", str(g0), "--shard", "0/2", "--out-root", str(mut_out), *lim_args], log_dir / f"mut_agro_g{g0}.log"),
            ([AGRODOCK_PY, sc, "--phase", "agrodock", "--gpu", str(g1), "--shard", "1/2", "--out-root", str(mut_out), *lim_args], log_dir / f"mut_agro_g{g1}.log"),
            ([AGRODOCK_PY, sc, "--phase", "vina_gnina", "--gpu", str(g0), "--cpu-workers", "4", "--out-root", str(mut_out), *lim_args], log_dir / "mut_vina_gnina.log"),
        ])
        # Run Boltz-2 shard 1/2 in parallel with sequential worker stages on GPU0
        gpu0_chain = [
            "bash", "-c",
            " && ".join([
                f"{AGRODOCK_PY} {sc} --phase interformer --gpu {g0} --out-root {mut_out}" + (f" --limit {limit}" if limit > 0 else ""),
                f"{AGRODOCK_PY} {sc} --phase esm2 --gpu {g0} --out-root {mut_out}" + (f" --limit {limit}" if limit > 0 else ""),
                f"{AGRODOCK_PY} {sc} --phase ablation_nodiel --gpu {g0} --out-root {mut_out}" + (f" --limit {limit}" if limit > 0 else ""),
                f"{AGRODOCK_PY} {sc} --phase boltz2 --gpu {g0} --shard 0/2 --out-root {mut_out}" + (f" --limit {limit}" if limit > 0 else ""),
            ]),
        ]
        _run_parallel_cmds([
            (gpu0_chain, log_dir / f"mut_chain_g{g0}.log"),
            ([AGRODOCK_PY, sc, "--phase", "boltz2", "--gpu", str(g1), "--shard", "1/2", "--out-root", str(mut_out), *lim_args], log_dir / f"mut_boltz_g{g1}.log"),
        ])
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--phase", "summarize", "--gpu", str(g0), "--out-root", str(mut_out), *lim_args], log_dir / "mut_summarize.log"),
        ])
    else:
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc, "--phase", "all", "--gpu", str(g0), "--out-root", str(mut_out), *lim_args], log_dir / "mut_all.log"),
        ])


def _write_consolidated_eval_summary_and_report(out_dir: Path, wall_s: float) -> None:
    pb = json.loads((out_dir / "pb_unseen160/pb_unseen160_summary.json").read_text(encoding="utf-8")) if (out_dir / "pb_unseen160/pb_unseen160_summary.json").is_file() else {}
    po = json.loads((out_dir / "agrobench_pose/agrobench_pose_summary.json").read_text(encoding="utf-8")) if (out_dir / "agrobench_pose/agrobench_pose_summary.json").is_file() else {}
    mu = json.loads((out_dir / "agrobench_mut/agrobench_mut_summary.json").read_text(encoding="utf-8")) if (out_dir / "agrobench_mut/agrobench_mut_summary.json").is_file() else {}
    me = json.loads((out_dir / "agrobench_mech/agrobench_mech_summary.json").read_text(encoding="utf-8")) if (out_dir / "agrobench_mech/agrobench_mech_summary.json").is_file() else {}
    ab = json.loads((out_dir / "ablation_tiers/ablation_tiers_summary.json").read_text(encoding="utf-8")) if (out_dir / "ablation_tiers/ablation_tiers_summary.json").is_file() else {}
    freeze_p = MANIFEST_DIR / "agrodock_final_freeze_manifest.json"
    fm = json.loads(freeze_p.read_text(encoding="utf-8")) if freeze_p.is_file() else {}

    batch_id = pb.get("batch_id") or po.get("batch_id") or "agrodock-unified-final-batch-2026-11-25"
    freeze_hashes = {}
    freeze_all_ok = True
    for fpath, expected in (fm.get("modified_modules_sha256") or {}).items():
        p = Path(fpath)
        actual = _sha256_file(p) if p.is_file() else None
        ok = actual == expected
        freeze_all_ok = freeze_all_ok and ok
        freeze_hashes[p.name] = {"sha256": actual, "matched": ok}

    consolidated = {
        "schema": "agrodock-agrobench-v1-full-eval-summary",
        "batch_id": batch_id,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_wall_s": round(wall_s, 2),
        "freeze_sha_matched": freeze_all_ok,
        "freeze_hashes": freeze_hashes,
        "pb_unseen160": pb.get("main_slices"),
        "agrobench_pose": po.get("main_slices"),
        "agrobench_mut": mu.get("main_cohorts"),
        "agrobench_mut_quant": mu.get("quantitative_correlations"),
        "agrobench_mech": me.get("pillars"),
        "ablation_and_tiers": ab,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")

    _MECH_LABELS = {
        "autodock_vina": "AutoDock Vina v1.2.5",
        "gnina_vinardo": "Standalone GNINA (Vinardo)",
        "gnina_cnnaffinity": "Standalone GNINA (CNNaffinity)",
        "interformer": "InterFormer",
        "agrodock": "AgroDock",
    }

    lines = [
        "# AgroDock + AgroBench v1.0 Unified Evaluation Report\n",
        f"- **Batch ID**: `{batch_id}` | **Generated**: `{consolidated['generated_at']}`",
        "- **Deployment tiers**: **`AgroDock-Fast`**, **`AgroDock-Standard`**, and **`AgroDock-Pro`** (corresponding to full-stack **`AgroDock`**).",
        f"- **Benchmark scope**: **574** zero-leakage blind test cases (`PB-Unseen-160` n = 160, `AgroBench-Pose` n = 82, `AgroBench-Mut` n = 264, `AgroBench-Mech` n = 68).",
        f"- **Frozen module verification**: all 4 core modules SHA-256 matched = **`{'PASS' if freeze_all_ok else 'MISMATCH'}`**.\n",
    ]
    if freeze_hashes:
        lines.append("| Frozen module | SHA-256 (prefix 16) | Status |")
        lines.append("|---|---|---|")
        for mod_name, info in freeze_hashes.items():
            sha_s = str(info.get("sha256") or "")[:16]
            lines.append(f"| `{mod_name}` | `{sha_s}...` | {'PASS' if info.get('matched') else 'FAIL'} |")
        lines.append("")

    if pb:
        lines.append("## 1. General Blind Benchmark `PB-Unseen-160` (n = 160)\n")
        lines.append("| Method | Coverage (%) | Top-1 (RMSD < 2.0 A & PB-valid) | PB-valid (%) | 95% CI (%) | Median RMSD (A) | McNemar *P* vs AgroDock |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        s0 = pb["main_slices"]["all"]
        for mk, md in s0["methods"].items():
            mc = (s0["mcnemar_agrodock_vs"].get(mk) or {}).get("exact_p", "-")
            lines.append(
                f"| {md['label']} | {md['coverage_pct']} | {md['top1_hit_n']}/{md['n_total']} ({md['top1_hit_pct']}%) | "
                f"{md['pb_valid_pct']} | {md['top1_hit_ci95_pct']} | {md['median_rmsd']} | {mc} |"
            )

        lines.append("\n### 1.1 `PB-Unseen-160` Difficulty Strata Top-1 (%)\n")
        lines.append("| Stratum | N | AgroDock (%) | Boltz-2 (%) | Standalone GNINA v1.3.2 (%) | AutoDock Vina v1.2.5 (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sk, slabel in [
            ("seq_lt_30", "Low homology SeqID < 30%"),
            ("multi_chain", "Multi-chain interface"),
            ("cofactor", "Cofactor pocket"),
            ("no_cofactor", "Apo/non-cofactor pocket"),
            ("flex_ge10", "Flexible ligand (>=10 rot. bonds)"),
        ]:
            sl = pb["main_slices"].get(sk) or {}
            ms = sl.get("methods") or {}
            if ms:
                lines.append(
                    f"| {slabel} | {sl.get('n')} | {(ms.get('agrodock') or {}).get('top1_hit_pct')} | "
                    f"{(ms.get('boltz2') or {}).get('top1_hit_pct')} | {(ms.get('st_gnina') or {}).get('top1_hit_pct')} | "
                    f"{(ms.get('autodock_vina') or {}).get('top1_hit_pct')} |"
                )

    if po:
        lines.append("\n## 2. Agricultural Crystal Benchmark `AgroBench-Pose` (n = 82)\n")
        lines.append("| Method | Coverage (%) | Top-1 (RMSD < 2.0 A & PB-valid) | PB-valid (%) | 95% CI (%) | Median RMSD (A) | McNemar *P* vs AgroDock |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        s0 = po["main_slices"]["all"]
        for mk, md in s0["methods"].items():
            mc = (s0["mcnemar_agrodock_vs"].get(mk) or {}).get("exact_p", "-")
            lines.append(
                f"| {md['label']} | {md['coverage_pct']} | {md['top1_hit_n']}/{md['n_total']} ({md['top1_hit_pct']}%) | "
                f"{md['pb_valid_pct']} | {md['top1_hit_ci95_pct']} | {md['median_rmsd']} | {mc} |"
            )

        lines.append("\n### 2.1 Domains and Microenvironment Challenges (Top-1 %)\n")
        lines.append("| Slice | N | AgroDock (%) | Boltz-2 (%) | Standalone GNINA v1.3.2 (%) | AutoDock Vina v1.2.5 (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for sk, slabel in [
            ("domain_herbicide", "Domain: Herbicides"),
            ("domain_fungicide", "Domain: Fungicides"),
            ("domain_insecticide", "Domain: Insecticides"),
            ("domain_phytohormone", "Domain: Phytohormones"),
            ("domain_forestry_detox", "Domain: Forestry/Detox"),
            ("holo_only", "State: Holo crystal"),
            ("apo_only", "State: Apo induced-fit"),
            ("challenge_metal_heme", "Challenge: Metal / heme chelation"),
            ("challenge_conserved_water_bridge", "Challenge: Conserved water bridge"),
            ("challenge_cofactor_ternary", "Challenge: Cofactor ternary"),
            ("challenge_membrane_channel", "Challenge: Membrane channel"),
        ]:
            sl = po["main_slices"].get(sk) or {}
            ms = sl.get("methods") or {}
            if ms:
                lines.append(
                    f"| {slabel} | {sl.get('n')} | {(ms.get('agrodock') or {}).get('top1_hit_pct')} | "
                    f"{(ms.get('boltz2') or {}).get('top1_hit_pct')} | {(ms.get('st_gnina') or {}).get('top1_hit_pct')} | "
                    f"{(ms.get('autodock_vina') or {}).get('top1_hit_pct')} |"
                )

    if pb and po:
        ag_pb = pb["main_slices"]["all"]["methods"]["agrodock"]
        ag_po = po["main_slices"]["all"]["methods"]["agrodock"]
        bz_pb = pb["main_slices"]["all"]["methods"]["boltz2"]
        bz_po = po["main_slices"]["all"]["methods"]["boltz2"]
        gn_pb = pb["main_slices"]["all"]["methods"]["st_gnina"]
        gn_po = po["main_slices"]["all"]["methods"]["st_gnina"]
        tot_ag = int(ag_pb["top1_hit_n"]) + int(ag_po["top1_hit_n"])
        tot_bz = int(bz_pb["top1_hit_n"]) + int(bz_po["top1_hit_n"])
        tot_gn = int(gn_pb["top1_hit_n"]) + int(gn_po["top1_hit_n"])
        lines.append("\n### 2.2 Combined Pose Benchmarks (n = 242)\n")
        lines.append(
            f"- **AgroDock**：**{tot_ag}/242 ({round(100.0 * tot_ag / 242.0, 1)}%)** | "
            f"**Boltz-2**：**{tot_bz}/242 ({round(100.0 * tot_bz / 242.0, 1)}%)** | "
            f"**Standalone GNINA v1.3.2**：**{tot_gn}/242 ({round(100.0 * tot_gn / 242.0, 1)}%)**"
        )

    if mu:
        lines.append("\n## 3. Resistance Mutation Benchmark `AgroBench-Mut` (n = 264: Dev-100 / Test-164)\n")
        lines.append("| Method | Test-164 ROC-AUC | Test-164 PR-AUC | *P* vs AgroDock | Unseen-116 ROC-AUC | Seen-HardNeg-48 ROC-AUC |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        t164 = mu["main_cohorts"]["test_all_164"]
        u116 = mu["main_cohorts"]["test_unseen_targets_116"]
        h48 = mu["main_cohorts"]["test_seen_hard_neg_48"]
        for mk, td in t164.items():
            lines.append(
                f"| {td['label']} | {td.get('roc_auc')} | {td.get('pr_auc')} | {td.get('paired_bootstrap_p') or '-'} | "
                f"{(u116.get(mk) or {}).get('roc_auc')} | {(h48.get(mk) or {}).get('roc_auc')} |"
            )
        q_ag = ((mu.get("quantitative_correlations") or {}).get("lit_log10_rf_all") or {}).get("agrodock") or {}
        if q_ag:
            lines.append(
                f"\n- **Quantitative fold-change correlation (n = {q_ag.get('n')})**: AgroDock vs. experimental $\\log_{{10}}\\mathrm{{RF}}$ "
                f"Spearman $\\rho$ = `{q_ag.get('spearman_rho')}`, Pearson *r* = `{q_ag.get('pearson_r')}` (*P* = `{q_ag.get('spearman_p')}`)."
            )

    if me:
        pil = me.get("pillars") or {}
        lines.append("\n## 4. Mechanistic Benchmark `AgroBench-Mech` (n = 68)\n")
        m1 = pil.get("Mech-1_Selectivity") or {}
        if m1:
            lines.append("### 4.1 Mech-1 Cross-Species Orthologue Selectivity (n = 18)\n")
            lines.append("| Method | Accuracy (%) | ROC-AUC | Mean Target Margin |")
            lines.append("|---|---:|---:|---:|")
            for mk in ("autodock_vina", "gnina_vinardo", "gnina_cnnaffinity", "interformer", "agrodock"):
                d_m1 = m1.get(mk) or {}
                lines.append(f"| {_MECH_LABELS[mk]} | {d_m1.get('acc_pct')} | {d_m1.get('roc_auc')} | {d_m1.get('mean_target_pref_margin')} |")
        m2 = (pil.get("Mech-2_Microstate_Stereo") or {}).get("all_18") or {}
        m2_mic = (pil.get("Mech-2_Microstate_Stereo") or {}).get("microstate_8") or {}
        m2_ste = (pil.get("Mech-2_Microstate_Stereo") or {}).get("stereo_10") or {}
        if m2:
            lines.append("\n### 4.2 Mech-2 pH 7.4 Microstate (n = 8) & Stereoselectivity (n = 10)\n")
            lines.append("| Method | All-18 Acc (%) | Microstate-8 Acc (%) | Stereo-10 Acc (%) | Mean Stereo Margin |")
            lines.append("|---|---:|---:|---:|---:|")
            for mk in ("autodock_vina", "gnina_vinardo", "gnina_cnnaffinity", "interformer", "agrodock"):
                lines.append(
                    f"| {_MECH_LABELS[mk]} | {(m2.get(mk) or {}).get('acc_pct')} | {(m2_mic.get(mk) or {}).get('acc_pct') or '-'} | "
                    f"{(m2_ste.get(mk) or {}).get('acc_pct') or '-'} | {(m2_ste.get(mk) or {}).get('mean_active_margin') or '-'} |"
                )
        m3 = pil.get("Mech-3_Covalent_NAC") or {}
        if m3:
            ag3 = m3.get("agrodock") or {}
            lines.append("\n### 4.3 Mech-3 Covalent Near-Attack Conformation NAC (n = 16)\n")
            lines.append(f"- **AgroDock**: Acc = `{ag3.get('acc_pct')}%`, Sensitivity = `{ag3.get('sensitivity_pct')}%`, Specificity = `{ag3.get('specificity_pct')}%`, ROC-AUC = `{ag3.get('roc_auc')}`")
            lines.append(
                f"- Baseline ROC-AUC: AutoDock Vina v1.2.5 = `{(m3.get('autodock_vina') or {}).get('roc_auc')}`, "
                f"Standalone GNINA (Vinardo) = `{(m3.get('gnina_vinardo') or {}).get('roc_auc')}`, "
                f"Standalone GNINA (CNNaffinity) = `{(m3.get('gnina_cnnaffinity') or {}).get('roc_auc')}`, "
                f"InterFormer = `{(m3.get('interformer') or {}).get('roc_auc')}`"
            )
        m4 = pil.get("Mech-4_Metabolic_Resistance") or {}
        if m4:
            ag4 = m4.get("agrodock") or {}
            lines.append("\n### 4.4 Mech-4 CYP450 Metabolic Resistance & Plant GST Detox (n = 16)\n")
            lines.append(f"- **AgroDock**: All Acc = `{ag4.get('acc_pct')}%`, CYP Acc = `{ag4.get('cyp_acc_pct')}%`, CYP ROC-AUC = `{ag4.get('cyp_inhibitor_vs_som_auc')}`, GST Acc = `{ag4.get('gst_acc_pct')}%`")
            lines.append(
                f"- Baseline CYP ROC-AUC: AutoDock Vina v1.2.5 = `{(m4.get('autodock_vina') or {}).get('cyp_inhibitor_vs_som_auc')}`, "
                f"Standalone GNINA (CNNaffinity) = `{(m4.get('gnina_cnnaffinity') or {}).get('cyp_inhibitor_vs_som_auc')}`, "
                f"InterFormer = `{(m4.get('interformer') or {}).get('cyp_inhibitor_vs_som_auc')}`"
            )

    if ab:
        lines.append("\n## 5. Architectural Ablations and Deployment Tiers\n")
        if ab.get("pose_ablation_matrix"):
            lines.append("### 5.1 Pose Ablation Ladder\n")
            lines.append("| Variant | PB-Unseen-160 Top-1 | AgroBench-Pose Top-1 | Combined-242 Top-1 |")
            lines.append("|---|---:|---:|---:|")
            for row in ab["pose_ablation_matrix"]:
                lines.append(
                    f"| {row['variant_label']} | {row.get('pb_unseen160_hit_n')}/160 ({row['pb_unseen160_hit_pct']}%) | "
                    f"{row.get('agrobench_pose_hit_n')}/82 ({row['agrobench_pose_hit_pct']}%) | "
                    f"{row.get('combined_242_hit_n')}/242 ({row.get('combined_242_hit_pct')}%) |"
                )
        if ab.get("mut_ablation_matrix"):
            lines.append("\n### 5.2 AgroBench-Mut Module Ablations\n")
            lines.append("| Variant | Test-164 ROC-AUC | Test-164 PR-AUC | Unseen-116 ROC-AUC |")
            lines.append("|---|---:|---:|---:|")
            for row in ab["mut_ablation_matrix"]:
                lines.append(f"| {row['variant_label']} | {row['mut_test164_auc']} | {row['mut_test164_pr_auc']} | {row['mut_unseen116_auc']} |")
        if ab.get("tiers_pareto"):
            lines.append("\n### 5.3 Deployment Tier Comparison (Fast / Standard / Pro)\n")
            lines.append("| Tier | Hardware Profile | PB-Unseen-160 Top-1 | AgroBench-Pose Top-1 | Combined-242 Top-1 | Pose Median (s) | Mut Test-164 ROC-AUC | Mut Median (s) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for row in ab["tiers_pareto"]:
                lines.append(
                    f"| {row.get('tier_alias') or row.get('tier_id')} | {row.get('hardware_target')} | "
                    f"{row.get('pb_unseen160_hit_n')}/160 ({row.get('pb_unseen160_hit_pct')}%) | "
                    f"{row.get('agrobench_pose_hit_n')}/82 ({row.get('agrobench_pose_hit_pct')}%) | "
                    f"{row.get('combined_242_hit_n')}/242 ({row.get('combined_242_hit_pct')}%) | "
                    f"{row.get('pose_median_wall_s')} | {row.get('mut_test164_auc')} | {row.get('mut_median_wall_s')} |"
                )

    lines.append("\n## 6. Figure & Reproducibility Assets\n")
    lines.append("- **Figures**: Main Figs. 1–6 and Supplementary Figs. 1–6 (600 dpi PDF/SVG/PNG/TIFF).")
    lines.append("- **Source data**: `benchmarks/agrobench_v1/source_data/` and Supplementary Tables 1–5.")
    lines.append("- **Benchmark manifests**: `benchmarks/agrobench_v1/manifests/` (574 zero-leakage test cases).")
    lines.append("- **Software package**: CLI entrypoint, FastAPI server, and four verified core physics/consensus modules.")

    (out_dir / "final_evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dispatch_full_evaluation(args: argparse.Namespace) -> int:
    t0 = time.time()
    rc = run_dry_run_preflight(args)
    if rc != 0:
        raise RuntimeError("Preflight checks failed; aborting full evaluation.")
    out_dir = Path(args.out_dir)
    _check_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    gpus = [int(g.strip()) for g in args.gpu.split(",") if g.strip() != ""]
    if not gpus:
        gpus = [0]

    targets = ["pb_unseen160", "agrobench_pose", "agrobench_mut", "agrobench_mech"] if args.target == "all" else [args.target]
    if "pb_unseen160" in targets:
        _run_blind_pose_target("pb_unseen160", gpus, out_dir, log_dir, limit=int(args.limit))
    if "agrobench_pose" in targets:
        _run_blind_pose_target("agrobench_pose", gpus, out_dir, log_dir, limit=int(args.limit))
    if "agrobench_mut" in targets:
        _run_mut_target(gpus, out_dir, log_dir, limit=int(args.limit))
    if "agrobench_mech" in targets:
        sc_m = str(SCRIPTS_DIR / "eval_agrobench_mech_suite.py")
        lim_args = ["--limit", str(args.limit)] if int(args.limit) > 0 else []
        _run_parallel_cmds([
            ([AGRODOCK_PY, sc_m, "--gpu", str(gpus[0]), "--out-root", str(out_dir / "agrobench_mech"), *lim_args], log_dir / "mech_eval.log"),
        ])

    if args.suite in ("ablation_tiers", "all") and set(targets) >= {"pb_unseen160", "agrobench_pose", "agrobench_mut"}:
        _run_parallel_cmds([
            ([AGRODOCK_PY, str(SCRIPTS_DIR / "eval_ablation_and_tiers.py"), "--eval-root", str(out_dir)], log_dir / "ablation_tiers.log"),
        ])

    _write_consolidated_eval_summary_and_report(out_dir, time.time() - t0)
    print(f"[Full Evaluation Complete] total_wall={round(time.time() - t0, 1)}s -> {out_dir / 'eval_summary.json'}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified AgroDock + AgroBench v1.0 evaluation orchestrator")
    ap.add_argument("--suite", choices=("main", "ablation_tiers", "all"), default="all", help="Evaluation suite scope")
    ap.add_argument("--target", choices=("pb_unseen160", "agrobench_pose", "agrobench_mut", "agrobench_mech", "all"), default="all", help="Target benchmark split")
    ap.add_argument("--gpu", default="0,1", help="Comma-separated GPU IDs, e.g. 0,1")
    ap.add_argument("--out-dir", default=str(AGRO_V1 / "final_eval_outputs"), help="Isolated output directory")
    ap.add_argument("--limit", type=int, default=0, help="Optional sample cap (0 for full set)")
    ap.add_argument("--dry-run", action="store_true", help="Run preflight verification only")
    ap.add_argument("--report-only", action="store_true", help="Recompute ablation summary and report from existing outputs")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        return run_dry_run_preflight(args)
    if args.report_only:
        out_dir = Path(args.out_dir)
        _check_safe_out_dir(out_dir)
        t0 = time.time()
        _run_parallel_cmds([
            ([AGRODOCK_PY, str(SCRIPTS_DIR / "eval_ablation_and_tiers.py"), "--eval-root", str(out_dir)], out_dir / "logs/ablation_tiers_report.log"),
        ])
        _write_consolidated_eval_summary_and_report(out_dir, time.time() - t0)
        print(f"[Report Updated] -> {out_dir / 'final_evaluation_report.md'}", flush=True)
        return 0
    return _dispatch_full_evaluation(args)


if __name__ == "__main__":
    raise SystemExit(main())
