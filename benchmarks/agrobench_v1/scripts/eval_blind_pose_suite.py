#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified blind pose-docking benchmark engine for PB-Unseen-160 and AgroBench-Pose."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from rdkit import Chem
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.analysis.agro_physics import evaluate_agro_trust_gate  # noqa: E402
from app.modules.analysis.cross_engine_consensus import (  # noqa: E402
    arbitrate_tri_paradigm_3d_consensus,
    refine_seed_on_crystal_receptor,
)
from app.modules.analysis.mutagenesis_planner import assess_two_call_evidence_readiness  # noqa: E402
from app.modules.analysis.plip_analyzer import PLIPAnalyzer  # noqa: E402
from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols  # noqa: E402
from app.modules.analysis.posebusters_validation import validate_pose_with_posebusters  # noqa: E402
from app.modules.analysis.virtual_mutation import _gnina_score_only  # noqa: E402
from app.services.cofold_holo_docking import _predict_p2rank_pockets_cached, run_holo_cofold_docking  # noqa: E402
from app.services.docking_service import DockingConfig  # noqa: E402
from app.services.native_baseline import arbitrate_cofactor_cofold_candidate, select_native_same_run  # noqa: E402
from app.services.protenix_docking import ProtenixDockingAdapter  # noqa: E402
from eval_helpers import _calc_rotatable_bonds, _dict_to_pose_ns  # noqa: E402
from eval_helpers import _batch_fetch_mmseqs2_msas  # noqa: E402
from eval_helpers import _classify_subset_zero_leak, _pick_holdout_top1_boltz_pose  # noqa: E402
from eval_helpers import _run_autodock_vina, _run_standalone_gnina  # noqa: E402
from eval_helpers import (  # noqa: E402
    _extract_first_sdf,
    _pick_proximal_protein_chain,
    _run_interformer_group,
)
from eval_helpers import _select_shard, _strip_resonant_p_s_chirality  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
RELEASE_DIR = REPO_ROOT / "review_outputs/2026-11-02-r2-closure/versions/rc-route-r116-release"
AGRODOCK_PY = Path(os.environ.get("AGRODOCK_AGRODOCK_PYTHON", sys.executable))
VAL_PY = BACKEND_DIR / ".venvs/validation/bin/python"
DIFFDOCK_PY = Path(os.environ.get("AGRODOCK_DIFFDOCK_PYTHON", sys.executable))
DIFFDOCK_DIR = REPO_ROOT / "external/DiffDock"

DATASET_MANIFESTS = {
    "pb_unseen160": REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json",
    "agrobench_pose": AGRO_V1 / "manifests/agrobench_pose_manifest.json",
}

READONLY_FORBIDDEN = [
    REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2",
    REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120",
    REPO_ROOT / "benchmarks/outputs/mut_ext_panels",
    REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142",
]


def _check_out_root(out_root: Path) -> None:
    r = out_root.resolve()
    for ro in READONLY_FORBIDDEN:
        if ro.exists() and (r == ro.resolve() or ro.resolve() in r.parents):
            raise RuntimeError(f"Refusing to write inside readonly historical directory: {out_root}")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify_freeze_manifest() -> None:
    fm_p = AGRO_V1 / "manifests/agrodock_final_freeze_manifest.json"
    fm = json.loads(fm_p.read_text(encoding="utf-8"))
    for fp, expected in (fm.get("modified_modules_sha256") or {}).items():
        p = Path(fp)
        assert p.is_file(), f"Missing frozen module: {fp}"
        cur = _sha256_file(p)
        assert cur == expected, f"Frozen module SHA-256 mismatch for {fp}: {cur} != {expected}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_systems(dataset: str, limit: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    mp = DATASET_MANIFESTS[dataset]
    md = json.loads(mp.read_text(encoding="utf-8"))
    raw_rows = list(md.get("selected") or md.get("cases") or [])
    if limit > 0:
        raw_rows = raw_rows[:limit]
    clean_map: Dict[str, Dict[str, Any]] = {}
    systems: List[Dict[str, Any]] = []
    for r in raw_rows:
        cid = str(r.get("case_id") or r.get("system_id"))
        clean_rec = Path(str(r["clean_receptor"]))
        chains = list(r.get("keep_chains") or [])
        cinfo_p = Path(str(r.get("clean_info_path") or ""))
        if not chains and cinfo_p.is_file():
            try:
                chains = list(json.loads(cinfo_p.read_text(encoding="utf-8")).get("chains") or [])
            except Exception:
                chains = []
        if not chains:
            seen_ch: List[str] = []
            for ln in clean_rec.read_text(errors="replace").splitlines():
                if ln.startswith("ATOM  ") and len(ln) >= 22:
                    ch = ln[21].strip() or "A"
                    if ch not in seen_ch:
                        seen_ch.append(ch)
            chains = seen_ch
        subset = str(r.get("subset") or _classify_subset_zero_leak(clean_rec))
        row = dict(r)
        row["case_id"] = cid
        row["system_id"] = cid
        row["chains"] = chains
        row["subset"] = subset
        systems.append(row)
        clean_map[cid] = {"clean_pdb": str(clean_rec), "chains": chains}
    return md, systems, clean_map


def _ensure_isolated_server(out_root: Path, port: int, gpu: int, server_subdir: str) -> Tuple[Optional[subprocess.Popen], Path]:
    srv_dir = out_root / server_subdir
    for sub in ("results", "uploads", "data", "site_cache", "cache", "aux_cache"):
        (srv_dir / sub).mkdir(parents=True, exist_ok=True)
    for db_name in ("tasks_db.json", "md_tasks_db.json"):
        db_p = srv_dir / db_name
        if not db_p.is_file():
            db_p.write_text("[]", encoding="utf-8")
    pm_p = srv_dir / "poses_metadata.json"
    if not pm_p.is_file():
        pm_p.write_text("{}", encoding="utf-8")

    api_base = f"http://127.0.0.1:{port}/api"
    try:
        if requests.get(f"{api_base}/tasks", timeout=2).status_code == 200:
            return None, srv_dir / "results"
    except Exception:
        pass

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(int(gpu)),
        "AGRODOCK_IFD_DEVICE": "0",
        "PYTHONPATH": str(BACKEND_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "AGRODOCK_RESULTS_DIR": str(srv_dir / "results"),
        "AGRODOCK_UPLOAD_DIR": str(srv_dir / "uploads"),
        "AGRODOCK_TASKS_DB": str(srv_dir / "tasks_db.json"),
        "AGRODOCK_MD_TASKS_DB": str(srv_dir / "md_tasks_db.json"),
        "AGRODOCK_POSES_METADATA": str(srv_dir / "poses_metadata.json"),
        "AGRODOCK_DATA_ROOT": str(srv_dir / "data"),
        "AGRODOCK_SITE_CACHE_DIR": str(srv_dir / "site_cache"),
        "AGRODOCK_CACHE_DIR": str(srv_dir / "cache"),
        "AGRODOCK_VALIDATION_PYTHON": str(VAL_PY),
        "AGRODOCK_COLD_SITE": "1",
        "AGRODOCK_SAME_POCKET_RECENTER": "1",
        "AGRODOCK_REQUIRE_GLUE60": "1",
        "AGRODOCK_FPOCKET_FALLBACK": "1",
        "AGRODOCK_AUX_CACHE_DIR": str(srv_dir / "aux_cache"),
        "AGRODOCK_GNINA_BIN": "/usr/local/bin/gnina",
        "AGRODOCK_GLUE60_SHA256": "1eebd4fdc263bd9e394fbd6ae1581b0d6afabdd06040674e249f4a8e9b3938f6",
        "AGRODOCK_GLUE60_VINA": str(RELEASE_DIR / "bin/vina-glue60/vina"),
        "AGRODOCK_AUX_TIMEOUT_S": "900",
    })
    log_fh = open(out_root / f"server_{port}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(AGRODOCK_PY), "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(srv_dir),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            r = requests.get(f"{api_base}/tasks", timeout=2)
            if r.status_code == 200:
                return proc, srv_dir / "results"
        except Exception:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"Isolated server {port} exited prematurely with {proc.returncode}")
        time.sleep(1.2)
    raise RuntimeError(f"Isolated server {port} health timeout")


def _stop_server(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def _extract_p1_center_zero_leak(rc: Dict[str, Any], clean_rec: Path, out_root: Path) -> List[float]:
    pockets = (rc.get("multi_pocket_summary") or {}).get("pockets") or []
    p1 = next((p for p in pockets if p.get("pocket_id") == "p1"), pockets[0] if pockets else None)
    ctr = p1.get("box_center") if p1 else None
    if ctr and len(ctr) == 3 and all(x is not None for x in ctr):
        return [round(float(x), 4) for x in ctr]
    try:
        os.environ.setdefault("AGRODOCK_CACHE_DIR", str(out_root / "p2rank_cache"))
        p2 = _predict_p2rank_pockets_cached(clean_rec, top_k=1)
        if p2:
            c = p2[0].get("center") or [p2[0].get("center_x"), p2[0].get("center_y"), p2[0].get("center_z")]
            if c and len(c) == 3 and all(x is not None for x in c):
                return [round(float(x), 4) for x in c]
    except Exception:
        pass
    pts = []
    for ln in clean_rec.read_text(errors="replace").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            try:
                pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except Exception:
                continue
    if pts:
        arr = np.asarray(pts, dtype=float).mean(axis=0)
        return [round(float(x), 4) for x in arr.tolist()]
    return [0.0, 0.0, 0.0]


def phase_native(
    systems: List[Dict[str, Any]],
    out_root: Path,
    *,
    dataset: str,
    port: int,
    gpu: int,
    server_subdir: str,
    shard: str,
    write_p1_centers: bool,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[float]]]:
    nat_dir = out_root / "phases/native"
    nat_dir.mkdir(parents=True, exist_ok=True)
    p1_path = out_root / "phases/p1_centers.json"
    p1_centers: Dict[str, List[float]] = json.loads(p1_path.read_text(encoding="utf-8")) if (write_p1_centers and p1_path.is_file()) else {}

    pending_all = [s for s in systems if not (nat_dir / f"{s['case_id']}.json").is_file()]
    pending = _select_shard(pending_all, shard, mode="even_odd") if shard else pending_all
    api_base = f"http://127.0.0.1:{port}/api"
    proc: Optional[subprocess.Popen] = None
    try:
        if pending:
            proc, results_dir = _ensure_isolated_server(out_root, port, gpu, server_subdir=server_subdir)
            for idx, item in enumerate(pending, 1):
                cid = item["case_id"]
                out_meta_p = nat_dir / f"{cid}.json"
                if out_meta_p.is_file():
                    continue
                t0 = time.time()
                try:
                    with open(item["start_sdf"], "rb") as fh:
                        resp = requests.post(
                            f"{api_base}/run-docking",
                            data={
                                "receptor_path": str(item["receptor"]),
                                "ligand_is_smiles": "false",
                                "task_name": f"{dataset}-{cid}",
                                "center_x": "0",
                                "center_y": "0",
                                "center_z": "0",
                                "size_x": "26",
                                "size_y": "26",
                                "size_z": "26",
                                "docking_mode": "research",
                                "binding_evidence": "unknown",
                                "native_two_call": "true",
                                "allow_resubmit": "true",
                                "seed": "42",
                                "num_modes": "20",
                            },
                            files={"ligand_file": ("start.sdf", fh, "chemical/x-mdl-sdfile")},
                            timeout=60,
                        )
                    resp.raise_for_status()
                    tid = resp.json()["task_id"]
                    deadline = time.time() + 900
                    st = None
                    while time.time() < deadline:
                        tr = requests.get(f"{api_base}/tasks", timeout=20).json()
                        items = tr if isinstance(tr, list) else tr.get("tasks", [])
                        st = next((x for x in items if x.get("task_id") == tid), None)
                        if st and st.get("status") in ("completed", "failed"):
                            break
                        time.sleep(2.0)
                    rc_path = results_dir / tid / "result_cache.json"
                    meta = {
                        "case_id": cid,
                        "task_id": tid,
                        "status": (st or {}).get("status", "unknown"),
                        "result_cache_path": str(rc_path) if rc_path.is_file() else "",
                        "wall_s": round(time.time() - t0, 2),
                    }
                except Exception as exc:
                    meta = {"case_id": cid, "status": f"err:{str(exc)[:180]}", "wall_s": round(time.time() - t0, 2)}
                _atomic_write_json(out_meta_p, meta)
                print(f"[{dataset} Native GPU{gpu} {idx:03d}/{len(pending)}] {cid} -> {meta['status']} ({meta['wall_s']}s)", flush=True)
    finally:
        _stop_server(proc)

    nat_map: Dict[str, Dict[str, Any]] = {}
    for item in systems:
        cid = item["case_id"]
        meta_p = nat_dir / f"{cid}.json"
        if not meta_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        nat_map[cid] = meta
        if write_p1_centers and cid not in p1_centers:
            rc_p = Path(str(meta.get("result_cache_path") or ""))
            rc = json.loads(rc_p.read_text(encoding="utf-8")) if rc_p.is_file() else {}
            p1_centers[cid] = _extract_p1_center_zero_leak(rc, Path(item["clean_receptor"]), out_root)
    if write_p1_centers:
        _atomic_write_json(p1_path, p1_centers)
    return nat_map, p1_centers


def _load_p1_centers(systems: List[Dict[str, Any]], out_root: Path) -> Dict[str, List[float]]:
    p1_path = out_root / "phases/p1_centers.json"
    if not p1_path.is_file():
        raise RuntimeError(f"Missing {p1_path}; run sync_p1 first")
    d = json.loads(p1_path.read_text(encoding="utf-8"))
    missing = [s["case_id"] for s in systems if s["case_id"] not in d]
    if missing:
        raise RuntimeError(f"p1_centers.json missing {len(missing)} cases: {missing[:5]}")
    return d


def _vina_worker(task: Tuple[str, str, str, List[float], str]) -> Tuple[str, str, str, float]:
    cid, rec_s, sdf_s, ctr, work_s = task
    t0 = time.time()
    sdf_out, st = _run_autodock_vina(Path(rec_s), Path(sdf_s), ctr, Path(work_s), cpu=4)
    return cid, sdf_out, st, round(time.time() - t0, 2)


def phase_vina(systems: List[Dict[str, Any]], p1_centers: Dict[str, List[float]], out_root: Path, workers: int = 4) -> Dict[str, str]:
    vina_root = out_root / "phases/vina"
    tasks = [
        (s["case_id"], str(s["clean_receptor"]), str(s["start_sdf"]), p1_centers[s["case_id"]], str(vina_root / s["case_id"]))
        for s in systems
    ]
    out: Dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for idx, (cid, sdf_txt, st, ws) in enumerate(ex.map(_vina_worker, tasks), 1):
            out[cid] = sdf_txt
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[Phase Vina] {idx:03d}/{len(tasks)} last={cid} status={st} ({ws}s)", flush=True)
    return out


def phase_st_gnina(systems: List[Dict[str, Any]], p1_centers: Dict[str, List[float]], out_root: Path, gpu: int) -> Dict[str, str]:
    gnina_root = out_root / "phases/st_gnina"
    out: Dict[str, str] = {}
    for idx, item in enumerate(systems, 1):
        cid = item["case_id"]
        g_dir = gnina_root / cid
        t0 = time.time()
        g_sdf, g_st = _run_standalone_gnina(Path(item["clean_receptor"]), Path(item["start_sdf"]), p1_centers[cid], g_dir, gpu=gpu)
        meta_p = g_dir / "gnina_meta.json"
        if meta_p.is_file():
            md = json.loads(meta_p.read_text(encoding="utf-8"))
            if "wall_s" not in md:
                md["wall_s"] = round(time.time() - t0, 2)
                _atomic_write_json(meta_p, md)
        out[cid] = g_sdf
        if idx % 20 == 0 or idx == len(systems):
            print(f"[Phase GNINA GPU{gpu}] {idx:03d}/{len(systems)} last={cid} status={g_st}", flush=True)
    return out


def phase_diffdock(systems: List[Dict[str, Any]], out_root: Path, gpu: int, batch_size: int = 25) -> Dict[str, Tuple[str, Optional[float]]]:
    dd_root = out_root / "phases/diffdock_clean"
    res_dir = dd_root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        s for s in systems
        if not (res_dir / s["case_id"] / ".dd_done").is_file()
        and not (res_dir / s["case_id"] / "rank1.sdf").is_file()
    ]
    if pending:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)))
        for b_idx in range(0, len(pending), batch_size):
            chunk = pending[b_idx:b_idx + batch_size]
            csv_path = dd_root / f"inputs_gpu{gpu}_batch_{b_idx // batch_size:02d}_{len(chunk)}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["complex_name", "protein_path", "ligand_description", "protein_sequence"])
                for s in chunk:
                    w.writerow([s["case_id"], s["clean_receptor"], s["smiles"], ""])
            print(f"[Phase DiffDock GPU{gpu}] Batch {b_idx // batch_size + 1} ({len(chunk)} systems)...", flush=True)
            cmd = [
                str(DIFFDOCK_PY), "inference.py",
                "--protein_ligand_csv", str(csv_path),
                "--out_dir", str(res_dir),
                "--samples_per_complex", "10",
                "--inference_steps", "20",
                "--batch_size", "10",
            ]
            subprocess.run(cmd, cwd=str(DIFFDOCK_DIR), env=env, check=False, timeout=3600)
            for s in chunk:
                cdir = res_dir / s["case_id"]
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / ".dd_done").write_text("1", encoding="utf-8")

    out: Dict[str, Tuple[str, Optional[float]]] = {}
    for s in systems:
        cid = s["case_id"]
        cdir = res_dir / cid
        r1 = cdir / "rank1.sdf"
        sdf_txt = r1.read_text(errors="replace") if r1.is_file() else ""
        dd_conf = None
        if cdir.is_dir():
            for fp in sorted(cdir.glob("rank1_confidence*.sdf")):
                m = re.search(r"confidence(-?\d+(?:\.\d+)?)", fp.name)
                if m:
                    dd_conf = float(m.group(1))
                    break
        out[cid] = (sdf_txt, dd_conf)
    print(f"[Phase DiffDock] Valid: {sum(1 for v in out.values() if v[0].strip())}/{len(systems)}", flush=True)
    return out


def phase_interformer(
    systems: List[Dict[str, Any]],
    clean_map: Dict[str, Dict[str, Any]],
    p1_centers: Dict[str, List[float]],
    out_root: Path,
    dataset: str,
    gpu: int,
    batch_size: int = 10,
) -> Dict[str, str]:
    itf_root = out_root / "phases/interformer"
    top1_dir = itf_root / "top1"
    top1_dir.mkdir(parents=True, exist_ok=True)
    pending_items: List[Tuple[str, Dict[str, Any], List[float]]] = []
    prefix = "u" if dataset == "pb_unseen160" else "a"
    for idx, item in enumerate(systems):
        cid = item["case_id"]
        tag = f"{prefix}{idx:03d}"
        if (top1_dir / f"{cid}.meta.json").is_file():
            continue
        pending_items.append((tag, item, p1_centers[cid]))

    for b_idx in range(0, len(pending_items), batch_size):
        chunk = pending_items[b_idx:b_idx + batch_size]
        bhash = hashlib.md5(f"{dataset}|" .encode("utf-8") + ",".join(t for t, _, _ in chunk).encode("utf-8")).hexdigest()[:8]
        g_name = f"{dataset[:4]}_{bhash}"
        g_dir = itf_root / f"batch_{bhash}"
        print(f"[Phase InterFormer GPU{gpu}] Batch {b_idx // batch_size + 1} ({len(chunk)} systems, id={g_name})...", flush=True)
        _run_interformer_group(chunk, clean_map, g_dir, g_name, top1_dir, gpu)

    out: Dict[str, str] = {}
    for item in systems:
        cid = item["case_id"]
        sp = top1_dir / f"{cid}.sdf"
        out[cid] = sp.read_text(encoding="utf-8", errors="replace") if sp.is_file() else ""
    print(f"[Phase InterFormer] Valid: {sum(1 for v in out.values() if v.strip())}/{len(systems)}", flush=True)
    return out


def phase_boltz2(
    systems: List[Dict[str, Any]],
    clean_map: Dict[str, Dict[str, Any]],
    out_root: Path,
    gpu: int,
    shard: str = "",
) -> Dict[str, Dict[str, Any]]:
    bz_root = out_root / "phases/boltz2_clean"
    bz_root.mkdir(parents=True, exist_ok=True)
    target_systems = _select_shard(systems, shard, mode="boltz_vram_safe") if shard else systems
    out: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(target_systems, 1):
        cid = item["case_id"]
        sdir = bz_root / cid
        meta_p = sdir / "boltz2_pred.json"
        if meta_p.is_file():
            out[cid] = json.loads(meta_p.read_text(encoding="utf-8"))
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        clean_rec = Path(item["clean_receptor"])
        chains = list((clean_map[cid] or {}).get("chains") or [])
        n_res = int(item.get("n_res") or 0)
        if len(chains) <= 1 and n_res > 1200:
            meta = {"ok": False, "status": f"skipped_single_chain_gt_1200:{n_res}", "sdf_path": "", "iptm": 0.0, "wall_s": 0.0}
            _atomic_write_json(meta_p, meta)
            out[cid] = meta
            continue

        t0 = time.time()
        try:
            cf = run_holo_cofold_docking(
                sdir / "work",
                clean_rec,
                item["smiles"],
                chain_ids=chains if chains else None,
                auto_detect_cofactors=True,
                samples=3,
                sampling_steps=100,
                seed=42,
                gpu=int(gpu),
                use_openmm_ifd=False,
                use_msa_server=True,
                max_multichain_residues=750,
            )
            m0_lig = sdir / "work/boltz_cofold/study_model_0/ligand_aligned.sdf"
            m0_rec = sdir / "work/boltz_cofold/study_model_0/receptor_aligned.pdb"
            conf_p = sdir / "work/boltz_cofold/output/boltz_results_study/predictions/study/confidence_study_model_0.json"
            iptm = 0.0
            if conf_p.is_file():
                cf_j = json.loads(conf_p.read_text(encoding="utf-8"))
                iptm = float(cf_j.get("ligand_iptm") or cf_j.get("iptm") or 0.0)
            if not m0_lig.is_file() and cf.get("poses"):
                m0_lig = sdir / "fallback_pose0.sdf"
                m0_lig.write_text(cf["poses"][0].sdf_content, encoding="utf-8")
            meta = {
                "ok": m0_lig.is_file(),
                "status": "ok" if m0_lig.is_file() else "no_pose",
                "sdf_path": str(m0_lig) if m0_lig.is_file() else "",
                "rec_path": str(m0_rec) if m0_rec.is_file() else str(cf.get("primary_receptor_path") or clean_rec),
                "iptm": round(iptm, 4),
                "chain_pruning": cf.get("chain_pruning"),
                "wall_s": round(time.time() - t0, 2),
            }
        except Exception as exc:
            meta = {"ok": False, "status": f"err:{str(exc)[:180]}", "sdf_path": "", "iptm": 0.0, "wall_s": round(time.time() - t0, 2)}
        _atomic_write_json(meta_p, meta)
        out[cid] = meta
        print(f"[Phase Boltz2 GPU{gpu} {idx:03d}/{len(target_systems)}] {cid} -> {meta['status']} (iptm={meta['iptm']}, {meta['wall_s']}s)", flush=True)
    return out


def _eval_pb_cached_detail(rec_pdb: Path, sdf_blk: str, start_sdf: Path, work: Path) -> Tuple[bool, List[str]]:
    if not sdf_blk or not sdf_blk.strip():
        return False, ["empty_pose"]
    work.mkdir(parents=True, exist_ok=True)
    out_p = work / "pb_res.json"
    if out_p.is_file():
        try:
            d = json.loads(out_p.read_text(encoding="utf-8"))
            return bool(d.get("physical_valid")), list(d.get("failed_rules") or [])
        except Exception:
            pass
    try:
        res = validate_pose_with_posebusters(_extract_first_sdf(sdf_blk), start_sdf.read_text(errors="replace"), rec_pdb, work_dir=work / "pb_tmp")
        pv = bool(res.get("physical_valid"))
        fr = list(res.get("failed_rules") or [])
        _atomic_write_json(out_p, {"physical_valid": pv, "failed_rules": fr})
        return pv, fr
    except Exception:
        return False, ["pb_exception"]


def _run_native_rule_d_and_tier(systems: List[Dict[str, Any]], out_root: Path) -> Dict[str, Dict[str, Any]]:
    nat_dir = out_root / "phases/native"
    pb_nat_dir = out_root / "ablation_tiers/nat_rule_d_pb"
    pb_nat_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, Any]] = {}

    for item in systems:
        cid = item["case_id"]
        clean_rec = Path(item["clean_receptor"])
        start_sdf = Path(item["start_sdf"])
        nmeta_p = nat_dir / f"{cid}.json"
        nmeta = json.loads(nmeta_p.read_text(encoding="utf-8")) if nmeta_p.is_file() else {}
        rc_p = Path(str(nmeta.get("result_cache_path") or ""))
        rc = json.loads(rc_p.read_text(encoding="utf-8")) if rc_p.is_file() else {}

        all_poses = [_dict_to_pose_ns(p) for p in (rc.get("poses") or [])]
        mp = rc.get("multi_pocket_summary") or {}
        formal = mp.get("formal_decision") or {}
        rd = rc.get("research_decision") or {}
        ev_old = rc.get("evidence_readiness") or {}
        aux_receipt = mp.get("aux_auto_admission") or {}

        orig_pri_cid = formal.get("primary_candidate_id") or rd.get("primary_candidate_id")
        orig_pri_pose = next(
            (p for p in all_poses if (p.interaction_summary or {}).get("research_candidate_id") == orig_pri_cid),
            all_poses[0] if all_poses else None,
        )
        orig_tier = str(ev_old.get("evidence_tier") or formal.get("evidence_tier") or rd.get("evidence_tier") or "exploratory")
        if orig_tier == "insufficient":
            orig_tier = "exploratory"
        declared = rd.get("declared_start_smiles") or item["smiles"]

        if orig_pri_pose is None:
            out[cid] = {
                "all_poses": all_poses,
                "orig_pri_pose": None,
                "orig_sdf": "",
                "pri_pose": None,
                "cur_sdf": "",
                "cur_aff": None,
                "cur_cnn": 0.0,
                "tier": "exploratory",
                "orig_tier": orig_tier,
                "admitted": False,
                "declared": declared,
                "rule_d_promoted": False,
                "native_wall_s": nmeta.get("wall_s"),
            }
            continue

        orig_sdf = (orig_pri_pose.sdf_content or "")
        pri_pose = orig_pri_pose
        pri_ps = pri_pose.interaction_summary or {}
        pri_pid = pri_ps.get("pocket_id") or formal.get("primary") or "p1"
        rule_d_promoted = False
        orig_cnn = float(pri_ps.get("cnn_pose_score") or 0.0)

        check_pid = (formal.get("primary") or "p1") if (pri_pid == "aux_two_seed" and orig_cnn < 0.78) else pri_pid
        if check_pid != "aux_two_seed":
            pocket_poses = sorted(
                [
                    p for p in all_poses
                    if (p.interaction_summary or {}).get("pocket_id") == check_pid
                    and (p.interaction_summary or {}).get("native_record_index") is not None
                ],
                key=lambda p: int((p.interaction_summary or {}).get("native_record_index")),
            )
            if len(pocket_poses) >= 3:
                state_ok_set = set()
                for p in pocket_poses:
                    ps = p.interaction_summary or {}
                    idx_r = int(ps["native_record_index"])
                    pv = ps.get("physical_validation") or {}
                    chk = pv.get("checks") or {}
                    chem_st = ((chk.get("chemical_identity") or {}).get("status") or "").lower()
                    ste_st = ((chk.get("coordinate_stereochemistry") or {}).get("status") or "").lower()
                    if chem_st == "fail" or ste_st == "fail" or ps.get("state_matched") is False:
                        continue
                    state_ok_set.add(idx_r)

                def _validate_fn(pose_obj: Any):
                    ps_v = pose_obj.interaction_summary or {}
                    pv_v = ps_v.get("physical_validation") or {}
                    st_raw = str(pv_v.get("status") or "").lower()
                    if st_raw in ("pass", "fail"):
                        return st_raw, 0.0
                    idx_v = ps_v.get("native_record_index")
                    t0_v = time.time()
                    ok_v, _ = _eval_pb_cached_detail(
                        clean_rec,
                        getattr(pose_obj, "sdf_content", "") or "",
                        start_sdf,
                        pb_nat_dir / cid / f"{check_pid}_{idx_v}",
                    )
                    st_new = "pass" if ok_v else "fail"
                    ps_v["physical_validation"] = {"status": st_new, "rechecked_stageB2": True}
                    return st_new, round(time.time() - t0_v, 3)

                ordered_pocket = (
                    [orig_pri_pose] + [p for p in pocket_poses if p is not orig_pri_pose]
                    if orig_pri_pose in pocket_poses else pocket_poses
                )
                deliv, trig, _ = select_native_same_run(
                    ordered_pocket, state_ok_set, _validate_fn, receptor_path=str(clean_rec),
                )
                if trig == "same_box_dominant_cnn_pose_qualified" and deliv is not None:
                    deliv_cid = (deliv.interaction_summary or {}).get("research_candidate_id")
                    if deliv_cid != orig_pri_cid:
                        pri_pose = deliv
                        rule_d_promoted = True

        rd_eval = dict(rd)
        if rule_d_promoted:
            rd_eval["delivery_status"] = "qualified_candidate"
        new_ev = assess_two_call_evidence_readiness(
            formal, rd_eval, pri_pose,
            aux_receipt=aux_receipt,
            work_dir=rc_p.parent if rc_p.is_file() else None,
        )
        new_tier = str(new_ev.get("evidence_tier") or orig_tier or "exploratory")
        if new_tier == "insufficient":
            new_tier = "exploratory"
        admitted = bool(new_ev.get("mutation_candidate_ready"))
        out[cid] = {
            "all_poses": all_poses,
            "orig_pri_pose": orig_pri_pose,
            "orig_sdf": orig_sdf,
            "pri_pose": pri_pose,
            "cur_sdf": (pri_pose.sdf_content or ""),
            "cur_aff": getattr(pri_pose, "affinity", None),
            "cur_cnn": float((pri_pose.interaction_summary or {}).get("cnn_pose_score") or 0.0),
            "tier": new_tier,
            "orig_tier": orig_tier,
            "admitted": admitted,
            "declared": declared,
            "rule_d_promoted": rule_d_promoted,
            "native_wall_s": nmeta.get("wall_s"),
        }
    return out


def _arbitrate_single_case(
    cid: str,
    item: Dict[str, Any],
    st: Dict[str, Any],
    bz_meta: Dict[str, Any],
    dd_sdf: str,
    dd_conf: Optional[float],
    ptx_sdf: Optional[str],
    ptx_conf: Optional[float],
    ptx_pb: bool,
    cons_root: Path,
    pb_pre_root: Path,
    gpu: int,
    *,
    tag_suffix: str,
) -> Dict[str, Any]:
    clean_rec = Path(item["clean_receptor"])
    start_sdf = Path(item["start_sdf"])
    bz_sdf = Path(bz_meta["sdf_path"]).read_text(errors="replace") if bz_meta.get("sdf_path") and Path(bz_meta["sdf_path"]).is_file() else ""
    bz_iptm = float(bz_meta.get("iptm") or 0.0)
    bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
    if not bz_rec_p.is_file():
        bz_rec_p = clean_rec
    bz_pb_valid, _ = _eval_pb_cached_detail(bz_rec_p, bz_sdf, start_sdf, pb_pre_root / cid / "bz")
    nat_pb_valid, _ = _eval_pb_cached_detail(clean_rec, st["cur_sdf"], start_sdf, pb_pre_root / cid / "nat")

    cur_sdf = st["cur_sdf"]
    cur_aff = st["cur_aff"]
    cur_cnn = st["cur_cnn"]
    tier = st["tier"]
    admitted = st["admitted"]
    cur_src = "native_rule_d" if st["rule_d_promoted"] else "baseline_native"
    cur_reason: Optional[str] = "same_box_dominant_cnn_pose_qualified" if st["rule_d_promoted"] else None
    div_action = "keep"
    div_reason: Optional[str] = None
    ce = 0

    promoted_cofold = False
    if item["subset"] == "cofactor_or_multichain" and cur_sdf and bz_sdf:
        bz_dir = Path(str(bz_meta.get("sdf_path") or "")).parent.parent.parent if bz_meta.get("sdf_path") else None
        if bz_dir and bz_dir.is_dir():
            cf_sdf, cf_meta = _pick_holdout_top1_boltz_pose(bz_dir, clean_rec)
            if cf_sdf:
                cf_pb_valid, _ = _eval_pb_cached_detail(clean_rec, cf_sdf, start_sdf, pb_pre_root / cid / "cf")
                arb_cf = arbitrate_cofactor_cofold_candidate(
                    clean_rec,
                    cur_sdf,
                    cf_sdf,
                    native_evidence_tier=tier,
                    native_affinity=cur_aff,
                    native_cnn=cur_cnn,
                    cofold_affinity=cf_meta.get("vinardo"),
                    cofold_cnn=cf_meta.get("cnn"),
                    cofold_pb_valid=bool(cf_pb_valid),
                    declared_smiles=st["declared"],
                    device_index=str(gpu),
                )
                if arb_cf.get("action") == "promote_cofold":
                    promoted_cofold = True
                    cur_src = "phase1_cofactor_cofold"
                    cur_reason = arb_cf.get("reason")
                    cur_sdf = cf_sdf
                    cur_aff = cf_meta.get("vinardo")
                    cur_cnn = float(cf_meta.get("cnn") or 0.0)
                    admitted = bool((arb_cf.get("gate_cofold") or {}).get("gate_pass"))
                    ce = 1

    empty_fallback_used = False
    if (not promoted_cofold) and (st["pri_pose"] is None or not cur_sdf) and (bz_sdf or ptx_sdf):
        empty_cands: List[Tuple[float, str, Dict[str, Any]]] = []
        for fb_tag, fb_sdf in (("boltz", bz_sdf), ("protenix", ptx_sdf or "")):
            if not fb_sdf or not str(fb_sdf).strip():
                continue
            fb_ref = refine_seed_on_crystal_receptor(
                clean_rec, fb_sdf, cons_root / f"{cid}_empty_{fb_tag}_{tag_suffix}", ligand_smiles=st["declared"],
            )
            if (
                fb_ref.get("available")
                and fb_ref.get("pb_valid")
                and (not fb_ref.get("metal_clash"))
                and str(fb_ref.get("trust_tier") or "reject") != "reject"
            ):
                fb_cnn = float(fb_ref.get("cnn_score") or 0.0)
                fb_ciq = float(fb_ref.get("agro_ciq") or 0.0)
                fb_aff = float(fb_ref.get("affinity") or 0.0)
                fb_t_tier = str(fb_ref.get("trust_tier") or "reject")
                fb_comp = 10.0 * fb_cnn + 2.5 * fb_ciq - 0.15 * fb_aff + (2.0 if fb_t_tier == "high_trust" else 0.0)
                empty_cands.append((fb_comp, fb_tag, fb_ref))
        if empty_cands:
            empty_cands.sort(key=lambda x: x[0], reverse=True)
            _, best_fb_src, best_fb_ref = empty_cands[0]
            empty_fallback_used = True
            cur_src = "ch0_empty_native_cofold_fallback"
            cur_reason = f"empty_native_cofold_fallback:{best_fb_src}"
            cur_sdf = str(best_fb_ref.get("sdf_block") or cur_sdf)
            cur_aff = best_fb_ref.get("affinity")
            cur_cnn = float(best_fb_ref.get("cnn_score") or 0.0)
            ce = 1
            admitted = (str(best_fb_ref.get("trust_tier") or "reject") == "high_trust")
            tier = "moderate" if admitted else "exploratory"

    if (not promoted_cofold) and (not empty_fallback_used) and st["pri_pose"] is not None and cur_sdf and (bz_sdf or dd_sdf or ptx_sdf):
        cons = arbitrate_tri_paradigm_3d_consensus(
            clean_rec,
            st["pri_pose"],
            st["all_poses"],
            boltz_sdf=bz_sdf,
            boltz_lig_iptm=bz_iptm,
            boltz_pb_valid=bool(bz_pb_valid),
            diffdock_sdf=dd_sdf,
            diffdock_confidence=dd_conf,
            primary_evidence_tier=tier,
            primary_pb_valid=bool(nat_pb_valid),
            work_dir=cons_root / f"{cid}_{tag_suffix}",
            declared_smiles=st["declared"],
            enable_sprint_c=True,
            protenix_sdf=ptx_sdf,
            protenix_confidence=ptx_conf,
            protenix_pb_valid=ptx_pb,
        )
        div_action = str(cons.get("divergence_gate_action") or "keep")
        div_reason = cons.get("divergence_gate_reason")
        winner_receptor_mode = "crystal"
        if cons.get("action") == "promote_consensus" and isinstance(cons.get("winner"), dict):
            win = cons["winner"]
            winner_receptor_mode = str(cons.get("winner_receptor_mode") or win.get("receptor_mode") or "crystal")
            ch_num = int(cons.get("channel") or 0)
            w_src_clean = re.sub(r"^sprint[CD]_(?:ch\d+_)?", "", str(cons.get("winner_source") or ""))
            cur_src = f"ch{ch_num}_{w_src_clean}"
            cur_reason = cons.get("reason")
            cur_sdf = str(win.get("sdf_block") or cur_sdf)
            cur_aff = win.get("affinity")
            cur_cnn = float(win.get("cnn_score") or 0.0)
            ce = int(cons.get("consensus_engines") or 0)

            pb_ok = bool(win.get("pb_valid"))
            gate_w = win.get("gate") or {}
            if not gate_w:
                eval_rec_p = bz_rec_p if winner_receptor_mode == "boltz2_holo" else (
                    Path(str(item.get("protenix_rec_path") or clean_rec)) if winner_receptor_mode == "protenix_holo" else clean_rec
                )
                plip_w = PLIPAnalyzer.analyze_complex(str(eval_rec_p), cur_sdf) or {}
                gate_w = evaluate_agro_trust_gate(
                    receptor_pdb_path=eval_rec_p,
                    ligand_sdf_block=cur_sdf,
                    affinity_vinardo=cur_aff,
                    cnn_score=cur_cnn,
                    posebusters_valid=pb_ok,
                    plip_summary=plip_w,
                )
            t_tier = str(gate_w.get("trust_tier") or "reject")
            m_clash = bool((gate_w.get("metal_coordination") or {}).get("metal_clash"))
            orig_adm_kept = bool(st["admitted"]) and (t_tier != "reject") and (not m_clash)
            cross_verified_adm = (
                pb_ok
                and (not m_clash)
                and (t_tier == "high_trust")
                and (
                    (ce >= 3)
                    or (ce >= 2 and ch_num in (1, 2, 4, 6) and (_calc_rotatable_bonds(cur_sdf) <= 9 or cur_cnn >= 0.85))
                )
            )
            admitted = bool(orig_adm_kept or cross_verified_adm)
            if ce >= 2 and admitted:
                tier = "high"

        if div_action == "downgrade_to_exploratory":
            admitted = False
            tier = "exploratory"
            if cur_reason is None:
                cur_reason = div_reason

    return {
        "sdf": cur_sdf,
        "source": cur_src,
        "reason": cur_reason,
        "evidence_tier": tier,
        "admitted": admitted,
        "div_action": div_action,
        "consensus_engines": ce,
        "receptor_mode": winner_receptor_mode if ("winner_receptor_mode" in locals()) else "crystal",
    }


def phase_protenix_and_freeze(
    systems: List[Dict[str, Any]],
    out_root: Path,
    gpu: int,
    shard: str = "",
) -> Dict[str, Dict[str, Any]]:
    t0 = time.time()
    cons_root = out_root / "phases/consensus_work"
    pb_pre_root = out_root / "phases/eval_pb_pre"
    ptx_dir = out_root / "phases/protenix_v2"
    pred_agro_dir = out_root / "predictions/agrodock"
    pred_abl_dir = out_root / "ablation_tiers"
    for d in (cons_root, pb_pre_root, ptx_dir, pred_agro_dir, pred_abl_dir):
        d.mkdir(parents=True, exist_ok=True)

    nat_state = _run_native_rule_d_and_tier(systems, out_root)
    bz_root = out_root / "phases/boltz2_clean"
    dd_res_dir = out_root / "phases/diffdock_clean/results"

    bz_map: Dict[str, Dict[str, Any]] = {}
    dd_map: Dict[str, Tuple[str, Optional[float]]] = {}
    ptx_eligible: Dict[str, Tuple[str, str, Path, str]] = {}

    for item in systems:
        cid = item["case_id"]
        clean_rec = Path(item["clean_receptor"])
        start_sdf = Path(item["start_sdf"])
        st = nat_state[cid]

        bz_meta_p = bz_root / cid / "boltz2_pred.json"
        bz_meta = json.loads(bz_meta_p.read_text(encoding="utf-8")) if bz_meta_p.is_file() else {"ok": False, "sdf_path": "", "iptm": 0.0}
        bz_map[cid] = bz_meta
        bz_sdf = Path(bz_meta["sdf_path"]).read_text(errors="replace") if bz_meta.get("sdf_path") and Path(bz_meta["sdf_path"]).is_file() else ""
        bz_iptm = float(bz_meta.get("iptm") or 0.0)
        bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
        if not bz_rec_p.is_file():
            bz_rec_p = clean_rec

        dd_cdir = dd_res_dir / cid
        dd_r1 = dd_cdir / "rank1.sdf"
        dd_sdf = dd_r1.read_text(errors="replace") if dd_r1.is_file() else ""
        dd_conf = None
        if dd_cdir.is_dir():
            for fp in sorted(dd_cdir.glob("rank1_confidence*.sdf")):
                m = re.search(r"confidence(-?\d+(?:\.\d+)?)", fp.name)
                if m:
                    dd_conf = float(m.group(1))
                    break
        dd_map[cid] = (dd_sdf, dd_conf)

        bz_pb_valid, _ = _eval_pb_cached_detail(bz_rec_p, bz_sdf, start_sdf, pb_pre_root / cid / "bz")
        nat_pb_valid, _ = _eval_pb_cached_detail(clean_rec, st["cur_sdf"], start_sdf, pb_pre_root / cid / "nat")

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
        if ptx_needed:
            ch, n_res, seq = _pick_proximal_protein_chain(clean_rec, bz_sdf)
            if n_res <= 800 and seq and st["declared"]:
                ptx_eligible[cid] = (ch, seq, clean_rec, st["declared"])

    ptx_outputs: Dict[str, Tuple[Optional[str], Optional[float], bool, str, Optional[float]]] = {}
    if ptx_eligible:
        print(f"[Phase Protenix] Eligible subset: {len(ptx_eligible)} systems", flush=True)
        need_msa = [(cid, v[1]) for cid, v in ptx_eligible.items() if not (ptx_dir / f"{cid}_ptx.json").is_file()]
        msa_map = _batch_fetch_mmseqs2_msas(need_msa, ptx_dir) if need_msa else {}

        elig_items = [{"case_id": k, "val": v} for k, v in ptx_eligible.items()]
        run_items = _select_shard(elig_items, shard, mode="even_odd") if shard else elig_items
        for idx_p, rec in enumerate(run_items, 1):
            cid = rec["case_id"]
            ch, _, clean_rec, smi = rec["val"]
            p_meta = ptx_dir / f"{cid}_ptx.json"
            if p_meta.is_file():
                continue
            print(f"[Phase Protenix GPU{gpu} {idx_p:02d}/{len(run_items)}] {cid}...", flush=True)
            t_p = time.time()
            adapter = ProtenixDockingAdapter(ptx_dir / cid / "work")
            cfg = DockingConfig(center_x=0.0, center_y=0.0, center_z=0.0, size_x=30.0, size_y=30.0, size_z=30.0, system_class="joint_prediction")
            msa_p = msa_map.get(cid)
            if not msa_p or not msa_p.is_file():
                _atomic_write_json(p_meta, {"ok": False, "reason": "no_msa", "wall_s": round(time.time() - t_p, 2)})
                continue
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
                    continue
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

        if shard:
            print(f"[Phase Protenix GPU{gpu} shard={shard}] Done Protenix slice ({len(run_items)} items).", flush=True)
            return {}

        for cid in ptx_eligible:
            p_meta = ptx_dir / f"{cid}_ptx.json"
            if p_meta.is_file():
                pm = json.loads(p_meta.read_text(encoding="utf-8"))
                sdf_f = Path(str(pm.get("sdf_path") or ""))
                ptx_outputs[cid] = (
                    sdf_f.read_text(errors="replace") if pm.get("ok") and sdf_f.is_file() else None,
                    pm.get("conf"),
                    bool(pm.get("pb_valid", False)),
                    str(pm.get("rec_path") or ""),
                    pm.get("wall_s"),
                )

    frozen_records: Dict[str, Dict[str, Any]] = {}
    ng_tmp_root = pred_abl_dir / "naive_gnina_tmp"
    ng_tmp_root.mkdir(parents=True, exist_ok=True)
    for item in systems:
        cid = item["case_id"]
        clean_rec = Path(item["clean_receptor"])
        st = nat_state[cid]
        bz_meta = bz_map[cid]
        bz_sdf = Path(bz_meta["sdf_path"]).read_text(errors="replace") if bz_meta.get("sdf_path") and Path(bz_meta["sdf_path"]).is_file() else ""
        bz_rec_p = Path(str(bz_meta.get("rec_path") or clean_rec))
        if not bz_rec_p.is_file():
            bz_rec_p = clean_rec
        dd_sdf, dd_conf = dd_map[cid]
        ptx_sdf, ptx_conf, ptx_pb, ptx_rec_path, ptx_wall = ptx_outputs.get(cid, (None, None, False, "", None))

        # 1. Deployment tier: AgroDock-Standard (three-paradigm without Protenix)
        studio_res = _arbitrate_single_case(
            cid, item, st, bz_meta, dd_sdf, dd_conf, None, None, False,
            cons_root, pb_pre_root, gpu, tag_suffix="studio_tri",
        )
        # 2. Full stack: AgroDock (four-paradigm consensus arbitration)
        agro_res = _arbitrate_single_case(
            cid, item, st, bz_meta, dd_sdf, dd_conf, ptx_sdf, ptx_conf, ptx_pb,
            cons_root, pb_pre_root, gpu, tag_suffix="final_quad",
        )

        # 3. Isolated naive-hybrid baseline variants
        cascade_order = [("boltz2", bz_sdf), ("protenix", ptx_sdf or ""), ("diffdock", dd_sdf), ("native", st["cur_sdf"])]
        nc_src, nc_sdf = next(((k, v) for k, v in cascade_order if v and mol_from_sdf(v) is not None), ("none", ""))

        pool = [("native", st["cur_sdf"]), ("boltz2", bz_sdf), ("diffdock", dd_sdf), ("protenix", ptx_sdf or "")]
        best_ng = ("none", "", -1.0)
        ng_tmp = ng_tmp_root / cid
        ng_tmp.mkdir(parents=True, exist_ok=True)
        for eng_k, cand_sdf in pool:
            if not cand_sdf or mol_from_sdf(cand_sdf) is None:
                continue
            cand_p = ng_tmp / f"cand_{eng_k}.sdf"
            if not cand_p.is_file():
                cand_p.write_text(_extract_first_sdf(cand_sdf), encoding="utf-8")
            sc_p = ng_tmp / f"sc_{eng_k}.json"
            if sc_p.is_file():
                sc = json.loads(sc_p.read_text(encoding="utf-8"))
            else:
                sc = _gnina_score_only(clean_rec, cand_p)
                _atomic_write_json(sc_p, sc)
            cscore = float(sc.get("cnnscore")) if sc.get("cnnscore") is not None else -0.5
            if cscore > best_ng[2]:
                best_ng = (eng_k, cand_sdf, cscore)
        ng_src, ng_sdf, _ = best_ng

        (pred_agro_dir / cid).mkdir(parents=True, exist_ok=True)
        (pred_agro_dir / cid / "top1_selected.sdf").write_text(agro_res["sdf"] or "", encoding="utf-8")

        frozen_records[cid] = {
            "native_raw_sdf": st["orig_sdf"],
            "native_rule_d_sdf": st["cur_sdf"],
            "studio_tri_sdf": studio_res["sdf"],
            "studio_tri_receptor_mode": studio_res.get("receptor_mode", "crystal"),
            "agrodock_sdf": agro_res["sdf"],
            "agrodock_receptor_mode": agro_res.get("receptor_mode", "crystal"),
            "boltz2_sdf": bz_sdf,
            "boltz2_rec_path": str(bz_rec_p),
            "diffdock_sdf": dd_sdf,
            "protenix_sdf": ptx_sdf or "",
            "protenix_rec_path": ptx_rec_path,
            "naive_cascade_sdf": nc_sdf,
            "naive_cascade_source": nc_src,
            "naive_gnina_sdf": ng_sdf,
            "naive_gnina_source": ng_src,
            "source": agro_res["source"],
            "reason": agro_res["reason"],
            "evidence_tier": agro_res["evidence_tier"],
            "admitted": agro_res["admitted"],
            "div_action": agro_res["div_action"],
            "consensus_engines": agro_res["consensus_engines"],
            "rule_d_promoted": st["rule_d_promoted"],
            "protenix_evaluated": cid in ptx_eligible,
            "protenix_used": ptx_sdf is not None,
            "protenix_pb_valid": ptx_pb if cid in ptx_outputs else None,
            "native_wall_s": st.get("native_wall_s"),
            "boltz2_wall_s": bz_meta.get("wall_s"),
            "protenix_wall_s": ptx_wall,
        }

    _atomic_write_json(out_root / "phases/frozen_records.json", frozen_records)
    print(f"[Phase Freeze] Frozen {len(frozen_records)} cases ({round(time.time() - t0, 1)}s)", flush=True)
    return frozen_records


def _calc_min_copy_rmsd(pred_sdf_blk: str, ref_mols: List[Chem.Mol]) -> Optional[float]:
    if not pred_sdf_blk or not ref_mols:
        return None
    pm = mol_from_sdf(_extract_first_sdf(pred_sdf_blk))
    if pm is None:
        return None
    _strip_resonant_p_s_chirality(pm)
    best: Optional[float] = None
    for rm in ref_mols:
        rm_c = Chem.Mol(rm)
        _strip_resonant_p_s_chirality(rm_c)
        r = receptor_frame_rmsd_mols(pm, rm_c, allow_mcs=False, use_chirality=True)
        if r is not None:
            val = float(r.rmsd)
            if best is None or val < best:
                best = val
    return round(best, 4) if best is not None else None


def _eval_pb_worker(task: Tuple[str, str, str, str]) -> Tuple[str, bool, List[str]]:
    rec_s, sdf_blk, start_s, work_s = task
    pv, fr = _eval_pb_cached_detail(Path(rec_s), sdf_blk, Path(start_s), Path(work_s))
    return work_s, pv, fr


def _bootstrap_ci(flags: List[bool], n_boot: int = 10000, seed: int = 2026) -> List[float]:
    if not flags:
        return [0.0, 0.0]
    arr = np.asarray(flags, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 1), round(float(hi), 1)]


def _exact_mcnemar(a_hits: List[bool], b_hits: List[bool]) -> Dict[str, Any]:
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if (not a) and b)
    n_disc = a_only + b_only
    p_val = float(binomtest(a_only, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"agro_only": a_only, "baseline_only": b_only, "n_discordant": n_disc, "exact_p": round(p_val, 6)}


def _summarize_slice(rows: List[Dict[str, Any]], title: str, methods: List[Tuple[str, str]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"title": title, "n": 0, "methods": {}}
    agro_hits = [bool(r["agrodock_hit"]) for r in rows]
    metrics: Dict[str, Any] = {}
    mcnemar: Dict[str, Any] = {}
    for mk, label in methods:
        rmsds = [float(r[f"{mk}_rmsd"]) for r in rows if r.get(f"{mk}_rmsd") is not None]
        eval_rows_mk = [r for r in rows if r.get(f"{mk}_rmsd") is not None]
        n_eval = len(eval_rows_mk)
        r2 = [bool(r.get(f"{mk}_rmsd") is not None and float(r[f"{mk}_rmsd"]) < 2.0) for r in rows]
        pbs = [bool(r.get(f"{mk}_pb")) for r in rows]
        hits = [bool(r.get(f"{mk}_hit")) for r in rows]
        hits_eval = [bool(r.get(f"{mk}_hit")) for r in eval_rows_mk]
        c_r2, c_pb, c_hit = sum(r2), sum(pbs), sum(hits)
        metrics[mk] = {
            "label": label,
            "n_total": n,
            "evaluated_n": n_eval,
            "coverage_pct": round(100.0 * n_eval / n, 1),
            "rmsd_lt_2_n": c_r2,
            "rmsd_lt_2_pct": round(100.0 * c_r2 / n, 1),
            "pb_valid_n": c_pb,
            "pb_valid_pct": round(100.0 * c_pb / n, 1),
            "pb_valid_on_evaluated_pct": round(100.0 * sum(1 for r in eval_rows_mk if r.get(f"{mk}_pb")) / max(1, n_eval), 1),
            "top1_hit_n": c_hit,
            "top1_hit_pct": round(100.0 * c_hit / n, 1),
            "top1_hit_on_evaluated_pct": round(100.0 * sum(hits_eval) / max(1, n_eval), 1) if n_eval else 0.0,
            "top1_hit_ci95_pct": _bootstrap_ci(hits),
            "median_rmsd": round(float(np.median(rmsds)), 3) if rmsds else None,
        }
        if mk != "agrodock":
            mcnemar[mk] = _exact_mcnemar(agro_hits, hits)
    return {"title": title, "n": n, "methods": metrics, "mcnemar_agrodock_vs": mcnemar}


def phase_evaluate(systems: List[Dict[str, Any]], md: Dict[str, Any], out_root: Path, dataset: str, t0: float) -> Dict[str, Any]:
    frozen_p = out_root / "phases/frozen_records.json"
    if not frozen_p.is_file():
        raise RuntimeError(f"Missing frozen records: {frozen_p}")
    frozen = json.loads(frozen_p.read_text(encoding="utf-8"))

    vina_root = out_root / "phases/vina"
    gnina_root = out_root / "phases/st_gnina"
    itf_root = out_root / "phases/interformer/top1"
    eval_pb_dir = out_root / "phases/eval_pb"

    # Parallel PoseBusters physical validity verification
    pb_tasks: List[Tuple[str, str, str, str]] = []
    per_case_data: Dict[str, Dict[str, Any]] = {}
    for item in systems:
        cid = item["case_id"]
        clean_rec = Path(item["clean_receptor"])
        start_sdf = Path(item["start_sdf"])
        fr = frozen[cid]
        bz_rec_p = Path(str(fr.get("boltz2_rec_path") or clean_rec))
        if not bz_rec_p.is_file():
            bz_rec_p = clean_rec
        ptx_rec_p = Path(str(fr.get("protenix_rec_path") or clean_rec))
        if not ptx_rec_p.is_file():
            ptx_rec_p = clean_rec

        def _rec_for_src(src_tag: str) -> str:
            if src_tag == "boltz2":
                return str(bz_rec_p)
            if src_tag == "protenix":
                return str(ptx_rec_p)
            return str(clean_rec)

        def _rec_for_mode(mode_tag: str) -> str:
            if mode_tag == "boltz2_holo":
                return str(bz_rec_p)
            if mode_tag == "protenix_holo":
                return str(ptx_rec_p)
            return str(clean_rec)

        vina_sdf_p = vina_root / cid / "vina_top1.sdf"
        gnina_sdf_p = gnina_root / cid / "gnina_top1.sdf"
        itf_sdf_p = itf_root / f"{cid}.sdf"
        sdfs = {
            "autodock_vina": (str(clean_rec), vina_sdf_p.read_text(errors="replace") if vina_sdf_p.is_file() else ""),
            "st_gnina": (str(clean_rec), gnina_sdf_p.read_text(errors="replace") if gnina_sdf_p.is_file() else ""),
            "diffdock": (str(clean_rec), fr.get("diffdock_sdf") or ""),
            "interformer": (str(clean_rec), itf_sdf_p.read_text(errors="replace") if itf_sdf_p.is_file() else ""),
            "boltz2": (str(bz_rec_p), fr.get("boltz2_sdf") or ""),
            "protenix": (str(ptx_rec_p), fr.get("protenix_sdf") or ""),
            "agrodock": (_rec_for_mode(str(fr.get("agrodock_receptor_mode") or "crystal")), fr.get("agrodock_sdf") or ""),
            # Internal ablation variants
            "native_raw": (str(clean_rec), fr.get("native_raw_sdf") or ""),
            "native_rule_d": (str(clean_rec), fr.get("native_rule_d_sdf") or ""),
            "studio_tri": (_rec_for_mode(str(fr.get("studio_tri_receptor_mode") or "crystal")), fr.get("studio_tri_sdf") or ""),
            "naive_cascade": (_rec_for_src(str(fr.get("naive_cascade_source") or "")), fr.get("naive_cascade_sdf") or ""),
            "naive_gnina": (_rec_for_src(str(fr.get("naive_gnina_source") or "")), fr.get("naive_gnina_sdf") or ""),
        }
        per_case_data[cid] = sdfs
        for mk, (rec_s, sdf_blk) in sdfs.items():
            pb_tasks.append((rec_s, sdf_blk, str(start_sdf), str(eval_pb_dir / cid / mk)))

    pb_results: Dict[str, Tuple[bool, List[str]]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for work_s, pv, flist in ex.map(_eval_pb_worker, pb_tasks):
            pb_results[work_s] = (pv, flist)

    eval_rows: List[Dict[str, Any]] = []
    for item in systems:
        cid = item["case_id"]
        fr = frozen[cid]
        ref_p = Path(str(item["reference_copies_sdf"]))
        ref_mols = [m for m in Chem.SDMolSupplier(str(ref_p), removeHs=True, sanitize=True) if m is not None]
        sdfs = per_case_data[cid]

        row: Dict[str, Any] = {
            "case_id": cid,
            "pdb_id": item["pdb_id"],
            "n_chains": item.get("n_chains"),
            "n_res": item.get("n_res"),
            "chain_bucket": item.get("chain_bucket"),
            "raw_cofactor_family": item.get("raw_cofactor_family"),
            "rot_bucket": item.get("rot_bucket"),
            "domain": item.get("domain"),
            "challenges": item.get("challenges"),
            "is_apo": item.get("is_apo"),
            "is_seq_unseen_30pct": item.get("is_seq_unseen_30pct"),
            "is_seq_unseen_40pct": item.get("is_seq_unseen_40pct"),
            "max_seqid_vs_prior_pct": item.get("max_seqid_vs_prior_pct") or item.get("max_seqid_vs_general_bench_pct"),
            "source": fr["source"],
            "reason": fr["reason"],
            "admitted": fr["admitted"],
            "evidence_tier": fr["evidence_tier"],
            "consensus_engines": fr["consensus_engines"],
            "rule_d_promoted": fr["rule_d_promoted"],
            "protenix_evaluated": fr["protenix_evaluated"],
            "protenix_used": fr["protenix_used"],
            "native_wall_s": fr.get("native_wall_s"),
            "boltz2_wall_s": fr.get("boltz2_wall_s"),
            "protenix_wall_s": fr.get("protenix_wall_s"),
        }
        for mk, (_, sdf_blk) in sdfs.items():
            rmsd = _calc_min_copy_rmsd(sdf_blk, ref_mols)
            pv, flist = pb_results[str(eval_pb_dir / cid / mk)]
            row[f"{mk}_rmsd"] = rmsd
            row[f"{mk}_pb"] = pv
            row[f"{mk}_pb_failed_rules"] = flist
            row[f"{mk}_hit"] = bool(rmsd is not None and rmsd < 2.0 and pv)
        eval_rows.append(row)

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
        ("native_raw", "AgroDock-Fast (Single-Engine Base)"),
        ("native_rule_d", "AgroDock + Rule D"),
        ("studio_tri", "AgroDock-Standard (Tri-Paradigm)"),
        ("naive_cascade", "Naive Cofold Cascade"),
        ("naive_gnina", "Naive GNINA-CNN Rescore"),
        ("agrodock", "AgroDock-Pro (Quad-Paradigm)"),
    ]

    slices: Dict[str, Any] = {
        "all": _summarize_slice(eval_rows, f"{dataset} Full Blind Set (n={len(eval_rows)})", main_methods),
    }
    if dataset == "pb_unseen160":
        slices["seq_lt_30"] = _summarize_slice([r for r in eval_rows if r.get("is_seq_unseen_30pct")], "Sequence Identity < 30%", main_methods)
        slices["seq_lt_40"] = _summarize_slice([r for r in eval_rows if r.get("is_seq_unseen_40pct")], "Sequence Identity < 40%", main_methods)
        slices["single_chain"] = _summarize_slice([r for r in eval_rows if r.get("chain_bucket") == "single"], "Single-Chain", main_methods)
        slices["multi_chain"] = _summarize_slice([r for r in eval_rows if r.get("chain_bucket") == "multi"], "Multi-Chain", main_methods)
        slices["cofactor"] = _summarize_slice([r for r in eval_rows if r.get("raw_cofactor_family") == "cof"], "Cofactor-Bearing", main_methods)
        slices["no_cofactor"] = _summarize_slice([r for r in eval_rows if r.get("raw_cofactor_family") == "nocof"], "No Cofactor", main_methods)
        slices["rigid_le4"] = _summarize_slice([r for r in eval_rows if r.get("rot_bucket") == "rigid(<=4)"], "Rigid (<=4 rot)", main_methods)
        slices["med_5_9"] = _summarize_slice([r for r in eval_rows if r.get("rot_bucket") == "med(5-9)"], "Medium (5-9 rot)", main_methods)
        slices["flex_ge10"] = _summarize_slice([r for r in eval_rows if r.get("rot_bucket") == "flex(>=10)"], "Flexible (>=10 rot)", main_methods)
    else:
        for dom in ("herbicide", "fungicide", "insecticide", "phytohormone", "forestry_detox"):
            slices[f"domain_{dom}"] = _summarize_slice([r for r in eval_rows if r.get("domain") == dom], f"Domain: {dom}", main_methods)
        for ch in ("metal_heme", "cofactor_ternary", "conserved_water_bridge", "apo_holo_induced_fit", "membrane_channel"):
            slices[f"challenge_{ch}"] = _summarize_slice(
                [r for r in eval_rows if ch in (r.get("challenges") or [])],
                f"Challenge: {ch}",
                main_methods,
            )
        slices["holo_only"] = _summarize_slice([r for r in eval_rows if not r.get("is_apo")], "Holo Crystal", main_methods)
        slices["apo_only"] = _summarize_slice([r for r in eval_rows if r.get("is_apo")], "Apo-Holo Induced Fit", main_methods)

    pb_rules_summary: Dict[str, Dict[str, int]] = {}
    for mk, _ in main_methods:
        ctr = Counter()
        for r in eval_rows:
            for rule in (r.get(f"{mk}_pb_failed_rules") or []):
                ctr[str(rule)] += 1
        pb_rules_summary[mk] = dict(ctr.most_common(12))

    summary = {
        "schema": f"final-eval-{dataset}-v1",
        "dataset": dataset,
        "manifest_sha256": md.get("manifest_sha256"),
        "n_evaluated": len(eval_rows),
        "wall_s": round(time.time() - t0, 2),
        "main_slices": slices,
        "ablation_and_tiers_isolated": {
            "all": _summarize_slice(eval_rows, f"{dataset} Internal Ablation & Tiers", ablation_methods),
        },
        "source_breakdown": dict(Counter(str(r.get("source") or "unknown") for r in eval_rows)),
        "pb_failed_rules_breakdown": pb_rules_summary,
    }
    _atomic_write_json(out_root / f"{dataset}_summary.json", summary)
    _atomic_write_json(out_root / f"{dataset}_rows.json", {"rows": eval_rows})
    print(f"[Evaluate Done] {dataset} (n={len(eval_rows)}) -> {out_root / f'{dataset}_summary.json'}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified blind pose docking evaluation engine")
    ap.add_argument("--dataset", choices=("pb_unseen160", "agrobench_pose"), required=True)
    ap.add_argument(
        "--phase",
        choices=("native", "sync_p1", "vina", "st_gnina", "diffdock", "interformer", "boltz2", "protenix_and_freeze", "evaluate", "all"),
        default="all",
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--server-subdir", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vina-workers", type=int, default=4)
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()

    _verify_freeze_manifest()
    gpu = int(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out_root = Path(args.out_root) if args.out_root else (AGRO_V1 / "final_eval_outputs" / args.dataset)
    _check_out_root(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    srv_sub = args.server_subdir or f"server_gpu{gpu}"

    t0 = time.time()
    md, systems, clean_map = _load_systems(args.dataset, int(args.limit))
    print(f"=== [{args.dataset}] phase={args.phase} n={len(systems)} gpu={gpu} shard={args.shard or 'full'} out={out_root} ===", flush=True)

    ph = args.phase
    if ph == "native":
        phase_native(
            systems, out_root, dataset=args.dataset, port=int(args.port), gpu=gpu,
            server_subdir=srv_sub, shard=args.shard, write_p1_centers=(not bool(args.shard)),
        )
    elif ph == "sync_p1":
        phase_native(
            systems, out_root, dataset=args.dataset, port=int(args.port), gpu=gpu,
            server_subdir=srv_sub, shard="", write_p1_centers=True,
        )
    elif ph == "vina":
        phase_vina(systems, _load_p1_centers(systems, out_root), out_root, workers=int(args.vina_workers))
    elif ph == "st_gnina":
        phase_st_gnina(systems, _load_p1_centers(systems, out_root), out_root, gpu=gpu)
    elif ph == "diffdock":
        phase_diffdock(systems, out_root, gpu=gpu)
    elif ph == "interformer":
        phase_interformer(systems, clean_map, _load_p1_centers(systems, out_root), out_root, dataset=args.dataset, gpu=gpu)
    elif ph == "boltz2":
        phase_boltz2(systems, clean_map, out_root, gpu=gpu, shard=args.shard)
    elif ph == "protenix_and_freeze":
        phase_protenix_and_freeze(systems, out_root, gpu=gpu, shard=args.shard)
    elif ph == "evaluate":
        phase_evaluate(systems, md, out_root, dataset=args.dataset, t0=t0)
    elif ph == "all":
        _, p1 = phase_native(systems, out_root, dataset=args.dataset, port=int(args.port), gpu=gpu, server_subdir=srv_sub, shard="", write_p1_centers=True)
        phase_vina(systems, p1, out_root, workers=int(args.vina_workers))
        phase_st_gnina(systems, p1, out_root, gpu=gpu)
        phase_diffdock(systems, out_root, gpu=gpu)
        phase_interformer(systems, clean_map, p1, out_root, dataset=args.dataset, gpu=gpu)
        phase_boltz2(systems, clean_map, out_root, gpu=gpu, shard="")
        phase_protenix_and_freeze(systems, out_root, gpu=gpu, shard="")
        phase_evaluate(systems, md, out_root, dataset=args.dataset, t0=t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
