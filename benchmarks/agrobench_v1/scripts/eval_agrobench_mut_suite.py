#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end evaluation script for AgroBench-Mut v1.0 (264 mutation pairs)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.analysis.virtual_mutation import (  # noqa: E402
    compute_calibrated_mutation_scores,
    evaluate_in_place_perturbation,
)
from eval_helpers import (  # noqa: E402
    BOLTZ_BIN,
    BOLTZ_CACHE,
    _build_boltz2_aff_yaml,
    _ligand_centroid,
    _parse_boltz2_out_to_meta,
)
from eval_helpers import _select_shard  # noqa: E402
from eval_helpers import AA3TO1, _crop_pocket_for_interformer  # noqa: E402
from eval_helpers import PYR1_QUANT_NM, _y_label  # noqa: E402
from eval_helpers import (  # noqa: E402
    _score_gnina_so_cpu,
    _score_vina_cpu,
)

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
MUT_MANIFEST = AGRO_V1 / "manifests/agrobench_mut_manifest.json"
INTERFORMER_REPO = REPO_ROOT / "external/Interformer"
INTERFORMER_PY = Path(os.environ.get("AGRODOCK_INTERFORMER_PYTHON", sys.executable))
ESMFOLD_PY = Path(os.environ.get("AGRODOCK_ESMFOLD_PYTHON", sys.executable))

READONLY_FORBIDDEN = [
    REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2",
    REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120",
    REPO_ROOT / "benchmarks/outputs/mut_ext_panels",
    REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142",
]

MAIN_METHODS: List[Tuple[str, str]] = [
    ("autodock_vina_so", "AutoDock Vina (score-only)"),
    ("autodock_vina_rd", "AutoDock Vina (redock)"),
    ("gnina_vinardo", "Standalone GNINA (Vinardo)"),
    ("gnina_cnnscore", "Standalone GNINA (CNNscore)"),
    ("gnina_cnnaffinity", "Standalone GNINA (CNNaffinity)"),
    ("interformer", "InterFormer (v0.2_affinity)"),
    ("boltz2_aff", "Boltz-2 Affinity Head"),
    ("esm2_650m", "ESM-2 650M (-ΔlogP)"),
    ("openmm_mmgbsa", "OpenMM MM/GBSA (In-place)"),
    ("agrodock", "AgroDock"),
]

ABLATION_METHODS: List[Tuple[str, str]] = [
    ("openmm_mmgbsa", "In-place MM/GBSA"),
    ("abl_no_boltz2_aff", "w/o ipTM-Gated Cofold Affinity"),
    ("abl_no_cnn", "w/o GNINA 3D-CNN Term"),
    ("abl_no_vinardo", "w/o Vinardo Force-Field Term"),
    ("abl_no_mmgbsa", "w/o OpenMM MM/GBSA Term"),
    ("abl_no_catalytic_axis", "Binding Axis Only (w/o Evo Micro-Adj)"),
    ("agrodock", "AgroDock Full Calibrated Multi-Axis"),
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
        assert _sha256_file(p) == expected, f"Frozen module SHA-256 mismatch: {fp}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")[:140] or "pair"


def _node_sha_key(pdb_p: Path, sdf_p: Path) -> str:
    return hashlib.sha256(f"{_sha256_file(pdb_p)}|{_sha256_file(sdf_p)}".encode("utf-8")).hexdigest()[:24]


def _load_mut_cases(limit: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    md = json.loads(MUT_MANIFEST.read_text(encoding="utf-8"))
    cases = list(md.get("cases") or [])
    if limit > 0:
        cases = cases[:limit]
    return md, cases


# ==============================================================================
# Stage 1: Per-pair AgroDock mutation inference and feature extraction
# ==============================================================================
def _load_boltz2_pair_features(out_root: Path, c: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Read cached Boltz-2 affinity delta (mut - wt) and minimum ligand_iptm confidence."""
    spid = _safe_name(c["pair_id"])
    bdir = out_root / "boltz2"
    pair_p = bdir / "pairs" / f"{spid}.json"
    nodes_dir = bdir / "nodes"
    bz_aff: Optional[float] = None
    min_iptm: Optional[float] = None
    if pair_p.is_file():
        try:
            pd = json.loads(pair_p.read_text(encoding="utf-8"))
            if pd.get("boltz2_aff") is not None:
                bz_aff = float(pd["boltz2_aff"])
            if pd.get("min_ligand_iptm") is not None:
                min_iptm = float(pd["min_ligand_iptm"])
        except Exception:
            pass
    if bz_aff is None or min_iptm is None:
        try:
            pose_p = Path(c["wt_pose_sdf"])
            wh = _node_sha_key(Path(c["wt_pdb"]), pose_p)[:16]
            mh = _node_sha_key(Path(c["mut_pdb"]), pose_p)[:16]
            wp = nodes_dir / wh / "boltz2_aff_result.json"
            mp = nodes_dir / mh / "boltz2_aff_result.json"
            if wp.is_file() and mp.is_file():
                wd = json.loads(wp.read_text(encoding="utf-8"))
                md = json.loads(mp.read_text(encoding="utf-8"))
                if wd.get("ok") and md.get("ok"):
                    if bz_aff is None and wd.get("affinity_pred_value") is not None and md.get("affinity_pred_value") is not None:
                        bz_aff = round(float(md["affinity_pred_value"]) - float(wd["affinity_pred_value"]), 4)
                    if min_iptm is None and wd.get("ligand_iptm") is not None and md.get("ligand_iptm") is not None:
                        min_iptm = round(min(float(wd["ligand_iptm"]), float(md["ligand_iptm"])), 4)
        except Exception:
            pass
    return bz_aff, min_iptm


def phase_agrodock(cases: List[Dict[str, Any]], out_root: Path, gpu: int, shard: str) -> None:
    per_dir = out_root / "agrodock_per_case"
    per_dir.mkdir(parents=True, exist_ok=True)
    target_cases = _select_shard(cases, shard, mode="even_odd") if shard else cases

    for idx, c in enumerate(target_cases, 1):
        pid = c["pair_id"]
        spid = _safe_name(pid)
        cdir = per_dir / spid
        res_p = cdir / "agrodock_result.json"
        if res_p.is_file():
            try:
                prev = json.loads(res_p.read_text(encoding="utf-8"))
                if prev.get("ok") and prev.get("integrated_disruption_score") is not None:
                    continue
            except Exception:
                pass

        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            wt_pose_txt = Path(c["wt_pose_sdf"]).read_text(encoding="utf-8")
            bz_aff, min_iptm = _load_boltz2_pair_features(out_root, c)
            pert = evaluate_in_place_perturbation(
                c["wt_pdb"],
                c["mut_pdb"],
                wt_pose_txt,
                c["specs"],
                work_dir=cdir / "pert_work",
                allow_local_ifd=False,
                device_index=str(int(gpu)),
                enable_xtb_rescore=False,
                enable_symmetric_local_redock=False,
                enable_catalytic_axis=True,
                auto_membrane_dielectric=True,
                esm2_device="cpu",
                cofold_affinity_ddg=bz_aff,
                cofold_min_iptm=min_iptm,
            )
            mm_in = pert.get("mmgbsa_energy_decomposition") or {}
            mm_ifd = pert.get("mmgbsa_ifd_decomposition") or {}
            sym_rd = pert.get("symmetric_local_redock") or {}
            amp = pert.get("agro_mutation_prediction") or {}
            bc = amp.get("binding_components") or {}
            ce = amp.get("catalytic_evolution_axis") or {}

            out_obj = {
                "ok": True,
                "pair_id": pid,
                "integrated_disruption_score": pert.get("integrated_disruption_score"),
                "binding_axis_ddg_kcal": pert.get("binding_axis_ddg_kcal"),
                "delta_vinardo_kcal": pert.get("delta_vinardo_kcal"),
                "ddg_cnnaff_kcal": pert.get("ddg_cnnaff_kcal"),
                "d_cnnaff_pk": bc.get("d_cnnaff_pk"),
                "delta_cnnscore": pert.get("delta_cnnscore"),
                "ddg_inplace_kcal": mm_in.get("ddg_mmgbsa_kcal"),
                "cofold_affinity_ddg": bz_aff,
                "cofold_min_iptm": min_iptm,
                "wt_target_min_dist_A": pert.get("wt_target_min_dist_angstrom"),
                "mutant_target_min_dist_A": pert.get("mutant_target_min_dist_angstrom"),
                "shell_tier": amp.get("shell_tier"),
                "ddg_ifd_mmgbsa_kcal": mm_ifd.get("ddg_ifd_mmgbsa_kcal"),
                "ddg_xtb_kcal": pert.get("ddg_xtb_kcal"),
                "xtb_strict_domain_applied": bool(bc.get("xtb_strict_domain_applied")),
                "ddg_sym_local_redock_kcal": sym_rd.get("ddg_sym_local_redock_kcal") if sym_rd.get("available") else None,
                "solvent_dielectric_used": pert.get("solvent_dielectric_used"),
                "catalytic_geom_disrupted": bool(ce.get("catalytic_geom_disrupted")),
                "catalytic_risk_score": ce.get("catalytic_risk_score"),
                "esm2_neg_llr_axis": ce.get("esm2_neg_llr"),
                "mechanism_classification": pert.get("mechanism_classification"),
                "wall_s": round(time.time() - t0, 2),
            }
        except Exception as exc:
            out_obj = {"ok": False, "pair_id": pid, "error": repr(exc), "wall_s": round(time.time() - t0, 2)}
        _atomic_write_json(res_p, out_obj)
        if idx % 10 == 0 or idx == len(target_cases) or not out_obj.get("ok"):
            print(
                f"[Mut AgroDock GPU{gpu} {idx:03d}/{len(target_cases)}] {pid} -> ok={out_obj.get('ok')} "
                f"score={out_obj.get('integrated_disruption_score')} diel={out_obj.get('solvent_dielectric_used')} ({out_obj['wall_s']}s)",
                flush=True,
            )


# ==============================================================================
# Stage 2: Content-hashed CPU AutoDock Vina and Standalone GNINA
# ==============================================================================
def _vg_node_worker(task: Tuple[str, str, str, List[float], str]) -> Tuple[str, Dict[str, Any]]:
    key, pdb_s, sdf_s, ctr, cache_dir_s = task
    cp = Path(cache_dir_s) / f"{key}.json"
    if cp.is_file():
        return key, json.loads(cp.read_text(encoding="utf-8"))
    pdb_p, sdf_p = Path(pdb_s), Path(sdf_s)
    res: Dict[str, Any] = {}
    res.update(_score_vina_cpu(pdb_p, sdf_p, ctr, cpu=4, with_redock=True))
    res.update(_score_gnina_so_cpu(pdb_p, sdf_p))
    _atomic_write_json(cp, res)
    return key, res


def phase_vina_gnina(cases: List[Dict[str, Any]], out_root: Path, workers: int = 4) -> None:
    vg_dir = out_root / "clean_vina_gnina"
    sha_dir = vg_dir / "sha_cache"
    pairs_dir = vg_dir / "pairs"
    sha_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    unique_tasks: Dict[str, Tuple[str, str, str, List[float], str]] = {}
    pair_keys: List[Tuple[str, str, str]] = []
    for c in cases:
        wt_p, mut_p, pose_p = Path(c["wt_pdb"]), Path(c["mut_pdb"]), Path(c["wt_pose_sdf"])
        wk = _node_sha_key(wt_p, pose_p)
        mk = _node_sha_key(mut_p, pose_p)
        pair_keys.append((c["pair_id"], wk, mk))
        if wk not in unique_tasks and not (sha_dir / f"{wk}.json").is_file():
            unique_tasks[wk] = (wk, str(wt_p), str(pose_p), _ligand_centroid(pose_p), str(sha_dir))
        if mk not in unique_tasks and not (sha_dir / f"{mk}.json").is_file():
            unique_tasks[mk] = (mk, str(mut_p), str(pose_p), _ligand_centroid(pose_p), str(sha_dir))

    print(f"[Mut Vina+GNINA CPU] Pending unique nodes: {len(unique_tasks)} (total pairs={len(cases)})", flush=True)
    if unique_tasks:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
            for idx, (k, _) in enumerate(ex.map(_vg_node_worker, list(unique_tasks.values())), 1):
                if idx % 30 == 0 or idx == len(unique_tasks):
                    print(f"[Mut Vina+GNINA CPU] Node {idx:03d}/{len(unique_tasks)} ({k})", flush=True)

    for pid, wk, mk in pair_keys:
        out_p = pairs_dir / f"{_safe_name(pid)}.json"
        if out_p.is_file():
            continue
        w_sc = json.loads((sha_dir / f"{wk}.json").read_text(encoding="utf-8"))
        m_sc = json.loads((sha_dir / f"{mk}.json").read_text(encoding="utf-8"))

        def _diff(k: str, neg: bool = False) -> Optional[float]:
            w, m = w_sc.get(k), m_sc.get(k)
            if w is None or m is None:
                return None
            return round((float(w) - float(m)) if neg else (float(m) - float(w)), 4)

        _atomic_write_json(out_p, {
            "autodock_vina_so": _diff("vina_score_only", neg=False),
            "autodock_vina_rd": _diff("vina_redock", neg=False),
            "gnina_vinardo": _diff("gnina_so_aff", neg=False),
            "gnina_cnnscore": _diff("gnina_so_cnn", neg=True),
            "gnina_cnnaffinity": _diff("gnina_so_pk", neg=True),
        })
    print(f"[Mut Vina+GNINA] Assembled {len(pair_keys)} pairs.", flush=True)


# ==============================================================================
# Phase 3: Content-hashed InterFormer affinity evaluation
# ==============================================================================
def _run_interformer_group_clean(
    work_root: Path,
    group_tag: str,
    nodes: List[Tuple[str, Path, Path]],
    gpu: int,
    strip_het: bool = False,
) -> Dict[str, Dict[str, Any]]:
    wroot = work_root / "work_batches" / f"{group_tag}{'_nohet' if strip_het else ''}"
    shutil.rmtree(wroot / "tmp_beta", ignore_errors=True)
    for d in ("pocket", "infer", "uff"):
        (wroot / d).mkdir(parents=True, exist_ok=True)

    csv_name = f"agro_mut_{group_tag}{'_nohet' if strip_het else ''}.csv"
    csv_p = wroot / csv_name
    rows_csv = []
    for nid, pdb_p, sdf_p in nodes:
        ctr = _ligand_centroid(sdf_p)
        _crop_pocket_for_interformer(pdb_p, ctr, wroot / "pocket" / f"{nid}_pocket.pdb", radius_A=12.0, strip_het=strip_het)
        sup = Chem.SDMolSupplier(str(sdf_p), removeHs=False, sanitize=False)
        mol = Chem.Mol(next(m for m in sup if m is not None))
        mol.SetProp("_Name", nid)
        wr = Chem.SDWriter(str(wroot / "infer" / f"{nid}_docked.sdf"))
        wr.write(mol)
        wr.close()
        rows_csv.append([nid, "7.0", nid])

    with open(csv_p, "w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh)
        cw.writerow(["Target", "pIC50", "Molecule ID"])
        cw.writerows(rows_csv)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)), PYTHONPATH=str(INTERFORMER_REPO / "interformer"))
    ens_csv = INTERFORMER_REPO / "result" / f"{csv_p.stem}_ensemble.csv"
    if ens_csv.is_file():
        ens_csv.unlink()
    proc = subprocess.run([
        str(INTERFORMER_PY), "inference.py",
        "-test_csv", str(csv_p),
        "-work_path", str(wroot),
        "-ligand_folder", "infer/",
        "-ensemble",
        "checkpoints/v0.2_affinity_model/model0",
        "checkpoints/v0.2_affinity_model/model1",
        "checkpoints/v0.2_affinity_model/model2",
        "checkpoints/v0.2_affinity_model/model3",
        "-use_ff_ligands", "",
        "-use_mid",
        "-gpus", "1",
        "-batch_size", "4",
        "-posfix", "*val_loss*",
        "--pose_sel", "True",
        "-debug",
    ], cwd=INTERFORMER_REPO, env=env, capture_output=True, text=True, timeout=900)

    parsed: Dict[str, Dict[str, Any]] = {}
    if proc.returncode == 0 and ens_csv.is_file():
        with open(ens_csv, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                tid = row["Target"]
                if tid not in parsed:
                    parsed[tid] = {
                        "pred_pIC50": float(row["pred_pIC50"]),
                        "pred_pose": float(row.get("pred_pose") or 0.0),
                        "het_stripped_fallback": strip_het,
                    }
    return parsed


def phase_interformer(cases: List[Dict[str, Any]], out_root: Path, gpu: int) -> None:
    idir = out_root / "interformer"
    node_cache_p = idir / "node_pic50_cache.json"
    node_cache: Dict[str, Dict[str, Any]] = json.loads(node_cache_p.read_text(encoding="utf-8")) if node_cache_p.is_file() else {}

    groups: Dict[str, List[Tuple[str, Path, Path]]] = {}
    seen_nids = set()
    pair_map: List[Tuple[Dict[str, Any], str, str]] = []

    for c in cases:
        wt_p, mut_p, pose_p = Path(c["wt_pdb"]), Path(c["mut_pdb"]), Path(c["wt_pose_sdf"])
        wk = "n" + _node_sha_key(wt_p, pose_p)[:16]
        mk = "n" + _node_sha_key(mut_p, pose_p)[:16]
        pair_map.append((c, wk, mk))
        g = re.sub(r"[^A-Za-z0-9_]", "_", str(c.get("target") or "tgt"))
        if wk not in node_cache and wk not in seen_nids:
            seen_nids.add(wk)
            groups.setdefault(g, []).append((wk, wt_p, pose_p))
        if mk not in node_cache and mk not in seen_nids:
            seen_nids.add(mk)
            groups.setdefault(g, []).append((mk, mut_p, pose_p))

    for g, nodes in sorted(groups.items()):
        print(f"[Mut InterFormer GPU{gpu}] group={g} pending_nodes={len(nodes)}...", flush=True)
        res = _run_interformer_group_clean(idir, g, nodes, gpu=gpu, strip_het=False)
        node_cache.update(res)
        missing = [n for n in nodes if n[0] not in res]
        if missing:
            print(f"[Mut InterFormer GPU{gpu}] group={g} retrying {len(missing)} nodes w/o HETATM...", flush=True)
            res2 = _run_interformer_group_clean(idir, g, missing, gpu=gpu, strip_het=True)
            node_cache.update(res2)
        _atomic_write_json(node_cache_p, node_cache)

    pairs_dir = idir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    ok_n = 0
    for c, wk, mk in pair_map:
        out_p = pairs_dir / f"{_safe_name(c['pair_id'])}.json"
        w, m = node_cache.get(wk), node_cache.get(mk)
        if w and m:
            ok_n += 1
            res = {
                "ok": True,
                "wt_pIC50": round(float(w["pred_pIC50"]), 4),
                "mut_pIC50": round(float(m["pred_pIC50"]), 4),
                "interformer": round(-(float(m["pred_pIC50"]) - float(w["pred_pIC50"])), 4),
                "het_stripped": bool(w.get("het_stripped_fallback") or m.get("het_stripped_fallback")),
            }
        else:
            res = {"ok": False, "interformer": None}
        _atomic_write_json(out_p, res)
    print(f"[Mut InterFormer] Finished {len(cases)} pairs: ok={ok_n}/{len(cases)}", flush=True)


# ==============================================================================
# Phase 4: ESM-2 650M
# ==============================================================================
def phase_esm2(cases: List[Dict[str, Any]], out_root: Path, gpu: int) -> None:
    edir = out_root / "esm2"
    edir.mkdir(parents=True, exist_ok=True)
    out_json = edir / "esm2_results.json"
    if out_json.is_file():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if len(cached) == len(cases):
            print(f"[Mut ESM2] Reusing cached {len(cached)} pairs.", flush=True)
            return

    tasks = []
    for c in cases:
        ch_res: Dict[str, Dict[int, str]] = {}
        for ln in Path(c["wt_pdb"]).read_text(errors="replace").splitlines():
            if ln.startswith("ATOM  ") and len(ln) >= 27:
                ch = ln[21].strip() or "A"
                rn = int(ln[22:26])
                aa = AA3TO1.get(ln[17:20].strip().upper())
                if aa:
                    ch_res.setdefault(ch, {})[rn] = aa
        chain_seqs: Dict[str, Tuple[str, Dict[int, int]]] = {}
        for ch, rmap in ch_res.items():
            rnums = sorted(rmap)
            chain_seqs[ch] = ("".join(rmap[n] for n in rnums), {n: i for i, n in enumerate(rnums)})

        mut_queries = []
        for sp in c["specs"]:
            ch = sp["chain"]
            rn = int(sp["residue_number"])
            wt1 = AA3TO1[sp["wild_type"].upper()]
            mut1 = AA3TO1[sp["mutant"].upper()]
            seq, imap = chain_seqs[ch]
            pos0 = imap[rn]
            assert seq[pos0] == wt1, f"ESM2 seq mismatch: {c['pair_id']} {ch}:{rn} exp={wt1} got={seq[pos0]}"
            mut_queries.append({"seq": seq, "pos0": pos0, "wt": wt1, "mut": mut1})
        tasks.append({"pair_id": c["pair_id"], "queries": mut_queries})

    task_json = edir / "esm2_tasks.json"
    _atomic_write_json(task_json, tasks)
    worker_py = edir / "esm2_worker.py"
    worker_py.write_text(
        '''import argparse, json, torch, esm
torch.serialization.add_safe_globals([argparse.Namespace])
ckpt = str(Path.home() / ".cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt")
model, alphabet = esm.pretrained.load_model_and_alphabet_local(ckpt)
model.eval()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = model.to(device)
batch_converter = alphabet.get_batch_converter()
mask_idx = alphabet.mask_idx

tasks = json.loads(open("''' + str(task_json) + '''").read())
cache = {}
out = {}
for t in tasks:
    tot_neg_llr = 0.0
    per_mut = []
    for q in t["queries"]:
        seq, pos0, wt, mut = q["seq"], q["pos0"], q["wt"], q["mut"]
        if len(seq) > 1020:
            left = max(0, min(len(seq) - 1020, pos0 - 510))
            sub_seq = seq[left:left + 1020]
            sub_pos = pos0 - left
        else:
            sub_seq = seq
            sub_pos = pos0
        ck = (sub_seq, sub_pos, wt, mut)
        if ck not in cache:
            _, _, toks = batch_converter([("p", sub_seq)])
            toks = toks.to(device)
            toks[0, sub_pos + 1] = mask_idx
            with torch.no_grad():
                logits = model(toks)["logits"][0, sub_pos + 1]
                lp = torch.log_softmax(logits, dim=-1)
            llr = float(lp[alphabet.get_idx(mut)] - lp[alphabet.get_idx(wt)])
            cache[ck] = round(-llr, 4)
        tot_neg_llr += cache[ck]
        per_mut.append(cache[ck])
    out[t["pair_id"]] = {"esm2_650m": round(tot_neg_llr, 4), "per_mut": per_mut}
open("''' + str(out_json) + '''", "w").write(json.dumps(out, indent=2))
print(f"[Mut ESM2] Finished {len(out)} pairs (unique queries={len(cache)})")
''',
        encoding="utf-8",
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)))
    subprocess.run([str(ESMFOLD_PY), str(worker_py)], env=env, check=True, timeout=600)


# ==============================================================================
# Phase 5: Content-hashed Boltz-2 affinity evaluation
# ==============================================================================
def _run_boltz2_single_node(nh: str, pdb_p: Path, sdf_p: Path, nodes_dir: Path, gpu: int) -> Dict[str, Any]:
    nd = nodes_dir / nh
    meta_p = nd / "boltz2_aff_result.json"
    if meta_p.is_file():
        prev = json.loads(meta_p.read_text(encoding="utf-8"))
        if prev.get("ok") or prev.get("oom_or_fail") or prev.get("oom_or_timeout"):
            return prev
    nd.mkdir(parents=True, exist_ok=True)
    yml_p = nd / "input.yaml"
    _build_boltz2_aff_yaml(pdb_p, sdf_p, yml_p)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)))
    cmd = [
        BOLTZ_BIN, "predict", str(yml_p),
        "--out_dir", str(nd / "out"),
        "--cache", BOLTZ_CACHE,
        "--model", "boltz2",
        "--use_msa_server",
        "--no_kernels",
        "--use_potentials",
        "--recycling_steps", "3",
        "--sampling_steps", "50",
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", "50",
        "--diffusion_samples_affinity", "3",
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, env=env, check=False, capture_output=True, text=True, timeout=360)
        out_data = _parse_boltz2_out_to_meta(
            nd / "out" / "boltz_results_input" / "predictions", "input",
            proc.returncode, time.time() - t0, proc.stderr or proc.stdout,
        )
        if not out_data.get("ok"):
            err_txt = (proc.stderr or "") + (proc.stdout or "")
            out_data["oom_or_fail"] = (
                "OutOfMemory" in err_txt or "CUDA out of memory" in err_txt or "ran out of memory" in err_txt
            )
    except subprocess.TimeoutExpired:
        out_data = {"ok": False, "oom_or_timeout": True, "wall_s": round(time.time() - t0, 2), "reason": "timeout_360s"}
    _atomic_write_json(meta_p, out_data)
    return out_data


def phase_boltz2(cases: List[Dict[str, Any]], out_root: Path, gpu: int, shard: str = "") -> None:
    bdir = out_root / "boltz2"
    nodes_dir = bdir / "nodes"
    pairs_dir = bdir / "pairs"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    unique_nodes: Dict[str, Tuple[Path, Path, str, int]] = {}
    res_len_cache: Dict[str, int] = {}
    for c in cases:
        pose_p = Path(c["wt_pose_sdf"])
        tgt = str(c.get("target") or "tgt")
        for role_p_s in (c["wt_pdb"], c["mut_pdb"]):
            rp = Path(role_p_s)
            nh = _node_sha_key(rp, pose_p)[:16]
            if nh not in unique_nodes:
                if str(rp) not in res_len_cache:
                    res_len_cache[str(rp)] = len({(l[21], l[22:26]) for l in rp.read_text(errors="replace").splitlines() if l.startswith("ATOM  ")})
                unique_nodes[nh] = (rp, pose_p, tgt, res_len_cache[str(rp)])

    all_node_list = [
        {"nh": nh, "rp": rp, "sp": sp, "tgt": tgt, "n_res": nr}
        for nh, (rp, sp, tgt, nr) in sorted(unique_nodes.items())
    ]
    if shard:
        # Partition shards deterministically by target
        targets_sorted = sorted({x["tgt"] for x in all_node_list})
        idx_s, tot_s = [int(z) for z in shard.split("/", 1)]
        keep_tgts = {t for i, t in enumerate(targets_sorted) if i % tot_s == idx_s}
        selected_nodes = [x for x in all_node_list if x["tgt"] in keep_tgts]
    else:
        selected_nodes = all_node_list

    by_tgt: Dict[str, List[Dict[str, Any]]] = {}
    for x in selected_nodes:
        prev_meta = nodes_dir / x["nh"] / "boltz2_aff_result.json"
        if prev_meta.is_file():
            pd = json.loads(prev_meta.read_text(encoding="utf-8"))
            if pd.get("ok") or pd.get("oom_or_fail") or pd.get("oom_or_timeout"):
                continue
        by_tgt.setdefault(x["tgt"], []).append(x)

    chunk_size = 6
    for tgt, nlist in sorted(by_tgt.items()):
        n_res = nlist[0]["n_res"]
        if n_res > 800:
            for idx, nd_item in enumerate(nlist, 1):
                out_d = _run_boltz2_single_node(nd_item["nh"], nd_item["rp"], nd_item["sp"], nodes_dir, gpu)
                print(f"[Mut Boltz2 Large GPU{gpu} {idx}/{len(nlist)}] {tgt}({n_res}aa) {nd_item['nh']} ok={out_d.get('ok')} wall={out_d.get('wall_s')}s", flush=True)
            continue

        for c_idx in range(0, len(nlist), chunk_size):
            chunk = nlist[c_idx:c_idx + chunk_size]
            b_work = bdir / "batches" / f"{_safe_name(tgt)}_g{gpu}_c{c_idx // chunk_size}"
            ydir = b_work / "yamls"
            odir = b_work / "out"
            shutil.rmtree(ydir, ignore_errors=True)
            ydir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)
            for nd_item in chunk:
                _build_boltz2_aff_yaml(nd_item["rp"], nd_item["sp"], ydir / f"{nd_item['nh']}.yaml")

            print(f"[Mut Boltz2 Batch GPU{gpu}] tgt={tgt}({n_res}aa) chunk={c_idx // chunk_size} n={len(chunk)}...", flush=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)))
            cmd = [
                BOLTZ_BIN, "predict", str(ydir),
                "--out_dir", str(odir),
                "--cache", BOLTZ_CACHE,
                "--model", "boltz2",
                "--use_msa_server",
                "--no_kernels",
                "--use_potentials",
                "--recycling_steps", "3",
                "--sampling_steps", "50",
                "--diffusion_samples", "1",
                "--sampling_steps_affinity", "50",
                "--diffusion_samples_affinity", "3",
            ]
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, env=env, check=False, capture_output=True, text=True, timeout=1200)
                wall = time.time() - t0
                rc = proc.returncode
                err_txt = proc.stderr or proc.stdout
            except subprocess.TimeoutExpired:
                wall, rc, err_txt = time.time() - t0, -1, "batch_timeout_1200s"

            pred_base = odir / "boltz_results_yamls" / "predictions"
            per_s = wall / max(1, len(chunk))
            ok_cnt = 0
            for nd_item in chunk:
                nh = nd_item["nh"]
                meta = _parse_boltz2_out_to_meta(pred_base, nh, rc, per_s, err_txt)
                if not meta.get("ok"):
                    meta = _run_boltz2_single_node(nh, nd_item["rp"], nd_item["sp"], nodes_dir, gpu)
                else:
                    _atomic_write_json(nodes_dir / nh / "boltz2_aff_result.json", meta)
                if meta.get("ok"):
                    ok_cnt += 1
            print(f"[Mut Boltz2 Batch GPU{gpu}] tgt={tgt} chunk={c_idx // chunk_size} ok={ok_cnt}/{len(chunk)} wall={wall:.1f}s", flush=True)

    # Assemble matched baseline predictions
    for c in cases:
        pose_p = Path(c["wt_pose_sdf"])
        wh = _node_sha_key(Path(c["wt_pdb"]), pose_p)[:16]
        mh = _node_sha_key(Path(c["mut_pdb"]), pose_p)[:16]
        wp = nodes_dir / wh / "boltz2_aff_result.json"
        mp = nodes_dir / mh / "boltz2_aff_result.json"
        if wp.is_file() and mp.is_file():
            wd = json.loads(wp.read_text(encoding="utf-8"))
            md = json.loads(mp.read_text(encoding="utf-8"))
            if wd.get("ok") and md.get("ok"):
                w_iptm = float(wd["ligand_iptm"]) if wd.get("ligand_iptm") is not None else None
                m_iptm = float(md["ligand_iptm"]) if md.get("ligand_iptm") is not None else None
                bz_res = {
                    "boltz2_aff": round(float(md["affinity_pred_value"]) - float(wd["affinity_pred_value"]), 4),
                    "wt_ligand_iptm": round(w_iptm, 4) if w_iptm is not None else None,
                    "mut_ligand_iptm": round(m_iptm, 4) if m_iptm is not None else None,
                    "min_ligand_iptm": round(min(w_iptm, m_iptm), 4) if (w_iptm is not None and m_iptm is not None) else None,
                    "boltz2_neg_diptm": (
                        round(w_iptm - m_iptm, 4) if (w_iptm is not None and m_iptm is not None) else None
                    ),
                }
            else:
                bz_res = {"boltz2_aff": None, "reason": "node_failed"}
            _atomic_write_json(pairs_dir / f"{_safe_name(c['pair_id'])}.json", bz_res)


# ==============================================================================
# Phase 6: Controlled module ablation evaluation
# ==============================================================================
def phase_ablations(cases: List[Dict[str, Any]], out_root: Path, gpu: int) -> None:
    per_dir = out_root / "agrodock_per_case"
    abl_dir = out_root / "ablation_runs"
    abl_dir.mkdir(parents=True, exist_ok=True)

    for idx, c in enumerate(cases, 1):
        pid = c["pair_id"]
        spid = _safe_name(pid)
        agro_p = per_dir / spid / "agrodock_result.json"
        if not agro_p.is_file():
            continue
        ag = json.loads(agro_p.read_text(encoding="utf-8"))
        out_p = abl_dir / f"{spid}.json"

        d_list = [float(x) for x in (ag.get("wt_target_min_dist_A"), ag.get("mutant_target_min_dist_A")) if x is not None]
        d_min_eff = min(d_list) if d_list else c.get("min_dist_to_ref_A")
        base_kw = {
            "d_vinardo": ag.get("delta_vinardo_kcal"),
            "d_cnnaff_pk": ag.get("d_cnnaff_pk"),
            "delta_cnnscore_wt_minus_mut": ag.get("delta_cnnscore"),
            "ddg_inplace_kcal": ag.get("ddg_inplace_kcal"),
            "d_min_eff": d_min_eff,
            "cofold_affinity_ddg": ag.get("cofold_affinity_ddg"),
            "cofold_min_iptm": ag.get("cofold_min_iptm"),
            "esm2_neg_llr": ag.get("esm2_neg_llr_axis"),
            "shell_tier": str(ag.get("shell_tier") or "first_shell"),
        }
        _, s_no_bz, _ = compute_calibrated_mutation_scores(**{**base_kw, "cofold_affinity_ddg": None})
        _, s_no_cnn, _ = compute_calibrated_mutation_scores(**{**base_kw, "use_cnn_term": False})
        _, s_no_vin, _ = compute_calibrated_mutation_scores(**{**base_kw, "use_vinardo_term": False})
        _, s_no_gb, _ = compute_calibrated_mutation_scores(**{**base_kw, "use_mmgbsa_term": False})
        _, s_no_cat, _ = compute_calibrated_mutation_scores(**{**base_kw, "enable_catalytic_axis": False})

        abl_res: Dict[str, Any] = {
            "abl_no_boltz2_aff": s_no_bz,
            "abl_no_cnn": s_no_cnn,
            "abl_no_vinardo": s_no_vin,
            "abl_no_mmgbsa": s_no_gb,
            "abl_no_catalytic_axis": s_no_cat,
        }
        _atomic_write_json(out_p, abl_res)
        if idx % 60 == 0 or idx == len(cases):
            print(f"[Mut Ablations] {idx:03d}/{len(cases)} {pid}", flush=True)


# ==============================================================================
# Phase 7: Summary aggregation and statistical tests
# ==============================================================================
def _fast_auc(y: np.ndarray, x: np.ndarray) -> float:
    from scipy.stats import rankdata
    n1 = int(np.sum(y == 1))
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(x, method="average")
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _bootstrap_ci_auc_pr(y: np.ndarray, x: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    if len(np.unique(y)) < 2 or len(y) < 6:
        return None, None
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs = []
    praucs = []
    for b_i in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yb = y[idx]
        xb = x[idx]
        aucs.append(_fast_auc(yb, xb))
        if b_i < 2000:
            try:
                praucs.append(float(average_precision_score(yb, xb)))
            except Exception:
                continue
    if not aucs:
        return None, None
    return (
        [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        [round(float(np.percentile(praucs, 2.5)), 4), round(float(np.percentile(praucs, 97.5)), 4)] if praucs else None,
    )


def _paired_bootstrap_p(rows: List[Dict[str, Any]], ref_k: str, cand_k: str, n_boot: int = 4000, seed: int = 2026) -> Tuple[int, Optional[float], Optional[float], Optional[float]]:
    sub = [
        r for r in rows
        if r.get(ref_k) is not None and r.get(cand_k) is not None
        and not (isinstance(r.get(ref_k), float) and math.isnan(float(r[ref_k])))
        and not (isinstance(r.get(cand_k), float) and math.isnan(float(r[cand_k])))
    ]
    if len(sub) < 8:
        return len(sub), None, None, None
    y = np.asarray([int(r["y_binary"]) for r in sub], dtype=int)
    if len(np.unique(y)) < 2:
        return len(sub), None, None, None
    a = np.asarray([float(r[ref_k]) for r in sub], dtype=float)
    b = np.asarray([float(r[cand_k]) for r in sub], dtype=float)
    auc_a = round(float(roc_auc_score(y, a)), 4)
    auc_b = round(float(roc_auc_score(y, b)), 4)

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    diffs = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        diffs.append(_fast_auc(y[idx], a[idx]) - _fast_auc(y[idx], b[idx]))
    if not diffs:
        return len(sub), auc_a, auc_b, None
    arr = np.asarray(diffs)
    p = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
    return len(sub), auc_a, auc_b, round(min(1.0, p), 5)


def _eval_cohort(rows: List[Dict[str, Any]], methods: List[Tuple[str, str]], ref_key: str = "agrodock") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n_tot = len(rows)
    for k, label in methods:
        valid = [r for r in rows if r.get(k) is not None and not (isinstance(r.get(k), float) and math.isnan(float(r[k])))]
        if not valid:
            out[k] = {"label": label, "n_eval": 0, "n_total": n_tot, "roc_auc": None, "pr_auc": None}
            continue
        y = np.asarray([int(r["y_binary"]) for r in valid], dtype=int)
        x = np.asarray([float(r[k]) for r in valid], dtype=float)
        if len(np.unique(y)) < 2:
            out[k] = {"label": label, "n_eval": len(valid), "n_total": n_tot, "roc_auc": None, "pr_auc": None}
            continue
        auc = round(float(roc_auc_score(y, x)), 4)
        pr_auc = round(float(average_precision_score(y, x)), 4)
        auc_ci, pr_ci = _bootstrap_ci_auc_pr(y, x, n_boot=10000)
        m_n, m_auc_r, m_auc_c, p_val = (
            _paired_bootstrap_p(rows, ref_key, k) if k != ref_key else (len(valid), auc, auc, None)
        )
        out[k] = {
            "label": label,
            "n_eval": len(valid),
            "n_total": n_tot,
            "n_pos": int(np.sum(y == 1)),
            "n_neg": int(np.sum(y == 0)),
            "coverage_pct": round(100.0 * len(valid) / max(1, n_tot), 1),
            "roc_auc": auc,
            "roc_auc_95ci": auc_ci,
            "pr_auc": pr_auc,
            "pr_auc_95ci": pr_ci,
            "matched_n_vs_agrodock": m_n,
            "matched_agrodock_auc": m_auc_r,
            "matched_method_auc": m_auc_c,
            "paired_bootstrap_p": p_val,
        }
    return out


def _corr_table(sub: List[Dict[str, Any]], y_fn, methods: List[Tuple[str, str]]) -> Dict[str, Any]:
    y_vals = [y_fn(r) for r in sub]
    res: Dict[str, Any] = {"n": len(sub)}
    for k, _ in methods:
        pts = [(y_vals[i], float(sub[i][k])) for i in range(len(sub)) if sub[i].get(k) is not None]
        if len(pts) >= 4 and len({p[1] for p in pts}) > 1 and len({p[0] for p in pts}) > 1:
            yv, xv = [p[0] for p in pts], [p[1] for p in pts]
            sp = spearmanr(yv, xv)
            pe = pearsonr(yv, xv)
            res[k] = {
                "n": len(pts),
                "spearman_rho": round(float(sp.statistic), 4),
                "spearman_p": round(float(sp.pvalue), 5),
                "pearson_r": round(float(pe.statistic), 4),
                "pearson_p": round(float(pe.pvalue), 5),
            }
        else:
            res[k] = {"n": len(pts), "spearman_rho": None, "pearson_r": None}
    return res


def phase_summarize(cases: List[Dict[str, Any]], md: Dict[str, Any], out_root: Path, t0: float) -> Dict[str, Any]:
    esm_p = out_root / "esm2/esm2_results.json"
    esm_map = json.loads(esm_p.read_text(encoding="utf-8")) if esm_p.is_file() else {}

    rows: List[Dict[str, Any]] = []
    for c in cases:
        pid = c["pair_id"]
        spid = _safe_name(pid)
        ag_p = out_root / "agrodock_per_case" / spid / "agrodock_result.json"
        vg_p = out_root / "clean_vina_gnina/pairs" / f"{spid}.json"
        if_p = out_root / "interformer/pairs" / f"{spid}.json"
        bz_p = out_root / "boltz2/pairs" / f"{spid}.json"
        ab_p = out_root / "ablation_runs" / f"{spid}.json"

        ag = json.loads(ag_p.read_text(encoding="utf-8")) if ag_p.is_file() else {}
        vg = json.loads(vg_p.read_text(encoding="utf-8")) if vg_p.is_file() else {}
        inf = json.loads(if_p.read_text(encoding="utf-8")) if if_p.is_file() else {}
        bz = json.loads(bz_p.read_text(encoding="utf-8")) if bz_p.is_file() else {}
        ab = json.loads(ab_p.read_text(encoding="utf-8")) if ab_p.is_file() else {}
        es = esm_map.get(pid) or {}

        row = {
            "pair_id": pid,
            "split": c["split"],
            "source_origin": c["source_origin"],
            "section": c["section"],
            "target": c["target"],
            "receptor": c["receptor"],
            "ligand": c["ligand"],
            "label": c["label"],
            "phenotype": c["phenotype"],
            "y_binary": _y_label(c["phenotype"]),
            "site_class": c["site_class"],
            "min_dist_to_ref_A": c.get("min_dist_to_ref_A"),
            "lit_log10_rf": c.get("lit_log10_rf"),
            "expt_ddg_kcal": c.get("expt_ddg_kcal"),
            "lit_metric": c.get("lit_metric"),
            "pmid": c.get("pmid"),
            "doi": c.get("doi"),
            "autodock_vina_so": vg.get("autodock_vina_so"),
            "autodock_vina_rd": vg.get("autodock_vina_rd"),
            "gnina_vinardo": vg.get("gnina_vinardo"),
            "gnina_cnnscore": vg.get("gnina_cnnscore"),
            "gnina_cnnaffinity": vg.get("gnina_cnnaffinity"),
            "interformer": inf.get("interformer"),
            "boltz2_aff": bz.get("boltz2_aff"),
            "esm2_650m": es.get("esm2_650m"),
            "openmm_mmgbsa": ag.get("ddg_inplace_kcal"),
            "agrodock": ag.get("integrated_disruption_score"),
            "abl_no_boltz2_aff": ab.get("abl_no_boltz2_aff", ag.get("binding_axis_ddg_kcal")),
            "abl_no_cnn": ab.get("abl_no_cnn", ag.get("integrated_disruption_score")),
            "abl_no_vinardo": ab.get("abl_no_vinardo", ag.get("integrated_disruption_score")),
            "abl_no_mmgbsa": ab.get("abl_no_mmgbsa", ag.get("integrated_disruption_score")),
            "abl_no_catalytic_axis": ab.get("abl_no_catalytic_axis", ag.get("binding_axis_ddg_kcal")),
            "cofold_affinity_ddg": ag.get("cofold_affinity_ddg"),
            "cofold_min_iptm": ag.get("cofold_min_iptm"),
            "solvent_dielectric_used": ag.get("solvent_dielectric_used"),
            "catalytic_geom_disrupted": ag.get("catalytic_geom_disrupted"),
            "wall_s": ag.get("wall_s"),
        }
        rows.append(row)

    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_all = [r for r in rows if r["split"] != "dev"]
    test_unseen = [r for r in rows if r["split"] == "test_unseen_targets"]
    test_hardneg = [r for r in rows if r["split"] == "test_seen_target_hard_neg"]

    main_cohorts = {
        "test_all_164": _eval_cohort(test_all, MAIN_METHODS),
        "test_unseen_targets_116": _eval_cohort(test_unseen, MAIN_METHODS),
        "test_seen_hard_neg_48": _eval_cohort(test_hardneg, MAIN_METHODS),
        "dev_100": _eval_cohort(dev_rows, MAIN_METHODS),
        "all_264": _eval_cohort(rows, MAIN_METHODS),
        "by_section_all": {
            sec: _eval_cohort([r for r in rows if r["section"] == sec], MAIN_METHODS)
            for sec in ("3A", "3B", "3C", "3D", "3E_Insecticide")
        },
        "by_section_test": {
            sec: _eval_cohort([r for r in test_all if r["section"] == sec], MAIN_METHODS)
            for sec in ("3A", "3B", "3E_Insecticide")
        },
        "by_site_class_test": {
            sc: _eval_cohort([r for r in test_all if r["site_class"] == sc], MAIN_METHODS)
            for sc in ("direct_pocket", "second_shell", "allosteric_distal")
        },
        "by_insecticide_target_3E": {
            tgt: _eval_cohort([r for r in test_all if r["target"] == tgt], MAIN_METHODS)
            for tgt in ("ache_dm", "ache_ag", "nachr", "ryr", "gaba", "vgsc")
        },
    }

    ablation_cohorts = {
        "test_all_164": _eval_cohort(test_all, ABLATION_METHODS),
        "test_unseen_targets_116": _eval_cohort(test_unseen, ABLATION_METHODS),
        "test_seen_hard_neg_48": _eval_cohort(test_hardneg, ABLATION_METHODS),
        "all_264": _eval_cohort(rows, ABLATION_METHODS),
    }

    # Quantitative log10(RF) correlations
    ppo_rows = [r for r in rows if r["target"] == "ppo2_ddg_reg" and r["expt_ddg_kcal"] is not None]
    pyr_rows = [r for r in rows if r["target"] == "pyr1" and r["label"] in PYR1_QUANT_NM]
    rf_rows = [r for r in rows if r["lit_log10_rf"] is not None]
    quant_corrs = {
        "1SEZ_8pt_expt_ddG": _corr_table(ppo_rows, lambda r: float(r["expt_ddg_kcal"]), MAIN_METHODS),
        "PYR1_5pt_log10_Kd": _corr_table(pyr_rows, lambda r: math.log10(PYR1_QUANT_NM[r["label"]]), MAIN_METHODS),
        "lit_log10_rf_all": _corr_table(rf_rows, lambda r: float(r["lit_log10_rf"]), MAIN_METHODS),
    }

    # Cross-resistance reversal pair extraction
    by_target_mut: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        lbl_norm = re.sub(r"^[A-Z]_", "", str(r["label"]))
        by_target_mut.setdefault((r["target"], lbl_norm), []).append(r)
    flip_pairs = []
    for (tgt, mlbl), grp in sorted(by_target_mut.items()):
        pos = [x for x in grp if x["y_binary"] == 1]
        neg = [x for x in grp if x["y_binary"] == 0]
        if pos and neg:
            for p_row in pos:
                for n_row in neg:
                    flip_pairs.append({
                        "target": tgt,
                        "mutation": mlbl,
                        "pos_pair_id": p_row["pair_id"],
                        "pos_ligand": p_row["ligand"],
                        "pos_agro": p_row["agrodock"],
                        "pos_vina": p_row["autodock_vina_so"],
                        "pos_gnina": p_row["gnina_cnnaffinity"],
                        "neg_pair_id": n_row["pair_id"],
                        "neg_ligand": n_row["ligand"],
                        "neg_agro": n_row["agrodock"],
                        "neg_vina": n_row["autodock_vina_so"],
                        "neg_gnina": n_row["gnina_cnnaffinity"],
                    })

    summary = {
        "schema": "final-eval-agrobench-mut-v1",
        "manifest_sha256": md.get("manifest_sha256"),
        "n_total": len(rows),
        "wall_s": round(time.time() - t0, 2),
        "main_cohorts": main_cohorts,
        "ablation_isolated": ablation_cohorts,
        "quantitative_correlations": quant_corrs,
        "specificity_flip_pairs": flip_pairs,
    }
    _atomic_write_json(out_root / "agrobench_mut_summary.json", summary)
    _atomic_write_json(out_root / "agrobench_mut_rows.json", {"rows": rows})
    print(f"[Mut Summarize Done] n={len(rows)} -> {out_root / 'agrobench_mut_summary.json'}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate AgroBench-Mut (264 mutation pairs)")
    ap.add_argument(
        "--phase",
        choices=("agrodock", "vina_gnina", "interformer", "esm2", "boltz2", "ablation_nodiel", "summarize", "all"),
        default="all",
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu-workers", type=int, default=4)
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()

    _verify_freeze_manifest()
    gpu = int(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out_root = Path(args.out_root) if args.out_root else (REPO_ROOT / "benchmarks/agrobench_v1/final_eval_outputs/agrobench_mut")
    _check_out_root(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    md, cases = _load_mut_cases(int(args.limit))
    print(f"=== [AgroBench-Mut] phase={args.phase} n={len(cases)} gpu={gpu} shard={args.shard or 'full'} out={out_root} ===", flush=True)

    ph = args.phase
    if ph == "agrodock":
        phase_agrodock(cases, out_root, gpu=gpu, shard=args.shard)
    elif ph == "vina_gnina":
        phase_vina_gnina(cases, out_root, workers=int(args.cpu_workers))
    elif ph == "interformer":
        phase_interformer(cases, out_root, gpu=gpu)
    elif ph == "esm2":
        phase_esm2(cases, out_root, gpu=gpu)
    elif ph == "boltz2":
        phase_boltz2(cases, out_root, gpu=gpu, shard=args.shard)
    elif ph == "ablation_nodiel":
        phase_ablations(cases, out_root, gpu=gpu)
    elif ph == "summarize":
        phase_summarize(cases, md, out_root, t0=t0)
    elif ph == "all":
        phase_agrodock(cases, out_root, gpu=gpu, shard="")
        phase_vina_gnina(cases, out_root, workers=int(args.cpu_workers))
        phase_interformer(cases, out_root, gpu=gpu)
        phase_esm2(cases, out_root, gpu=gpu)
        phase_boltz2(cases, out_root, gpu=gpu, shard="")
        phase_ablations(cases, out_root, gpu=gpu)
        phase_summarize(cases, md, out_root, t0=t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
