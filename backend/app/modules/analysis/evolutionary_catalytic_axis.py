"""突变体催化几何破坏与进化保守性零样本评估轴（Catalytic & Evolutionary Axis）。

纯第一性原理 + 公开蛋白语言模型先验（零评测数据集训练拟合）：
1. 催化几何偏移检测（detect_catalytic_geometry_disruption）：
   识别活性口袋内的催化酸碱/亲核/电荷稳定残基，评估突变引发的官能团丧失或几何移位；
2. 本地 ESM-2 零样本进化约束（compute_esm2_zero_shot_constraint）：
   利用 PDB 真实链序列与本地部署 ESM-2 计算 Masked-Marginal 对数似然代价，
   附 SHA-256 原子级磁盘缓存与环境优雅降级。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

_AA3_TO_AA1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}

_CATALYTIC_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "ASP", "GLU", "CYS", "SER", "THR", "TYR", "LYS", "ARG"})
_NON_CATALYTIC_HYDROPHOBIC = frozenset({"ALA", "GLY", "VAL", "LEU", "ILE", "PHE", "PRO", "MET"})
_POLAR_FUNC_ELEMS = frozenset({"N", "O", "S"})
_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

from app.core.runtime_paths import get_agrodock_home, resolve_esm2_checkpoint, resolve_python_env

_DEFAULT_ESMFOLD_PY = Path(
    resolve_python_env(
        "esmfold",
        env_vars=("AGRODOCK_ESMFOLD_PY", "AGRODOCK_BOLTZ_PYTHON"),
        fallback_import="esm",
    )
    or resolve_python_env("boltz", env_vars=("AGRODOCK_BOLTZ_PYTHON",))
    or (get_agrodock_home() / "venvs/boltz/bin/python")
)
_DEFAULT_ESM2_CKPT = resolve_esm2_checkpoint()


def _esm2_cache_dir() -> Path:
    base = Path(os.environ.get("AGRODOCK_CACHE_DIR") or "/tmp/agrodock_cache") / "esm2"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp_{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _extract_sidechain_polar_atoms(pdb_path: Path, target_keys: set[Tuple[str, int]]) -> List[np.ndarray]:
    pts: List[np.ndarray] = []
    if not pdb_path.is_file():
        return pts
    for ln in pdb_path.read_text(errors="ignore").splitlines():
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        aname = ln[12:16].strip().upper()
        if aname in _BACKBONE_ATOMS:
            continue
        ch = ln[21].strip() or "A"
        try:
            rn = int(ln[22:26].strip())
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        if (ch, rn) not in target_keys:
            continue
        elem = (ln[76:78].strip() or aname[:1]).upper()
        if elem in _POLAR_FUNC_ELEMS:
            pts.append(xyz)
    return pts


def detect_catalytic_geometry_disruption(
    wt_receptor_path: str | Path,
    mutant_receptor_path: str | Path,
    wt_pose_sdf: str,
    mutation_specs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """评估活性口袋附近催化残基的极性化学官能团丧失与几何排布破坏。"""
    wt_p = Path(wt_receptor_path)
    mut_p = Path(mutant_receptor_path)
    mol = Chem.MolFromMolBlock(str(wt_pose_sdf or "").split("$$$$")[0], removeHs=True, sanitize=False)
    if not wt_p.is_file() or mol is None or mol.GetNumConformers() == 0:
        return {"available": False, "catalytic_geom_disrupted": False, "catalytic_risk_flag": False, "reasons": []}

    lig_pts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    if len(lig_pts) == 0:
        return {"available": False, "catalytic_geom_disrupted": False, "catalytic_risk_flag": False, "reasons": []}

    target_keys = {(str(s["chain"]).strip() or "A", int(s["residue_number"])) for s in mutation_specs}
    wt_sc_polar = _extract_sidechain_polar_atoms(wt_p, target_keys)
    mut_sc_polar = _extract_sidechain_polar_atoms(mut_p, target_keys) if mut_p.is_file() else []

    wt_polar_lig_dist = None
    if wt_sc_polar:
        w_arr = np.asarray(wt_sc_polar, dtype=float)
        wt_polar_lig_dist = round(float(np.min(np.linalg.norm(w_arr[:, None, :] - lig_pts[None, :, :], axis=-1))), 3)

    mut_polar_lig_dist = None
    if mut_sc_polar:
        m_arr = np.asarray(mut_sc_polar, dtype=float)
        mut_polar_lig_dist = round(float(np.min(np.linalg.norm(m_arr[:, None, :] - lig_pts[None, :, :], axis=-1))), 3)

    reasons: List[str] = []
    geom_disrupted = False
    func_group_lost = False
    for s in mutation_specs:
        wt_r = str(s.get("wild_type") or "").upper()
        mut_r = str(s.get("mutant") or "").upper()
        if wt_r in _CATALYTIC_RESNAMES and wt_polar_lig_dist is not None and wt_polar_lig_dist <= 6.5:
            if mut_r in _NON_CATALYTIC_HYDROPHOBIC:
                func_group_lost = True
                geom_disrupted = True
                reasons.append(f"catalytic_polar_group_lost:{wt_r}->{mut_r}({wt_polar_lig_dist:.2f}A)")
            elif mut_polar_lig_dist is not None and (mut_polar_lig_dist - wt_polar_lig_dist) > 1.2:
                geom_disrupted = True
                reasons.append(f"catalytic_polar_shift:{wt_polar_lig_dist:.2f}->{mut_polar_lig_dist:.2f}A")
            elif mut_r != wt_r and wt_polar_lig_dist <= 5.0:
                reasons.append(f"catalytic_residue_substitution:{wt_r}->{mut_r}")

    return {
        "available": True,
        "wt_polar_to_ligand_A": wt_polar_lig_dist,
        "mut_polar_to_ligand_A": mut_polar_lig_dist,
        "catalytic_group_lost": func_group_lost,
        "catalytic_geom_disrupted": geom_disrupted,
        "catalytic_risk_flag": bool(geom_disrupted or len(reasons) > 0),
        "reasons": reasons,
    }


def _extract_chain_seq_map(pdb_path: Path) -> Dict[str, Tuple[str, Dict[int, int]]]:
    """从 PDB 提取每条链的单字母序列与 residue_number -> 0-based 序列下标映射。"""
    chain_res: Dict[str, Dict[int, str]] = {}
    for ln in pdb_path.read_text(errors="ignore").splitlines():
        if not ln.startswith("ATOM  ") or len(ln) < 27:
            continue
        rname = ln[17:20].strip().upper()
        aa1 = _AA3_TO_AA1.get(rname)
        if not aa1:
            continue
        ch = ln[21].strip() or "A"
        try:
            rn = int(ln[22:26].strip())
        except ValueError:
            continue
        chain_res.setdefault(ch, {})
        if rn not in chain_res[ch]:
            chain_res[ch][rn] = aa1

    out: Dict[str, Tuple[str, Dict[int, int]]] = {}
    for ch, rmap in chain_res.items():
        ordered = sorted(rmap.items(), key=lambda x: x[0])
        seq = "".join(aa for _, aa in ordered)
        pos_map = {rn: idx for idx, (rn, _) in enumerate(ordered)}
        out[ch] = (seq, pos_map)
    return out


def _prepare_esm2_query(
    seq_map: Dict[str, Tuple[str, Dict[int, int]]],
    mutation_specs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """标准化单个突变任务的序列切片、掩码坐标与 SHA-256 缓存路径。"""
    if not mutation_specs:
        return {"ok": False, "res": {"available": False, "reason": "invalid_input"}}
    queries: List[Dict[str, Any]] = []
    for s in mutation_specs:
        ch = str(s.get("chain") or "A").strip() or "A"
        rn = int(s["residue_number"])
        wt_aa1 = _AA3_TO_AA1.get(str(s.get("wild_type") or "").upper())
        mut_aa1 = _AA3_TO_AA1.get(str(s.get("mutant") or "").upper())
        if not wt_aa1 or not mut_aa1 or ch not in seq_map:
            return {"ok": False, "res": {"available": False, "reason": f"chain_or_aa_unmappable:{ch}:{rn}"}}
        seq, pos_map = seq_map[ch]
        if len(seq) < 15:
            return {"ok": False, "res": {"available": False, "reason": f"sequence_too_short_stub:{ch}(len={len(seq)})"}}
        if rn not in pos_map:
            return {"ok": False, "res": {"available": False, "reason": f"residue_not_in_pdb:{ch}:{rn}"}}
        pos0 = pos_map[rn]
        if seq[pos0] != wt_aa1:
            return {"ok": False, "res": {"available": False, "reason": f"wt_mismatch:{ch}:{rn}({seq[pos0]}!={wt_aa1})"}}
        if len(seq) > 1022:
            half = 510
            lo = max(0, pos0 - half)
            hi = min(len(seq), lo + 1020)
            lo = max(0, hi - 1020)
            sub_seq = seq[lo:hi]
            sub_pos0 = pos0 - lo
        else:
            sub_seq = seq
            sub_pos0 = pos0
        queries.append({
            "chain": ch,
            "rn": rn,
            "wt1": wt_aa1,
            "mut1": mut_aa1,
            "pos0": sub_pos0,
            "seq": sub_seq,
        })

    cache_payload = json.dumps(
        [{"seq_sha": hashlib.sha256(q["seq"].encode()).hexdigest()[:24], "pos0": q["pos0"], "wt1": q["wt1"], "mut1": q["mut1"]} for q in queries],
        sort_keys=True,
    )
    ckey = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()[:32]
    cpath = _esm2_cache_dir() / f"esm2_{ckey}.json"
    return {"ok": True, "ckey": ckey, "cpath": cpath, "queries": queries}


def _run_esm2_worker_batch(
    py_bin: Path,
    ckpt_p: Path,
    device: str,
    pending: Sequence[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """单次加载本地 ESM-2 650M 权重并批量计算所有未命中缓存的突变查询。"""
    worker_code = """
import inspect, json, sys, torch, esm
from pathlib import Path
req = json.loads(Path(sys.argv[1]).read_text())
ckpt = req["ckpt"]
dev = req["device"]
if dev.startswith("cuda") and not torch.cuda.is_available():
    dev = "cpu"
_orig_torch_load = torch.load
if "weights_only" in inspect.signature(_orig_torch_load).parameters:
    def _compat_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _compat_torch_load
try:
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(ckpt)
finally:
    torch.load = _orig_torch_load
model.eval()
model = model.to(dev)
bc = alphabet.get_batch_converter()
results = {}
with torch.no_grad():
    for item in req["items"]:
        tot = 0.0
        per_mut = []
        for q in item["queries"]:
            seq = q["seq"]
            pos0 = int(q["pos0"])
            masked = seq[:pos0] + "<mask>" + seq[pos0 + 1:]
            _, _, toks = bc([("q", masked)])
            toks = toks.to(dev)
            logits = model(toks)["logits"][0, pos0 + 1]
            logp = torch.log_softmax(logits, dim=-1)
            w_id = alphabet.get_idx(q["wt1"])
            m_id = alphabet.get_idx(q["mut1"])
            nllr = float((logp[w_id] - logp[m_id]).item())
            tot += nllr
            per_mut.append(round(nllr, 4))
        results[str(item["idx"])] = {"available": True, "esm2_neg_llr": round(tot, 4), "per_mut": per_mut}
Path(sys.argv[2]).write_text(json.dumps({"results": results}))
"""
    out_map: Dict[int, Dict[str, Any]] = {}
    timeout_s = max(180, 120 + 4 * len(pending))
    try:
        with tempfile.TemporaryDirectory(prefix="esm2_ax_") as td:
            td_p = Path(td)
            req_p = td_p / "req.json"
            out_p = td_p / "out.json"
            w_py = td_p / "worker.py"
            payload_items = [{"idx": int(it["idx"]), "queries": it["queries"]} for it in pending]
            req_p.write_text(json.dumps({"ckpt": str(ckpt_p), "device": str(device), "items": payload_items}), encoding="utf-8")
            w_py.write_text(worker_code, encoding="utf-8")
            proc = subprocess.run([str(py_bin), str(w_py), str(req_p), str(out_p)], capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode != 0 or not out_p.is_file():
                err = {"available": False, "reason": f"esm2_worker_failed:{(proc.stderr or '')[-140:]}"}
                for it in pending:
                    out_map[int(it["idx"])] = dict(err)
                return out_map
            raw_res = json.loads(out_p.read_text(encoding="utf-8")).get("results") or {}
            for it in pending:
                i = int(it["idx"])
                item_res = raw_res.get(str(i))
                if isinstance(item_res, dict) and item_res.get("available"):
                    item_res["from_cache"] = False
                    _atomic_write_json(Path(it["cpath"]), item_res)
                    out_map[i] = item_res
                else:
                    out_map[i] = {"available": False, "reason": "esm2_missing_item_output"}
            return out_map
    except Exception as exc:
        err = {"available": False, "reason": f"esm2_error:{str(exc)[:140]}"}
        for it in pending:
            out_map[int(it["idx"])] = dict(err)
        return out_map


def compute_esm2_batch_constraints(
    wt_receptor_path: str | Path,
    mutation_specs_list: Sequence[Sequence[Dict[str, Any]]],
    *,
    device: str = "cpu",
    enable_esm2: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """按单一受体结构批量计算一组突变任务的 ESM-2 650M 零样本似然约束（仅冷加载一次模型）。"""
    if enable_esm2 is None:
        env_flag = str(
            os.environ.get("AGRODOCK_ENABLE_ESM2_AXIS")
            or os.environ.get("AGRODOCK_ENABLE_ESM2_AXIS")
            or "1"
        ).strip().lower()
        enable_esm2 = env_flag not in {"0", "false", "no", "off"}
    n_req = len(mutation_specs_list or [])
    if not n_req:
        return []
    if not enable_esm2:
        return [{"available": False, "reason": "esm2_axis_disabled"} for _ in range(n_req)]

    wt_p = Path(wt_receptor_path)
    if not wt_p.is_file():
        return [{"available": False, "reason": "invalid_input"} for _ in range(n_req)]

    seq_map = _extract_chain_seq_map(wt_p)
    out_list: List[Optional[Dict[str, Any]]] = [None] * n_req
    pending_by_key: Dict[str, Dict[str, Any]] = {}
    idx_to_ckey: Dict[int, str] = {}

    for idx, mspecs in enumerate(mutation_specs_list):
        prep = _prepare_esm2_query(seq_map, mspecs)
        if not prep.get("ok"):
            out_list[idx] = prep["res"]
            continue
        cpath = Path(prep["cpath"])
        ckey = str(prep["ckey"])
        if cpath.is_file():
            try:
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                if cached.get("available") and cached.get("esm2_neg_llr") is not None:
                    cached["from_cache"] = True
                    out_list[idx] = cached
                    continue
            except Exception:
                pass
        idx_to_ckey[idx] = ckey
        if ckey not in pending_by_key:
            pending_by_key[ckey] = {"idx": idx, "ckey": ckey, "cpath": cpath, "queries": prep["queries"]}

    if pending_by_key:
        resolved_esm_py = resolve_python_env(
            "esmfold",
            env_vars=("AGRODOCK_ESMFOLD_PY", "AGRODOCK_BOLTZ_PYTHON"),
            fallback_import="esm",
        ) or resolve_python_env("boltz", env_vars=("AGRODOCK_BOLTZ_PYTHON",))
        py_bin = Path(resolved_esm_py or str(_DEFAULT_ESMFOLD_PY))
        ckpt_p = Path(os.environ.get("AGRODOCK_ESM2_CKPT") or str(_DEFAULT_ESM2_CKPT))
        if not py_bin.is_file() or not ckpt_p.is_file():
            miss = {"available": False, "reason": "esm2_runtime_or_ckpt_missing"}
            for idx in idx_to_ckey:
                out_list[idx] = dict(miss)
        else:
            batch_out = _run_esm2_worker_batch(py_bin, ckpt_p, device, list(pending_by_key.values()))
            by_ckey_res = {it["ckey"]: batch_out.get(int(it["idx"]), {"available": False, "reason": "esm2_batch_error"}) for it in pending_by_key.values()}
            for idx, ckey in idx_to_ckey.items():
                out_list[idx] = dict(by_ckey_res[ckey])

    return [r if r is not None else {"available": False, "reason": "esm2_unknown_state"} for r in out_list]


def compute_esm2_zero_shot_constraint(
    wt_receptor_path: str | Path,
    mutation_specs: Sequence[Dict[str, Any]],
    *,
    device: str = "cpu",
    enable_esm2: Optional[bool] = None,
) -> Dict[str, Any]:
    """计算本地 ESM-2 650M 零样本突变进化似然代价（带 SHA-256 原子磁盘缓存与优雅降级）。"""
    if not mutation_specs:
        return {"available": False, "reason": "invalid_input"}
    res_list = compute_esm2_batch_constraints(
        wt_receptor_path, [mutation_specs], device=device, enable_esm2=enable_esm2,
    )
    return res_list[0] if res_list else {"available": False, "reason": "esm2_empty_result"}
