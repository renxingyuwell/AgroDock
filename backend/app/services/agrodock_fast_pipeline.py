# -*- coding: utf-8 -*-
"""AgroDock-Fast 共享核心对接编排模块（纯 CPU 个人电脑 / 轻量 GPU 同源实现）。

供 Web API (`routers/docking.py`)、独立发布包 (`AgroDock`) 及基准评测脚本共用，
严格保证线上推理与公开评测代码同源一致、无晶体配体泄露：
1. P2Rank 无偏口袋识别 + 辅因子/多链空腔避让重排 + fpocket 几何回退；
2. 常态双盒深搜（26 Å）+ 条件第 3 盒补搜，彻底消除单盒假阳性早停错口袋；
3. 物理-3D-CNN-农林微环境 (Vinardo + CNNscore + Agro-CIQ + 金属配位) 跨盒联合竞优；
4. 仅针对 PB-invalid Top-1 的条件触发 ~1 s 局部最小化 PB 几何修复。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
from app.modules.analysis.physical_validation import validate_poses
from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols
from app.services.docking_service import DockingConfig, DockingService
from app.services.native_baseline import (
    GNINA_BIN,
    GNINA_LIB,
    _should_use_cpu_fast,
    normalize_molblock_header,
    parse_native_record,
    run_native_baseline,
    split_native_records,
)
from app.services.p2rank_service import P2RankService


def _fpocket_fallback_pockets(receptor_path: Path, work_dir: Path, max_pockets: int = 3) -> List[Dict[str, Any]]:
    """当 P2Rank 未找到可用口袋时，使用 fpocket 进行几何 alpha-sphere 口袋回退。"""
    if not shutil.which("fpocket"):
        return []
    fp_root = work_dir / "fpocket_fallback"
    fp_root.mkdir(parents=True, exist_ok=True)
    fp_rec = fp_root / "receptor.pdb"
    shutil.copyfile(receptor_path, fp_rec)
    try:
        subprocess.run(
            ["fpocket", "-f", str(fp_rec)],
            capture_output=True,
            text=True,
            timeout=240,
            cwd=str(fp_root),
            check=False,
        )
    except Exception:
        return []
    out_dir = fp_root / "receptor_out" / "pockets"
    if not out_dir.is_dir():
        return []
    candidates: List[Tuple[int, str, List[float]]] = []
    for pf in sorted(out_dir.glob("pocket*_atm.pdb")):
        pts: List[List[float]] = []
        for ln in pf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                try:
                    pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    continue
        if pts:
            ctr = np.asarray(pts, dtype=float).mean(axis=0).tolist()
            candidates.append((len(pts), pf.stem.replace("_atm", ""), [round(float(v), 4) for v in ctr]))
    candidates.sort(key=lambda x: x[0], reverse=True)
    pockets: List[Dict[str, Any]] = []
    for rank_i, (_, pid, ctr) in enumerate(candidates, 1):
        if any(math.dist(ctr, p["center"]) <= 5.0 for p in pockets):
            continue
        pockets.append({
            "pocket_id": f"fpocket_{pid}",
            "rank": rank_i,
            "probability": round(max(0.35, 0.85 - 0.1 * (rank_i - 1)), 3),
            "center": ctr,
            "source": "fpocket_fallback",
        })
        if len(pockets) >= max_pockets:
            break
    return pockets


def resolve_fast_candidate_pockets(
    receptor_path: str | Path,
    work_dir: Path,
    config: DockingConfig,
) -> List[Dict[str, Any]]:
    """无偏候选口袋探测（手动明确位点 > P2Rank + 辅因子/多链空腔重排 > fpocket > 蛋白几何中心）。"""
    rec_p = Path(receptor_path)
    be_norm = str(getattr(config, "binding_evidence", None) or "unknown").strip().lower()
    known_site = be_norm in ("manual", "binding_site_residues", "reference_ligand", "user_site_clue")
    pockets: List[Dict[str, Any]] = []
    try:
        mc = [
            float(getattr(config, "center_x", 0.0) or 0.0),
            float(getattr(config, "center_y", 0.0) or 0.0),
            float(getattr(config, "center_z", 0.0) or 0.0),
        ]
        if known_site and all(map(math.isfinite, mc)) and any(abs(v) > 1e-4 for v in mc):
            pockets.append({
                "pocket_id": "manual_1",
                "rank": 1,
                "probability": 1.0,
                "center": mc,
                "source": be_norm,
            })
            return pockets
    except (TypeError, ValueError):
        pass

    if P2RankService.is_available():
        pr = P2RankService.predict_pockets(str(rec_p))
        if pr.get("success") and pr.get("pockets"):
            for pred in pr["pockets"]:
                try:
                    c = [float(pred[f"center_{ax}"]) for ax in "xyz"]
                except (KeyError, TypeError, ValueError):
                    continue
                if all(map(math.isfinite, c)) and not any(math.dist(c, p["center"]) <= 5.0 for p in pockets):
                    pockets.append({**pred, "center": c, "source": "p2rank"})
                if len(pockets) == 4:
                    break
            if len(pockets) >= 3:
                from routers.docking import _prioritize_multichain_and_cofactor_pockets
                pockets, _ = _prioritize_multichain_and_cofactor_pockets(pockets, str(rec_p))

    if not pockets:
        pockets = _fpocket_fallback_pockets(rec_p, work_dir, max_pockets=3)

    if not pockets:
        pts: List[List[float]] = []
        for ln in rec_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("ATOM  ") and len(ln) >= 54:
                try:
                    pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    continue
        if pts:
            ctr = [round(float(v), 4) for v in np.asarray(pts, dtype=float).mean(axis=0).tolist()]
        else:
            ctr = [
                float(getattr(config, "center_x", 0.0) or 0.0),
                float(getattr(config, "center_y", 0.0) or 0.0),
                float(getattr(config, "center_z", 0.0) or 0.0),
            ]
        pockets.append({
            "pocket_id": "geom_center",
            "rank": 1,
            "probability": 0.25,
            "center": ctr,
            "source": "fallback_center",
        })

    return pockets


def _ordered_poses_and_primary(res_obj: Any) -> Tuple[List[Any], Optional[Any], float]:
    ps_list = list(getattr(res_obj, "poses", None) or [])
    rd_obj = getattr(res_obj, "research_decision", None) or {}
    del_cid = rd_obj.get("delivery_candidate_id") or rd_obj.get("primary_candidate_id")
    if ps_list and del_cid:
        pri = next(
            (p for p in ps_list if (getattr(p, "interaction_summary", None) or {}).get("research_candidate_id") == del_cid),
            ps_list[0],
        )
        ps_list = [pri] + [p for p in ps_list if p is not pri]
    else:
        pri = ps_list[0] if ps_list else None
    t_cnn = 0.0
    if pri is not None:
        t_inf = getattr(pri, "interaction_summary", None) or {}
        try:
            t_cnn = float(t_inf.get("cnn_pose_score") or t_inf.get("cnn_score") or 0.0)
        except (TypeError, ValueError):
            t_cnn = 0.0
    return ps_list, pri, t_cnn


def _run_gnina_local_pb_repair(
    receptor_pdb: Path,
    pose_obj: Any,
    box_cfg: DockingConfig,
    work_dir: Path,
    *,
    use_cpu: bool,
) -> Optional[Dict[str, Any]]:
    """对 PB-invalid 的 Top-1 执行一次低畸变局部 Vinardo 最小化，尝试修复原子碰撞/键长畸变。"""
    sdf_raw = str(getattr(pose_obj, "sdf_content", "") or "")
    mol_orig = mol_from_sdf(sdf_raw)
    if mol_orig is None or not receptor_pdb.is_file():
        return None
    norm_block = normalize_molblock_header(sdf_raw.split("$$$$")[0].rstrip())
    mol_h = Chem.MolFromMolBlock(norm_block, removeHs=False, sanitize=True)
    if mol_h is None:
        mol_h = mol_orig

    rep_dir = work_dir / "fast_pb_repair"
    rep_dir.mkdir(parents=True, exist_ok=True)
    in_sdf = rep_dir / "repair_in.sdf"
    min_sdf = rep_dir / "repair_min.sdf"
    scored_sdf = rep_dir / "repair_scored.sdf"

    writer = Chem.SDWriter(str(in_sdf))
    writer.write(mol_h)
    writer.close()

    env = dict(os.environ, LD_LIBRARY_PATH=GNINA_LIB)
    cpu_threads = max(1, min(8, int(os.cpu_count() or 4)))
    gpu_flags = ["--no_gpu", "--cpu", str(cpu_threads)] if use_cpu else []

    cmd_min = [
        str(GNINA_BIN), "--receptor", str(receptor_pdb), "--ligand", str(in_sdf),
        *gpu_flags, "--local_only", "--minimize", "--scoring", "vinardo",
        "--cnn_scoring", "none", "--out", str(min_sdf),
    ]
    try:
        proc_min = subprocess.run(cmd_min, env=env, capture_output=True, text=True, timeout=60, check=False)
    except Exception:
        return None
    if proc_min.returncode != 0 or not min_sdf.is_file():
        return None

    min_chunks = split_native_records(min_sdf.read_text(errors="replace"))
    if not min_chunks:
        return None
    mol_min = mol_from_sdf(min_chunks[0])
    if mol_min is None:
        return None

    rmsd_res = receptor_frame_rmsd_mols(mol_orig, mol_min, allow_mcs=False, use_chirality=True)
    if rmsd_res is None or float(rmsd_res.rmsd) > 0.75:
        return None

    # 对修复后的单构象跑一次 PoseBusters 复核
    val_cfg = DockingConfig()
    val_cfg.center_x, val_cfg.center_y, val_cfg.center_z = box_cfg.center_x, box_cfg.center_y, box_cfg.center_z
    val_cfg.size_x, val_cfg.size_y, val_cfg.size_z = box_cfg.size_x, box_cfg.size_y, box_cfg.size_z
    val_cfg.system_class = "noncovalent_small_molecule"
    min_block = normalize_molblock_header(min_chunks[0].rstrip())
    orig_inf = getattr(pose_obj, "interaction_summary", None) or {}
    ns = SimpleNamespace(sdf_content=min_block, pdbqt_content="", interaction_summary=_build_val_summary(orig_inf, min_block))
    try:
        validate_poses([ns], str(receptor_pdb), val_cfg, rep_dir / "pb_val")
    except Exception:
        return None
    pv_after = dict(ns.interaction_summary.get("physical_validation") or {})
    if pv_after.get("status") != "pass":
        return None

    # PB 修复通过，仅用 1 次单构象 score_only 更新 Vinardo / CNNscore / CNNaffinity
    new_aff = getattr(pose_obj, "affinity", None)
    new_cnn = orig_inf.get("cnn_pose_score") or orig_inf.get("cnn_score")
    new_cnn_aff = orig_inf.get("cnn_affinity")

    cmd_sc = [
        str(GNINA_BIN), "--receptor", str(receptor_pdb), "--ligand", str(min_sdf),
        *gpu_flags, "--score_only", "--scoring", "vinardo",
        "--cnn_scoring", "rescore", "--out", str(scored_sdf),
    ]
    try:
        proc_sc = subprocess.run(cmd_sc, env=env, capture_output=True, text=True, timeout=60, check=False)
        if proc_sc.returncode == 0 and scored_sdf.is_file():
            sc_chunks = split_native_records(scored_sdf.read_text(errors="replace"))
            if sc_chunks:
                _, sc_props, _, _ = parse_native_record(normalize_molblock_header(sc_chunks[0].rstrip()))
                if sc_props.get("minimizedAffinity") is not None:
                    new_aff = float(sc_props["minimizedAffinity"])
                if sc_props.get("CNNscore") is not None:
                    new_cnn = float(sc_props["CNNscore"])
                if sc_props.get("CNNaffinity") is not None:
                    new_cnn_aff = float(sc_props["CNNaffinity"])
                min_block = normalize_molblock_header(sc_chunks[0].rstrip())
    except Exception:
        pass

    return {
        "sdf_block": min_block,
        "physical_validation": pv_after,
        "affinity": new_aff,
        "cnn_score": new_cnn,
        "cnn_affinity": new_cnn_aff,
        "repair_shift_A": round(float(rmsd_res.rmsd), 4),
    }


def _build_val_summary(orig_inf: Optional[Dict[str, Any]], sdf_block: str) -> Dict[str, Any]:
    """构造含预期 SMILES 的 PoseBusters 验证摘要字典，防止化学身份校验退化为 unknown。"""
    summary = dict(orig_inf or {})
    summary.pop("physical_validation", None)
    ms = summary.get("ligand_microstate") or {}
    if not (ms.get("smiles") or ms.get("canonical_smiles")):
        mol = mol_from_sdf(sdf_block)
        if mol is not None:
            try:
                smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
                summary["ligand_microstate"] = {"smiles": smi}
            except Exception:
                pass
    return summary


def _compute_fast_conservative_score(pose_obj: Any) -> float:
    """零自由参数保守物理-ML 双亲和力下界共识评分：CNNscore * min(max(0, CNNaffinity), max(0, -Vinardo))。"""
    if pose_obj is None:
        return 0.0
    inf = getattr(pose_obj, "interaction_summary", None) or {}
    try:
        cnn_score = float(inf.get("cnn_pose_score") or inf.get("cnn_score") or 0.0)
    except (TypeError, ValueError):
        cnn_score = 0.0
    try:
        vinardo = float(getattr(pose_obj, "affinity", None) or 0.0)
    except (TypeError, ValueError):
        vinardo = 0.0
    pos_vin = max(0.0, -vinardo)
    raw_cnna = inf.get("cnn_affinity")
    if raw_cnna is None:
        pos_cnna = pos_vin
    else:
        try:
            pos_cnna = max(0.0, float(raw_cnna))
        except (TypeError, ValueError):
            pos_cnna = pos_vin
    return max(0.0, cnn_score) * min(pos_cnna, pos_vin)


def _ensure_pose_pb_validation(
    pose_obj: Any,
    receptor_pdb: Path,
    box_cfg: DockingConfig,
    val_dir: Path,
) -> Dict[str, Any]:
    """对尚未经过 PoseBusters 审计的候选构象执行单构象惰性合规验证并回写缓存。"""
    p_inf = getattr(pose_obj, "interaction_summary", None)
    if p_inf is None:
        p_inf = {}
        pose_obj.interaction_summary = p_inf
    pv = dict(p_inf.get("physical_validation") or {})
    if str(pv.get("status") or "").lower() in ("pass", "fail", "error"):
        return pv
    sdf_raw = str(getattr(pose_obj, "sdf_content", "") or "")
    if not sdf_raw.strip() or not receptor_pdb.is_file():
        return pv
    val_cfg = DockingConfig()
    val_cfg.center_x, val_cfg.center_y, val_cfg.center_z = box_cfg.center_x, box_cfg.center_y, box_cfg.center_z
    val_cfg.size_x, val_cfg.size_y, val_cfg.size_z = box_cfg.size_x, box_cfg.size_y, box_cfg.size_z
    val_cfg.system_class = "noncovalent_small_molecule"
    norm_block = normalize_molblock_header(sdf_raw.split("$$$$")[0].rstrip())
    ns = SimpleNamespace(sdf_content=norm_block, pdbqt_content="", interaction_summary=_build_val_summary(p_inf, norm_block))
    try:
        validate_poses([ns], str(receptor_pdb), val_cfg, val_dir)
        pv = dict(ns.interaction_summary.get("physical_validation") or {})
        if pv:
            p_inf["physical_validation"] = pv
    except Exception:
        pass
    return pv


def _relax_ligand_internal_strain(
    sdf_block: str,
    receptor_pdb: Path,
    box_cfg: DockingConfig,
    work_dir: Path,
    existing_pv: Optional[Dict[str, Any]] = None,
    pose_summary: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """纯 CPU 轻度坐标约束 MMFF94s 分子内张力舒缓（消除键长/键角内能临界失败并严控 RMSD <= 0.20 Å）。"""
    pv_prev = existing_pv or {}
    er_before_raw = (pv_prev.get("raw_metrics") or {}).get("energy_ratio")
    er_before: Optional[float] = None
    if er_before_raw is not None:
        try:
            er_before = float(er_before_raw)
        except (TypeError, ValueError):
            er_before = None
    if str(pv_prev.get("status") or "").lower() == "pass" and er_before is not None and er_before <= 1.2:
        return None

    norm_block = normalize_molblock_header(str(sdf_block or "").split("$$$$")[0].rstrip())
    mol_in = Chem.MolFromMolBlock(norm_block, removeHs=False, sanitize=True)
    if mol_in is None or mol_in.GetNumConformers() == 0 or not receptor_pdb.is_file():
        return None
    mol_orig_noh = Chem.RemoveHs(mol_in)
    if mol_orig_noh is None or mol_orig_noh.GetNumAtoms() == 0:
        return None
    try:
        orig_smiles = Chem.MolToSmiles(mol_orig_noh, isomericSmiles=True)
    except Exception:
        return None

    has_explicit_h = any(a.GetAtomicNum() == 1 for a in mol_in.GetAtoms())
    try:
        mol_h = Chem.AddHs(mol_in, addCoords=True)
        mp = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if mp is None:
            return None
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp)
        if ff is None:
            return None
        for a in mol_h.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), 0.12, 80.0)
        ff.Minimize(maxIts=200)
    except Exception:
        return None

    try:
        mol_relaxed_noh = Chem.RemoveHs(mol_h)
        if mol_relaxed_noh is None:
            return None
        relaxed_smiles = Chem.MolToSmiles(mol_relaxed_noh, isomericSmiles=True)
        if relaxed_smiles != orig_smiles:
            return None
    except Exception:
        return None

    rmsd_res = receptor_frame_rmsd_mols(mol_orig_noh, mol_relaxed_noh, allow_mcs=False, use_chirality=True)
    if rmsd_res is None or float(rmsd_res.rmsd) > 0.20:
        return None

    mol_out = mol_h if has_explicit_h else mol_relaxed_noh
    new_mb = Chem.MolToMolBlock(mol_out)
    if "M  END" in new_mb and "M  END" in norm_block:
        tail = norm_block.split("M  END", 1)[1]
        relaxed_raw = new_mb.split("M  END", 1)[0] + "M  END" + tail
    else:
        relaxed_raw = new_mb
    relaxed_block = normalize_molblock_header(relaxed_raw.rstrip())

    val_dir = work_dir / "fast_strain_relax"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_cfg = DockingConfig()
    val_cfg.center_x, val_cfg.center_y, val_cfg.center_z = box_cfg.center_x, box_cfg.center_y, box_cfg.center_z
    val_cfg.size_x, val_cfg.size_y, val_cfg.size_z = box_cfg.size_x, box_cfg.size_y, box_cfg.size_z
    val_cfg.system_class = "noncovalent_small_molecule"
    val_sum = _build_val_summary(pose_summary, relaxed_block)
    ns = SimpleNamespace(sdf_content=relaxed_block, pdbqt_content="", interaction_summary=val_sum)
    try:
        validate_poses([ns], str(receptor_pdb), val_cfg, val_dir / "pb_val")
    except Exception:
        return None
    pv_after = dict(ns.interaction_summary.get("physical_validation") or {})
    if str(pv_after.get("status") or "").lower() != "pass":
        return None

    er_after_raw = (pv_after.get("raw_metrics") or {}).get("energy_ratio")
    if er_after_raw is not None and er_before is not None:
        try:
            er_after = float(er_after_raw)
            if er_after > max(1.2, er_before + 0.05):
                return None
        except (TypeError, ValueError):
            pass

    return {
        "sdf_block": relaxed_block,
        "physical_validation": pv_after,
        "relax_rmsd_A": round(float(rmsd_res.rmsd), 4),
    }


def run_agrodock_fast_docking(
    receptor_path: str | Path,
    start_sdf_path: str | Path,
    work_dir: str | Path,
    config: DockingConfig,
    *,
    input_kind: str = "sdf",
    declared_smiles_hint: Optional[str] = None,
    declared_state_id: Optional[str] = None,
    force_cpu: bool = False,
    native_seed: int = 42,
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """执行完整 AgroDock-Fast 多盒检索 + 跨盒农林物理-CNN 联合竞优 + 条件 PB 修复。"""
    rec_p = Path(receptor_path)
    lig_p = Path(start_sdf_path)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    use_cpu = _should_use_cpu_fast(force_cpu=force_cpu)

    pockets = resolve_fast_candidate_pockets(rec_p, work, config)
    box_sx = max(26.0, float(getattr(config, "size_x", 26.0) or 26.0))
    box_sy = max(26.0, float(getattr(config, "size_y", 26.0) or 26.0))
    box_sz = max(26.0, float(getattr(config, "size_z", 26.0) or 26.0))

    pocket_runs: List[Dict[str, Any]] = []

    def _run_one_box(rank_idx: int, pocket: Dict[str, Any]) -> Dict[str, Any]:
        if progress_cb is not None:
            progress_cb(
                f"fast_docking_p{rank_idx + 1}",
                f"AgroDock-Fast ({'CPU' if use_cpu else 'GPU'})：正在搜索候选口袋 P{rank_idx + 1}...",
            )
        svc = DockingService()
        svc.work_dir = work / f"fast_p{rank_idx + 1}"
        cfg = deepcopy(config)
        cfg.center_x, cfg.center_y, cfg.center_z = [float(v) for v in pocket["center"]]
        cfg.size_x, cfg.size_y, cfg.size_z = box_sx, box_sy, box_sz
        res = run_native_baseline(
            svc,
            cfg,
            str(rec_p),
            str(lig_p),
            declared_smiles_hint=declared_smiles_hint,
            declared_state_id=declared_state_id,
            input_kind=input_kind,
            export_bundle=False,
            native_seed=native_seed,
            fast_mode=True,
            force_cpu=force_cpu,
        )
        rd = res.research_decision or {}
        ordered, pri, cnn_v = _ordered_poses_and_primary(res)
        qualified = rd.get("delivery_status") == "qualified_candidate"
        rule_d = rd.get("native_selection_trigger") == "same_box_dominant_cnn_pose_qualified"

        rec_nat = svc.work_dir / "native_inputs" / "receptor.pdb"
        aff_v = float(getattr(pri, "affinity", 0.0) or 0.0) if pri is not None else 0.0
        ps_inf = (getattr(pri, "interaction_summary", None) or {}) if pri is not None else {}
        pb_st = str((ps_inf.get("physical_validation") or {}).get("status") or "").lower()

        agro_gate = None
        agro_ciq = 0.5
        metal_coord = False
        hard_blockers: List[str] = []
        if pri is not None and getattr(pri, "sdf_content", None) and rec_nat.is_file():
            try:
                agro_gate = evaluate_agro_trust_gate(
                    receptor_pdb_path=str(rec_nat),
                    ligand_sdf_block=str(pri.sdf_content),
                    affinity_vinardo=getattr(pri, "affinity", None),
                    cnn_score=cnn_v,
                    posebusters_valid=(pb_st == "pass") if pb_st else None,
                )
                ps_inf["agro_trust_gate"] = agro_gate
                agro_ciq = float((agro_gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.5)
                metal_coord = bool((agro_gate.get("metal_coordination") or {}).get("metal_coordinated"))
                hard_blockers = list(agro_gate.get("hard_blockers") or [])
            except Exception:
                pass

        box_top_score = max((_compute_fast_conservative_score(p) for p in ordered), default=0.0)
        return {
            "rank_idx": rank_idx,
            "pocket": pocket,
            "cfg": cfg,
            "service": svc,
            "result": res,
            "rd": rd,
            "ordered": ordered,
            "primary": pri,
            "cnn_score": float(cnn_v),
            "affinity": getattr(pri, "affinity", None) if pri is not None else None,
            "qualified": bool(qualified),
            "rule_d": bool(rule_d),
            "agro_gate": agro_gate,
            "agro_ciq": round(agro_ciq, 4),
            "metal_coordinated": metal_coord,
            "hard_blockers": hard_blockers,
            "composite_score": round(box_top_score, 4),
            "rec_nat": rec_nat,
        }

    # 1. 常态搜索 Top-2 去重口袋（彻底消除 P1 假阳性早停）
    for idx in range(min(2, len(pockets))):
        pocket_runs.append(_run_one_box(idx, pockets[idx]))

    # 2. 若前两盒均未获得高置信合格解，按条件补搜 P3
    any_qualified = any(r["qualified"] for r in pocket_runs)
    max_cnn = max((r["cnn_score"] for r in pocket_runs), default=0.0)
    max_ciq = max((r["agro_ciq"] for r in pocket_runs), default=0.0)
    if len(pockets) >= 3 and (not any_qualified or (max_cnn < 0.65 and max_ciq < 0.70)):
        p3 = pockets[2]
        p3_prob = float(p3.get("probability") or 0.0)
        p3_rank = int(p3.get("rank") or 3) if str(p3.get("rank") or "").isdigit() else 3
        if p3_prob >= 0.30 or p3_rank <= 3:
            pocket_runs.append(_run_one_box(2, p3))

    # 3. 跨盒全池零自由参数保守物理-ML 下界共识排序 + 惰性 PoseBusters 前 5 合规择优
    ranked_pool: List[Tuple[Dict[str, Any], Any, float]] = []
    for r_dict in pocket_runs:
        box_ctr = [r_dict["cfg"].center_x, r_dict["cfg"].center_y, r_dict["cfg"].center_z]
        for pose_obj in r_dict["ordered"]:
            sc = _compute_fast_conservative_score(pose_obj)
            p_inf = getattr(pose_obj, "interaction_summary", None)
            if p_inf is None:
                p_inf = {}
                pose_obj.interaction_summary = p_inf
            p_inf["fast_conservative_score"] = round(sc, 4)
            p_inf["fast_box_index"] = int(r_dict["rank_idx"]) + 1
            p_inf["fast_box_center"] = box_ctr
            ranked_pool.append((r_dict, pose_obj, sc))

    ranked_pool.sort(key=lambda item: (item[2], -int(item[0]["rank_idx"])), reverse=True)

    pb_local_repaired = False
    strain_relaxed = False
    winner_run = pocket_runs[0]
    winner_pose = winner_run["primary"]
    winner_score = 0.0

    if ranked_pool:
        head_run, head_pose, head_score = ranked_pool[0]
        winner_run, winner_pose, winner_score = head_run, head_pose, head_score
        pv0 = _ensure_pose_pb_validation(
            head_pose, head_run["rec_nat"], head_run["cfg"], head_run["service"].work_dir / "fast_lazy_pb_0"
        )
        if str(pv0.get("status") or "").lower() != "pass":
            repaired = (
                _run_gnina_local_pb_repair(
                    head_run["rec_nat"], head_pose, head_run["cfg"], head_run["service"].work_dir, use_cpu=use_cpu
                )
                if head_run["rec_nat"].is_file()
                else None
            )
            if repaired is not None:
                h_inf = head_pose.interaction_summary or {}
                head_pose.sdf_content = repaired["sdf_block"]
                head_pose.affinity = repaired["affinity"]
                h_inf["physical_validation"] = repaired["physical_validation"]
                if repaired["cnn_score"] is not None:
                    h_inf["cnn_pose_score"] = repaired["cnn_score"]
                if repaired["cnn_affinity"] is not None:
                    h_inf["cnn_affinity"] = repaired["cnn_affinity"]
                h_inf["pb_local_repaired"] = True
                h_inf["pb_local_repair_shift_A"] = repaired["repair_shift_A"]
                pb_local_repaired = True
            else:
                # 若第 1 名 PB 修复未果，惰性核查第 2..5 名，选取首个物理合规候选
                for idx_c, (cand_run, cand_pose, cand_sc) in enumerate(ranked_pool[1:5], 1):
                    pvc = _ensure_pose_pb_validation(
                        cand_pose,
                        cand_run["rec_nat"],
                        cand_run["cfg"],
                        cand_run["service"].work_dir / f"fast_lazy_pb_{idx_c}",
                    )
                    if str(pvc.get("status") or "").lower() == "pass":
                        winner_run, winner_pose, winner_score = cand_run, cand_pose, cand_sc
                        break

    # 4. 末端坐标约束 MMFF94s 分子内张力舒缓 + 农林门控刷新
    if winner_pose is not None:
        w_inf = winner_pose.interaction_summary or {}
        winner_pose.interaction_summary = w_inf
        pv_cur = dict(w_inf.get("physical_validation") or {})
        if winner_run["rec_nat"].is_file() and getattr(winner_pose, "sdf_content", None):
            relaxed = _relax_ligand_internal_strain(
                str(winner_pose.sdf_content),
                winner_run["rec_nat"],
                winner_run["cfg"],
                winner_run["service"].work_dir,
                existing_pv=pv_cur,
                pose_summary=w_inf,
            )
            if relaxed is not None:
                winner_pose.sdf_content = relaxed["sdf_block"]
                pv_cur = relaxed["physical_validation"]
                w_inf["physical_validation"] = pv_cur
                w_inf["strain_relaxed"] = True
                w_inf["strain_relax_rmsd_A"] = relaxed["relax_rmsd_A"]
                strain_relaxed = True

        try:
            winner_cnn = float(w_inf.get("cnn_pose_score") or w_inf.get("cnn_score") or 0.0)
        except (TypeError, ValueError):
            winner_cnn = 0.0
        pv_pass = str(pv_cur.get("status") or "").lower() == "pass"

        if winner_run["rec_nat"].is_file() and getattr(winner_pose, "sdf_content", None):
            try:
                ag_refreshed = evaluate_agro_trust_gate(
                    receptor_pdb_path=str(winner_run["rec_nat"]),
                    ligand_sdf_block=str(winner_pose.sdf_content),
                    affinity_vinardo=getattr(winner_pose, "affinity", None),
                    cnn_score=winner_cnn,
                    posebusters_valid=pv_pass if pv_cur else None,
                )
                w_inf["agro_trust_gate"] = ag_refreshed
                winner_run["agro_gate"] = ag_refreshed
            except Exception:
                pass

        if pv_pass:
            w_inf["delivery_status"] = "qualified_candidate"
            winner_run["rd"]["delivery_status"] = "qualified_candidate"
            winner_run["qualified"] = True

        cid_tag = w_inf.get("research_candidate_id") or f"fast_box{winner_run['rank_idx'] + 1}_m{getattr(winner_pose, 'mode', 1)}"
        w_inf["research_candidate_id"] = cid_tag
        winner_run["rd"]["delivery_candidate_id"] = cid_tag
        winner_run["rd"]["primary_candidate_id"] = cid_tag
        winner_run["primary"] = winner_pose
        winner_run["cnn_score"] = winner_cnn
        winner_run["affinity"] = getattr(winner_pose, "affinity", None)
        winner_run["composite_score"] = round(winner_score, 4)

    all_poses = [winner_pose] if winner_pose is not None else []
    for _, p_item, _ in ranked_pool:
        if p_item is not winner_pose:
            all_poses.append(p_item)
        if len(all_poses) >= 20:
            break

    best_res = winner_run["result"]
    best_res.poses = all_poses

    return {
        "best_result": best_res,
        "best_run": winner_run,
        "pocket_runs": pocket_runs,
        "n_boxes_searched": len(pocket_runs),
        "rule_d_promoted": bool(winner_run["rule_d"]),
        "pb_local_repaired": pb_local_repaired,
        "strain_relaxed": strain_relaxed,
        "use_cpu_two_stage": use_cpu,
        "winning_box_center": [winner_run["cfg"].center_x, winner_run["cfg"].center_y, winner_run["cfg"].center_z],
        "winning_box_size": [box_sx, box_sy, box_sz],
        "agro_gate": winner_run["agro_gate"],
        "receptor_native_path": winner_run["rec_nat"],
    }


def _extract_ledger_props(work_dir: Path, pid: str) -> Dict[int, Dict[str, Any]]:
    """读取单盒原生对接记录账本中各 record_index 的 CNNscore / CNNaffinity / minimizedAffinity。"""
    out: Dict[int, Dict[str, Any]] = {}
    ledger_path = Path(work_dir) / f"native_two_call_{pid}" / "native_records_ledger.json"
    if not ledger_path.is_file():
        return out
    try:
        led = json.loads(ledger_path.read_text(encoding="utf-8"))
        for row in led.get("records") or []:
            rec_idx = row.get("record_index")
            if rec_idx is not None:
                out[int(rec_idx)] = dict(row.get("properties") or {})
    except (OSError, ValueError, TypeError):
        return {}
    return out


def select_best_multi_pocket_candidate(
    results: Dict[str, Any],
    work_dir: str | Path,
) -> Dict[str, Any]:
    """AgroDock-Pro 跨盒全池零自由参数保守物理-ML 下界共识竞优（兼容旧 CNN 差值回退）。

    对所有已成功搜索的口袋（p1/p2/p3/boundary_rescue 等）扫描物理合格候选构象，
    以零自由参数保守下界公式 `CNNscore * min(max(0, CNNaffinity), max(0, -Vinardo))`
    进行跨盒联合择优；当输入缺失完整亲和力指标时自动回退至旧版 `p2.cnn > p1.cnn + 0.05` 策略。
    """
    wd = Path(work_dir)
    if not results:
        return {
            "primary": None,
            "reason": "no_qualified_native",
            "selection_mode": "empty",
            "p1": None,
            "p2": None,
            "p3": None,
            "pocket_scores": {},
        }

    per_pocket_best: Dict[str, Dict[str, Any]] = {}
    all_entries: List[Dict[str, Any]] = []

    for pid, res in results.items():
        if res is None:
            continue
        rd = getattr(res, "research_decision", None) or {}
        if rd.get("delivery_status") != "qualified_candidate":
            continue

        ledger_map = _extract_ledger_props(wd, pid)
        poses_list = list(getattr(res, "poses", None) or [])
        cand_meta = rd.get("native_delivered_candidate") or {}
        default_cid = cand_meta.get("candidate_id") or rd.get("delivery_candidate_id")
        default_rec = cand_meta.get("record_index")

        passing_poses = [
            p for p in poses_list
            if str(((getattr(p, "interaction_summary", None) or {}).get("physical_validation") or {}).get("status") or "").lower() == "pass"
        ]
        # 若结果未标注逐构象 physical_validation（如极简测试桩），按已交付 record_index 构造候选
        candidate_objs: List[Any] = passing_poses if passing_poses else poses_list

        pocket_entries: List[Dict[str, Any]] = []
        for idx_p, pose_obj in enumerate(candidate_objs):
            inf = dict(getattr(pose_obj, "interaction_summary", None) or {})
            cid = inf.get("research_candidate_id") or (default_cid if idx_p == 0 else None)
            rec_idx = inf.get("native_record_index")
            if rec_idx is None and cid == default_cid:
                rec_idx = default_rec
            if cid is None or rec_idx is None:
                continue

            lprops = ledger_map.get(int(rec_idx), {}) if rec_idx is not None else {}
            cnn = inf.get("cnn_pose_score")
            if cnn is None:
                cnn = inf.get("cnn_score")
            if cnn is None:
                cnn = lprops.get("CNNscore")

            cnn_aff = inf.get("cnn_affinity")
            if cnn_aff is None:
                cnn_aff = lprops.get("CNNaffinity")

            aff = getattr(pose_obj, "affinity", None)
            if aff is None:
                aff = lprops.get("minimizedAffinity")

            cnn_f: Optional[float] = None
            try:
                if cnn is not None:
                    cnn_f = float(cnn)
            except (TypeError, ValueError):
                cnn_f = None

            aff_f: Optional[float] = None
            try:
                if aff is not None:
                    aff_f = float(aff)
            except (TypeError, ValueError):
                aff_f = None

            cnn_aff_f: Optional[float] = None
            try:
                if cnn_aff is not None:
                    cnn_aff_f = float(cnn_aff)
            except (TypeError, ValueError):
                cnn_aff_f = None

            has_conserv_inputs = (cnn_f is not None) and (aff_f is not None) and (cnn_aff_f is not None or aff_f < 0)
            if has_conserv_inputs:
                proxy_inf = dict(inf)
                proxy_inf["cnn_pose_score"] = cnn_f
                if cnn_aff_f is not None:
                    proxy_inf["cnn_affinity"] = cnn_aff_f
                proxy = SimpleNamespace(affinity=aff_f, interaction_summary=proxy_inf)
                conserv_score = float(_compute_fast_conservative_score(proxy))
            else:
                conserv_score = -1.0

            entry = {
                "pocket_id": pid,
                "candidate_id": cid,
                "record": rec_idx,
                "cnn": cnn_f,
                "affinity": aff_f,
                "cnn_affinity": cnn_aff_f,
                "conservative_score": round(conserv_score, 4) if conserv_score >= 0 else None,
                "_sort_score": conserv_score,
            }
            pocket_entries.append(entry)

        # 若 poses 为空但 native_delivered_candidate 完整（例如最小化 ledger 桩测试）
        if not pocket_entries and default_cid is not None and default_rec is not None:
            lprops = ledger_map.get(int(default_rec), {})
            try:
                cnn_f = float(lprops["CNNscore"]) if lprops.get("CNNscore") is not None else None
            except (TypeError, ValueError):
                cnn_f = None
            try:
                aff_f = float(lprops["minimizedAffinity"]) if lprops.get("minimizedAffinity") is not None else None
            except (TypeError, ValueError):
                aff_f = None
            try:
                cnn_aff_f = float(lprops["CNNaffinity"]) if lprops.get("CNNaffinity") is not None else None
            except (TypeError, ValueError):
                cnn_aff_f = None

            if cnn_f is not None and aff_f is not None and cnn_aff_f is not None:
                proxy = SimpleNamespace(
                    affinity=aff_f,
                    interaction_summary={"cnn_pose_score": cnn_f, "cnn_affinity": cnn_aff_f},
                )
                conserv_score = float(_compute_fast_conservative_score(proxy))
            else:
                conserv_score = -1.0

            pocket_entries.append({
                "pocket_id": pid,
                "candidate_id": default_cid,
                "record": default_rec,
                "cnn": cnn_f,
                "affinity": aff_f,
                "cnn_affinity": cnn_aff_f,
                "conservative_score": round(conserv_score, 4) if conserv_score >= 0 else None,
                "_sort_score": conserv_score,
            })

        if not pocket_entries:
            continue

        pocket_entries.sort(
            key=lambda e: (
                e["_sort_score"],
                float(e["cnn"] if e["cnn"] is not None else -1.0),
                -float(e["affinity"] if e["affinity"] is not None else 0.0),
            ),
            reverse=True,
        )
        per_pocket_best[pid] = {k: v for k, v in pocket_entries[0].items() if k != "_sort_score"}
        all_entries.extend(pocket_entries)

    if not all_entries:
        return {
            "primary": None,
            "reason": "no_qualified_native",
            "selection_mode": "empty",
            "p1": None,
            "p2": None,
            "p3": None,
            "pocket_scores": {},
        }

    # 若跨口袋池中至少存在可用零自由参数保守评分，则全池统一竞优；否则平滑回退旧 CNN 规则
    scored_entries = [e for e in all_entries if e["_sort_score"] > 0.0]
    if scored_entries:
        scored_entries.sort(
            key=lambda e: (
                e["_sort_score"],
                float(e["cnn"] if e["cnn"] is not None else -1.0),
                -float(e["affinity"] if e["affinity"] is not None else 0.0),
                1 if e["pocket_id"] == "p1" else 0,
            ),
            reverse=True,
        )
        win_raw = scored_entries[0]
        winner = {k: v for k, v in win_raw.items() if k != "_sort_score"}
        return {
            "primary": winner,
            "reason": "pro_conservative_multibox_consensus",
            "selection_mode": "conservative_lower_bound",
            "p1": per_pocket_best.get("p1"),
            "p2": per_pocket_best.get("p2"),
            "p3": per_pocket_best.get("p3"),
            "pocket_scores": per_pocket_best,
        }

    # 回退至既有 p1/p2 CNN 差值判定（兼顾 p3 等其他口袋）
    p1 = per_pocket_best.get("p1")
    p2 = per_pocket_best.get("p2")
    if p1 is not None and p2 is not None:
        if p2.get("cnn") is not None and p1.get("cnn") is not None and float(p2["cnn"]) > float(p1["cnn"]) + 0.05:
            return {
                "primary": p2,
                "reason": "native_preservation_cnn_diff",
                "selection_mode": "legacy_cnn_fallback",
                "p1": p1,
                "p2": p2,
                "p3": per_pocket_best.get("p3"),
                "pocket_scores": per_pocket_best,
            }
        return {
            "primary": p1,
            "reason": "p1_qualified_first",
            "selection_mode": "legacy_cnn_fallback",
            "p1": p1,
            "p2": p2,
            "p3": per_pocket_best.get("p3"),
            "pocket_scores": per_pocket_best,
        }
    first_pid = next(iter(per_pocket_best))
    chosen = per_pocket_best[first_pid]
    return {
        "primary": chosen,
        "reason": "p1_qualified_first" if first_pid == "p1" else (
            "p1_pool_exhausted_p2_qualified" if first_pid == "p2" else f"fallback_{first_pid}_qualified"
        ),
        "selection_mode": "legacy_cnn_fallback",
        "p1": p1,
        "p2": p2,
        "p3": per_pocket_best.get("p3"),
        "pocket_scores": per_pocket_best,
    }


def repair_failed_pocket_pool_pose(
    raw_pocket_results: List[Tuple[str, Any, DockingConfig, Path]],
    fallback_receptor: str | Path,
    *,
    use_cpu: bool = False,
) -> Optional[Dict[str, Any]]:
    """当 Pro 全部已搜口袋未产生合格解时，对保守分最高的候选执行局部 PB 几何最小化修复。"""
    candidates: List[Tuple[float, str, Any, Any, DockingConfig, Path]] = []
    for pid, res, pconfig, p_work_dir in raw_pocket_results:
        if res is None:
            continue
        for pose_obj in (getattr(res, "poses", None) or [])[:10]:
            if not getattr(pose_obj, "sdf_content", None):
                continue
            sc = _compute_fast_conservative_score(pose_obj)
            candidates.append((sc, pid, res, pose_obj, pconfig, Path(p_work_dir)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _, pid, res, pose_obj, pconfig, p_work_dir in candidates[:3]:
        rec_nat = p_work_dir / "native_inputs" / "receptor.pdb"
        rec_p = rec_nat if rec_nat.is_file() else Path(fallback_receptor)
        if not rec_p.is_file():
            continue
        repaired = _run_gnina_local_pb_repair(rec_p, pose_obj, pconfig, p_work_dir, use_cpu=use_cpu)
        if repaired is None:
            continue

        inf = getattr(pose_obj, "interaction_summary", None)
        if not isinstance(inf, dict):
            inf = {}
            pose_obj.interaction_summary = inf
        pose_obj.sdf_content = repaired["sdf_block"]
        if repaired.get("affinity") is not None:
            pose_obj.affinity = repaired["affinity"]
        inf["physical_validation"] = repaired["physical_validation"]
        if repaired.get("cnn_score") is not None:
            inf["cnn_pose_score"] = repaired["cnn_score"]
        if repaired.get("cnn_affinity") is not None:
            inf["cnn_affinity"] = repaired["cnn_affinity"]
        inf["pb_local_repaired"] = True
        inf["pb_local_repair_shift_A"] = repaired["repair_shift_A"]

        rec_idx = inf.get("native_record_index") or int(getattr(pose_obj, "mode", 1) or 1)
        inf["native_record_index"] = rec_idx
        cid_tag = inf.get("research_candidate_id") or (
            "pro_pb_repaired_" + hashlib.sha256(f"{pid}:{rec_idx}:{repaired['sdf_block'][:120]}".encode()).hexdigest()[:16]
        )
        inf["research_candidate_id"] = cid_tag

        rd = getattr(res, "research_decision", None)
        if not isinstance(rd, dict):
            rd = {}
            res.research_decision = rd
        rd["delivery_status"] = "qualified_candidate"
        rd["delivery_candidate_id"] = cid_tag
        rd["primary_candidate_id"] = cid_tag
        rd["display_candidate_id"] = cid_tag
        rd["blockers"] = []
        rd["native_selection_trigger"] = "pro_pb_local_repair_recovered"
        rd["native_delivered_candidate"] = {
            "record_index": rec_idx,
            "candidate_id": cid_tag,
            "record_sha256": inf.get("native_record_sha256"),
        }
        return {
            "pocket_id": pid,
            "result": res,
            "candidate_id": cid_tag,
            "record_index": rec_idx,
            "repair_shift_A": repaired["repair_shift_A"],
        }
    return None


def relax_pose_dict_internal_strain(
    receptor_pdb: str | Path,
    pose_dict: Dict[str, Any],
    box_cfg: DockingConfig,
    work_dir: str | Path,
    *,
    use_cpu: bool = False,
) -> Optional[Dict[str, Any]]:
    """对已序列化为字典的 AgroDock-Pro 交付 Top-1 执行轻度约束 MMFF94s 分子内张力舒缓。"""
    del use_cpu  # _relax_ligand_internal_strain 为纯 CPU MMFF94s + PoseBusters 验证
    rec_p = Path(receptor_pdb)
    if not isinstance(pose_dict, dict) or not rec_p.is_file():
        return None
    sdf_raw = str(pose_dict.get("sdf_content") or "")
    if not sdf_raw.strip():
        return None

    inf = pose_dict.get("interaction_summary")
    if not isinstance(inf, dict):
        inf = {}
        pose_dict["interaction_summary"] = inf
    existing_pv = dict(inf.get("physical_validation") or {})
    try:
        relaxed = _relax_ligand_internal_strain(
            sdf_raw,
            rec_p,
            box_cfg,
            Path(work_dir),
            existing_pv=existing_pv,
            pose_summary=inf,
        )
    except Exception:
        return None
    if not isinstance(relaxed, dict) or not relaxed.get("sdf_block"):
        return None

    pose_dict["sdf_content"] = relaxed["sdf_block"]
    if relaxed.get("affinity") is not None:
        pose_dict["affinity"] = relaxed["affinity"]
    if relaxed.get("cnn_score") is not None:
        inf["cnn_pose_score"] = relaxed["cnn_score"]
    if relaxed.get("cnn_affinity") is not None:
        inf["cnn_affinity"] = relaxed["cnn_affinity"]
    if isinstance(relaxed.get("physical_validation"), dict):
        inf["physical_validation"] = relaxed["physical_validation"]
    inf["strain_relaxed"] = True
    if relaxed.get("relax_rmsd_A") is not None:
        inf["strain_relax_rmsd_A"] = relaxed["relax_rmsd_A"]
        inf["strain_relax_shift_A"] = relaxed["relax_rmsd_A"]
    if relaxed.get("strain_delta_energy_kcal") is not None:
        inf["strain_delta_energy_kcal"] = relaxed["strain_delta_energy_kcal"]

    return {
        "sdf_block": relaxed["sdf_block"],
        "physical_validation": inf.get("physical_validation"),
        "relax_rmsd_A": relaxed.get("relax_rmsd_A"),
        "strain_delta_energy_kcal": relaxed.get("strain_delta_energy_kcal"),
    }
