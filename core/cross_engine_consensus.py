"""跨范式三维空间物理仲裁与共折叠种子零畸变晶体精修引擎。

核心科学原则（严格零晶体配体泄露）：
1. 零畸变晶体回注精修（Zero-Distortion Crystal Refinement）：
   先检验共折叠/扩散种子在实验晶体受体上的 PoseBusters 合规性与打分；
   若原始种子已 PB-valid，仅在不破坏 PB 合规且位移 <= 0.75 Å、CNN 不降的前提下采纳局部微调，
   严防自由最小化把亚埃级好构象推偏或引入几何碰撞；
   若原始种子 PB-invalid，依次尝试 GNINA 局部最小化与 OpenMM 谐波约束 PB 修复。
2. 同腔 PB 几何救治（Channel 0）：
   主锚点虽处于正确口袋却因局部原子/键角碰撞导致 PB-invalid 时，优先采用同腔 PB-valid 共折叠构象，
   否则调用轻量 OpenMM 谐波修复。
3. 统一口袋级跨范式对称仲裁（Channels 1–6）：
   - Channel 1：GNINA 采样池 × Boltz-2 3D 空间共振（双范式交叉验证）；
   - Channel 2：Boltz-2 × DiffDock-L 跨范式 AI 共振突破假口袋局部极值；
   - Channel 3：高置信共折叠补偿弱/探索性物理主锚点；
   - Channel 4：GNINA 采样池 × DiffDock-L 同腔/近邻共振；
   - Channel 5：Boltz-2 × DiffDock-L 宽共振协同晶体精修；
   - Channel 6：Boltz-2 × Protenix 双共折叠黄金共振或高置信四引擎救援。
4. 否定后共识强制切换（Veto-Triggered Replacement）：
   一旦跨引擎分歧门控明确将 Primary 判定为假阳性（双异构共识异位否决、三方离散+正结合能、
   或四方共识异位否决），立即在晶体上评估触发否决的 PB-valid 共识候选并执行安全替换，
   彻底消除“判为假阳性却仍交回错误口袋废解”的割裂问题。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem

from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
from app.modules.analysis.openmm_ifd_refiner import repair_pose_geometry_openmm
from app.modules.analysis.physical_validation import validate_poses
from app.modules.analysis.plip_analyzer import PLIPAnalyzer
from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols
from app.services.docking_service import DockingConfig

from app.core.runtime_paths import build_runtime_env, resolve_binary

_DEFAULT_GNINA_BIN = "/usr/local/bin/gnina.real" if Path("/usr/local/bin/gnina.real").is_file() else "/usr/local/bin/gnina"
_DEFAULT_GNINA_LIB = ""


def _pose_summary(pose: Any) -> Dict[str, Any]:
    if isinstance(pose, dict):
        return pose.get("interaction_summary") or {}
    return getattr(pose, "interaction_summary", None) or {}


def _pose_sdf(pose: Any) -> str:
    if isinstance(pose, dict):
        return str(pose.get("sdf_content") or "")
    return str(getattr(pose, "sdf_content", None) or "")


def _pose_affinity(pose: Any) -> Optional[float]:
    val = pose.get("affinity") if isinstance(pose, dict) else getattr(pose, "affinity", None)
    return float(val) if val is not None else None


def _first_sdf_block(sdf_text: str) -> str:
    txt = str(sdf_text or "")
    if "$$$$" in txt:
        head = txt.split("$$$$", 1)[0]
        return head.rstrip("\r\n") + "\n$$$$\n" if head.strip() else ""
    return (txt.rstrip("\r\n") + "\n$$$$\n") if txt.strip() else ""


def _resolve_gnina_bin() -> str:
    resolved = resolve_binary(
        ["gnina.real", "gnina"],
        env_vars=("AGRODOCK_GNINA_BIN",),
        extra_paths=("/usr/local/bin/gnina.real", "/usr/local/bin/gnina"),
    )
    return resolved or _DEFAULT_GNINA_BIN


def _run_gnina_score_only(receptor_pdb: Path, sdf_path: Path) -> Dict[str, Optional[float]]:
    gnina_bin = _resolve_gnina_bin()
    env = build_runtime_env(dict(os.environ))
    cmd = [
        gnina_bin,
        "--receptor", str(receptor_pdb),
        "--ligand", str(sdf_path),
        "--score_only",
        "--scoring", "vinardo",
        "--cnn_scoring", "rescore",
    ]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    except Exception:
        return {}
    if proc.returncode != 0:
        return {}
    out: Dict[str, Optional[float]] = {}
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("Affinity:"):
            try:
                out["affinity"] = float(s.split()[1])
            except Exception:
                pass
        elif s.startswith("CNNscore:"):
            try:
                out["cnn_score"] = float(s.split()[1])
            except Exception:
                pass
        elif s.startswith("CNNaffinity:"):
            try:
                out["cnn_affinity"] = float(s.split()[1])
            except Exception:
                pass
    return out


def _run_gnina_local_minimize(receptor_pdb: Path, sdf_path: Path, out_sdf: Path) -> Optional[Dict[str, Any]]:
    gnina_bin = _resolve_gnina_bin()
    env = build_runtime_env(dict(os.environ))
    cmd = [
        gnina_bin,
        "--receptor", str(receptor_pdb),
        "--ligand", str(sdf_path),
        "--local_only",
        "--minimize",
        "--scoring", "vinardo",
        "--cnn_scoring", "rescore",
        "--out", str(out_sdf),
    ]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    except Exception:
        return None
    if proc.returncode != 0 or not out_sdf.is_file():
        return None
    min_text = _first_sdf_block(out_sdf.read_text(errors="replace"))
    if not min_text:
        return None
    sup = Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=True)
    mol = sup[0] if (sup is not None and len(sup) > 0) else None
    if mol is None:
        return None
    aff = None
    cnn = None
    for k, target in (("minimizedAffinity", "aff"), ("CNNscore", "cnn")):
        if mol.HasProp(k):
            try:
                val = float(mol.GetProp(k))
                if target == "aff":
                    aff = val
                else:
                    cnn = val
            except Exception:
                pass
    if aff is None or cnn is None:
        sc = _run_gnina_score_only(receptor_pdb, out_sdf)
        aff = aff if aff is not None else sc.get("affinity")
        cnn = cnn if cnn is not None else sc.get("cnn_score")
    return {"sdf_block": min_text, "affinity": aff, "cnn_score": cnn, "mol": mol}


def _infer_smiles_from_sdf(sdf_block: str, fallback: str = "") -> str:
    if fallback:
        return str(fallback).strip()
    m = mol_from_sdf(sdf_block)
    if m is None:
        return ""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
    except Exception:
        return ""


def _build_pose_box_config(sdf_block: str) -> DockingConfig:
    m = mol_from_sdf(sdf_block)
    if m is not None and m.GetNumConformers() > 0:
        conf = m.GetConformer()
        pts = [conf.GetAtomPosition(i) for i in range(m.GetNumAtoms())]
        cx = sum(p.x for p in pts) / len(pts)
        cy = sum(p.y for p in pts) / len(pts)
        cz = sum(p.z for p in pts) / len(pts)
    else:
        cx = cy = cz = 0.0
    return DockingConfig(
        center_x=float(cx),
        center_y=float(cy),
        center_z=float(cz),
        size_x=32.0,
        size_y=32.0,
        size_z=32.0,
        system_class="noncovalent_small_molecule",
    )


def _validate_single_sdf(
    receptor_pdb: Path,
    sdf_block: str,
    out_dir: Path,
    *,
    ligand_smiles: str = "",
) -> Tuple[bool, str]:
    smi = _infer_smiles_from_sdf(sdf_block, fallback=ligand_smiles)
    ns = SimpleNamespace(
        sdf_content=sdf_block,
        pdbqt_content="",
        interaction_summary={"ligand_microstate": {"smiles": smi}} if smi else {},
    )
    cfg = _build_pose_box_config(sdf_block)
    validate_poses([ns], str(receptor_pdb), cfg, out_dir)
    st = str(((ns.interaction_summary.get("physical_validation") or {}).get("status") or "unknown")).lower()
    return (st == "pass"), st


def _calc_pair_rmsd(mol_a: Any, mol_b: Any) -> Optional[float]:
    if mol_a is None or mol_b is None:
        return None
    res = receptor_frame_rmsd_mols(mol_a, mol_b, allow_mcs=False, use_chirality=True)
    return float(res.rmsd) if res is not None else None


def refine_seed_on_crystal_receptor(
    receptor_pdb_path: str | Path,
    seed_sdf_block: str,
    work_dir: Optional[str | Path] = None,
    *,
    ligand_smiles: str = "",
) -> Dict[str, Any]:
    """零畸变共折叠种子晶体回注精修：保护已合规的亚埃构象不被推偏，仅在需要且安全时做修复。"""
    rec_path = Path(receptor_pdb_path).resolve()
    seed_clean = _first_sdf_block(seed_sdf_block)
    seed_mol = mol_from_sdf(seed_clean) if seed_clean else None
    if not rec_path.is_file() or seed_mol is None:
        return {"available": False, "reason": "invalid_receptor_or_seed"}

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="seed_ref_")
        wdir = Path(tmp_ctx.name)
    else:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)

    try:
        seed_sdf_p = wdir / "seed.sdf"
        min_sdf_p = wdir / "seed_min.sdf"
        seed_sdf_p.write_text(seed_clean, encoding="utf-8")

        raw_sc = _run_gnina_score_only(rec_path, seed_sdf_p)
        raw_aff = raw_sc.get("affinity")
        raw_cnn = raw_sc.get("cnn_score")
        raw_pb_valid, raw_pb_status = _validate_single_sdf(
            rec_path, seed_clean, wdir / "pb_raw", ligand_smiles=ligand_smiles,
        )

        chosen_sdf = seed_clean
        chosen_aff = raw_aff
        chosen_cnn = raw_cnn
        chosen_pb_valid = raw_pb_valid
        chosen_pb_status = raw_pb_status
        minimized_used = False
        openmm_repaired_used = False
        seed_shift_a = 0.0

        min_res = _run_gnina_local_minimize(rec_path, seed_sdf_p, min_sdf_p)
        if min_res is not None:
            shift = _calc_pair_rmsd(min_res.get("mol"), seed_mol)
            min_cnn = min_res.get("cnn_score")
            min_aff = min_res.get("affinity")
            if shift is not None and shift <= 1.25:
                min_pb_valid, min_pb_status = _validate_single_sdf(
                    rec_path, min_res["sdf_block"], wdir / "pb_min", ligand_smiles=ligand_smiles,
                )
                if raw_pb_valid:
                    # 原种子已合规：严格零畸变守卫，仅当最小化后仍合规、位移极小(<=0.75 Å)且双打分不降才采用
                    cnn_non_degrade = (raw_cnn is None) or (min_cnn is None) or (float(min_cnn) >= float(raw_cnn) - 0.03)
                    aff_non_degrade = (raw_aff is None) or (min_aff is None) or (float(min_aff) <= float(raw_aff) + 0.30)
                    if min_pb_valid and shift <= 0.75 and cnn_non_degrade and aff_non_degrade:
                        chosen_sdf = min_res["sdf_block"]
                        chosen_aff = min_aff if min_aff is not None else raw_aff
                        chosen_cnn = min_cnn if min_cnn is not None else raw_cnn
                        chosen_pb_valid = True
                        chosen_pb_status = min_pb_status
                        minimized_used = True
                        seed_shift_a = round(float(shift), 4)
                else:
                    # 原种子未合规：优先采纳修复成 PB-valid 的最小化版；或若仍不合规留待 OpenMM 修复
                    cnn_ok = (raw_cnn is None) or (min_cnn is None) or (float(min_cnn) >= float(raw_cnn) - 0.08)
                    if min_pb_valid and cnn_ok:
                        chosen_sdf = min_res["sdf_block"]
                        chosen_aff = min_aff if min_aff is not None else raw_aff
                        chosen_cnn = min_cnn if min_cnn is not None else raw_cnn
                        chosen_pb_valid = True
                        chosen_pb_status = min_pb_status
                        minimized_used = True
                        seed_shift_a = round(float(shift), 4)

        # 若仍未通过 PB 检查，尝试轻量 OpenMM 谐波约束几何修复（专治亚埃内禀张力/短程原子碰撞）
        if not chosen_pb_valid:
            rep = repair_pose_geometry_openmm(
                rec_path, seed_clean, restraint_k_kcal=2500.0, max_steps=80, max_shift_A=0.85,
            )
            if rep.get("repaired") and rep.get("sdf_block"):
                rep_pb, rep_st = _validate_single_sdf(
                    rec_path, rep["sdf_block"], wdir / "pb_rep", ligand_smiles=ligand_smiles,
                )
                if rep_pb:
                    rep_sdf_p = wdir / "seed_rep.sdf"
                    rep_sdf_p.write_text(rep["sdf_block"], encoding="utf-8")
                    rep_sc = _run_gnina_score_only(rec_path, rep_sdf_p)
                    chosen_sdf = rep["sdf_block"]
                    chosen_aff = rep_sc.get("affinity") if rep_sc.get("affinity") is not None else raw_aff
                    chosen_cnn = rep_sc.get("cnn_score") if rep_sc.get("cnn_score") is not None else raw_cnn
                    chosen_pb_valid = True
                    chosen_pb_status = rep_st
                    openmm_repaired_used = True
                    seed_shift_a = float(rep.get("shift_A") or 0.0)

        plip = PLIPAnalyzer.analyze_complex(str(rec_path), chosen_sdf) or {}
        gate = evaluate_agro_trust_gate(
            receptor_pdb_path=rec_path,
            ligand_sdf_block=chosen_sdf,
            affinity_vinardo=chosen_aff,
            cnn_score=chosen_cnn,
            posebusters_valid=chosen_pb_valid,
            plip_summary=plip,
        )
        agro_ciq = float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0)
        metal_clash = bool((gate.get("metal_coordination") or {}).get("metal_clash"))
        trust_tier = str(gate.get("trust_tier") or "reject")

        return {
            "available": True,
            "sdf_block": chosen_sdf,
            "affinity": float(chosen_aff) if chosen_aff is not None else None,
            "cnn_score": float(chosen_cnn) if chosen_cnn is not None else None,
            "pb_valid": bool(chosen_pb_valid),
            "pb_status": chosen_pb_status,
            "agro_ciq": agro_ciq,
            "trust_tier": trust_tier,
            "metal_clash": metal_clash,
            "gate": gate,
            "minimized_used": minimized_used,
            "openmm_repaired_used": openmm_repaired_used,
            "seed_shift_A": seed_shift_a,
            "receptor_mode": "crystal",
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _composite_quality_score(
    cnn: Optional[float],
    agro_ciq: float,
    affinity: Optional[float],
    trust_tier: str,
) -> float:
    cnn_v = float(cnn) if cnn is not None else 0.0
    aff_v = float(affinity) if affinity is not None else 0.0
    tier_bonus = 2.0 if trust_tier == "high_trust" else 0.0
    return 10.0 * cnn_v + 2.5 * float(agro_ciq) - 0.15 * aff_v + tier_bonus


def _make_cofold_holo_winner(
    sdf_blk: str,
    source_tag: str,
    receptor_mode: str,
    conf_val: float,
    pb_valid: bool,
) -> Dict[str, Any]:
    """构建通过 PoseBusters 验证的全原子共折叠 Holo 诱导契合交付结构。"""
    tier = "high_trust" if float(conf_val) >= 0.85 else "borderline_review"
    gate = {
        "schema_version": "cofold-holo-fallback-gate-v1",
        "gate_pass": bool(pb_valid),
        "trust_tier": tier,
        "calibrated_confidence": round(float(conf_val), 4),
        "hard_blockers": [],
        "warnings": [],
        "metal_coordination": {"metal_clash": False},
    }
    return {
        "available": True,
        "source": source_tag,
        "sdf_block": sdf_blk,
        "affinity": None,
        "cnn_score": float(conf_val),
        "pb_valid": bool(pb_valid),
        "pb_status": "pass" if pb_valid else "fail",
        "agro_ciq": float(conf_val),
        "trust_tier": tier,
        "metal_clash": False,
        "gate": gate,
        "receptor_mode": receptor_mode,
    }


def _is_rigid_receptor_incompatibility(cand_res: Dict[str, Any]) -> bool:
    """仅当候选在刚性晶体上的失败源于受体空腔不兼容/刚性弱亲和力时才允许退回 Holo 交付；真实金属碰撞或极端低 CNN 几何缺陷坚决拒绝。"""
    if not cand_res or not cand_res.get("available"):
        return True
    if bool(cand_res.get("metal_clash")):
        return False
    if not bool(cand_res.get("pb_valid")):
        return True
    hard_blockers = (cand_res.get("gate") or {}).get("hard_blockers") or []
    if any(str(b).startswith("very_low_cnn_pose") for b in hard_blockers):
        return False
    if float(cand_res.get("cnn_score") or 0.0) < 0.35:
        return False
    tier_c = str(cand_res.get("trust_tier") or "reject")
    if tier_c != "reject":
        return False
    if not hard_blockers:
        return True
    return all(
        str(b).startswith(("weak_binding_affinity(", "low_ligand_efficiency("))
        for b in hard_blockers
    )


def _consensus_candidate_physically_admissible(
    cand_res: Dict[str, Any],
    *,
    allow_rigid_aff_soft_bypass: bool,
    pri_cnn: float,
    min_cnn: float,
    ignore_primary_cnn_floor: bool = False,
) -> bool:
    """判定共识/否决候选是否物理合格，并在多引擎或否决场景豁免纯刚性 Vinardo 亲和力/LE 拦截。"""
    if not cand_res.get("available"):
        return False
    c_cnn = float(cand_res.get("cnn_score") or 0.0)
    if not (cand_res.get("pb_valid") and (not cand_res.get("metal_clash")) and c_cnn >= float(min_cnn)):
        return False
    if str(cand_res.get("trust_tier") or "reject") != "reject":
        return True
    if not allow_rigid_aff_soft_bypass:
        return False
    hard_blockers = (cand_res.get("gate") or {}).get("hard_blockers") or []
    if not hard_blockers:
        return False
    if not all(
        str(b).startswith(("weak_binding_affinity(", "low_ligand_efficiency("))
        for b in hard_blockers
    ):
        return False
    ciq_floor = 0.40 if ignore_primary_cnn_floor else 0.45
    cnn_floor = float(min_cnn) if ignore_primary_cnn_floor else max(float(min_cnn), float(pri_cnn))
    return float(cand_res.get("agro_ciq") or 0.0) >= ciq_floor and c_cnn >= cnn_floor


def _evaluate_pool_pose(
    rec_path: Path,
    pose: Any,
    work_dir: Path,
    *,
    declared_smiles: str = "",
) -> Dict[str, Any]:
    ps = _pose_summary(pose)
    sdf_blk = _first_sdf_block(_pose_sdf(pose))
    pv_dict = ps.get("physical_validation") or {}
    pv_st = str(pv_dict.get("status") or "").lower()
    if pv_st in ("pass", "fail"):
        pb_valid = (pv_st == "pass")
    else:
        pb_valid, pv_st = _validate_single_sdf(
            rec_path, sdf_blk, work_dir / "pool_pb", ligand_smiles=declared_smiles,
        )
    aff = _pose_affinity(pose)
    cnn = float(ps.get("cnn_pose_score") or 0.0) if ps.get("cnn_pose_score") is not None else None
    plip = PLIPAnalyzer.analyze_complex(str(rec_path), sdf_blk) or {}
    gate = evaluate_agro_trust_gate(
        receptor_pdb_path=rec_path,
        ligand_sdf_block=sdf_blk,
        affinity_vinardo=aff,
        cnn_score=cnn,
        posebusters_valid=pb_valid,
        plip_summary=plip,
    )
    return {
        "available": True,
        "source": "gnina_pool_consensus",
        "pose_obj": pose,
        "sdf_block": sdf_blk,
        "affinity": aff,
        "cnn_score": cnn,
        "pb_valid": bool(pb_valid),
        "pb_status": pv_st,
        "agro_ciq": float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0),
        "trust_tier": str(gate.get("trust_tier") or "reject"),
        "metal_clash": bool((gate.get("metal_coordination") or {}).get("metal_clash")),
        "gate": gate,
        "receptor_mode": "crystal",
    }


def _evaluate_divergence_gate(
    *,
    rec_path: Path,
    win_sdf: str,
    win_cnn: float,
    d_win_bz: Optional[float],
    d_win_dd: Optional[float],
    d_bz_dd: Optional[float],
    d_win_ptx: Optional[float] = None,
    d_bz_ptx: Optional[float] = None,
    d_dd_ptx: Optional[float] = None,
) -> Tuple[str, Optional[str]]:
    """基于多范式 3D 分歧度与热力学按需校验，精准识别并压降孤立假阳性。"""
    if d_win_bz is not None and d_win_dd is not None and d_win_bz > 6.0 and d_win_dd > 6.0:
        if d_bz_dd is not None and d_bz_dd <= 3.5:
            return "downgrade_to_exploratory", "cross_engine_dual_veto_divergence"
        if d_bz_dd is not None and d_bz_dd > 6.0 and win_cnn < 0.80 and win_sdf:
            try:
                from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
                mm = compute_single_trajectory_mmgbsa(rec_path, win_sdf, minimize_steps=80)
                dg = mm.get("strain_adjusted_score_kcal") if mm.get("available") else None
                if dg is not None and float(dg) > 0.0:
                    return "downgrade_to_exploratory", "cross_engine_tri_scatter_low_cnn_positive_mmgbsa"
            except Exception:
                pass
    if d_win_ptx is not None and d_win_ptx > 4.5:
        if (d_bz_ptx is not None and d_bz_ptx <= 3.0 and d_win_bz is not None and d_win_bz > 4.5) or (
            d_dd_ptx is not None and d_dd_ptx <= 3.0 and d_win_dd is not None and d_win_dd > 4.5
        ):
            return "downgrade_to_exploratory", "quad_engine_consensus_veto"
    return "keep", None


def _attach_divergence_metadata(
    out: Dict[str, Any],
    *,
    rec_path: Path,
    pri_sdf: str,
    pri_mol: Any,
    pri_cnn: float,
    bz_mol: Any,
    dd_mol: Any,
    d_pri_bz: Optional[float],
    d_pri_dd: Optional[float],
    d_bz_dd: Optional[float],
    ptx_mol: Any = None,
    d_pri_ptx: Optional[float] = None,
    d_bz_ptx: Optional[float] = None,
    d_dd_ptx: Optional[float] = None,
) -> Dict[str, Any]:
    win = out.get("winner") if isinstance(out.get("winner"), dict) else None
    if win is not None and win.get("sdf_block"):
        w_sdf = str(win["sdf_block"])
        w_mol = mol_from_sdf(w_sdf)
        w_cnn = float(win.get("cnn_score") or 0.0)
        d_win_bz = _calc_pair_rmsd(w_mol, bz_mol) if w_mol is not None else d_pri_bz
        d_win_dd = _calc_pair_rmsd(w_mol, dd_mol) if w_mol is not None else d_pri_dd
        d_win_ptx = _calc_pair_rmsd(w_mol, ptx_mol) if (w_mol is not None and ptx_mol is not None) else d_pri_ptx
    else:
        w_sdf = pri_sdf
        w_cnn = pri_cnn
        d_win_bz = d_pri_bz
        d_win_dd = d_pri_dd
        d_win_ptx = d_pri_ptx

    action, div_reason = _evaluate_divergence_gate(
        rec_path=rec_path,
        win_sdf=w_sdf,
        win_cnn=w_cnn,
        d_win_bz=d_win_bz,
        d_win_dd=d_win_dd,
        d_bz_dd=d_bz_dd,
        d_win_ptx=d_win_ptx,
        d_bz_ptx=d_bz_ptx,
        d_dd_ptx=d_dd_ptx,
    )
    out["cross_engine_distances"] = {
        "d_pri_bz": round(d_pri_bz, 3) if d_pri_bz is not None else None,
        "d_pri_dd": round(d_pri_dd, 3) if d_pri_dd is not None else None,
        "d_bz_dd": round(d_bz_dd, 3) if d_bz_dd is not None else None,
        "d_win_bz": round(d_win_bz, 3) if d_win_bz is not None else None,
        "d_win_dd": round(d_win_dd, 3) if d_win_dd is not None else None,
        "d_pri_ptx": round(d_pri_ptx, 3) if d_pri_ptx is not None else None,
        "d_bz_ptx": round(d_bz_ptx, 3) if d_bz_ptx is not None else None,
        "d_dd_ptx": round(d_dd_ptx, 3) if d_dd_ptx is not None else None,
        "d_win_ptx": round(d_win_ptx, 3) if d_win_ptx is not None else None,
    }
    out["divergence_gate_action"] = action
    out["divergence_gate_reason"] = div_reason
    out["winner_receptor_mode"] = str((win or {}).get("receptor_mode") or "crystal")
    return out


def arbitrate_tri_paradigm_3d_consensus(
    receptor_pdb_path: str | Path,
    primary_pose: Any,
    all_poses: List[Any],
    *,
    boltz_sdf: str = "",
    boltz_lig_iptm: float = 0.0,
    boltz_pb_valid: bool = False,
    diffdock_sdf: str = "",
    diffdock_confidence: Optional[float] = None,
    primary_evidence_tier: str = "exploratory",
    primary_pb_valid: Optional[bool] = None,
    work_dir: Optional[str | Path] = None,
    declared_smiles: str = "",
    enable_sprint_c: bool = True,
    protenix_sdf: Optional[str] = None,
    protenix_confidence: Optional[float] = None,
    protenix_pb_valid: bool = False,
) -> Dict[str, Any]:
    """跨范式（GNINA 池 / Boltz-2 / DiffDock / Protenix）统一三维物理空间仲裁。"""
    rec_path = Path(receptor_pdb_path).resolve()
    if primary_pose is None or not rec_path.is_file():
        return {
            "action": "keep_primary",
            "reason": "missing_primary_or_receptor",
            "consensus_engines": 0,
            "divergence_gate_action": "keep",
            "divergence_gate_reason": None,
        }

    pri_sdf = _first_sdf_block(_pose_sdf(primary_pose))
    pri_mol = mol_from_sdf(pri_sdf)
    if pri_mol is None:
        return {
            "action": "keep_primary",
            "reason": "invalid_primary_mol",
            "consensus_engines": 0,
            "divergence_gate_action": "keep",
            "divergence_gate_reason": None,
        }

    pri_s = _pose_summary(primary_pose)
    pri_cnn = float(pri_s.get("cnn_pose_score") or 0.0)
    pri_aff = _pose_affinity(primary_pose)
    pri_idx = pri_s.get("native_record_index")
    tier_l = str(primary_evidence_tier or "exploratory").strip().lower()

    if primary_pb_valid is not None:
        eff_pri_pb = bool(primary_pb_valid)
    else:
        pv_st = str(((pri_s.get("physical_validation") or {}).get("status") or "")).lower()
        eff_pri_pb = (pv_st != "fail")

    bz_clean = _first_sdf_block(boltz_sdf)
    bz_mol = mol_from_sdf(bz_clean) if bz_clean else None
    dd_clean = _first_sdf_block(diffdock_sdf)
    dd_mol = mol_from_sdf(dd_clean) if dd_clean else None
    ptx_clean = _first_sdf_block(protenix_sdf or "") if protenix_sdf else ""
    ptx_mol = mol_from_sdf(ptx_clean) if ptx_clean else None

    d_pri_bz = _calc_pair_rmsd(pri_mol, bz_mol)
    d_pri_dd = _calc_pair_rmsd(pri_mol, dd_mol)
    d_bz_dd = _calc_pair_rmsd(bz_mol, dd_mol)
    d_pri_ptx = _calc_pair_rmsd(pri_mol, ptx_mol)
    d_bz_ptx = _calc_pair_rmsd(bz_mol, ptx_mol)
    d_dd_ptx = _calc_pair_rmsd(dd_mol, ptx_mol)

    def _finish(res: Dict[str, Any]) -> Dict[str, Any]:
        return _attach_divergence_metadata(
            res,
            rec_path=rec_path,
            pri_sdf=pri_sdf,
            pri_mol=pri_mol,
            pri_cnn=pri_cnn,
            bz_mol=bz_mol,
            dd_mol=dd_mol,
            d_pri_bz=d_pri_bz,
            d_pri_dd=d_pri_dd,
            d_bz_dd=d_bz_dd,
            ptx_mol=ptx_mol,
            d_pri_ptx=d_pri_ptx,
            d_bz_ptx=d_bz_ptx,
            d_dd_ptx=d_dd_ptx,
        )

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="tri_cons_")
        wdir = Path(tmp_ctx.name)
    else:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)

    # 缓存晶体回注结果，避免多通道重复运行 GNINA 与 PoseBusters
    _ref_cache: Dict[str, Dict[str, Any]] = {}

    def _get_refined(key: str, sdf_blk: str, sub: str) -> Dict[str, Any]:
        if key not in _ref_cache:
            _ref_cache[key] = refine_seed_on_crystal_receptor(
                rec_path, sdf_blk, wdir / sub, ligand_smiles=declared_smiles,
            )
        return _ref_cache[key]

    try:
        # ------------------------------------------------------------------
        # 通道 0：同腔几何破损救治（Primary 口袋对齐却 PB-invalid，如 7xqz/8a1h 类碰撞）
        # ------------------------------------------------------------------
        if not eff_pri_pb:
            same_pocket_cands: List[Tuple[float, str, Dict[str, Any]]] = []
            for key_tag, mol_c, sdf_c, d_c in (
                ("bz", bz_mol, bz_clean, d_pri_bz),
                ("ptx", ptx_mol, ptx_clean, d_pri_ptx),
            ):
                if mol_c is None or not sdf_c:
                    continue
                if d_c is not None and d_c <= 2.8:
                    cref = _get_refined(key_tag, sdf_c, f"ch0_{key_tag}")
                    if cref.get("available") and cref.get("pb_valid") and (not cref.get("metal_clash")) and str(cref.get("trust_tier") or "reject") != "reject":
                        sc = _composite_quality_score(
                            cref.get("cnn_score"),
                            float(cref.get("agro_ciq") or 0.0),
                            cref.get("affinity"),
                            str(cref.get("trust_tier") or "reject"),
                        )
                        same_pocket_cands.append((sc, f"{key_tag}_same_pocket_repair", cref))
            if same_pocket_cands:
                same_pocket_cands.sort(key=lambda x: x[0], reverse=True)
                _, w_tag0, w_res0 = same_pocket_cands[0]
                return _finish({
                    "action": "promote_consensus",
                    "reason": "same_pocket_cofold_pb_repair",
                    "channel": 0,
                    "consensus_engines": 2,
                    "winner_source": w_tag0,
                    "winner": w_res0,
                })

            rep = repair_pose_geometry_openmm(
                rec_path, pri_sdf, restraint_k_kcal=2500.0, max_steps=80, max_shift_A=0.85,
            )
            if rep.get("repaired") and rep.get("sdf_block"):
                r_pb, _ = _validate_single_sdf(rec_path, rep["sdf_block"], wdir / "ch0_omm_pb", ligand_smiles=declared_smiles)
                if r_pb:
                    rep_sdf_p = wdir / "ch0_omm.sdf"
                    rep_sdf_p.write_text(rep["sdf_block"], encoding="utf-8")
                    rep_sc = _run_gnina_score_only(rec_path, rep_sdf_p)
                    rep_aff = rep_sc.get("affinity") if rep_sc.get("affinity") is not None else pri_aff
                    rep_cnn = rep_sc.get("cnn_score") if rep_sc.get("cnn_score") is not None else pri_cnn
                    plip_rep = PLIPAnalyzer.analyze_complex(str(rec_path), rep["sdf_block"]) or {}
                    gate_rep = evaluate_agro_trust_gate(
                        receptor_pdb_path=rec_path, ligand_sdf_block=rep["sdf_block"],
                        affinity_vinardo=rep_aff, cnn_score=rep_cnn,
                        posebusters_valid=True, plip_summary=plip_rep,
                    )
                    if (not (gate_rep.get("metal_coordination") or {}).get("metal_clash")) and str(gate_rep.get("trust_tier") or "reject") != "reject":
                        return _finish({
                            "action": "promote_consensus",
                            "reason": "primary_openmm_pb_repair",
                            "channel": 0,
                            "consensus_engines": 1,
                            "winner_source": "primary_openmm_pb_repair",
                            "winner": {
                                "available": True,
                                "sdf_block": rep["sdf_block"],
                                "affinity": rep_aff,
                                "cnn_score": rep_cnn,
                                "pb_valid": True,
                                "pb_status": "pass",
                                "agro_ciq": float((gate_rep.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0),
                                "trust_tier": str(gate_rep.get("trust_tier") or "borderline_review"),
                                "metal_clash": False,
                                "gate": gate_rep,
                                "openmm_repaired_used": True,
                                "seed_shift_A": rep.get("shift_A"),
                                "receptor_mode": "crystal",
                            },
                        })

        bz_iptm_f = float(boltz_lig_iptm or 0.0)
        # ------------------------------------------------------------------
        # 通道 0B：同腔高置信构象精修优选（Primary 合规但位于 0.85-2.50 A 边缘偏斜时）
        # ------------------------------------------------------------------
        if (
            eff_pri_pb
            and tier_l != "high"
            and bz_mol is not None
            and bool(boltz_pb_valid)
            and bz_iptm_f >= 0.90
            and (d_pri_bz is not None and 0.85 <= d_pri_bz <= 2.50)
        ):
            bz_ref0b = _get_refined("bz", bz_clean, "ch0b_bz")
            if (
                bz_ref0b.get("available")
                and bz_ref0b.get("pb_valid")
                and (not bz_ref0b.get("metal_clash"))
                and str(bz_ref0b.get("trust_tier") or "reject") == "high_trust"
            ):
                bz_cnn0b = float(bz_ref0b.get("cnn_score") or 0.0)
                if bz_cnn0b >= max(0.65, pri_cnn - 0.08):
                    pri_eval0b = _evaluate_pool_pose(
                        rec_path, primary_pose, wdir / "ch0b_pri", declared_smiles=declared_smiles,
                    )
                    sc_bz0b = _composite_quality_score(
                        bz_cnn0b,
                        float(bz_ref0b.get("agro_ciq") or 0.0),
                        bz_ref0b.get("affinity"),
                        str(bz_ref0b.get("trust_tier") or "reject"),
                    )
                    sc_pri0b = _composite_quality_score(
                        pri_eval0b.get("cnn_score") if pri_eval0b.get("cnn_score") is not None else pri_cnn,
                        float(pri_eval0b.get("agro_ciq") or 0.0),
                        pri_eval0b.get("affinity") if pri_eval0b.get("affinity") is not None else pri_aff,
                        str(pri_eval0b.get("trust_tier") or "reject"),
                    )
                    bz_aff0b = bz_ref0b.get("affinity")
                    cond_score_win = bool(sc_bz0b >= sc_pri0b + 0.03)
                    cond_iptm_dom = bool(
                        bz_iptm_f >= 0.93
                        and bz_cnn0b >= pri_cnn - 0.04
                        and (pri_aff is None or bz_aff0b is None or float(bz_aff0b) <= float(pri_aff) + 0.5)
                    )
                    if cond_score_win or cond_iptm_dom:
                        return _finish({
                            "action": "promote_consensus",
                            "reason": "same_pocket_high_iptm_refinement",
                            "channel": 0,
                            "consensus_engines": 2,
                            "winner_source": "boltz_same_pocket_refined",
                            "winner_channel_name": "same_pocket_high_iptm_refinement",
                            "winner": bz_ref0b,
                            "diagnostics": {
                                "d_pri_bz": round(d_pri_bz, 3),
                                "boltz_lig_iptm": round(bz_iptm_f, 4),
                                "sc_bz": round(sc_bz0b, 4),
                                "sc_pri": round(sc_pri0b, 4),
                            },
                        })

        # ------------------------------------------------------------------
        # 通道 1：GNINA 采样池 × Boltz-2 3D 空间共振（双范式交叉验证；高 ipTM 优待共折叠防刚性采样池拽偏）
        # ------------------------------------------------------------------
        if bz_mol is not None and bz_iptm_f >= 0.82 and (d_pri_bz is not None and d_pri_bz > 1.85):
            pool_matches: List[Tuple[float, float, Any]] = []
            for p in all_poses:
                ps = _pose_summary(p)
                if pri_idx is not None and ps.get("native_record_index") == pri_idx:
                    continue
                pcnn = ps.get("cnn_pose_score")
                if pcnn is None:
                    continue
                pcnn_f = float(pcnn)
                if pcnn_f < 0.60 or pcnn_f < pri_cnn - 0.25:
                    continue
                pm = mol_from_sdf(_pose_sdf(p))
                if pm is None:
                    continue
                d_cand_bz = _calc_pair_rmsd(pm, bz_mol)
                if d_cand_bz is not None and d_cand_bz <= 2.0:
                    pool_matches.append((pcnn_f, -d_cand_bz, p))

            if pool_matches:
                pool_matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
                best_pool_pose = pool_matches[0][2]
                pool_eval = _evaluate_pool_pose(
                    rec_path, best_pool_pose, wdir / "ch1_pool", declared_smiles=declared_smiles,
                )
                bz_ref = _get_refined("bz", bz_clean, "ch1_bz")

                n_eng = 2 + (1 if (d_bz_dd is not None and d_bz_dd <= 2.0) else 0) + (1 if (d_bz_ptx is not None and d_bz_ptx <= 2.0) else 0)
                eligible: List[Tuple[float, str, Dict[str, Any]]] = []
                blocked_by_high_guard = False
                for tag, cand_res in (("boltz_crystal_seeded", bz_ref), ("gnina_pool_consensus", pool_eval)):
                    if not cand_res.get("available"):
                        continue
                    c_cnn_ch1 = float(cand_res.get("cnn_score") or 0.0)
                    if tier_l == "high" and pri_cnn >= 0.90 and n_eng < 3 and c_cnn_ch1 < (pri_cnn - 0.03):
                        if tag == "boltz_crystal_seeded":
                            blocked_by_high_guard = True
                        continue
                    if tag == "boltz_crystal_seeded":
                        is_ok = _consensus_candidate_physically_admissible(
                            cand_res,
                            allow_rigid_aff_soft_bypass=True,
                            pri_cnn=pri_cnn,
                            min_cnn=0.50,
                            ignore_primary_cnn_floor=True,
                        )
                    else:
                        is_ok = bool(
                            cand_res.get("pb_valid")
                            and (not cand_res.get("metal_clash"))
                            and str(cand_res.get("trust_tier") or "reject") != "reject"
                        )
                    if is_ok:
                        sc = _composite_quality_score(
                            cand_res.get("cnn_score"),
                            float(cand_res.get("agro_ciq") or 0.0),
                            cand_res.get("affinity"),
                            str(cand_res.get("trust_tier") or "reject"),
                        )
                        eligible.append((sc, tag, cand_res))

                bz_cand = next((it for it in eligible if it[1] == "boltz_crystal_seeded"), None)
                if (
                    bz_cand is None
                    and not blocked_by_high_guard
                    and bool(boltz_pb_valid)
                    and bz_iptm_f >= 0.92
                    and _is_rigid_receptor_incompatibility(bz_ref)
                ):
                    holo_win = _make_cofold_holo_winner(
                        bz_clean, "boltz_holo_induced_fit", "boltz2_holo", bz_iptm_f, True,
                    )
                    return _finish({
                        "action": "promote_consensus",
                        "reason": "tri_paradigm_gnina_boltz_holo_induced_fit",
                        "channel": 1,
                        "consensus_engines": n_eng,
                        "winner_source": "boltz_holo_induced_fit",
                        "winner": holo_win,
                        "diagnostics": {
                            "d_pri_bz": round(d_pri_bz, 3),
                            "boltz_lig_iptm": round(bz_iptm_f, 4),
                        },
                    })

                if eligible:
                    eligible.sort(key=lambda x: x[0], reverse=True)
                    if bz_cand is not None and (bz_iptm_f >= 0.82 or n_eng >= 3):
                        _, win_tag, win_res = bz_cand
                    else:
                        _, win_tag, win_res = eligible[0]
                    return _finish({
                        "action": "promote_consensus",
                        "reason": "tri_paradigm_gnina_boltz_3d_resonance",
                        "channel": 1,
                        "consensus_engines": n_eng,
                        "winner_source": win_tag,
                        "winner": win_res,
                        "diagnostics": {
                            "d_pri_bz": round(d_pri_bz, 3),
                            "d_bz_dd": round(d_bz_dd, 3) if d_bz_dd is not None else None,
                            "boltz_lig_iptm": round(bz_iptm_f, 4),
                        },
                    })

        # ------------------------------------------------------------------
        # 通道 2：Boltz-2 × DiffDock 双异构 AI 3D 空间共振（允许覆盖假口袋高分，严保 high tier）
        # ------------------------------------------------------------------
        if (
            tier_l != "high"
            and bz_mol is not None
            and dd_mol is not None
            and (d_pri_bz is not None and d_pri_bz > 2.5)
            and (d_bz_dd is not None and d_bz_dd <= 2.5)
        ):
            bz_ref = _get_refined("bz", bz_clean, "ch2_bz")
            dd_ref = _get_refined("dd", dd_clean, "ch2_dd")
            min_cnn_req = max(0.48, pri_cnn - 0.05) if (pri_cnn < 0.70 or bz_iptm_f >= 0.85) else max(0.55, pri_cnn + 0.05)
            eligible2: List[Tuple[float, str, Dict[str, Any]]] = []
            for tag, cand_res in (("boltz_crystal_seeded", bz_ref), ("diffdock_crystal_seeded", dd_ref)):
                if not cand_res.get("available"):
                    continue
                c_cnn = float(cand_res.get("cnn_score") or 0.0)
                if (
                    cand_res.get("pb_valid")
                    and (not cand_res.get("metal_clash"))
                    and str(cand_res.get("trust_tier") or "reject") != "reject"
                    and c_cnn >= min_cnn_req
                ):
                    sc = _composite_quality_score(
                        c_cnn,
                        float(cand_res.get("agro_ciq") or 0.0),
                        cand_res.get("affinity"),
                        str(cand_res.get("trust_tier") or "reject"),
                    )
                    eligible2.append((sc, tag, cand_res))

            if eligible2:
                eligible2.sort(key=lambda x: x[0], reverse=True)
                _, win_tag, win_res = eligible2[0]
                return _finish({
                    "action": "promote_consensus",
                    "reason": "tri_paradigm_boltz_diffdock_3d_resonance",
                    "channel": 2,
                    "consensus_engines": 2,
                    "winner_source": win_tag,
                    "winner": win_res,
                    "diagnostics": {
                        "d_pri_bz": round(d_pri_bz, 3),
                        "d_bz_dd": round(d_bz_dd, 3),
                    },
                })

        # ------------------------------------------------------------------
        # 通道 6A：Boltz-2 × Protenix 双共折叠黄金共振 & 第四正交引擎救援（前置协同）
        # ------------------------------------------------------------------
        ptx_conf_f = float(protenix_confidence or 0.0)
        dual_cofold_ready = bool(
            bz_mol is not None
            and ptx_mol is not None
            and d_bz_ptx is not None
            and d_bz_ptx <= 3.0
            and max(bz_iptm_f, ptx_conf_f) >= 0.78
            and min(bz_iptm_f, ptx_conf_f) >= 0.55
        )
        if tier_l != "high" and ptx_mol is not None and (ptx_conf_f >= 0.70 or dual_cofold_ready) and (d_pri_ptx is None or d_pri_ptx > 2.0):
            res_with_bz = bool(d_bz_ptx is not None and d_bz_ptx <= 3.0)
            res_with_dd = bool(d_dd_ptx is not None and d_dd_ptx <= 3.0)
            res_pool_pose = None
            best_pool_d = 99.0
            for p in list(all_poses)[:12]:
                ps = _pose_summary(p)
                if pri_idx is not None and ps.get("native_record_index") == pri_idx:
                    continue
                pm = mol_from_sdf(_pose_sdf(p))
                if pm is None:
                    continue
                dp = _calc_pair_rmsd(pm, ptx_mol)
                if dp is not None and dp <= 3.0 and dp < best_pool_d:
                    best_pool_d = dp
                    res_pool_pose = p

            has_resonance = bool(dual_cofold_ready or res_with_bz or res_with_dd or (res_pool_pose is not None))
            div_action_pri, _ = _evaluate_divergence_gate(
                rec_path=rec_path, win_sdf=pri_sdf, win_cnn=pri_cnn,
                d_win_bz=d_pri_bz, d_win_dd=d_pri_dd, d_bz_dd=d_bz_dd,
                d_win_ptx=d_pri_ptx, d_bz_ptx=d_bz_ptx, d_dd_ptx=d_dd_ptx,
            )
            high_conf_veto_rescue = bool(ptx_conf_f >= 0.85 and div_action_pri == "downgrade_to_exploratory")

            if has_resonance or high_conf_veto_rescue:
                eligible6: List[Tuple[float, str, Dict[str, Any]]] = []
                ptx_ref = _get_refined("ptx", ptx_clean, "ch6_ptx")
                cands6 = [("protenix_crystal_seeded", ptx_ref)]
                if res_pool_pose is not None:
                    cands6.append((
                        "gnina_pool_ptx_consensus",
                        _evaluate_pool_pose(rec_path, res_pool_pose, wdir / "ch6_pool", declared_smiles=declared_smiles),
                    ))
                if (res_with_bz or dual_cofold_ready) and bz_clean:
                    cands6.append(("boltz_ptx_consensus", _get_refined("bz", bz_clean, "ch6_bz")))
                if res_with_dd and dd_clean:
                    cands6.append(("diffdock_ptx_consensus", _get_refined("dd", dd_clean, "ch6_dd")))

                if dual_cofold_ready:
                    min_cnn6 = 0.45 if pri_cnn < 0.60 else min(0.62, pri_cnn - 0.08)
                else:
                    min_cnn6 = pri_cnn - 0.05

                for tag, cand_res in cands6:
                    if _consensus_candidate_physically_admissible(
                        cand_res,
                        allow_rigid_aff_soft_bypass=bool(dual_cofold_ready or high_conf_veto_rescue),
                        pri_cnn=pri_cnn,
                        min_cnn=min_cnn6,
                        ignore_primary_cnn_floor=bool(dual_cofold_ready or high_conf_veto_rescue),
                    ):
                        c_cnn = float(cand_res.get("cnn_score") or 0.0)
                        sc = _composite_quality_score(
                            c_cnn,
                            float(cand_res.get("agro_ciq") or 0.0),
                            cand_res.get("affinity"),
                            str(cand_res.get("trust_tier") or "reject"),
                        )
                        eligible6.append((sc, tag, cand_res))
                if eligible6:
                    eligible6.sort(key=lambda x: x[0], reverse=True)
                    _, win_tag, win_res = eligible6[0]
                    n_eng6 = 1 + int(res_with_bz or dual_cofold_ready) + int(res_with_dd) + (1 if res_pool_pose is not None else 0)
                    reason6 = (
                        "dual_cofold_boltz_protenix_consensus"
                        if (dual_cofold_ready and win_tag in ("protenix_crystal_seeded", "boltz_ptx_consensus"))
                        else "quad_paradigm_protenix_consensus_rescue"
                    )
                    return _finish({
                        "action": "promote_consensus",
                        "reason": reason6,
                        "channel": 6,
                        "consensus_engines": n_eng6,
                        "winner_source": f"sprintD_ch6_{win_tag}",
                        "winner_channel_name": f"quad_paradigm_{win_tag}",
                        "winner": win_res,
                        "diagnostics": {
                            "d_pri_ptx": round(d_pri_ptx, 3) if d_pri_ptx is not None else None,
                            "d_bz_ptx": round(d_bz_ptx, 3) if d_bz_ptx is not None else None,
                            "d_dd_ptx": round(d_dd_ptx, 3) if d_dd_ptx is not None else None,
                            "protenix_confidence": round(ptx_conf_f, 4),
                            "boltz_lig_iptm": round(bz_iptm_f, 4),
                            "dual_cofold_resonance": dual_cofold_ready,
                        },
                    })

                if (dual_cofold_ready or high_conf_veto_rescue) and all(
                    _is_rigid_receptor_incompatibility(cr)
                    for tag, cr in cands6
                    if tag in ("protenix_crystal_seeded", "boltz_ptx_consensus")
                ):
                    n_eng6 = 1 + int(res_with_bz or dual_cofold_ready) + int(res_with_dd) + (1 if res_pool_pose is not None else 0)
                    if bool(boltz_pb_valid) and bz_clean and (dual_cofold_ready or bz_iptm_f >= 0.80):
                        holo6 = _make_cofold_holo_winner(
                            bz_clean, "boltz_holo_dual_cofold", "boltz2_holo", bz_iptm_f, True,
                        )
                        return _finish({
                            "action": "promote_consensus",
                            "reason": "dual_cofold_boltz_protenix_holo_induced_fit",
                            "channel": 6,
                            "consensus_engines": n_eng6,
                            "winner_source": "sprintD_ch6_boltz_holo_dual_cofold",
                            "winner_channel_name": "quad_paradigm_boltz_holo_dual_cofold",
                            "winner": holo6,
                            "diagnostics": {
                                "d_pri_ptx": round(d_pri_ptx, 3) if d_pri_ptx is not None else None,
                                "d_bz_ptx": round(d_bz_ptx, 3) if d_bz_ptx is not None else None,
                                "protenix_confidence": round(ptx_conf_f, 4),
                                "boltz_lig_iptm": round(bz_iptm_f, 4),
                            },
                        })
                    if bool(protenix_pb_valid) and ptx_clean and ptx_conf_f >= 0.85:
                        holo6p = _make_cofold_holo_winner(
                            ptx_clean, "protenix_holo_consensus", "protenix_holo", ptx_conf_f, True,
                        )
                        return _finish({
                            "action": "promote_consensus",
                            "reason": "quad_paradigm_protenix_holo_consensus",
                            "channel": 6,
                            "consensus_engines": n_eng6,
                            "winner_source": "sprintD_ch6_protenix_holo_consensus",
                            "winner_channel_name": "quad_paradigm_protenix_holo_consensus",
                            "winner": holo6p,
                            "diagnostics": {
                                "d_pri_ptx": round(d_pri_ptx, 3) if d_pri_ptx is not None else None,
                                "protenix_confidence": round(ptx_conf_f, 4),
                                "boltz_lig_iptm": round(bz_iptm_f, 4),
                            },
                        })

        # ------------------------------------------------------------------
        # 通道 3：高置信共折叠回注救援弱物理主锚点（保护 pri_cnn >= 0.90 强原生解与中等稳健区；支持 Apo Holo 诱导契合保底）
        # ------------------------------------------------------------------
        ch3_tier_ok = (
            (
                tier_l == "exploratory"
                and pri_cnn < 0.90
                and (
                    (bz_iptm_f >= 0.80)
                    or (pri_cnn < 0.75 and bz_iptm_f >= 0.78 and d_pri_bz is not None and d_pri_bz > 6.0)
                )
            )
            or (
                tier_l == "moderate"
                and pri_cnn < 0.88
                and bz_iptm_f >= 0.94
                and (d_pri_bz is not None and d_pri_bz > 8.0)
            )
        )
        if (
            not dual_cofold_ready
            and ch3_tier_ok
            and bool(boltz_pb_valid)
            and (d_pri_bz is not None and d_pri_bz > 2.5)
        ):
            bz_ref = _get_refined("bz", bz_clean, "ch3_bz")
            if (
                bz_ref.get("available")
                and bz_ref.get("pb_valid")
                and (not bz_ref.get("metal_clash"))
            ):
                b_cnn = float(bz_ref.get("cnn_score") or 0.0)
                b_aff = bz_ref.get("affinity")
                b_tier = str(bz_ref.get("trust_tier") or "reject")
                cond_weak_pri = (pri_cnn < 0.60 and b_cnn >= 0.60)
                cond_high_trust_bz = (b_tier == "high_trust" and b_cnn >= max(0.55, pri_cnn))
                cond_strong_bz = (
                    b_cnn >= max(0.70, pri_cnn + 0.03)
                    and (pri_aff is None or (b_aff is not None and float(b_aff) <= float(pri_aff) - 0.3))
                )
                cond_ultra_iptm_bz = (
                    bz_iptm_f >= 0.90
                    and b_cnn >= max(0.55, pri_cnn - 0.03)
                    and (pri_aff is not None and b_aff is not None and float(b_aff) <= float(pri_aff) - 0.5)
                )
                cond_exploratory_high_iptm = (
                    (bz_iptm_f >= 0.80 and b_tier != "reject" and b_cnn >= 0.45)
                    or (bz_iptm_f >= 0.92 and pri_cnn < 0.70 and b_tier != "reject" and b_cnn >= 0.30)
                )
                cond_exploratory_soft_bypass = (
                    bz_iptm_f >= 0.85
                    and _consensus_candidate_physically_admissible(
                        bz_ref,
                        allow_rigid_aff_soft_bypass=True,
                        pri_cnn=pri_cnn,
                        min_cnn=0.45,
                        ignore_primary_cnn_floor=True,
                    )
                )
                if cond_weak_pri or cond_high_trust_bz or cond_strong_bz or cond_ultra_iptm_bz or cond_exploratory_high_iptm or cond_exploratory_soft_bypass:
                    return _finish({
                        "action": "promote_consensus",
                        "reason": "cofold_high_iptm_crystal_seeded_rescue",
                        "channel": 3,
                        "consensus_engines": 1,
                        "winner_source": "boltz_crystal_seeded",
                        "winner": bz_ref,
                        "diagnostics": {
                            "d_pri_bz": round(d_pri_bz, 3),
                            "boltz_lig_iptm": round(bz_iptm_f, 4),
                        },
                    })
            if bz_iptm_f >= 0.80 and _is_rigid_receptor_incompatibility(bz_ref):
                holo3 = _make_cofold_holo_winner(
                    bz_clean, "boltz_holo_exploratory_rescue", "boltz2_holo", bz_iptm_f, True,
                )
                return _finish({
                    "action": "promote_consensus",
                    "reason": "cofold_high_iptm_holo_exploratory_rescue",
                    "channel": 3,
                    "consensus_engines": 1,
                    "winner_source": "boltz_holo_exploratory_rescue",
                    "winner": holo3,
                    "diagnostics": {
                        "d_pri_bz": round(d_pri_bz, 3),
                        "boltz_lig_iptm": round(bz_iptm_f, 4),
                    },
                })

        # ------------------------------------------------------------------
        # 通道 4：GNINA 采样池 × DiffDock 同腔高置信共振
        # ------------------------------------------------------------------
        if (
            enable_sprint_c
            and tier_l != "high"
            and dd_mol is not None
            and (d_pri_bz is None or d_pri_bz > 4.0)
            and (d_pri_dd is not None and 2.5 < d_pri_dd <= 6.0)
            and (diffdock_confidence is not None and float(diffdock_confidence) >= -0.45)
        ):
            dd_pool_matches: List[Tuple[float, float, Any]] = []
            for p in all_poses:
                ps = _pose_summary(p)
                if pri_idx is not None and ps.get("native_record_index") == pri_idx:
                    continue
                pcnn = ps.get("cnn_pose_score")
                if pcnn is None:
                    continue
                pcnn_f = float(pcnn)
                if pcnn_f < 0.50:
                    continue
                pm = mol_from_sdf(_pose_sdf(p))
                if pm is None:
                    continue
                d_cand_dd = _calc_pair_rmsd(pm, dd_mol)
                if d_cand_dd is not None and d_cand_dd <= 1.6:
                    dd_pool_matches.append((-d_cand_dd, pcnn_f, p))

            if dd_pool_matches:
                dd_pool_matches.sort(reverse=True)
                best_dd_pool = dd_pool_matches[0][2]
                pool_eval = _evaluate_pool_pose(
                    rec_path, best_dd_pool, wdir / "ch4_pool", declared_smiles=declared_smiles,
                )
                dd_ref = _get_refined("dd", dd_clean, "ch4_dd")
                eligible4: List[Tuple[float, str, Dict[str, Any]]] = []
                for tag, cand_res in (("diffdock_crystal_seeded", dd_ref), ("gnina_pool_dd_consensus", pool_eval)):
                    if not cand_res.get("available"):
                        continue
                    c_cnn = float(cand_res.get("cnn_score") or 0.0)
                    if (
                        cand_res.get("pb_valid")
                        and (not cand_res.get("metal_clash"))
                        and str(cand_res.get("trust_tier") or "reject") != "reject"
                        and c_cnn >= pri_cnn - 0.03
                    ):
                        sc = _composite_quality_score(
                            c_cnn,
                            float(cand_res.get("agro_ciq") or 0.0),
                            cand_res.get("affinity"),
                            str(cand_res.get("trust_tier") or "reject"),
                        )
                        eligible4.append((sc, tag, cand_res))
                if eligible4:
                    eligible4.sort(key=lambda x: x[0], reverse=True)
                    _, win_tag, win_res = eligible4[0]
                    return _finish({
                        "action": "promote_consensus",
                        "reason": "tri_paradigm_gnina_diffdock_in_pocket_resonance",
                        "channel": 4,
                        "consensus_engines": 2,
                        "winner_source": win_tag,
                        "winner": win_res,
                        "diagnostics": {
                            "d_pri_dd": round(d_pri_dd, 3),
                            "diffdock_confidence": round(float(diffdock_confidence), 4),
                        },
                    })

        # ------------------------------------------------------------------
        # 通道 5：Boltz-2 × DiffDock 宽共振跨腔联合晶体回注精修
        # ------------------------------------------------------------------
        if (
            enable_sprint_c
            and tier_l != "high"
            and bz_mol is not None
            and dd_mol is not None
            and (d_pri_bz is not None and d_pri_bz > 6.0)
            and (d_pri_dd is not None and d_pri_dd > 6.0)
            and (d_bz_dd is not None and 2.5 < d_bz_dd <= 4.2)
            and bz_iptm_f >= 0.85
        ):
            bz_ref = _get_refined("bz", bz_clean, "ch5_bz")
            dd_ref = _get_refined("dd", dd_clean, "ch5_dd")
            eligible5: List[Tuple[float, str, Dict[str, Any]]] = []
            for tag, cand_res in (("boltz_crystal_seeded", bz_ref), ("diffdock_crystal_seeded", dd_ref)):
                if not cand_res.get("available"):
                    continue
                c_cnn = float(cand_res.get("cnn_score") or 0.0)
                if (
                    cand_res.get("pb_valid")
                    and (not cand_res.get("metal_clash"))
                    and str(cand_res.get("trust_tier") or "reject") == "high_trust"
                    and c_cnn >= 0.55
                ):
                    sc = _composite_quality_score(
                        c_cnn,
                        float(cand_res.get("agro_ciq") or 0.0),
                        cand_res.get("affinity"),
                        str(cand_res.get("trust_tier") or "reject"),
                    )
                    eligible5.append((sc, tag, cand_res))
            if eligible5:
                eligible5.sort(key=lambda x: x[0], reverse=True)
                _, win_tag, win_res = eligible5[0]
                return _finish({
                    "action": "promote_consensus",
                    "reason": "tri_paradigm_boltz_diffdock_wide_resonance_seeded",
                    "channel": 5,
                    "consensus_engines": 2,
                    "winner_source": win_tag,
                    "winner": win_res,
                    "diagnostics": {
                        "d_pri_bz": round(d_pri_bz, 3),
                        "d_pri_dd": round(d_pri_dd, 3),
                        "d_bz_dd": round(d_bz_dd, 3),
                        "boltz_lig_iptm": round(bz_iptm_f, 4),
                    },
                })

        # ------------------------------------------------------------------
        # 通道 7（Veto-Triggered Replacement）：一旦多引擎分歧门控已将 Primary 判伪，
        # 严禁“判了死刑却仍把假阳性 Primary 交卷”，主动切换为经过晶体验收的共识异腔候选
        # ------------------------------------------------------------------
        div_action_fin, div_reason_fin = _evaluate_divergence_gate(
            rec_path=rec_path, win_sdf=pri_sdf, win_cnn=pri_cnn,
            d_win_bz=d_pri_bz, d_win_dd=d_pri_dd, d_bz_dd=d_bz_dd,
            d_win_ptx=d_pri_ptx, d_bz_ptx=d_bz_ptx, d_dd_ptx=d_dd_ptx,
        )
        if div_action_fin == "downgrade_to_exploratory" and tier_l != "high":
            veto_cands: List[Tuple[str, str, str]] = []
            if div_reason_fin == "cross_engine_dual_veto_divergence":
                if bz_clean:
                    veto_cands.append(("bz", bz_clean, "veto_bz"))
                if dd_clean:
                    veto_cands.append(("dd", dd_clean, "veto_dd"))
            elif div_reason_fin == "quad_engine_consensus_veto":
                if ptx_clean:
                    veto_cands.append(("ptx", ptx_clean, "veto_ptx"))
                if bz_clean and (
                    (d_bz_ptx is not None and d_bz_ptx <= 3.0)
                    or (bool(boltz_pb_valid) and bz_iptm_f >= 0.85 and d_pri_bz is not None and d_pri_bz > 4.5)
                ):
                    veto_cands.append(("bz", bz_clean, "veto_bz"))
                if dd_clean and d_dd_ptx is not None and d_dd_ptx <= 3.0:
                    veto_cands.append(("dd", dd_clean, "veto_dd"))
            elif div_reason_fin == "cross_engine_tri_scatter_low_cnn_positive_mmgbsa":
                if bz_clean:
                    veto_cands.append(("bz", bz_clean, "veto_bz"))
                if ptx_clean:
                    veto_cands.append(("ptx", ptx_clean, "veto_ptx"))

            min_cnn_veto = 0.35 if div_reason_fin == "cross_engine_tri_scatter_low_cnn_positive_mmgbsa" else 0.45
            eligible_veto: List[Tuple[float, str, Dict[str, Any]]] = []
            veto_refs: Dict[str, Dict[str, Any]] = {}
            for key_tag, sdf_c, sub_name in veto_cands:
                cref = _get_refined(key_tag, sdf_c, sub_name)
                veto_refs[key_tag] = cref
                if _consensus_candidate_physically_admissible(
                    cref,
                    allow_rigid_aff_soft_bypass=True,
                    pri_cnn=pri_cnn,
                    min_cnn=min_cnn_veto,
                    ignore_primary_cnn_floor=True,
                ):
                    c_cnn = float(cref.get("cnn_score") or 0.0)
                    sc = _composite_quality_score(
                        c_cnn,
                        float(cref.get("agro_ciq") or 0.0),
                        cref.get("affinity"),
                        str(cref.get("trust_tier") or "reject"),
                    )
                    eligible_veto.append((sc, f"veto_switched_{key_tag}", cref))

            if eligible_veto:
                eligible_veto.sort(key=lambda x: x[0], reverse=True)
                _, w_tag_v, w_res_v = eligible_veto[0]
                return _finish({
                    "action": "promote_consensus",
                    "reason": f"veto_triggered_replacement:{div_reason_fin}",
                    "channel": 7,
                    "consensus_engines": max(2, len(veto_cands)),
                    "winner_source": w_tag_v,
                    "winner": w_res_v,
                    "diagnostics": {
                        "veto_reason": div_reason_fin,
                        "d_pri_bz": round(d_pri_bz, 3) if d_pri_bz is not None else None,
                        "d_pri_dd": round(d_pri_dd, 3) if d_pri_dd is not None else None,
                        "d_pri_ptx": round(d_pri_ptx, 3) if d_pri_ptx is not None else None,
                    },
                })

            if (
                "bz" in veto_refs
                and bool(boltz_pb_valid)
                and bz_clean
                and _is_rigid_receptor_incompatibility(veto_refs["bz"])
                and (bz_iptm_f >= 0.75 or div_reason_fin in ("cross_engine_dual_veto_divergence", "quad_engine_consensus_veto"))
            ):
                holo7b = _make_cofold_holo_winner(
                    bz_clean, "veto_switched_bz_holo", "boltz2_holo", bz_iptm_f, True,
                )
                return _finish({
                    "action": "promote_consensus",
                    "reason": f"veto_triggered_holo_replacement:{div_reason_fin}",
                    "channel": 7,
                    "consensus_engines": max(2, len(veto_cands)),
                    "winner_source": "veto_switched_bz_holo",
                    "winner": holo7b,
                    "diagnostics": {
                        "veto_reason": div_reason_fin,
                        "boltz_lig_iptm": round(bz_iptm_f, 4),
                    },
                })
            if (
                "ptx" in veto_refs
                and bool(protenix_pb_valid)
                and ptx_clean
                and ptx_conf_f >= 0.80
                and _is_rigid_receptor_incompatibility(veto_refs["ptx"])
            ):
                holo7p = _make_cofold_holo_winner(
                    ptx_clean, "veto_switched_ptx_holo", "protenix_holo", ptx_conf_f, True,
                )
                return _finish({
                    "action": "promote_consensus",
                    "reason": f"veto_triggered_holo_replacement:{div_reason_fin}",
                    "channel": 7,
                    "consensus_engines": max(2, len(veto_cands)),
                    "winner_source": "veto_switched_ptx_holo",
                    "winner": holo7p,
                    "diagnostics": {
                        "veto_reason": div_reason_fin,
                        "protenix_confidence": round(ptx_conf_f, 4),
                    },
                })

        return _finish({
            "action": "keep_primary",
            "reason": "no_qualified_tri_paradigm_consensus",
            "consensus_engines": 0,
            "diagnostics": {
                "d_pri_bz": round(d_pri_bz, 3) if d_pri_bz is not None else None,
                "d_pri_dd": round(d_pri_dd, 3) if d_pri_dd is not None else None,
                "d_bz_dd": round(d_bz_dd, 3) if d_bz_dd is not None else None,
                "boltz_lig_iptm": round(bz_iptm_f, 4),
            },
        })
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
