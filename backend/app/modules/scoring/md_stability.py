#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
md_stability.py — 复合物短程 MD 不稳定性筛查

对 Top-N 对接 pose 各运行一段短 MD（默认显式 TIP3P，默认 1.0ns），
用 mdtraj 在蛋白骨架只对齐一次后分析**受体坐标系中的配体 RMSD**和
初始接触保持率。这是快速排雷而不是结合模式的最终证明：

- 后半程配体 RMSD < 2Å 且初始接触保持 → stable（未观察到明显漂移）
- 2~4Å                  → marginal（边缘，建议谨慎解读）
- > 4Å 或持续漂移       → unstable（假阳性风险）

短程隐式溶剂 MD 只能发现明显不稳定 pose，不能证明 pose 为天然结合模式。
全程 try/except 保护：任何一步失败 → available=False，绝不阻塞主对接流程。

结果写入：
- 任务级：tasks[task_id]['md_stability_validation']（摘要）
- pose 级：pose.interaction_summary['md_stability']（per-pose 详情）
"""

import logging
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 判定阈值（Å）
RMSD_STABLE = 2.0      # 后半程平均配体 RMSD < 2Å = 稳定
RMSD_MARGINAL = 4.0    # 2~4Å = 边缘；> 4Å = 不稳定/漂移

# 默认 MD 参数（短程显式溶剂不稳定性筛查）
# 2026-08 修订：0.5→1.0ns（0.5ns 对柔性配体太短，配体可能尚在弛豫中），
# 并启用蛋白位置约束（防预测受体整体变形污染配体 RMSD）。
DEFAULT_SIM_NS = 1.0
DEFAULT_TIMESTEP_FS = 2.0
DEFAULT_EQ_NS = 0.05
DEFAULT_OUTPUT_PS = 5.0

REQUIRED_MD_ARTIFACTS = (
    "md_config.json", "system.xml", "initial-state.xml", "prepared-complex.pdb",
    "trajectory.dcd", "forcefield-artifacts.json", "ligand-parameterization.json",
)


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _md_protocol_manifest(task_dir):
    """Bind an interpreted trajectory to the exact protocol and raw artifacts."""
    root=Path(task_dir);config=json.loads((root/'md_config.json').read_text())
    protocol={key:config[key] for key in (
        'experimental_ph','ligand_parameterization_protocol','solvent_model','solvent',
        'simulation_time_ns','equilibrium_time_ns','timestep_fs','temperature_k','pressure_bar',
        'constraints','protein_position_restraints','output_frequency_ps','random_seed')}
    artifacts={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in REQUIRED_MD_ARTIFACTS}
    return {'md_protocol':protocol,'md_protocol_sha256':_canonical_sha(protocol),'artifact_sha256':artifacts}


def _receptor_frame_ligand_rmsd_angstrom(aligned_xyz, ligand_indices):
    """Pure coordinate RMSD after one protein-frame alignment (MDTraj xyz is nm)."""
    import numpy as np

    indices = np.asarray(ligand_indices, dtype=int)
    ref_xyz = aligned_xyz[0, indices, :]
    delta = aligned_xyz[:, indices, :] - ref_xyz[None, :, :]
    return np.sqrt(np.mean(np.sum(delta * delta, axis=2), axis=1)) * 10.0


def _write_ligand_sdf(task_dir: Path, sdf_content: str) -> Optional[Path]:
    """把 pose 的 SDF 写入临时文件。"""
    try:
        lig_path = task_dir / "ligand.sdf"
        with open(lig_path, "w", encoding="utf-8") as f:
            f.write(sdf_content or "")
        if lig_path.stat().st_size > 0:
            return lig_path
    except Exception as e:
        logger.debug(f"[MDStability] 写配体 SDF 失败: {e}")
    return None


def _run_short_md(
    receptor_pdb: str,
    ligand_sdf: str,
    work_dir: str,
    tag: str,
    simulation_time_ns: float = DEFAULT_SIM_NS,
    seed: int = 1701,
    experimental_ph: float = 7.4,
    parameterization_protocol: str = "sage_2_3_ashgc",
    solvent_model: str = "explicit",
) -> Dict[str, Any]:
    """
    运行预声明溶剂协议的短复合物 MD；默认显式 TIP3P 与匹配离子参数。

    Returns:
        {"success", "error", "trajectory_path", "topology_path", "task_dir", "result"}
    """
    if solvent_model not in {"explicit", "implicit"}:
        raise ValueError("supported_md_solvent_model_required")
    try:
        from app.services.md_openmm import MDServiceOpenMM
        from app.services.md_service import MDConfig

        task_dir = Path(work_dir) / f"md_stab_{tag}"
        task_dir.mkdir(parents=True, exist_ok=True)

        lig_path = _write_ligand_sdf(task_dir, ligand_sdf)
        if lig_path is None:
            return {"success": False, "error": "配体 SDF 为空", "task_dir": str(task_dir)}

        config = MDConfig(
            simulation_time_ns=simulation_time_ns,
            timestep_fs=DEFAULT_TIMESTEP_FS,
            temperature_k=300.0,
            pressure_bar=1.0,
            forcefield="amber14-all.xml",
            solvent_model=solvent_model,
            solvent="amber14/tip3p.xml" if solvent_model == "explicit" else "implicit/obc2.xml",
            hmr=True,
            output_frequency_ps=DEFAULT_OUTPUT_PS,
            save_trajectory=True,
            equilibrium_time_ns=DEFAULT_EQ_NS,
            simulation_type="complex",
            # 预测受体在短 MD 中会整体弛豫变形；施加位置约束使 RMSD 只反映
            # “该受体构象下配体是否稳定”，而不是受体漂移。
            protein_position_restraints=True,
            random_seed=seed,
            experimental_ph=experimental_ph,
            ligand_parameterization_protocol=parameterization_protocol,
        )

        svc = MDServiceOpenMM(work_dir=str(task_dir.parent))
        md_result = svc.run_complex_md_simulation(
            receptor_path=Path(receptor_pdb),
            ligand_path=lig_path,
            config=config,
            task_id=f"stab_{tag}",
        )

        # 拓扑：优先用 minimized（与轨迹原子匹配）；无则用最终结构
        topo = None
        if getattr(md_result, "minimized_structure_path", None) and Path(md_result.minimized_structure_path).exists():
            topo = md_result.minimized_structure_path
        elif getattr(md_result, "final_structure_path", None) and Path(md_result.final_structure_path).exists():
            topo = md_result.final_structure_path

        return {
            "success": bool(md_result.success),
            "error": md_result.error_message,
            "trajectory_path": md_result.trajectory_path,
            "topology_path": topo,
            "task_dir": str(task_dir),
            "result": md_result.result,
            "protocol_manifest": _md_protocol_manifest(task_dir),
        }
    except Exception as e:
        logger.warning(f"[MDStability] 短 MD 运行异常: {e}")
        return {"success": False, "error": str(e)}


def _compute_ligand_rmsd(trajectory_path: str, topology_path: str, reference_path: Optional[str] = None) -> Dict[str, Any]:
    """
    用 mdtraj 计算配体原子 RMSD（相对初始帧，按蛋白骨架对齐去除整体运动）。

    Returns:
        {"rmsd_values": [...], "average_late": float, "max_rmsd": float,
         "n_ligand_atoms": int, "ok": bool}
    """
    try:
        import mdtraj as md
        import numpy as np

        traj = md.load(trajectory_path, top=topology_path)
        if traj.n_frames < 3:
            return {"ok": False, "error": "轨迹帧数过少"}

        # The modeller names the target UNL. Solvation appends water and ions;
        # choosing the last non-water residue would measure a chloride ion.
        candidates=[r for r in traj.topology.residues if r.name == "UNL"]
        if len(candidates)!=1:
            return {"ok":False,"error":"unique_parameterized_UNL_ligand_required"}
        ligand_residue_index=candidates[0].index
        lig_indices=np.asarray([a.index for a in candidates[0].atoms
            if a.element is not None and a.element.symbol not in {"H","D"}],dtype=int)
        if not len(lig_indices):return {"ok":False,"error":"target_ligand_heavy_atoms_missing"}
        ligand_residue = traj.topology.atom(int(lig_indices[0])).residue

        reference = md.load_pdb(reference_path) if reference_path else traj[0]
        identity = lambda top: [(a.residue.index, a.residue.name, a.name,
            a.element.symbol if a.element else None) for a in top.atoms]
        if identity(reference.topology) != identity(traj.topology):
            return {"ok":False,"error":"reference_topology_identity_mismatch"}
        if not np.isfinite(traj.xyz).all() or not np.isfinite(reference.xyz).all():
            return {"ok":False,"error":"nonfinite_analysis_coordinates"}
        # Align only on protein CA; ligand displacement remains visible.
        protein_indices = traj.topology.select("protein and name CA")
        if len(protein_indices) >= 3:
            try:
                traj.superpose(reference, frame=0, atom_indices=protein_indices)
            except Exception as exc:
                return {"ok": False, "error": f"protein_alignment_failed: {exc}"}
        else:
            return {"ok": False, "error": "insufficient_protein_alignment_atoms"}

        # 重要：MDTraj 坐标单位为 nm。蛋白对齐后直接按坐标求配体 RMSD，
        # 不能再次调用默认 superpose=True 的 md.rmsd，否则配体逃逸会被抹去。
        delta = traj.xyz[:, lig_indices, :] - reference.xyz[0, lig_indices, :][None, :, :]
        rmsd = np.sqrt(np.mean(np.sum(delta * delta, axis=2), axis=1)) * 10.0
        rmsd_list = [float(x) for x in rmsd]

        # 受体-配体初始重原子接触保持率。初始 4.5 Å 内的接触在后续
        # 6.0 Å 内视为保持，补足单一 RMSD 对柔性配体解释不足的问题。
        protein_heavy = np.asarray([
            atom.index for atom in traj.topology.atoms
            if atom.residue.is_protein and (atom.element is None or atom.element.symbol != "H")
        ], dtype=int)
        ligand_heavy = np.asarray([
            int(i) for i in lig_indices
            if traj.topology.atom(int(i)).element is None
            or traj.topology.atom(int(i)).element.symbol != "H"
        ], dtype=int)
        contact_retention = []
        n_initial_contacts = 0
        if len(protein_heavy) and len(ligand_heavy):
            p0 = reference.xyz[0, protein_heavy, :]
            l0 = reference.xyz[0, ligand_heavy, :]
            d0 = np.sqrt(np.sum((l0[:, None, :] - p0[None, :, :]) ** 2, axis=2))
            lig_pos, prot_pos = np.where(d0 <= 0.45)
            n_initial_contacts = int(len(lig_pos))
            if n_initial_contacts:
                for frame in range(traj.n_frames):
                    lv = traj.xyz[frame, ligand_heavy[lig_pos], :]
                    pv = traj.xyz[frame, protein_heavy[prot_pos], :]
                    distances = np.sqrt(np.sum((lv - pv) ** 2, axis=1))
                    contact_retention.append(float(np.mean(distances <= 0.60)))

        half = len(rmsd_list) // 2
        late = rmsd_list[half:] if half > 0 else rmsd_list
        avg_late = float(np.mean(late)) if late else 0.0
        max_rmsd = float(np.max(rmsd_list)) if rmsd_list else 0.0
        late_retention = contact_retention[half:] if half > 0 else contact_retention
        avg_contact_retention = (
            float(np.mean(late_retention)) if late_retention else None
        )

        return {
            "ok": True,
            "rmsd_reference": "prepared_complex_before_minimization" if reference_path else "first_saved_production_frame",
            "rmsd_values": rmsd_list,
            "average_late": avg_late,
            "max_rmsd": max_rmsd,
            "average_late_contact_retention": avg_contact_retention,
            "contact_retention_values": contact_retention,
            "n_initial_contacts": n_initial_contacts,
            "units": "angstrom",
            "protein_aligned_once": True,
            "ligand_superposition": False,
            "ligand_selection_policy": "unique_parameterized_UNL_residue",
            "ligand_residue_index": int(ligand_residue_index),
            "ligand_residue_name": str(ligand_residue.name),
            "n_ligand_atoms": int(len(lig_indices)),
            "n_frames": int(traj.n_frames),
        }
    except Exception as e:
        logger.warning(f"[MDStability] 配体 RMSD 计算失败: {e}")
        return {"ok": False, "error": str(e)}


def _classify(
    avg_late: float,
    max_rmsd: float,
    contact_retention: Optional[float] = None,
) -> str:
    """按 receptor-frame RMSD + 接触保持率进行快速稳定性筛查。"""
    # RMSD 小而没有任何可跟踪的初始蛋白-配体重原子接触，不能被解释为
    # 口袋稳定；这通常提示配体选择或复合物构建失败。
    if contact_retention is None:
        return "insufficient"
    retention_ok = contact_retention >= 0.60
    retention_marginal = contact_retention >= 0.30
    if avg_late < RMSD_STABLE and max_rmsd < RMSD_MARGINAL and retention_ok:
        return "stable"
    if avg_late < RMSD_MARGINAL and max_rmsd < RMSD_MARGINAL + 2.0 and retention_marginal:
        return "marginal"
    return "unstable"


def run_md_stability_validation(
    receptor_pdb: str,
    poses: List[Any],
    top_n: int = 1,
    simulation_time_ns: float = DEFAULT_SIM_NS,
    work_dir: Optional[str] = None,
    seed: int = 1701,
    experimental_ph: float = 7.4,
    parameterization_protocol: str = "sage_2_3_ashgc",
    solvent_model: str = "explicit",
) -> Dict[str, Any]:
    """
    对 Top-N 对接 pose 运行 MD 稳定性验证。

    Args:
        receptor_pdb: 受体 PDB 路径（与 pose 坐标系一致）
        poses: DockingPose 列表（需有 sdf_content）
        top_n: 验证的 pose 数量（默认 1，MD 耗时）
        simulation_time_ns: 短 MD 时长（默认 1.0ns）
        work_dir: 结果工作目录（默认临时目录）

    Returns:
        {
            "available": bool,
            "method": str,
            "simulation_time_ns": float,
            "per_pose": [ {pose_index, rmsd_avg_late, rmsd_max, verdict, ...} ],
            "best_pose_index": int|None,
            "best_verdict": str|None,
        }
    """
    import tempfile

    if not poses:
        return {"available": False, "per_pose": [], "method": "md_stability"}

    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="md_stab_")

    per_pose = []
    best = None  # (pose_index, verdict_rank)

    rank = {"stable": 0, "marginal": 1, "unstable": 2, "insufficient": 3}

    for i, pose in enumerate(poses[:top_n]):
        sdf = getattr(pose, "sdf_content", None) or ""
        if not sdf:
            per_pose.append({"pose_index": i, "verdict": "unavailable", "error": "无 SDF 内容"})
            continue

        from app.modules.preparation.flexible_receptor import resolve_pose_receptor
        try:
            selected_receptor = resolve_pose_receptor(pose, receptor_pdb)
        except (ValueError, OSError) as exc:
            per_pose.append({'pose_index': i, 'verdict': 'unavailable', 'error': str(exc)})
            continue
        import tempfile
        attempt_dir = tempfile.mkdtemp(prefix=f"md_pose{i}_", dir=work_dir)
        md_info = _run_short_md(
            receptor_pdb=selected_receptor,
            ligand_sdf=sdf,
            work_dir=attempt_dir,
            tag=f"pose{i}",
            simulation_time_ns=simulation_time_ns,
            seed=seed,
            experimental_ph=experimental_ph,
            parameterization_protocol=parameterization_protocol,
            solvent_model=solvent_model,
        )

        if not md_info["success"] or not md_info.get("trajectory_path") or not md_info.get("topology_path"):
            per_pose.append({
                "pose_index": i,
                "verdict": "unavailable",
                "error": md_info.get("error") or "MD 运行失败",
                "md_dir": md_info.get("task_dir"),
            })
            continue

        reference_path = Path(md_info["task_dir"]) / "prepared-complex.pdb"
        if not reference_path.is_file():
            per_pose.append({"pose_index":i,"verdict":"unavailable","error":"prepared_complex_reference_missing",
                             "md_dir":md_info.get("task_dir")})
            continue
        rmsd_info = _compute_ligand_rmsd(md_info["trajectory_path"], md_info["topology_path"], str(reference_path))
        if not rmsd_info.get("ok"):
            per_pose.append({
                "pose_index": i,
                "verdict": "unavailable",
                "error": rmsd_info.get("error") or "RMSD 分析失败",
                "md_dir": md_info.get("task_dir"),
            })
            continue

        verdict = _classify(
            rmsd_info["average_late"],
            rmsd_info["max_rmsd"],
            rmsd_info.get("average_late_contact_retention"),
        )
        per_pose.append({
            "pose_index": i,
            "verdict": verdict,
            "rmsd_avg_late": round(rmsd_info["average_late"], 2),
            "rmsd_max": round(rmsd_info["max_rmsd"], 2),
            "n_ligand_atoms": rmsd_info["n_ligand_atoms"],
            "n_frames": rmsd_info["n_frames"],
            "rmsd_values": [round(x, 2) for x in rmsd_info["rmsd_values"]],
            "rmsd_units": "angstrom",
            "rmsd_reference": rmsd_info.get("rmsd_reference"),
            "contact_retention_avg_late": (
                round(rmsd_info["average_late_contact_retention"], 3)
                if rmsd_info.get("average_late_contact_retention") is not None else None
            ),
            "n_initial_contacts": rmsd_info.get("n_initial_contacts", 0),
            "ligand_selection_policy": rmsd_info.get("ligand_selection_policy"),
            "ligand_residue_index": rmsd_info.get("ligand_residue_index"),
            "ligand_residue_name": rmsd_info.get("ligand_residue_name"),
            "validation_scope": "rapid_instability_screen_not_pose_proof",
            "receptor_path": selected_receptor,
            "receptor_sha256": hashlib.sha256(Path(selected_receptor).read_bytes()).hexdigest(),
            "pose_sha256": hashlib.sha256(sdf.encode()).hexdigest(),
            "md_dir": md_info.get("task_dir"),
            **md_info["protocol_manifest"],
        })

        if best is None or rank[verdict] < rank[best[1]]:
            best = (i, verdict)

    valid = [
        p for p in per_pose
        if p["verdict"] in {"stable", "marginal", "unstable"}
    ]
    return {
        "available": bool(valid),
        "method": "md_stability_short_md",
        "evidence_scope": "rapid_instability_screen_not_pose_proof",
        "caveat": "短程MD描述给定溶剂和受体约束条件下的漂移，不能单独证明天然结合模式",
        "simulation_time_ns": simulation_time_ns,
        "seed":seed,
        "rmsd_reference": "prepared_complex_before_minimization",
        "per_pose": per_pose,
        "best_pose_index": best[0] if best else None,
        "best_verdict": best[1] if best else None,
    }


def run_repeated_md_validation(receptor_pdb, poses, top_n=1, simulation_time_ns=DEFAULT_SIM_NS,
                               work_dir=None, *, seeds=(1701, 3038, 4375), experimental_ph=7.4,
                               parameterization_protocol="sage_2_3_ashgc", solvent_model="explicit"):
    """Repeat initial-state dynamics; incomplete trajectories cannot imply stability."""
    import tempfile
    if len(seeds)<3 or len(set(seeds))!=len(seeds) or any(isinstance(s,bool) or not isinstance(s,int) or not 0<s<2**31 for s in seeds):
        raise ValueError('at_least_three_unique_positive_md_seeds_required')
    root=Path(work_dir or tempfile.mkdtemp(prefix='md_repeated_'))
    root.mkdir(parents=True,exist_ok=True)
    attempt=Path(tempfile.mkdtemp(prefix='replicated_md_',dir=root));replicates=[]
    for index, seed in enumerate(seeds):
        folder=attempt/f'replicate_{index}';folder.mkdir()
        result=run_md_stability_validation(receptor_pdb,poses,top_n=top_n,
            simulation_time_ns=simulation_time_ns,work_dir=str(folder),seed=seed,
            experimental_ph=experimental_ph,parameterization_protocol=parameterization_protocol,solvent_model=solvent_model)
        replicates.append({'seed':seed,'result':result})
        (attempt/'replicates.json').write_text(json.dumps(replicates,indent=2,allow_nan=False))
    per_pose=[]
    for index, pose in enumerate(poses[:top_n]):
        observed=[]
        for replicate in replicates:
            row=next((r for r in replicate['result'].get('per_pose',[]) if r['pose_index']==index),
                     {'pose_index':index,'verdict':'unavailable'})
            observed.append(dict(row,seed=replicate['seed']))
        verdicts=[r['verdict'] for r in observed]
        complete=all(v in {'stable','marginal','unstable'} for v in verdicts)
        verdict='unstable' if 'unstable' in verdicts else 'insufficient' if not complete else 'stable' if all(v=='stable' for v in verdicts) else 'marginal'
        common_protocol={'experimental_ph':experimental_ph,'ligand_parameterization_protocol':parameterization_protocol,
            'solvent_model':solvent_model,'solvent':'amber14/tip3p.xml' if solvent_model=='explicit' else 'implicit/obc2.xml',
            'simulation_time_ns':simulation_time_ns,'equilibrium_time_ns':DEFAULT_EQ_NS,
            'timestep_fs':DEFAULT_TIMESTEP_FS,'temperature_k':300.0,'pressure_bar':1.0,
            'constraints':'h-bonds','protein_position_restraints':True,'output_frequency_ps':DEFAULT_OUTPUT_PS}
        per_pose.append({'pose_index':index,'candidate_id':(getattr(pose,'interaction_summary',None) or {}).get('research_candidate_id'),
            'pose_sha256':hashlib.sha256((getattr(pose,'sdf_content',None) or '').encode()).hexdigest(),
            'receptor_sha256':observed[0].get('receptor_sha256'),
            'parameterization_protocol':parameterization_protocol,'experimental_ph':experimental_ph,
            'solvent_model':solvent_model,'solvent_forcefield':'amber14/tip3p.xml' if solvent_model=='explicit' else 'implicit/obc2.xml',
            'simulation_time_ns':simulation_time_ns,
            'md_protocol':common_protocol,'md_protocol_sha256':_canonical_sha(common_protocol),
            'verdict':verdict,'requested_replicates':len(seeds),
            'completed_replicates':sum(v in {'stable','marginal','unstable'} for v in verdicts),
            'replicates':observed,'validation_scope':'repeated_short_'+solvent_model+'_MD_instability_screen'})
    summary={'available':any(r['completed_replicates']==len(seeds) for r in per_pose),
        'method':'repeated_md_stability','evidence_scope':'instability_screen_not_pose_correctness_probability',
        'simulation_time_ns':simulation_time_ns,'solvent_model':solvent_model,'seeds':list(seeds),'per_pose':per_pose,
        'best_pose_index':None,'best_verdict':None,'artifact_directory':str(attempt)}
    (attempt/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary
