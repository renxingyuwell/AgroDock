# -*- coding: utf-8 -*-
"""
复合物精化评估模块 (Complex Refinement Assessment)

对对接产生的构象做轻量级的"物理合理性"精化评估，用于在经验打分（Vina/GNINA）
之上补充 pose 质量信号。不依赖 Amber 拓扑（避免 tleap 命名/环境问题），
使用 RDKit 力场 + 几何检查，可靠且快速。

核心指标：
1. ligand_strain: 配体内部应变能（MMFF 最小化前后能量差，越低越稳定）
2. clash_score: 受体-配体空间冲突（越少越好）
3. contact_count: 受体-配体接触残基数（评估结合埋深）
4. refined_score: 综合 0-100 精化评分（越高越好）

设计定位：
- 精确模式/AI交叉验证：对 Top-N pose 计算精化评分，作为复合物质量信号，辅助重排。
- 与 rank-by-rank（ensemble_rank）互补：ensemble_rank 关注"多打分一致性"，
  本模块关注"pose 的物理合理性（构象应变/冲突）"。
"""

import logging
import math
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None
    AllChem = None

# clash 判定阈值（Å）
CLASH_DIST = 2.0          # 受体-配体重原子距离小于该值视为冲突
CLASH_MAX_ACCEPTABLE = 4  # 可接受的冲突对数上限
CONTACT_DIST = 4.0        # 接触距离


def _parse_receptor_heavy_atoms(receptor_pdb_path: str) -> List[Tuple[float, float, float, str]]:
    """
    解析受体 PDB 的重原子坐标与残基名。
    Returns: [(x, y, z, residue_key), ...]
    """
    atoms = []
    try:
        with open(receptor_pdb_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                # 跳过氢
                name = line[12:16].strip()
                if name.startswith("H"):
                    continue
                try:
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except (ValueError, IndexError):
                    continue
                res_key = f"{line[17:20].strip()}{line[22:26].strip()}"
                atoms.append((x, y, z, res_key))
    except Exception as e:
        logger.debug(f"受体解析失败: {e}")
    return atoms


def _parse_pdbqt_ligand(pdbqt_content: str) -> Dict[str, Any]:
    """Read ligand atoms only; exclude flex residues, H and macrocycle glue."""
    from app.modules.preparation.ligand_reconstruction import parse_ligand_records
    result = {"smiles": None, "heavy_coords": [], "smiles_to_pdbqt": {},
              "pdbqt_heavy_idx": [], "available": False}
    try:
        parsed = parse_ligand_records(pdbqt_content)
        result["smiles"] = parsed.smiles
        result["smiles_to_pdbqt"] = parsed.index_map
        for serial, atom in sorted(parsed.atoms.items()):
            if atom['element'] not in (None, 'H'):
                result['heavy_coords'].append((*atom['xyz'], atom['element']))
                result['pdbqt_heavy_idx'].append(serial)
        result['available'] = bool(result['heavy_coords'])
    except ValueError as exc:
        result['unavailable_reason'] = str(exc)
    return result


def _ligand_heavy_coords(sdf_content: str, pdbqt_content: str = "") -> List[Tuple[float, float, float]]:
    """优先从 PDBQT 提取配体重原子坐标；无 PDBQT 时回退 SDF。"""
    if pdbqt_content:
        parsed = _parse_pdbqt_ligand(pdbqt_content)
        if parsed["heavy_coords"]:
            return [(c[0], c[1], c[2]) for c in parsed["heavy_coords"]]
    if not RDKIT_AVAILABLE or not sdf_content:
        return []
    mol = Chem.MolFromMolBlock(sdf_content, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return []
    conf = mol.GetConformer()
    coords = []
    for i, atom in enumerate(mol.GetAtoms()):
        if atom.GetAtomicNum() > 1:
            p = conf.GetAtomPosition(i)
            coords.append((p.x, p.y, p.z))
    return coords


def compute_ligand_strain(sdf_content: str = "", pdbqt_content: str = "") -> Dict[str, Any]:
    """Assess a complete mapped pose without embedding any missing heavy atoms."""
    result = {"strain_energy": None, "ff_energy_before": None,
              "ff_energy_after": None, "rmsd_shift": None,
              "unstable": False, "available": False,
              "unavailable_reason": "missing_ligand_coordinates"}
    if not RDKIT_AVAILABLE:
        result["unavailable_reason"] = "rdkit_unavailable"
        return result
    try:
        template = Chem.MolFromMolBlock(sdf_content, removeHs=False) if sdf_content else None
        if pdbqt_content:
            from app.modules.preparation.ligand_reconstruction import reconstruct_ligand
            # The exported SDF is not the original preparation atom order.
            # Embedded SMILES/IDX must provide identity for this re-export.
            mol, audit = reconstruct_ligand(pdbqt_content)
            if mol is None:
                result['unavailable_reason'] = audit['reason']
                result['chemical_reconstruction'] = audit
                return result
            if template is not None:
                from app.modules.preparation.ligand_reconstruction import chemical_identity
                if chemical_identity(mol) != chemical_identity(template):
                    result['unavailable_reason'] = 'sdf_pdbqt_identity_mismatch'
                    return result
            assessed = _mmff_strain(mol)
            assessed['chemical_reconstruction'] = audit
            assessed['coordinate_source'] = 'mapped_docked_pdbqt'
            return assessed
        if template is not None and template.GetNumConformers():
            mol = Chem.AddHs(template, addCoords=True)
            assessed = _mmff_strain(mol)
            assessed['coordinate_source'] = 'submitted_sdf'
            return assessed
    except Exception as exc:
        result['unavailable_reason'] = 'ligand_reconstruction_error'
        result['error_type'] = type(exc).__name__
    return result


def _mmff_strain(mol) -> Dict[str, Any]:
    """Measure energy released to an isolated-ligand local MMFF minimum.

    This is a same-state potential-energy diagnostic, not binding strain free
    energy. Work on a copy so assessment cannot move the submitted pose.
    """
    result = {"strain_energy": None, "ff_energy_before": None,
              "ff_energy_after": None, "rmsd_shift": None,
              "unstable": False, "available": False,
              "energy_unit": "kcal/mol", "force_field": "MMFF94",
              "reference": "isolated_ligand_local_minimum_same_microstate",
              "minimization_converged": False, "unavailable_reason": None}
    try:
        if mol.GetNumConformers() == 0:
            result["unavailable_reason"] = "missing_coordinates"
            return result
        mol = Chem.Mol(mol)
        conf = mol.GetConformer()
        before = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
                  for i in range(mol.GetNumAtoms())]
        if not all(math.isfinite(value) for point in before for value in point):
            result["unavailable_reason"] = "nonfinite_coordinates"
            return result
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if props is None:
            result["unavailable_reason"] = "missing_mmff_parameters"
            return result
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        if ff is None:
            result["unavailable_reason"] = "force_field_unavailable"
            return result
        e_before = float(ff.CalcEnergy())
        if not math.isfinite(e_before):
            result["unavailable_reason"] = "nonfinite_energy"
            return result
        result["ff_energy_before"] = e_before
        status = ff.Minimize(maxIts=200)
        result["minimization_status"] = status
        e_after = float(ff.CalcEnergy())
        if not math.isfinite(e_after):
            result["unavailable_reason"] = "nonfinite_energy"
            return result
        result["ff_energy_after"] = e_after
        if status != 0:
            result["unavailable_reason"] = "minimization_not_converged"
            return result
        if e_after > e_before + 1e-6:
            result["unstable"] = True
            result["unavailable_reason"] = "minimization_increased_energy"
            return result
        conf2 = mol.GetConformer()
        after = [(conf2.GetAtomPosition(i).x, conf2.GetAtomPosition(i).y, conf2.GetAtomPosition(i).z)
                 for i in range(mol.GetNumAtoms())]
        if not all(math.isfinite(value) for point in after for value in point):
            result["unavailable_reason"] = "nonfinite_minimized_coordinates"
            return result
        heavy_idx = [i for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() > 1]
        if heavy_idx:
            n = len(heavy_idx)
            sq = sum(
                (before[i][0] - after[i][0]) ** 2 +
                (before[i][1] - after[i][1]) ** 2 +
                (before[i][2] - after[i][2]) ** 2
                for i in heavy_idx
            )
            rmsd = math.sqrt(sq / n)
        else:
            rmsd = None
        strain_energy = max(0.0, e_before - e_after)
        result.update({
            "strain_energy": strain_energy,
            "ff_energy_before": float(e_before) if e_before is not None else None,
            "ff_energy_after": float(e_after) if e_after is not None else None,
            "rmsd_shift": float(rmsd) if rmsd is not None else None,
            "minimization_converged": True,
            "available": True,
        })
    except Exception as e:
        result["unavailable_reason"] = "mmff_calculation_failed"
        logger.debug(f"MMFF 应变计算失败: {e}")
    return result


def compute_clash_and_contacts(
    receptor_pdb_path: str, sdf_content: str = "", pdbqt_content: str = ""
) -> Dict[str, Any]:
    """
    受体-配体 clash 与接触分析。

    Returns:
        {
            "clash_count": int,          # 冲突重原子对数量（距离<CLASH_DIST）
            "clash_residues": list,      # 冲突涉及的受体残基
            "contact_count": int,        # 接触残基数（距离<CONTACT_DIST）
            "contact_residues": list,    # 接触残基
            "min_distance": float|None,  # 最近受体-配体重原子距离
            "available": bool,
        }
    """
    result = {"clash_count": 0, "clash_residues": [], "contact_count": 0,
              "contact_residues": [], "min_distance": None, "available": False}
    try:
        rec_atoms = _parse_receptor_heavy_atoms(receptor_pdb_path)
        lig_coords = _ligand_heavy_coords(sdf_content, pdbqt_content)
        if not rec_atoms or not lig_coords:
            return result

        clash_count = 0
        clash_res = set()
        contact_res = set()
        min_dist = float("inf")
        for lx, ly, lz in lig_coords:
            for rx, ry, rz, rkey in rec_atoms:
                d = math.sqrt((lx - rx) ** 2 + (ly - ry) ** 2 + (lz - rz) ** 2)
                if d < min_dist:
                    min_dist = d
                if d < CLASH_DIST:
                    clash_count += 1
                    clash_res.add(rkey)
                if d < CONTACT_DIST:
                    contact_res.add(rkey)
        result.update({
            "clash_count": clash_count,
            "clash_residues": sorted(clash_res),
            "contact_count": len(contact_res),
            "contact_residues": sorted(contact_res),
            "min_distance": float(min_dist) if min_dist != float("inf") else None,
            "available": True,
        })
    except Exception as e:
        logger.debug(f"clash 分析失败: {e}")
    return result


def assess_pose(
    receptor_pdb_path: str,
    pose: Any,
    strain_weight: float = 0.5,
) -> Dict[str, Any]:
    """
    对单个 pose 做复合物精化评估。

    Args:
        receptor_pdb_path: 对接用的受体 PDB 路径（与 pose 坐标系一致）
        pose: DockingPose（需有 sdf_content、pdbqt_content、affinity 等）
        strain_weight: 应变能在精化评分中的权重（0-1）

    Returns:
        {
            "strain": {...},
            "clash": {...},
            "refined_score": float|None,   # 0-100
            "quality_label": str,          # excellent/good/moderate/poor
        }
    """
    sdf = getattr(pose, "sdf_content", None) or ""
    pdbqt = getattr(pose, "pdbqt_content", None) or ""
    strain = compute_ligand_strain(sdf, pdbqt)
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor
    try:
        selected_receptor = resolve_pose_receptor(pose, receptor_pdb_path)
        clash = compute_clash_and_contacts(selected_receptor, sdf, pdbqt)
        clash['receptor_path'] = selected_receptor
    except (ValueError, OSError) as exc:
        clash = {'available': False, 'unavailable_reason': str(exc)}

    refined_score = None
    quality = "moderate"

    if strain.get("available") or clash.get("available"):
        # 分项评分（0-100）
        strain_score = None
        if strain.get("available"):
            if strain.get("unstable"):
                # 能量爆炸 = pose 内部有严重原子重叠/不可信构象 → 直接低分
                strain_score = 20.0
            else:
                se = strain.get("strain_energy")
                rmsd_shift = strain.get("rmsd_shift")
                # 应变能 <2 kcal/mol → 100；>12 → 0（线性）
                se_score = 100.0 * (1.0 - (se or 0.0) / 12.0) if se is not None else 50.0
                # 最小化位移 <0.8Å → 100；>4Å → 0（线性）
                rmsd_score = 100.0 * (1.0 - (rmsd_shift or 0.0) / 4.0) if rmsd_shift is not None else 50.0
                strain_score = 0.6 * max(0.0, min(100.0, se_score)) + 0.4 * max(0.0, min(100.0, rmsd_score))
        clash_score = None
        if clash.get("available"):
            cc = clash["clash_count"]
            # 0 冲突 → 100；>=CLASH_MAX_ACCEPTABLE*2 → 0
            clash_score = max(0.0, min(100.0, 100.0 * (1.0 - cc / (CLASH_MAX_ACCEPTABLE * 2))))
        # 融合（应变能不可用时只用 clash）
        parts = []
        weights = []
        if strain_score is not None:
            parts.append(strain_score)
            weights.append(strain_weight)
        if clash_score is not None:
            parts.append(clash_score)
            weights.append(1.0 - strain_weight if strain_score is not None else 1.0)
        if parts:
            refined_score = sum(p * w for p, w in zip(parts, weights)) / sum(weights)

        if refined_score is not None:
            if refined_score >= 80:
                quality = "excellent"
            elif refined_score >= 60:
                quality = "good"
            elif refined_score >= 40:
                quality = "moderate"
            else:
                quality = "poor"

    return {
        "strain": strain,
        "clash": clash,
        "refined_score": round(refined_score, 1) if refined_score is not None else None,
        "quality_label": quality,
    }


def refine_top_poses(receptor_pdb_path: str, poses: List[Any], top_n: int = 5) -> Dict[str, Any]:
    """
    对 Top-N 构象批量做复合物精化评估。

    Returns:
        {
            "assessed": [ {pose_index, affinity, refined_score, quality_label, ...} ],
            "best_refined_index": int|None,  # 精化评分最高的 pose 索引
            "available": bool,
        }
    """
    if not poses:
        return {"assessed": [], "best_refined_index": None, "available": False}

    assessed = []
    for i, pose in enumerate(poses[:top_n]):
        info = assess_pose(receptor_pdb_path, pose)
        aff = getattr(pose, "affinity", None)
        assessed.append({
            "pose_index": i,
            "affinity": float(aff) if aff is not None else None,
            "refined_score": info["refined_score"],
            "quality_label": info["quality_label"],
            "strain_energy": info["strain"].get("strain_energy"),
            "strain": info["strain"],
            "clash": info["clash"],
            "clash_count": info["clash"].get("clash_count"),
            "contact_count": info["clash"].get("contact_count"),
        })

    valid = [a for a in assessed if a["refined_score"] is not None]
    best_idx = None
    if valid:
        best = max(valid, key=lambda a: a["refined_score"])
        best_idx = best["pose_index"]

    logger.info(
        f"[ComplexRefiner] 精化评估完成: {len(valid)}/{len(assessed)} 个 pose 可评估, "
        f"最佳精化 pose={best_idx}"
    )
    return {
        "assessed": assessed,
        "best_refined_index": best_idx,
        "available": bool(valid),
    }
