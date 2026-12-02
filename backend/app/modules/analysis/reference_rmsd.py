# -*- coding: utf-8 -*-
"""
参考配体 receptor-frame RMSD 模块

在共同受体坐标系中比较对接构象与参考配体。严禁单独叠合配体，
否则会抹去 docking 需要评价的平移与旋转误差。
这是验证对接结合模式是否正确的最直接方法。

RMSD 判定标准 (CASF-2016):
  - < 1.0 Å: 优秀 (接近晶体精度)
  - < 2.0 Å: 成功 (结合模式正确)
  - 2.0-3.0 Å: 可接受 (大致正确)
  - > 3.0 Å: 不可靠 (结合模式可能完全不同)
"""

import logging
import numpy as np
from typing import Dict, Any, Optional, List

logger = logging.getLogger("agrodock.analysis.reference_rmsd")

RDKIT_AVAILABLE = False
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from rdkit.Chem import rdFMCS
    RDKIT_AVAILABLE = True
except ImportError:
    pass


def calculate_reference_rmsd(
    docked_sdf: str,
    reference_sdf: str,
    align_first: bool = False,
) -> Dict[str, Any]:
    """
    计算对接构象与参考配体的 RMSD

    Args:
        docked_sdf: 对接结果 SDF 内容（Top-1 构象）
        reference_sdf: 参考配体 SDF 内容（共晶/已知构象）
        align_first: 已弃用。为 True 时拒绝计算，避免产生虚假的 docking RMSD。

    Returns:
        {
            "available": bool,
            "rmsd_heavy": float,        # 重原子 RMSD (Å)
            "rmsd_all": float,          # 全原子 RMSD (Å)
            "quality": str,             # excellent/good/acceptable/poor
            "quality_cn": str,          # 中文标签
            "n_matched_atoms": int,     # 匹配的原子数
            "interpretation": str,      # 解释
        }
    """
    result: Dict[str, Any] = {
        "available": False,
        "rmsd_heavy": None,
        "rmsd_all": None,
        "quality": "unknown",
        "quality_cn": "未知",
        "n_matched_atoms": 0,
        "interpretation": "",
    }

    if not RDKIT_AVAILABLE:
        result["message"] = "RDKit 不可用"
        return result

    try:
        if align_first:
            result["message"] = (
                "拒绝 ligand-only alignment：参考 pose RMSD 必须在共同受体坐标系中计算"
            )
            result["method"] = "receptor_frame_symmetry_aware"
            return result

        from app.modules.analysis.pose_metrics import receptor_frame_rmsd_sdf

        # 解析分子仅用于明确错误信息；实际映射由共享科学度量模块执行。
        docked_mol = Chem.MolFromMolBlock(docked_sdf, removeHs=False)
        ref_mol = Chem.MolFromMolBlock(reference_sdf, removeHs=False)

        if docked_mol is None:
            result["message"] = "无法解析对接构象 SDF"
            return result
        if ref_mol is None:
            result["message"] = "无法解析参考配体 SDF"
            return result

        metric = receptor_frame_rmsd_sdf(docked_sdf, reference_sdf, allow_mcs=False)
        if metric is None:
            result["message"] = (
                "对接配体与参考配体不是同一完整重原子化学图；"
                "为避免用部分结构虚报成功，未计算参考 RMSD"
            )
            result["method"] = "receptor_frame_symmetry_aware"
            return result
        rmsd_heavy = metric.rmsd
        rmsd_all = None

        # 质量评级
        if rmsd_heavy < 1.0:
            quality, quality_cn = "excellent", "优秀"
            interpretation = f"RMSD = {rmsd_heavy:.2f}Å，接近晶体结构精度，结合模式高度可信"
        elif rmsd_heavy < 2.0:
            quality, quality_cn = "good", "良好"
            interpretation = f"RMSD = {rmsd_heavy:.2f}Å，结合模式正确，关键相互作用模式可靠"
        elif rmsd_heavy < 3.0:
            quality, quality_cn = "acceptable", "可接受"
            interpretation = f"RMSD = {rmsd_heavy:.2f}Å，结合模式大致正确，但局部构象可能有偏差"
        else:
            quality, quality_cn = "poor", "不可靠"
            interpretation = (
                f"RMSD = {rmsd_heavy:.2f}Å，结合模式偏差较大。"
                "可能原因：受体构象不匹配、配体柔性过大、或结合位点定义不准确"
            )

        result.update({
            "available": True,
            "rmsd_heavy": round(rmsd_heavy, 2),
            "rmsd_all": None,
            "quality": quality,
            "quality_cn": quality_cn,
            "n_matched_atoms": metric.matched_atoms,
            "mapping_coverage": round(metric.coverage, 4),
            "mapping_method": metric.mapping_method,
            "symmetry_mappings_evaluated": metric.symmetry_mappings_evaluated,
            "coordinate_frame": "shared_receptor_frame",
            "ligand_superposition": False,
            "interpretation": interpretation,
        })

        logger.info(f"[RefRMSD] RMSD={rmsd_heavy:.2f}Å, quality={quality}")

    except Exception as e:
        logger.warning(f"[RefRMSD] 计算失败: {e}")
        result["message"] = str(e)

    return result


def _simple_rmsd(mol1, mol2) -> float:
    """简单的坐标 RMSD（不做叠合）"""
    try:
        conf1 = mol1.GetConformer()
        conf2 = mol2.GetConformer()
        n = min(mol1.GetNumAtoms(), mol2.GetNumAtoms())
        sum_sq = 0.0
        for i in range(n):
            p1 = conf1.GetAtomPosition(i)
            p2 = conf2.GetAtomPosition(i)
            sum_sq += (p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2
        return (sum_sq / n) ** 0.5
    except Exception:
        return 999.0


def _build_atom_map_by_mcs(mol1, mol2):
    """Use MCS as a robust fallback mapping for RMSD alignment."""
    try:
        mcs = rdFMCS.FindMCS(
            [mol1, mol2],
            timeout=5,
            completeRingsOnly=True,
            ringMatchesRingOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
        )
        if not mcs or not mcs.smartsString:
            return None
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is None:
            return None
        match1 = mol1.GetSubstructMatch(patt)
        match2 = mol2.GetSubstructMatch(patt)
        if not match1 or not match2 or len(match1) != len(match2):
            return None
        if len(match1) < 6:
            # 匹配原子太少时，RMSD 统计意义不足
            return None
        return list(zip(match1, match2))
    except Exception as e:
        logger.debug("[RefRMSD] MCS 映射失败: %s", e)
        return None
