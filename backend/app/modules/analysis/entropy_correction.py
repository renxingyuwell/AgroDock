# -*- coding: utf-8 -*-
"""
柔性配体构象熵校正

Vina/Vinardo 打分函数的已知缺陷之一：低估柔性配体结合时的构象熵惩罚。
自由配体在溶液中可自由旋转，结合到受体后旋转键被冻结，
这个 entropic cost 在 Vina 中通过内部 num_rotor_penalty 部分建模，
但文献表明 Vina 对高柔性配体（>8 旋转键）的熵惩罚不足。

本模块提供:
  1. 基于旋转键数的构象熵惩罚估算 (ΔS_conf)
  2. 校正后的自由能: ΔG_corrected = ΔG_vina + T·ΔS_conf_penalty
  3. 校正置信度标签: 告诉用户校正的可靠程度

参考文献:
  - Forli & Olson (2012) J Chem Inf Model, Vina scoring function analysis
  - Mobley & Gilson (2017) Ann Rev Biophys, entropy estimation review
  - CASF-2016 benchmark: Vina rotatable bond penalty calibration
"""

import logging
import math
from typing import Optional, Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


# === 经验参数 ===

# 每个冻结的旋转键的熵惩罚 (kcal/mol)
# 文献范围: 0.3-0.7 kcal/mol per frozen bond
# Vina 内部已有 ~0.3 kcal/mol/bond，我们补偿额外的未建模部分
ENTROPY_PER_ROTATABLE_BOND = 0.3  # 额外补偿值

# 旋转键阈值: 低于此值不校正（Vina 内部已充分建模）
ROTATABLE_BOND_THRESHOLD = 7

# 温度 (K)
TEMPERATURE = 298.15  # 25°C

# Boltzmann 常数 (kcal/(mol·K))
K_BOLTZMANN = 0.001987204


def count_rotatable_bonds(mol=None, smiles: Optional[str] = None) -> int:
    """
    计算可旋转键数量

    Args:
        mol: RDKit 分子对象
        smiles: 或者 SMILES 字符串

    Returns:
        可旋转键数
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        
        if mol is None and smiles:
            mol = Chem.MolFromSmiles(smiles)
        
        if mol is None:
            return 0
        
        return Descriptors.NumRotatableBonds(mol)
    except Exception:
        return 0


def compute_entropy_correction(
    n_rotatable_bonds: int,
    vina_affinity: float,
) -> Dict[str, Any]:
    """
    计算柔性配体的构象熵校正

    Args:
        n_rotatable_bonds: 可旋转键数量
        vina_affinity: Vina 原始亲和力 (kcal/mol，负值)

    Returns:
        {
            "needs_correction": bool,
            "n_rotatable_bonds": int,
            "entropy_penalty": float,  # 额外熵惩罚 (正值)
            "corrected_affinity": float,  # 校正后亲和力 (更正的数值)
            "correction_confidence": str,  # 校正置信度
            "explanation": str,
        }
    """
    result: Dict[str, Any] = {
        "needs_correction": False,
        "n_rotatable_bonds": n_rotatable_bonds,
        "entropy_penalty": 0.0,
        "corrected_affinity": vina_affinity,
        "correction_confidence": "not_applicable",
        "explanation": "",
    }
    
    if n_rotatable_bonds <= ROTATABLE_BOND_THRESHOLD:
        result["explanation"] = (
            f"旋转键数 ({n_rotatable_bonds}) ≤ {ROTATABLE_BOND_THRESHOLD}，"
            f"Vina 内部熵惩罚已充分建模，无需额外校正"
        )
        return result
    
    # 超出阈值的额外旋转键
    excess_bonds = n_rotatable_bonds - ROTATABLE_BOND_THRESHOLD
    
    # 线性熵惩罚（保守估计）
    entropy_penalty = excess_bonds * ENTROPY_PER_ROTATABLE_BOND
    
    # 对极高柔性配体（>15 旋转键）加上非线性修正
    # 因为多旋转键间存在耦合效应，实际熵惩罚稍高于线性
    if n_rotatable_bonds > 15:
        coupling_factor = 1.0 + 0.05 * (n_rotatable_bonds - 15)
        entropy_penalty *= coupling_factor
    
    # 校正亲和力: 向正方向（更弱）调整
    corrected_affinity = vina_affinity + entropy_penalty
    
    # 校正置信度
    if n_rotatable_bonds <= 10:
        confidence = "high"
        conf_note = "轻度校正，精度较高"
    elif n_rotatable_bonds <= 15:
        confidence = "medium"
        conf_note = "中度校正，误差约 ±0.5 kcal/mol"
    else:
        confidence = "low"
        conf_note = "重度校正，高柔性配体对接结果本身可靠性有限"
    
    result.update({
        "needs_correction": True,
        "entropy_penalty": round(entropy_penalty, 2),
        "corrected_affinity": round(corrected_affinity, 2),
        "correction_confidence": confidence,
        "explanation": (
            f"配体含 {n_rotatable_bonds} 个旋转键（超出阈值 {ROTATABLE_BOND_THRESHOLD} 个），"
            f"Vina 可能低估结合时的构象熵损失。"
            f"额外熵惩罚: +{entropy_penalty:.2f} kcal/mol。"
            f"校正后亲和力: {corrected_affinity:.2f} kcal/mol。"
            f"（{conf_note}）"
        ),
    })
    
    return result


def batch_entropy_correction(
    poses: List[Any],
    n_rotatable_bonds: int,
) -> List[Dict[str, Any]]:
    """
    对一批构象批量计算熵校正

    Args:
        poses: DockingPose 列表
        n_rotatable_bonds: 配体旋转键数

    Returns:
        每个构象的熵校正结果列表
    """
    corrections = []
    for pose in poses:
        affinity = getattr(pose, 'affinity', 0.0)
        correction = compute_entropy_correction(n_rotatable_bonds, affinity)
        corrections.append(correction)
    return corrections
