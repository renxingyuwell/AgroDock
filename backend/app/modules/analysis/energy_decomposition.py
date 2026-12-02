# -*- coding: utf-8 -*-
"""
逐残基能量分解模块

从对接结果中提取每个接触残基对总结合能的贡献，
生成能量分解热图数据。

方法:
  基于 Vina 评分函数逐原子对拆分:
  - 读取 PDBQT 中的原子坐标和类型
  - 计算每个残基-配体原子对的 Vina 项 (gauss, repulsion, hydrophobic, hbond)
  - 按残基聚合

输出:
  残基 → ΔG 贡献 (kcal/mol)，分为极性和非极性两部分

注意:
  这不是 MMPBSA decomp，而是 Vina 评分的逐残基拆分。
  精度与 Vina 评分函数一致。
"""

import logging
import math
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("agrodock.analysis.energy_decomposition")

try:
    from rdkit import Chem
    from scipy.spatial.distance import cdist
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


# Vina 评分函数参数 (简化版)
# gauss1(d, 0, 0.5)   + gauss2(d, 3, 2)   + repulsion(d, 0)
# + hydrophobic(d, 0.5, 1.5) + hbond(d, -0.7, 0)
# d = distance - (r_vdw1 + r_vdw2)

# 简化 vdW 半径
VDW_RADII = {
    'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8, 'P': 1.8,
    'F': 1.47, 'Cl': 1.75, 'Br': 1.85, 'I': 1.98,
    'H': 1.2, 'Fe': 1.25, 'Zn': 1.39, 'Ca': 1.97,
}

# 极性原子 (供体/受体)
POLAR_ELEMENTS = {'N', 'O', 'S', 'F'}


def _vina_gauss(d: float, offset: float, width: float) -> float:
    """Vina 高斯项"""
    return math.exp(-(d - offset)**2 / (2 * width**2))


def _vina_repulsion(d: float) -> float:
    """Vina 排斥项"""
    if d < 0:
        return d * d
    return 0.0


def _vina_hydrophobic(d: float) -> float:
    """Vina 疏水项 (1.5Å 截断)"""
    if d < 0.5:
        return 1.0
    elif d < 1.5:
        return 1.0 - (d - 0.5)
    return 0.0


def _vina_hbond(d: float) -> float:
    """Vina 氢键项"""
    if d < -0.7:
        return 1.0
    elif d < 0.0:
        return d / -0.7
    return 0.0


def decompose_energy_by_residue(
    receptor_pdb_path: str,
    ligand_sdf_content: str,
    total_affinity: float,
) -> Dict[str, Any]:
    """
    逐残基能量分解

    Args:
        receptor_pdb_path: 受体 PDB 路径
        ligand_sdf_content: 配体 SDF 内容
        total_affinity: Vina 总亲和力 (kcal/mol)

    Returns:
        {
            "available": bool,
            "residues": [
                {
                    "residue": str,       # 残基标识
                    "total": float,       # 总贡献 (kcal/mol)
                    "polar": float,       # 极性贡献
                    "nonpolar": float,    # 非极性贡献
                    "n_contacts": int,    # 接触原子对数
                    "percentage": float,  # 占总能量百分比
                },
                ...
            ],
            "n_contributing": int,
            "top_contributors": list,     # Top-5 残基
        }
    """
    result: Dict[str, Any] = {
        "available": False,
        "residues": [],
        "n_contributing": 0,
        "top_contributors": [],
    }

    if not RDKIT_AVAILABLE:
        result["message"] = "RDKit 不可用"
        return result

    try:
        # 1. 解析配体
        mol = Chem.MolFromMolBlock(ligand_sdf_content, removeHs=False)
        if mol is None or mol.GetNumConformers() == 0:
            result["message"] = "无法解析配体 SDF"
            return result

        conf = mol.GetConformer()
        lig_coords = conf.GetPositions()
        lig_elements = [atom.GetSymbol() for atom in mol.GetAtoms()]

        # 2. 解析受体残基 (增加简单的单次任务缓存)
        if not hasattr(decompose_energy_by_residue, "_res_cache"):
            decompose_energy_by_residue._res_cache = {}
            
        if receptor_pdb_path not in decompose_energy_by_residue._res_cache:
            decompose_energy_by_residue._res_cache[receptor_pdb_path] = _parse_receptor_atoms(receptor_pdb_path)
            
        residues = decompose_energy_by_residue._res_cache[receptor_pdb_path]
        if not residues:
            result["message"] = "无法解析受体 PDB"
            return result

        # 3. 逐残基计算能量贡献
        residue_energies = []
        total_raw = 0.0

        for res_id, res_data in residues.items():
            res_coords = np.array(res_data["coords"])
            res_elements = res_data["elements"]

            # 距离矩阵
            dists = cdist(lig_coords, res_coords)
            min_dist = np.min(dists)

            if min_dist > 8.0:
                continue

            polar_energy = 0.0
            nonpolar_energy = 0.0
            n_contacts = 0

            for i in range(len(lig_coords)):
                l_elem = lig_elements[i]
                l_vdw = VDW_RADII.get(l_elem, 1.7)

                for j in range(len(res_coords)):
                    raw_dist = dists[i, j]
                    if raw_dist > 8.0:
                        continue

                    r_elem = res_elements[j]
                    r_vdw = VDW_RADII.get(r_elem, 1.7)
                    d = raw_dist - (l_vdw + r_vdw)

                    # 计算各 Vina 评分项
                    e_gauss1 = -0.0356 * _vina_gauss(d, 0, 0.5)
                    e_gauss2 = -0.00516 * _vina_gauss(d, 3, 2)
                    e_repulsion = 0.840 * _vina_repulsion(d)

                    # 根据原子极性分类
                    l_polar = l_elem in POLAR_ELEMENTS
                    r_polar = r_elem in POLAR_ELEMENTS

                    if l_polar and r_polar:
                        # 极性: 氢键
                        e_hbond = -0.587 * _vina_hbond(d)
                        polar_energy += e_gauss1 + e_gauss2 + e_repulsion + e_hbond
                    else:
                        # 非极性: 疏水
                        e_hydro = -0.0351 * _vina_hydrophobic(d)
                        nonpolar_energy += e_gauss1 + e_gauss2 + e_repulsion + e_hydro

                    if raw_dist < 4.5:
                        n_contacts += 1

            total_e = polar_energy + nonpolar_energy
            if abs(total_e) > 0.01:
                residue_energies.append({
                    "residue": res_id,
                    "total": round(total_e, 3),
                    "polar": round(polar_energy, 3),
                    "nonpolar": round(nonpolar_energy, 3),
                    "n_contacts": n_contacts,
                })
                total_raw += total_e

        # 4. 归一化到 Vina 总亲和力
        if abs(total_raw) > 0.01 and abs(total_affinity) > 0.01:
            scale = total_affinity / total_raw
            for entry in residue_energies:
                entry["total"] = round(entry["total"] * scale, 2)
                entry["polar"] = round(entry["polar"] * scale, 2)
                entry["nonpolar"] = round(entry["nonpolar"] * scale, 2)
                entry["percentage"] = round(abs(entry["total"]) / abs(total_affinity) * 100, 1)
        else:
            for entry in residue_energies:
                entry["percentage"] = 0.0

        # 按贡献排序（贡献最大 = 最负的在前）
        residue_energies.sort(key=lambda x: x["total"])

        # Top-5
        top5 = [
            f"{e['residue']} ({e['total']:+.2f} kcal/mol, {e['percentage']:.0f}%)"
            for e in residue_energies[:5]
        ]

        result.update({
            "available": True,
            "residues": residue_energies,
            "n_contributing": len(residue_energies),
            "top_contributors": top5,
            # N-7 修复：明确标记数据的科学局限性，防止用户误将 Vina 近似值当作 MM-GBSA 精度引用
            "approximation_warning": (
                "⚠️ 近似计算：本数据基于 Vina 评分函数逐残基拆分，"
                "精度与 Vina 打分函数本身（±1.5 kcal/mol）一致，"
                "不等同于 MM-PBSA/GBSA 能量分解，不应作为精确能量贡献引用。"
            ),
            "method_note": "Vina Scoring Function Residue Approximation (non-MM-PBSA)",
        })

        logger.info(
            f"[EnergyDecomp] {len(residue_energies)} 残基, "
            f"Top-1: {top5[0] if top5 else 'N/A'}"
        )

    except Exception as e:
        logger.warning(f"[EnergyDecomp] 分解失败: {e}")
        result["message"] = str(e)

    return result


def _parse_receptor_atoms(pdb_path: str) -> Dict[str, Dict]:
    """解析受体 PDB 为残基-原子结构"""
    residues: Dict[str, Dict] = {}
    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                atom_name = line[12:16].strip()
                res_name = line[17:20].strip()
                chain = line[21].strip()
                res_seq = line[22:26].strip()

                # 跳过氢原子
                if atom_name.startswith("H"):
                    continue

                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue

                # 推断元素
                element = atom_name[0] if atom_name[0].isalpha() else atom_name[1]

                res_id = f"{chain}_{res_name}_{res_seq}" if chain else f"{res_name}_{res_seq}"
                if res_id not in residues:
                    residues[res_id] = {"coords": [], "elements": []}
                residues[res_id]["coords"].append([x, y, z])
                residues[res_id]["elements"].append(element)
    except Exception as e:
        logger.error(f"解析受体 PDB 失败: {e}")
    return residues
