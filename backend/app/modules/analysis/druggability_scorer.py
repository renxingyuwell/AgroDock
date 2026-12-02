# -*- coding: utf-8 -*-
"""
B1: 口袋可成药性评分 (Druggability Scorer)

基于对接口袋的残基组成、体积和理化性质评估可成药性。

依赖: RDKit (解析 PDB), 纯 Python 几何计算
"""

import logging
import math
from typing import Dict, Any, Optional, List, Tuple

logger = logging.getLogger("agrodock.analysis.druggability")

# ==================== 残基理化属性分类 ====================

# 疏水残基
HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
# 极性不带电残基
POLAR_RESIDUES = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "HIS"}
# 带电残基
CHARGED_RESIDUES = {"ASP", "GLU", "LYS", "ARG"}
# 芳香残基
AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
# 甘氨酸（特殊）
GLYCINE = {"GLY"}

# 常见可成药靶标家族关键词
DRUGGABLE_FAMILIES = {
    "kinase": {"score_bonus": 15, "note": "激酶家族，已验证的高可成药靶标"},
    "protease": {"score_bonus": 12, "note": "蛋白酶家族，多个上市药物"},
    "gpcr": {"score_bonus": 15, "note": "GPCR，最大的药物靶标家族"},
    "nuclear_receptor": {"score_bonus": 10, "note": "核受体，经典小分子靶标"},
    "phosphatase": {"score_bonus": 8, "note": "磷酸酶，可成药但有选择性挑战"},
    "dehydrogenase": {"score_bonus": 10, "note": "脱氢酶，NAD/NADP 结合位点可利用"},
    "transferase": {"score_bonus": 8, "note": "转移酶，底物结合口袋通常可成药"},
}


def assess_druggability(
    pocket_residues: Optional[List[Dict]] = None,
    interaction_summary: Optional[Dict] = None,
    box_size: Optional[Tuple[float, float, float]] = None,
    receptor_name: str = "",
) -> Dict[str, Any]:
    """
    B1: 评估口袋可成药性
    
    基于以下指标:
    1. 口袋体积 (Grid Box 近似)
    2. 疏水/极性残基比
    3. 相互作用多样性 (氢键 + 疏水 + 芳香)
    4. 封闭度 (极性暴露面积占比)
    5. 靶标家族先验知识
    
    Args:
        pocket_residues: 口袋残基列表 (来自 PLIP)
        interaction_summary: PLIP 相互作用摘要
        box_size: Grid Box 尺寸 (sx, sy, sz) Å
        receptor_name: 受体名称 (用于家族匹配)
        
    Returns:
        包含 druggability_score + 分级 + 建议的字典
    """
    scores = {}
    details = {}
    
    # 1. 口袋体积评估 (改进: 双重估算)
    volume_score = 50.0  # 默认
    estimated_volume = None
    
    # 方法 A: Grid Box 体积折算 (Box 体积 × 球形填充因子 ≈ 0.4)
    box_volume_est = None
    if box_size:
        sx, sy, sz = box_size
        raw_box_vol = sx * sy * sz  # Å³
        # 球形填充因子(~0.4) 更真实; 扁平盒子额外惩罚
        aspect_ratio = max(sx, sy, sz) / max(min(sx, sy, sz), 1)
        fill_factor = 0.4 if aspect_ratio < 2.0 else 0.3  # 扁平盒子口袋更非规则
        box_volume_est = raw_box_vol * fill_factor
    
    # 方法 B: 残基数量估算 (每个与配体接触的残基 ≈ 120 ų 口袋空间)
    residue_volume_est = None
    if pocket_residues:
        n_unique = len(set(r.get("residue", r.get("resname", str(i))) for i, r in enumerate(pocket_residues)))
        residue_volume_est = n_unique * 120  # 文献: ~100-150 Å³/残基
    
    # 加权合并
    if box_volume_est and residue_volume_est:
        estimated_volume = box_volume_est * 0.4 + residue_volume_est * 0.6  # 残基估算更可靠
    elif residue_volume_est:
        estimated_volume = residue_volume_est
    elif box_volume_est:
        estimated_volume = box_volume_est
    
    if estimated_volume is not None:
        # 理想口袋体积: 300-1500 Å³
        if 300 <= estimated_volume <= 1500:
            volume_score = 80.0 + min(20.0, (estimated_volume - 300) / 60)
        elif estimated_volume < 300:
            volume_score = max(20.0, estimated_volume / 300 * 60)
        else:
            volume_score = max(40.0, 100 - (estimated_volume - 1500) / 100)
        
        details["volume"] = {
            "value": round(estimated_volume, 0),
            "unit": "ų",
            "method": "残基+Box 双重估算" if (box_volume_est and residue_volume_est) else ("残基估算" if residue_volume_est else "Box 折算"),
            "assessment": "适中" if 300 <= estimated_volume <= 1500 else ("偏小" if estimated_volume < 300 else "偏大/偏浅"),
        }
    scores["volume"] = volume_score
    
    # 2. 残基组成分析
    composition_score = 50.0
    if pocket_residues:
        residue_types = [r.get("resname", r.get("type", ""))[:3].upper() for r in pocket_residues]
        n_total = len(residue_types) or 1
        n_hydrophobic = sum(1 for r in residue_types if r in HYDROPHOBIC_RESIDUES)
        n_polar = sum(1 for r in residue_types if r in POLAR_RESIDUES)
        n_charged = sum(1 for r in residue_types if r in CHARGED_RESIDUES)
        n_aromatic = sum(1 for r in residue_types if r in AROMATIC_RESIDUES)
        
        hydrophobic_ratio = n_hydrophobic / n_total
        polar_ratio = (n_polar + n_charged) / n_total
        
        # 可成药口袋通常: 50-70% 疏水 + 30-50% 极性
        if 0.4 <= hydrophobic_ratio <= 0.75:
            composition_score = 85.0
        elif hydrophobic_ratio > 0.75:
            composition_score = 60.0  # 太疏水，选择性困难
        else:
            composition_score = 55.0  # 太极性，配体设计困难
        
        # 芳香残基加分（π 堆积机会）
        if n_aromatic >= 2:
            composition_score = min(100, composition_score + 10)
        
        details["composition"] = {
            "total_residues": n_total,
            "hydrophobic": n_hydrophobic,
            "polar": n_polar,
            "charged": n_charged,
            "aromatic": n_aromatic,
            "hydrophobic_ratio": round(hydrophobic_ratio, 2),
            "polar_ratio": round(polar_ratio, 2),
        }
    scores["composition"] = composition_score
    
    # 3. 相互作用多样性
    diversity_score = 40.0
    if interaction_summary:
        data = interaction_summary
        if 'plip' in data and isinstance(data['plip'], dict):
            plip = data['plip']
        else:
            plip = data
        
        interaction_types_found = 0
        for key in ['num_hbonds', 'num_hydrophobic', 'num_pi_pi', 'num_salt_bridges',
                     'num_halogen_bonds', 'num_metal_complexes', 'num_water_bridges']:
            val = plip.get(key, 0)
            if isinstance(val, (int, float)) and val > 0:
                interaction_types_found += 1
        
        # 多样化相互作用 → 更易设计高亲和力配体
        diversity_score = min(100.0, 40 + interaction_types_found * 12)
        
        details["interaction_diversity"] = {
            "types_found": interaction_types_found,
            "assessment": "高" if interaction_types_found >= 4 else ("中" if interaction_types_found >= 2 else "低"),
        }
    scores["diversity"] = diversity_score
    
    # 4. 靶标家族先验知识
    family_score = 50.0
    family_matched = None
    receptor_lower = receptor_name.lower()
    for family, info in DRUGGABLE_FAMILIES.items():
        if family in receptor_lower:
            family_score = 50.0 + info["score_bonus"]
            family_matched = {"family": family, "note": info["note"]}
            break
    scores["family"] = family_score
    if family_matched:
        details["target_family"] = family_matched
    
    # 5. 综合评分 (加权)
    weights = {"volume": 0.25, "composition": 0.30, "diversity": 0.30, "family": 0.15}
    total_score = sum(scores[k] * weights[k] for k in weights)
    total_score = round(min(100, max(0, total_score)), 1)
    
    # 分级
    if total_score >= 75:
        level = "druggable"
        level_cn = "高可成药性"
        color = "#10B981"
        suggestion = "口袋特征有利于小分子药物设计，建议进行系统的先导化合物优化"
    elif total_score >= 50:
        level = "moderate"
        level_cn = "中等可成药性"
        color = "#F59E0B"
        suggestion = "口袋具有一定成药潜力，可能需要特殊设计策略（如共价抑制剂、PPI 抑制剂）"
    else:
        level = "challenging"
        level_cn = "成药性有挑战"
        color = "#EF4444"
        suggestion = "口袋特征不利于传统小分子设计，建议考虑大环、肽类或降解剂策略"
    
    return {
        "druggability_score": total_score,
        "level": level,
        "level_cn": level_cn,
        "color": color,
        "suggestion": suggestion,
        "sub_scores": {k: round(v, 1) for k, v in scores.items()},
        "details": details,
    }
