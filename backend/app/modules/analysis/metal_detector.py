# -*- coding: utf-8 -*-
"""
金属离子检测与科学性评估

检测受体 PDB 中的金属离子和辅因子，评估其对对接精度的影响，
并在对接前/后生成可追踪的科学性警告。

Vina/SMINA 的已知限制:
  - 无金属配位参数化 → Zn²⁺/Mg²⁺ 等金属活性位点打分不准确
  - 无共价键处理 → 金属配位键被忽略
  - 无极化效应 → 金属对周围电荷的极化未建模

该模块检测这些风险并生成可追踪的警告，让用户知道结果的局限性。
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ==================== 金属离子知识库 ====================

# 常见金属离子及其在蛋白结构中的角色
METAL_ION_DATABASE: Dict[str, Dict[str, Any]] = {
    # 催化金属 — 直接参与活性位点催化
    "ZN": {"name": "锌", "symbol": "Zn²⁺", "category": "catalytic",
            "risk": "high", "common_targets": ["金属蛋白酶", "碳酸酐酶", "HDAC"],
            "warning": "Zn²⁺ 直接参与催化机制。Vina 无法正确建模金属配位键，"
                       "亲和力预测可能偏差 2-4 kcal/mol。建议考虑使用 GoldScore/ChemPLP 或 MM-GBSA 精化。"},
    "MG": {"name": "镁", "symbol": "Mg²⁺", "category": "catalytic",
            "risk": "high", "common_targets": ["激酶", "DNA/RNA 聚合酶"],
            "warning": "Mg²⁺ 参与磷酸基转移催化。激酶活性位点中的 Mg²⁺ 对配体结合至关重要。"},
    "MN": {"name": "锰", "symbol": "Mn²⁺", "category": "catalytic",
            "risk": "high", "common_targets": ["超氧化物歧化酶", "整合酶"],
            "warning": "Mn²⁺ 参与氧化还原催化反应。"},
    "FE": {"name": "铁", "symbol": "Fe²⁺/Fe³⁺", "category": "catalytic",
            "risk": "high", "common_targets": ["细胞色素 P450", "血红蛋白"],
            "warning": "铁中心（通常在血红素中）参与氧化还原和氧结合。"},
    "CU": {"name": "铜", "symbol": "Cu⁺/Cu²⁺", "category": "catalytic",
            "risk": "moderate", "common_targets": ["漆酶", "铜蓝蛋白"],
            "warning": "铜参与电子转移。"},
    "CO": {"name": "钴", "symbol": "Co²⁺", "category": "catalytic",
            "risk": "moderate", "common_targets": ["维生素 B12 依赖酶"],
            "warning": "钴在辅酶 B12 中心参与催化。"},
    "NI": {"name": "镍", "symbol": "Ni²⁺", "category": "catalytic",
            "risk": "moderate", "common_targets": ["脲酶"],
            "warning": "镍参与尿素水解催化。"},
    
    # 结构金属 — 维持蛋白折叠但不在活性位点
    "CA": {"name": "钙", "symbol": "Ca²⁺", "category": "structural",
            "risk": "low", "common_targets": ["钙调蛋白", "凝血因子"],
            "warning": "Ca²⁺ 通常为结构稳定作用。如果远离活性位点，对对接精度影响较小。"},
    "NA": {"name": "钠", "symbol": "Na⁺", "category": "structural",
            "risk": "low", "common_targets": [],
            "warning": "Na⁺ 通常为结晶条件残留，对对接精度影响极小。"},
    "K":  {"name": "钾", "symbol": "K⁺", "category": "structural",
            "risk": "low", "common_targets": [],
            "warning": "K⁺ 通常为结晶条件残留。"},
}

# 非标准残基中的金属辅因子 (HETATM)
METAL_COFACTORS: Dict[str, Dict[str, Any]] = {
    "HEM": {"name": "血红素", "contains_metal": "FE", "risk": "high",
             "warning": "血红素铁中心参与氧化还原催化，Vina 无法正确建模。"},
    "FAD": {"name": "FAD", "contains_metal": None, "risk": "low",
             "warning": "黄素辅酶，无金属但可能影响活性位点电子密度。"},
    "NAD": {"name": "NAD", "contains_metal": None, "risk": "low",
             "warning": "烟酰胺辅酶，无金属。"},
    "SF4": {"name": "铁硫簇", "contains_metal": "FE", "risk": "high",
             "warning": "铁硫簇参与电子转移，Vina 无法建模。"},
}


@dataclass
class MetalIonInfo:
    """检测到的金属离子信息"""
    element: str          # 元素符号 (ZN, MG, etc.)
    resname: str          # PDB 残基名
    chain: str            # 链 ID
    resid: int            # 残基编号
    x: float              # 坐标
    y: float
    z: float
    category: str = ""    # catalytic / structural
    risk: str = ""        # high / moderate / low
    distance_to_center: Optional[float] = None  # 到 Grid Box 中心的距离
    in_binding_site: bool = False  # 是否在结合位点内


@dataclass 
class MetalAnalysisReport:
    """金属离子分析报告"""
    has_metals: bool = False
    total_metals: int = 0
    catalytic_metals: int = 0
    structural_metals: int = 0
    binding_site_metals: int = 0
    risk_level: str = "none"  # none / low / moderate / high
    metals: List[MetalIonInfo] = field(default_factory=list)
    cofactors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


def detect_metals_in_pdb(pdb_path: str) -> List[MetalIonInfo]:
    """
    从 PDB 文件中检测金属离子
    
    扫描 HETATM 记录中的金属原子。
    """
    metals = []
    known_elements = set(METAL_ION_DATABASE.keys())
    
    try:
        with open(pdb_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.startswith('HETATM'):
                    continue
                
                resname = line[17:20].strip().upper()
                chain = line[21].strip() or 'A'
                
                try:
                    resid = int(line[22:26].strip())
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                except (ValueError, IndexError):
                    continue
                
                # 检查元素列 (列 76-78)
                element = ""
                if len(line) >= 78:
                    element = line[76:78].strip().upper()
                
                # 回退: 尝试从残基名推断
                if not element:
                    element = resname.strip()
                
                # 是否为已知金属
                if element in known_elements:
                    db_info = METAL_ION_DATABASE[element]
                    metals.append(MetalIonInfo(
                        element=element,
                        resname=resname,
                        chain=chain,
                        resid=resid,
                        x=x, y=y, z=z,
                        category=db_info["category"],
                        risk=db_info["risk"],
                    ))
    except Exception as e:
        logger.warning(f"金属离子检测失败: {e}")
    
    return metals


def detect_cofactors_in_pdb(pdb_path: str) -> List[str]:
    """检测 PDB 中的辅因子"""
    found_cofactors = set()
    known_cofactors = set(METAL_COFACTORS.keys())
    
    try:
        with open(pdb_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.startswith('HETATM'):
                    continue
                resname = line[17:20].strip().upper()
                if resname in known_cofactors:
                    found_cofactors.add(resname)
    except Exception as e:
        logger.warning(f"辅因子检测失败: {e}")
    
    return sorted(found_cofactors)


def analyze_metals(
    pdb_path: str,
    box_center: Optional[Tuple[float, float, float]] = None,
    box_size: Optional[Tuple[float, float, float]] = None,
) -> MetalAnalysisReport:
    """
    完整的金属离子分析
    
    Args:
        pdb_path: 受体 PDB 文件路径
        box_center: Grid Box 中心坐标 (x, y, z)
        box_size: Grid Box 尺寸 (sx, sy, sz)
    
    Returns:
        MetalAnalysisReport 分析报告
    """
    import math
    
    report = MetalAnalysisReport()
    
    # 检测金属
    metals = detect_metals_in_pdb(pdb_path)
    cofactors = detect_cofactors_in_pdb(pdb_path)
    
    if not metals and not cofactors:
        report.risk_level = "none"
        return report
    
    report.has_metals = len(metals) > 0
    report.total_metals = len(metals)
    report.cofactors = cofactors
    
    # 分类统计
    for metal in metals:
        if metal.category == "catalytic":
            report.catalytic_metals += 1
        else:
            report.structural_metals += 1
        
        # 计算到 Grid Box 中心的距离
        if box_center:
            dx = metal.x - box_center[0]
            dy = metal.y - box_center[1]
            dz = metal.z - box_center[2]
            dist = math.sqrt(dx**2 + dy**2 + dz**2)
            metal.distance_to_center = round(dist, 2)
            
            # 判断是否在结合位点内 (Box 半径 + 5Å 缓冲)
            if box_size:
                half_diag = math.sqrt(
                    (box_size[0]/2)**2 + (box_size[1]/2)**2 + (box_size[2]/2)**2
                )
                metal.in_binding_site = dist <= half_diag + 5.0
            else:
                metal.in_binding_site = dist <= 15.0  # 默认 15Å 阈值
            
            if metal.in_binding_site:
                report.binding_site_metals += 1
    
    report.metals = metals
    
    # === 风险评估 ===
    # 如果催化金属在结合位点内 → 高风险
    binding_catalytic = [m for m in metals if m.in_binding_site and m.category == "catalytic"]
    binding_structural = [m for m in metals if m.in_binding_site and m.category == "structural"]
    
    if binding_catalytic:
        report.risk_level = "high"
    elif binding_structural or report.catalytic_metals > 0:
        report.risk_level = "moderate"
    elif metals:
        report.risk_level = "low"
    else:
        report.risk_level = "none"
    
    # === 生成警告 ===
    for metal in binding_catalytic:
        db_info = METAL_ION_DATABASE.get(metal.element, {})
        warning = db_info.get("warning", f"检测到 {metal.element} 离子在结合位点内")
        report.warnings.append(
            f"⚠ {db_info.get('symbol', metal.element)} 位于结合位点 "
            f"(距中心 {metal.distance_to_center:.1f}Å, 链 {metal.chain}): {warning}"
        )
    
    for cof in cofactors:
        cof_info = METAL_COFACTORS[cof]
        if cof_info.get("risk") == "high":
            report.warnings.append(
                f"⚠ 检测到 {cof_info['name']} 辅因子: {cof_info['warning']}"
            )
    
    # === 生成建议 ===
    if report.risk_level == "high":
        report.recommendations.append(
            "建议使用支持金属配位的打分函数（如 GoldScore/ChemPLP）进行交叉验证"
        )
        report.recommendations.append(
            "当前 Vina/Vinardo 结果仅供参考，亲和力绝对值可能偏差 2-4 kcal/mol"
        )
        report.recommendations.append(
            "如果配体设计为螯合金属，建议使用 MM-GBSA 或共价对接工具进行精化"
        )
    elif report.risk_level == "moderate":
        report.recommendations.append(
            "检测到金属离子但距结合位点较远。如果配体不直接与金属配位，结果仍可参考"
        )
    
    logger.info(
        f"[MetalDetector] 金属分析完成: {report.total_metals} 个金属, "
        f"{report.binding_site_metals} 个在结合位点, "
        f"风险={report.risk_level}"
    )
    
    return report


def report_to_dict(report: MetalAnalysisReport) -> Dict[str, Any]:
    """将报告转为可序列化的字典"""
    return {
        "has_metals": report.has_metals,
        "total_metals": report.total_metals,
        "catalytic_metals": report.catalytic_metals,
        "structural_metals": report.structural_metals,
        "binding_site_metals": report.binding_site_metals,
        "risk_level": report.risk_level,
        "metals": [
            {
                "element": m.element,
                "symbol": METAL_ION_DATABASE.get(m.element, {}).get("symbol", m.element),
                "category": m.category,
                "risk": m.risk,
                "chain": m.chain,
                "resid": m.resid,
                "distance_to_center": m.distance_to_center,
                "in_binding_site": m.in_binding_site,
            }
            for m in report.metals
        ],
        "cofactors": report.cofactors,
        "warnings": report.warnings,
        "recommendations": report.recommendations,
    }
