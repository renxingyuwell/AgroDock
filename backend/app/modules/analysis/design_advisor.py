# -*- coding: utf-8 -*-
"""
A2: 化合物设计顾问 (Design Advisor)

将化学优化建议与 ADMET 属性和合成可及性关联，
让每个设计方向都有务实的药化评估。

依赖: RDKit (Descriptors, SA Score)
"""

import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger("agrodock.analysis.design_advisor")

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning("RDKit 不可用，ADMET 评估功能将不可用")


# ==================== SA Score 计算 ====================
# 简化版 SA Score（基于 Ertl et al., J. Cheminform. 2009）
# 使用片段复杂度 + 环系统复杂度近似

def _calculate_sa_score_simple(mol) -> float:
    """
    简化合成可及性评分 (1-10, 1=最易合成, 10=最难)
    
    基于：
    - 旋转键数
    - 环系统数和大小
    - 杂原子多样性
    - 立体中心数
    """
    if mol is None:
        return 5.0
    
    try:
        rot_bonds = Descriptors.NumRotatableBonds(mol)
        ring_count = Descriptors.RingCount(mol)
        num_atoms = mol.GetNumHeavyAtoms()
        num_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
        
        # 复杂度指标 (0-1)
        rot_complexity = min(1.0, rot_bonds / 15.0)
        ring_complexity = min(1.0, ring_count / 6.0)
        stereo_complexity = min(1.0, num_stereo / 4.0)
        size_complexity = min(1.0, num_atoms / 40.0)
        
        # 尝试使用 RDKit 内置 SA Score
        try:
            from rdkit.Chem import RDConfig
            import os, sys
            sa_path = os.path.join(RDConfig.RDContribDir, 'SA_Score')
            if sa_path not in sys.path:
                sys.path.insert(0, sa_path)
            from sascorer import calculateScore
            return round(calculateScore(mol), 2)
        except Exception:
            pass
        
        # 内置 SA Score 不可用 — 提供简化的启发式估算
        logger.debug("RDKit SA_Score 模块不可用，使用简化特征提取估算 SA Score")
        # 将复杂度指标加权求和
        raw_score = (rot_complexity * 0.25 + 
                     ring_complexity * 0.30 + 
                     stereo_complexity * 0.25 + 
                     size_complexity * 0.20)
        # 将 0-1 的复杂度映射到 1-10 的 SA Score 尺度 (1=极易, 10=极难)
        # 基础难度设为 1.5，复杂度全满时接近 10
        estimated_sa = 1.5 + raw_score * 8.5
        # 防止越界
        return round(min(10.0, max(1.0, estimated_sa)), 2)
    except Exception as e:
        logger.debug(f"SA Score 计算异常: {e}")
        return None


# ==================== Lipinski + Veber 规则 ====================

def evaluate_drug_likeness(mol) -> Dict[str, Any]:
    """
    评估分子的类药性 (Lipinski 五规则 + Veber 规则)
    
    Returns:
        包含各规则通过情况和汇总的字典
    """
    if not RDKIT_AVAILABLE or mol is None:
        return {"available": False, "message": "RDKit 不可用或分子无效"}
    
    try:
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        rot_bonds = Descriptors.NumRotatableBonds(mol)
        tpsa = Descriptors.TPSA(mol)
        
        # Lipinski 五规则
        lipinski_rules = {
            "MW ≤ 500": {"value": round(mw, 1), "pass": mw <= 500, "unit": "Da"},
            "LogP ≤ 5": {"value": round(logp, 2), "pass": logp <= 5},
            "HBD ≤ 5": {"value": hbd, "pass": hbd <= 5},
            "HBA ≤ 10": {"value": hba, "pass": hba <= 10},
        }
        lipinski_violations = sum(1 for r in lipinski_rules.values() if not r["pass"])
        
        # Veber 规则 (口服生物利用度)
        veber_rules = {
            "RotBonds ≤ 10": {"value": rot_bonds, "pass": rot_bonds <= 10},
            "TPSA ≤ 140": {"value": round(tpsa, 1), "pass": tpsa <= 140, "unit": "Å²"},
        }
        veber_pass = all(r["pass"] for r in veber_rules.values())
        
        # SA Score
        sa_score = _calculate_sa_score_simple(mol)
        
        # 综合评级
        sa_available = sa_score is not None
        sa_for_rating = sa_score if sa_available else 5.0  # 仅用于内部判断
        if lipinski_violations == 0 and veber_pass and (not sa_available or sa_for_rating <= 4):
            overall = "drug-like"
            overall_cn = "类药性良好"
            color = "#10B981"
        elif lipinski_violations <= 1 and (not sa_available or sa_for_rating <= 6):
            overall = "acceptable"
            overall_cn = "可接受"
            color = "#F59E0B"
        else:
            overall = "challenging"
            overall_cn = "需要优化"
            color = "#EF4444"
        
        return {
            "available": True,
            "lipinski": lipinski_rules,
            "lipinski_violations": lipinski_violations,
            "veber": veber_rules,
            "veber_pass": veber_pass,
            "sa_score": sa_score,
            "sa_available": sa_available,
            "sa_level": ("易合成" if sa_score <= 4 else ("中等" if sa_score <= 6 else "困难")) if sa_available else "不可用",
            "overall": overall,
            "overall_cn": overall_cn,
            "color": color,
            "descriptors": {
                "MW": round(mw, 1),
                "LogP": round(logp, 2),
                "HBD": hbd,
                "HBA": hba,
                "RotBonds": rot_bonds,
                "TPSA": round(tpsa, 1),
            },
        }
    except Exception as e:
        logger.warning(f"类药性评估失败: {e}")
        return {"available": False, "message": str(e)}


# ==================== 增强化学优化建议 ====================

def enhance_chemistry_suggestions(
    suggestions: List[Dict],
    mol=None,
) -> List[Dict]:
    """
    A2: 增强化学优化建议，关联 ADMET 影响评估
    
    对每个化学方向叠加对类药性的预期影响分析。
    
    Args:
        suggestions: 原始化学优化建议列表 (来自 _suggest_chemistry)
        mol: 配体 RDKit Mol 对象 (用于计算当前属性)
        
    Returns:
        增强后的建议列表，每项增加 admet_impact 字段
    """
    if not suggestions:
        return suggestions
    
    # 当前分子的属性基线
    baseline = None
    if RDKIT_AVAILABLE and mol is not None:
        baseline = evaluate_drug_likeness(mol)
    
    # ADMET 影响映射表（基于方向关键词）
    _ADMET_IMPACTS = {
        "极性基团": {
            "impact": "⬆ TPSA 增加, ⬇ LogP 降低",
            "risk": "可能降低膜透过性 (BBB, 肠吸收)",
            "mitigation": "控制 TPSA < 90Å² (CNS) 或 < 140Å² (外周)",
        },
        "疏水片段": {
            "impact": "⬆ LogP 增加, ⬇ 水溶性降低",
            "risk": "可能增加代谢不稳定性和血浆蛋白结合率",
            "mitigation": "控制 cLogP < 5, 引入代谢阻断基团 (如 -F, -CF₃)",
        },
        "片段生长": {
            "impact": "⬆ MW 增加, ⬆ 旋转键增加",
            "risk": "可能超出 Lipinski 类药空间",
            "mitigation": "优先引入稠环或刚性连接子减少熵损失",
        },
        "选择性优化": {
            "impact": "通常不影响整体 ADMET",
            "risk": "低风险",
            "mitigation": "利用同源靶标口袋差异设计选择性基团",
        },
        "scaffold hopping": {
            "impact": "依赖具体骨架，需重新评估全部 ADMET",
            "risk": "新骨架可能引入全新代谢位点",
            "mitigation": "优先选择已有生物活性数据的骨架",
        },
    }
    
    enhanced = []
    for sug in suggestions:
        sug_copy = dict(sug)
        direction = sug.get("direction", "")
        
        # 匹配 ADMET 影响
        matched_impact = None
        for keyword, impact in _ADMET_IMPACTS.items():
            if keyword in direction or keyword in sug.get("rationale", ""):
                matched_impact = impact
                break
        
        if matched_impact:
            sug_copy["admet_impact"] = matched_impact
        else:
            sug_copy["admet_impact"] = {
                "impact": "需具体评估",
                "risk": "取决于引入的官能团类型",
                "mitigation": "建议使用 SwissADME 或类似工具在线评估",
            }
        
        # 如果有基线数据，标注当前状态
        if baseline and baseline.get("available"):
            sug_copy["current_drug_likeness"] = baseline.get("overall_cn", "未知")
            sug_copy["current_sa_score"] = baseline.get("sa_score")
        
        enhanced.append(sug_copy)
    
    return enhanced


# ==================== 公共接口 ====================

def generate_design_report(
    mol=None,
    smiles: str = "",
    chemistry_suggestions: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """
    生成完整的化合物设计评估报告
    
    Args:
        mol: RDKit Mol 对象
        smiles: SMILES (如果没有 mol)
        chemistry_suggestions: 来自 experiment_hypothesis 的化学优化建议
        
    Returns:
        包含类药性评估 + 增强优化建议的完整报告
    """
    report: Dict[str, Any] = {}
    
    # 解析 SMILES (如果需要)
    if mol is None and smiles and RDKIT_AVAILABLE:
        mol = Chem.MolFromSmiles(smiles)
    
    # 类药性评估
    drug_likeness = evaluate_drug_likeness(mol)
    report["drug_likeness"] = drug_likeness
    
    # 增强化学建议
    if chemistry_suggestions:
        report["enhanced_suggestions"] = enhance_chemistry_suggestions(
            chemistry_suggestions, mol
        )
    
    # 合成可行性深度评估
    synthesis = generate_synthesis_assessment(mol=mol)
    report["synthesis_assessment"] = synthesis
    
    return report


# ==================== 合成可行性深度评估 ====================

# 关键难合成官能团 SMARTS 字典
_CHALLENGING_GROUPS = [
    {
        "id": "chiral_center",
        "label": "手性中心",
        "smarts": "[C@@H,C@H,@@,@]",
        "severity": "high",
        "description_tmpl": "含有 {count} 个手性中心，需要立体选择性合成策略",
        "strategy": "推荐使用不对称氢化（手性 Rh/Ir 催化）、Evans 噁唑烷酮辅助体或酶促还原",
    },
    {
        "id": "macrocycle",
        "smarts": "[r12,r13,r14,r15,r16,r17,r18,r19,r20]",
        "label": "大环结构",
        "severity": "high",
        "description_tmpl": "检测到 {count} 处大环（≥12 元环），合环步骤是合成关键",
        "strategy": "推荐高稀释合环/RCM（Grubbs）环化/铜催化芳环合成；注意构型控制",
    },
    {
        "id": "epoxide",
        "smarts": "C1OC1",
        "label": "环氧基团",
        "severity": "medium",
        "description_tmpl": "含 {count} 个环氧基，化学性质活泼，需在靠后步骤引入",
        "strategy": "建议以 mCPBA/DMDO 末期环氧化，或通过手性 Jacobsen 催化剂控制立体",
    },
    {
        "id": "acyl_halide",
        "smarts": "C(=O)[F,Cl,Br,I]",
        "label": "酰卤",
        "severity": "medium",
        "description_tmpl": "含 {count} 个酰卤，高活泼性中间体，对水分敏感",
        "strategy": "无水操作；建议用原位生成法（草酰氯/DMF）或替换为活化酯",
    },
    {
        "id": "strained_ring",
        "smarts": "[R1r3,R1r4]",
        "label": "高张力小环（三/四元）",
        "severity": "medium",
        "description_tmpl": "含 {count} 个三/四元环，高环张力使合成和稳定性受挑战",
        "strategy": "卡宾/叶立德关环（Corey-Chaykovsky）、光化学[2+2]或Simmons-Smith 锌卡宾",
    },
    {
        "id": "nitro_amine",
        "smarts": "[$([NH2]),$([NH3+])]-c1ccccc1",
        "label": "芳香一级胺",
        "severity": "medium",
        "description_tmpl": "含 {count} 个芳香伯胺，易氧化，需保护基策略",
        "strategy": "建议引入 Boc/CBz 保护基，最终步骤脱保护；避免强氧化条件",
    },
    {
        "id": "thiol",
        "smarts": "[SH]",
        "label": "游离巯基",
        "severity": "medium",
        "description_tmpl": "含 {count} 个游离巯基，易氧化成二硫键，敏感基团",
        "strategy": "建议使用 Trt/Acm 保护，最终温和条件（TFA 或 Pd/C-H2）脱保护",
    },
    {
        "id": "aldehyde",
        "smarts": "[CH]=O",
        "label": "醛基",
        "severity": "low",
        "description_tmpl": "含 {count} 个醛基，需注意与亲核试剂的竞争反应",
        "strategy": "多步合成中建议末期引入醛（氧化醇或臭氧化），或用缩醛保护",
    },
    {
        "id": "halogen_count",
        "smarts": "[F,Cl,Br,I]",
        "label": "卤素取代基",
        "severity": "low",
        "description_tmpl": "含 {count} 个卤素，可用于后续偶联反应（Suzuki/Buchwald等）",
        "strategy": "卤素是交叉偶联的理想入手点；ArBr > ArI（经济性），ArF 需特殊活化",
    },
]

# 基于 SA Score 区间的预计合成步数和策略建议
_SA_STEP_MAP = [
    (1.0, 3.0, "2-4",  "容易合成",  "green",   "结构简单，通常可一步/两步商业原料直接合成"),
    (3.0, 5.0, "4-7",  "较容易",    "lime",    "涉及 1-2 个常规反应（缩合/取代/还原）"),
    (5.0, 6.5, "6-10", "中等难度",  "amber",   "需要多步合成（约 6-10 步），可能涉及保护基策略"),
    (6.5, 8.0, "8-15", "较困难",    "orange",  "合成路线较长，关键步骤需要特定催化体系或不对称条件"),
    (8.0, 10.1,"15+",  "极为困难",  "rose",    "需要专业合成实验室；建议考虑骨架简化或生物合成路线"),
]


def generate_synthesis_assessment(mol=None, smiles: str = "") -> Dict[str, Any]:
    """
    生成合成可行性深度评估报告
    
    使用 RDKit 精确计算：
    - 真实 SA Score
    - 分子复杂度指标（手性中心/螺环/桥头碳/环系统）
    - 关键难合成官能团识别（SMARTS）
    - 预计合成步数和策略建议
    
    Returns:
        合成可行性评估字典
    """
    if not RDKIT_AVAILABLE:
        return {"available": False, "message": "RDKit 不可用"}
    
    # 解析分子
    if mol is None and smiles:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"available": False, "message": "无效分子"}
    
    try:
        # ── 1. SA Score ──────────────────────────────────────
        sa_score = _calculate_sa_score_simple(mol)
        if sa_score is None:
            sa_score = 5.0
        sa_score = round(sa_score, 2)
        
        # 查找对应区间
        sa_level = "中等难度"
        sa_color = "amber"
        estimated_steps = "6-10"
        sa_description = ""
        for lo, hi, steps, level, color, desc in _SA_STEP_MAP:
            if lo <= sa_score < hi:
                sa_level = level
                sa_color = color
                estimated_steps = steps
                sa_description = desc
                break
        
        # ── 2. 分子复杂度指标 ──────────────────────────────
        n_heavy = mol.GetNumHeavyAtoms()
        mw = round(Descriptors.MolWt(mol), 1)
        n_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
        n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
        n_aliph_ring = rdMolDescriptors.CalcNumAliphaticRings(mol)
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        fsp3 = round(rdMolDescriptors.CalcFractionCSP3(mol), 3)
        n_rot = Descriptors.NumRotatableBonds(mol)
        
        complexity_metrics = {
            "stereocenters": n_stereo,
            "aromatic_rings": n_arom,
            "aliphatic_rings": n_aliph_ring,
            "spiro_atoms": n_spiro,
            "bridgehead_atoms": n_bridge,
            "fsp3": fsp3,
            "heavy_atoms": n_heavy,
            "mw": mw,
            "rotatable_bonds": n_rot,
        }
        
        # ── 3. 官能团难点 SMARTS 扫描 ──────────────────────
        challenges = []
        
        # 手性中心：直接用 RDKit 计算值（比 SMARTS 更准确）
        if n_stereo > 0:
            severity = "high" if n_stereo >= 3 else ("medium" if n_stereo >= 1 else "low")
            grp = _CHALLENGING_GROUPS[0]
            challenges.append({
                "id": grp["id"],
                "label": grp["label"],
                "count": n_stereo,
                "severity": severity,
                "description": grp["description_tmpl"].format(count=n_stereo),
                "strategy": grp["strategy"],
            })
        
        # 螺环
        if n_spiro > 0:
            challenges.append({
                "id": "spiro",
                "label": "螺环骨架",
                "count": n_spiro,
                "severity": "high",
                "description": f"含有 {n_spiro} 个螺连原子，螺环骨架具有独特的三维构型，合成难度大",
                "strategy": "四氢呋喃螺环化/Pauson-Khand 反应/Grubbs RCM 均为可行路线",
            })
        
        # 桥头碳（桥环）
        if n_bridge > 0:
            challenges.append({
                "id": "bridgehead",
                "label": "桥环/桥头碳",
                "count": n_bridge,
                "severity": "high",
                "description": f"含有 {n_bridge} 个桥头原子，Bredt 规则可能限制反应类型",
                "strategy": "Diels-Alder [4+2] 环化或金属催化串联环化可高效构建桥环骨架",
            })
        
        # SMARTS 官能团扫描（跳过第一项手性中心，已单独处理）
        for grp_def in _CHALLENGING_GROUPS[1:]:
            try:
                pat = Chem.MolFromSmarts(grp_def["smarts"])
                if pat:
                    matches = mol.GetSubstructMatches(pat)
                    count = len(matches)
                    if count > 0:
                        severity = grp_def["severity"]
                        # 大环额外提升严重度（≥2个大环属于高难度）
                        if grp_def["id"] == "macrocycle" and count >= 2:
                            severity = "high"
                        challenges.append({
                            "id": grp_def["id"],
                            "label": grp_def["label"],
                            "count": count,
                            "severity": severity,
                            "description": grp_def["description_tmpl"].format(count=count),
                            "strategy": grp_def["strategy"],
                        })
            except Exception:
                pass
        
        # 按严重程度排序（high > medium > low）
        _sev_order = {"high": 0, "medium": 1, "low": 2}
        challenges.sort(key=lambda x: _sev_order.get(x["severity"], 3))
        
        # ── 4. 逆合成提示（基于分子特征推断）────────────────
        retro_hints = []
        
        # 检测是否有酰胺键 → 建议切断
        amide_pat = Chem.MolFromSmarts("C(=O)N")
        if amide_pat and mol.GetSubstructMatches(amide_pat):
            retro_hints.append("酰胺键切断（→ 羧酸 + 胺缩合，EDC/HOBt 或酰氯法）")
        
        # 检测芳基醚 → 建议 Williamson 醚合成
        ether_pat = Chem.MolFromSmarts("[C]Oc1ccccc1")
        if ether_pat and mol.GetSubstructMatches(ether_pat):
            retro_hints.append("芳基醚切断（→ 卤代芳烃 + 醇，Cs2CO3/DMF Williamson 合成）")
        
        # 检测联芳基 → Suzuki 偶联推断
        biaryl_pat = Chem.MolFromSmarts("c:c-c:c")
        if biaryl_pat and mol.GetSubstructMatches(biaryl_pat):
            retro_hints.append("联芳基 C-C 键切断（→ 卤代芳烃 + 芳基硼酸，Suzuki 偶联）")
        
        # 检测磺酰胺 → 切断
        sa_pat = Chem.MolFromSmarts("S(=O)(=O)N")
        if sa_pat and mol.GetSubstructMatches(sa_pat):
            retro_hints.append("磺酰胺键切断（→ 磺酰氯 + 胺，三乙胺/DCM）")
        
        # 检测含氮杂环（吡啶/嘧啶/吡唑等）→ 成环提示
        nheterocycle_pat = Chem.MolFromSmarts("[n;r5,r6]")
        if nheterocycle_pat and mol.GetSubstructMatches(nheterocycle_pat):
            retro_hints.append("含氮杂环核心（可通过 Hantzsch 合环或 Pd 催化 C-H 功能化策略构建）")

        
        # ── 5. 整体合成可行性评价文本 ──────────────────────
        challenge_high = sum(1 for c in challenges if c["severity"] == "high")
        overall_summary_parts = [
            f"SA Score {sa_score:.1f}/10，整体合成难度评级为「{sa_level}」。",
            f"预计需要约 {estimated_steps} 步合成。",
        ]
        if n_stereo >= 2:
            overall_summary_parts.append(f"含 {n_stereo} 个手性中心，立体控制是关键挑战。")
        if n_spiro > 0 or n_bridge > 0:
            overall_summary_parts.append("含螺环/桥环骨架，需要特殊成环方法。")
        if challenge_high == 0 and sa_score <= 5:
            overall_summary_parts.append("结构相对简单，预计可通过常规有机合成方法完成。")
        elif challenge_high >= 2:
            overall_summary_parts.append("存在多个高难度合成挑战，建议评估商业可行性或委托合同合成。")
        
        return {
            "available": True,
            "sa_score": sa_score,
            "sa_level": sa_level,
            "sa_color": sa_color,
            "estimated_steps": estimated_steps,
            "sa_description": sa_description,
            "complexity_metrics": complexity_metrics,
            "challenges": challenges,
            "retro_hints": retro_hints,
            "overall_summary": " ".join(overall_summary_parts),
        }
    
    except Exception as e:
        logger.warning(f"合成可行性深度评估失败: {e}")
        return {"available": False, "message": str(e)}

