# -*- coding: utf-8 -*-
"""
蛋白结晶条件智能规划 (Crystallization Advisor)

基于受体的氨基酸序列（提取自 PDB 内容），计算：
1. 等电点 (pI)
2. 分子量 (MW)
3. 疏水性/亲水性 (GRAVY Index)
4. 特定氨基酸含量 (如 Cysteine)

结合预设结晶学法则（Rule-based），输出最匹配的结晶条件方案。
"""

import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

# 标准氨基酸三字母转单字母
_AA_3TO1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}

def _extract_sequence_from_pdb(pdb_content: str) -> str:
    """粗略快速从 PDB ATOM 中提取残基序列"""
    seq = []
    last_res_num = None
    for line in pdb_content.splitlines():
        if line.startswith("ATOM  "):
            try:
                res_name = line[17:20].strip()
                res_num = line[22:26].strip()
                chain_id = line[21].strip()
                # 只处理主流氨基酸
                if res_name in _AA_3TO1:
                    key = f"{chain_id}:{res_num}"
                    if key != last_res_num:
                        seq.append(_AA_3TO1[res_name])
                        last_res_num = key
            except IndexError:
                continue
    return "".join(seq)

def generate_crystallization_advice(pdb_content: str, best_affinity: float = None) -> Dict[str, Any]:
    """
    根据受体 PDB 及当前配体结合信息，推断共结晶策略
    
    Args:
        pdb_content: PDB 字符串内容
        best_affinity: 最佳对接亲和力（用于推算所需配体过量比）
        
    Returns:
        包含理化参数与配方建议的字典
    """
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError:
        logger.warning("Crystallization Advisor: 未安装 Biopython (pip install biopython)")
        return {}

    seq = _extract_sequence_from_pdb(pdb_content)
    if not seq or len(seq) < 10:
        logger.warning("Crystallization Advisor: PDB 序列过短或解析失败")
        return {}

    try:
        analysis = ProteinAnalysis(seq)
        
        # 1. 核心理化参数
        pI = round(analysis.isoelectric_point(), 2)
        # MW 以 kDa 为单位
        mw_kda = round(analysis.molecular_weight() / 1000, 2)
        gravy = round(analysis.gravy(), 2)
        cys_count = seq.count('C')
        total_len = len(seq)
        cys_freq = cys_count / total_len if total_len > 0 else 0

        # ========== 规则推断引擎 ==========

        # 1. 结晶方法与缓冲系统 pH (Actionable Buffer)
        buffer_ph = ""
        buffer_reason = f"靶点 pI 为 {pI}。pH={pI} 时蛋白溶解度最低，可用于微小盐浓度下结晶，但极易出现无定形沉淀。"
        if pI < 6.5: # 酸性
            buffer_ph = f"首发缓冲液梯队：0.1M 醋酸钠 (pH 4.5-5.5) 或 0.1M Tris-HCl (pH 8.0-9.0)"
            buffer_reason += " 建议在距离 pI 至少 1.5 单位的 pH 区间进行首轮精筛，维持分子表面净电荷稳定性。"
        elif pI > 7.5: # 碱性
            buffer_ph = f"首发缓冲液梯队：0.1M 柠檬酸钠 (pH 5.0-6.0) 或 0.1M CHES (pH 9.0-10.0)"
            buffer_reason += " 碱性蛋白在弱酸性或高碱性缓冲下更易形成高质量晶格。"
        else: # 中性附近 (6.5~7.5)
            buffer_ph = f"首发缓冲液梯队：0.1M 醋酸钠 (pH 4.5-5.0) 或 0.1M Bicine (pH 8.5-9.5)"
            buffer_reason += " 中性蛋白需极端避开 pH 6-8 的“危险沉淀区”，推荐两侧双向试探。"

        # 2. 沉淀剂与具体结晶策略 (Specific Precipitants)
        precipitant = ""
        precipitant_reason = f"靶点 MW = {mw_kda} kDa。"
        if mw_kda > 70:
            precipitant = "方法：座滴气相扩散法(Sitting Drop); 沉淀剂首发: 10-20% PEG 3350 或 PEG 400 + 0.2M 弱盐(如 MgCl2)"
            precipitant_reason += " 大蛋白结晶动力学慢，避免使用硫酸铵等强盐。推进速度需缓和 (建议 4°C 与 20°C 平行开展)。"
        elif mw_kda < 30:
            precipitant = "方法：悬滴气相扩散法(Hanging Drop); 沉淀剂首发: 1.5-2.5 M 硫酸铵 或 20-30% PEG 8000"
            precipitant_reason += " 小蛋白溶解度极佳，必须使用强推力沉淀剂引发成核，推荐优先使用 Hampton Crystal Screen 或 Index。"
        else:
            precipitant = "方法：悬滴或座滴皆可; 沉淀剂首发: 15-25% PEG 4000/8000 + 0.1-0.2M 硫酸锂/氯化钠"
            precipitant_reason += " 中等分子量属于“黄金区间”，首轮建议直接投放覆盖 PEG-盐 组合的广泛商业试剂盒 (如 PEGRx, JCSG+)。"

        # 3. 添加剂策略 (Additives & Detergents)
        additives = []
        if cys_count >= 2:
            additives.append({
                "item": "还原剂补充 (TCEP/DTT)",
                "dose": "终浓度 2-5 mM TCEP (优于DTT)",
                "reason": f"序列包含 {cys_count} 个 Cys 残基。必须加入持续性还原剂，防止游离巯基暴露氧化形成非特异二硫键交联破坏晶格。"
            })
        if gravy > 0:
            additives.append({
                "item": "去垢剂掺入 (DDM / β-OG)",
                "dose": "0.05% DDM 或 0.8% β-OG (< CMC)",
                "reason": f"靶点 GRAVY 值为 {gravy} (显著正值，呈现强疏水)。强烈建议直接采用 LCP (脂立方相) 法，或在常规滴液中添加微量温和去垢剂。"
            })
        if not additives:
            additives.append({
                "item": "辅助结晶小分子 (Silver Bullets)",
                "dose": "10% Additive Screen",
                "reason": "蛋白具有典型的水溶性与氧化稳定性，若首轮筛不到微晶，第二轮加入 Hampton Additive Screen 或甘露醇等小分子促成重排。"
            })

        # 4. 共孵育与配体浸泡实施手册 (Actionable Co-crystallization)
        co_crystallization = ""
        co_cryst_reason = ""
        if best_affinity is not None:
            import math
            ki_molar = math.exp(best_affinity / (1.987 * 298.15 / 1000))
            if ki_molar > 10 * 1e-6: # > 10 uM (Weak)
                co_crystallization = "【低亲和力共晶】直接将配体干粉溶于 100% DMSO 制备 50mM 母液。配制体系：配体最终浓度 5-10 mM，确保过量 10 倍以上。结合 4°C 缓慢孵育 2 小时后点滴。"
                co_cryst_reason = "对接预计强度弱 (>10μM)。严禁使用浸泡法 (Soaking)。必须在成核前通过极端高浓度质量作用定律强制“锁死”配体。"
            elif ki_molar < 100 * 1e-9: # < 100 nM (Strong)
                co_crystallization = "【强亲和力预孵/浸泡】配体制备 10mM 母液。方案A(共晶): 配体 1 mM (蛋白:配体 1:1.5) 孵育 30 分钟。方案B(浸泡): 洗脱空载蛋白晶体，在含有 1mM 配体的母液中浸泡 1-3 小时。"
                co_cryst_reason = "对接预计强度极高 (<100nM)。推荐双轨并行：极少量配体即满足占有率，浸泡法(Soaking)成功率极高，可加速结构解析。"
            else: # Mid
                co_crystallization = "【中亲和力共孵育】配制 20mM DMSO 母液。体系配置：维持蛋白浓度 10-15 mg/mL，加入配体至终浓度 2-3 mM (确保配体：蛋白摩尔比约 3:1 ~ 5:1)，室温孵育 1 小时。"
                co_cryst_reason = "亲和力适中。最佳为先共混孵育并低速离心去沉淀，取上清进行首发筛选。注意 DMSO 终浓度严格控制在 5% 以内。"
        else:
            co_crystallization = "【标准共孵育】准备配体浓度为蛋白摩尔浓度的 5 倍。孵育 1 小时后 12000g 离心 10 分钟，取上清进行结晶点滴。"
            co_cryst_reason = "由于缺少明确结合能指导，推荐采用过量保守打法，优先保障高占有率。"

        result = {
            "properties": {
                "sequence_length": total_len,
                "isoelectric_point": pI,
                "molecular_weight_kda": mw_kda,
                "gravy": gravy,
                "cys_count": cys_count
            },
            "recommendations": {
                "buffer": {
                    "suggestion": buffer_ph,
                    "reason": buffer_reason
                },
                "precipitant": {
                    "suggestion": precipitant,
                    "reason": precipitant_reason
                },
                "additives": additives,
                "co_crystallization": {
                    "suggestion": co_crystallization,
                    "reason": co_cryst_reason
                }
            }
        }
        return result
        
    except Exception as e:
        logger.error(f"Crystallization Advisor 测析失败: {e}")
        return {}
