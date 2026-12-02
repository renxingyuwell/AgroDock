# -*- coding: utf-8 -*-
"""AgroDock 抗药性突变扫描与四大农林物理机制审计的纯后置决策指导与报告构建模块。

本模块仅消费既有物理打分与几何审计输出，不改动任何核心模型权重或评分公式。
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence


_TRIAGE_RULES_ZH: List[str] = [
    "第一梯队（直连结合口袋 d ≤ 5.5 Å 且 综合分 ≥ +0.5 或 存在直接立体冲突）：高置信直接耐药/强破坏位点，优先安排定点诱变、CRISPR/HDR 或纯化酶结合验证；在抗性打破药物筛选中标为高风险失效。",
    "第二梯队（二壳层变构邻域 5.5–9.5 Å 且 综合分 > +0.05，或 ESM-2 -LLR ≥ 3.5 / 催化几何破坏）：次优先排雷梯队，建议同步测定突变体蛋白折叠稳定性（NanoDSF/CD/SEC）与基础酶活，区分变构降亲和与折叠失稳效应。",
    "第三梯队（口袋内综合分 ≤ 0 或仅微弱扰动）：优先作为敏感对照或在抗性打破/轮换药候选中保留；若处于 -0.25~+0.35 热噪区且田间已有低倍弱抗（RF < 5–10×）线索，需结合水网络或长柔性配体 IFD 复核。",
]

_APPLICABILITY_BOUNDARIES_ZH: List[str] = [
    "远端适用域红线（d > 15 Å / 物理零门控）：分值归零仅表示突变超出结合口袋直接静电/位阻作用半径，绝对不能判定为“无抗性或敏感”；须进一步排查折叠表达异常或细胞色素 P450 / GST / ABC 转运蛋白介导的非靶标代谢抗性（NTSR）。",
    "低倍弱抗热噪区边界（RF < 5–10×）：对应结合自由能变化约 ΔΔG ≈ 0.4–1.0 kcal/mol，在无全柔性显式水采样时处于微球静态评分热力学噪区，不可单凭单一接近 0 的分数排除弱抗性。",
    "长柔性配体防误杀边界（可旋转键 ≥ 5）：若未启用局部 IFD / 侧链重对接，长柔性尾巴先导化合物或抗性打破剂在突变口袋内易被刚性微球误判高分（假阳性）；淘汰高价值先导分子前务必开启局部 IFD 或使用 AgroDock-Pro 复核。",
    "突变类型范围：当前三维突变引擎针对靶标蛋白点取代（SNP）设计；对于片段缺失/插入（indel）、未解析长环区、基因扩增或调控区过表达抗性，需改用全长无模板共折叠或组学/表达定量手段。",
]

_INPUT_QC_CHECKLIST_ZH: List[str] = [
    "跨物种模板比对校正：若使用同源晶体/预测结构替代靶标物种，务必先通过双序列比对严格核对野生型残基编号与链名。",
    "多药理口袋区分：对于同一靶标存在多个非重叠结合腔（如 GABA 孔道阻断剂 vs 跨膜亚基界面异噁唑啉类），必须上传对应真实药理口袋的结合配体构象 SDF。",
    "金属/辅因子与质子微态完整性：血红素（HEM）、催化金属离子（Fe/Mg/Zn/Mn）及关键有机辅因子（FAD/NADPH）须保留在受体 PDB 中，并优先采用 pH 7.4 生物活性质子化态。",
]

_MECH_VERDICT_ZH: Dict[str, str] = {
    "favorable_target_selectivity": "✓ 对目标靶标选择性优势明显",
    "weak_or_neutral_selectivity": "⚠️ 靶标与非靶标亲和力接近（选择性窗口偏窄）",
    "off_target_safety_warning": "✕ 警告：非靶标结合偏强，存在脱靶生态/安全性风险",
    "unavailable": "未检出可用跨物种自由能差",
    "heme_iron_inhibitor": "血红素 Fe 轴向配位抑制剂 (直接竞争抑制 CYP450)",
    "mechanism_based_heme_inhibitor": "机制性血红素失活抑制剂 (MBI 准不可逆抑制)",
    "high_metabolic_som_liability": "高代谢软点暴露 (CYP450 易氧化代谢底物)",
    "moderate_metabolic_som_liability": "中等代谢软点风险（局部易氧化）",
    "distant_or_non_substrate": "远离 Heme 催化中心 (低氧化代谢倾向 / 非典型底物)",
    "no_heme_center": "受体未检出 Heme 血红素辅基",
    "covalent_nac_ready": "✓ 满足共价近攻催化几何 (NAC 就绪)",
    "pre_reactive_nac_ready": "✓ 满足共价预反应近攻态 (Pre-reactive NAC)",
    "pass_no_covalent_claim": "非共价结合模式",
}

_SOM_CLASS_ZH: Dict[str, str] = {
    "aromatic_hydroxylation_ch": "芳环 C-H 羟化位点",
    "aliphatic_hydroxylation": "脂肪链羟化位点",
    "benzylic_allylic_ch": "苄基/烯丙位 C-H 氧化位点",
    "n_dealkylation": "N-脱烷基化位点",
    "o_dealkylation": "O-脱烷基化位点",
    "s_oxidation": "硫原子氧化位点",
    "epoxidation": "烯烃环氧化位点",
}

_TRIAGE_RULES_EN: List[str] = [
    "Tier 1 (Direct Pocket d <= 5.5 A with Integrated Score >= +0.5 or Direct Steric Clash): High-confidence binding/resistance drivers; prioritize for site-directed mutagenesis, CRISPR/HDR validation, or purified enzyme affinity assays (SPR/MST/IC50).",
    "Tier 2 (Second-Shell Allosteric Zone 5.5-9.5 A with Score > +0.05, or ESM-2 -LLR >= 3.5 / Catalytic Geometry Disruption): Secondary validation tier; measure protein expression and thermal stability (NanoDSF/CD/SEC) in parallel to separate allosteric affinity loss from misfolding.",
    "Tier 3 (Intra-Pocket Score <= 0 or Weak Perturbation): Retain as susceptible controls or priority candidates in resistance-breaking / MOA-rotation screens; re-check with local IFD if field populations exhibit low-level weak resistance (RF < 5-10x).",
]

_APPLICABILITY_BOUNDARIES_EN: List[str] = [
    "Distal Applicability Redline (d > 15 A / Zero Physics Gate): Zero score solely means the residue lies outside the direct pocket perturbation radius—NEVER classify it as 'no resistance / susceptible'. Investigate protein folding/expression defects or CYP450/GST/ABC-mediated non-target-site resistance (NTSR).",
    "Low-Level Resistance Thermal Noise Window (RF < 5-10x): Corresponds to ddG ~ 0.4-1.0 kcal/mol, which falls inside the static local-sphere scoring noise floor without full explicit-solvent dynamics; do not rule out weak resistance from a near-zero single-point score alone.",
    "Flexible Ligand Protection Boundary (Rotatable Bonds >= 5): Without local IFD side-chain relaxation, flexible resistance-breaking leads can trigger false-positive steric scores; enable local IFD or verify with AgroDock-Pro before discarding high-value leads.",
    "Mutation Scope Boundary: The 3D mutation engine models single-point substitutions (SNPs); indels, unresolved long loops, gene amplification, or promoter overexpression require full-length template-free co-folding or transcript/protein quantification.",
]

_INPUT_QC_CHECKLIST_EN: List[str] = [
    "Homolog Numbering Alignment: When mapping a homolog crystal/AlphaFold template to a target species, verify wild-type residue identity and PDB chain/index offsets via sequence alignment before submission.",
    "Distinct Pharmacological Pockets: For targets with multiple non-overlapping binding sites (e.g., pore blockers vs. transmembrane subunit-interface modulators), ensure the input ligand SDF resides in the true target pocket.",
    "Cofactor & Microstate Integrity: Retain catalytic metals (Fe/Mg/Zn/Mn), heme (HEM), and organic cofactors (FAD/NADPH) in the receptor PDB, and supply the physiological pH 7.4 bioactive protonation/tautomer state.",
]

_MECH_VERDICT_EN: Dict[str, str] = {
    "favorable_target_selectivity": "Favorable Target Selectivity Advantage",
    "weak_or_neutral_selectivity": "Narrow / Neutral Target vs. Non-Target Selectivity Window",
    "off_target_safety_warning": "Warning: Off-Target Binding Risk Detected",
    "unavailable": "Cross-Species Energy Differential Unavailable",
    "heme_iron_inhibitor": "Direct Heme-Fe Axial Inhibitor (CYP Competitive Inhibition)",
    "mechanism_based_heme_inhibitor": "Mechanism-Based Heme Inactivator (MBI Quasi-Irreversible)",
    "high_metabolic_som_liability": "High Metabolic Soft-Spot Exposure (Labile CYP450 Substrate)",
    "moderate_metabolic_som_liability": "Moderate Metabolic Soft-Spot Risk",
    "distant_or_non_substrate": "Outside Heme Catalytic Window (Low Oxidation Liability)",
    "no_heme_center": "No Heme Cofactor Detected in Receptor PDB",
    "covalent_nac_ready": "Covalent Near-Attack Conformation (NAC Ready)",
    "pre_reactive_nac_ready": "Pre-Reactive Covalent NAC State Satisfied",
    "pass_no_covalent_claim": "Reversible Non-Covalent Binding Mode",
}

_SOM_CLASS_EN: Dict[str, str] = {
    "aromatic_hydroxylation_ch": "Aromatic C-H Hydroxylation",
    "aliphatic_hydroxylation": "Aliphatic Hydroxylation",
    "benzylic_allylic_ch": "Benzylic / Allylic C-H Oxidation",
    "n_dealkylation": "N-Dealkylation",
    "o_dealkylation": "O-Dealkylation",
    "s_oxidation": "S-Oxidation",
    "epoxidation": "Alkene Epoxidation",
}

_SPATIAL_ZONE_EN: Dict[str, str] = {
    "distal_out_of_domain": "Distal / Out of Domain (>15 A)",
    "direct_pocket": "Direct Binding Pocket (<=5.5 A)",
    "second_shell": "Second-Shell Allosteric (5.5-9.5 A)",
    "outer_allosteric_boundary": "Outer Transition Zone (9.5-15 A)",
}

_PRIORITY_TIER_EN: Dict[str, str] = {
    "tier1_high_priority": "Tier 1 · Priority Validation",
    "tier2_allosteric_or_catalytic": "Tier 2 · Allosteric / Catalytic QC",
    "tier3_low_signal_or_retained": "Tier 3 · Retained / Low Perturbation",
    "out_of_domain_check_ntsr": "Out of Domain · Check Folding/NTSR",
}


def _norm_lang(lang: Optional[str]) -> str:
    return "en" if str(lang or "").strip().lower().startswith("en") else "zh"


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        f = float(value)
        if f != f:
            return None
        return f
    except (TypeError, ValueError):
        return None


def _fmt_num(value: Any, digits: int = 3, signed: bool = False) -> str:
    f = _safe_float(value)
    if f is None:
        return "—"
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def compute_ligand_profile_from_sdf(pose_sdf: str) -> Dict[str, Any]:
    """轻量提取野生型配体构象的可旋转键数、重原子数与分子量（仅作报告边界提示）。"""
    out: Dict[str, Any] = {"rotatable_bonds": None, "heavy_atoms": None, "mw": None}
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors

        blk = str(pose_sdf or "").split("$$$$")[0]
        mol = Chem.MolFromMolBlock(blk, removeHs=True, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMolBlock(blk, removeHs=True, sanitize=False)
        if mol is not None:
            out["rotatable_bonds"] = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
            out["heavy_atoms"] = int(mol.GetNumHeavyAtoms())
            try:
                out["mw"] = round(float(Descriptors.MolWt(mol)), 1)
            except Exception:
                out["mw"] = None
    except Exception:
        pass
    return out


def build_mutation_item_guidance(
    *,
    mutation_id: str,
    label: str = "",
    wt_d: Optional[float] = None,
    mut_d: Optional[float] = None,
    shell_tier: Optional[str] = None,
    binding_axis_ddg_kcal: Optional[float] = None,
    integrated_disruption_score: Optional[float] = None,
    catalytic_risk_score: Optional[float] = None,
    esm2_neg_llr: Optional[float] = None,
    catalytic_geom_disrupted: bool = False,
    steric_clash_introduced: bool = False,
    mechanism_classification: Optional[str] = None,
    rotatable_bonds: Optional[int] = None,
    allow_local_ifd: bool = False,
    tier_key: str = "standard",
    catalytic_axis_enabled: bool = True,
) -> Dict[str, Any]:
    """基于既定计算输出生成抗药性空间分区、适用域状态、三梯队决策与实操建议。"""
    wt_f = _safe_float(wt_d)
    mut_f = _safe_float(mut_d)
    d_vals = [v for v in (wt_f, mut_f) if v is not None]
    d_min = min(d_vals) if d_vals else None
    d_ref = wt_f if wt_f is not None else d_min

    b_ddg = _safe_float(binding_axis_ddg_kcal) or 0.0
    score = _safe_float(integrated_disruption_score)
    if score is None:
        score = b_ddg
    cat_score = _safe_float(catalytic_risk_score)
    esm_val = _safe_float(esm2_neg_llr)
    clash = bool(steric_clash_introduced)
    mech = str(mechanism_classification or "").strip()

    if shell_tier == "distal" or mech == "distal_non_perturbing" or (d_min is not None and d_min > 15.0):
        spatial_zone = "distal_out_of_domain"
        spatial_zone_label_zh = "远端适用域外 (>15 Å)"
        domain_status = "out_of_binding_domain"
    elif d_ref is not None and d_ref <= 5.5:
        spatial_zone = "direct_pocket"
        spatial_zone_label_zh = "直连结合口袋 (≤5.5 Å)"
        domain_status = "in_binding_pocket"
    elif d_min is not None and d_min <= 9.5:
        spatial_zone = "second_shell"
        spatial_zone_label_zh = "二壳层变构邻域 (5.5–9.5 Å)"
        domain_status = "allosteric_boundary"
    else:
        spatial_zone = "outer_allosteric_boundary"
        spatial_zone_label_zh = "外围过渡区 (9.5–15 Å)"
        domain_status = "allosteric_boundary"

    ntsr_followup_recommended = bool(
        domain_status == "out_of_binding_domain"
        or (spatial_zone == "outer_allosteric_boundary" and abs(score) < 0.25)
    )
    weak_signal_noise_zone = bool(
        domain_status != "out_of_binding_domain"
        and not clash
        and -0.25 <= score <= 0.35
    )
    flexible_ligand_ifd_warning = bool(
        rotatable_bonds is not None
        and int(rotatable_bonds) >= 5
        and not allow_local_ifd
        and domain_status != "out_of_binding_domain"
        and (score >= 0.4 or clash)
    )

    flex_note = (
        f"；注意：当前配体含 {int(rotatable_bonds)} 个可旋转键且未开启局部 IFD，静态微球高分可能对柔性抗性打破剂产生过杀，淘汰该化合物前建议开启局部 IFD 或切换 AgroDock-Pro 复核"
        if flexible_ligand_ifd_warning
        else ""
    )
    noise_note = (
        "；该分值处于热力学弱信号噪区（-0.25~+0.35），若田间观察到低倍弱抗（RF < 5–10×），仍建议补充直接结合或局部水网络复核"
        if weak_signal_noise_zone
        else ""
    )

    if domain_status == "out_of_binding_domain":
        resistance_risk_level = "out_of_binding_domain"
        priority_tier = "out_of_domain_check_ntsr"
        priority_tier_label_zh = "适用域外 · 排查折叠/NTSR"
        dist_txt = f"{d_min:.2f} Å " if d_min is not None else ""
        action_recommendation = (
            f"该位点距结合配体 {dist_txt}(>15 Å)，已触发物理距离零门控。不可将其误判为“无抗性/敏感”；"
            "若田间已呈抗性，请立即前往「四大机制审计 → 支柱 4 (CYP450 代谢软点)」排查代谢抗性（NTSR），"
            "同时核查蛋白表达折叠稳定性（NanoDSF/SEC）并复核跨物种序列比对编号与药理口袋。"
        )
    elif (spatial_zone == "direct_pocket" and (score >= 0.5 or clash)) or score >= 1.0:
        resistance_risk_level = "high_resistance_risk"
        priority_tier = "tier1_high_priority"
        priority_tier_label_zh = "第一梯队 · 优先验证"
        clash_txt = "且产生直连立体碰撞（<2.2 Å），" if clash else "，"
        action_recommendation = (
            f"位点处于直连结合口袋区且破坏信号强{clash_txt}建议列入第一梯队优先开展定点诱变/CRISPR 或酶学耐药验证；"
            f"在抗性打破药物筛选中该配体对此突变存在较高失活风险{flex_note}。"
        )
    elif (
        (
            spatial_zone in ("second_shell", "outer_allosteric_boundary")
            and (
                score > 0.05
                or (esm_val is not None and esm_val >= 3.5)
                or catalytic_geom_disrupted
            )
        )
        or score >= 0.35
        or (cat_score is not None and cat_score >= 0.6)
    ):
        resistance_risk_level = "moderate_or_catalytic_risk"
        priority_tier = "tier2_allosteric_or_catalytic"
        priority_tier_label_zh = "第二梯队 · 二壳层/催化轴排雷"
        cat_hint = "兼具高进化保守/催化几何风险，" if (catalytic_geom_disrupted or (esm_val is not None and esm_val >= 3.5)) else ""
        ntsr_extra = "（处于外围过渡区且结合轴微弱，如实测抗性高仍建议排查 NTSR）" if ntsr_followup_recommended else ""
        action_recommendation = (
            f"位于{spatial_zone_label_zh}，{cat_hint}建议列为第二梯队验证，并在湿实验中同步测定表达量与热稳定性以区分变构亲和下降与蛋白失稳"
            f"{ntsr_extra}{flex_note}{noise_note}。"
        )
    else:
        resistance_risk_level = "susceptible_or_neutral"
        priority_tier = "tier3_low_signal_or_retained"
        priority_tier_label_zh = "第三梯队 · 敏感/轮换保留"
        action_recommendation = (
            f"位点位于{spatial_zone_label_zh}且原位结合扰动微弱（综合破坏分 {_fmt_num(score, 3, signed=True)}），"
            f"在抗性打破/轮换药筛选中可优先保留为低耐药风险候选{noise_note}。"
        )

    tier_title = f"AgroDock-{str(tier_key or 'standard').capitalize()}"
    parts: List[str] = [f"{tier_title} [{spatial_zone_label_zh} | {priority_tier_label_zh}]："]
    if domain_status == "out_of_binding_domain":
        parts.append(
            f"突变残基位于配体作用球外（d={_fmt_num(d_min, 2)} Å），物理结合扰动按边界条件归零（0.000）；"
            "不代表排除变构折叠失稳或 CYP450/GST 代谢抗性（NTSR）。"
        )
    else:
        if clash:
            parts.append(f"引入直接立体冲突（Mut 最短距 {_fmt_num(mut_f, 2)} Å < 2.2 Å）；")
        if catalytic_axis_enabled:
            cat_str = f"，催化风险分={_fmt_num(cat_score, 3)}" if cat_score is not None else ""
            esm_str = f"，ESM-2 (-LLR)={_fmt_num(esm_val, 2)}" if esm_val is not None else ""
            parts.append(
                f"结合扰动轴 ΔΔG={_fmt_num(b_ddg, 3, signed=True)} kcal/mol，"
                f"综合破坏分={_fmt_num(score, 3, signed=True)}{cat_str}{esm_str}。"
            )
        else:
            parts.append(
                f"单结合轴 ΔΔG={_fmt_num(b_ddg, 3, signed=True)} kcal/mol（已关闭催化/ESM-2 轴）。"
            )

    return {
        "shell_tier": shell_tier or (
            "distal" if spatial_zone == "distal_out_of_domain"
            else ("first_shell" if spatial_zone == "direct_pocket" else "second_shell_allosteric")
        ),
        "spatial_zone": spatial_zone,
        "spatial_zone_label_zh": spatial_zone_label_zh,
        "domain_status": domain_status,
        "priority_tier": priority_tier,
        "priority_tier_label_zh": priority_tier_label_zh,
        "resistance_risk_level": resistance_risk_level,
        "weak_signal_noise_zone": weak_signal_noise_zone,
        "flexible_ligand_ifd_warning": flexible_ligand_ifd_warning,
        "ntsr_followup_recommended": ntsr_followup_recommended,
        "action_recommendation": action_recommendation,
        "rich_interpretation": "".join(parts),
        "rotatable_bonds": rotatable_bonds,
    }


def enrich_legacy_mutation_result_item(
    item: Dict[str, Any],
    *,
    rotatable_bonds: Optional[int] = None,
    allow_local_ifd: bool = False,
    tier_key: str = "standard",
) -> Dict[str, Any]:
    """兼容旧版任务 JSON：若缺席新版指导字段，按既有数值无损补齐展示字段。"""
    row = dict(item)
    if row.get("priority_tier") and row.get("action_recommendation") and row.get("domain_status"):
        return row
    guid = build_mutation_item_guidance(
        mutation_id=str(row.get("mutation_id") or row.get("label") or ""),
        label=str(row.get("label") or ""),
        wt_d=_safe_float(row.get("wt_target_min_dist_A")),
        mut_d=_safe_float(row.get("mutant_target_min_dist_A")),
        shell_tier=row.get("shell_tier"),
        binding_axis_ddg_kcal=_safe_float(row.get("binding_axis_ddg_kcal")),
        integrated_disruption_score=_safe_float(row.get("integrated_disruption_score")),
        catalytic_risk_score=_safe_float(row.get("catalytic_risk_score")),
        esm2_neg_llr=_safe_float(row.get("esm2_neg_llr")),
        catalytic_geom_disrupted=bool(row.get("catalytic_geom_disrupted")),
        steric_clash_introduced=bool(row.get("steric_clash_introduced")),
        mechanism_classification=row.get("mechanism_classification"),
        rotatable_bonds=rotatable_bonds if rotatable_bonds is not None else row.get("rotatable_bonds"),
        allow_local_ifd=allow_local_ifd,
        tier_key=tier_key,
        catalytic_axis_enabled=bool(row.get("catalytic_axis_enabled", True)),
    )
    row.update({
        "shell_tier": row.get("shell_tier") or guid["shell_tier"],
        "spatial_zone": guid["spatial_zone"],
        "spatial_zone_label_zh": guid["spatial_zone_label_zh"],
        "domain_status": guid["domain_status"],
        "priority_tier": guid["priority_tier"],
        "priority_tier_label_zh": guid["priority_tier_label_zh"],
        "resistance_risk_level": guid["resistance_risk_level"],
        "weak_signal_noise_zone": guid["weak_signal_noise_zone"],
        "flexible_ligand_ifd_warning": guid["flexible_ligand_ifd_warning"],
        "ntsr_followup_recommended": guid["ntsr_followup_recommended"],
        "action_recommendation": guid["action_recommendation"],
        "rotatable_bonds": guid["rotatable_bonds"],
    })
    if not row.get("interpretation"):
        row["interpretation"] = guid["rich_interpretation"]
    return row


def build_mutation_job_guidance_summary(
    job: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    ligand_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """汇总整批突变扫描的三梯队分布、适用域红线与下一步可行动建议。"""
    prof = dict(ligand_profile or job.get("ligand_profile") or {})
    rot_bonds = prof.get("rotatable_bonds")
    tier_key = str(job.get("tier") or "standard").lower()
    allow_ifd = bool(job.get("allow_local_ifd") or tier_key == "pro")

    enriched = [
        enrich_legacy_mutation_result_item(
            r, rotatable_bonds=rot_bonds, allow_local_ifd=allow_ifd, tier_key=tier_key
        )
        for r in (results or [])
    ]
    counts = {
        "total": len(enriched),
        "tier1": sum(1 for r in enriched if r.get("priority_tier") == "tier1_high_priority"),
        "tier2": sum(1 for r in enriched if r.get("priority_tier") == "tier2_allosteric_or_catalytic"),
        "tier3": sum(1 for r in enriched if r.get("priority_tier") == "tier3_low_signal_or_retained"),
        "out_of_domain": sum(1 for r in enriched if r.get("domain_status") == "out_of_binding_domain"),
        "weak_noise_zone": sum(1 for r in enriched if r.get("weak_signal_noise_zone")),
        "flexible_ifd_warnings": sum(1 for r in enriched if r.get("flexible_ligand_ifd_warning")),
    }

    if counts["total"] == 0:
        headline_zh = "尚无已完成突变位点，计算进行中或等待结果汇总。"
    else:
        parts = []
        if counts["tier1"] > 0:
            parts.append(f"{counts['tier1']} 个位点进入第一梯队（直连强破坏，优先验证/高失活风险）")
        if counts["tier2"] > 0:
            parts.append(f"{counts['tier2']} 个位点进入第二梯队（二壳层/催化进化风险，须配折叠质控）")
        if counts["tier3"] > 0:
            parts.append(f"{counts['tier3']} 个位点属第三梯队（原位微扰弱，轮换候选优先保留）")
        if counts["out_of_domain"] > 0:
            parts.append(f"{counts['out_of_domain']} 个位点位于结合口袋外（>15 Å 零门控，不可判无抗性，请排查折叠或 NTSR）")
        headline_zh = "；".join(parts) + "。"

    next_actions: List[Dict[str, Any]] = []
    if counts["tier1"] > 0:
        t1_ids = "、".join(r.get("mutation_id", "") for r in enriched if r.get("priority_tier") == "tier1_high_priority")
        next_actions.append({
            "title": "优先安排第一梯队高置信位点验证",
            "detail": f"位点 {t1_ids} 对配体构成直接空间排斥或强极性失锚，建议最先设计定点诱变、CRISPR/HDR 或纯化酶亲和力（SPR/MST/IC50）验证。",
            "link_href": "",
            "link_label": "",
        })
    if counts["out_of_domain"] > 0:
        ood_ids = "、".join(r.get("mutation_id", "") for r in enriched if r.get("domain_status") == "out_of_binding_domain")
        next_actions.append({
            "title": "远端位点（适用域外）转入 NTSR 与折叠稳定排查",
            "detail": f"位点 {ood_ids} 距配体 >15 Å，三维口袋打分自动归零；若田间表现确有抗性，须排查蛋白表达/折叠稳定以及 CYP450/GST 代谢抗性（NTSR）。",
            "link_href": "/agrodock/mechanism?pillar=metabolism",
            "link_label": "前往 CYP450 代谢软点 (NTSR) 审计 →",
        })
    if counts["flexible_ifd_warnings"] > 0:
        next_actions.append({
            "title": "长柔性先导配体防误杀：建议开启局部 IFD 复核",
            "detail": f"当前配体可旋转键数较多（{rot_bonds} 个）且未启用局部诱导契合；对高分位点中拟作“抗性打破剂”的化合物，建议勾选「局部侧链 IFD 弛豫」或升至 AgroDock-Pro 复核。",
            "link_href": "",
            "link_label": "",
        })
    if counts["weak_noise_zone"] > 0:
        next_actions.append({
            "title": "热力学弱信号噪区提示（RF < 5–10× 边界）",
            "detail": f"共有 {counts['weak_noise_zone']} 个位点得分落在 -0.25~+0.35 热噪区间；对于文献或生测呈现低倍弱抗的样品，不能仅靠静息微球分数排除微弱水网位移。",
            "link_href": "",
            "link_label": "",
        })
    if not next_actions and counts["total"] > 0:
        next_actions.append({
            "title": "抗性打破 / 轮换药保留评估",
            "detail": "本次扫描位点整体结合扰动较小，所测农药微态对上述位点预期保持较好靶标亲和力，可优先纳入轮换用药候选池开展生测验证。",
            "link_href": "/agrodock/mechanism?pillar=selectivity",
            "link_label": "同步评估种属选择性安全边界 →",
        })

    rotation_note = (
        "用于多化合物抗性打破或跨 MOA 轮换筛选时：同一野生型-突变体靶标对下，优先保留综合破坏分 ≤ 0 的化合物；"
        "切勿将轮换药直接强塞入非其作用靶标的突变口袋对比（跨 MOA 需确保靶标蛋白与药理口袋一一对应）。"
    )
    tier_selection_note_zh = (
        "档位实战选型建议：常规田间 SNP 批量排雷默认使用 AgroDock-Standard（兼顾速度与双轴分辨力）；"
        "对含 ≥5 个可旋转键的长柔性先导配体或强位阻边缘突变体，开启局部侧链 IFD 或使用 AgroDock-Pro。"
    )

    return {
        "schema_version": "agro-mutation-guidance-v1",
        "counts": counts,
        "ligand_profile": prof,
        "headline_zh": headline_zh,
        "triage_rules_zh": list(_TRIAGE_RULES_ZH),
        "applicability_boundaries_zh": list(_APPLICABILITY_BOUNDARIES_ZH),
        "input_qc_checklist_zh": list(_INPUT_QC_CHECKLIST_ZH),
        "rotation_screening_note_zh": rotation_note,
        "tier_selection_note_zh": tier_selection_note_zh,
        "recommended_next_actions": next_actions,
    }


def _en_mutation_row_action(r: Dict[str, Any]) -> str:
    pt = str(r.get("priority_tier") or "")
    d_vals = [v for v in (_safe_float(r.get("wt_target_min_dist_A")), _safe_float(r.get("mutant_target_min_dist_A"))) if v is not None]
    d_min = min(d_vals) if d_vals else None
    zone_en = _SPATIAL_ZONE_EN.get(str(r.get("spatial_zone") or ""), "Pocket Neighborhood")
    score = _safe_float(r.get("integrated_disruption_score")) or 0.0
    flex_en = (
        f"; flexible ligand ({int(r.get('rotatable_bonds'))} rot. bonds) without local IFD — verify via local IFD/Pro before discarding"
        if r.get("flexible_ligand_ifd_warning") else ""
    )
    noise_en = (
        "; lies inside weak-signal noise floor (-0.25 to +0.35), re-check if field RF < 5-10x"
        if r.get("weak_signal_noise_zone") else ""
    )
    if pt == "out_of_domain_check_ntsr" or r.get("domain_status") == "out_of_binding_domain":
        dist_s = f"{d_min:.2f} A " if d_min is not None else ""
        return (
            f"Residue sits {dist_s}(>15 A) outside the ligand perturbation sphere; zeroed by physics distance gate. "
            "Do NOT classify as susceptible—investigate folding/expression stability (NanoDSF/SEC) and CYP450/GST/ABC NTSR pathways."
        )
    if pt == "tier1_high_priority":
        clash_en = " with direct steric clash (<2.2 A)" if r.get("steric_clash_introduced") else ""
        return f"Direct pocket perturbation{clash_en}; prioritize for site-directed mutagenesis / SPR / IC50 validation and flag high resistance risk{flex_en}."
    if pt == "tier2_allosteric_or_catalytic":
        return f"Located in {zone_en}; validate in Tier 2 with expression and thermal-stability controls to separate allosteric affinity shift from misfolding{flex_en}{noise_en}."
    return f"Located in {zone_en} with minimal in-situ disruption (score {_fmt_num(score, 3, True)}); retain as low-risk control or rotation candidate{noise_en}."


def _build_en_mutation_summary(
    job: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    gsum_zh: Dict[str, Any],
    prof: Dict[str, Any],
) -> Dict[str, Any]:
    counts = gsum_zh.get("counts") or {}
    if counts.get("total", 0) == 0:
        headline_en = "No completed mutation sites yet; scan is in progress or awaiting aggregation."
    else:
        parts = []
        if counts.get("tier1", 0) > 0:
            parts.append(f"{counts['tier1']} site(s) in Tier 1 (direct pocket disruption; priority validation)")
        if counts.get("tier2", 0) > 0:
            parts.append(f"{counts['tier2']} site(s) in Tier 2 (second-shell/catalytic risk; pair with folding QC)")
        if counts.get("tier3", 0) > 0:
            parts.append(f"{counts['tier3']} site(s) in Tier 3 (minimal perturbation; rotation-retained)")
        if counts.get("out_of_domain", 0) > 0:
            parts.append(f"{counts['out_of_domain']} site(s) out of binding domain (>15 A; zero physics gate—check folding or NTSR)")
        headline_en = "; ".join(parts) + "."

    actions_en: List[Dict[str, str]] = []
    if counts.get("tier1", 0) > 0:
        t1_ids = ", ".join(r.get("mutation_id", "") for r in results if r.get("priority_tier") == "tier1_high_priority")
        actions_en.append({
            "title": "Prioritize Tier 1 High-Confidence Binding Disruptors",
            "detail": f"Mutations {t1_ids} introduce direct steric clash or polar anchor loss; prioritize site-directed mutagenesis, CRISPR/HDR, or purified-enzyme assays (SPR/MST/IC50).",
        })
    if counts.get("out_of_domain", 0) > 0:
        ood_ids = ", ".join(r.get("mutation_id", "") for r in results if r.get("domain_status") == "out_of_binding_domain")
        actions_en.append({
            "title": "Route Out-of-Domain Distal Sites to NTSR & Folding Checks",
            "detail": f"Mutations {ood_ids} lie >15 A from the bound ligand and trigger the zero-physics gate. If field resistance exists, check CYP450/GST NTSR metabolism and protein folding/expression (NanoDSF/SEC).",
        })
    if counts.get("flexible_ifd_warnings", 0) > 0:
        actions_en.append({
            "title": "Flexible Ligand Protection: Re-check with Local IFD",
            "detail": f"Ligand has {prof.get('rotatable_bonds')} rotatable bonds without local IFD relaxation; verify high-scoring leads under local IFD or AgroDock-Pro before discarding resistance-breaking candidates.",
        })
    if counts.get("weak_noise_zone", 0) > 0:
        actions_en.append({
            "title": "Weak-Signal Thermal Noise Boundary (RF < 5-10x)",
            "detail": f"{counts['weak_noise_zone']} site(s) fall in -0.25 to +0.35; do not exclude mild resistance phenotypes without direct binding or water-network checks.",
        })
    if not actions_en and counts.get("total", 0) > 0:
        actions_en.append({
            "title": "Retain for Resistance-Breaking / Rotation Screens",
            "detail": "Minimal binding disruption across scanned sites; retain this active microstate in rotation bioassays alongside cross-species selectivity audits.",
        })

    return {
        "counts": counts,
        "headline_en": headline_en,
        "actions_en": actions_en,
        "rotation_note_en": "For multi-compound rotation/resistance-breaking triage under a matched WT-mutant target pair, retain candidates with integrated score <= 0 and ensure each compound is evaluated inside its true pharmacological pocket.",
        "tier_note_en": "Use AgroDock-Standard by default for SNP panels, or enable local side-chain IFD / AgroDock-Pro for flexible ligands (>= 5 rotatable bonds).",
    }


def render_mutation_scan_report_markdown(job: Dict[str, Any], lang: str = "zh") -> str:
    """生成抗药性突变扫描离线 Markdown 机制简报（支持 zh / en）。"""
    lang_norm = _norm_lang(lang)
    raw_results = list(job.get("results") or [])
    prof = dict(job.get("ligand_profile") or {})
    tier_key = str(job.get("tier") or "standard").lower()
    allow_ifd = bool(job.get("allow_local_ifd") or tier_key == "pro")
    results = [
        enrich_legacy_mutation_result_item(
            r, rotatable_bonds=prof.get("rotatable_bonds"), allow_local_ifd=allow_ifd, tier_key=tier_key
        )
        for r in raw_results
    ]
    gsum = job.get("guidance_summary") or build_mutation_job_guidance_summary(job, results, prof)
    counts = gsum.get("counts") or {}

    if lang_norm == "en":
        ensum = _build_en_mutation_summary(job, results, gsum, prof)
        lines: List[str] = [
            f"# AgroDock Target Resistance Mutation & Decision Report ({job.get('job_id', '')})",
            "",
            f"- **Compute Tier**: {job.get('tier_name') or f'AgroDock-{tier_key.capitalize()}'}",
            f"- **Source**: {job.get('source') or 'User Upload'}",
            f"- **Status**: {job.get('status') or 'completed'} ({len(results)}/{job.get('total_mutations', len(results))} sites)",
            f"- **Generated (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        ]
        if prof.get("rotatable_bonds") is not None:
            lines.append(
                f"- **WT Ligand Profile**: Rotatable Bonds `{prof.get('rotatable_bonds')}`, Heavy Atoms `{prof.get('heavy_atoms', '—')}`, MW `{prof.get('mw', '—')} Da`"
            )
        lines.extend([
            "",
            "## 1. Executive Decision & Tier Summary",
            "",
            f"> **Summary**: {ensum['headline_en']}",
            "",
            f"- Tier 1 (Direct Pocket Priority Validation): **{counts.get('tier1', 0)}**",
            f"- Tier 2 (Second-Shell / Catalytic QC): **{counts.get('tier2', 0)}**",
            f"- Tier 3 (Low Perturbation / Rotation-Retained): **{counts.get('tier3', 0)}**",
            f"- Out of Domain (>15 A -> Check Folding / NTSR): **{counts.get('out_of_domain', 0)}**",
            f"- Weak-Signal Noise Window (-0.25 to +0.35): **{counts.get('weak_noise_zone', 0)}**",
            f"- Flexible Ligand Local-IFD Warnings: **{counts.get('flexible_ifd_warnings', 0)}**",
            "",
            "## 2. Per-Mutation Dual-Axis Quantitative Table",
            "",
            "| Mutation | Dist to Ligand (WT->Mut, A) | Spatial Zone | Decision Tier | Binding Axis ddG | Catalytic Axis (0-3.6) | ESM-2 (-LLR) | Integrated Score | Recommended Action |",
            "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in results:
            wt_s = _fmt_num(r.get("wt_target_min_dist_A"), 2)
            mut_s = _fmt_num(r.get("mutant_target_min_dist_A"), 2)
            clash_tag = " [Clash]" if r.get("steric_clash_introduced") else ""
            zone_en = _SPATIAL_ZONE_EN.get(str(r.get("spatial_zone") or ""), "Pocket Zone")
            tier_en = _PRIORITY_TIER_EN.get(str(r.get("priority_tier") or ""), str(r.get("priority_tier") or "—"))
            lines.append(
                f"| `{r.get('mutation_id', '')}`{clash_tag} | {wt_s}->{mut_s} | {zone_en} | "
                f"**{tier_en}** | {_fmt_num(r.get('binding_axis_ddg_kcal'), 3, True)} | "
                f"{_fmt_num(r.get('catalytic_risk_score'), 3)} | {_fmt_num(r.get('esm2_neg_llr'), 2)} | "
                f"**{_fmt_num(r.get('integrated_disruption_score'), 3, True)}** | {_en_mutation_row_action(r)} |"
            )
        lines.extend(["", "## 3. Recommended Experimental & Troubleshooting Workflow", ""])
        for idx, act in enumerate(ensum["actions_en"], 1):
            lines.append(f"{idx}. **{act['title']}**: {act['detail']}")
        lines.extend(["", "## 4. Triage Criteria, Applicability Domain & QC Checklist", "", "### 4.1 Three-Tier Decision Rules"])
        for rule in _TRIAGE_RULES_EN:
            lines.append(f"- {rule}")
        lines.extend(["", "### 4.2 Applicability Domain Redlines"])
        for bd in _APPLICABILITY_BOUNDARIES_EN:
            lines.append(f"- {bd}")
        lines.extend(["", "### 4.3 Input QC & Resistance-Breaking Notes"])
        for qc in _INPUT_QC_CHECKLIST_EN:
            lines.append(f"- {qc}")
        lines.append(f"- **Rotation Screening Note**: {ensum['rotation_note_en']}")
        lines.append(f"- **Compute Tier Guidance**: {ensum['tier_note_en']}")
        lines.append("")
        return "\n".join(lines)

    lines = [
        f"# AgroDock 靶标抗药性突变机制与决策报告 ({job.get('job_id', '')})",
        "",
        f"- **能力版本**：{job.get('tier_name') or f'AgroDock-{tier_key.capitalize()}'}",
        f"- **数据来源**：{job.get('source') or '用户上传'}",
        f"- **任务状态**：{job.get('status') or 'completed'}（完成 {len(results)}/{job.get('total_mutations', len(results))} 个位点）",
        f"- **生成时间 (UTC)**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if prof.get("rotatable_bonds") is not None:
        lines.append(
            f"- **野生型配体画像**：可旋转键 `{prof.get('rotatable_bonds')}`，重原子 `{prof.get('heavy_atoms', '—')}`，分子量 `{prof.get('mw', '—')} Da`"
        )
    lines.extend([
        "",
        "## 一、核心决策结论与梯队汇总",
        "",
        f"> **总结**：{gsum.get('headline_zh', '')}",
        "",
        f"- 第一梯队（直连优先验证）：**{counts.get('tier1', 0)}** 个",
        f"- 第二梯队（二壳层/催化轴排雷）：**{counts.get('tier2', 0)}** 个",
        f"- 第三梯队（低扰动/轮换保留）：**{counts.get('tier3', 0)}** 个",
        f"- 适用域外（>15 Å 需查 NTSR/折叠）：**{counts.get('out_of_domain', 0)}** 个",
        f"- 热力学弱信号噪区（-0.25~+0.35）：**{counts.get('weak_noise_zone', 0)}** 个",
        f"- 长柔性配体未开 IFD 防误杀预警：**{counts.get('flexible_ifd_warnings', 0)}** 个",
        "",
        "## 二、逐位点量化评分与实战建议表",
        "",
        "| 位点 | 距配体 (WT→Mut, Å) | 空间分区 | 决策梯队 | 结合轴 ΔΔG | 催化轴 (0–3.6) | ESM-2 (-LLR) | 综合破坏分 | 下一步建议 |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for r in results:
        wt_s = _fmt_num(r.get("wt_target_min_dist_A"), 2)
        mut_s = _fmt_num(r.get("mutant_target_min_dist_A"), 2)
        clash_tag = " [空间冲突]" if r.get("steric_clash_introduced") else ""
        lines.append(
            f"| `{r.get('mutation_id', '')}`{clash_tag} | {wt_s}→{mut_s} | {r.get('spatial_zone_label_zh', '—')} | "
            f"**{r.get('priority_tier_label_zh', '—')}** | {_fmt_num(r.get('binding_axis_ddg_kcal'), 3, True)} | "
            f"{_fmt_num(r.get('catalytic_risk_score'), 3)} | {_fmt_num(r.get('esm2_neg_llr'), 2)} | "
            f"**{_fmt_num(r.get('integrated_disruption_score'), 3, True)}** | {r.get('action_recommendation', '')} |"
        )

    lines.extend(["", "## 三、推荐后续行动路线", ""])
    for idx, act in enumerate(gsum.get("recommended_next_actions") or [], 1):
        lines.append(f"{idx}. **{act.get('title', '')}**：{act.get('detail', '')}")

    lines.extend(["", "## 四、三梯队判读标准与适用域红线", ""])
    lines.append("### 4.1 三梯队实战判读")
    for rule in gsum.get("triage_rules_zh") or _TRIAGE_RULES_ZH:
        lines.append(f"- {rule}")
    lines.append("")
    lines.append("### 4.2 适用域红线与常见误区警示")
    for bd in gsum.get("applicability_boundaries_zh") or _APPLICABILITY_BOUNDARIES_ZH:
        lines.append(f"- {bd}")
    lines.append("")
    lines.append("### 4.3 输入前质检与抗性打破筛选提示")
    for qc in gsum.get("input_qc_checklist_zh") or _INPUT_QC_CHECKLIST_ZH:
        lines.append(f"- {qc}")
    lines.append(f"- **轮换/抗性打破筛选提示**：{gsum.get('rotation_screening_note_zh', '')}")
    lines.append(f"- **档位选型提示**：{gsum.get('tier_selection_note_zh', '')}")
    lines.append("")
    return "\n".join(lines)


def render_mutation_scan_report_html(job: Dict[str, Any], lang: str = "zh") -> str:
    """生成抗药性突变扫描完整交互式离线 HTML 报告（支持 zh / en，对全部文本 HTML 转义）。"""
    lang_norm = _norm_lang(lang)
    raw_results = list(job.get("results") or [])
    prof = dict(job.get("ligand_profile") or {})
    tier_key = str(job.get("tier") or "standard").lower()
    allow_ifd = bool(job.get("allow_local_ifd") or tier_key == "pro")
    results = [
        enrich_legacy_mutation_result_item(
            r, rotatable_bonds=prof.get("rotatable_bonds"), allow_local_ifd=allow_ifd, tier_key=tier_key
        )
        for r in raw_results
    ]
    gsum = job.get("guidance_summary") or build_mutation_job_guidance_summary(job, results, prof)
    counts = gsum.get("counts") or {}
    esc = html.escape

    badge_colors = {
        "tier1_high_priority": ("#be123c", "#fff1f2", "#fecdd3"),
        "tier2_allosteric_or_catalytic": ("#b45309", "#fffbeb", "#fde68a"),
        "tier3_low_signal_or_retained": ("#047857", "#ecfdf5", "#a7f3d0"),
        "out_of_domain_check_ntsr": ("#334155", "#f1f5f9", "#cbd5e1"),
    }

    if lang_norm == "en":
        ensum = _build_en_mutation_summary(job, results, gsum, prof)
        rows_en: List[str] = []
        for r in results:
            pt = str(r.get("priority_tier") or "tier3_low_signal_or_retained")
            fg, bg, bd = badge_colors.get(pt, ("#334155", "#f8fafc", "#e2e8f0"))
            wt_s = _fmt_num(r.get("wt_target_min_dist_A"), 2)
            mut_s = _fmt_num(r.get("mutant_target_min_dist_A"), 2)
            clash_badge = (
                ' <span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#fee2e2;color:#b91c1c;font-size:11px;font-weight:700;">Clash</span>'
                if r.get("steric_clash_introduced") else ""
            )
            zone_en = _SPATIAL_ZONE_EN.get(str(r.get("spatial_zone") or ""), "Pocket Zone")
            tier_en = _PRIORITY_TIER_EN.get(pt, pt)
            rows_en.append(
                "<tr>"
                f"<td style='font-family:monospace;font-weight:700;'>{esc(str(r.get('mutation_id', '')))}{clash_badge}</td>"
                f"<td style='text-align:center;font-family:monospace;'>{esc(wt_s)} &rarr; {esc(mut_s)} &Aring;</td>"
                f"<td>{esc(zone_en)}</td>"
                f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;color:{fg};background:{bg};border:1px solid {bd};'>{esc(tier_en)}</span></td>"
                f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('binding_axis_ddg_kcal'), 3, True))}</td>"
                f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('catalytic_risk_score'), 3))}</td>"
                f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('esm2_neg_llr'), 2))}</td>"
                f"<td style='text-align:right;font-family:monospace;font-weight:800;color:#065f46;'>{esc(_fmt_num(r.get('integrated_disruption_score'), 3, True))}</td>"
                f"<td style='font-size:12px;line-height:1.5;'>{esc(_en_mutation_row_action(r))}</td>"
                "</tr>"
            )
        actions_en_html = "".join(
            f"<li><strong>{esc(act['title'])}: </strong>{esc(act['detail'])}</li>"
            for act in ensum["actions_en"]
        )
        triage_en_html = "".join(f"<li>{esc(x)}</li>" for x in _TRIAGE_RULES_EN)
        bounds_en_html = "".join(f"<li>{esc(x)}</li>" for x in _APPLICABILITY_BOUNDARIES_EN)
        qc_en_html = "".join(f"<li>{esc(x)}</li>" for x in _INPUT_QC_CHECKLIST_EN)
        lig_meta_en = (
            f" · Ligand: Rotatable Bonds {prof.get('rotatable_bonds')} · MW {prof.get('mw', '—')} Da"
            if prof.get("rotatable_bonds") is not None else ""
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AgroDock Resistance Mutation Report - {esc(str(job.get('job_id', '')))}</title>
  <style>
    body {{ font-family: Arial, "Helvetica Neue", Helvetica, sans-serif; color: #1e293b; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.6; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 28px 32px; box-shadow: 0 2px 10px rgba(15,23,42,0.04); }}
    header {{ border-bottom: 2px solid #059669; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #064e3b; }}
    .meta {{ font-size: 12px; color: #475569; }}
    h2 {{ font-size: 16px; color: #0f172a; border-left: 4px solid #059669; padding-left: 10px; margin: 24px 0 10px 0; }}
    .banner {{ background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; font-size: 14px; color: #064e3b; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; text-align: center; }}
    .card .num {{ font-size: 22px; font-weight: 800; }}
    .card .lbl {{ font-size: 12px; color: #475569; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
    th {{ background: #f1f5f9; color: #334155; text-align: left; padding: 9px 8px; border-bottom: 2px solid #cbd5e1; white-space: nowrap; }}
    td {{ padding: 9px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
    .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; font-size: 13px; }}
    .warnbox {{ background: #fffbeb; border: 1px solid #fde68a; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; font-size: 13px; color: #78350f; }}
    ul, ol {{ margin: 6px 0; padding-left: 20px; }}
    li {{ margin-bottom: 6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>AgroDock Target Resistance Mutation Mechanism &amp; Decision Report</h1>
      <div class="meta">
        Job ID: {esc(str(job.get('job_id', '')))} · Tier: {esc(str(job.get('tier_name') or tier_key))} · Source: {esc(str(job.get('source', 'User Upload')))}{esc(lig_meta_en)} · Generated: {esc(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))}
      </div>
    </header>
    <div class="banner"><strong>Executive Decision: </strong>{esc(ensum['headline_en'])}</div>
    <div class="grid">
      <div class="card"><div class="num" style="color:#be123c;">{counts.get('tier1', 0)}</div><div class="lbl">Tier 1 · Priority Validation</div></div>
      <div class="card"><div class="num" style="color:#b45309;">{counts.get('tier2', 0)}</div><div class="lbl">Tier 2 · Second-Shell / Catalytic</div></div>
      <div class="card"><div class="num" style="color:#047857;">{counts.get('tier3', 0)}</div><div class="lbl">Tier 3 · Retained / Low Risk</div></div>
      <div class="card"><div class="num" style="color:#334155;">{counts.get('out_of_domain', 0)}</div><div class="lbl">Out of Domain (&gt;15 &Aring; &rarr; NTSR)</div></div>
    </div>
    <h2>1. Per-Mutation Dual-Axis Quantitative Table</h2>
    <table>
      <thead>
        <tr>
          <th>Mutation</th>
          <th style="text-align:center;">Dist to Ligand (WT&rarr;Mut)</th>
          <th>Spatial Zone</th>
          <th>Decision Tier</th>
          <th style="text-align:right;">Binding ddG</th>
          <th style="text-align:right;">Catalytic (0-3.6)</th>
          <th style="text-align:right;">ESM-2 (-LLR)</th>
          <th style="text-align:right;">Integrated Score</th>
          <th>Mechanism &amp; Recommended Action</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_en) if rows_en else '<tr><td colspan="9" style="text-align:center;color:#64748b;">No completed mutation results</td></tr>'}
      </tbody>
    </table>
    <h2>2. Recommended Experimental &amp; Troubleshooting Workflow</h2>
    <div class="box"><ol>{actions_en_html}</ol></div>
    <h2>3. Applicability Domain Redlines &amp; Thermodynamic Boundaries</h2>
    <div class="warnbox"><ul>{bounds_en_html}</ul></div>
    <h2>4. Three-Tier Criteria &amp; Input QC Guidelines</h2>
    <div class="box">
      <strong>Three-Tier Criteria:</strong>
      <ul>{triage_en_html}</ul>
      <strong>Input QC &amp; Rotation Screening:</strong>
      <ul>{qc_en_html}<li><strong>Rotation Screening Note: </strong>{esc(ensum['rotation_note_en'])}</li></ul>
    </div>
  </div>
</body>
</html>"""

    rows_html: List[str] = []
    for r in results:
        pt = str(r.get("priority_tier") or "tier3_low_signal_or_retained")
        fg, bg, bd = badge_colors.get(pt, ("#334155", "#f8fafc", "#e2e8f0"))
        wt_s = _fmt_num(r.get("wt_target_min_dist_A"), 2)
        mut_s = _fmt_num(r.get("mutant_target_min_dist_A"), 2)
        clash_badge = (
            ' <span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#fee2e2;color:#b91c1c;font-size:11px;font-weight:700;">空间冲突</span>'
            if r.get("steric_clash_introduced") else ""
        )
        rows_html.append(
            "<tr>"
            f"<td style='font-family:monospace;font-weight:700;'>{esc(str(r.get('mutation_id', '')))}{clash_badge}</td>"
            f"<td style='text-align:center;font-family:monospace;'>{esc(wt_s)} → {esc(mut_s)} Å</td>"
            f"<td>{esc(str(r.get('spatial_zone_label_zh', '—')))}</td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;color:{fg};background:{bg};border:1px solid {bd};'>{esc(str(r.get('priority_tier_label_zh', '—')))}</span></td>"
            f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('binding_axis_ddg_kcal'), 3, True))}</td>"
            f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('catalytic_risk_score'), 3))}</td>"
            f"<td style='text-align:right;font-family:monospace;'>{esc(_fmt_num(r.get('esm2_neg_llr'), 2))}</td>"
            f"<td style='text-align:right;font-family:monospace;font-weight:800;color:#065f46;'>{esc(_fmt_num(r.get('integrated_disruption_score'), 3, True))}</td>"
            f"<td style='font-size:12px;line-height:1.5;'>{esc(str(r.get('action_recommendation', '')))}</td>"
            "</tr>"
        )

    actions_html = "".join(
        f"<li><strong>{esc(str(a.get('title', '')))}：</strong>{esc(str(a.get('detail', '')))}</li>"
        for a in (gsum.get("recommended_next_actions") or [])
    )
    triage_html = "".join(f"<li>{esc(x)}</li>" for x in (gsum.get("triage_rules_zh") or _TRIAGE_RULES_ZH))
    bounds_html = "".join(f"<li>{esc(x)}</li>" for x in (gsum.get("applicability_boundaries_zh") or _APPLICABILITY_BOUNDARIES_ZH))
    qc_html = "".join(f"<li>{esc(x)}</li>" for x in (gsum.get("input_qc_checklist_zh") or _INPUT_QC_CHECKLIST_ZH))

    lig_meta = (
        f" · 配体画像：可旋转键 {prof.get('rotatable_bonds')} · MW {prof.get('mw', '—')} Da"
        if prof.get("rotatable_bonds") is not None else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>AgroDock 抗药性突变机制报告 - {esc(str(job.get('job_id', '')))}</title>
  <style>
    body {{ font-family: "PingFang SC", "Microsoft YaHei", Arial, sans-serif; color: #1e293b; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.6; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 28px 32px; box-shadow: 0 2px 10px rgba(15,23,42,0.04); }}
    header {{ border-bottom: 2px solid #059669; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #064e3b; }}
    .meta {{ font-size: 12px; color: #475569; }}
    h2 {{ font-size: 16px; color: #0f172a; border-left: 4px solid #059669; padding-left: 10px; margin: 24px 0 10px 0; }}
    .banner {{ background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; font-size: 14px; color: #064e3b; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; text-align: center; }}
    .card .num {{ font-size: 22px; font-weight: 800; }}
    .card .lbl {{ font-size: 12px; color: #475569; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
    th {{ background: #f1f5f9; color: #334155; text-align: left; padding: 9px 8px; border-bottom: 2px solid #cbd5e1; white-space: nowrap; }}
    td {{ padding: 9px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
    .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; font-size: 13px; }}
    .warnbox {{ background: #fffbeb; border: 1px solid #fde68a; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; font-size: 13px; color: #78350f; }}
    ul, ol {{ margin: 6px 0; padding-left: 20px; }}
    li {{ margin-bottom: 6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>AgroDock 靶标抗药性突变机制与决策分析报告</h1>
      <div class="meta">
        任务 ID：{esc(str(job.get('job_id', '')))} · 档位：{esc(str(job.get('tier_name') or tier_key))} · 来源：{esc(str(job.get('source', '用户上传')))}{esc(lig_meta)} · 生成时间：{esc(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))}
      </div>
    </header>

    <div class="banner"><strong>核心结论：</strong>{esc(str(gsum.get('headline_zh', '')))}</div>

    <div class="grid">
      <div class="card"><div class="num" style="color:#be123c;">{counts.get('tier1', 0)}</div><div class="lbl">第一梯队 · 优先验证</div></div>
      <div class="card"><div class="num" style="color:#b45309;">{counts.get('tier2', 0)}</div><div class="lbl">第二梯队 · 二壳层/催化轴</div></div>
      <div class="card"><div class="num" style="color:#047857;">{counts.get('tier3', 0)}</div><div class="lbl">第三梯队 · 敏感/轮换保留</div></div>
      <div class="card"><div class="num" style="color:#334155;">{counts.get('out_of_domain', 0)}</div><div class="lbl">适用域外 (&gt;15 Å 查 NTSR)</div></div>
    </div>

    <h2>一、逐位点双轴量化与决策建议总表</h2>
    <table>
      <thead>
        <tr>
          <th>突变位点</th>
          <th style="text-align:center;">距配体 (WT→Mut)</th>
          <th>空间分区</th>
          <th>决策梯队</th>
          <th style="text-align:right;">结合轴 ΔΔG</th>
          <th style="text-align:right;">催化轴 (0–3.6)</th>
          <th style="text-align:right;">ESM-2 (-LLR)</th>
          <th style="text-align:right;">综合破坏分</th>
          <th>机理判读与后续动作</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html) if rows_html else '<tr><td colspan="9" style="text-align:center;color:#64748b;">暂无已完成位点结果</td></tr>'}
      </tbody>
    </table>

    <h2>二、推荐后续实验与排查路线</h2>
    <div class="box"><ol>{actions_html}</ol></div>

    <h2>三、适用域红线与热力学边界声明</h2>
    <div class="warnbox"><ul>{bounds_html}</ul></div>

    <h2>四、三梯队判读标准与输入质检准则</h2>
    <div class="box">
      <strong>三梯队标准：</strong>
      <ul>{triage_html}</ul>
      <strong>输入前质检与轮换筛选：</strong>
      <ul>{qc_html}<li><strong>轮换/抗性打破判据：</strong>{esc(str(gsum.get('rotation_screening_note_zh', '')))}</li></ul>
    </div>
  </div>
</body>
</html>"""


def build_mech_audit_guidance(pillar: str, payload: Dict[str, Any], lang: str = "zh") -> Dict[str, Any]:
    """为 AgroDock 四大农林物理机制支柱（选择性/微态/共价/代谢）生成可执行科研指导（支持 zh / en）。"""
    lang_norm = _norm_lang(lang)
    p = str(pillar or "").strip().lower()
    summ = dict(payload.get("summary") or {})
    actions: List[str] = []
    boundaries: List[str] = []
    cross_links: List[Dict[str, str]] = []

    if lang_norm == "en":
        if p == "selectivity":
            verdict = str(summ.get("verdict") or "unavailable")
            verdict_en = _MECH_VERDICT_EN.get(verdict, verdict)
            cal_ddg = _safe_float(summ.get("calibrated_selectivity_kcal"))
            raw_ddg = _safe_float(summ.get("ddg_selectivity_kcal"))
            rel_warn = summ.get("reliability_warning")
            is_mem = bool(summ.get("is_membrane_env"))
            if rel_warn:
                headline_en = f"Selectivity classified as '{verdict_en}', with a single-side pose reliability warning; verify under Standard/Pro."
                actions.append("At least one side exhibited severe steric clashes or pose rejection; rely on the calibrated ddG and verify with co-folding.")
            elif verdict == "favorable_target_selectivity":
                headline_en = f"Clear target selectivity advantage (Calibrated ddG = {_fmt_num(cal_ddg, 2, True)} kcal/mol), supporting safety-window bioassays."
                actions.append("Prioritize parallel in-vitro binding / enzyme IC50 assays between target and non-target homologs to confirm the safety margin.")
                actions.append("Map non-conserved pocket residues before resistance scans so resistance mutations do not collapse selectivity.")
            elif verdict == "off_target_safety_warning":
                headline_en = f"Off-target binding warning (Calibrated ddG = {_fmt_num(cal_ddg, 2, True)} kcal/mol); non-target affinity is elevated."
                actions.append("Pause direct field advancement; introduce steric/H-bond substituents pointing toward non-conserved pocket positions to widen the selectivity window.")
            else:
                headline_en = f"Narrow target vs. non-target margin (Calibrated ddG = {_fmt_num(cal_ddg, 2, True)} kcal/mol); further optimization needed."
                actions.append("Compare target vs. non-target pocket alignments and optimize around non-conserved sub-pockets rather than universally conserved anchors.")
            boundaries.append(
                f"Model dielectric: {'Membrane low-dielectric (eps=4.0)' if is_mem else 'Aqueous solvent (eps=78.5)'}; raw MM/GBSA differential ({_fmt_num(raw_ddg, 2, True)} kcal/mol) excludes ADME and foliar penetration and cannot substitute for acute LD50 ratios."
            )
            cross_links.append({"label": "Evaluate Target Resistance Risk ->", "href": "/agrodock/mutation"})
            return {"headline_zh": headline_en, "verdict_zh": verdict_en, "action_items": actions, "boundaries_zh": boundaries, "cross_links": cross_links}

        if p == "microstate":
            act_bi = bool(summ.get("active_bidentate_chelation"))
            ctl_bi = bool(summ.get("control_bidentate_chelation"))
            d_conf = _safe_float(summ.get("confidence_delta"))
            act_ciq = _safe_float(summ.get("active_ciq"))
            ctl_ciq = _safe_float(summ.get("control_ciq"))
            if act_bi and not ctl_bi:
                verdict_en = "Active microstate uniquely triggers bidentate metal chelation"
                headline_en = f"Active deprotonated/tautomer state forms full bidentate metal coordination (Conf delta {_fmt_num(d_conf, 3, True)}; Agro-CIQ {_fmt_num(act_ciq, 3)} vs {_fmt_num(ctl_ciq, 3)})."
                actions.append("Lock this active microstate SDF as the input for all downstream docking, mutation scans, and analog design; do not use the neutral control tautomer.")
                actions.append("Preserve the bidentate chelating pharmacophore and tune pKa into the physiological intracellular deprotonation window.")
            elif act_bi and ctl_bi:
                verdict_en = "Both microstates show metal chelation propensity"
                headline_en = f"Both states reach bidentate chelation (Conf delta {_fmt_num(d_conf, 3, True)}); prioritize the dominant solution species at assay pH."
                actions.append("Verify dominant solution speciation at assay pH via pKa measurement/calculation and protect the chelating motif.")
            else:
                verdict_en = "No canonical bidentate metal chelation detected"
                headline_en = f"Neither state triggered bidentate chelation (DeltaConf = {_fmt_num(d_conf, 3, True)}); check receptor metal cofactor retention or sampling pose."
                actions.append("Confirm HETATM coordinates and formal charges for Fe2+/Co2+/Mg2+/Zn2+ in the receptor PDB; if non-metalloenzyme, optimize conventional H-bond/hydrophobic contacts.")
            boundaries.append("Metal-coordinating residues (e.g., HPPD His/Glu triad) must NOT be treated as neutral Ala controls—their mutation directly abolishes catalytic metal binding.")
            cross_links.append({"label": "Run Resistance Scan with Active Microstate ->", "href": "/agrodock/mutation"})
            return {"headline_zh": headline_en, "verdict_zh": verdict_en, "action_items": actions, "boundaries_zh": boundaries, "cross_links": cross_links}

        if p == "covalent":
            nac_ready = bool(summ.get("covalent_nac_ready"))
            pre_ready = bool(summ.get("pre_reactive_nac_ready"))
            warhead = bool(summ.get("warhead_present"))
            nuc = str(summ.get("best_nucleophile") or "—")
            dist = _safe_float(summ.get("d_nuc_elec_A"))
            ang = _safe_float(summ.get("attack_angle_deg"))
            if nac_ready or pre_ready:
                verdict_en = _MECH_VERDICT_EN["covalent_nac_ready" if nac_ready else "pre_reactive_nac_ready"]
                headline_en = f"Electrophilic warhead aligns with nucleophile {nuc} (d={_fmt_num(dist, 2)} A, angle={_fmt_num(ang, 1)} deg), satisfying pre-reaction NAC criteria."
                actions.append(f"Design time-dependent inhibition kinetics (k_inact / K_I) and intact-protein/peptide LC-MS/MS adduct confirmation targeting {nuc}.")
                actions.append("Balance intrinsic warhead electrophilicity against reversible recognition affinity, and counter-screen against off-target serine hydrolases or GSH.")
            elif warhead:
                verdict_en = "Electrophilic warhead present, outside strict NAC threshold"
                headline_en = f"Reactive warhead detected, but current pose to {nuc} (d={_fmt_num(dist, 2)} A) misses the strict covalent NAC window."
                actions.append("Adjust linker length or dihedral geometry to bring the electrophile within <= 4.2 A along the nucleophilic trajectory, or re-run under Standard/Pro co-folding.")
            else:
                verdict_en = _MECH_VERDICT_EN["pass_no_covalent_claim"]
                headline_en = "No canonical covalent warhead detected; evaluate as a reversible non-covalent inhibitor."
                actions.append("Proceed with standard competitive Ki kinetics and reversible resistance-mutation risk profiling.")
            boundaries.append("NAC geometry evaluates pre-reaction proximity rather than transition-state covalent bond activation barriers (ddG++). Confirm covalent labeling via MS or time-dependent assays.")
            cross_links.append({"label": "Assess Catalytic Pocket Mutation Risk ->", "href": "/agrodock/mutation"})
            return {"headline_zh": headline_en, "verdict_zh": verdict_en, "action_items": actions, "boundaries_zh": boundaries, "cross_links": cross_links}

        mech = str(summ.get("mechanism_classification") or "unknown")
        verdict_en = _MECH_VERDICT_EN.get(mech, mech)
        soms = list((payload.get("cyp_metabolism_som") or {}).get("top_som_atoms") or [])
        fe_dist = _safe_float(summ.get("heme_fe_coord_dist_A"))
        if not summ.get("heme_present"):
            headline_en = "No Heme cofactor detected in receptor PDB; CYP450 SOM analysis cannot run."
            actions.append("Upload a CYP450 / CYP51 PDB containing intact HEM HETATM coordinates.")
        elif mech in ("heme_iron_inhibitor", "mechanism_based_heme_inhibitor"):
            headline_en = f"Classified as '{verdict_en}' (Fe distance {_fmt_num(fe_dist, 2)} A), blocking heme catalysis via axial coordination or MBI."
            actions.append("If targeting fungal CYP51, inspect common azole-resistance mutations (e.g., Y137F / G476S) in the Mutation Scan module.")
            actions.append("If targeting detoxification or mammalian P450s, evaluate PBO-like synergist utility versus potential off-target mammalian CYP inhibition.")
        elif mech in ("high_metabolic_som_liability", "moderate_metabolic_som_liability"):
            top_desc = [
                f"Atom#{a.get('atom_idx', '?')}({a.get('element', '?')}, d_Fe={_fmt_num(a.get('d_fe_A'), 2)} A, {_SOM_CLASS_EN.get(str(a.get('som_class') or ''), str(a.get('som_class') or 'Labile Site'))})"
                for a in soms[:2]
            ]
            som_str = "; ".join(top_desc) if top_desc else "oxidatively labile atoms inside the heme window"
            headline_en = f"Metabolic soft-spot liability detected ({verdict_en}): {som_str}."
            actions.append(f"Metabolic blocking strategy: introduce fluorination, ortho steric shielding, cyclopropyl replacement, or stable heterocycles around top soft spots ({som_str}).")
            actions.append("Field NTSR verification: co-apply with a CYP450 inhibitor (e.g., piperonyl butoxide, PBO) in resistant pest/weed bioassays—synergistic potency recovery confirms CYP-mediated NTSR.")
        else:
            headline_en = f"Classified as '{verdict_en}'; sampled ligand pose lies predominantly outside the heme oxidation window."
            actions.append("Direct CYP450 oxidation risk appears low in this pose; if field NTSR persists, profile other CYP isoforms, GSTs, esterases, or ABC efflux transporters.")
        boundaries.append("CYP450 SOM relies on static Fe-distance windows and bond lability; real metabolic clearance depends on isoform expression, water channels, and substrate dynamics—confirm with microsome stability or PBO bioassays.")
        cross_links.append({"label": "Check Target-Site Resistance Mutations (TSR) ->", "href": "/agrodock/mutation"})
        return {"headline_zh": headline_en, "verdict_zh": verdict_en, "action_items": actions, "boundaries_zh": boundaries, "cross_links": cross_links}

    if p == "selectivity":
        verdict = str(summ.get("verdict") or "unavailable")
        verdict_zh = _MECH_VERDICT_ZH.get(verdict, verdict)
        cal_ddg = _safe_float(summ.get("calibrated_selectivity_kcal"))
        raw_ddg = _safe_float(summ.get("ddg_selectivity_kcal"))
        rel_warn = summ.get("reliability_warning")
        is_mem = bool(summ.get("is_membrane_env"))

        if rel_warn:
            headline_zh = f"选择性判定为「{verdict_zh}」，但存在单侧构象质量预警，建议切换 Standard/Pro 复核后再定论。"
            actions.append("由于至少一侧受体存在构象拒收或强冲突，原始 MM/GBSA 差值可能被刚性碰撞虚高放大，优先采信校准选择性 ΔΔG 并启用共折叠复核。")
        elif verdict == "favorable_target_selectivity":
            headline_zh = f"靶标选择性优势明确（校准 ΔΔG = {_fmt_num(cal_ddg, 2, True)} kcal/mol），支持推进安全窗口实验确认。"
            actions.append("优先针对非靶标同源物开展体外蛋白结合或靶标酶活抑制 IC50 对比，验证选择性倍数是否符合田间/生态安全阈值。")
            actions.append("进入抗药性扫描前，建议结合靶标与非靶标口袋序列比对，识别决定种属差异的关键非保守残基，防范抗性突变同步抹平选择性。")
        elif verdict == "off_target_safety_warning":
            headline_zh = f"检测到脱靶风险预警（校准 ΔΔG = {_fmt_num(cal_ddg, 2, True)} kcal/mol），非靶标亲和力偏高。"
            actions.append("暂缓直接按原结构推进田间药效或毒性试验；建议对比靶标与非靶标 Pocket 差异位点，在差异氨基酸处引入体积位阻或极性氢键分化基团。")
        else:
            headline_zh = f"靶标与非靶标亲和力差距有限（校准 ΔΔG = {_fmt_num(cal_ddg, 2, True)} kcal/mol），需要进一步拉大选择窗口。"
            actions.append("比对靶标与非靶标残基差异，围绕非保守残基设计定向修饰衍生物，并避免仅在高度保守的催化锚点一侧盲目增效。")

        boundaries.append(
            f"当前采用{'跨膜低介电模型 (ε=4.0)' if is_mem else '水相溶剂模型 (ε=78.5)'}；MM/GBSA 原始差值（{_fmt_num(raw_ddg, 2, True)} kcal/mol）未包含体内吸收分布代谢及叶面渗透差异，不能直接等同于急性毒理 LD50 比值。"
        )
        cross_links.append({"label": "评估关键靶标位点抗药性风险 →", "href": "/agrodock/mutation"})
        return {
            "headline_zh": headline_zh,
            "verdict_zh": verdict_zh,
            "action_items": actions,
            "boundaries_zh": boundaries,
            "cross_links": cross_links,
        }

    if p == "microstate":
        act_bi = bool(summ.get("active_bidentate_chelation"))
        ctl_bi = bool(summ.get("control_bidentate_chelation"))
        d_conf = _safe_float(summ.get("confidence_delta"))
        act_ciq = _safe_float(summ.get("active_ciq"))
        ctl_ciq = _safe_float(summ.get("control_ciq"))

        if act_bi and not ctl_bi:
            verdict_zh = "✓ 活性微态精准触发双齿金属螯合（对照态缺失）"
            headline_zh = (
                f"活性去质子化/互变异构体形成完整双齿金属螯合，置信度净增 {_fmt_num(d_conf, 3, True)}（Agro-CIQ {_fmt_num(act_ciq, 3)} vs {_fmt_num(ctl_ciq, 3)}）。"
            )
            actions.append("所有后续分子对接、抗药性突变扫描与衍生化设计，均须锁定该活性微态 SDF 作为输入结构，严禁使用中性未解离对照态。")
            actions.append("先导化合物优化中务必保留负责双齿螯合金属离子的药效团骨架，重点将 pKa 调控在植物/病菌胞内环境易于去质子化的区间。")
        elif act_bi and ctl_bi:
            verdict_zh = "双微态均检测到金属螯合倾向"
            headline_zh = f"活性与对照微态均可形成双齿螯合，Confidence 差值为 {_fmt_num(d_conf, 3, True)}，建议结合溶液占优势态判断。"
            actions.append("根据实验体系 pH 与量子 pKa 计算确认优势存在微态；在衍生化阶段继续保护双齿螯合核心。")
        else:
            verdict_zh = "未形成典型双齿金属螯合"
            headline_zh = f"两态均未检出双齿金属螯合（ΔConf = {_fmt_num(d_conf, 3, True)}），需检查受体是否保留金属离子或采样姿态是否到达金属中心。"
            actions.append("请核对输入受体 PDB 中的 Fe2+/Co2+/Mg2+/Zn2+ 辅因子 HETATM 坐标与形式电荷是否保留；若确为非金属结合机制，可在常规氢键/疏水网络下优化。")

        boundaries.append("金属配位氨基酸（如 HPPD 的 His/Glu 金属三联体）不可当作普通疏水突变对照组做 Ala 截短，其突变往往直接破坏催化中心导致假阳性失活。")
        cross_links.append({"label": "以正确微态开展抗药性突变扫描 →", "href": "/agrodock/mutation"})
        return {
            "headline_zh": headline_zh,
            "verdict_zh": verdict_zh,
            "action_items": actions,
            "boundaries_zh": boundaries,
            "cross_links": cross_links,
        }

    if p == "covalent":
        nac_ready = bool(summ.get("covalent_nac_ready"))
        pre_ready = bool(summ.get("pre_reactive_nac_ready"))
        warhead = bool(summ.get("warhead_present"))
        nuc = str(summ.get("best_nucleophile") or "—")
        dist = _safe_float(summ.get("d_nuc_elec_A"))
        ang = _safe_float(summ.get("attack_angle_deg"))

        if nac_ready or pre_ready:
            verdict_zh = _MECH_VERDICT_ZH["covalent_nac_ready" if nac_ready else "pre_reactive_nac_ready"]
            headline_zh = f"弹头已对齐亲核锚点 {nuc}（d={_fmt_num(dist, 2)} Å，进攻角={_fmt_num(ang, 1)}°），满足共价反应近攻预备条件。"
            actions.append(f"建议针对亲核残基 {nuc} 设计时间依赖性抑制动力学（k_inact / K_I）测定及完整蛋白/肽段 LC-MS/MS 共价加合物质谱验证。")
            actions.append("在衍生化中平衡弹头亲电反应活性与可逆结合识别亲和力，建议同步评估对其他丝氨酸水解酶或谷胱甘肽（GSH）的非特异共价反应性。")
        elif warhead:
            verdict_zh = "含亲电弹头，但未达硬阈值近攻几何"
            headline_zh = f"检出反应弹头，但当前刚性构象下距催化亲核体（{nuc}，d={_fmt_num(dist, 2)} Å）尚未满足共价近攻窗口。"
            actions.append("建议微调弹头与母核之间的连接臂长度或二面角刚性，将亲电中心进一步拉近催化亲核基团（≤ 4.2 Å 并对齐攻击轨迹）；或开启 Standard/Pro 共折叠考察侧链诱导契合。")
        else:
            verdict_zh = _MECH_VERDICT_ZH["pass_no_covalent_claim"]
            headline_zh = "未检出典型共价亲电弹头，当前复合物按可逆非共价抑制机制进行评估。"
            actions.append("按常规可逆结合模式分析其竞争抑制常数 Ki 及突变抗性风险即可。")

        boundaries.append("近攻几何 NAC 评估的是非共价预反应复合体靠近催化中心的热力学/几何倾向，尚未直接计算共价键生成过渡态能垒（ΔG‡）；确认共价机制须经质谱/时间依赖性试验。")
        cross_links.append({"label": "评估靶标催化口袋突变影响 →", "href": "/agrodock/mutation"})
        return {
            "headline_zh": headline_zh,
            "verdict_zh": verdict_zh,
            "action_items": actions,
            "boundaries_zh": boundaries,
            "cross_links": cross_links,
        }

    # metabolism (CYP450 SOM & NTSR)
    mech = str(summ.get("mechanism_classification") or "unknown")
    verdict_zh = _MECH_VERDICT_ZH.get(mech, mech)
    soms = list((payload.get("cyp_metabolism_som") or {}).get("top_som_atoms") or [])
    fe_dist = _safe_float(summ.get("heme_fe_coord_dist_A"))

    if not summ.get("heme_present"):
        headline_zh = "输入受体中未检出 Heme 血红素辅基，无法执行 CYP450 代谢软点定位。"
        actions.append("请上传保留有完整 HEM 辅因子 HETATM 坐标的 CYP450 / CYP51 受体 PDB 结构。")
    elif mech in ("heme_iron_inhibitor", "mechanism_based_heme_inhibitor"):
        headline_zh = f"判定为「{verdict_zh}」（距 Fe {_fmt_num(fe_dist, 2)} Å），化合物通过直接配位或准不可逆抑制阻断 Heme 催化活性。"
        actions.append("若本受体为农药作用靶标（如真菌 CYP51），该几何表明药效团配位精准，建议进一步使用「抗药性突变扫描」评估靶标常见耐药突变（如 Y137F / G476S）的失锚风险。")
        actions.append("若本受体为害虫/杂草解毒型 P450（或人源代谢酶），需评估其作为代谢抑制增效剂（类似 PBO）的潜能或潜在哺乳动物 CYP450 抑制毒性。")
    elif mech in ("high_metabolic_som_liability", "moderate_metabolic_som_liability"):
        top_desc = []
        for a in soms[:2]:
            cls_zh = _SOM_CLASS_ZH.get(str(a.get("som_class") or ""), str(a.get("som_class") or "易氧化位点"))
            top_desc.append(f"Atom#{a.get('atom_idx', '?')}({a.get('element', '?')}, d_Fe={_fmt_num(a.get('d_fe_A'), 2)} Å, {cls_zh})")
        som_str = "；".join(top_desc) if top_desc else "催化反应窗口内含易氧化碳/杂原子"
        headline_zh = f"检出明确氧化代谢软点风险（{verdict_zh}）：{som_str}。"
        actions.append(f"代谢封闭结构修饰建议：针对 Top 软点（{som_str}）引入氟代、邻位立体阻滞、甲基替换为环丙基或用代谢更稳定的杂环生物电子等排体封堵氧化通路。")
        actions.append("NTSR 抗性田间验证：若该化合物在抗性种群上药效骤降而靶标序列无口袋内突变，建议采用 PBO（胡椒基丁醚）等 CYP450 抑制剂与原药复配生测验证（若增效比恢复则实证为 CYP 介导代谢抗性）。")
    else:
        headline_zh = f"判定为「{verdict_zh}」，当前结合姿态下配体分子主要处于血红素催化反应窗口外。"
        actions.append("当前采样姿态下通过 CYP450 氧化代谢的直接倾向偏低；若仍有疑似 NTSR 田间抗性，建议拓展多构象/其他 CYP 亚型筛查或排查 GST、羧酸酯酶与 ABC 外排泵通路。")

    boundaries.append("CYP450 SOM 基于静态近 Fe 距离窗口与化学键级脆弱性识别，真实代谢速率与半衰期还受特定 CYP 同工酶亚型表达丰度、水分子通道与底物进出动力学影响；建议配合体外微粒体稳定试验或 PBO 增效生测。")
    cross_links.append({"label": "排查靶标口袋内点突变抗性 (TSR) →", "href": "/agrodock/mutation"})
    return {
        "headline_zh": headline_zh,
        "verdict_zh": verdict_zh,
        "action_items": actions,
        "boundaries_zh": boundaries,
        "cross_links": cross_links,
    }


def render_mech_audit_report_markdown(payload: Dict[str, Any], lang: str = "zh") -> str:
    """生成四大物理机制审计的离线 Markdown 报告（支持 zh / en）。"""
    lang_norm = _norm_lang(lang)
    pillar = str(payload.get("pillar") or "")
    if lang_norm == "en":
        pillar_names = {
            "selectivity": "Pillar 1 · Cross-Species Selectivity & Safety Margin",
            "microstate": "Pillar 2 · Protonation Microstate & Metal Chelation",
            "covalent": "Pillar 3 · Covalent Near-Attack Conformation (NAC)",
            "metabolism": "Pillar 4 · CYP450 Soft-Spot Metabolism (SOM / NTSR)",
        }
        guid = build_mech_audit_guidance(pillar, payload, lang="en")
        summ = dict(payload.get("summary") or {})
        lines = [
            f"# AgroDock {pillar_names.get(pillar, pillar)} Physical Audit Report",
            "",
            f"- **Compute Tier**: {payload.get('tier_name') or payload.get('tier', 'standard')}",
            f"- **Verdict**: {guid.get('verdict_zh', '—')}",
            f"- **Executive Summary**: {guid.get('headline_zh', '—')}",
            "",
            "## 1. Key Quantitative Metrics",
            "",
        ]
        for k, v in summ.items():
            if k == "calibration_formula_zh":
                continue
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "## 2. Recommended R&D Decisions & Experimental Follow-Up", ""])
        for i, a in enumerate(guid.get("action_items") or [], 1):
            lines.append(f"{i}. {a}")
        lines.extend(["", "## 3. Physical Applicability Domain Boundaries", ""])
        for b in guid.get("boundaries_zh") or []:
            lines.append(f"- {b}")
        lines.append("")
        return "\n".join(lines)

    pillar_names = {
        "selectivity": "支柱 1 · 跨物种选择性与安全边界",
        "microstate": "支柱 2 · 质子微态与催化金属螯合",
        "covalent": "支柱 3 · 共价近攻催化几何 (NAC)",
        "metabolism": "支柱 4 · CYP450 代谢软点 (SOM / NTSR)",
    }
    guid = payload.get("guidance") or build_mech_audit_guidance(pillar, payload, lang="zh")
    summ = dict(payload.get("summary") or {})
    lines = [
        f"# AgroDock {pillar_names.get(pillar, pillar)} 物理审计报告",
        "",
        f"- **档位**：{payload.get('tier_name') or payload.get('tier', 'standard')}",
        f"- **判定结论**：{guid.get('verdict_zh', '—')}",
        f"- **核心摘要**：{guid.get('headline_zh', '—')}",
        "",
        "## 一、关键量化指标",
        "",
    ]
    for k, v in summ.items():
        if k == "calibration_formula_zh":
            continue
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## 二、下一步研发决策与实验指导", ""])
    for i, a in enumerate(guid.get("action_items") or [], 1):
        lines.append(f"{i}. {a}")
    lines.extend(["", "## 三、物理模型适用域边界", ""])
    for b in guid.get("boundaries_zh") or []:
        lines.append(f"- {b}")
    lines.append("")
    return "\n".join(lines)


def render_mech_audit_report_html(payload: Dict[str, Any], lang: str = "zh") -> str:
    """生成四大物理机制审计的离线 HTML 报告（支持 zh / en）。"""
    esc = html.escape
    lang_norm = _norm_lang(lang)
    pillar = str(payload.get("pillar") or "")
    summ = dict(payload.get("summary") or {})
    metrics_rows = "".join(
        f"<tr><td style='font-family:monospace;font-weight:700;'>{esc(str(k))}</td><td>{esc(str(v))}</td></tr>"
        for k, v in summ.items() if k != "calibration_formula_zh"
    )
    if lang_norm == "en":
        pillar_names = {
            "selectivity": "Pillar 1 · Cross-Species Selectivity & Safety Margin",
            "microstate": "Pillar 2 · Protonation Microstate & Metal Chelation",
            "covalent": "Pillar 3 · Covalent Near-Attack Conformation (NAC)",
            "metabolism": "Pillar 4 · CYP450 Soft-Spot Metabolism (SOM / NTSR)",
        }
        guid = build_mech_audit_guidance(pillar, payload, lang="en")
        actions_li = "".join(f"<li>{esc(str(a))}</li>" for a in (guid.get("action_items") or []))
        bounds_li = "".join(f"<li>{esc(str(b))}</li>" for b in (guid.get("boundaries_zh") or []))
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AgroDock Mechanism Audit Report - {esc(pillar)}</title>
  <style>
    body {{ font-family: Arial, "Helvetica Neue", Helvetica, sans-serif; background:#f8fafc; color:#1e293b; padding:24px; line-height:1.6; }}
    .wrap {{ max-width:960px; margin:0 auto; background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:26px 30px; }}
    h1 {{ margin:0 0 6px 0; font-size:21px; color:#064e3b; }}
    h2 {{ font-size:15px; border-left:4px solid #059669; padding-left:10px; margin:20px 0 8px 0; }}
    .banner {{ background:#ecfdf5; border:1px solid #a7f3d0; border-radius:10px; padding:14px 16px; margin:14px 0; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    td, th {{ padding:8px; border-bottom:1px solid #e2e8f0; text-align:left; }}
    th {{ background:#f1f5f9; }}
    .warn {{ background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:12px 16px; font-size:13px; color:#78350f; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AgroDock {esc(pillar_names.get(pillar, pillar))}</h1>
    <div style="font-size:12px;color:#475569;">Tier: {esc(str(payload.get('tier_name') or payload.get('tier', 'standard')))} · Verdict: {esc(str(guid.get('verdict_zh', '')))}</div>
    <div class="banner"><strong>Executive Decision: </strong>{esc(str(guid.get('headline_zh', '')))}</div>
    <h2>1. Quantitative Audit Metrics</h2>
    <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metrics_rows}</tbody></table>
    <h2>2. R&amp;D Decisions &amp; Experimental Guidance</h2>
    <ol>{actions_li}</ol>
    <h2>3. Applicability Domain Boundaries</h2>
    <div class="warn"><ul>{bounds_li}</ul></div>
  </div>
</body>
</html>"""

    pillar_names = {
        "selectivity": "支柱 1 · 跨物种选择性与安全边界",
        "microstate": "支柱 2 · 质子微态与催化金属螯合",
        "covalent": "支柱 3 · 共价近攻催化几何 (NAC)",
        "metabolism": "支柱 4 · CYP450 代谢软点 (SOM / NTSR)",
    }
    guid = payload.get("guidance") or build_mech_audit_guidance(pillar, payload, lang="zh")
    actions_li = "".join(f"<li>{esc(str(a))}</li>" for a in (guid.get("action_items") or []))
    bounds_li = "".join(f"<li>{esc(str(b))}</li>" for b in (guid.get("boundaries_zh") or []))
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>AgroDock 机制审计报告 - {esc(pillar)}</title>
  <style>
    body {{ font-family: "PingFang SC", "Microsoft YaHei", Arial, sans-serif; background:#f8fafc; color:#1e293b; padding:24px; line-height:1.6; }}
    .wrap {{ max-width:960px; margin:0 auto; background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:26px 30px; }}
    h1 {{ margin:0 0 6px 0; font-size:21px; color:#064e3b; }}
    h2 {{ font-size:15px; border-left:4px solid #059669; padding-left:10px; margin:20px 0 8px 0; }}
    .banner {{ background:#ecfdf5; border:1px solid #a7f3d0; border-radius:10px; padding:14px 16px; margin:14px 0; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    td, th {{ padding:8px; border-bottom:1px solid #e2e8f0; text-align:left; }}
    th {{ background:#f1f5f9; }}
    .warn {{ background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:12px 16px; font-size:13px; color:#78350f; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AgroDock {esc(pillar_names.get(pillar, pillar))}</h1>
    <div style="font-size:12px;color:#475569;">档位：{esc(str(payload.get('tier_name') or payload.get('tier', 'standard')))} · 判定：{esc(str(guid.get('verdict_zh', '')))}</div>
    <div class="banner"><strong>核心结论：</strong>{esc(str(guid.get('headline_zh', '')))}</div>
    <h2>一、定量审计指标</h2>
    <table><thead><tr><th>指标</th><th>测定值</th></tr></thead><tbody>{metrics_rows}</tbody></table>
    <h2>二、研发决策与实验指导</h2>
    <ol>{actions_li}</ol>
    <h2>三、模型适用域边界</h2>
    <div class="warn"><ul>{bounds_li}</ul></div>
  </div>
</body>
</html>"""
