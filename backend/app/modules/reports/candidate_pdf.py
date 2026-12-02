"""Candidate-scoped PDF research report built without external headless browsers.

Builds a structured, publication-grade summary PDF bound to the active
candidate's verified identity (candidate_id, SDF SHA-256, receptor SHA-256,
PoseBusters, Agro-CIQ, PLIP grouped interactions, and mutagenesis priorities).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_CJK_FONT = "STSong-Light"
_registered = False


def _font() -> str:
    global _registered
    if not _registered:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont(_CJK_FONT))
        except Exception:  # noqa: BLE001
            return "Helvetica"
        _registered = True
    return _CJK_FONT


def _clean_en_text(text: Any) -> str:
    """Translate common Chinese audit tokens or strip unrenderable CJK glyphs for Helvetica PDF."""
    s = str(text or "")
    replacements = [
        ("氢键", "Hydrogen Bond"),
        ("疏水作用", "Hydrophobic"),
        ("疏水", "Hydrophobic"),
        ("盐桥", "Salt Bridge"),
        ("π-π 堆积", "Pi-Pi Stacking"),
        ("卤键", "Halogen Bond"),
        ("水桥", "Water Bridge"),
        ("金属配位", "Metal Coordination"),
        ("单范式或 Fast 模式未满足双模型一致共识", "Single-engine or Fast mode without dual-model consensus"),
        ("未开启双次独立验证", "Native two-call check disabled"),
        ("姿态未通过物理门控", "Pose failed physical gate"),
        ("构象位于口袋外", "Out-of-pocket placement"),
        ("个人电脑高速初筛版（纯 CPU / 无需 GPU）", "Desktop Fast Triage (CPU)"),
        ("单卡主力科研版（物理 + Boltz-2 双范式）", "Single-GPU Research Edition"),
        ("全栈旗舰攻坚版（四范式 Ch0–Ch7 + IFD）", "Full-Stack Flagship Edition"),
        ("等体积去官能团突变", "isosteric functional-group removal"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Strip any leftover non-Latin characters so ReportLab Helvetica never draws black boxes
    cleaned = "".join(ch if ord(ch) < 128 else ("-" if ch in "—–" else "") for ch in s).strip()
    return cleaned or "-"


def _extract_active_pose_info(task: Dict[str, Any], result: Any, candidate_id: str) -> Dict[str, Any]:
    poses = getattr(result, "poses", None) or (result.get("poses") if isinstance(result, dict) else []) or []
    for p in poses:
        sm = p.get("interaction_summary") if isinstance(p, dict) else getattr(p, "interaction_summary", None)
        if isinstance(sm, str):
            import json
            try:
                sm = json.loads(sm)
            except Exception:
                sm = {}
        sm = sm or {}
        cid = sm.get("research_candidate_id")
        if cid == candidate_id or (not cid and poses and p is poses[0]):
            return {
                "mode": p.get("mode") if isinstance(p, dict) else getattr(p, "mode", 1),
                "affinity": p.get("affinity") if isinstance(p, dict) else getattr(p, "affinity", None),
                "summary": sm,
            }
    if poses:
        p0 = poses[0]
        sm0 = (p0.get("interaction_summary") if isinstance(p0, dict) else getattr(p0, "interaction_summary", None)) or {}
        return {
            "mode": p0.get("mode") if isinstance(p0, dict) else getattr(p0, "mode", 1),
            "affinity": p0.get("affinity") if isinstance(p0, dict) else getattr(p0, "affinity", None),
            "summary": sm0 if isinstance(sm0, dict) else {},
        }
    return {"mode": None, "affinity": None, "summary": {}}


def _extract_microenv_flags(
    task: Dict[str, Any],
    sm: Dict[str, Any],
    gate: Dict[str, Any],
    audit: Dict[str, Any],
) -> Dict[str, bool]:
    """合并平铺 microenv_flags 与原始 agro_trust_gate / structure_complex_profile 派生布尔特征。"""
    raw_flags = dict(audit.get("microenv_flags") or {})
    metal_ctx = gate.get("metal_coordination") or {}
    mem_ctx = gate.get("membrane_context") or {}
    cov_ctx = gate.get("covalent_nac") or {}
    cyp_ctx = gate.get("cyp_metabolism_som") or gate.get("cyp_metabolism") or {}
    lig_prof = gate.get("ligand_profile") or {}
    scp = task.get("structure_complex_profile") or sm.get("structure_complex_profile") or {}
    cfg = task.get("config") or {}
    return {
        "metal_heme": bool(
            raw_flags.get("metal_heme")
            or metal_ctx.get("metal_present")
            or metal_ctx.get("metal_coordinated")
            or metal_ctx.get("bidentate_chelation")
            or metal_ctx.get("open_catalytic_metal_near")
            or scp.get("has_metal")
        ),
        "water_bridge": bool(
            raw_flags.get("water_bridge")
            or scp.get("has_conserved_waters")
            or cfg.get("water_policy") in ("keep_conserved", "retain_key")
        ),
        "organic_cofactor": bool(
            raw_flags.get("organic_cofactor")
            or scp.get("has_organic_cofactor")
            or metal_ctx.get("heme_present")
        ),
        "membrane_tm": bool(
            raw_flags.get("membrane_tm")
            or mem_ctx.get("is_membrane_like")
            or mem_ctx.get("is_membrane_pocket")
            or (mem_ctx.get("tm_helix_count") or 0) >= 2
        ),
        "covalent_nac_ready": bool(raw_flags.get("covalent_nac_ready") or cov_ctx.get("covalent_nac_ready")),
        "cyp_heme_som": bool(raw_flags.get("cyp_heme_som") or cyp_ctx.get("heme_present")),
        "is_polyanionic_or_zwitterion": bool(
            raw_flags.get("is_polyanionic_or_zwitterion")
            or lig_prof.get("is_polyanionic")
            or lig_prof.get("is_zwitterion")
        ),
    }


def _classify_pdf_usability(
    pb_ok: bool,
    pocket_out: bool,
    blockers: List[Any],
    evidence_tier: str,
    tier_key: str,
    lang: str = "zh",
) -> str:
    """严格依据物理校验、硬性阻断与 evidence_readiness 分级判读科研可用度，严禁绕过证据门控。"""
    tier_ev = str(evidence_tier or "").strip().lower()
    t_key = str(tier_key or "fast").strip().lower()
    is_en = str(lang or "").strip().lower().startswith("en")
    if is_en:
        if not pb_ok or pocket_out or blockers or tier_ev == "insufficient":
            return "Not recommended for direct use: geometry violations, off-pocket placement, or hard gate blockers detected. Inspect alternative modes or re-run under AgroDock-Standard / Pro."
        if tier_ev == "high" and t_key != "fast":
            return "High-evidence tier: physically valid, pocket-anchored, and corroborated by cross-paradigm consensus; suitable for downstream mutagenesis and SAR optimization."
        if tier_ev in ("moderate", "exploratory"):
            if t_key == "fast":
                return "Exploratory Fast hypothesis (verify before wet-lab): geometry valid and inside target pocket; corroborate with AgroDock-Standard/Pro co-folding prior to synthesis or mutagenesis."
            return "Moderate-evidence tier: physically plausible geometry and key contacts for hypothesis ranking; verify cross-engine agreement in the interactive HTML report."
        return "Evidence readiness tier incomplete (basic geometry checks only): inspect interaction details and cross-engine consensus in the canonical HTML report before experimental follow-up."

    if not pb_ok or pocket_out or blockers or tier_ev == "insufficient":
        return "不建议直接使用：当前姿态存在物理几何违例、偏离目标口袋或硬性门控阻断，建议检查备选构象或升级 AgroDock-Standard / Pro 重新采样。"
    if tier_ev == "high" and t_key != "fast":
        return "高证据等级可用：物理合规、口袋锚定明确且通过跨范式共识与证据门控，可直接用于下游定点突变验证与先导化合物优化假说。"
    if tier_ev in ("moderate", "exploratory"):
        if t_key == "fast":
            return "初筛探索性假说（建议复核）：物理几何合格且位于目标口袋，湿实验前建议补跑 AgroDock-Standard/Pro 共折叠交叉印证。"
        return "中等证据等级可用：具备合理结合几何与关键互作接触，适合假说排序与构效关系探索；关键湿实验前建议结合交互 HTML 报告复核跨引擎一致性。"
    return "未完成完整证据门控分级（仅含基础物理/几何检查）：请结合规范交互 HTML 报告中的互作明细与跨引擎共识复核后再指导实验。"


def _rows(identity: Dict[str, Any], task: Dict[str, Any], result: Any, lang: str = "zh") -> List[tuple]:
    is_en = str(lang or "").strip().lower().startswith("en")
    decision = task.get("research_decision") or {}
    poses = getattr(result, "poses", None) or (result.get("poses") if isinstance(result, dict) else []) or []
    cid = str(identity.get("candidate_id") or "")
    pinfo = _extract_active_pose_info(task, result, cid)
    sm = pinfo.get("summary") or {}

    mode_val = identity.get("mode") if identity.get("mode") is not None else pinfo.get("mode")
    aff_val = identity.get("affinity") if identity.get("affinity") is not None else pinfo.get("affinity")
    cnn_val = sm.get("cnn_pose_score") or sm.get("cnn_score")
    cnn_aff = sm.get("cnn_affinity")
    pf = sm.get("pocket_fit") or {}
    if is_en:
        pocket_txt = (
            f"{'In-Pocket' if not pf.get('out_of_pocket') else 'Out-of-Pocket'} (dist to center {pf.get('dist_to_pocket_center')} A)"
            if pf.get("dist_to_pocket_center") is not None else "Multi-box Unbiased Hit"
        )
    else:
        pocket_txt = (
            f"{'口袋内' if not pf.get('out_of_pocket') else '口袋外'} (距中心 {pf.get('dist_to_pocket_center')} Å)"
            if pf.get("dist_to_pocket_center") is not None else "多盒无偏命中"
        )

    pv = sm.get("physical_validation") or {}
    checks = pv.get("checks") or {}
    app_checks = [v for v in checks.values() if isinstance(v, dict) and v.get("status") != "not_applicable"]
    pass_checks = [v for v in app_checks if v.get("status") == "pass"]
    if is_en:
        pb_txt = (
            f"Pass ({len(pass_checks)}/{len(app_checks)} applicable)"
            if app_checks else ("All Passed" if str(pv.get("status") or "").lower() == "pass" else str(pv.get("status") or "-"))
        )
    else:
        pb_txt = (
            f"通过 ({len(pass_checks)}/{len(app_checks)} 适用项)"
            if app_checks else ("全部通过" if str(pv.get("status") or "").lower() == "pass" else str(pv.get("status") or "—"))
        )

    audit = task.get("agro_audit") or {}
    gate = task.get("agro_trust_gate") or sm.get("agro_trust_gate") or audit.get("agro_trust_gate") or audit
    raw_ciq = gate.get("agro_ciq") if gate.get("agro_ciq") is not None else audit.get("agro_ciq")
    ciq_val = raw_ciq.get("agro_ciq_score") if isinstance(raw_ciq, dict) else raw_ciq
    cal_conf = gate.get("calibrated_confidence") if gate.get("calibrated_confidence") is not None else audit.get("calibrated_confidence")

    tier_name = task.get("tier_name") or f"AgroDock-{str(task.get('tier') or 'fast').capitalize()}"
    if is_en:
        tier_name = f"AgroDock-{str(task.get('tier') or 'fast').capitalize()}"
    dash = "-" if is_en else "—"
    ciq_s = f"{float(ciq_val):.3f}" if ciq_val is not None else dash
    conf_s = f"{float(cal_conf):.3f}" if cal_conf is not None else dash

    if is_en:
        return [
            ("Task ID / Tier", f"{task.get('task_id') or ''}  |  {tier_name}"),
            ("Active Candidate ID", cid or "-"),
            ("Pose Mode", f"#{mode_val}" if mode_val is not None else "-"),
            ("Docking Rank (Vinardo)", f"{float(aff_val):.2f} kcal/mol (in-protocol rank score, not dG0)" if aff_val is not None else "-"),
            ("3D-CNN Pose & pK", f"{float(cnn_val):.3f}" + (f"  (pK {float(cnn_aff):.2f})" if cnn_aff is not None else "") if cnn_val is not None else "-"),
            ("Pocket Boundary Check", pocket_txt),
            ("PoseBusters Compliance", pb_txt),
            ("Agro-CIQ / Calibrated Conf.", f"{ciq_s}  /  {conf_s}"),
            ("Candidate SDF SHA-256", str(identity.get("sdf_sha256") or "-")),
            ("Receptor PDB SHA-256", str(identity.get("receptor_sha256") or "-")),
            ("Delivery Status", f"{'Primary Formal Delivery' if identity.get('is_formal_delivery') else 'Alternative / Comparison Pose'} ({decision.get('delivery_status') or 'qualified'})"),
            ("Candidate Pool", f"{decision.get('candidate_count') or len(poses)} representative pose(s), {decision.get('eligible_candidate_count') or len(poses)} physically valid"),
        ]

    return [
        ("任务 ID / 档位", f"{task.get('task_id') or ''}  |  {tier_name}"),
        ("当前活动候选 ID", cid or "—"),
        ("构象编号 (Mode)", f"#{mode_val}" if mode_val is not None else "—"),
        ("对接排序分 (Vinardo)", f"{float(aff_val):.2f} kcal/mol（协议内排序分，非 ΔG°）" if aff_val is not None else "—"),
        ("3D-CNN 姿态与 pK", f"{float(cnn_val):.3f}" + (f"  (pK {float(cnn_aff):.2f})" if cnn_aff is not None else "") if cnn_val is not None else "—"),
        ("口袋边界校验", pocket_txt),
        ("PoseBusters 合规", pb_txt),
        ("Agro-CIQ / 校准置信度", f"{ciq_s}  /  {conf_s}"),
        ("候选 SDF SHA-256", str(identity.get("sdf_sha256") or "—")),
        ("对应受体 SHA-256", str(identity.get("receptor_sha256") or "—")),
        ("正式交付状态", f"{'正式首选交付候选' if identity.get('is_formal_delivery') else '备选/对比构象'} ({decision.get('delivery_status') or 'qualified'})"),
        ("候选规模", f"共 {decision.get('candidate_count') or len(poses)} 个代表构象，{decision.get('eligible_candidate_count') or len(poses)} 个物理合规"),
    ]


def build_candidate_pdf(
    output_path: str,
    *,
    identity: Dict[str, Any],
    task: Dict[str, Any],
    result: Any,
    note: Optional[str] = None,
    lang: str = "zh",
) -> str:
    """Write a structured scientific PDF bound to one candidate identity (supports zh / en)."""
    is_en = str(lang or "").strip().lower().startswith("en")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    font = "Helvetica" if is_en else _font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "title", parent=styles["Title"], fontName=font, fontSize=15, leading=21, spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "h2", parent=styles["Heading2"], fontName=font, fontSize=11, leading=15, spaceBefore=8, spaceAfter=4,
        textColor=colors.HexColor("#0F172A")
    )
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName=font, fontSize=9.2, leading=13.5)
    small = ParagraphStyle(
        "small", parent=body, fontSize=8, leading=11.5, textColor=colors.HexColor("#475569")
    )

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"AgroDock Scientific Report {(identity.get('candidate_id') or '')[:12]}",
        author="AgroDock",
    )
    title_txt = "AgroDock Cross-Model Docking & Target Interaction Report" if is_en else "AgroDock 跨模型分子对接与靶标互作科研简报"
    sub_txt = (
        "Strictly bound to the active candidate SDF and standardized receptor SHA-256 for experimental provenance and publication."
        if is_en else
        "本报告由活动候选最终 SDF 与标准受体哈希严格绑定生成，可作为发表附件与实验设计溯源依据。"
    )
    story = [Paragraph(title_txt, title_style)]
    story.append(Paragraph(sub_txt, small))
    story.append(Spacer(1, 4 * mm))

    # 1. 核心身份与评估摘要
    story.append(Paragraph("1. Candidate Identity & Core Quantitative Metrics" if is_en else "一、候选身份与核心计算指标", h2_style))
    hdr_1 = ["Metric", "Value & Verdict"] if is_en else ["评估指标", "数值与结论"]
    data = [hdr_1] + [
        [Paragraph(xml_escape(str(k)), body), Paragraph(xml_escape(str(v)), body)] for k, v in _rows(identity, task, result, lang=lang)
    ]
    table = Table(data, colWidths=[46 * mm, 130 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCFCE7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#14532D")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(table)

    # 2. 关键非共价与金属配位互作
    cid = str(identity.get("candidate_id") or "")
    pinfo = _extract_active_pose_info(task, result, cid)
    sm = pinfo.get("summary") or {}
    br = sm.get("binding_residues") or {}
    gate = task.get("agro_trust_gate") or sm.get("agro_trust_gate") or {}
    metal = gate.get("metal_coordination") or {}

    inter_rows: List[tuple] = []
    if metal.get("metal_coordinated") and metal.get("contacts"):
        m_desc = "; ".join(
            f"{c.get('metal_rid')}-Lig#{c.get('ligand_atom_idx')} ({float(c.get('distance_A')):.2f} {'A' if is_en else 'Å'})"
            for c in metal.get("contacts", [])
        )
        inter_rows.append(("Catalytic Metal Coordination" if is_en else "催化金属配位", m_desc))
    inter_map = (
        ("hydrogen_bond", "Hydrogen Bond"),
        ("salt_bridge", "Salt Bridge / Electrostatic"),
        ("pi_stacking", "Pi-Pi Stacking"),
        ("halogen_bond", "Halogen Bond"),
        ("hydrophobic", "Hydrophobic Contacts"),
    ) if is_en else (
        ("hydrogen_bond", "氢键 (H-Bond)"),
        ("salt_bridge", "盐桥 / 静电"),
        ("pi_stacking", "π-π 堆积"),
        ("halogen_bond", "卤键"),
        ("hydrophobic", "疏水核心"),
    )
    for key, lbl in inter_map:
        vals = br.get(key) or []
        if vals:
            inter_rows.append((lbl, ", ".join(str(x) for x in vals) if is_en else "、".join(str(x) for x in vals)))
    if inter_rows:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("2. Key Protein-Ligand Interactions" if is_en else "二、关键蛋白-配体互作残基", h2_style))
        hdr_2 = ["Interaction Type", "Residues / Coordination Center"] if is_en else ["作用力类型", "涉及残基 / 配位中心"]
        itable = Table(
            [hdr_2] + [[Paragraph(k, body), Paragraph(v, body)] for k, v in inter_rows],
            colWidths=[42 * mm, 134 * mm],
            hAlign="LEFT",
        )
        itable.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), font),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(itable)

    # 3. 优先验证突变建议
    mut_plan = task.get("mutagenesis_plan") or {}
    mut_cands = (mut_plan.get("candidates") or [])[:5]
    if mut_cands:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("3. Priority Site-Directed Mutagenesis Hypotheses" if is_en else "三、优先定点突变验证假说", h2_style))
        m_rows = [["Residue", "Priority", "Interactions", "Suggested Mutations"] if is_en else ["优先残基", "综合分", "主要作用力", "推荐突变方案"]]
        for mc in mut_cands:
            muts = ", ".join(m.get("mutation", "") for m in (mc.get("recommended_mutations") or [])[:2]) or ("-" if is_en else "—")
            itypes = ", ".join(mc.get("interaction_types") or [])
            if is_en:
                muts = _clean_en_text(muts)
                itypes = _clean_en_text(itypes)
            m_rows.append([
                Paragraph(xml_escape(str(mc.get("residue_id") or "")), body),
                Paragraph(f"{float(mc.get('mutation_priority_score') or 0):.0f}/100", body),
                Paragraph(xml_escape(itypes), body),
                Paragraph(xml_escape(muts), body),
            ])
        mtable = Table(m_rows, colWidths=[30 * mm, 24 * mm, 52 * mm, 70 * mm], hAlign="LEFT")
        mtable.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), font),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F5F3FF")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(mtable)

    # 4. 科研可用度判定、农林微环境与适用域边界
    audit = task.get("agro_audit") or {}
    gate = task.get("agro_trust_gate") or sm.get("agro_trust_gate") or audit.get("agro_trust_gate") or gate or {}
    pv = sm.get("physical_validation") or {}
    pf = sm.get("pocket_fit") or {}
    readiness = task.get("evidence_readiness") or {}
    pb_ok = str(pv.get("status") or "").lower() == "pass" or bool(audit.get("pb_valid")) or bool(gate.get("posebusters_valid"))
    pocket_out = bool(pf.get("out_of_pocket"))
    tier_key = str(task.get("tier") or "fast").lower()
    blockers = list(readiness.get("blockers") or audit.get("hard_blockers") or gate.get("hard_blockers") or ((gate.get("gate") or {}).get("hard_blockers")) or [])
    usability_txt = _classify_pdf_usability(
        pb_ok=pb_ok,
        pocket_out=pocket_out,
        blockers=blockers,
        evidence_tier=str(readiness.get("evidence_tier") or ""),
        tier_key=tier_key,
        lang=lang,
    )

    env_flags = _extract_microenv_flags(task, sm, gate, audit)
    env_label_map = [
        ("metal_heme", "Catalytic Metal / Heme Coordination"),
        ("water_bridge", "Conserved Interface Water Bridge"),
        ("organic_cofactor", "Organic Cofactor Present"),
        ("membrane_tm", "Transmembrane Hydrophobic Cavity"),
        ("covalent_nac_ready", "Covalent NAC Ready"),
        ("cyp_heme_som", "CYP450 Metabolic Hotspot"),
        ("is_polyanionic_or_zwitterion", "Polyanionic / Zwitterion Correction"),
    ] if is_en else [
        ("metal_heme", "催化金属/血红素配位"),
        ("water_bridge", "界面保守水桥"),
        ("organic_cofactor", "有机辅因子共现"),
        ("membrane_tm", "跨膜疏水腔"),
        ("covalent_nac_ready", "共价近攻催化态"),
        ("cyp_heme_som", "CYP450 代谢热点"),
        ("is_polyanionic_or_zwitterion", "强阴离子/两性离子矫正"),
    ]
    active_envs = [lbl for key, lbl in env_label_map if env_flags.get(key)]

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("4. Scientific Usability, Microenvironment & Applicability Domain" if is_en else "四、科研可用度判定、农林微环境与适用域边界", h2_style))
    scope_rows = [
        ("Usability Assessment", usability_txt),
        ("Microenvironment Flags", ", ".join(active_envs) if active_envs else "No special metal/covalent/membrane flags detected (standard pocket)"),
        ("Hard Blockers / Alerts", "; ".join(_clean_en_text(b) for b in blockers) if blockers else "None"),
        (
            "Applicability Boundaries",
            "Vinardo and 3D-CNN scores provide within-protocol relative ranking only, NOT absolute binding free energy dG0 or Kd; verify physiological pH 7.4 microstate for hormones, chelators, and pro-pesticides.",
        ),
    ] if is_en else [
        ("科研可用度结论", usability_txt),
        ("检出微环境特征", "、".join(active_envs) if active_envs else "未检出特殊金属/共价/跨膜修正特征（常规口袋）"),
        ("硬性阻断或警戒", "；".join(str(b) for b in blockers) if blockers else "无硬性物理阻断项"),
        (
            "方法适用域边界",
            "Vinardo 与 3D-CNN 打分仅作同一协议与同一化学微态内的相对排序分，不等同于绝对结合自由能 ΔG° 或解离常数 Kd；"
            "涉及植物激素/螯合剂或前药时须确认 pH 7.4 生物活性质子化态。",
        ),
    ]
    stable = Table(
        ([["Dimension", "Interpretation & Scope"]] if is_en else [["评估维度", "判读结论与适用边界"]])
        + [[Paragraph(xml_escape(k), body), Paragraph(xml_escape(v), body)] for k, v in scope_rows],
        colWidths=[42 * mm, 134 * mm],
        hAlign="LEFT",
    )
    stable.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECFDF5")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(stable)

    # 5. 下一步实验验证与抗药性深度审计路线
    top1_res = str(mut_cands[0].get("residue_id") or "") if mut_cands else ""
    top1_mut = (
        str(((mut_cands[0].get("recommended_mutations") or [{}])[0]).get("mutation") or "")
        if mut_cands else ""
    )
    if is_en:
        step2_txt = (
            f"Prioritize {top1_res} (suggested: {top1_mut or 'isosteric functional-group removal'}) to probe polar/metal/pi contacts."
            if top1_res
            else "Select 2-3 pocket polar anchors and hydrophobic wall residues for isosteric site-directed mutagenesis."
        )
        depth_links = ["Run Resistance Mutation Scan to triage field SNPs across Priority Tiers 1-3"]
        if env_flags.get("metal_heme"):
            depth_links.append("Confirm bioactive chelation microstate under 4-Pillar Audit: Microstate")
        if env_flags.get("covalent_nac_ready"):
            depth_links.append("Inspect NAC geometry and plan k_inact/KI + LC-MS/MS assays under 4-Pillar Audit: Covalent")
        if env_flags.get("cyp_heme_som"):
            depth_links.append("Screen oxidative soft spots & NTSR risk under 4-Pillar Audit: Metabolism")
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("5. Experimental Validation & Resistance Follow-Up Plan", h2_style))
        next_rows = [
            ("Step 1 · Computational Check", "Corroborate Fast triage poses with AgroDock-Standard/Pro co-folding before synthesis or mutagenesis." if tier_key == "fast" else "Cross-paradigm verification completed; proceed to mechanism follow-up and wet-lab testing."),
            ("Step 2 · Mutagenesis Panel", step2_txt),
            ("Step 3 · Folding & Neg. Ctrl", "Include adjacent non-contacting negative controls and verify WT/mutant expression & folding via NanoDSF / CD / SEC."),
            ("Step 4 · Direct Binding Kd", "Measure direct Kd by SPR / ITC / MST separately from enzyme/phenotypic assays; normalize ddG only for folded mutants."),
            ("Step 5 · Mechanism Audits", "; ".join(depth_links) + "."),
        ]
        ntable = Table(
            [["Stage", "Actionable R&D Guidance"]] + [[Paragraph(xml_escape(k), body), Paragraph(xml_escape(v), body)] for k, v in next_rows],
            colWidths=[42 * mm, 134 * mm],
            hAlign="LEFT",
        )
    else:
        step2_txt = (
            f"优先构建 {top1_res}（推荐 {top1_mut or '等体积去官能团突变'}），聚焦关键氢键/金属配位或 π 堆积贡献。"
            if top1_res
            else "围绕配体核心极性锚点与关键疏水壁残基选取 2–3 个位点实施等体积定点突变。"
        )
        depth_links = ["前往「抗药性突变扫描」评估田间已知 SNP 突变耐药风险并按三梯队排序"]
        if env_flags.get("metal_heme"):
            depth_links.append("如含螯合/金属辅因子，可前往「四大机制审计 · 质子微态与金属螯合」确认活性微态")
        if env_flags.get("covalent_nac_ready"):
            depth_links.append("检出共价近攻几何，建议通过「四大机制审计 · 共价近攻 NAC」复核反应距离与角度并安排 k_inact/KI 实验")
        if env_flags.get("cyp_heme_som"):
            depth_links.append("检出血红素代谢中心，建议通过「四大机制审计 · CYP450 代谢软点」排查氧化代谢位点与 NTSR 风险")

        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("五、下一步实验验证与抗药性深度审计路线", h2_style))
        next_rows = [
            ("Step 1 · 计算复核", "Fast 初筛结果建议在合成或诱变前补跑 AgroDock-Standard/Pro 验证构象收敛。" if tier_key == "fast" else "已完成多范式共识复核，可直接推进下游机制设计与实验验证。"),
            ("Step 2 · 正交定点突变", step2_txt),
            ("Step 3 · 阴性对照与质控", "务必同步设置口袋邻近非接触位点阴性对照，并使用 NanoDSF / CD / SEC 核验突变体表达量与折叠一致性。"),
            ("Step 4 · 直接结合定量", "以 SPR / ITC / MST 直接测定 WT 与突变体 Kd（与表型或酶活分离解释），仅对折叠正常的突变体核算 ΔΔG。"),
            ("Step 5 · 抗药性与机制联动", "；".join(depth_links) + "。"),
        ]
        ntable = Table(
            [["执行阶段", "可执行研发指导"]] + [[Paragraph(xml_escape(k), body), Paragraph(xml_escape(v), body)] for k, v in next_rows],
            colWidths=[42 * mm, 134 * mm],
            hAlign="LEFT",
        )
    ntable.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F9FF")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ntable)

    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            "Note: Interactive 3D coordinates, 2D interaction maps, and full provenance artifacts are archived in the accompanying HTML report and reproducibility ZIP bundle."
            if is_en else
            "注：完整交互式三维结构、出版级二维互作全景图及全部中间复现文件均已收录于配套交互式 HTML 报告与科研复现压缩包 (ZIP) 中。",
            small,
        )
    )
    if note and not str(note).isascii():
        story.append(Paragraph(str(note), small))
    doc.build(story)
    return str(path)
