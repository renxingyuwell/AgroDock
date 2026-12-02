'use client';

import { useEffect, useState, useRef } from 'react';
import Link from 'next/link';
import FileUpload from '@/components/FileUpload';
import MoleculeViewer from '@/components/MoleculeViewer';
import { Sparkles, Download, Compass } from 'lucide-react';
import { useI18n } from '@/lib/i18n';
import {
  getAgroProfiles,
  listAgroDemoCases,
  getAgroDemoCaseFile,
  runAgroMechAudit,
  type AgroTierKey,
  type AgroProfilesResponse,
  type AgroMechPillar,
  type AgroDemoCaseItem,
  type AgroMechAuditResponse,
} from '@/lib/api';

const MECH_VERDICT_ZH: Record<string, string> = {
  favorable_target_selectivity: '✓ 对目标靶标选择性优势明显',
  selective_for_target: '✓ 对害虫靶标具高选择性',
  moderate_target_selectivity: '○ 具备一定害虫靶标偏好性',
  weak_or_neutral_selectivity: '⚠️ 靶标与非靶标亲和力接近（选择性窗口偏窄）',
  comparable_binding: '⚠️ 双侧亲和接近（需进一步拉大选择窗口）',
  poor_selectivity_risk: '⚠️ 存在非靶标交叉结合风险',
  off_target_safety_warning: '✕ 警告：非靶标结合偏强，存在脱靶生态/安全风险',
  non_selective: '✕ 无选择性（易脱靶结合非靶标）',
  reject_target_unfavored: '✕ 警告：非靶标结合强于目标靶标',
  reject_non_target_bound: '✕ 警告：非靶标侧预测结合超限',
  unavailable: '未检出可用跨物种能量差',
  heme_axial_inhibitor: '血红素 Fe 轴向配位抑制剂 (直接竞争抑制 CYP450)',
  heme_iron_inhibitor: '血红素 Fe 轴向配位抑制剂 (直接竞争抑制 CYP450)',
  mechanism_based_heme_inhibitor: '机制性血红素失活抑制剂 (MBI 准不可逆抑制)',
  high_metabolic_som_liability: '高代谢软点暴露 (CYP450 易氧化代谢底物)',
  moderate_metabolic_som_liability: '中等代谢软点风险（局部易氧化）',
  low_metabolic_som_liability: '低代谢氧化倾向（较稳定）',
  ntsr_metabolizable_substrate: 'NTSR 易氧化代谢底物 (非靶标代谢抗性风险)',
  distant_or_non_substrate: '远离 Heme 催化中心 (低氧化代谢倾向 / 非典型底物)',
  no_heme_center: '受体未检出 Heme 血红素辅基',
  mixed_or_distant: '非直接 Fe 配位 / 远端非催化结合',
  covalent_nac_ready: '✓ 满足共价近攻催化几何 (NAC 就绪)',
  pre_reactive_nac_ready: '✓ 满足共价预反应近攻态 (Pre-reactive NAC)',
  pass_no_covalent_claim: '非共价结合模式',
  non_covalent_or_distant: '非共价结合 / 未达近攻几何阈值',
  covalent_inhibitor_candidate: '✓ 共价抑制近攻态候选',
  high_trust: '高可信',
  moderate_trust: '中等可信',
  low_trust: '低可信',
  reject: '构象驳回',
};

function escapeHtml(raw: unknown): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

const SOM_CLASS_ZH: Record<string, string> = {
  aromatic_hydroxylation_ch: '芳环 C-H 羟化位点',
  aliphatic_hydroxylation: '脂肪链羟化位点',
  benzylic_allylic_ch: '苄基/烯丙位 C-H 氧化位点',
  n_dealkylation: 'N-脱烷基化位点',
  o_dealkylation: 'O-脱烷基化位点',
  s_oxidation: '硫原子氧化位点',
  epoxidation: '烯烃环氧化位点',
};

const MECH_VERDICT_EN: Record<string, string> = {
  favorable_target_selectivity: 'Favorable Target Selectivity',
  selective_for_target: 'High Pest Target Selectivity',
  moderate_target_selectivity: 'Moderate Target Preference',
  weak_or_neutral_selectivity: 'Narrow Selectivity Margin',
  comparable_binding: 'Comparable Binding (Widen Window)',
  poor_selectivity_risk: 'Non-Target Cross-Binding Risk',
  off_target_safety_warning: 'Warning: Elevated Off-Target Affinity',
  non_selective: 'Non-Selective (Off-Target Risk)',
  reject_target_unfavored: 'Warning: Non-Target Affinity Higher',
  reject_non_target_bound: 'Warning: Non-Target Exceeds Threshold',
  unavailable: 'Cross-Species Differential Unavailable',
  heme_axial_inhibitor: 'Heme-Fe Axial Inhibitor (CYP Competitive)',
  heme_iron_inhibitor: 'Heme-Fe Axial Inhibitor (CYP Competitive)',
  mechanism_based_heme_inhibitor: 'Mechanism-Based Heme Inactivator (MBI)',
  high_metabolic_som_liability: 'High Metabolic Soft-Spot Liability',
  moderate_metabolic_som_liability: 'Moderate Metabolic Soft-Spot Risk',
  low_metabolic_som_liability: 'Low Metabolic Oxidation Risk',
  ntsr_metabolizable_substrate: 'NTSR-Labile Substrate Risk',
  distant_or_non_substrate: 'Outside Heme Catalytic Window',
  no_heme_center: 'No Heme Cofactor Detected',
  mixed_or_distant: 'Distal / Non-Axial Binding',
  covalent_nac_ready: 'Covalent NAC Ready',
  pre_reactive_nac_ready: 'Pre-Reactive NAC Satisfied',
  pass_no_covalent_claim: 'Reversible Non-Covalent Mode',
  non_covalent_or_distant: 'Non-Covalent / Outside NAC Window',
  covalent_inhibitor_candidate: 'Covalent Inhibitor NAC Candidate',
  high_trust: 'High Trust',
  moderate_trust: 'Moderate Trust',
  low_trust: 'Low Trust',
  reject: 'Pose Rejected',
};

const SOM_CLASS_EN: Record<string, string> = {
  aromatic_hydroxylation_ch: 'Aromatic C-H Hydroxylation',
  aliphatic_hydroxylation: 'Aliphatic Hydroxylation',
  benzylic_allylic_ch: 'Benzylic / Allylic Oxidation',
  n_dealkylation: 'N-Dealkylation',
  o_dealkylation: 'O-Dealkylation',
  s_oxidation: 'S-Oxidation',
  epoxidation: 'Alkene Epoxidation',
};

function mechLabel(raw: unknown, isEn = false): string {
  const s = String(raw || '').trim();
  if (!s) return '—';
  return isEn ? (MECH_VERDICT_EN[s] ?? s) : (MECH_VERDICT_ZH[s] ?? s);
}

const MECH_DEMO_EN: Record<string, { title: string; subtitle: string }> = {
  mech_1_selectivity: {
    title: 'Imidacloprid: Pest nAChR Homolog (2ZJU) vs. Human a4b2 (5KXI)',
    subtitle: 'Species selectivity ddG and non-target safety boundary evaluation',
  },
  mech_2_microstate: {
    title: 'HPPD (5YWG): Mesotrione Enolate Anion vs. Neutral Diketone',
    subtitle: 'Active pH 7.4 deprotonated chelation microstate (Fe2+/Co2+ bidentate coordination)',
  },
  mech_3_covalent: {
    title: 'Drosophila DmAChE (6XYU) + Paraoxon Covalent NAC Audit',
    subtitle: 'Catalytic Ser238-OH nucleophilic approach to P=O electrophilic warhead',
  },
  mech_4_cyp: {
    title: 'CYP3A4 (1TQN) + Deltamethrin Metabolic Soft-Spot (SOM) Audit',
    subtitle: 'Distinguishes heme-Fe coordination inhibitors from oxidative NTSR soft-spot substrates',
  },
};

function resolveLocalizedMechGuidance(auditResult: AgroMechAuditResponse, isEn: boolean) {
  const guid = auditResult.guidance;
  const s = auditResult.summary || {};
  if (!isEn) {
    return {
      verdict: guid?.verdict_zh || mechLabel(s.verdict || s.mechanism_classification, false),
      headline: guid?.headline_zh || mechLabel(s.verdict || s.mechanism_classification, false),
      actions: guid?.action_items || ['结合结构特征开展针对性实验验证。'],
      boundaries: guid?.boundaries_zh || ['请结合体外测定确认真实生物学效应。'],
      crossLinks: guid?.cross_links || [],
    };
  }
  const hasZh = (txt: unknown) => typeof txt === 'string' && /[\u4e00-\u9fff]/.test(txt);
  const verdict = !hasZh(guid?.verdict_zh) && guid?.verdict_zh
    ? guid.verdict_zh
    : mechLabel(s.verdict || s.mechanism_classification || 'evaluated', true);

  let headline = '';
  let actions: string[] = [];
  let boundaries: string[] = [];
  if (auditResult.pillar === 'selectivity') {
    const ddg = s.calibrated_selectivity_kcal != null ? Number(s.calibrated_selectivity_kcal).toFixed(2) : 'N/A';
    headline = `Calibrated species selectivity ddG = ${ddg} kcal/mol (${verdict}).`;
    actions = [
      'Confirm both target and non-target poses passed physical gates before interpreting differential binding.',
      'Pair predicted selectivity ratios with direct SPR/MST Kd measurements on purified homologs.',
    ];
    boundaries = ['In-silico selectivity captures pocket complementarity only and excludes ADME or metabolic clearance.'];
  } else if (auditResult.pillar === 'microstate') {
    const activeChelate = s.active_bidentate_chelation ? 'bidentate chelation formed' : 'no bidentate chelation';
    headline = `Active pH 7.4 microstate shows ${activeChelate}; confidence gain = ${s.confidence_delta != null ? Number(s.confidence_delta).toFixed(3) : 'N/A'}.`;
    actions = [
      'Use the active physiological protonation state (not neutral SMILES) for downstream mutagenesis and SAR design.',
      'Preserve coordinated catalytic metal ions (Fe2+/Co2+/Mg2+) during all subsequent docking runs.',
    ];
    boundaries = ['Raw docking scores cannot be compared directly across ligands with different formal charges.'];
  } else if (auditResult.pillar === 'covalent') {
    headline = `Covalent NAC audit: ${s.covalent_nac_ready ? 'NAC Ready' : s.pre_reactive_nac_ready ? 'Pre-Reactive NAC' : 'Outside Hard NAC Bounds'} (${s.best_nucleophile || 'target nucleophile'}).`;
    actions = [
      'Inspect Bürgi-Dunitz angle and nucleophilic approach trajectory in 3D before irreversible analog design.',
      'Validate covalent adduct formation via intact-protein LC-MS/MS and k_inact/KI time-dependent assays.',
    ];
    boundaries = ['Geometric NAC readiness evaluates pre-reactive proximity rather than full QM/MM activation barriers.'];
  } else {
    headline = `CYP450 metabolic audit: ${mechLabel(s.mechanism_classification, true)} (Top SOM atoms: ${s.top_som_count ?? 0}).`;
    actions = [
      'Evaluate CYP450-mediated oxidative detoxification risk and consider metabolic soft-spot blocking if NTSR suspected.',
      'Cross-check target-site SNP sensitivity alongside metabolic clearance in vivo.',
    ];
    boundaries = ['Static heme distance ranking prioritizes exposed soft spots and does not replace microsomal half-life assays.'];
  }

  return {
    verdict,
    headline,
    actions: guid?.action_items && !guid.action_items.some(hasZh) ? guid.action_items : actions,
    boundaries: guid?.boundaries_zh && !guid.boundaries_zh.some(hasZh) ? guid.boundaries_zh : boundaries,
    crossLinks: [
      { href: '/agrodock/mutation', label: 'Resistance Mutation Scan ->' },
      { href: '/agrodock', label: 'Back to Molecular Docking ->' },
    ],
  };
}

const PILLARS: Array<{
  id: AgroMechPillar;
  title: string;
  titleEn: string;
  subtitle: string;
  subtitleEn: string;
  demoId: string;
}> = [
  {
    id: 'selectivity',
    title: '支柱 1 · 种属选择性',
    titleEn: 'Pillar 1 · Species Selectivity',
    subtitle: '害虫靶标 vs 人源/非靶标同源物结合自由能差 ΔΔG 与跨膜介电修正',
    subtitleEn: 'Pest target vs. non-target homolog binding ddG with membrane dielectric context',
    demoId: 'mech_1_selectivity',
  },
  {
    id: 'microstate',
    title: '支柱 2 · 质子微态与金属螯合',
    titleEn: 'Pillar 2 · Microstate & Metal Chelation',
    subtitle: 'pH 7.4 活性烯醇阴离子 vs 中性对照双齿金属螯合与 Agro-CIQ 辨识',
    subtitleEn: 'pH 7.4 enolate anion vs. neutral control bidentate metal coordination & Agro-CIQ',
    demoId: 'mech_2_microstate',
  },
  {
    id: 'covalent',
    title: '支柱 3 · 共价近攻几何 (NAC)',
    titleEn: 'Pillar 3 · Covalent NAC Geometry',
    subtitle: '亲电弹头自动识别与亲核残基（Ser/Cys/Lys/Tyr）SN2 近攻距离/角度门控',
    subtitleEn: 'Electrophilic warhead detection & SN2 attack distance/angle gating to Ser/Cys/Lys/Tyr',
    demoId: 'mech_3_covalent',
  },
  {
    id: 'metabolism',
    title: '支柱 4 · CYP450 代谢软点 (SOM)',
    titleEn: 'Pillar 4 · CYP450 Soft-Spot (SOM)',
    subtitle: '血红素 Heme Fe 轴向抑制剂判定 vs NTSR 易氧化代谢软点排序',
    subtitleEn: 'Heme-Fe axial inhibitor detection vs. labile NTSR oxidative SOM atom ranking',
    demoId: 'mech_4_cyp',
  },
];

export default function AgroDockMechanismPage() {
  const { lang, isEn, pick } = useI18n();
  const [pillar, setPillar] = useState<AgroMechPillar>('selectivity');
  const [tier, setTier] = useState<AgroTierKey>('standard');
  const [profiles, setProfiles] = useState<AgroProfilesResponse | null>(null);
  const [runMmgbsa, setRunMmgbsa] = useState(false);
  const [demoCases, setDemoCases] = useState<AgroDemoCaseItem[]>([]);

  const [receptorFile, setReceptorFile] = useState<File | null>(null);
  const [ligandFile, setLigandFile] = useState<File | null>(null);
  const [nontargetReceptorFile, setNontargetReceptorFile] = useState<File | null>(null);
  const [controlLigandFile, setControlLigandFile] = useState<File | null>(null);

  const [receptorPreview, setReceptorPreview] = useState<string | null>(null);
  const [auditResult, setAuditResult] = useState<AgroMechAuditResponse | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const userSelectedTierRef = useRef(false);

  useEffect(() => {
    try {
      const qPillar = new URLSearchParams(window.location.search).get('pillar');
      if (qPillar && (['selectivity', 'microstate', 'covalent', 'metabolism'] as string[]).includes(qPillar)) {
        setPillar(qPillar as AgroMechPillar);
      }
    } catch {
      /* ignore SSR or malformed query */
    }
    getAgroProfiles()
      .then((res) => {
        setProfiles(res);
        if (res.effective_profile && !userSelectedTierRef.current) setTier(res.effective_profile);
      })
      .catch(() => {});
    listAgroDemoCases('mechanism')
      .then((res) => setDemoCases(res.cases || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!receptorFile) return;
    const reader = new FileReader();
    reader.onload = (e) => setReceptorPreview((e.target?.result as string) || null);
    reader.readAsText(receptorFile);
  }, [receptorFile]);

  const currentMeta = PILLARS.find((p) => p.id === pillar) || PILLARS[0];
  const currentDemo = demoCases.find((d) => d.case_id === currentMeta.demoId);

  const handlePillarChange = (next: AgroMechPillar) => {
    setPillar(next);
    setAuditResult(null);
    setError(null);
  };

  const handleRunAudit = async (useDemoId?: string) => {
    try {
      setError(null);
      const demoIdToUse = useDemoId || (!receptorFile || !ligandFile ? currentMeta.demoId : undefined);
      setIsRunning(true);

      if (demoIdToUse && !receptorFile) {
        const recKind = pillar === 'selectivity' ? 'target_receptor' : 'receptor';
        void getAgroDemoCaseFile(demoIdToUse, recKind)
          .then((f) => setReceptorPreview(f.content))
          .catch(() => {});
      }

      const res = await runAgroMechAudit({
        pillar,
        tier,
        lang,
        demoCaseId: receptorFile && ligandFile ? undefined : demoIdToUse,
        runMmgbsa: runMmgbsa || tier === 'pro',
        receptorFile,
        ligandFile,
        nontargetReceptorFile,
        controlLigandFile,
      });
      setAuditResult(res);
    } catch (e: any) {
      setError(e?.message || pick('机制审计运行失败', 'Mechanism audit failed'));
    } finally {
      setIsRunning(false);
    }
  };

  const handleDownloadResultJson = () => {
    if (!auditResult) return;
    const clean = { ...auditResult, docked_pose_sdf: undefined };
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: 'application/json;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agrodock_mech_${auditResult.pillar}_${auditResult.tier}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadDockedSdf = () => {
    if (!auditResult?.docked_pose_sdf) return;
    const blob = new Blob([auditResult.docked_pose_sdf], { type: 'chemical/x-mdl-sdfile;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agrodock_mech_${auditResult.pillar}_pose.sdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadMechReport = (fmt: 'html' | 'md') => {
    if (!auditResult) return;
    const entries = Object.entries(auditResult.summary || {}).filter(([k]) => k !== 'calibration_formula_zh' && k !== 'attack_angle_label_zh');
    const pMeta = PILLARS.find((p) => p.id === auditResult.pillar);
    const pillarTitle = (isEn ? pMeta?.titleEn : pMeta?.title) || auditResult.pillar;
    const locGuid = resolveLocalizedMechGuidance(auditResult, isEn);
    const verdictTxt = locGuid.verdict;
    const headlineTxt = locGuid.headline;
    const actList = locGuid.actions;
    const bdList = locGuid.boundaries;
    let content = '';
    if (fmt === 'md') {
      const lines: string[] = isEn ? [
        `# AgroDock ${pillarTitle} Physical Audit Report`,
        '',
        `- **Tier**: ${auditResult.tier_name || auditResult.tier}`,
        `- **Verdict**: ${verdictTxt}`,
        `- **Executive Summary**: ${headlineTxt}`,
        '',
        '## 1. Key Quantitative Metrics',
        '',
        ...entries.map(([k, v]) => `- \`${k}\`: ${String(v)}`),
        '',
        '## 2. R&D Decisions & Experimental Guidance',
        '',
        ...actList.map((a, idx) => `${idx + 1}. ${a}`),
        '',
        '## 3. Applicability Domain Boundaries',
        '',
        ...bdList.map((b) => `- ${b}`),
        '',
      ] : [
        `# AgroDock ${pillarTitle} 物理审计报告`,
        '',
        `- **能力档位**：${auditResult.tier_name || auditResult.tier}`,
        `- **核心结论**：${headlineTxt}`,
        '',
        '## 一、核心量化指标',
        '',
        ...entries.map(([k, v]) => `- \`${k}\`: ${String(v)}`),
        '',
        '## 二、研发决策与实验指导',
        '',
        ...actList.map((a, idx) => `${idx + 1}. ${a}`),
        '',
        '## 三、适用域红线声明',
        '',
        ...bdList.map((b) => `- ${b}`),
        '',
      ];
      content = lines.join('\n');
    } else {
      const rows = entries
        .map(([k, v]) => `<tr><td style="font-family:monospace;font-weight:700;">${escapeHtml(k)}</td><td>${escapeHtml(v)}</td></tr>`)
        .join('');
      const acts = actList.map((a) => `<li>${escapeHtml(a)}</li>`).join('');
      const bds = bdList.map((b) => `<li>${escapeHtml(b)}</li>`).join('');
      content = isEn
        ? `<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" /><title>AgroDock Mechanism Audit Report</title><style>body{font-family:Arial,"Helvetica Neue",Helvetica,sans-serif;background:#f8fafc;color:#1e293b;padding:24px;line-height:1.6;}.wrap{max-width:940px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:26px 30px;}h1{margin:0 0 8px 0;font-size:21px;color:#064e3b;}h2{font-size:15px;border-left:4px solid #059669;padding-left:10px;margin:20px 0 8px 0;}.banner{background:#ecfdf5;border:1px solid #a7f3d0;border-radius:10px;padding:12px 16px;margin:12px 0;}table{width:100%;border-collapse:collapse;font-size:13px;}th,td{padding:8px;border-bottom:1px solid #e2e8f0;text-align:left;}th{background:#f1f5f9;}.warn{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:13px;color:#78350f;}</style></head><body><div class="wrap"><h1>AgroDock ${escapeHtml(pillarTitle)}</h1><div style="font-size:12px;color:#475569;">Tier: ${escapeHtml(auditResult.tier_name || auditResult.tier)} · Verdict: ${escapeHtml(verdictTxt)}</div><div class="banner"><strong>Executive Decision: </strong>${escapeHtml(headlineTxt)}</div><h2>1. Quantitative Audit Metrics</h2><table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>${rows}</tbody></table><h2>2. R&amp;D Decisions &amp; Experimental Guidance</h2><ol>${acts}</ol><h2>3. Applicability Domain Boundaries</h2><div class="warn"><ul>${bds}</ul></div></div></body></html>`
        : `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8" /><title>AgroDock 机制审计报告</title><style>body{font-family:"PingFang SC","Microsoft YaHei",Arial,sans-serif;background:#f8fafc;color:#1e293b;padding:24px;line-height:1.6;}.wrap{max-width:940px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:26px 30px;}h1{margin:0 0 8px 0;font-size:21px;color:#064e3b;}h2{font-size:15px;border-left:4px solid #059669;padding-left:10px;margin:20px 0 8px 0;}.banner{background:#ecfdf5;border:1px solid #a7f3d0;border-radius:10px;padding:12px 16px;margin:12px 0;}table{width:100%;border-collapse:collapse;font-size:13px;}th,td{padding:8px;border-bottom:1px solid #e2e8f0;text-align:left;}th{background:#f1f5f9;}.warn{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:13px;color:#78350f;}</style></head><body><div class="wrap"><h1>AgroDock ${escapeHtml(pillarTitle)}</h1><div style="font-size:12px;color:#475569;">档位：${escapeHtml(auditResult.tier_name || auditResult.tier)} · 判定：${escapeHtml(verdictTxt)}</div><div class="banner"><strong>核心结论：</strong>${escapeHtml(headlineTxt)}</div><h2>一、定量审计指标</h2><table><thead><tr><th>指标</th><th>数值</th></tr></thead><tbody>${rows}</tbody></table><h2>二、研发决策与实验指导</h2><ol>${acts}</ol><h2>三、模型适用域边界</h2><div class="warn"><ul>${bds}</ul></div></div></body></html>`;
    }
    const blob = new Blob([content], { type: fmt === 'md' ? 'text/markdown;charset=utf-8;' : 'text/html;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agrodock_mech_${auditResult.pillar}_${auditResult.tier}_${lang}.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-emerald-100 bg-white px-4 py-3 text-xs text-gray-600 shadow-xs">
        {pick(
          '围绕农林研发四大核心难点（种属选择性、pH 7.4 质子微态与金属螯合、共价近攻态 NAC、CYP450 代谢软点）提供量化物理解析；支持纯 CPU Fast 档运行。',
          'Quantitative physical audits across 4 key agrochemical challenges: species selectivity, pH 7.4 microstate chelation, covalent NAC geometry, and CYP450 metabolic soft spots (supports CPU Fast tier).',
        )}
      </div>

      {/* 四大支柱选项卡 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {PILLARS.map((item) => {
          const active = pillar === item.id;
          return (
            <button
              key={item.id}
              type="button"
              data-testid={`pillar-tab-${item.id}`}
              onClick={() => handlePillarChange(item.id)}
              className={`p-4 rounded-xl border-2 text-left transition-all ${
                active ? 'border-emerald-600 bg-white shadow-md' : 'border-gray-200 bg-white/70 hover:border-emerald-300'
              }`}
            >
              <div className={`text-sm font-black ${active ? 'text-emerald-800' : 'text-gray-900'}`}>{isEn ? item.titleEn : item.title}</div>
              <div className="text-[11px] text-gray-600 mt-1 leading-relaxed">{isEn ? item.subtitleEn : item.subtitle}</div>
            </button>
          );
        })}
      </div>

      {error && (
        <div className="rounded-lg border-2 border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 shadow-sm">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-bold text-gray-900">{isEn ? currentMeta.titleEn : currentMeta.title}</h2>
            <button
              type="button"
              data-testid="run-mech-demo-btn"
              onClick={() => void handleRunAudit(currentMeta.demoId)}
              disabled={isRunning}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-50 text-emerald-800 border border-emerald-200 hover:bg-emerald-100 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5 text-emerald-600" />
              {isRunning ? pick('审计计算中...', 'Auditing...') : pick('一键运行示范审计', 'Run Demo Audit')}
            </button>
          </div>

          {currentDemo && (
            <div className="rounded-lg border border-emerald-100 bg-emerald-50/50 p-3 text-xs space-y-1">
              <div className="font-bold text-emerald-900">
                {isEn ? (MECH_DEMO_EN[currentDemo.case_id]?.title || currentDemo.title) : currentDemo.title}
              </div>
              <div className="text-emerald-800/80">
                {isEn ? (MECH_DEMO_EN[currentDemo.case_id]?.subtitle || currentDemo.subtitle) : currentDemo.subtitle}
              </div>
            </div>
          )}

          <FileUpload
            label={
              pillar === 'selectivity'
                ? pick('靶标（害虫/植物）受体 PDB（留空使用示范）', 'Target Receptor PDB (leave blank for demo)')
                : pick('受体 PDB 文件（留空使用示范）', 'Receptor PDB File (leave blank for demo)')
            }
            accept=".pdb,.PDB"
            file={receptorFile}
            onFileChange={setReceptorFile}
          />

          {pillar === 'selectivity' && (
            <FileUpload
              label={pick('非靶标（人源/环境生物）同源受体 PDB（留空使用示范）', 'Non-Target Homolog Receptor PDB (leave blank for demo)')}
              accept=".pdb,.PDB"
              file={nontargetReceptorFile}
              onFileChange={setNontargetReceptorFile}
            />
          )}

          <FileUpload
            label={
              pillar === 'microstate'
                ? pick('活性质子微态配体 SDF（留空使用示范）', 'Active Protonation Microstate SDF (leave blank for demo)')
                : pick('配体结构 / 构象 SDF（留空使用示范）', 'Ligand Structure / Pose SDF (leave blank for demo)')
            }
            accept=".sdf,.SDF"
            file={ligandFile}
            onFileChange={setLigandFile}
          />

          {pillar === 'microstate' && (
            <FileUpload
              label={pick('对照质子微态配体 SDF（留空使用示范）', 'Control Microstate Ligand SDF (leave blank for demo)')}
              accept=".sdf,.SDF"
              file={controlLigandFile}
              onFileChange={setControlLigandFile}
            />
          )}

          <div>
            <div className="flex items-center justify-between gap-2 mb-2">
              <span className="text-xs font-bold text-gray-700">{pick('AgroDock 能力档位', 'AgroDock Compute Tier')}</span>
              {(isEn ? profiles?.hardware_summary_en : profiles?.hardware_summary_zh) && (
                <span className="text-xs text-slate-600 bg-slate-100 px-2 py-0.5 rounded-full border border-slate-200">
                  {isEn ? profiles?.hardware_summary_en : profiles?.hardware_summary_zh}
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {(['fast', 'standard', 'pro'] as AgroTierKey[]).map((k) => {
                const prof = profiles?.profiles?.find((p) => p.key === k) as any;
                const readiness = prof?.readiness_status || (prof?.eligible === false ? 'blocked' : 'ready');
                const isBlocked = readiness === 'blocked';
                const isBorderline = readiness === 'borderline';
                const isActive = !isBlocked && tier === k;
                const blockerTxt = isEn ? ((prof?.blockers_en && prof.blockers_en[0]) || prof?.blockers?.[0] || '') : (prof?.blockers?.[0] || '');
                return (
                  <button
                    key={k}
                    type="button"
                    disabled={isBlocked}
                    title={isBlocked ? `${pick('当前硬件暂不支持：', 'Unsupported on current hardware: ')}${blockerTxt}` : undefined}
                    onClick={() => {
                      if (!isBlocked) {
                        userSelectedTierRef.current = true;
                        setTier(k);
                      }
                    }}
                    className={`py-2.5 px-2.5 rounded-lg border-2 text-xs text-left transition-all ${
                      isBlocked
                        ? 'border-slate-200 bg-slate-100 text-slate-500 opacity-65 cursor-not-allowed'
                        : isActive
                          ? 'border-emerald-600 bg-emerald-50 text-emerald-950 font-bold'
                          : isBorderline
                            ? 'border-amber-300 bg-amber-50/40 text-slate-800 hover:border-amber-400'
                            : 'border-gray-200 text-gray-700 hover:border-emerald-300 font-semibold'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1 font-bold">
                      <span>AgroDock-{k.charAt(0).toUpperCase() + k.slice(1)}</span>
                      {isBlocked && <span className="text-rose-700">{pick('不可用', 'Locked')}</span>}
                      {!isBlocked && isBorderline && <span className="text-amber-700">{pick('临界', 'Tight')}</span>}
                    </div>
                    <div className="text-xs font-normal text-gray-500 mt-0.5">
                      {isEn
                        ? (k === 'fast' ? 'CPU Desktop' : k === 'standard' ? 'Single-GPU Dual' : 'GPU Flagship')
                        : (k === 'fast' ? '纯 CPU 个人电脑' : k === 'standard' ? '单卡双范式' : '工作站旗舰')}
                    </div>
                    {isBlocked && blockerTxt && (
                      <div className="text-xs font-normal text-rose-700 mt-1 leading-snug">{blockerTxt}</div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          {pillar === 'microstate' && (
            <label className="flex items-center gap-2 text-xs text-gray-700 p-2.5 rounded-lg border border-gray-200 bg-gray-50 cursor-pointer">
              <input
                type="checkbox"
                checked={runMmgbsa || tier === 'pro'}
                disabled={tier === 'pro'}
                onChange={(e) => setRunMmgbsa(e.target.checked)}
                className="accent-emerald-600"
              />
              <span>{pick('计算含显式金属修正的单轨迹 MM/GBSA 结合能', 'Compute metal-corrected single-trajectory MM/GBSA')}</span>
            </label>
          )}

          <button
            type="button"
            onClick={() => void handleRunAudit()}
            disabled={isRunning}
            className="w-full py-3 rounded-lg bg-gradient-to-r from-green-600 to-emerald-600 text-white font-bold text-sm shadow-md hover:from-green-700 hover:to-emerald-700 disabled:opacity-50"
          >
            {isRunning ? pick('正在执行物理机制审计...', 'Running Physical Mechanism Audit...') : pick('提交机制专项审计', 'Run Mechanism Audit')}
          </button>
        </div>

        <div className="lg:col-span-7 space-y-5">
          {auditResult ? (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-black px-2.5 py-0.5 rounded-full bg-emerald-600 text-white">
                      {auditResult.tier_name}
                    </span>
                    {auditResult.auto_docked && (
                      <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200">
                        {pick('已自动口袋定位对接', 'Auto Pocket-Docked')}
                      </span>
                    )}
                    {auditResult.wall_s != null && (
                      <span className="text-xs font-mono text-gray-500">{auditResult.wall_s.toFixed(2)} s</span>
                    )}
                  </div>
                  <h3 className="text-base font-bold text-gray-900 mt-1">{pick('物理机制定量审计报告', 'Quantitative Mechanism Audit Report')}</h3>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => handleDownloadMechReport('html')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-bold hover:bg-emerald-700"
                  >
                    <Download className="w-3.5 h-3.5" /> {pick('简报 (HTML)', 'Report (HTML)')}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDownloadMechReport('md')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-emerald-300 bg-emerald-50 text-xs font-bold text-emerald-800 hover:bg-emerald-100"
                  >
                    <Download className="w-3.5 h-3.5" /> Markdown
                  </button>
                  {auditResult.docked_pose_sdf && (
                    <button
                      type="button"
                      onClick={handleDownloadDockedSdf}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-gray-300 text-xs font-bold text-gray-700 hover:bg-gray-50"
                    >
                      <Download className="w-3.5 h-3.5" /> SDF
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={handleDownloadResultJson}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-gray-300 text-xs font-bold text-gray-700 hover:bg-gray-50"
                  >
                    <Download className="w-3.5 h-3.5" /> JSON
                  </button>
                </div>
              </div>

              {auditResult.pillar === 'selectivity' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('校准选择性 ΔΔG', 'Calibrated Selectivity ddG')}</div>
                      <div className="text-lg font-black text-emerald-700 mt-1">
                        {auditResult.summary.calibrated_selectivity_kcal != null
                          ? `${Number(auditResult.summary.calibrated_selectivity_kcal).toFixed(3)} kcal/mol`
                          : '—'}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('物理 MM/GBSA 选择性差', 'Raw MM/GBSA ddG')}</div>
                      <div className="text-lg font-black text-slate-900 mt-1">
                        {auditResult.summary.ddg_selectivity_kcal != null
                          ? `${Number(auditResult.summary.ddg_selectivity_kcal).toFixed(3)} kcal/mol`
                          : '—'}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('选择性判定结论', 'Selectivity Verdict')}</div>
                      <div className="text-sm font-black text-indigo-800 mt-1">
                        {mechLabel(auditResult.summary.verdict, isEn)}
                      </div>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <span className="text-slate-500 font-semibold">{pick('害虫靶标 ΔG：', 'Target dG: ')}</span>
                      <span className="font-mono font-bold text-slate-900">
                        {auditResult.summary.target_dg_mmgbsa_kcal != null ? `${Number(auditResult.summary.target_dg_mmgbsa_kcal).toFixed(2)} kcal/mol` : '—'}
                      </span>
                      {auditResult.summary.target_trust_tier && (
                        <span className="ml-1.5 text-xs text-slate-600">({mechLabel(auditResult.summary.target_trust_tier, isEn)})</span>
                      )}
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <span className="text-slate-500 font-semibold">{pick('非靶标对照 ΔG：', 'Non-Target dG: ')}</span>
                      <span className="font-mono font-bold text-slate-900">
                        {auditResult.summary.nontarget_dg_mmgbsa_kcal != null ? `${Number(auditResult.summary.nontarget_dg_mmgbsa_kcal).toFixed(2)} kcal/mol` : '—'}
                      </span>
                      {auditResult.summary.nontarget_trust_tier && (
                        <span className="ml-1.5 text-xs text-slate-600">({mechLabel(auditResult.summary.nontarget_trust_tier, isEn)})</span>
                      )}
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <span className="text-slate-500 font-semibold">{pick('环境介电模型：', 'Dielectric Context: ')}</span>
                      <span className="font-bold text-slate-900">
                        {auditResult.summary.is_membrane_env ? pick('跨膜疏水腔', 'Membrane') : pick('可溶性水相', 'Soluble')}
                        {auditResult.summary.solvent_dielectric != null ? ` (ε=${auditResult.summary.solvent_dielectric})` : ''}
                      </span>
                    </div>
                  </div>
                  {auditResult.summary.reliability_warning && !isEn && (
                    <div className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 font-medium">
                      ⚠️ 物理可靠性提醒：{String(auditResult.summary.reliability_warning)}
                    </div>
                  )}
                  {auditResult.summary.reliability_warning && isEn && (
                    <div className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900 font-medium">
                      ⚠️ Reliability Notice: Non-ideal pose quality or missing dual-side gate parity detected; verify structures carefully.
                    </div>
                  )}
                </div>
              )}

              {auditResult.pillar === 'microstate' && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="rounded-xl bg-emerald-50/70 border border-emerald-200 p-3">
                    <div className="text-[11px] font-bold text-emerald-700">{pick('活性态双齿螯合', 'Active Bidentate Chelation')}</div>
                    <div className="text-base font-bold text-emerald-900 mt-1">
                      {auditResult.summary.active_bidentate_chelation ? pick('✓ 已形成双齿螯合', '✓ Bidentate Formed') : pick('未形成', 'Not Formed')}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-[11px] font-bold text-slate-500">{pick('对照态双齿螯合', 'Control Bidentate Chelation')}</div>
                    <div className="text-base font-bold text-slate-800 mt-1">
                      {auditResult.summary.control_bidentate_chelation ? pick('是', 'Yes') : pick('否', 'No')}
                    </div>
                  </div>
                  <div className="rounded-xl bg-indigo-50/70 border border-indigo-200 p-3">
                    <div className="text-[11px] font-bold text-indigo-700">{pick('置信度增益 ΔConf', 'Confidence Delta')}</div>
                    <div className="text-base font-bold text-indigo-900 mt-1">
                      {auditResult.summary.confidence_delta != null ? Number(auditResult.summary.confidence_delta).toFixed(3) : '—'}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-[11px] font-bold text-slate-500">{pick('Agro-CIQ（活/对）', 'Agro-CIQ (Act/Ctrl)')}</div>
                    <div className="text-sm font-bold text-slate-900 mt-1">
                      {auditResult.summary.active_ciq != null ? Number(auditResult.summary.active_ciq).toFixed(3) : '—'}
                      {' / '}
                      {auditResult.summary.control_ciq != null ? Number(auditResult.summary.control_ciq).toFixed(3) : '—'}
                    </div>
                  </div>
                </div>
              )}

              {auditResult.pillar === 'covalent' && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-xs font-bold text-slate-500">{pick('近攻态 NAC 判定', 'Covalent NAC Verdict')}</div>
                    <div className={`text-sm font-black mt-1 ${auditResult.summary.covalent_nac_ready ? 'text-emerald-700' : 'text-amber-700'}`}>
                      {auditResult.summary.covalent_nac_ready
                        ? pick('✓ 满足共价近攻', '✓ NAC Ready')
                        : auditResult.summary.pre_reactive_nac_ready
                          ? pick('○ 接近反应前驱体（未达硬阈值）', '○ Pre-Reactive (Near Threshold)')
                          : pick('未达到 NAC 阈值', 'Outside NAC Window')}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-xs font-bold text-slate-500">{pick('亲核锚点残基', 'Target Nucleophile')}</div>
                    <div className="text-sm font-black font-mono text-slate-900 mt-1">
                      {String(auditResult.summary.best_nucleophile || '—')}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-xs font-bold text-slate-500">{pick('攻击距离 d(Nuc-Elec)', 'Distance d(Nuc-Elec)')}</div>
                    <div className="text-sm font-black font-mono text-indigo-800 mt-1">
                      {auditResult.summary.d_nuc_elec_A != null ? `${Number(auditResult.summary.d_nuc_elec_A).toFixed(2)} Å` : '—'}
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                    <div className="text-xs font-bold text-slate-500">
                      {isEn ? 'Attack Angle' : String(auditResult.summary.attack_angle_label_zh || '亲核攻击角')}
                    </div>
                    <div className="text-sm font-black font-mono text-slate-900 mt-1">
                      {auditResult.summary.attack_angle_deg != null ? `${Number(auditResult.summary.attack_angle_deg).toFixed(1)}°` : '—'}
                    </div>
                  </div>
                </div>
              )}

              {auditResult.pillar === 'metabolism' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('Heme 识别', 'Heme Detection')}</div>
                      <div className="text-sm font-black text-slate-900 mt-1">
                        {auditResult.summary.heme_present ? pick('✓ 检出 Heme 辅基', '✓ Heme Detected') : pick('未检出 Heme', 'No Heme')}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('机制角色判定', 'Mechanism Role')}</div>
                      <div className="text-xs font-black text-indigo-800 mt-1 leading-snug break-words">
                        {mechLabel(auditResult.summary.mechanism_classification, isEn)}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('Fe 轴向/配位最近距', 'Min Fe Distance')}</div>
                      <div className="text-sm font-black font-mono text-slate-900 mt-1">
                        {auditResult.summary.heme_fe_coord_dist_A != null
                          ? `${Number(auditResult.summary.heme_fe_coord_dist_A).toFixed(2)} Å`
                          : '—'}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                      <div className="text-xs font-bold text-slate-500">{pick('Top 代谢软点数', 'Top SOM Atoms')}</div>
                      <div className="text-sm font-black text-emerald-700 mt-1">
                        {auditResult.summary.top_som_count ?? 0} {pick('个原子', 'atom(s)')}
                      </div>
                    </div>
                  </div>

                  {((auditResult.cyp_metabolism_som?.top_som_atoms || []) as any[]).length > 0 && (
                    <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs">
                      <div className="font-bold text-slate-700 mb-1.5">{pick('Top 易氧化代谢软点原子 (SOM)', 'Top Labile Metabolic Soft-Spot Atoms (SOM)')}</div>
                      <div className="flex flex-wrap gap-1.5">
                        {(auditResult.cyp_metabolism_som?.top_som_atoms || []).slice(0, 6).map((a: any, idx: number) => {
                          const dFe = a.d_fe_A ?? a.dist_to_fe_A ?? a.fe_dist_A;
                          const scoreVal = a.som_score;
                          const somCls = (isEn ? SOM_CLASS_EN[String(a.som_class || '')] : SOM_CLASS_ZH[String(a.som_class || '')]) || a.som_class;
                          return (
                            <span key={idx} className="font-mono text-xs px-2.5 py-1 rounded bg-white border border-slate-300 text-slate-800">
                              Atom#{a.atom_idx ?? idx} ({a.element || '?'}) · d_Fe={dFe != null ? Number(dFe).toFixed(2) : '—'} Å · Score={scoreVal != null ? Number(scoreVal).toFixed(2) : '—'}{somCls ? ` · ${somCls}` : ''}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {(auditResult.guidance || isEn) && (() => {
                const loc = resolveLocalizedMechGuidance(auditResult, isEn);
                return (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 space-y-2.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-emerald-950 flex items-center gap-1.5">
                      <Compass className="w-4 h-4 text-emerald-600" />
                      {pick('研发决策与实验指导', 'R&D Decisions & Experimental Guidance')}
                    </span>
                    <span className="text-[11px] font-bold px-2 py-0.5 rounded bg-white border border-emerald-200 text-emerald-800">
                      {loc.verdict}
                    </span>
                  </div>
                  <p className="text-slate-800 font-medium leading-relaxed">{loc.headline}</p>
                  {loc.actions.length > 0 && (
                    <ol className="list-decimal pl-4 space-y-1 text-slate-700 leading-relaxed">
                      {loc.actions.map((act, idx) => (
                        <li key={idx}>{act}</li>
                      ))}
                    </ol>
                  )}
                  {loc.boundaries.length > 0 && (
                    <div className="rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2 text-amber-900 leading-relaxed">
                      <strong>{pick('适用域边界：', 'Applicability Domain: ')}</strong>{loc.boundaries.join(' ')}
                    </div>
                  )}
                  {loc.crossLinks.length > 0 && (
                    <div className="flex flex-wrap gap-2 pt-1">
                      {loc.crossLinks.map((lk, idx) => (
                        <Link
                          key={idx}
                          href={lk.href}
                          className="inline-flex items-center px-3 py-1 rounded-lg bg-white border border-emerald-300 text-emerald-800 font-bold hover:bg-emerald-50"
                        >
                          {lk.label}
                        </Link>
                      ))}
                    </div>
                  )}
                </div>
                );
              })()}

              <details className="text-xs border border-gray-200 rounded-lg p-3 bg-gray-50/70">
                <summary className="cursor-pointer font-bold text-gray-700">{pick('查看完整物理审计原始 JSON 指标', 'Inspect Raw Audit JSON Metrics')}</summary>
                <pre className="mt-2 max-h-60 overflow-auto text-[11px] font-mono text-gray-700 bg-white p-2 rounded border border-gray-200">
                  {JSON.stringify(auditResult, (k, v) => (k === 'docked_pose_sdf' ? '[SDF_BLOCK]' : v), 2)}
                </pre>
              </details>
            </div>
          ) : (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 text-center text-xs text-gray-500">
              {pick(
                '请选择上方四大农林物理机制支柱，上传结构或直接点击“一键运行示范审计”查看量化物理审计结果。',
                'Select one of the four physical mechanism pillars above, upload structures, or click Run Demo Audit.',
              )}
            </div>
          )}

          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
            <h3 className="text-base font-bold text-gray-900 mb-3">{pick('三维审计构象与微环境预览', '3D Audited Pose & Microenvironment')}</h3>
            {receptorPreview ? (
              <MoleculeViewer
                receptorPdb={receptorPreview}
                ligandSdf={auditResult?.docked_pose_sdf || undefined}
                ligandName={`${currentMeta.id}_audited_pose`}
                height={420}
              />
            ) : (
              <div className="h-56 rounded-lg border-2 border-dashed border-gray-200 flex items-center justify-center text-xs text-gray-400">
                {pick('运行示范审计或上传受体 PDB 后即可在此交互查看结合口袋与审计姿态。', 'Run a demo audit or upload a receptor PDB to inspect the binding pocket in 3D.')}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
