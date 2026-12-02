'use client';

import { useState } from 'react';
import {
  BookOpen,
  Check,
  CheckCircle2,
  Compass,
  Copy,
  Cpu,
  FlaskConical,
  HelpCircle,
  ShieldAlert,
  Terminal,
} from 'lucide-react';
import { useI18n } from '@/lib/i18n';

export default function AgroDockManualPage() {
  const { pick } = useI18n();
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = (id: string, text: string) => {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard.writeText(text).then(() => {
        setCopiedId(id);
        setTimeout(() => setCopiedId(null), 1600);
      });
    }
  };

  const quickSteps = [
    {
      step: '01',
      title: pick('上传靶标与配体（支持演示一键加载）', 'Upload Target & Ligand (or Load Built-in Demo)'),
      desc: pick(
        '上传受体 PDB/CIF 结构并提交配体 SDF 或 SMILES。系统会自动完成质子化评估与 P2Rank/fpocket 双重结合口袋探测，也可直接加载 HPPD (5YWG) 或 ALS (1YBH) 验证示例。',
        'Upload a receptor PDB/CIF file and supply a ligand SDF or SMILES string. AgroDock runs protonation prep and P2Rank/fpocket dual pocket detection automatically, or load built-in HPPD (5YWG) / ALS (1YBH) benchmarks.',
      ),
    },
    {
      step: '02',
      title: pick('选择能力档位与科研执行参数', 'Choose Capability Tier & Research Parameters'),
      desc: pick(
        '按硬件条件选用 Fast（纯 CPU 极速初筛）、Standard（物理 + Boltz-2 共折叠双范式）或 Pro（四范式全栈 + OpenMM IFD）。默认启用四层证据门控与 PoseBusters 物理体检。',
        'Select Fast (CPU rapid triage), Standard (Physics + Boltz-2 dual-paradigm), or Pro (4-paradigm + OpenMM IFD) based on available VRAM. PoseBusters physical validation and 4-layer gating run automatically.',
      ),
    },
    {
      step: '03',
      title: pick('判读三维构象、报告与下游机制联动', 'Inspect 3D Poses, Reports & Mechanism Follow-Ups'),
      desc: pick(
        '在结果弹窗核验立体化学合规性、口袋归属与相互作用网络；下载与当前语言同步的 HTML / PDF 科研报告，或直接进入抗药性突变扫描与四大机制专项审计。',
        'Verify PoseBusters compliance, pocket residency, and non-covalent/metal contacts in the Result Viewer; export bilingual HTML/PDF reports or launch Resistance Mutation Scan and 4-Pillar Mechanism Audits.',
      ),
    },
  ];

  const tierRows = [
    {
      tier: 'AgroDock-Fast',
      hw: pick('纯 CPU（≥ 4 核 · 16 GB RAM）', 'CPU-Only (≥ 4 cores · 16 GB RAM)'),
      engines: pick('Vina-Glue60 + 两阶段 3D-CNN + P2Rank + PROPKA3 + PoseBusters', 'Vina-Glue60 + Two-Stage 3D-CNN + P2Rank + PROPKA3 + PoseBusters'),
      wall: '~14–20 s / case',
      scope: pick('常规刚性/半柔性体系快速初筛、基础口袋核验与 3.8 s/对突变初筛', 'Rapid triage for standard pockets, quick physical sanity checks, and ~3.8 s/pair mutation triage'),
    },
    {
      tier: 'AgroDock-Standard',
      hw: pick('单卡 GPU（≥ 12 GB VRAM · 32 GB RAM）', 'Single GPU (≥ 12 GB VRAM · 32 GB RAM)'),
      engines: pick('多盒物理锚点 + Boltz-2 共折叠共识 + GNINA + OpenMM', 'Multi-Box Physics Anchors + Boltz-2 Co-Folding + GNINA + OpenMM'),
      wall: '~140–155 s / case',
      scope: pick('多范式跨引擎交叉印证、Apo/Holo 构象探索及双轴抗药性精准排序', 'Cross-paradigm consensus validation, Apo/Holo loop rescue, and dual-axis mutation triage'),
    },
    {
      tier: 'AgroDock-Pro',
      hw: pick('高性能 GPU（≥ 20 GB VRAM · 64 GB RAM）', 'Flagship GPU (≥ 20 GB VRAM · 64 GB RAM)'),
      engines: pick('Vinardo/GNINA + Boltz-2 + DiffDock-L + Protenix + OpenMM IFD + xTB', 'Vinardo/GNINA + Boltz-2 + DiffDock-L + Protenix + OpenMM IFD + xTB'),
      wall: '~359 s / case',
      scope: pick('Ch0–Ch7 高难动态通道、诱导契合精修、MM/GBSA 与显式水帽突变评估', 'Hard flexible channels (Ch0–Ch7), full induced-fit refinement, MM/GBSA, and explicit-water FEP'),
    },
  ];

  const pillarItems = [
    {
      name: pick('1. 质子微态与催化金属螯合', '1. Microstate & Metal Chelation'),
      focus: pick('三酮类除草剂/植物激素去质子化烯醇负离子态与 Fe²⁺/Co²⁺/Mg²⁺ 双齿配位几何核验。', 'Deprotonated enolate forms of triketone herbicides/hormones and bidentate Fe²⁺/Co²⁺/Mg²⁺ chelation geometry.'),
      threshold: pick('配位键长 1.8–2.6 Å；严禁直接跨形式电荷比较原始打分。', 'Coordination distance 1.8–2.6 Å; never compare raw docking scores across different formal charges.'),
    },
    {
      name: pick('2. 靶标与非靶标种属选择性', '2. Target vs. Non-Target Selectivity'),
      focus: pick('同步对比害虫/杂草靶标与哺乳动物/益虫同源受体的结合姿势质量与校准亲和差。', 'Parallel comparison of pest target vs. mammalian/beneficial homologs with dual-side gate quality weighting.'),
      threshold: pick('仅当双侧构象均通过门控时才计算 ΔΔG，避免刚性碰撞导致的伪选择性高估。', 'Compute ΔΔG only when both poses clear physical gates to prevent rigid-clash selectivity artifacts.'),
    },
    {
      name: pick('3. 共价农药近攻催化态 (NAC)', '3. Covalent Near-Attack Conformation (NAC)'),
      focus: pick('评估亲电弹头（如有机磷 P=O / 氨基甲酸酯）对催化 Ser/Cys 亲核原子的接近几何。', 'Evaluate nucleophilic Ser/Cys approach trajectory toward electrophilic P=O or carbamate warheads.'),
      threshold: pick('反应核间距 ≤ 3.5 Å 且 Bürgi-Dunitz 近攻角处于合理催化扇区，推荐进一步 k_inact/KI 测定。', 'Attack distance ≤ 3.5 Å with productive Bürgi-Dunitz angle prior to planning k_inact/KI kinetics.'),
    },
    {
      name: pick('4. CYP450 代谢软点与 NTSR 风险', '4. CYP450 Metabolism Soft Spots & NTSR'),
      focus: pick('结合血红素 Fe–配体原子距离与 C–H 易氧化基团判断非靶标代谢抗性 (NTSR) 隐患。', 'Distinguish heme-Fe axial coordination inhibitors from labile C–H oxidation soft spots linked to NTSR.'),
      threshold: pick('重点关注 Fe–底物氢提取位点 < 4.5 Å 且非氮杂环垂直配位抑制模式。', 'Monitor non-coordinating soft-spot carbons within < 4.5 Å of heme Fe for metabolic detoxification risk.'),
    },
  ];

  const scientificRules = [
    pick(
      '打分语义严格界定：Vinardo 与 3D-CNN 分数仅作为同一化学微态和同一计算协议内的构象排序参考，不等同于绝对结合自由能 (ΔG°) 或解离常数 (Kd / Ki)。',
      'Score Semantics: Vinardo and 3D-CNN scores measure relative within-protocol ranking for a fixed chemical microstate—they are NOT equivalent to absolute ΔG° or experimental Kd/Ki.',
    ),
    pick(
      '四层物理证据门控：每个候选构象须经立体化学合规（PoseBusters 19 项检查）、目标口袋边界、采样收敛覆盖度与互作几何四层审查；若触发物理违例、原子穿插或出袋警报，系统将自动标注硬性阻断项并拦截科研交付。',
      '4-Layer Physical Evidence Gating: Every pose passes PoseBusters 19-point chemistry checks, pocket containment, replicate convergence, and contact geometry. Clashes, ring-piercing, or off-pocket hits trigger automatic hard alerts.',
    ),
    pick(
      '抗药性三梯队收敛逻辑：第一梯队（优先实验验证）要求存在明确位阻冲突或高ΔΔG与显著 ESM-2 演化适应度惩罚；近距离微弱波动划入第三梯队以过滤假阳性。',
      '3-Tier Mutation Triage: Priority Tier 1 highlights steric clashes or strong ΔΔG backed by ESM-2 evolutionary plausibility; marginal sub-kcal fluctuations are placed in Tier 3 to suppress false positives.',
    ),
    pick(
      '全链条科研溯源：每次任务都会锁定输入受体与输出配体构象的 SHA-256 指纹，保证网页结果、JSON/SDF 导出与中英文 HTML/PDF 报告的一致可复现。',
      'Reproducible Provenance: All downloaded SDF/JSON bundles and bilingual HTML/PDF reports bind exact SHA-256 hashes of the standardized receptor and active candidate conformer.',
    ),
  ];

  const cliCommands = [
    {
      id: 'doctor',
      label: pick('硬件与引擎自检（查看可运行档位）', 'Environment Diagnostics & Tier Detection'),
      cmd: 'python -m agrodock.cli doctor',
    },
    {
      id: 'dock',
      label: pick('命令行单分子对接（默认 Fast CPU / 可选 Standard, Pro）', 'CLI Single-Ligand Docking (Fast / Standard / Pro)'),
      cmd: 'python -m agrodock.cli dock --receptor receptor.pdb --ligand ligand.sdf --tier fast',
    },
    {
      id: 'mutate',
      label: pick('抗药性定点突变批量扫描', 'Target-Site Resistance Mutation Scan'),
      cmd: 'python -m agrodock.cli mutate --receptor cytb.pdb --ligand azoxystrobin.sdf --mutations A:G143A A:F129L',
    },
    {
      id: 'audit',
      label: pick('农林四大机制专项物理审计', 'Run 4-Pillar Agro-Physics Audit'),
      cmd: 'python -m agrodock.cli audit --receptor hppd.pdb --ligand mesotrione.sdf --pillar microstate',
    },
    {
      id: 'serve',
      label: pick('启动独立 AgroDock 后端服务', 'Launch Standalone AgroDock Backend Server'),
      cmd: 'python -m agrodock.cli serve --host 0.0.0.0 --port 8196',
    },
  ];

  const troubleshooting = [
    {
      q: pick('为何某些结构在 Standard/Pro 中按钮置灰或提示硬件不足？', 'Why are Standard or Pro tiers disabled on my machine?'),
      a: pick(
        'Standard 需 ≥12 GB VRAM（推荐 10 GB 硬底线）及 Boltz-2 环境，Pro 需 ≥20 GB VRAM 及全套 AI 引擎。可点击页顶「切换档位」先用纯 CPU 可用的 Fast 档位完成初筛与审计。',
        'Standard requires ≥12 GB VRAM (10 GB floor) plus Boltz-2; Pro requires ≥20 GB VRAM plus full AI engines. Use the Fast tier on CPU-only machines for immediate triage and mechanism audits.',
      ),
    },
    {
      q: pick('点击下载英文报告或 PDF 时出现旧中文内容怎么办？', 'What if a freshly uploaded complex still shows partial warnings?'),
      a: pick(
        '先检查页面右上角已切换为「EN」，再从结果弹窗的「导出报告」选择下载 HTML 或 PDF；不同语言会按独立文件名（如 *_en.html / *_en.pdf）按当前界面语言即时生成。',
        'Ensure the top-right toggle is set to EN before clicking Export HTML Report or Academic PDF; bilingual reports are rendered cleanly using separate localized endpoints (?lang=en).',
      ),
    },
    {
      q: pick('找不到生物金属辅因子或水桥被忽略如何处理？', 'How do I preserve catalytic metals or conserved pocket waters?'),
      a: pick(
        '在「高级参数 / 微环境审计」中保持开启「农林微环境探测」；如上传受体本身缺失 Fe²⁺/HEM 等关键辅因子，系统会在上传探测栏给出提示，建议使用含全息辅因子的 Standard 共折叠流程补全。',
        'Keep agro-microenvironment inspection enabled during upload. If catalytic Fe²⁺ or heme appears missing from an apo crystal structure, follow the upload banner recommendation to run holo co-folding under Standard.',
      ),
    },
  ];

  return (
    <div className="space-y-6 pb-8">
      {/* Header Banner */}
      <section className="rounded-xl border border-emerald-200 bg-gradient-to-br from-emerald-50/90 via-white to-teal-50/70 p-6 shadow-sm">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-lg bg-emerald-600 text-white shadow-sm flex-shrink-0">
            <BookOpen className="w-5 h-5" />
          </div>
          <div className="space-y-1.5">
            <h2 className="text-base font-bold text-slate-900">
              {pick('AgroDock 使用手册（Manual）', 'AgroDock Scientific Manual')}
            </h2>
            <p className="text-sm text-slate-700 leading-relaxed">
              {pick(
                '面向农药创制与植物靶标研究的跨模型分子对接、抗药性突变预测与农林专用物理解析操作指南。涵盖三步工作流、三档能力选择、四大机制判读标准及科研边界说明。',
                'Operational handbook for pesticide discovery and plant target research—covering the 3-step workflow, hardware capability tiers, 4-pillar physical audits, applicability boundaries, and CLI automation.',
              )}
            </p>
          </div>
        </div>
      </section>

      {/* 1. 3-Step Quick Start */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex items-center gap-2">
          <Compass className="w-4 h-4 text-emerald-600" />
          <h3 className="text-base font-bold text-slate-900">
            {pick('一、三步快速上手工作流', '1. Quick Start Workflow')}
          </h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {quickSteps.map((item) => (
            <div key={item.step} className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-2">
              <div className="flex items-center gap-2">
                <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-emerald-600 text-white text-xs font-bold">
                  {item.step}
                </span>
                <h4 className="text-sm font-semibold text-slate-900">{item.title}</h4>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 2. Tier Comparison */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-emerald-600" />
          <h3 className="text-base font-bold text-slate-900">
            {pick('二、Fast / Standard / Pro 三档能力规格', '2. Capability Tiers: Fast, Standard & Pro')}
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-700">
                <th className="py-2.5 px-3">{pick('档位版本', 'Tier')}</th>
                <th className="py-2.5 px-3">{pick('最低硬件要求', 'Hardware Floor')}</th>
                <th className="py-2.5 px-3">{pick('核心引擎与模块', 'Engines & Pipeline')}</th>
                <th className="py-2.5 px-3">{pick('参考耗时', 'Est. Wall Time')}</th>
                <th className="py-2.5 px-3">{pick('适用科研场景', 'Recommended Scope')}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs text-slate-700">
              {tierRows.map((row) => (
                <tr key={row.tier} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-3 font-semibold text-emerald-800 whitespace-nowrap">{row.tier}</td>
                  <td className="py-2.5 px-3">{row.hw}</td>
                  <td className="py-2.5 px-3">{row.engines}</td>
                  <td className="py-2.5 px-3 font-mono whitespace-nowrap">{row.wall}</td>
                  <td className="py-2.5 px-3">{row.scope}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 3. 4-Pillar Mechanism Audit */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-emerald-600" />
          <h3 className="text-base font-bold text-slate-900">
            {pick('三、四大农林机制审计与阈值规范', '3. Four-Pillar Agro-Mechanism Audits')}
          </h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {pillarItems.map((pillar) => (
            <div key={pillar.name} className="rounded-lg border border-emerald-100 bg-emerald-50/30 p-4 space-y-1.5">
              <h4 className="text-sm font-semibold text-emerald-900">{pillar.name}</h4>
              <p className="text-xs text-slate-700 leading-relaxed">{pillar.focus}</p>
              <p className="text-[11px] font-medium text-emerald-800 bg-white/80 border border-emerald-100 rounded px-2.5 py-1.5">
                {pillar.threshold}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* 4. Applicability Domain & QC */}
      <section className="rounded-xl border border-amber-200 bg-amber-50/40 p-6 shadow-sm space-y-3">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-amber-700" />
          <h3 className="text-base font-bold text-amber-950">
            {pick('四、科研适用域与质量控制红线', '4. Applicability Boundaries & Quality Control')}
          </h3>
        </div>
        <ul className="space-y-2">
          {scientificRules.map((rule, idx) => (
            <li key={idx} className="flex items-start gap-2 text-xs text-slate-800 leading-relaxed">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 flex-shrink-0 mt-0.5" />
              <span>{rule}</span>
            </li>
          ))}
        </ul>
      </section>

      {/* 5. CLI & Troubleshooting */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-emerald-600" />
            <h3 className="text-base font-bold text-slate-900">
              {pick('五、命令行自动化命令（CLI）', '5. CLI Automation Reference')}
            </h3>
          </div>
          <div className="space-y-2.5">
            {cliCommands.map((c) => (
              <div key={c.id} className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-700">{c.label}</span>
                  <button
                    type="button"
                    onClick={() => handleCopy(c.id, c.cmd)}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-slate-200 bg-white hover:bg-emerald-50 text-[11px] font-medium text-slate-700"
                  >
                    {copiedId === c.id ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-600" />
                        <span>{pick('已复制', 'Copied')}</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>{pick('复制', 'Copy')}</span>
                      </>
                    )}
                  </button>
                </div>
                <pre className="text-[11px] font-mono bg-slate-900 text-emerald-200 rounded px-2.5 py-2 overflow-x-auto">
                  {c.cmd}
                </pre>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2">
            <HelpCircle className="w-4 h-4 text-emerald-600" />
            <h3 className="text-base font-bold text-slate-900">
              {pick('六、常见使用问题排查', '6. Troubleshooting & FAQ')}
            </h3>
          </div>
          <div className="space-y-3">
            {troubleshooting.map((faq, idx) => (
              <div key={idx} className="rounded-lg border border-slate-100 bg-slate-50/70 p-3.5 space-y-1">
                <h4 className="text-xs font-semibold text-slate-900">{faq.q}</h4>
                <p className="text-xs text-slate-600 leading-relaxed">{faq.a}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
