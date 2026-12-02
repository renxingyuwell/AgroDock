'use client';

import React, { useEffect, useState } from 'react';
import { API_BASE_URL, exportDockingResults } from '@/lib/api';
import { ConfigTabProps } from './types';
import { localizeBackendPhrase, modeNameLabel, policyValueLabel } from './friendly';
import { useI18n } from '@/lib/i18n';

function summaryOf(pose: any): Record<string, any> {
  if (!pose?.interaction_summary) return {};
  if (typeof pose.interaction_summary === 'string') {
    try {
      return JSON.parse(pose.interaction_summary);
    } catch {
      return {};
    }
  }
  return pose.interaction_summary;
}

export default function ConfigTab({
  result,
  currentPose,
  candidateIdOf,
  chemicalStateIdOf,
  onExportPdf,
  onExportHtml,
  isPdfDownloading,
  setIsPdfDownloading,
}: ConfigTabProps) {
  const { lang, isEn, pick } = useI18n();
  const activeCandidateId = candidateIdOf(currentPose);
  const [bundleCheck, setBundleCheck] = useState<any>(null);
  const [bundleChecking, setBundleChecking] = useState(false);
  const [bundleDownloading, setBundleDownloading] = useState(false);
  const [methodsLang, setMethodsLang] = useState<'zh' | 'en'>(lang);
  const [copiedMethods, setCopiedMethods] = useState(false);
  const [exportingFmt, setExportingFmt] = useState<string | null>(null);

  useEffect(() => {
    setMethodsLang(lang);
  }, [lang]);

  const config = result.docking_config ?? {};
  const protocol: any = result.mode_protocol?.protocol ?? {};
  const manifest: any = result.receptor_preparation_manifest ?? {};
  const rd: any = (result as any).research_decision ?? {};
  const tierName = result.tier_name || `AgroDock-${String(result.tier || 'fast').toUpperCase()}`;
  const tierKey = String(result.tier || 'fast').toLowerCase();
  const air: any = manifest.atom_identity_restore ?? {};
  const repaired: any[] = manifest.pdbfixer_missing_atom_residues_repaired ?? [];
  const stateCoverage: any[] = (rd.alternates_by_state ?? []).map((a: any) => {
    let sk: any = {};
    try {
      sk = JSON.parse(a.state_key ?? '{}');
    } catch {
      sk = {};
    }
    return {
      charge: sk.formal_charge ?? '—',
      protomer: String(sk.protomer_smiles ?? '').slice(0, 40),
      primary: a.primary_candidate_id ?? '—',
      coverage: a.second_score_coverage?.status ?? 'unrecorded',
    };
  });
  const structureQuality: any = manifest.input_structure_quality ?? {};
  const summary = summaryOf(currentPose);
  const state = summary.ligand_microstate ?? {};
  const mode = config.docking_mode ?? protocol.mode ?? 'research';

  const centerText = [config.center_x, config.center_y, config.center_z]
    .map((v) => (typeof v === 'number' ? v.toFixed(2) : '—'))
    .join(', ');
  const sizeText = [config.size_x, config.size_y, config.size_z]
    .map((v) => (typeof v === 'number' ? v.toFixed(1) : '—'))
    .join(' × ');
  const phVal = (config as any).experimental_ph ?? manifest.experimental_ph ?? 7.4;

  const engineSummaryZh =
    tierKey === 'pro'
      ? '多盒保守物理采样 (Vinardo/GNINA 3D-CNN) + Boltz-2 / DiffDock / Protenix 四范式跨引擎共折叠共识仲裁 + OpenMM 局部诱导契合弛豫'
      : tierKey === 'standard'
        ? '多盒物理检索 (Vinardo/GNINA 3D-CNN) + Boltz-2 共折叠双范式二维三维共识仲裁 + 受控局部侧链弛豫'
        : '多盒无偏物理采样 (Vinardo) + 两阶段 GNINA 3D-CNN 姿态重排序 + MMFF94s/OpenMM 局部几何松弛';
  const engineSummaryEn =
    tierKey === 'pro'
      ? 'multi-box physics sampling (Vinardo/GNINA 3D-CNN), four-paradigm cross-engine consensus with Boltz-2/DiffDock/Protenix co-folding, and OpenMM local induced-fit relaxation'
      : tierKey === 'standard'
        ? 'multi-box physics sampling (Vinardo/GNINA 3D-CNN) coupled with Boltz-2 co-folding 3D consensus arbitration and controlled side-chain relaxation'
        : 'multi-box unbiased physics sampling (Vinardo), two-stage GNINA 3D-CNN rescoring, and local MMFF94s/OpenMM geometric relaxation';

  const policyEnMap: Record<string, string> = {
    auto_safe: 'conservative retention of catalytic metals and essential cofactors',
    retain_cofactors: 'retention of cofactors and metal centers',
    keep_metals_and_cofactors: 'retention of catalytic metals and cofactors',
    remove_all: 'removal of bulk crystallographic waters',
    keep_crystal_waters: 'retention of pocket crystallographic waters',
    keep_conserved: 'retention of conserved pocket hydration waters',
    retain_key: 'retention of conserved pocket hydration waters',
    auto: 'adaptive conservation of essential pocket features',
    p2rank: 'automated pocket geometry detection (P2Rank)',
    fpocket: 'cavity detection (fpocket)',
    manual: 'explicit pocket coordinate specification',
    binding_site_residues: 'key active-site residue guidance',
  };
  const rawWater = String(manifest.water_policy ?? config.water_policy ?? 'auto');
  const rawHet = String(manifest.heterogen_policy ?? config.heterogen_policy ?? 'auto_safe');
  const rawPocketSrc = String(config.box_source ?? config.pocket_predictor ?? 'p2rank');
  const isPrimaryViewing = !rd.primary_candidate_id || activeCandidateId === rd.primary_candidate_id;

  const methodsParagraph =
    methodsLang === 'zh'
      ? `分子对接与互作解析通过独立工作台 AgroDock（计算档位：${tierName}）完成。受体蛋白按规范化准备流程保留必要催化杂原子及辅因子（水处理策略：${policyValueLabel(rawWater, 'zh')}；非蛋白策略：${policyValueLabel(rawHet, 'zh')}），并在实验 pH ${phVal} 条件下利用 PropKa 与质子化规则确定可电离残基电荷态。结合位点由 ${policyValueLabel(rawPocketSrc, 'zh')} 定位确定（搜索中心 [${centerText}] Å，边界尺寸 [${sizeText}] Å³，随机种子 ${config.seed ?? 42}）。构象搜索与评估采用 ${engineSummaryZh}。所有输出构象均经过 PoseBusters 物理化学几何合规检查，并使用 PLIP 原子级几何判据提取蛋白-配体氢键、金属配位、疏水、π-π 堆积及静电接触。`
      : `Molecular docking and interaction profiling were performed using AgroDock (${tierName}). The receptor structure was standardized by ${policyEnMap[rawHet] ?? 'preserving essential cofactors'} and ${policyEnMap[rawWater] ?? 'automated solvent handling'}, with ionizable residue protonation states assigned at pH ${phVal} using PROPKA3. The binding site was defined via ${policyEnMap[rawPocketSrc] ?? 'automated pocket identification'} (grid center [${centerText}] Å, box size [${sizeText}] Å³, random seed ${config.seed ?? 42}). Conformational sampling and scoring employed ${engineSummaryEn}. All generated poses were audited against PoseBusters stereochemical and geometric validity criteria, and protein-ligand interactions (hydrogen bonds, metal coordination, hydrophobic contacts, π-π stacking, and electrostatic bridges) were annotated at atomic resolution using PLIP.`;

  const copyMethods = async () => {
    try {
      await navigator.clipboard.writeText(methodsParagraph);
      setCopiedMethods(true);
      window.setTimeout(() => setCopiedMethods(false), 2000);
    } catch {
      // fallback
    }
  };

  const downloadBundle = async () => {
    setBundleDownloading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}`);
      if (!response.ok) {
        const body = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
        setBundleCheck({ ok: false, detail: body.detail || `HTTP ${response.status}` });
        return;
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `agrodock_research_bundle_${result.task_id.slice(0, 8)}.zip`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (error: any) {
      setBundleCheck({ ok: false, detail: error?.message || pick('科研包下载失败', 'Research bundle download failed') });
    } finally {
      setBundleDownloading(false);
    }
  };

  const checkBundleCandidate = async () => {
    if (!activeCandidateId) return;
    setBundleChecking(true);
    setBundleCheck(null);
    try {
      const response = await fetch(`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}/candidate/${encodeURIComponent(activeCandidateId)}`);
      const body = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
      setBundleCheck({ ok: response.ok, ...body });
    } catch (error: any) {
      setBundleCheck({ ok: false, detail: error?.message || pick('科研包核对失败', 'Bundle checksum verification failed') });
    } finally {
      setBundleChecking(false);
    }
  };

  const handleDirectExport = async (fmt: 'zip' | 'pdb' | 'pml' | 'sdf' | 'csv' | 'json') => {
    setExportingFmt(fmt);
    try {
      await exportDockingResults(result.task_id, fmt);
    } catch (err: any) {
      setBundleCheck({ ok: false, detail: err?.message || pick(`导出 ${fmt.toUpperCase()} 失败`, `Failed to export ${fmt.toUpperCase()}`) });
    } finally {
      setExportingFmt(null);
    }
  };

  const handlePdfClick = async () => {
    if (!onExportPdf) return;
    try {
      setIsPdfDownloading(true);
      await onExportPdf(activeCandidateId ?? undefined);
    } finally {
      setIsPdfDownloading(false);
    }
  };

  const recSha = manifest.prepared_receptor_sha256 || manifest.receptor_sha256 || null;

  return (
    <div className="space-y-6 text-sm">
      {/* Research Delivery & Provenance Hub */}
      <section className="rounded-2xl border-2 border-emerald-200 bg-gradient-to-br from-emerald-50/60 via-white to-white p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-bold text-emerald-700 uppercase tracking-wider">
              {pick('科研交付与档案输出', 'Research Delivery & Provenance')}
            </p>
            <h3 className="text-base font-bold text-slate-900 mt-1">
              {pick('一站式报告导出与可复现科研包', 'One-Stop Reports & Reproducible Archive')}
            </h3>
            <p className="text-xs text-slate-600 mt-1">
              {pick(
                '包含交互式 HTML 完整报告、PDF 摘要、TOP1 复合体 PDB、出版级 2D 互作 SVG、SHA-256 校验清单与 CLI 复现脚本。',
                'Includes interactive HTML report, academic PDF brief, TOP-1 complex PDB, 2D interaction SVG, SHA-256 manifest, and CLI repro script.',
              )}
            </p>
          </div>
          <span
            className={`text-xs font-bold px-3 py-1 rounded-full border ${
              result.research_bundle_available !== false
                ? 'bg-emerald-100 text-emerald-800 border-emerald-200'
                : 'bg-amber-100 text-amber-800 border-amber-200'
            }`}
          >
            {result.research_bundle_available !== false
              ? pick('✓ 科研包已封装就绪', '✓ Research Bundle Ready')
              : pick('按需实时打包', 'Packaged On-Demand')}
          </span>
        </div>

        <div className="mt-4 flex flex-wrap gap-2.5">
          <button
            type="button"
            onClick={() => void downloadBundle()}
            disabled={bundleDownloading}
            className="px-4 py-2.5 rounded-xl bg-emerald-700 text-white text-sm font-bold hover:bg-emerald-800 disabled:opacity-50 transition-colors shadow-sm"
          >
            {bundleDownloading
              ? pick('正在打包...', 'Packaging...')
              : pick('📦 下载完整科研复现包 (ZIP)', '📦 Download Research Bundle (ZIP)')}
          </button>
          <a
            href={`${API_BASE_URL}/report/html/${encodeURIComponent(result.task_id)}?lang=${lang}`}
            target="_blank"
            rel="noopener noreferrer"
            className="px-4 py-2.5 rounded-xl bg-slate-900 text-white text-sm font-bold hover:bg-slate-800 transition-colors"
          >
            {pick('🌐 浏览交互式 HTML 报告', '🌐 Open Interactive HTML Report')}
          </a>
          {onExportHtml && (
            <button
              type="button"
              onClick={() => onExportHtml(activeCandidateId ?? undefined)}
              className="px-4 py-2.5 rounded-xl border border-slate-300 bg-white text-slate-800 text-sm font-bold hover:bg-slate-50 transition-colors"
            >
              {pick('📄 导出独立 HTML 报告', '📄 Download Candidate HTML')}
            </button>
          )}
          {onExportPdf && (
            <button
              type="button"
              onClick={() => void handlePdfClick()}
              disabled={isPdfDownloading}
              className="px-4 py-2.5 rounded-xl border border-slate-300 bg-white text-slate-800 text-sm font-bold hover:bg-slate-50 disabled:opacity-50 transition-colors"
            >
              {isPdfDownloading
                ? pick('生成 PDF 中...', 'Generating PDF...')
                : pick('📑 导出 PDF 摘要报告', '📑 Download PDF Summary')}
            </button>
          )}
          <button
            type="button"
            onClick={() => void checkBundleCandidate()}
            disabled={!activeCandidateId || bundleChecking}
            className="px-4 py-2.5 rounded-xl border border-emerald-300 bg-emerald-50 text-emerald-800 text-sm font-semibold hover:bg-emerald-100 disabled:opacity-50 transition-colors"
          >
            {bundleChecking
              ? pick('核对中...', 'Verifying...')
              : pick('🔍 核对候选哈希与科研包一致性', '🔍 Verify Candidate SHA-256')}
          </button>
        </div>

        <div className="mt-4 pt-3.5 border-t border-emerald-100 flex flex-wrap items-center gap-2">
          <span className="text-xs font-bold text-slate-600 mr-1">{pick('结构与原始数据直出：', 'Direct Data Exports:')}</span>
          {(['pdb', 'pml', 'sdf', 'csv', 'json', 'zip'] as const).map((fmt) => (
            <button
              key={fmt}
              type="button"
              disabled={exportingFmt === fmt}
              onClick={() => void handleDirectExport(fmt)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-mono font-bold text-slate-700 hover:border-emerald-400 hover:text-emerald-800 disabled:opacity-50"
            >
              {exportingFmt === fmt
                ? '...'
                : fmt === 'pdb'
                  ? pick('TOP1 复合物 (.PDB)', 'TOP-1 Complex (.PDB)')
                  : fmt === 'pml'
                    ? pick('PyMOL 会话 (.PML)', 'PyMOL Script (.PML)')
                    : fmt === 'sdf'
                      ? pick('全构象 (.SDF)', 'All Poses (.SDF)')
                      : fmt === 'zip'
                        ? pick('全套结构 (.ZIP)', 'All Structures (.ZIP)')
                        : `.${fmt.toUpperCase()}`}
            </button>
          ))}
        </div>

        <div className="mt-3 rounded-xl bg-white/90 border border-slate-200 px-4 py-3 text-xs text-slate-600">
          <span className="font-bold text-slate-800">{pick('科研包内含材料清单：', 'Archive Contents: ')}</span>
          <span className="font-mono">report.html · top1_complex.pdb · pymol_view.pml · 2d_interaction.svg · candidates.json · decision.json · checksums.json · reproduce.sh · analysis/*.json</span>
        </div>

        {bundleCheck && (
          <div className={`mt-3 rounded-xl border px-4 py-3 text-xs ${bundleCheck.ok && bundleCheck.sdf_matches ? 'border-emerald-300 bg-emerald-50 text-emerald-900' : 'border-rose-200 bg-rose-50 text-rose-800'}`}>
            {bundleCheck.ok ? (
              <div className="space-y-1">
                <div className="font-bold">
                  {pick('✓ 校验通过：', '✓ Checksum Verified: ')}
                  {bundleCheck.sdf_matches
                    ? isPrimaryViewing
                      ? pick('当前 Top-1 正式交付构象与科研包内 SDF 字节级哈希完全一致', 'Active Top-1 candidate SDF matches research bundle SHA-256 byte-for-byte')
                      : pick('当前选中备选构象与科研包归档记录的 SDF 字节级哈希完全一致', 'Selected pose SDF matches archived record in research bundle')
                    : pick('候选记录已定位，但构象哈希与科研包封装对象存在差异', 'Candidate located, but SDF hash differs from primary archived bundle')}
                </div>
                <div className="text-xs font-mono break-all text-slate-700">
                  {isPrimaryViewing ? pick('正式首选交付', 'Primary Delivery') : pick('备选构象', 'Alternate Pose')} | {bundleCheck.bundle} | bundle_sha256: {String(bundleCheck.bundle_sha256 || '').slice(0, 24)}… | pose_sha256: {String(bundleCheck.pose_sdf_sha256 || '').slice(0, 24)}…
                </div>
              </div>
            ) : (
              <div className="font-semibold">
                {pick('核对未通过：', 'Verification failed: ')}
                {localizeBackendPhrase(bundleCheck.detail, lang) || pick('当前状态暂不可核对', 'Verification unavailable')}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Publication Methods Paragraph */}
      <section className="rounded-2xl border border-indigo-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <p className="text-xs font-bold text-indigo-600 uppercase tracking-wider">Publication Methods</p>
            <h3 className="text-base font-bold text-slate-900 mt-0.5">
              {pick('自动生成论文方法学段落（实参填充，可直接引用）', 'Manuscript Methods Paragraph (Parameterized & Copy-Ready)')}
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs font-semibold">
              <button
                type="button"
                onClick={() => setMethodsLang('zh')}
                className={`px-3 py-1 rounded-md transition-colors ${methodsLang === 'zh' ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600'}`}
              >
                中文版本
              </button>
              <button
                type="button"
                onClick={() => setMethodsLang('en')}
                className={`px-3 py-1 rounded-md transition-colors ${methodsLang === 'en' ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600'}`}
              >
                English Version
              </button>
            </div>
            <button
              type="button"
              onClick={() => void copyMethods()}
              className="px-3.5 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-bold hover:bg-indigo-700 transition-colors"
            >
              {copiedMethods ? pick('✓ 已复制', '✓ Copied') : pick('📋 一键复制', '📋 Copy')}
            </button>
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-800 leading-relaxed select-all">
          {methodsParagraph}
        </div>
      </section>

      {/* Protocol & Parameters */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Panel title={pick('计算档位与采样参数', 'Tier & Sampling Parameters')}>
          <Row label={pick('工作台版本 / 档位', 'Tier / Protocol')} value={`${tierName} (${modeNameLabel(mode, lang)})`} />
          <Row label={pick('任务编号 / 决策 ID', 'Task / Decision ID')} value={`${result.task_id.slice(0, 12)} / ${String(rd.decision_id ?? '—')}`} />
          <Row label={pick('打分与重排协议', 'Scoring Stack')} value={config.scoring_function ? `${String(config.scoring_function).toUpperCase()} + 3D-CNN` : 'Vinardo + GNINA 3D-CNN'} />
          <Row label={pick('口袋中心坐标 (Å)', 'Box Center (Å)')} value={centerText} />
          <Row label={pick('搜索盒尺寸 (Å)', 'Box Size (Å)')} value={sizeText} />
          <Row label={pick('位点来源', 'Site Source')} value={policyValueLabel(config.box_source ?? config.pocket_predictor ?? 'p2rank', lang)} />
          <Row label={pick('采样深度 / 构象数', 'Sampling Depth')} value={`exhaustiveness ${config.exhaustiveness ?? 16} · modes ${config.num_modes ?? 9} · conf ${config.num_conformers ?? 1}`} />
          <Row label={pick('随机种子 (Seed)', 'Random Seed')} value={config.seed ?? 42} />
        </Panel>

        <Panel title={pick('受体准备、水分子策略与哈希溯源', 'Receptor Prep, Hydration & Provenance')}>
          <Row label={pick('准备状态', 'Prep Status')} value={policyValueLabel(manifest.status ?? 'prepared', lang)} />
          <Row label={pick('构建引擎', 'Prep Engine')} value={manifest.engine ?? manifest.pdbqt_conversion_method ?? 'OpenBabel + PROPKA3'} />
          <Row label={pick('蛋白链 / 原子数', 'Chains / Atoms')} value={`${(manifest.chains ?? ['A']).join(', ')} (${manifest.atom_count ?? '—'})`} />
          <Row label={pick('实验 pH / 质子化', 'pH & Protonation')} value={`pH ${phVal} · ${policyValueLabel(manifest.protonation_policy ?? 'propka_ph', lang)}`} />
          <Row label={pick('非蛋白与水策略', 'HETATM / Water Policy')} value={`${policyValueLabel(manifest.heterogen_policy ?? config.heterogen_policy ?? 'auto_safe', lang)} / ${policyValueLabel(manifest.water_policy ?? config.water_policy ?? 'auto', lang)}`} />
          <Row label={pick('保留杂原子/辅因子', 'Retained Heterogens')} value={(manifest.retained_heterogens ?? Object.keys(manifest.kept_heterogen_atom_counts ?? {})).join(', ') || pick('无', 'None')} />
          <Row label={pick('PDBFixer 结构修复', 'PDBFixer Repair')} value={manifest.pdbfixer_applied ? pick('已应用', 'Applied') : pick('无需或未启用', 'Not needed / off')} />
          <Row label={pick('标准受体 SHA-256', 'Receptor SHA-256')} value={recSha ? `${String(recSha).slice(0, 20)}…` : pick('本地任务生成', 'Generated locally')} />
        </Panel>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Panel title={pick('当前候选配体化学态', 'Active Ligand Microstate')}>
          <Row label={pick('选中候选 ID', 'Candidate ID')} value={activeCandidateId ? activeCandidateId.slice(0, 20) : '—'} />
          <Row label={pick('化学态 ID', 'Chemical State ID')} value={chemicalStateIdOf(currentPose)?.slice(0, 20) ?? pick('默认态', 'Default')} />
          <Row label={pick('形式电荷', 'Formal Charge')} value={state.formal_charge ?? 0} />
          <Row label={pick('保留异构/质子态数', 'Protomers / Microstates')} value={`${state.retained_protomer_count ?? 1} / ${state.retained_microstate_count ?? 1}`} />
          <Row label="SMILES" value={state.smiles ?? result.ligand_input ?? pick('由上传 SDF 解析', 'Parsed from SDF')} />
        </Panel>

        <Panel title={pick('质控警告与结构修复日志', 'QC Alerts & Structural Repair Log')}>
          <Row label={pick('原子名还原条目', 'Atom Names Restored')} value={(air.restored_atoms ?? []).length} />
          <Row label={pick('局部补全残基数', 'Repaired Residues')} value={repaired.length} />
          <Row
            label={pick('结构分辨率 / 来源', 'Resolution / Source')}
            value={structureQuality.resolution_angstrom ? `${structureQuality.resolution_angstrom} Å (${structureQuality.method || 'Exp.'})` : (structureQuality.method || pick('输入 PDB 结构', 'Input PDB'))}
          />
          <Row
            label={pick('状态覆写告警', 'Prep Warnings')}
            value={(manifest.scientific_warnings ?? []).length > 0 ? manifest.scientific_warnings.map((w: any) => localizeBackendPhrase(w, lang)).join('; ') : pick('无异常告警', 'None')}
          />
          <Row label={pick('逐态第二评分覆盖', 'Cross-State Scoring')} value={stateCoverage.length > 0 ? pick(`${stateCoverage.length} 个化学态已记录`, `${stateCoverage.length} states recorded`) : pick('单态/标准覆盖', 'Single / standard state')} />
        </Panel>
      </section>
    </div>
  );
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <h4 className="text-base font-bold text-slate-900 mb-3 pb-2 border-b border-slate-100">{title}</h4>
      <div className="space-y-2">{children}</div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-3 py-1 text-xs border-b border-slate-50 last:border-0">
      <span className="text-slate-500 font-medium shrink-0">{label}</span>
      <span className="text-slate-900 font-semibold font-mono text-right break-all">{String(value)}</span>
    </div>
  );
}
