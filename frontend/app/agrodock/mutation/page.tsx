'use client';

import { useEffect, useState, useRef } from 'react';
import Link from 'next/link';
import FileUpload from '@/components/FileUpload';
import MoleculeViewer from '@/components/MoleculeViewer';
import { Sparkles, Download, RefreshCw, AlertTriangle, ShieldAlert, CheckCircle2 } from 'lucide-react';
import { useI18n } from '@/lib/i18n';
import {
  getAgroProfiles,
  listAgroDemoCases,
  getAgroDemoCaseFile,
  startAgroMutationScan,
  getAgroMutationScan,
  listAgroMutationScans,
  downloadAgroMutationReport,
  type AgroTierKey,
  type AgroProfilesResponse,
  type AgroDemoCaseItem,
  type AgroMutationScanJob,
  type AgroMutationScanResultItem,
} from '@/lib/api';

function riskBadge(
  level: string,
  item?: Partial<AgroMutationScanResultItem>,
  isEn = false,
) {
  if (level === 'out_of_binding_domain' || item?.domain_status === 'out_of_binding_domain') {
    return {
      text: isEn ? 'Out of Domain (Check Folding/NTSR)' : (item?.priority_tier_label_zh || '超出结合口袋适用域 (查折叠/NTSR)'),
      cls: 'bg-slate-100 text-slate-700 border-slate-300',
    };
  }
  const hasCatalyticAxis = Boolean(item && (item.catalytic_risk_score != null || item.esm2_neg_llr != null));
  if (level === 'high_resistance_risk') {
    return {
      text: isEn
        ? (hasCatalyticAxis ? 'Tier 1 · High Resistance Risk' : 'Tier 1 · Strong Binding Disruption')
        : (item?.priority_tier_label_zh || (hasCatalyticAxis ? '第一梯队 · 高抗药风险' : '第一梯队 · 强结合破坏')),
      cls: 'bg-rose-50 text-rose-800 border-rose-200',
    };
  }
  if (level === 'moderate_or_catalytic_risk') {
    return {
      text: isEn
        ? (hasCatalyticAxis ? 'Tier 2 · Second-Shell / Catalytic' : 'Tier 2 · Moderate Perturbation')
        : (item?.priority_tier_label_zh || (hasCatalyticAxis ? '第二梯队 · 二壳层/催化风险' : '第二梯队 · 中度结合扰动')),
      cls: 'bg-amber-50 text-amber-800 border-amber-200',
    };
  }
  return {
    text: isEn ? 'Tier 3 · Retained / Low Risk' : (item?.priority_tier_label_zh || '第三梯队 · 低扰动 / 轮换保留'),
    cls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
  };
}

function spatialZoneFallback(r: AgroMutationScanResultItem, isEn = false): string {
  if (!isEn && r.spatial_zone_label_zh) return r.spatial_zone_label_zh;
  const wt = r.wt_target_min_dist_A;
  const mut = r.mutant_target_min_dist_A;
  const vals = [wt, mut].filter((v): v is number => v != null && Number.isFinite(v));
  const dMin = vals.length ? Math.min(...vals) : null;
  if (r.mechanism_classification === 'distal_non_perturbing' || (dMin != null && dMin > 15.0)) {
    return isEn ? 'Out of Domain (>15 A)' : '远端适用域外 (>15 Å)';
  }
  if ((wt != null && wt <= 5.5) || (dMin != null && dMin <= 5.5)) {
    return isEn ? 'Direct Pocket (<=5.5 A)' : '直连结合口袋 (≤5.5 Å)';
  }
  if (dMin != null && dMin <= 9.5) {
    return isEn ? 'Second-Shell (5.5-9.5 A)' : '二壳层变构邻域 (5.5–9.5 Å)';
  }
  return isEn ? 'Outer Transition (9.5-15 A)' : '外围过渡区 (9.5–15 Å)';
}

function formatNum(v: number | null | undefined, digits = 3, signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return signed && v >= 0 ? `+${v.toFixed(digits)}` : v.toFixed(digits);
}

function formatMutWall(v: string | number | null | undefined, isEn = false): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number') return isEn ? `~${v} s/mut` : `~${v} s/对`;
  const s = String(v).trim();
  if (!s) return '';
  if (isEn) return s.replace('/对', '/mut');
  return s.includes('s') ? s : `~${s} s/对`;
}

const MUT_DEMO_EN: Record<string, { title: string; subtitle: string }> = {
  mut_cytb_azo: {
    title: 'Mitochondrial Cytb (Qo) + Azoxystrobin Resistance Scan',
    subtitle: 'Canonical QoI fungicide resistance benchmark comparing G143A (strong clash) vs. F129L (moderate pi-stacking loss)',
  },
};

export default function AgroDockMutationPage() {
  const { lang, isEn, pick } = useI18n();
  const [tier, setTier] = useState<AgroTierKey>('standard');
  const [profiles, setProfiles] = useState<AgroProfilesResponse | null>(null);
  const [demoCases, setDemoCases] = useState<AgroDemoCaseItem[]>([]);
  const [selectedDemoId, setSelectedDemoId] = useState<string>('mut_cytb_azo');

  const [receptorFile, setReceptorFile] = useState<File | null>(null);
  const [poseFile, setPoseFile] = useState<File | null>(null);
  const [receptorPreview, setReceptorPreview] = useState<string | null>(null);
  const [posePreview, setPosePreview] = useState<string | null>(null);

  const [mutationsInput, setMutationsInput] = useState('A:G143A,A:F129L');
  const [enableCatalyticAxis, setEnableCatalyticAxis] = useState(true);
  const [allowLocalIfd, setAllowLocalIfd] = useState(false);

  const [activeJob, setActiveJob] = useState<AgroMutationScanJob | null>(null);
  const [historyScans, setHistoryScans] = useState<AgroMutationScanJob[]>([]);
  const [loadingHistoryId, setLoadingHistoryId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refreshHistory = async () => {
    try {
      const res = await listAgroMutationScans();
      setHistoryScans(res.scans || []);
    } catch {
      /* ignore background fetch errors */
    }
  };

  useEffect(() => {
    getAgroProfiles()
      .then((res) => {
        setProfiles(res);
        if (res.effective_profile) {
          setTier(res.effective_profile);
          setEnableCatalyticAxis(res.effective_profile !== 'fast');
          setAllowLocalIfd(res.effective_profile === 'pro');
        }
      })
      .catch(() => {});

    listAgroDemoCases('mutation')
      .then((res) => {
        setDemoCases(res.cases || []);
        const first = res.cases?.[0];
        if (first) {
          setSelectedDemoId(first.case_id);
          if (first.defaults?.mutations) {
            setMutationsInput(String(first.defaults.mutations));
          }
        }
      })
      .catch(() => {});

    void refreshHistory();

    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  useEffect(() => {
    if (!receptorFile) return;
    const reader = new FileReader();
    reader.onload = (e) => setReceptorPreview((e.target?.result as string) || null);
    reader.readAsText(receptorFile);
  }, [receptorFile]);

  useEffect(() => {
    if (!poseFile) return;
    const reader = new FileReader();
    reader.onload = (e) => setPosePreview((e.target?.result as string) || null);
    reader.readAsText(poseFile);
  }, [poseFile]);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const pollJobStatus = (jobId: string) => {
    stopPolling();
    pollRef.current = setInterval(async () => {
      try {
        const job = await getAgroMutationScan(jobId);
        setActiveJob(job);
        if (job.status === 'completed' || job.status === 'failed') {
          stopPolling();
          setIsSubmitting(false);
          void refreshHistory();
        }
      } catch (e: any) {
        stopPolling();
        setIsSubmitting(false);
        setError(e?.message || pick('轮询扫描任务状态失败', 'Failed to poll scan status'));
      }
    }, 1500);
  };

  const handleLoadDemoFiles = async (caseId: string, preserveUserConfig = false) => {
    try {
      setError(null);
      const [rec, lig] = await Promise.all([
        getAgroDemoCaseFile(caseId, 'receptor'),
        getAgroDemoCaseFile(caseId, 'ligand'),
      ]);
      setReceptorPreview(rec.content);
      setPosePreview(lig.content);
      setReceptorFile(null);
      setPoseFile(null);
      const demo = demoCases.find((c) => c.case_id === caseId);
      if (demo?.defaults?.mutations && (!preserveUserConfig || !mutationsInput.trim())) {
        setMutationsInput(String(demo.defaults.mutations));
      }
      if (!preserveUserConfig && (demo?.recommended_tier === 'fast' || demo?.recommended_tier === 'standard' || demo?.recommended_tier === 'pro')) {
        setTier(demo.recommended_tier);
      }
    } catch (e: any) {
      setError(e?.message || pick('加载示范结构预览失败', 'Failed to load demo complex preview'));
    }
  };

  const handleSelectHistoryJob = async (job: AgroMutationScanJob) => {
    try {
      setError(null);
      setLoadingHistoryId(job.job_id);
      const fullJob = await getAgroMutationScan(job.job_id);
      setActiveJob(fullJob);
    } catch (e: any) {
      setActiveJob(job);
      setError(e?.message || pick('加载历史突变扫描详情失败', 'Failed to load historical mutation scan'));
    } finally {
      setLoadingHistoryId(null);
    }
  };

  const handleSubmit = async (useDemoId?: string) => {
    try {
      setError(null);
      const mutText = mutationsInput.trim();
      if (!mutText) {
        setError(pick('请输入至少一个突变位点（例如 A:G143A,A:F129L）', 'Enter at least one point mutation (e.g., A:G143A,A:F129L)'));
        return;
      }

      const targetDemo = useDemoId || (!receptorFile || !poseFile ? selectedDemoId : undefined);
      if (!targetDemo && (!receptorFile || !poseFile)) {
        setError(pick('请上传野生型受体 PDB 和结合构象 SDF，或使用内置示范案例运行', 'Upload WT receptor PDB and ligand SDF, or click Run Demo'));
        return;
      }

      setIsSubmitting(true);
      if (targetDemo && (!receptorPreview || !posePreview)) {
        await handleLoadDemoFiles(targetDemo, true);
      }

      const job = await startAgroMutationScan({
        mutations: mutText,
        tier,
        demoCaseId: receptorFile && poseFile ? undefined : targetDemo,
        allowLocalIfd: allowLocalIfd || tier === 'pro',
        enableCatalyticAxis,
        wtReceptorFile: receptorFile,
        wtPoseFile: poseFile,
      });
      setActiveJob(job);
      pollJobStatus(job.job_id);
    } catch (e: any) {
      setIsSubmitting(false);
      setError(e?.message || pick('启动抗药性突变扫描失败', 'Failed to start resistance mutation scan'));
    }
  };

  const handleExportCsv = () => {
    if (!activeJob?.results?.length) return;
    const headers = [
      'mutation_id',
      'label',
      'priority_tier',
      'priority_tier_label_zh',
      'resistance_risk_level',
      'domain_status',
      'shell_tier',
      'spatial_zone_label_zh',
      'binding_axis_ddg_kcal',
      'catalytic_risk_score',
      'esm2_neg_llr',
      'integrated_disruption_score',
      'steric_clash_introduced',
      'weak_signal_noise_zone',
      'flexible_ligand_ifd_warning',
      'ntsr_followup_recommended',
      'wt_target_min_dist_A',
      'mutant_target_min_dist_A',
      'mechanism_classification',
      'wall_s',
      'action_recommendation',
      'interpretation',
    ];
    const escapeCell = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const rows = activeJob.results.map((r) => headers.map((h) => escapeCell((r as any)[h])).join(','));
    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agrodock_mutation_scan_${activeJob.job_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportReport = async (fmt: 'html' | 'md') => {
    if (!activeJob) return;
    try {
      setError(null);
      await downloadAgroMutationReport(activeJob.job_id, fmt, lang);
    } catch (e: any) {
      setError(e?.message || pick('导出抗药性机制报告失败', 'Failed to export mutation report'));
    }
  };

  const tierCards = profiles?.profiles || [
    { key: 'fast' as AgroTierKey, name: 'AgroDock-Fast', label_zh: '个人电脑纯 CPU 结合轴', label_en: 'CPU Binding-Axis Screen', estimated_mut_wall_s: '2.5–4.0 s/对 (CPU)', highlights_zh: ['无需 GPU，原位 + Vinardo/CNN 快速扰动'] },
    { key: 'standard' as AgroTierKey, name: 'AgroDock-Standard', label_zh: '单卡 GPU 双轴平衡', label_en: 'Single-GPU Dual-Axis', estimated_mut_wall_s: '7–9 s/对', highlights_zh: ['ipTM 共折叠亲和 + ESM-2 双轴评估'] },
    { key: 'pro' as AgroTierKey, name: 'AgroDock-Pro', label_zh: '全物理 IFD 旗舰', label_en: 'Full-Physics IFD Flagship', estimated_mut_wall_s: '~11.6 s/对', highlights_zh: ['双轴 + OpenMM 局部诱导契合精修'] },
  ];

  const progressPct = activeJob && activeJob.total_mutations > 0
    ? Math.round((activeJob.completed_count / activeJob.total_mutations) * 100)
    : 0;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-emerald-100 bg-white px-4 py-3 text-xs text-gray-600 shadow-xs">
        {pick(
          '协同评估农药靶标位点突变引起的配体结合扰动（Binding Axis）与催化几何/演化保守风险（Catalytic & ESM-2 Axis），支持纯 CPU Fast 筛选与 GPU 双轴旗舰精算。',
          'Jointly evaluates ligand binding perturbation (Binding Axis) and catalytic geometry / evolutionary conservation risk (Catalytic & ESM-2 Axis) across target SNPs, from CPU Fast triage to GPU dual-axis IFD.',
        )}
      </div>

      {error && (
        <div className="rounded-lg border-2 border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 shadow-sm">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* 左侧：输入与能力版本配置 */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-bold text-gray-900 flex items-center gap-2">
                <span className="inline-block w-1 h-5 bg-emerald-600 rounded"></span>
                {pick('野生型复合物与突变列表', 'Wild-Type Complex & Mutations')}
              </h2>
              <button
                type="button"
                data-testid="load-run-mut-demo"
                onClick={() => {
                  void (async () => {
                    await handleLoadDemoFiles(selectedDemoId, true);
                    await handleSubmit(selectedDemoId);
                  })();
                }}
                disabled={isSubmitting}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-50 text-emerald-800 border border-emerald-200 hover:bg-emerald-100 disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5 text-emerald-600" />
                {pick('按当前设置运行示范 (Cytb Qo)', 'Run Demo (Cytb Qo)')}
              </button>
            </div>

            {demoCases.length > 0 && (
              <div className="rounded-lg border border-emerald-100 bg-emerald-50/40 p-3 text-xs space-y-1">
                <div className="font-bold text-emerald-900">
                  {isEn ? (MUT_DEMO_EN[demoCases[0].case_id]?.title || demoCases[0].title) : demoCases[0].title}
                </div>
                <div className="text-emerald-800/80">
                  {isEn ? (MUT_DEMO_EN[demoCases[0].case_id]?.subtitle || demoCases[0].subtitle) : demoCases[0].subtitle}
                </div>
              </div>
            )}

            <FileUpload
              label={pick('野生型受体 PDB 文件（不传则自动使用示范受体）', 'Wild-Type Receptor PDB (leave blank for demo)')}
              accept=".pdb,.PDB"
              file={receptorFile}
              onFileChange={setReceptorFile}
            />

            <FileUpload
              label={pick('野生型结合配体构象 SDF（不传则自动使用示范构象）', 'Wild-Type Bound Ligand Pose SDF (leave blank for demo)')}
              accept=".sdf,.SDF"
              file={poseFile}
              onFileChange={setPoseFile}
            />

            <div>
              <label className="block text-xs font-bold text-gray-700 mb-1.5">
                {pick('突变位点列表（逗号 / 空格 / 换行分隔，最多 16 个）', 'Mutation List (comma / space / newline separated, max 16)')}
              </label>
              <textarea
                rows={3}
                value={mutationsInput}
                onChange={(e) => setMutationsInput(e.target.value)}
                placeholder={pick('例如 A:G143A, A:F129L', 'e.g. A:G143A, A:F129L')}
                className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm font-mono focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500"
              />
            </div>

            <div>
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="text-xs font-bold text-gray-700">{pick('选择 AgroDock 能力版本', 'Select AgroDock Tier')}</span>
                {(isEn ? profiles?.hardware_summary_en : profiles?.hardware_summary_zh) && (
                  <span className="text-xs text-slate-600 bg-slate-100 px-2 py-0.5 rounded-full border border-slate-200">
                    {isEn ? profiles?.hardware_summary_en : profiles?.hardware_summary_zh}
                  </span>
                )}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {tierCards.map((c: any) => {
                  const readiness = c.readiness_status || (c.eligible === false ? 'blocked' : 'ready');
                  const isBlocked = readiness === 'blocked';
                  const isBorderline = readiness === 'borderline';
                  const active = !isBlocked && tier === c.key;
                  const wallTxt = formatMutWall(isEn ? (c.estimated_mut_wall_en || c.estimated_mut_wall_s) : c.estimated_mut_wall_s, isEn);
                  const blockerText = isEn
                    ? ((c.blockers_en && c.blockers_en[0]) || c.blockers?.[0] || '')
                    : (c.blockers?.[0] || '');
                  return (
                    <button
                      key={c.key}
                      type="button"
                      disabled={isBlocked}
                      title={isBlocked ? `${pick('当前硬件暂不支持：', 'Unsupported on current hardware: ')}${blockerText}` : undefined}
                      onClick={() => {
                        if (isBlocked) return;
                        setTier(c.key);
                        setEnableCatalyticAxis(c.key !== 'fast');
                        setAllowLocalIfd(c.key === 'pro');
                      }}
                      className={`p-3 rounded-lg border-2 text-left transition-all flex flex-col justify-between ${
                        isBlocked
                          ? 'border-slate-200 bg-slate-100 opacity-65 cursor-not-allowed'
                          : active
                            ? 'border-emerald-600 bg-emerald-50'
                            : isBorderline
                              ? 'border-amber-300 bg-amber-50/40 hover:border-amber-400'
                              : 'border-gray-200 bg-white hover:border-emerald-300'
                      }`}
                    >
                      <div>
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-bold text-gray-900">{c.name}</span>
                          {isBlocked ? (
                            <span className="text-xs font-bold text-rose-700">{pick('不可用', 'Locked')}</span>
                          ) : isBorderline ? (
                            <span className="text-xs font-bold text-amber-700">{pick('临界', 'Tight')}</span>
                          ) : c.is_recommended ? (
                            <span className="text-xs font-bold text-emerald-700">{pick('推荐', 'Rec.')}</span>
                          ) : null}
                        </div>
                        <div className="text-xs text-gray-600 mt-1 line-clamp-2">
                          {isEn
                            ? (c.key === 'fast' ? 'CPU Binding-Axis' : c.key === 'standard' ? 'GPU Dual-Axis' : 'Full IFD Flagship')
                            : c.label_zh}
                        </div>
                      </div>
                      {wallTxt && (
                        <div className="text-xs font-mono text-emerald-700 mt-1.5">{wallTxt}</div>
                      )}
                      {isBlocked && blockerText && (
                        <div className="text-xs text-rose-700 mt-1 leading-snug">{blockerText}</div>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
              <label className="flex items-center gap-2 p-2.5 rounded-lg border border-gray-200 bg-gray-50 cursor-pointer">
                <input
                  type="checkbox"
                  checked={enableCatalyticAxis}
                  onChange={(e) => setEnableCatalyticAxis(e.target.checked)}
                  className="accent-emerald-600"
                />
                <span>{pick('启用催化几何 + ESM-2 演化轴', 'Enable Catalytic + ESM-2 Axis')}</span>
              </label>
              <label className="flex items-center gap-2 p-2.5 rounded-lg border border-gray-200 bg-gray-50 cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowLocalIfd || tier === 'pro'}
                  disabled={tier === 'pro'}
                  onChange={(e) => setAllowLocalIfd(e.target.checked)}
                  className="accent-emerald-600"
                />
                <span>{pick('启用局部侧链 IFD 弛豫', 'Force Local Side-Chain IFD')}</span>
              </label>
            </div>

            <button
              type="button"
              onClick={() => void handleSubmit()}
              disabled={isSubmitting}
              className="w-full py-3 rounded-lg bg-gradient-to-r from-green-600 to-emerald-600 text-white font-bold text-sm shadow-md hover:from-green-700 hover:to-emerald-700 disabled:opacity-50"
            >
              {isSubmitting ? pick('正在执行双轴突变扫描...', 'Running Dual-Axis Scan...') : pick('开始抗药性突变扫描', 'Run Resistance Mutation Scan')}
            </button>

            <details className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3 text-xs text-slate-700">
              <summary className="cursor-pointer font-bold text-emerald-900 select-none">
                {pick('输入前 3 项质检与算力档位选型指引（点击展开）', 'Pre-Submission Input QC & Tier Selection Guide (Expand)')}
              </summary>
              <ul className="mt-2 space-y-1.5 list-disc pl-4 leading-relaxed">
                <li>
                  {isEn
                    ? <><strong>Homolog Numbering Alignment</strong>: Verify chain IDs and WT amino acid positions via sequence alignment when using a homologous crystal or predicted structure.</>
                    : <><strong>跨物种序列比对校号</strong>：若采用同源结构替代靶标物种，务必先经过双序列比对确认链名与残基编号完全一致，防止同残基名误投。</>}
                </li>
                <li>
                  {isEn
                    ? <><strong>Pharmacological Pocket Match</strong>: For multi-site targets (e.g., pore blockers vs. subunit-interface modulators), ensure the SDF occupies the exact target pocket.</>
                    : <><strong>多药理口袋区分</strong>：同一靶标存在多个非重叠结合腔（如 GABA 孔道阻断剂 vs 跨膜亚基界面异噁唑啉类）时，须传入对应药理口袋的野生型结合构象 SDF。</>}
                </li>
                <li>
                  {isEn
                    ? <><strong>Cofactors &amp; Active Microstates</strong>: Retain HEM / Fe / Mg / FAD cofactors and physiological pH 7.4 microstates.{' '}
                        <Link href="/agrodock/mechanism?pillar=microstate" className="text-emerald-700 font-bold underline">Check Microstate Audit →</Link></>
                    : <><strong>金属/辅因子与活性微态</strong>：请保留受体中 HEM / Fe / Mg / FAD 辅因子及活性 pH 7.4 质子化态；不确定时可先至{' '}
                        <Link href="/agrodock/mechanism?pillar=microstate" className="text-emerald-700 font-bold underline">质子微态与金属螯合审计 →</Link></>}
                </li>
                <li>
                  {isEn
                    ? <><strong>Tier Guidance</strong>: Use <strong>AgroDock-Standard</strong> for routine SNPs; enable <strong>Local IFD</strong> or <strong>AgroDock-Pro</strong> for flexible leads (≥5 rot. bonds).</>
                    : <><strong>档位选型</strong>：日常田间 SNP 排雷推荐默认 <strong>AgroDock-Standard</strong>；含 ≥5 个可旋转键的长柔性先导或强位阻复核建议勾选<strong>局部侧链 IFD</strong> 或选用 <strong>AgroDock-Pro</strong>。</>}
                </li>
              </ul>
            </details>
          </div>

          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-gray-800">{pick('最近突变扫描任务', 'Recent Mutation Scans')}</h3>
              <button
                type="button"
                onClick={() => void refreshHistory()}
                className="text-xs text-gray-500 hover:text-emerald-700 flex items-center gap-1"
              >
                <RefreshCw className="w-3.5 h-3.5" /> {pick('刷新', 'Refresh')}
              </button>
            </div>
            {historyScans.length === 0 ? (
              <p className="text-xs text-gray-400">{pick('暂无历史扫描记录。', 'No scan history yet.')}</p>
            ) : (
              <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                {historyScans.map((s) => (
                  <button
                    key={s.job_id}
                    type="button"
                    onClick={() => void handleSelectHistoryJob(s)}
                    className={`w-full text-left p-2.5 rounded-lg border text-xs transition-colors ${
                      activeJob?.job_id === s.job_id ? 'border-emerald-500 bg-emerald-50/60' : 'border-gray-200 hover:bg-gray-50'
                    }`}
                  >
                    <div className="flex items-center justify-between font-bold text-gray-800">
                      <span className="truncate">
                        {s.tier_name}{(s.mutations?.length ?? 0) > 0 ? ` · ${s.mutations.join(', ')}` : ''}
                      </span>
                      <span className="text-xs font-mono px-1.5 py-0.5 rounded bg-gray-100">
                        {loadingHistoryId === s.job_id ? pick('读取中...', 'Loading...') : s.status}
                      </span>
                    </div>
                    <div className="text-xs text-gray-500 mt-0.5 truncate">{s.source} · {s.job_id}</div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* 右侧：双轴扫描结果与 3D 复合物 */}
        <div className="lg:col-span-7 space-y-5">
          {activeJob && (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-black px-2.5 py-0.5 rounded-full bg-emerald-600 text-white">
                      {activeJob.tier_name}
                    </span>
                    <span className="text-xs font-mono text-gray-500">{activeJob.job_id}</span>
                  </div>
                  <h3 className="text-base font-bold text-gray-900 mt-1">
                    {pick('扫描进度与双轴耐药风险排序', 'Scan Progress & Dual-Axis Risk Ranking')}（{activeJob.completed_count}/{activeJob.total_mutations}）
                  </h3>
                </div>
                {activeJob.results?.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleExportReport('html')}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-bold hover:bg-emerald-700"
                    >
                      <Download className="w-3.5 h-3.5" /> {pick('科研简报 (HTML)', 'Report (HTML)')}
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExportReport('md')}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-emerald-300 bg-emerald-50 text-xs font-bold text-emerald-800 hover:bg-emerald-100"
                    >
                      <Download className="w-3.5 h-3.5" /> Markdown
                    </button>
                    <button
                      type="button"
                      onClick={handleExportCsv}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-gray-300 text-xs font-bold text-gray-700 hover:bg-gray-50"
                    >
                      <Download className="w-3.5 h-3.5" /> CSV
                    </button>
                  </div>
                )}
              </div>

              <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === 'failed' ? 'bg-rose-500' : 'bg-emerald-500'
                  }`}
                  style={{ width: `${activeJob.status === 'completed' ? 100 : Math.max(8, progressPct)}%` }}
                />
              </div>

              {activeJob.error && (
                <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-800">
                  {pick('任务失败：', 'Scan failed: ')}{activeJob.error}
                </div>
              )}

              {activeJob.results?.length > 0 && (() => {
                const gs = activeJob.guidance_summary;
                const tierCounts = gs?.counts ?? {
                  total: activeJob.results.length,
                  tier1: activeJob.results.filter((x) => x.priority_tier === 'tier1_high_priority' || x.resistance_risk_level === 'high_resistance_risk').length,
                  tier2: activeJob.results.filter((x) => x.priority_tier === 'tier2_allosteric_or_catalytic' || x.resistance_risk_level === 'moderate_or_catalytic_risk').length,
                  tier3: activeJob.results.filter((x) => x.priority_tier === 'tier3_low_signal_or_retained' || x.resistance_risk_level === 'susceptible_or_neutral').length,
                  out_of_domain: activeJob.results.filter((x) => x.domain_status === 'out_of_binding_domain' || x.resistance_risk_level === 'out_of_binding_domain').length,
                  weak_noise_zone: activeJob.results.filter((x) => x.weak_signal_noise_zone).length,
                  flexible_ifd_warnings: activeJob.results.filter((x) => x.flexible_ligand_ifd_warning).length,
                };
                const headlineEn = [
                  tierCounts.tier1 > 0 ? `${tierCounts.tier1} site(s) in Tier 1 (priority validation)` : '',
                  tierCounts.tier2 > 0 ? `${tierCounts.tier2} site(s) in Tier 2 (second-shell/catalytic QC)` : '',
                  tierCounts.tier3 > 0 ? `${tierCounts.tier3} site(s) in Tier 3 (retained / low perturbation)` : '',
                  tierCounts.out_of_domain > 0 ? `${tierCounts.out_of_domain} site(s) out of domain (>15 A — check folding/NTSR)` : '',
                ].filter(Boolean).join('; ');
                return (
                  <div className="space-y-3 rounded-xl border border-emerald-200 bg-emerald-50/40 p-3.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-bold text-emerald-950 flex items-center gap-1.5">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        {pick('抗药性实战决策总览与适用域红线', 'Resistance Decision Summary & Applicability Redlines')}
                      </span>
                      {activeJob.ligand_profile?.rotatable_bonds != null && (
                        <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-white border border-emerald-200 text-slate-700">
                          {pick('配体可旋转键', 'Rot. Bonds')} {activeJob.ligand_profile.rotatable_bonds} · MW {activeJob.ligand_profile.mw ?? '—'} Da
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      <div className="rounded-lg bg-white border border-rose-200 p-2 text-center">
                        <div className="text-base font-black text-rose-700">{tierCounts.tier1}</div>
                        <div className="text-[11px] text-slate-600">{pick('第一梯队 · 优先验证', 'Tier 1 · Priority')}</div>
                      </div>
                      <div className="rounded-lg bg-white border border-amber-200 p-2 text-center">
                        <div className="text-base font-black text-amber-700">{tierCounts.tier2}</div>
                        <div className="text-[11px] text-slate-600">{pick('第二梯队 · 二壳/催化', 'Tier 2 · Allosteric')}</div>
                      </div>
                      <div className="rounded-lg bg-white border border-emerald-200 p-2 text-center">
                        <div className="text-base font-black text-emerald-700">{tierCounts.tier3}</div>
                        <div className="text-[11px] text-slate-600">{pick('第三梯队 · 轮换保留', 'Tier 3 · Retained')}</div>
                      </div>
                      <div className="rounded-lg bg-white border border-slate-300 p-2 text-center">
                        <div className="text-base font-black text-slate-700">{tierCounts.out_of_domain}</div>
                        <div className="text-[11px] text-slate-600">{pick('域外 (>15 Å 查 NTSR)', 'Out (>15 A -> NTSR)')}</div>
                      </div>
                    </div>

                    {(isEn ? headlineEn : gs?.headline_zh) && (
                      <p className="text-slate-800 leading-relaxed font-medium">{isEn ? headlineEn : gs?.headline_zh}</p>
                    )}

                    {tierCounts.out_of_domain > 0 && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-300 bg-slate-100 px-3 py-2 text-slate-800">
                        <span className="flex items-center gap-1.5 font-medium">
                          <ShieldAlert className="w-4 h-4 text-slate-700 shrink-0" />
                          {pick(
                            '适用域红线：远端零门控 (>15 Å) 不可判为“无抗性”，若田间呈抗性请排查折叠稳定性或代谢抗性 (NTSR)。',
                            'Domain Redline: Distal zero-physics gate (>15 A) does NOT mean susceptible—check folding stability or CYP450/NTSR.',
                          )}
                        </span>
                        <Link
                          href="/agrodock/mechanism?pillar=metabolism"
                          className="font-bold text-emerald-700 hover:underline whitespace-nowrap"
                        >
                          {pick('前往 CYP450 代谢软点 (NTSR) 审计 →', 'Open CYP450/NTSR Audit →')}
                        </Link>
                      </div>
                    )}

                    {tierCounts.flexible_ifd_warnings > 0 && (
                      <div className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-amber-900">
                        <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                        <span>
                          {isEn
                            ? <><strong>Flexible Ligand Alert:</strong> This ligand has many rotatable bonds without local IFD. Verify high scores under local IFD or AgroDock-Pro before discarding resistance-breaking leads.</>
                            : <><strong>长柔性配体防误杀警示：</strong>当前配体含较多可旋转键且未开启局部 IFD，静态微球高分可能对柔性抗性打破剂产生刚性假阳性；淘汰高价值先导分子前请勾选左侧「局部侧链 IFD 弛豫」或启用 Pro 复核。</>}
                        </span>
                      </div>
                    )}

                    <details className="rounded-lg bg-white border border-emerald-200 p-2.5 text-slate-700">
                      <summary className="cursor-pointer font-bold text-slate-800 select-none">
                        {pick('查看三梯队判读标准、低倍弱抗 (RF < 10×) 与轮换选药准则', 'View Three-Tier Criteria, Low-RF Noise Floor & Rotation Rules')}
                      </summary>
                      <div className="mt-2 space-y-2 leading-relaxed">
                        <ul className="list-disc pl-4 space-y-1">
                          {(isEn ? [
                            'Tier 1 (d <= 5.5 A with score >= +0.5 or clash): High-confidence direct binding disruption; prioritize wet-lab validation.',
                            'Tier 2 (5.5-9.5 A with > +0.05 or high ESM-2/catalytic risk): Secondary triage; pair with NanoDSF/CD folding QC.',
                            'Tier 3 (<= 0 or weak perturbation): Retain as susceptible control or resistance-breaking / rotation candidate.',
                          ] : (gs?.triage_rules_zh || [
                            '第一梯队（d ≤ 5.5 Å 且综合分 ≥ +0.5 或空间冲突）：高置信直接耐药/失效风险，优先实验验证。',
                            '第二梯队（5.5–9.5 Å 且 > +0.05 或高 ESM-2/催化风险）：次优先排查，须配套 NanoDSF/CD 折叠质控。',
                            '第三梯队（≤ 0 或微弱扰动）：优先作为抗性打破/轮换药候选保留。',
                          ])).map((line, i) => <li key={i}>{line}</li>)}
                        </ul>
                        <ul className="list-disc pl-4 space-y-1 text-amber-900 bg-amber-50/70 p-2 rounded border border-amber-200">
                          {(isEn ? [
                            'Low-level resistance (RF < 5-10x) falls inside the -0.25 to +0.35 static noise window; do not dismiss mild resistance from a single static score.',
                            'Compare multi-drug rotation candidates under the exact same WT-mutant pocket pair and retain candidates with integrated score <= 0.',
                          ] : (gs?.applicability_boundaries_zh || [
                            '低倍弱抗 RF < 5–10× 处于静态评分热力学噪区（-0.25~+0.35），弱信号不可单独排除低倍抗性。',
                            '抗性打破筛选时同靶多药横向比较优先保留 ≤ 0 候选；切勿将跨 MOA 药直接放进非作用靶标突变口袋评测。',
                          ])).map((line, i) => <li key={i}>{line}</li>)}
                        </ul>
                      </div>
                    </details>
                  </div>
                );
              })()}

              {activeJob.results?.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-gray-200 bg-gray-50 text-gray-600">
                        <th className="py-2 px-2.5 text-left">{pick('突变位点', 'Mutation')}</th>
                        <th className="py-2 px-2.5 text-left">{pick('距配体 / 空间分区', 'Dist / Zone')}</th>
                        <th className="py-2 px-2.5 text-left">{pick('决策梯队与风险分级', 'Tier & Risk Class')}</th>
                        <th className="py-2 px-2.5 text-right whitespace-nowrap">{pick('结合轴 ΔΔG (kcal/mol)', 'Binding ddG (kcal/mol)')}</th>
                        <th className="py-2 px-2.5 text-right whitespace-nowrap">{pick('催化轴分 (0–3.6)', 'Catalytic (0–3.6)')}</th>
                        <th className="py-2 px-2.5 text-right whitespace-nowrap">ESM-2 (-LLR)</th>
                        <th className="py-2 px-2.5 text-right whitespace-nowrap">{pick('综合破坏分', 'Integrated')}</th>
                        <th className="py-2 px-2.5 text-right whitespace-nowrap">{pick('耗时 (s)', 'Time (s)')}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-100">
                      {activeJob.results.map((r) => {
                        const badge = riskBadge(r.resistance_risk_level, r, isEn);
                        return (
                          <tr key={r.mutation_id} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-2.5 font-mono font-bold text-gray-900">
                              {r.mutation_id}
                              {r.steric_clash_introduced && (
                                <span className="ml-1.5 text-xs px-1.5 py-0.5 rounded bg-rose-100 text-rose-700 font-sans">
                                  {pick('空间冲突', 'Clash')}
                                </span>
                              )}
                              {r.flexible_ligand_ifd_warning && (
                                <span className="ml-1.5 text-[11px] px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 font-sans">
                                  {pick('建议IFD复核', 'IFD Rec.')}
                                </span>
                              )}
                            </td>
                            <td className="py-2.5 px-2.5 text-gray-700">
                              <div className="font-mono text-[11px] text-slate-600">
                                {r.wt_target_min_dist_A != null ? `${r.wt_target_min_dist_A.toFixed(2)}` : '—'}→{r.mutant_target_min_dist_A != null ? `${r.mutant_target_min_dist_A.toFixed(2)} Å` : '—'}
                              </div>
                              <div className="text-[11px] text-slate-500">{spatialZoneFallback(r, isEn)}</div>
                            </td>
                            <td className="py-2.5 px-2.5">
                              <span className={`inline-block px-2 py-0.5 rounded-full border text-xs font-bold whitespace-nowrap ${badge.cls}`}>
                                {badge.text}
                              </span>
                            </td>
                            <td className="py-2.5 px-2.5 text-right font-mono">{formatNum(r.binding_axis_ddg_kcal, 3, true)}</td>
                            <td className="py-2.5 px-2.5 text-right font-mono">{formatNum(r.catalytic_risk_score, 3)}</td>
                            <td className="py-2.5 px-2.5 text-right font-mono">{formatNum(r.esm2_neg_llr, 2)}</td>
                            <td className="py-2.5 px-2.5 text-right font-mono font-black text-emerald-800">
                              {formatNum(r.integrated_disruption_score, 3, true)}
                            </td>
                            <td className="py-2.5 px-2.5 text-right font-mono text-gray-500">{formatNum(r.wall_s, 2)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {activeJob.results?.length > 0 && (
                <div className="space-y-2 pt-2 border-t border-gray-100">
                  <h4 className="text-xs font-bold text-gray-700">{pick('机制解析与逐位点行动建议', 'Mechanism Interpretation & Per-Site Action Plan')}</h4>
                  {activeJob.results.map((r) => {
                    const badge = riskBadge(r.resistance_risk_level, r, isEn);
                    return (
                      <div key={r.mutation_id} className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-700 space-y-1.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-bold text-slate-900">{r.mutation_id}</span>
                            <span className={`px-2 py-0.5 rounded-full border text-[11px] font-bold ${badge.cls}`}>
                              {badge.text}
                            </span>
                            <span className="text-[11px] text-slate-500">{spatialZoneFallback(r, isEn)}</span>
                          </div>
                          {r.wt_target_min_dist_A != null && r.mutant_target_min_dist_A != null && (
                            <span className="text-[11px] font-mono text-slate-500">
                              {pick('WT→Mut 最短距:', 'WT->Mut min dist:')} {r.wt_target_min_dist_A.toFixed(2)}→{r.mutant_target_min_dist_A.toFixed(2)} Å
                            </span>
                          )}
                        </div>
                        <p className="text-slate-700 leading-relaxed">
                          {isEn
                            ? `Binding ddG=${formatNum(r.binding_axis_ddg_kcal, 3, true)} kcal/mol | Integrated=${formatNum(r.integrated_disruption_score, 3, true)} (${r.mechanism_classification || '—'})`
                            : (r.interpretation || r.mechanism_classification || '—')}
                        </p>
                        {r.action_recommendation && !isEn && (
                          <div className="rounded bg-white border border-slate-200 px-2.5 py-1.5 text-slate-800 leading-relaxed">
                            <strong className="text-emerald-800">建议动作：</strong>
                            <span>{r.action_recommendation}</span>
                            {r.ntsr_followup_recommended && (
                              <Link
                                href="/agrodock/mechanism?pillar=metabolism"
                                className="ml-2 font-bold text-emerald-700 hover:underline whitespace-nowrap"
                              >
                                转至 CYP450/NTSR 审计 →
                              </Link>
                            )}
                          </div>
                        )}
                        {isEn && (
                          <div className="rounded bg-white border border-slate-200 px-2.5 py-1.5 text-slate-800 leading-relaxed">
                            <strong className="text-emerald-800">Recommended Action: </strong>
                            <span>
                              {r.domain_status === 'out_of_binding_domain'
                                ? 'Outside 15 A direct binding domain (zeroed by physics gate). Do NOT treat as susceptible; verify folding/expression and inspect CYP450/NTSR.'
                                : r.priority_tier === 'tier1_high_priority'
                                  ? 'High-confidence pocket disruption. Prioritize site-directed mutagenesis / SPR / IC50 validation.'
                                  : r.priority_tier === 'tier2_allosteric_or_catalytic'
                                    ? 'Second-shell / catalytic axis signal. Validate alongside NanoDSF/CD thermal folding stability controls.'
                                    : 'Minimal local disruption; retain as susceptible control or rotation-screen candidate.'}
                            </span>
                            {r.ntsr_followup_recommended && (
                              <Link
                                href="/agrodock/mechanism?pillar=metabolism"
                                className="ml-2 font-bold text-emerald-700 hover:underline whitespace-nowrap"
                              >
                                Open CYP450/NTSR Audit →
                              </Link>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-base font-bold text-gray-900">{pick('野生型靶标-配体三维复合物视图', 'Wild-Type Complex 3D View')}</h3>
              {!receptorPreview && (
                <button
                  type="button"
                  onClick={() => void handleLoadDemoFiles(selectedDemoId)}
                  className="text-xs font-bold text-emerald-700 hover:underline"
                >
                  {pick('预览示范复合物 3D 结构', 'Preview Demo 3D Complex')}
                </button>
              )}
            </div>
            {receptorPreview ? (
              <MoleculeViewer
                receptorPdb={receptorPreview}
                ligandSdf={posePreview || undefined}
                ligandName="Wild-type Ligand Pose"
                height={440}
              />
            ) : (
              <div className="h-64 rounded-lg border-2 border-dashed border-gray-200 flex items-center justify-center text-xs text-gray-400">
                {pick(
                  '上传野生型受体 PDB 与配体 SDF，或点击左上角“一键运行示范”后显示 3D 结构。',
                  'Upload WT receptor PDB & ligand SDF, or click Run Demo above to inspect the 3D complex.',
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
