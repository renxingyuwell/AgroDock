'use client';

import { useState, useEffect } from 'react';
import {
  Zap,
  Layers,
  Sparkles,
  Cpu,
  AlertTriangle,
  ShieldAlert,
  ChevronDown,
} from 'lucide-react';
import {
  DockingConfig as DockingConfigType,
  Pocket,
  getAgroProfiles,
  type AgroProfilesResponse,
  type AgroTierKey,
} from '@/lib/api';
import { useI18n } from '@/lib/i18n';

interface DockingConfigProps {
  /** Wizard gating: 'tier' renders the AgroDock capability tier bar/cards,
   *  'site' renders the box/prep block, 'research' renders the
   *  research question, mode and advanced parameters. */
  section?: 'all' | 'site' | 'research' | 'tier' | 'none';
  config: DockingConfigType;
  onConfigChange: (config: DockingConfigType) => void;
  pockets?: Pocket[];
  selectedPocketId?: number | null;
  onPocketChange?: (pocketId: number | null) => void;
  pocketWarning?: string | null;
  showScreeningMode?: boolean;
}

const FALLBACK_TIERS: Array<{
  key: AgroTierKey;
  name: string;
  label_zh: string;
  label_en: string;
  short_desc_zh: string;
  short_desc_en: string;
  estimated_wall_s: number;
  estimated_wall_en: string;
  min_vram_gb: number;
  min_ram_gb: number;
  highlights_zh: string[];
  highlights_en: string[];
}> = [
  {
    key: 'fast',
    name: 'AgroDock-Fast',
    label_zh: '纯 CPU 极速初筛版',
    label_en: 'Desktop Fast Triage (CPU-Only)',
    short_desc_zh: '纯 CPU 约 14–20 s/例高速初筛，覆盖多盒检索、PoseBusters 修复与四大农林机制审计。',
    short_desc_en: 'CPU-ready fast triage (~14–20 s/case) with multi-box search, PoseBusters repair, and 4 agro-mechanism audits.',
    estimated_wall_s: 14.0,
    estimated_wall_en: '~14–20 s/case (CPU)',
    min_vram_gb: 0,
    min_ram_gb: 16,
    highlights_zh: [
      '多盒无偏搜索 + 两阶段 3D-CNN 重排序',
      'PoseBusters 19 项物化合规自愈与约束松弛',
      '完整四大农林物理审计与 3.8 s/对快速抗性扫描',
    ],
    highlights_en: [
      'Multi-box unbiased search + two-stage 3D-CNN reranking',
      'PoseBusters 19-point chemistry self-repair & restrained relaxation',
      'Full 4-pillar agro-physics audit & ~3.8 s/pair rapid resistance scan',
    ],
  },
  {
    key: 'standard',
    name: 'AgroDock-Standard',
    label_zh: '单卡双范式科研主力版',
    label_en: 'Single-GPU Research Edition (Physics + Boltz-2)',
    short_desc_zh: '12 GB+ 显存主力科研版，结合多盒物理锚点与 Boltz-2 共折叠共识及双轴突变评估。',
    short_desc_en: '12 GB+ VRAM workbench uniting multi-box physics anchors, Boltz-2 co-folding consensus, and dual-axis mutation triage.',
    estimated_wall_s: 146.0,
    estimated_wall_en: '~140–155 s/case',
    min_vram_gb: 12,
    min_ram_gb: 32,
    highlights_zh: [
      'Fast 物理锚点 + Boltz-2 共折叠双范式共振',
      '三维几何与亲和跨引擎共识仲裁 + Apo/Holo 救援',
      'ESM-2 + Boltz-2 ipTM 门控双轴抗药性突变评估',
    ],
    highlights_en: [
      'Multi-box physics anchors + Boltz-2 co-folding consensus',
      '3D dual-paradigm arbitration + exploratory Apo/Holo rescue',
      'ESM-2 + Boltz-2 ipTM gated dual-axis resistance mutation triage',
    ],
  },
  {
    key: 'pro',
    name: 'AgroDock-Pro',
    label_zh: '全栈旗舰攻坚版',
    label_en: 'Full-Stack Flagship Edition (4-Paradigm + IFD)',
    short_desc_zh: '20 GB+ 显存四范式全栈攻坚，含 Boltz-2 / DiffDock-L / Protenix、OpenMM IFD 及完整突变 FEP。',
    short_desc_en: '20 GB+ VRAM flagship solver with Boltz-2, DiffDock-L, Protenix, OpenMM IFD, and full mutation FEP.',
    estimated_wall_s: 359.0,
    estimated_wall_en: '~359 s/case',
    min_vram_gb: 20,
    min_ram_gb: 64,
    highlights_zh: [
      'Ch0–Ch7 四范式（含 Protenix）联合攻坚',
      'OpenMM IFD 诱导契合微调与金属/水桥精修',
      '完整双轴突变评估（含 MM/GBSA 与显式水帽 FEP）',
    ],
    highlights_en: [
      '4-paradigm joint search (Ch0–Ch7) including Protenix',
      'OpenMM IFD induced-fit refinement & metal/water tuning',
      'Full dual-axis mutation suite (MM/GBSA & explicit-water FEP)',
    ],
  },
];

type DockingMode = 'research' | 'standard' | 'precise' | 'crossval';

export default function DockingConfig({
  config,
  onConfigChange,
  pockets = [],
  selectedPocketId,
  onPocketChange,
  pocketWarning,
  showScreeningMode = false,
  section = 'all',
}: DockingConfigProps) {
  const { isEn, pick } = useI18n();
  const showTier = !showScreeningMode && (section === 'all' || section === 'tier');
  const showSite = section === 'all' || section === 'site';
  const showResearch = section === 'all' || section === 'research';

  const [isTierDetailsOpen, setIsTierDetailsOpen] = useState(false);
  const [isAdvancedOpen, setIsAdvancedOpen] = useState(false);
  const [agroProfiles, setAgroProfiles] = useState<AgroProfilesResponse | null>(null);
  const [userTouchedTier, setUserTouchedTier] = useState(false);

  useEffect(() => {
    if (!showTier) return;
    let alive = true;
    getAgroProfiles()
      .then((res) => {
        if (!alive) return;
        setAgroProfiles(res);
        const recProf = res.profiles?.find((p) => p.key === (res.recommended_profile || res.effective_profile));
        const fallbackProf = res.profiles?.find((p) => (p.readiness_status || (p.eligible ? 'ready' : 'blocked')) !== 'blocked');
        const targetKey = (
          recProf && (recProf.readiness_status || (recProf.eligible ? 'ready' : 'blocked')) !== 'blocked'
            ? recProf.key
            : (fallbackProf?.key || res.effective_profile || 'fast')
        ) as AgroTierKey;
        if (!userTouchedTier && (!config.tier || !res.profiles?.find((p) => p.key === config.tier && p.eligible))) {
          onConfigChange({
            ...config,
            tier: targetKey,
            enable_protenix: targetKey === 'pro',
          });
        }
      })
      .catch(() => { /* fallback cards remain usable */ });
    return () => { alive = false; };
  }, [showTier]);

  useEffect(() => {
    if (!showScreeningMode && section !== 'tier' && config.docking_mode !== 'research') {
      onConfigChange({
        ...config,
        docking_mode: 'research',
        consensus_mode: false,
        num_replicates: 3,
        num_conformers: 2,
        enumerate_tautomers: true,
      });
    }
  }, [showScreeningMode, section, config.docking_mode]);

  const activeTier: AgroTierKey = (config.tier || agroProfiles?.effective_profile || 'fast') as AgroTierKey;
  const tierCards = agroProfiles?.profiles?.length
    ? agroProfiles.profiles
    : FALLBACK_TIERS.map((f) => ({
        ...f,
        description: f.highlights_zh.join('；'),
        description_en: f.highlights_en.join('; '),
        est_disk_gb: 4,
        eligible: true,
        readiness_status: 'ready' as const,
        blockers: [],
        blockers_en: [],
        borderline_warnings: [],
        borderline_warnings_en: [],
        missing_engines: [],
        install_hint: null,
        is_recommended: f.key === 'fast',
        is_effective: f.key === activeTier,
      }));

  const handleTierCardClick = (tierKey: AgroTierKey, isBlocked: boolean) => {
    if (!isBlocked && activeTier !== tierKey) {
      setUserTouchedTier(true);
      onConfigChange({
        ...config,
        tier: tierKey,
        enable_protenix: tierKey === 'pro',
      });
      setIsTierDetailsOpen(true);
      return;
    }
    setIsTierDetailsOpen((v) => !v);
  };

  const getCurrentMode = (): DockingMode => {
    const explicitMode = (config as any).docking_mode;
    if (explicitMode === 'research') return 'research';
    if (explicitMode === 'crossval') return 'crossval';
    if (explicitMode === 'precise') return 'precise';
    if (explicitMode === 'standard') return 'standard';
    if (config.consensus_mode && (config as any).num_replicates && (config as any).num_replicates > 1) return 'precise';
    if (config.consensus_mode) return 'crossval';
    return 'standard';
  };

  const currentMode = getCurrentMode();

  const updateField = (field: keyof DockingConfigType, value: number | boolean | string) => {
    const manualBox = typeof field === 'string' && (field.startsWith('center_') || field.startsWith('size_'));
    if (manualBox) onPocketChange?.(null);
    onConfigChange({
      ...config,
      ...(manualBox ? ({ box_source: 'manual', site_policy: 'auto' } as const) : {}),
      [field]: value,
    });
  };

  const selectedPocket =
    selectedPocketId && pockets.length > 0
      ? pockets.find((p) => p.pocket_id === selectedPocketId) || null
      : null;

  const handlePocketSelect = (pocketId: string) => {
    if (pocketId === 'none' || pocketId === '') {
      onPocketChange?.(null);
      onConfigChange({ ...config, box_source: 'manual', site_policy: 'auto' });
      return;
    }

    const id = parseInt(pocketId, 10);
    const pocket = pockets.find((p) => p.pocket_id === id);

    if (pocket && onPocketChange) {
      onPocketChange(id);
      const margin = 5.0;
      onConfigChange({
        ...config,
        site_policy: 'user_selected',
        center_x: pocket.center_x,
        center_y: pocket.center_y,
        center_z: pocket.center_z,
        size_x: Math.max(pocket.size_x + margin, 10.0),
        size_y: Math.max(pocket.size_y + margin, 10.0),
        size_z: Math.max(pocket.size_z + margin, 10.0),
        pocket_predictor: pocket.predictor || null,
        pocket_score: pocket.score || null,
        box_source: (pocket.predictor as any) || 'manual',
      });
    }
  };

  const hwSummary = isEn
    ? agroProfiles?.hardware_summary_en || agroProfiles?.hardware_summary_zh
    : agroProfiles?.hardware_summary_zh;

  return (
    <div className="bg-white border border-gray-200 rounded-xl shadow-sm overflow-hidden">
      {showTier && (
        <section className="px-4 py-3 border-b border-gray-100 bg-gradient-to-r from-emerald-50/40 via-white to-slate-50">
          {/* Top compact header bar */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-baseline gap-2 min-w-0">
              <h2 className="text-sm font-bold text-gray-900">
                {pick('AgroDock 能力版本选择', 'AgroDock Capability Tier')}
              </h2>
              <span className="text-xs text-gray-500">
                {pick('点击任意卡片切换档位并展开对比详情', 'Click any card to switch tier & expand details')}
              </span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {hwSummary && (
                <span className="hidden md:inline-flex items-center gap-1.5 text-[11px] px-2.5 py-1 rounded-full bg-slate-100 text-slate-600 border border-slate-200">
                  <Cpu className="w-3 h-3 text-slate-500" />
                  {hwSummary}
                </span>
              )}
              <button
                type="button"
                data-testid="toggle-tier-details"
                onClick={() => setIsTierDetailsOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-emerald-300 bg-white hover:bg-emerald-50 text-xs font-semibold text-emerald-800 shadow-sm transition-colors"
              >
                <span>
                  {isTierDetailsOpen
                    ? pick('收起详情', 'Collapse Details')
                    : pick('展开全部详情', 'Expand Details')}
                </span>
                <ChevronDown className={`w-3.5 h-3.5 transition-transform ${isTierDetailsOpen ? 'rotate-180' : ''}`} />
              </button>
            </div>
          </div>

          {hwSummary && (
            <div className="mt-2 md:hidden">
              <span className="inline-flex items-center gap-1.5 text-[11px] px-2.5 py-1 rounded-full bg-slate-100 text-slate-700 border border-slate-200">
                <Cpu className="w-3 h-3 text-slate-500" />
                {hwSummary}
              </span>
            </div>
          )}

          {/* Always-visible 3-Tier Cards (collapsed inside by default; clicking any expands all) */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-2.5">
            {tierCards.map((item) => {
              const fb = FALLBACK_TIERS.find((f) => f.key === item.key) || FALLBACK_TIERS[0];
              const readiness = item.readiness_status || (item.eligible === false ? 'blocked' : 'ready');
              const isBlocked = readiness === 'blocked';
              const isBorderline = readiness === 'borderline';
              const selected = !isBlocked && activeTier === item.key;

              const TierIcon = item.key === 'fast' ? Zap : item.key === 'standard' ? Layers : Sparkles;
              const iconBg = isBlocked
                ? 'bg-slate-200 text-slate-500'
                : selected
                  ? 'bg-emerald-600 text-white'
                  : item.key === 'fast'
                    ? 'bg-sky-100 text-sky-700'
                    : item.key === 'standard'
                      ? 'bg-indigo-100 text-indigo-700'
                      : 'bg-purple-100 text-purple-700';

              const shortDesc = isEn
                ? item.short_desc_en || fb.short_desc_en
                : item.short_desc_zh || fb.short_desc_zh;
              const subtitleLabel = isEn ? item.label_en || fb.label_en : item.label_zh;
              const highlights = isEn
                ? item.highlights_en?.length ? item.highlights_en : fb.highlights_en
                : item.highlights_zh?.length ? item.highlights_zh : fb.highlights_zh;
              const wallDisplay = isEn
                ? item.estimated_wall_en || fb.estimated_wall_en
                : typeof item.estimated_wall_s === 'number'
                  ? `~${Math.round(item.estimated_wall_s)} s/例`
                  : String(item.estimated_wall_s || '~30 s/例');
              const blockersList = isEn
                ? item.blockers_en?.length ? item.blockers_en : item.blockers || []
                : item.blockers || [];
              const warnList = isEn
                ? item.borderline_warnings_en?.length ? item.borderline_warnings_en : item.borderline_warnings || []
                : item.borderline_warnings || [];

              return (
                <button
                  key={item.key}
                  type="button"
                  aria-disabled={isBlocked}
                  aria-expanded={isTierDetailsOpen}
                  data-testid={`agro-tier-${item.key}`}
                  onClick={() => handleTierCardClick(item.key, isBlocked)}
                  title={
                    isBlocked
                      ? `${pick('当前环境暂不满足运行条件：', 'Requirements not met: ')}${blockersList.join('; ')}`
                      : undefined
                  }
                  className={`text-left px-3 py-2.5 rounded-xl border-2 transition-all flex flex-col justify-between cursor-pointer ${
                    isBlocked
                      ? 'border-slate-200 bg-slate-100/80 opacity-75 hover:border-slate-300'
                      : selected
                        ? 'border-emerald-600 bg-emerald-50/70 shadow-sm ring-1 ring-emerald-200'
                        : isBorderline
                          ? 'border-amber-300 bg-amber-50/30 hover:border-amber-400'
                          : 'border-gray-200 bg-white hover:border-emerald-300 hover:bg-emerald-50/20'
                  }`}
                >
                  <div className="w-full">
                    {/* Compact card header (always visible, two tidy rows so title never truncates) */}
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <div className={`w-6 h-6 rounded-md flex items-center justify-center shrink-0 ${iconBg}`}>
                          <TierIcon className="w-3.5 h-3.5" />
                        </div>
                        {isBlocked ? (
                          <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded bg-rose-100 text-rose-700 border border-rose-200 whitespace-nowrap">
                            <ShieldAlert className="w-3 h-3" />
                            {pick('不可用', 'Locked')}
                          </span>
                        ) : selected ? (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold px-2 py-0.5 rounded bg-emerald-600 text-white whitespace-nowrap">
                            {item.is_recommended
                              ? pick('当前已选 · 推荐', 'Selected · Rec.')
                              : pick('当前已选', 'Selected')}
                          </span>
                        ) : item.is_recommended ? (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-200 whitespace-nowrap">
                            {pick('推荐', 'Recommended')}
                          </span>
                        ) : isBorderline ? (
                          <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded bg-amber-100 text-amber-800 border border-amber-300 whitespace-nowrap">
                            <AlertTriangle className="w-3 h-3" />
                            {pick('临界', 'Borderline')}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded bg-slate-100 text-slate-600 whitespace-nowrap">
                            {pick('就绪', 'Ready')}
                          </span>
                        )}
                      </div>
                      <ChevronDown
                        className={`w-3.5 h-3.5 text-gray-400 shrink-0 transition-transform ${
                          isTierDetailsOpen ? 'rotate-180' : ''
                        }`}
                      />
                    </div>

                    <div
                      className={`text-sm font-bold leading-snug mt-1.5 ${
                        isBlocked ? 'text-slate-600' : selected ? 'text-emerald-950' : 'text-gray-900'
                      }`}
                    >
                      {item.name}
                    </div>

                    <p className="text-xs text-gray-600 leading-snug line-clamp-2 mt-1">
                      {shortDesc}
                    </p>

                    {/* Expandable details inside all 3 cards simultaneously */}
                    {isTierDetailsOpen && (
                      <div
                        data-testid={`agro-tier-details-${item.key}`}
                        className="mt-2.5 pt-2.5 border-t border-gray-200/70 space-y-2"
                      >
                        <div className="text-xs font-semibold text-gray-700">{subtitleLabel}</div>

                        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs font-mono text-gray-500 bg-white/80 px-2 py-1 rounded border border-gray-100">
                          <span>{wallDisplay}</span>
                          <span>·</span>
                          <span>
                            {item.min_vram_gb > 0
                              ? pick(`≥${item.min_vram_gb}GB 显存`, `≥${item.min_vram_gb}GB VRAM`)
                              : pick('纯 CPU 即可运行', 'CPU-Only Ready')}
                          </span>
                          <span>·</span>
                          <span>{pick(`≥${item.min_ram_gb || 16}GB 内存`, `≥${item.min_ram_gb || 16}GB RAM`)}</span>
                        </div>

                        <ul className="space-y-1 text-xs text-gray-700 leading-relaxed">
                          {highlights.slice(0, 3).map((hl, idx) => (
                            <li key={idx} className="flex items-start gap-1.5">
                              <span className="text-emerald-600 font-bold mt-0.5">•</span>
                              <span>{hl}</span>
                            </li>
                          ))}
                        </ul>

                        {isBorderline && (
                          <div className="p-2 rounded-lg bg-amber-50 border border-amber-200 text-xs text-amber-900 leading-snug">
                            <span className="font-semibold">{pick('⚠️ 硬件临界提示：', '⚠️ Borderline Hardware: ')}</span>
                            {warnList.join('; ') || pick('接近推荐硬件下限，建议单任务依次执行。', 'Near recommended hardware floor; run tasks sequentially.')}
                          </div>
                        )}

                        {isBlocked && (
                          <div className="p-2 rounded-lg bg-rose-50/80 border border-rose-200 text-xs text-rose-800 space-y-1 leading-snug">
                            <div className="font-semibold">
                              {pick('无法启动：', 'Unavailable: ')}
                              {blockersList.join('; ') || pick('未满足硬件或运行引擎需求', 'Hardware or engine requirements not satisfied')}
                            </div>
                            {(item.missing_engines?.length || 0) > 0 && (
                              <div className="text-rose-700">
                                {pick('缺失组件：', 'Missing engines: ')}
                                {item.missing_engines?.join(', ')}
                              </div>
                            )}
                            {item.install_hint && (
                              <div className="font-mono text-[11px] bg-white/90 px-1.5 py-0.5 rounded border border-rose-200 text-slate-700 break-all">
                                {item.install_hint}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {activeTier === 'pro' && (
            <label className="mt-2.5 flex items-center justify-between gap-3 px-3.5 py-2 rounded-lg border border-emerald-200 bg-white text-xs cursor-pointer">
              <div>
                <span className="font-bold text-emerald-900 text-sm">
                  {pick('启用 Protenix 稀缺难例共折叠二次仲裁 (Ch6/Ch7)', 'Enable Protenix Hard-Case Co-Folding Arbitration (Ch6/Ch7)')}
                </span>
                <p className="text-xs text-gray-600 mt-0.5">
                  {pick(
                    'Pro 档在四范式冲突或低一致性难例上触发 Protenix 门控重采样；也可按单任务需求关闭以加速输出。',
                    'Pro tier runs Protenix arbitration on hard or conflicting cross-paradigm targets; disable for faster throughput.',
                  )}
                </p>
              </div>
              <input
                type="checkbox"
                checked={config.enable_protenix !== false}
                onChange={(e) => onConfigChange({ ...config, enable_protenix: e.target.checked })}
                className="h-4 w-4 accent-emerald-600 shrink-0"
              />
            </label>
          )}
        </section>
      )}

      {showSite && (
        <>
          <div className="mx-4 mt-4 rounded-lg border border-emerald-200 bg-emerald-50/70 px-3.5 py-2.5 text-xs text-emerald-900 leading-relaxed">
            <span className="font-semibold">{pick('✨ 位点与准备默认设置已达最佳平衡：', '✨ Site & preparation defaults optimized: ')}</span>
            {isEn ? (
              <>
                Padded binding-site coordinates, conserved cofactors, and pH 7.4 protonation are auto-applied;{' '}
                <strong className="font-semibold">no edits needed unless testing custom waters or manual coordinates</strong>.
              </>
            ) : (
              <>
                系统已自动采用优选结合口袋外扩边界、保守辅因子保留与规范质子化方案；如无特殊实验需求（如手选特定水分子或强制自定义坐标），
                <strong className="font-semibold">无需修改即可获得最佳对接精度</strong>。
              </>
            )}
          </div>

          <div className="p-4 space-y-4 border-b border-gray-100">
            <h3 className="text-sm font-bold text-gray-900 flex items-center gap-2">
              <span className="w-1 h-4 bg-amber-500 rounded-full"></span>
              {pick('对接区域配置', 'Binding Box & Pocket Configuration')}
            </h3>

            {pockets && pockets.length > 0 && (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={selectedPocketId || 'none'}
                    onChange={(e) => handlePocketSelect(e.target.value)}
                    className="flex-1 min-w-[200px] text-sm px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 bg-white"
                  >
                    <option value="none">{pick('🖊️ 手动自定义 Grid Box', '🖊️ Custom Manual Grid Box')}</option>
                    {pockets.map((pocket) => {
                      const cv = (pocket as any).cross_validation;
                      const dual = cv?.status === 'dual_confirmed';
                      const ev = (pocket as any).residue_evidence;
                      const resText = ev?.count ? (isEn ? ` | ${ev.count} res` : ` | ${ev.count}残基`) : '';
                      const dualText = dual ? (isEn ? ' | Dual-confirmed' : ' | 空间接近') : '';
                      const label = `Pocket ${pocket.pocket_id} (Score: ${pocket.score?.toFixed(2)}${dualText}${resText})`;
                      return (
                        <option key={pocket.pocket_id} value={pocket.pocket_id}>
                          {dual ? '✅ ' : '📍 '}
                          {label}
                        </option>
                      );
                    })}
                  </select>
                  {selectedPocket && (
                    <button
                      type="button"
                      onClick={() => {
                        const margin = 5.0;
                        onConfigChange({
                          ...config,
                          center_x: selectedPocket.center_x,
                          center_y: selectedPocket.center_y,
                          center_z: selectedPocket.center_z,
                          size_x: Math.max(selectedPocket.size_x + margin, 10.0),
                          size_y: Math.max(selectedPocket.size_y + margin, 10.0),
                          size_z: Math.max(selectedPocket.size_z + margin, 10.0),
                        });
                      }}
                      className="px-3 py-2 text-xs bg-blue-50 text-blue-700 rounded-lg hover:bg-blue-100 border border-blue-200 transition-colors"
                      title={pick('重置为口袋推荐尺寸', 'Reset to recommended pocket box')}
                    >
                      {pick('↺ 重置', '↺ Reset')}
                    </button>
                  )}

                  {selectedPocket && (
                    <div className="w-full text-[11px] text-gray-600 bg-gray-50 px-3 py-2 rounded-lg border border-gray-100 leading-relaxed">
                      {(() => {
                        const cv = (selectedPocket as any).cross_validation;
                        const ev = (selectedPocket as any).residue_evidence;
                        const parts: string[] = [];
                        if (cv?.status === 'dual_confirmed') {
                          parts.push(
                            isEn
                              ? `✅ Dual-method agreement (center delta ${cv.center_distance} Å)`
                              : `✅ 两种方法预测位置接近（中心距 ${cv.center_distance} Å）`,
                          );
                        } else if (cv?.status === 'p2rank_only') {
                          parts.push(
                            isEn
                              ? '⚠️ Supported by P2Rank ML only; review pocket center'
                              : `⚠️ ${cv.note || '仅 P2Rank 支持，建议复核'}`,
                          );
                        } else if (cv?.status === 'fpocket_only') {
                          parts.push(
                            isEn
                              ? 'ℹ️ Geometric cavity from fpocket only'
                              : `ℹ️ ${cv.note || '仅 fpocket 几何参考'}`,
                          );
                        }
                        if (ev?.available) {
                          const resList = (ev.residues || []).slice(0, 3).map((r: any) => r.name + r.label).join(', ');
                          parts.push(
                            isEn
                              ? `🧬 P2Rank residues: ${ev.count} (mean prob ${Math.round((ev.avg_probability || 0) * 100)}%): ${resList}${(ev.residues || []).length > 3 ? '...' : ''}`
                              : `🧬 P2Rank 残基支持 ${ev.count} 个（均 ${Math.round((ev.avg_probability || 0) * 100)}%）：${resList}${(ev.residues || []).length > 3 ? '…' : ''}`,
                          );
                        }
                        return parts.length
                          ? parts.join(' · ')
                          : `📍 Pocket ${selectedPocket.pocket_id} (Score ${selectedPocket.score?.toFixed(2) ?? 'N/A'})`;
                      })()}
                    </div>
                  )}
                </div>

                {pocketWarning && (
                  <div className="text-xs text-yellow-800 bg-yellow-50 px-3 py-2 rounded-lg border border-yellow-200">
                    {pocketWarning}
                  </div>
                )}
              </div>
            )}

            <div className="bg-gradient-to-br from-gray-50 to-slate-50 rounded-lg border border-gray-200 p-4">
              <div className="grid grid-cols-3 gap-3 mb-3 text-center">
                <div className="text-xs font-bold text-red-600 bg-red-50 py-2 rounded-lg border border-red-100">X (Å)</div>
                <div className="text-xs font-bold text-green-600 bg-green-50 py-2 rounded-lg border border-green-100">Y (Å)</div>
                <div className="text-xs font-bold text-blue-600 bg-blue-50 py-2 rounded-lg border border-blue-100">Z (Å)</div>
              </div>

              <div className="space-y-4">
                <div>
                  <div className="text-xs font-semibold text-gray-700 mb-2 flex items-center gap-2">
                    <span className="inline-block w-2 h-2 bg-gray-400 rounded-full"></span>
                    {pick('中心坐标 (Center)', 'Box Center (Å)')}
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    <input
                      type="number"
                      step="0.1"
                      value={config.center_x}
                      onChange={(e) => updateField('center_x', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-red-500 focus:border-red-500 font-mono bg-white"
                    />
                    <input
                      type="number"
                      step="0.1"
                      value={config.center_y}
                      onChange={(e) => updateField('center_y', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500 font-mono bg-white"
                    />
                    <input
                      type="number"
                      step="0.1"
                      value={config.center_z}
                      onChange={(e) => updateField('center_z', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 font-mono bg-white"
                    />
                  </div>
                </div>

                <div>
                  <div className="text-xs font-semibold text-gray-700 mb-2 flex items-center gap-2">
                    <span className="inline-block w-2 h-2 bg-gray-400 rounded-full"></span>
                    {pick('盒子尺寸 (Size)', 'Box Dimensions (Å)')}
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    <input
                      type="number"
                      step="0.1"
                      value={config.size_x}
                      onChange={(e) => updateField('size_x', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-red-500 focus:border-red-500 font-mono shadow-sm bg-white"
                    />
                    <input
                      type="number"
                      step="0.1"
                      value={config.size_y}
                      onChange={(e) => updateField('size_y', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500 font-mono shadow-sm bg-white"
                    />
                    <input
                      type="number"
                      step="0.1"
                      value={config.size_z}
                      onChange={(e) => updateField('size_z', parseFloat(e.target.value) || 0)}
                      className="w-full text-center py-2.5 px-2 text-sm border-2 border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 font-mono shadow-sm bg-white"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </>
      )}

      {showResearch && (
        <>
          {!showScreeningMode && (
            <section className="p-4 border-b border-gray-100 bg-indigo-50/40">
              <h3 className="text-sm font-bold text-indigo-950">{pick('分子互作研究配置', 'Interaction Research Settings')}</h3>
              <p className="mt-1.5 text-xs text-slate-600">
                {pick(
                  '统一完成化学准备、独立重复采样、物理检查和候选评估；结果保留竞争构象及未解决问题。',
                  'Standardized chemical preparation, replicate sampling, physical validation, and candidate selection preserving competing hypotheses.',
                )}
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-4">
                <label className="text-xs font-semibold text-slate-800">
                  {pick('实验 pH', 'Experimental pH')}
                  <input
                    type="number"
                    min="0"
                    max="14"
                    step="0.1"
                    value={config.experimental_ph ?? 7.4}
                    onChange={(e) => onConfigChange({ ...config, experimental_ph: Number(e.target.value) })}
                    className="mt-1 block bg-white border border-gray-300 rounded-lg p-2 w-full text-sm font-normal"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-800">
                  {pick('pH 状态考察范围 (±)', 'pH Tolerance (±)')}
                  <input
                    type="number"
                    min="0"
                    max="7"
                    step="0.1"
                    value={config.ph_tolerance ?? 0.2}
                    onChange={(e) => onConfigChange({ ...config, ph_tolerance: Number(e.target.value) })}
                    className="mt-1 block bg-white border border-gray-300 rounded-lg p-2 w-full text-sm font-normal"
                  />
                </label>
                <label className="text-xs font-semibold text-slate-800">
                  {pick('研究问题', 'Research Objective')}
                  <select
                    value={config.research_question ?? 'binding_mode'}
                    onChange={(e) => onConfigChange({ ...config, research_question: e.target.value })}
                    className="mt-1 block bg-white border border-gray-300 rounded-lg p-2 w-full text-sm font-normal"
                  >
                    <option value="binding_mode">{pick('结合模式分析', 'Binding Mode Analysis')}</option>
                    <option value="site_exploration">{pick('候选位点研究', 'Binding Site Exploration')}</option>
                    <option value="mechanism_discrimination">{pick('竞争机制区分', 'Mechanism Discrimination')}</option>
                  </select>
                </label>
                <label className="text-xs font-semibold text-slate-800">
                  {pick('已有结合证据', 'Prior Binding Evidence')}
                  <select
                    value={config.binding_evidence ?? 'unknown'}
                    onChange={(e) => onConfigChange({ ...config, binding_evidence: e.target.value })}
                    className="mt-1 block bg-white border border-gray-300 rounded-lg p-2 w-full text-sm font-normal"
                  >
                    <option value="unknown">{pick('尚未确定', 'Unknown / Exploratory')}</option>
                    <option value="experimental">{pick('已有实验支持', 'Experimentally Supported')}</option>
                  </select>
                </label>
              </div>
              <p className="text-xs text-emerald-800 bg-emerald-50/70 border border-emerald-200 rounded-lg px-3 py-2 mt-3">
                💡 <strong className="font-semibold">{pick('默认科研配置已优化：', 'Research defaults optimized: ')}</strong>
                {pick(
                  '采用可复现多轮校验/自动保守策略即可达到最佳效果；仅当您有特殊需求（如非中性 pH 或药效团约束）时再调整下方选项。',
                  'Multi-replicate validation and conservative preparation are active by default; adjust advanced parameters below only for specialized conditions.',
                )}
              </p>
              <div className="mt-4 bg-white rounded-lg border border-gray-200 p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold text-gray-800">
                      {pick('声明化学态 (state_id，可选)', 'Declared Chemical State ID (Optional)')}
                    </div>
                    <div className="text-xs text-gray-500 mt-0.5">
                      {pick(
                        '填写后，正式交付、首位展示、SDF 与科研包跟随该化学态；留空则按条件探索。',
                        'Lock formal delivery and exports to a specific protonation/tautomer state_id, or leave blank for exploratory sampling.',
                      )}
                    </div>
                  </div>
                  <input
                    type="text"
                    placeholder={pick('例如 state_id:neutral', 'e.g., state_id:neutral')}
                    value={config.declared_state_id ?? ''}
                    onChange={(e) => onConfigChange({ ...config, declared_state_id: e.target.value })}
                    className="w-60 text-left py-2 px-3 text-xs font-mono border border-gray-300 rounded-lg focus:ring-2 focus:ring-emerald-500 bg-slate-50/60"
                  />
                </div>
              </div>
            </section>
          )}

          {showScreeningMode && (
            <div className="px-4 pb-4 border-b border-gray-100">
              <h3 className="text-sm font-bold text-gray-900 mb-3 flex items-center gap-2">
                <span className="w-1 h-4 bg-teal-500 rounded-full"></span>
                {pick('筛选模式', 'Screening Mode')}
              </h3>
              <div className="grid grid-cols-3 gap-2">
                {[
                  { id: 'fast', label: pick('快速筛选', 'Fast Screen'), sub: pick('大量分子', 'High throughput'), icon: '⚡' },
                  { id: 'standard', label: pick('标准筛选', 'Standard Screen'), sub: pick('中量分子', 'Balanced'), icon: '⚙️' },
                  { id: 'precise', label: pick('精细筛选', 'Precise Screen'), sub: pick('少量分子', 'Focused set'), icon: '🎯' },
                ].map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => {
                      const m = mode.id as 'fast' | 'standard' | 'precise';
                      let updates: Partial<DockingConfigType> = { screening_mode: m };
                      if (m === 'fast') {
                        updates = { ...updates, exhaustiveness: 8, num_modes: 9, consensus_mode: false, num_conformers: 1 };
                      } else if (m === 'standard') {
                        updates = { ...updates, exhaustiveness: 16, num_modes: 15, consensus_mode: false, num_conformers: 1 };
                      } else {
                        updates = { ...updates, exhaustiveness: 32, num_modes: 20, consensus_mode: true, num_conformers: 5 };
                      }
                      onConfigChange({ ...config, ...updates });
                    }}
                    className={`flex flex-col items-center justify-center p-3 rounded-lg border-2 transition-all ${
                      (config.screening_mode || 'standard') === mode.id
                        ? 'border-emerald-500 bg-emerald-50 shadow-sm'
                        : 'border-gray-200 bg-white hover:border-gray-300 hover:bg-gray-50'
                    }`}
                  >
                    <span className="text-lg mb-1">{mode.icon}</span>
                    <span className="text-xs font-semibold">{mode.label}</span>
                    <span className="text-[11px] text-gray-500">{mode.sub}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Advanced Parameters Accordion */}
          <div>
            <button
              type="button"
              onClick={() => setIsAdvancedOpen(!isAdvancedOpen)}
              className="w-full flex items-center justify-between px-4 py-3 bg-gradient-to-r from-gray-50 to-slate-50 hover:from-gray-100 hover:to-slate-100 transition-all border-t border-gray-100"
            >
              <div className="flex items-center gap-3">
                <span className="text-base">{isAdvancedOpen ? '📂' : '📁'}</span>
                <div className="text-left">
                  <div className="text-sm font-bold text-gray-800">{pick('高级参数设置', 'Advanced Parameters')}</div>
                  <div className="text-xs text-gray-500 mt-0.5">
                    Exhaustiveness: {(config.exhaustiveness_mode || 'auto') === 'auto' ? 'Auto' : config.exhaustiveness} |
                    Modes: {(config.num_modes_mode || 'auto') === 'auto' ? 'Auto' : config.num_modes} |
                    Conformers: {config.num_conformers || 1}
                  </div>
                </div>
              </div>
              <span className={`text-gray-400 transform transition-transform ${isAdvancedOpen ? 'rotate-180' : ''}`}>
                ▼
              </span>
            </button>

            {isAdvancedOpen && (
              <div className="p-4 space-y-4 bg-gradient-to-br from-gray-50/50 to-slate-50/50">
                {/* Search Exhaustiveness & Num Modes */}
                <div className="bg-white rounded-lg border border-gray-200 p-4">
                  <h4 className="text-xs font-bold text-gray-700 mb-3 uppercase tracking-wide flex items-center gap-2">
                    <span className="w-2.5 h-2.5 bg-indigo-500 rounded-full"></span>
                    {pick('核心算法参数', 'Core Sampling Parameters')}
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-medium text-gray-700 mb-2">
                        {pick('搜索详尽度 (Exhaustiveness)', 'Search Exhaustiveness')}
                      </label>
                      <div className="flex items-center gap-2 mb-2">
                        <button
                          type="button"
                          onClick={() => onConfigChange({ ...config, exhaustiveness_mode: 'auto' })}
                          className={`flex-1 px-3 py-1.5 text-xs rounded-lg border transition-all ${
                            (config.exhaustiveness_mode || 'auto') === 'auto'
                              ? 'bg-indigo-500 text-white border-indigo-500 shadow-sm'
                              : 'bg-gray-50 text-gray-600 border-gray-300 hover:bg-gray-100'
                          }`}
                        >
                          {pick('🤖 自动', '🤖 Auto')}
                        </button>
                        <button
                          type="button"
                          onClick={() => onConfigChange({ ...config, exhaustiveness_mode: 'custom' })}
                          className={`flex-1 px-3 py-1.5 text-xs rounded-lg border transition-all ${
                            (config.exhaustiveness_mode || 'auto') === 'custom'
                              ? 'bg-indigo-500 text-white border-indigo-500 shadow-sm'
                              : 'bg-gray-50 text-gray-600 border-gray-300 hover:bg-gray-100'
                          }`}
                        >
                          {pick('⚙️ 自定义', '⚙️ Custom')}
                        </button>
                      </div>

                      {(config.exhaustiveness_mode || 'auto') === 'auto' ? (
                        <div className="text-xs text-indigo-700 bg-indigo-50 p-2 rounded-lg border border-indigo-200">
                          <div className="font-medium mb-1">
                            {currentMode === 'research'
                              ? pick('科研流程使用明确的采样下限', 'Research mode enforces explicit sampling floor')
                              : pick('根据配体复杂度自动调整', 'Scaled by ligand rotatable bonds')}
                          </div>
                          <div className="text-[11px] text-gray-600">
                            {currentMode === 'research'
                              ? pick('Exhaustiveness 至少 16–32；实际值随报告保存', 'Exhaustiveness floor active; actual setting archived in report')
                              : pick('按旋转键数量配置，实际值随报告保存', 'Configured automatically and archived in report')}
                          </div>
                        </div>
                      ) : (
                        <>
                          <input
                            type="range"
                            min="1"
                            max="64"
                            value={config.exhaustiveness}
                            onChange={(e) => updateField('exhaustiveness', parseInt(e.target.value, 10))}
                            className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
                          />
                          <div className="flex justify-between text-[11px] text-gray-500 mt-1">
                            <span>{pick('1 (快)', '1 (Fast)')}</span>
                            <span className="font-bold text-indigo-600">{config.exhaustiveness}</span>
                            <span>{pick('64 (慢)', '64 (Deep)')}</span>
                          </div>
                        </>
                      )}
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-gray-700 mb-2">
                        {pick('输出构象数量 (Num Modes)', 'Output Poses (Num Modes)')}
                      </label>
                      <div className="flex items-center gap-2 mb-2">
                        <button
                          type="button"
                          onClick={() => onConfigChange({ ...config, num_modes_mode: 'auto' })}
                          className={`flex-1 px-3 py-1.5 text-xs rounded-lg border transition-all ${
                            (config.num_modes_mode || 'auto') === 'auto'
                              ? 'bg-blue-500 text-white border-blue-500 shadow-sm'
                              : 'bg-gray-50 text-gray-600 border-gray-300 hover:bg-gray-100'
                          }`}
                        >
                          {pick('🤖 自动', '🤖 Auto')}
                        </button>
                        <button
                          type="button"
                          onClick={() => onConfigChange({ ...config, num_modes_mode: 'custom' })}
                          className={`flex-1 px-3 py-1.5 text-xs rounded-lg border transition-all ${
                            (config.num_modes_mode || 'auto') === 'custom'
                              ? 'bg-blue-500 text-white border-blue-500 shadow-sm'
                              : 'bg-gray-50 text-gray-600 border-gray-300 hover:bg-gray-100'
                          }`}
                        >
                          {pick('⚙️ 自定义', '⚙️ Custom')}
                        </button>
                      </div>

                      {(config.num_modes_mode || 'auto') === 'auto' ? (
                        <div className="text-xs text-blue-700 bg-blue-50 p-2 rounded-lg border border-blue-200">
                          <div className="font-medium mb-1">
                            {currentMode === 'research'
                              ? pick('保留足够候选进行聚类和验证', 'Retain diverse poses for clustering & gates')
                              : pick('根据搜索区域配置', 'Configured by pocket volume')}
                          </div>
                          <div className="text-[11px] text-gray-600">
                            {currentMode === 'research'
                              ? pick('每轮请求至少 20 个候选；实际产出数由引擎决定', 'Requests ≥ 20 poses per run; actual yield reported')
                              : pick('实际输出请求数随报告保存', 'Archived in report')}
                          </div>
                        </div>
                      ) : (
                        <>
                          <input
                            type="range"
                            min="1"
                            max="40"
                            value={config.num_modes}
                            onChange={(e) => updateField('num_modes', parseInt(e.target.value, 10))}
                            className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                          />
                          <div className="flex justify-between text-[11px] text-gray-500 mt-1">
                            <span>1</span>
                            <span className="font-bold text-blue-600">
                              {config.num_modes} {pick('个构象', 'poses')}
                            </span>
                            <span>40</span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </div>

                {/* Receptor HETATM / Water Policy */}
                <div className="bg-white rounded-lg border border-amber-200 p-4">
                  <h4 className="text-xs font-bold text-amber-800 mb-2 uppercase tracking-wide">
                    {pick('受体 HETATM / 水分子策略', 'Receptor HETATM / Water Policy')}
                  </h4>
                  <p className="text-[11px] text-amber-700 leading-relaxed mb-3">
                    {pick(
                      '错误删除必需金属/辅因子或保留共晶原配体都会改变结果。默认策略保留常见无机离子，移除未确认的有机 HETATM，并在结果中记录清单。',
                      'Removing essential catalytic metals/cofactors or keeping co-crystallized reference ligands alters docking outcomes. Default policy keeps inorganic ions and strips unconfirmed organic HETATMs.',
                    )}
                  </p>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs font-bold text-gray-700 mb-1">
                        {pick('HETATM 策略', 'HETATM Policy')}
                      </label>
                      <select
                        value={config.heterogen_policy ?? 'auto_safe'}
                        onChange={(e) => onConfigChange({ ...config, heterogen_policy: e.target.value as DockingConfigType['heterogen_policy'] })}
                        className="w-full text-xs px-2 py-2 border border-amber-300 rounded-lg bg-white"
                      >
                        <option value="auto_safe">{pick('自动保守（推荐）', 'Auto Safe (Recommended)')}</option>
                        <option value="selected">{pick('仅保留指定残基名', 'Keep Specified Residue Names')}</option>
                        <option value="remove_all">{pick('全部移除（可能丢失必需辅因子）', 'Remove All (May strip cofactors)')}</option>
                        <option value="preserve_all">{pick('全部保留（可能保留共晶配体）', 'Preserve All (May keep bound ligand)')}</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-gray-700 mb-1">
                        {pick('水分子策略', 'Water Policy')}
                      </label>
                      <select
                        value={config.water_policy ?? 'remove_all'}
                        onChange={(e) => onConfigChange({ ...config, water_policy: e.target.value })}
                        className="w-full text-xs px-2 py-2 border border-amber-300 rounded-lg bg-white"
                      >
                        <option value="remove_all">{pick('全部移除（默认）', 'Remove All (Default)')}</option>
                        <option value="keep_binding_site">{pick('保留口袋附近结构水', 'Keep Pocket Structural Waters')}</option>
                        <option value="keep_selected">{pick('保留指定水分子', 'Keep Selected Water IDs')}</option>
                        <option value="keep_all">{pick('保留全部结构水（需专家确认）', 'Keep All Waters (Expert)')}</option>
                      </select>
                      {config.water_policy === 'keep_selected' && (
                        <div className="mt-2">
                          <label className="block text-xs text-gray-700">
                            {pick('水分子标识（逗号分隔）', 'Water IDs (comma-separated)')}
                          </label>
                          <input
                            className="w-full text-xs px-2 py-2 border rounded-lg"
                            placeholder="1:A:HOH:501:, 1:B:HOH:602:A"
                            defaultValue={(config.selected_water_ids ?? []).join(', ')}
                            onBlur={(e) =>
                              onConfigChange({
                                ...config,
                                selected_water_ids: e.target.value
                                  .split(',')
                                  .map((v) => v.trim())
                                  .filter(Boolean),
                              })
                            }
                          />
                          <p className="text-[11px] text-gray-500 mt-1">
                            {pick(
                              '格式：模型:链:残基名:残基号:插入码。插入码为空时保留末尾冒号。',
                              'Format: model:chain:resname:resseq:icode (retain trailing colon if empty icode).',
                            )}
                          </p>
                        </div>
                      )}
                      {config.docking_mode === 'crossval' && (config.water_policy ?? 'remove_all') === 'remove_all' && (
                        <p className="text-[11px] text-rose-600 mt-1">
                          {pick(
                            '若搜索框附近存在晶体水，全部移除可能影响突变候选评估；请根据结构保守性决策。',
                            'Stripping conserved crystallographic pocket waters may affect downstream mutagenesis prioritization.',
                          )}
                        </p>
                      )}
                    </div>
                  </div>
                  {config.heterogen_policy === 'selected' && (
                    <div className="mt-3">
                      <label className="block text-xs font-bold text-gray-700 mb-1">
                        {pick('保留的残基名（逗号分隔）', 'Residue Names to Keep (comma-separated)')}
                      </label>
                      <input
                        type="text"
                        value={(config.keep_heterogens ?? []).join(', ')}
                        placeholder={pick('例如 HEM, FAD, ZN', 'e.g., HEM, FAD, ZN')}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            keep_heterogens: e.target.value
                              .split(',')
                              .map((v) => v.trim().toUpperCase())
                              .filter(Boolean),
                          })
                        }
                        className="w-full text-xs px-3 py-2 border border-amber-300 rounded-lg bg-white"
                      />
                      <p className="text-[11px] text-rose-600 mt-1">
                        {pick(
                          '不要将共晶参考配体作为受体组成部分保留，除非它在生物学上必需。',
                          'Do not keep the co-crystallized ligand as part of the receptor unless biologically essential.',
                        )}
                      </p>
                    </div>
                  )}
                </div>

                {/* Advanced Features */}
                <div className="bg-white rounded-lg border border-gray-200 p-4">
                  <h4 className="text-xs font-bold text-gray-700 mb-3 uppercase tracking-wide flex items-center gap-2">
                    <span className="w-2.5 h-2.5 bg-purple-500 rounded-full"></span>
                    {pick('高级功能选项', 'Advanced Protocols')}
                  </h4>
                  <div className="space-y-3">
                    <div className="p-3 rounded-lg border border-purple-200 bg-purple-50/30 relative overflow-hidden">
                      <div className="absolute top-0 right-0 py-0.5 px-2 bg-purple-500 text-[11px] text-white font-bold rounded-bl-lg uppercase">Pro</div>
                      <div className="flex items-center justify-between mb-1.5 pr-12">
                        <div className="text-xs font-bold text-gray-800 flex items-center gap-1.5">
                          {pick('侧链诱导柔性对接 (Flexible Docking)', 'Flexible Side-Chain Docking')}
                          <span className="text-[11px] bg-purple-100 text-purple-600 px-1.5 rounded">Auto</span>
                        </div>
                      </div>
                      <div className="text-[11px] text-gray-500 leading-tight mb-2">
                        {pick('智能识别口袋高柔性残基进行靶点侧链随动采样（将显著增加耗时）', 'Samples flexible pocket side chains automatically (increases runtime)')}
                      </div>
                      <select
                        value={
                          typeof config.flexible_docking === 'boolean'
                            ? config.flexible_docking
                              ? 'flexible'
                              : 'rigid'
                            : config.flexible_docking || 'auto'
                        }
                        onChange={(e) => updateField('flexible_docking', e.target.value)}
                        className="w-full text-xs px-2 py-1.5 border border-purple-300 rounded focus:outline-none focus:ring-1 focus:ring-purple-500 bg-white"
                      >
                        <option value="auto">{pick('🤖 智能判定（综合客观指标推荐）', '🤖 Auto (Adaptive heuristics)')}</option>
                        <option value="rigid">{pick('🧊 强制刚性对接（高速模式）', '🧊 Force Rigid Receptor')}</option>
                        <option value="flexible">{pick('🧬 强制柔性对接（探索诱导口袋）', '🧬 Force Flexible Side Chains')}</option>
                      </select>
                    </div>

                    <div className="p-3 rounded-lg border border-purple-200 bg-white relative overflow-hidden">
                      <div className="absolute top-0 right-0 py-0.5 px-2 bg-purple-500 text-[11px] text-white font-bold rounded-bl-lg uppercase">Pro</div>
                      <div className="text-xs font-bold text-gray-800 mb-1 pr-12">
                        {pick('靶向药效团约束 (Pharmacophore Constraints)', 'Pharmacophore Interaction Constraints')}
                      </div>
                      <div className="text-[11px] text-gray-500 leading-tight mb-2">
                        {pick(
                          '指定必须要形成相互作用的关键残基 (如 HBond:ASP_114, PiStacking:PHE_280)，每行一条规则。',
                          'Require key residue interactions (one per line, e.g., HBond:ASP_114, PiStacking:PHE_280).',
                        )}
                      </div>
                      <textarea
                        rows={2}
                        placeholder={pick('例如:\nHBond:ASP_114\nPiStacking:TRP_220', 'e.g.:\nHBond:ASP_114\nPiStacking:TRP_220')}
                        value={config.constraints?.join('\n') || ''}
                        onChange={(e) => {
                          const val = e.target.value;
                          onConfigChange({
                            ...config,
                            constraints: val ? val.split('\n').filter((s) => s.trim().length > 0) : undefined,
                          });
                        }}
                        className="w-full text-xs px-2 py-1.5 border border-purple-300 rounded focus:outline-none focus:ring-1 focus:ring-purple-500 bg-gray-50"
                      />
                    </div>

                    <label className="flex items-center gap-3 p-3 rounded-lg border border-gray-200 hover:bg-gray-50 cursor-pointer transition-colors">
                      <input
                        type="checkbox"
                        checked={config.enumerate_tautomers || false}
                        onChange={(e) => onConfigChange({ ...config, enumerate_tautomers: e.target.checked })}
                        className="rounded text-purple-600 focus:ring-purple-500 w-4 h-4"
                      />
                      <div className="flex-1">
                        <div className="text-xs font-semibold text-gray-800">
                          {pick('枚举互变异构体 (Tautomers)', 'Enumerate Tautomers')}
                        </div>
                        <div className="text-[11px] text-gray-500">
                          {pick('增加配体异构体多样性，提升采样覆盖', 'Expands protomer/tautomer coverage')}
                        </div>
                      </div>
                    </label>
                  </div>
                </div>

                {/* Conformer & Seed */}
                <div className="bg-gray-50 rounded-lg border border-gray-200 p-3 space-y-2 text-xs text-gray-600">
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 bg-teal-500 rounded-full opacity-70"></span>
                    <span>
                      {pick('构象搜索强度：', 'Conformer Sampling: ')}
                      <strong className="text-gray-800">
                        {currentMode === 'research'
                          ? pick('多初始构象 × 多轮独立种子重复（由研究流程管理）', 'Multi-conformer × replicate sampling (managed by research protocol)')
                          : pick('标准多构象采样', 'Standard multi-conformer sampling')}
                      </strong>
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 bg-gray-400 rounded-full opacity-70"></span>
                    <span>
                      {pick('随机种子 (Seed)：', 'Random Seed: ')}
                      <strong className="text-gray-800">
                        {pick(
                          `基准 ${config.seed && config.seed > 0 ? config.seed : 42}，各轮独立记录`,
                          `Base ${config.seed && config.seed > 0 ? config.seed : 42} (derived per replicate)`,
                        )}
                      </strong>
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
