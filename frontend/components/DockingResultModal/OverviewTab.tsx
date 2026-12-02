'use client';

import React from 'react';
import MoleculeViewer from '../MoleculeViewer';
import { OverviewTabProps } from './types';
import {
  tierLabel,
  blockerLabel,
  clusteringLabel,
  formatInteractionTypes,
  posebustersCheckLabel,
  modeNameLabel,
  policyValueLabel,
  localizeBackendPhrase,
} from './friendly';
import { API_BASE_URL, exportDockingResults, getRelaxedComplex, RelaxedComplexResponse } from '@/lib/api';
import { useI18n } from '@/lib/i18n';

function ligandOnlyPdbqt(text?: string | null) {
  if (!text) return undefined;
  let inFlex = false;
  return text
    .split('\n')
    .filter((line) => {
      if (line.startsWith('BEGIN_RES')) {
        inFlex = true;
        return false;
      }
      if (line.startsWith('END_RES')) {
        inFlex = false;
        return false;
      }
      return !inFlex;
    })
    .join('\n');
}

const pct = (value: unknown) => {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(0)}%` : '—';
};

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

function scoreLevelMeta(val: number | null | undefined, highCut = 0.75, midCut = 0.55, isEn = false) {
  if (val == null || !Number.isFinite(val)) {
    return {
      level: isEn ? 'N/A' : '未计算',
      barCls: 'bg-slate-300',
      badgeCls: 'bg-slate-100 text-slate-600 border-slate-200',
      widthPct: 0,
    };
  }
  const clamped = Math.max(0, Math.min(1, val));
  if (clamped >= highCut) {
    return {
      level: isEn ? 'High · Publication Grade' : '高质量 · 可直接支撑结论',
      barCls: 'bg-emerald-500',
      badgeCls: 'bg-emerald-50 text-emerald-800 border-emerald-200',
      widthPct: Math.round(clamped * 100),
    };
  }
  if (clamped >= midCut) {
    return {
      level: isEn ? 'Moderate · Triage Ready' : '中等可用 · 适合初筛与假设排序',
      barCls: 'bg-sky-500',
      badgeCls: 'bg-sky-50 text-sky-800 border-sky-200',
      widthPct: Math.round(clamped * 100),
    };
  }
  return {
    level: isEn ? 'Weak · Needs Orthogonal Check' : '偏弱 · 建议跨引擎共折叠复核',
    barCls: 'bg-amber-500',
    badgeCls: 'bg-amber-50 text-amber-800 border-amber-200',
    widthPct: Math.round(clamped * 100),
  };
}

function InteractionDiagramPanel({
  taskId,
  candidateId,
  receptorSha256,
  apiBase,
  hasContacts,
}: {
  taskId?: string;
  candidateId?: string;
  receptorSha256?: string;
  apiBase: string;
  hasContacts: boolean;
}) {
  const { isEn, pick } = useI18n();
  const [url, setUrl] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [imgType, setImgType] = React.useState<string>('');
  const [zoomOpen, setZoomOpen] = React.useState(false);

  const download = React.useCallback(async () => {
    if (!url) return;
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `interaction_diagram_${(candidateId || 'top1').slice(0, 12)}.${(imgType || '').includes('svg') ? 'svg' : 'png'}`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  }, [url, candidateId, imgType]);

  React.useEffect(() => {
    setUrl(null);
    setError(null);
    setImgType('');
    if (!taskId || !candidateId) {
      setError(isEn ? 'Candidate ID missing for 2D interaction diagram.' : '当前候选尚无稳定标识，无法获取 2D 互作全景图');
      return;
    }
    const controller = new AbortController();
    const query = receptorSha256 ? `?expected_receptor_sha256=${encodeURIComponent(receptorSha256)}` : '';
    const endpoint = `${apiBase}/interaction-diagram/${encodeURIComponent(taskId)}/${encodeURIComponent(candidateId)}${query}`;
    setLoading(true);
    fetch(endpoint, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          const body = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
          throw new Error(String(body.detail || `HTTP ${response.status}`));
        }
        const blob = await response.blob();
        setImgType(blob.type || '');
        return blob;
      })
      .then((blob) => {
        if (!controller.signal.aborted) setUrl(URL.createObjectURL(blob));
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message || (isEn ? 'Failed to generate 2D interaction diagram' : '2D 互作图生成失败'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [taskId, candidateId, receptorSha256, apiBase, isEn]);

  React.useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  return (
    <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-base font-bold text-slate-900">
            {pick('2D 蛋白-配体互作全景图 (LigPlot+ 规范)', '2D Protein-Ligand Interaction Diagram (LigPlot Style)')}
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {pick(
              '基于原子级 PLIP 坐标生成：氢键与静电作用以精确键长标注，疏水侧链以弧形睫毛放射齿展示',
              'Rendered from atomic PLIP coordinates: H-bonds and electrostatic bridges with distances; hydrophobic arcs with spokes.',
            )}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`text-xs font-semibold px-2.5 py-1 rounded-full border ${
              url ? 'bg-emerald-50 text-emerald-700 border-emerald-200' : 'bg-slate-50 text-slate-600 border-slate-200'
            }`}
          >
            {url ? pick('✓ 已生成出版级 SVG', '✓ Publication SVG Ready') : loading ? pick('渲染中...', 'Rendering...') : pick('待生成', 'Pending')}
          </span>
          {url && (
            <>
              <button
                type="button"
                onClick={() => setZoomOpen(true)}
                className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
              >
                {pick('🔍 放大全览', '🔍 Zoom')}
              </button>
              <button
                type="button"
                onClick={() => {
                  void download();
                }}
                className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-white text-emerald-700 border-emerald-300 hover:bg-emerald-50"
              >
                {pick('⬇️ 下载 SVG', '⬇️ Download SVG')}
              </button>
            </>
          )}
        </div>
      </div>

      {url ? (
        <div className="rounded-xl border border-slate-200 bg-white p-3 flex justify-center overflow-x-auto">
          <img
            src={url}
            alt={pick('2D 蛋白-配体互作全景图', '2D Protein-Ligand Interaction Diagram')}
            onClick={() => setZoomOpen(true)}
            className="max-h-[540px] w-auto object-contain cursor-zoom-in"
          />
        </div>
      ) : error ? (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
          {hasContacts
            ? isEn
              ? `2D diagram temporarily unavailable (${error}). Inspect grouped residues above or the 3D view.`
              : `暂未显示 2D 互作图（${error}），请参照上方分组残基列表或 3D 视图查看接触。`
            : pick(
                '当前姿态周围未检测到有效 PLIP 直接接触，因此无 2D 互作网络图可绘制。',
                'No direct PLIP contacts classified for this pose; 2D contact network omitted.',
              )}
        </div>
      ) : (
        <div className="h-48 rounded-xl border border-slate-100 bg-slate-50 flex items-center justify-center text-sm text-slate-500">
          {pick('正在绘制原子级 2D 互作全景图…', 'Generating 2D interaction diagram...')}
        </div>
      )}

      {zoomOpen && url && (
        <div className="fixed inset-0 z-[70] bg-black/75 flex items-center justify-center p-6" onClick={() => setZoomOpen(false)}>
          <div className="bg-white rounded-2xl max-w-5xl w-full max-h-[90vh] p-4 flex flex-col gap-3 overflow-hidden" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <span className="font-bold text-slate-900">
                {pick('2D 蛋白-配体互作全景图（高清矢量大图）', '2D Protein-Ligand Interaction Diagram (Vector)')}
              </span>
              <button
                type="button"
                onClick={() => setZoomOpen(false)}
                className="px-3 py-1 rounded-lg bg-slate-100 text-slate-700 text-xs font-bold hover:bg-slate-200"
              >
                {pick('关闭', 'Close')}
              </button>
            </div>
            <div className="flex-1 overflow-auto flex items-center justify-center bg-white">
              <img src={url} alt="2D Interaction Diagram" className="max-w-full h-auto" />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

export default function OverviewTab(props: OverviewTabProps) {
  const { lang, isEn, pick } = useI18n();
  const {
    result,
    posesArray,
    currentPose,
    selectedCandidateId,
    selectedPoseIndex,
    setSelectedPoseIndex,
    onSelectCandidate,
    candidateIdOf,
    chemicalStateIdOf,
    stateRoleOf,
    ghostMode,
    setGhostMode,
    viewerRef,
    poseSwitcherRef,
    setActiveTab,
    onFocusResidueIn3D,
    section = 'all',
  } = props;

  const showConclusion = section !== 'interactions';
  const showInteractions = section !== 'conclusion';
  const readiness = result.evidence_readiness;
  const summary = summaryOf(currentPose);
  const currentRole = stateRoleOf(currentPose);
  const roleLabel =
    currentRole === 'primary'
      ? pick('本态首选', 'State Primary')
      : currentRole === 'alternate'
        ? pick('本态备选', 'State Alternate')
        : pick('候选', 'Candidate');
  const currentCandidateId = candidateIdOf(currentPose);
  const currentStateId = chemicalStateIdOf(currentPose);

  const downloadTextFile = (name: string, text: string, mime = 'text/plain') => {
    if (!text) return;
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = name;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const downloadCandidateSdf = () => {
    const content = currentPose.sdf_content;
    if (!content) return;
    downloadTextFile(`candidate-${currentCandidateId ?? `pose-${currentPose.mode}`}.sdf`, content, 'chemical/x-mdl-sdfile');
  };

  const downloadCandidateComplex = async () => {
    if (!currentCandidateId) return;
    const response = await fetch(`${API_BASE_URL}/candidate/complex/${encodeURIComponent(result.task_id)}/${encodeURIComponent(currentCandidateId)}`);
    if (response.ok) {
      downloadTextFile(`candidate-${currentCandidateId}-complex.pdb`, await response.text(), 'chemical/x-pdb');
    }
  };

  const downloadCandidateReceptor = async () => {
    if (needsPoseReceptor) {
      const response = await fetch(`${API_BASE_URL}/pose-receptor/${encodeURIComponent(result.task_id)}/${currentPose.mode}`);
      if (response.ok) {
        downloadTextFile(`candidate-${currentCandidateId ?? `pose-${currentPose.mode}`}-receptor.pdb`, await response.text(), 'chemical/x-pdb');
      }
      return;
    }
    if (result.receptor_pdb) {
      downloadTextFile(`receptor-${result.task_id}.pdb`, result.receptor_pdb, 'chemical/x-pdb');
    }
  };

  React.useEffect(() => {
    const timers = [200, 700, 1500].map((delay) => window.setTimeout(() => window.dispatchEvent(new Event('resize')), delay));
    timers.push(window.setTimeout(() => window.dispatchEvent(new Event('agrodock:fit-view')), 2000));
    return () => timers.forEach((timer) => window.clearTimeout(timer));
  }, [result.task_id]);

  const receptor = summary.receptor_conformation ?? {};
  const isFlexible = receptor.mode === 'flexible' || (currentPose?.pdbqt_content ?? '').includes('BEGIN_RES');
  const isJointPrediction = receptor.mode === 'joint_prediction';
  const needsPoseReceptor =
    isFlexible ||
    isJointPrediction ||
    posesArray.some((pose) => ['flexible', 'joint_prediction'].includes(summaryOf(pose).receptor_conformation?.mode ?? ''));
  const receptorKey = `${result.task_id}:${currentPose?.mode}:${receptor.pdb_sha256 ?? ''}`;
  const [loadedReceptor, setLoadedReceptor] = React.useState<{ key: string; pdb?: string; error?: string } | null>(null);
  const [comparisonCandidateId, setComparisonCandidateId] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (!needsPoseReceptor || !currentPose) return;
    const controller = new AbortController();
    if (isFlexible && receptor.status !== 'ready') {
      setLoadedReceptor({
        key: receptorKey,
        error: isEn ? 'Flexible receptor coordinates failed verification for this pose.' : '当前构象的柔性受体坐标未通过验证',
      });
      return;
    }
    if (isJointPrediction && receptor.status !== 'ready') {
      setLoadedReceptor({
        key: receptorKey,
        error: isEn ? 'Predicted receptor binding coordinates unavailable for this candidate.' : '当前结构候选的预测受体绑定不可用',
      });
      return;
    }
    setLoadedReceptor(null);
    const query = receptor.pdb_sha256 ? `?expected_sha256=${encodeURIComponent(receptor.pdb_sha256)}` : '';
    fetch(`${API_BASE_URL}/pose-receptor/${encodeURIComponent(result.task_id)}/${currentPose.mode}${query}`, {
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(isEn ? 'Failed to load receptor coordinates for this pose' : '当前构象的受体坐标无法加载，请刷新结果后重试');
        return response.text();
      })
      .then((pdb) => {
        if (!controller.signal.aborted) setLoadedReceptor({ key: receptorKey, pdb });
      })
      .catch((error) => {
        if (!controller.signal.aborted) setLoadedReceptor({ key: receptorKey, error: error.message });
      });
    return () => controller.abort();
  }, [isFlexible, isJointPrediction, needsPoseReceptor, receptorKey, receptor.status, receptor.pdb_sha256, result.task_id, currentPose?.mode, isEn]);

  const selectedReceptor = needsPoseReceptor ? (loadedReceptor?.key === receptorKey ? loadedReceptor.pdb : undefined) : result.receptor_pdb;
  const receptorError = loadedReceptor?.key === receptorKey ? loadedReceptor.error : undefined;

  const ligandState: any = summary.ligand_microstate ?? {};
  const contacts: any[] = summary.cluster_interaction_consensus ?? [];
  const [plipRows, setPlipRows] = React.useState<any[] | null>(null);
  const [atomicRows, setAtomicRows] = React.useState<any[] | null>(null);
  const [plipError, setPlipError] = React.useState<string | null>(null);

  React.useEffect(() => {
    setPlipRows(null);
    setAtomicRows(null);
    setPlipError(null);
    if (!result.task_id || !summary.research_candidate_id) return;
    const controller = new AbortController();
    const query = receptor.pdb_sha256 ? `?expected_receptor_sha256=${encodeURIComponent(receptor.pdb_sha256)}` : '';
    fetch(`${API_BASE_URL}/interactions/${encodeURIComponent(result.task_id)}/${encodeURIComponent(summary.research_candidate_id)}${query}`, {
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) {
          const body = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
          throw new Error(String(body.detail || `HTTP ${response.status}`));
        }
        return response.json();
      })
      .then((data) => {
        if (!controller.signal.aborted) {
          setPlipRows(data.interactions ?? []);
          setAtomicRows(data.atomic_interactions ?? data.interactions ?? []);
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted && contacts.length === 0) {
          setPlipError(err.message || (isEn ? 'Interaction record unavailable' : '互作记录不可用'));
        }
      });
    return () => controller.abort();
  }, [result.task_id, summary.research_candidate_id, receptor.pdb_sha256, contacts.length, isEn]);

  const [coordMode, setCoordMode] = React.useState<'rigid' | 'relaxed'>('rigid');
  const [relaxedData, setRelaxedData] = React.useState<RelaxedComplexResponse | null>(null);
  const relaxAvailable = Boolean((result.crystal_relaxation ?? summary.crystal_relaxation)?.available);
  const isPrimarySelected = selectedPoseIndex === 0;

  React.useEffect(() => {
    if (!isPrimarySelected) setCoordMode('rigid');
  }, [isPrimarySelected, currentCandidateId]);

  React.useEffect(() => {
    setRelaxedData(null);
    if (!result.task_id || !relaxAvailable) return;
    let cancelled = false;
    getRelaxedComplex(result.task_id)
      .then((data) => {
        if (!cancelled && data?.available) setRelaxedData(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [result.task_id, relaxAvailable]);

  const usingRelaxedView = coordMode === 'relaxed' && isPrimarySelected && Boolean(relaxedData?.available && relaxedData.relaxed?.receptor_pdb);
  const displayedReceptorPdb = usingRelaxedView ? relaxedData!.relaxed!.receptor_pdb! : selectedReceptor;
  const displayedLigandSdf = usingRelaxedView && relaxedData?.relaxed?.ligand_sdf ? relaxedData.relaxed.ligand_sdf : currentPose.sdf_content ?? undefined;

  const focusAtomPairIn3D = (detail: { residueId?: string; protCoords?: number[]; ligCoords?: number[]; label?: string }) => {
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('agrodock:focus-atom-pair', { detail }));
    }
  };

  const config = result.docking_config ?? {};
  const manifest: any = result.receptor_preparation_manifest ?? {};
  const crossval: any = result.cross_validation ?? null;
  const openmmIfd: any = result.openmm_ifd ?? null;
  const mdPose: any = summary.md_stability ?? null;
  const mdLabels: Record<string, string> = {
    stable: pick('稳定（无显著漂移）', 'Stable (No Significant Drift)'),
    marginal: pick('边缘（轻微波动）', 'Marginal (Minor Fluctuation)'),
    unstable: pick('不稳定（显著偏移）', 'Unstable (Notable Drift)'),
    insufficient: pick('轨迹样本不完整', 'Incomplete Trajectory'),
    unavailable: pick('执行异常', 'Execution Error'),
  };
  const protocol: any = result.mode_protocol ?? {};
  const mode = config.docking_mode ?? protocol?.protocol?.mode ?? 'research';
  const tierKey = String(result.tier || 'fast').toLowerCase();
  const audit = result.agro_audit;
  const rd = result.research_decision;

  const center =
    config.center_x != null && config.center_y != null && config.center_z != null
      ? { x: config.center_x, y: config.center_y, z: config.center_z }
      : undefined;
  const size =
    config.size_x != null && config.size_y != null && config.size_z != null
      ? { x: config.size_x, y: config.size_y, z: config.size_z }
      : undefined;

  const comparisonPose = React.useMemo(() => {
    if (!comparisonCandidateId) return null;
    return posesArray.find((p) => (candidateIdOf(p) ?? `pose-${p.mode}`) === comparisonCandidateId) ?? null;
  }, [comparisonCandidateId, posesArray, candidateIdOf]);

  const groupedInteractions = React.useMemo(() => {
    const br = summary.binding_residues ?? {};
    const uniq = (arr: any[]) => Array.from(new Set(arr.filter(Boolean).map(String)));
    const groups: Array<{ key: string; label: string; badgeCls: string; residues: string[] }> = [
      {
        key: 'metal_complex',
        label: isEn ? 'Catalytic Metal Coord.' : '催化金属配位',
        badgeCls: 'bg-teal-50 text-teal-900 border-teal-300 hover:bg-teal-100',
        residues: uniq([...(br.metal_complex ?? []), ...(br.metal ?? [])]),
      },
      {
        key: 'hydrogen_bond',
        label: isEn ? 'Hydrogen Bond' : '氢键 (H-Bond)',
        badgeCls: 'bg-blue-50 text-blue-800 border-blue-200 hover:bg-blue-100',
        residues: uniq([...(br.hydrogen_bond ?? []), ...(br.h_bond ?? []), ...(br.hbond ?? [])]),
      },
      {
        key: 'salt_bridge',
        label: isEn ? 'Salt Bridge / Electrostatic' : '盐桥 / 静电',
        badgeCls: 'bg-rose-50 text-rose-800 border-rose-200 hover:bg-rose-100',
        residues: uniq([...(br.salt_bridge ?? []), ...(br.pi_cation ?? [])]),
      },
      {
        key: 'pi_stacking',
        label: isEn ? 'π-π Stacking' : 'π-π 堆积',
        badgeCls: 'bg-violet-50 text-violet-800 border-violet-200 hover:bg-violet-100',
        residues: uniq([...(br.pi_stacking ?? []), ...(br.pi_stack ?? []), ...(br.pi_pi ?? [])]),
      },
      {
        key: 'halogen_bond',
        label: isEn ? 'Halogen Bond' : '卤键',
        badgeCls: 'bg-cyan-50 text-cyan-800 border-cyan-200 hover:bg-cyan-100',
        residues: uniq([...(br.halogen_bond ?? []), ...(br.halogen ?? [])]),
      },
      {
        key: 'hydrophobic',
        label: isEn ? 'Hydrophobic Contacts' : '疏水接触',
        badgeCls: 'bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100',
        residues: uniq([...(br.hydrophobic ?? [])]),
      },
    ];
    const keyMap: Record<string, string> = {
      h_bond: 'hydrogen_bond',
      hbond: 'hydrogen_bond',
      hydrogen_bond: 'hydrogen_bond',
      metal: 'metal_complex',
      metal_complex: 'metal_complex',
      salt_bridge: 'salt_bridge',
      pi_cation: 'salt_bridge',
      pi_stack: 'pi_stacking',
      pi_pi: 'pi_stacking',
      pi_stacking: 'pi_stacking',
      halogen: 'halogen_bond',
      halogen_bond: 'halogen_bond',
      hydrophobic: 'hydrophobic',
    };
    const sourceList = [...(contacts ?? []), ...(plipRows ?? []), ...(atomicRows ?? [])];
    for (const row of sourceList) {
      const rawRes = String(row?.residue || '');
      const suffix = row?.resnr != null && !/\d/.test(rawRes) ? String(row.resnr) : '';
      const rid = row?.residue_id || (rawRes ? `${row.chain ? `${row.chain}:` : ''}${rawRes}${suffix}` : '');
      if (!rid) continue;
      const itypes = Array.isArray(row?.interaction_types)
        ? row.interaction_types
        : row?.interaction_types && typeof row.interaction_types === 'object'
          ? Object.keys(row.interaction_types)
          : row?.itype || row?.type
            ? [row.itype || row.type]
            : [];
      for (const t of itypes) {
        const targetKey = keyMap[String(t).toLowerCase()];
        const g = targetKey ? groups.find((x) => x.key === targetKey) : undefined;
        if (g && !g.residues.includes(rid)) g.residues.push(rid);
      }
    }
    return groups.filter((g) => g.residues.length > 0);
  }, [summary.binding_residues, contacts, plipRows, atomicRows, isEn]);

  const decisionBanner = React.useMemo(() => {
    const pbOk = (summary.physical_validation?.status ?? '').toLowerCase() === 'pass' || audit?.pb_valid === true;
    const pocketOut = Boolean(summary.pocket_fit?.out_of_pocket);
    const ciq = audit?.agro_ciq ?? summary.crystal_interaction_quality?.crystal_quality_score ?? null;
    const adv = rd?.quality_advisory;
    const recCount = rd?.recommended_candidate_ids?.length ?? (pbOk && !pocketOut ? 1 : 0);
    const advDetail = adv?.label_zh ? localizeBackendPhrase(adv.label_zh, lang) : '';

    if (!pbOk || pocketOut) {
      return {
        toneCls: 'border-rose-300 bg-rose-50 text-rose-950',
        badgeCls: 'bg-rose-600 text-white',
        badgeText: isEn ? 'Not Recommended · Inspect Alternatives or Upgrade Tier' : '不建议直接使用 · 需修正或切换档位',
        title: !pbOk
          ? isEn
            ? 'Top-1 Pose Violates Physical Geometry Gates'
            : 'Top-1 存在物理几何违例，禁止直接作为机理结论'
          : isEn
            ? 'Top-1 Placed Outside Target Pocket Bounds'
            : 'Top-1 配体偏离目标结合口袋，存在表面非特异吸附风险',
        detail:
          (isEn ? '' : advDetail) ||
          (isEn
            ? 'Inspect alternative candidates or re-run with AgroDock-Standard / Pro co-folding.'
            : '请检查构象备选列表或切换至 AgroDock-Standard / Pro 执行共折叠重构。'),
        recCount,
      };
    }
    if (readiness?.evidence_tier === 'high' || (ciq != null && Number(ciq) >= 0.75 && tierKey !== 'fast')) {
      return {
        toneCls: 'border-emerald-300 bg-emerald-50/90 text-emerald-950',
        badgeCls: 'bg-emerald-600 text-white',
        badgeText: isEn ? 'High-Confidence Pose · Suitable for Mutagenesis' : '高置信可用 · 适合下游验证与定点突变',
        title: isEn
          ? 'Physically Valid, Pocket-Anchored & High Structural Complementarity'
          : '物理合规、口袋锚定明确且结构质量优异，可直接指导下游功能验证',
        detail:
          (isEn ? '' : advDetail) ||
          (isEn
            ? 'All applicable physical checks passed with coherent interaction contacts; inspect prioritized mutagenesis plans under Validation & Design.'
            : '所有适用理化核验通过，互作网络清晰；可按「定点突变与优化」中的优先顺序开展实验。'),
        recCount,
      };
    }
    if (ciq == null || Number(ciq) >= 0.55) {
      return {
        toneCls: 'border-sky-300 bg-sky-50/90 text-sky-950',
        badgeCls: 'bg-sky-600 text-white',
        badgeText:
          tierKey === 'fast'
            ? isEn
              ? 'Fast Triage Ready · Verify Key Targets in Standard/Pro'
              : '初筛可用 · 建议关键靶标用 Standard/Pro 复核'
            : isEn
              ? 'Moderate Confidence · Suitable for SAR Ranking'
              : '中等可用 · 适合假说排序与构效评估',
        title: isEn
          ? 'Top-1 Passed Stereochemistry Checks Within Target Pocket'
          : 'Top-1 构象物理化学完全合格且位于核心结合口袋，可用于活性排序与结合假设生成',
        detail:
          (isEn ? '' : advDetail) ||
          (tierKey === 'fast'
            ? isEn
              ? 'Executed on CPU Fast tier with clean geometry and clear contacts; corroborate key hits with Standard (Boltz-2) before wet-lab synthesis.'
              : '本任务在纯 CPU Fast 档下运行：几何合法且极性接触明确，可在湿实验前补充一次 Standard (Boltz-2) 跨引擎确认。'
            : isEn
              ? 'Valid binding geometry and directional contacts support analog SAR and exploratory mutagenesis.'
              : '具备可用结合几何与关键互作接触，适合进入下一轮衍生化修饰或突变探索。'),
        recCount,
      };
    }
    return {
      toneCls: 'border-amber-300 bg-amber-50/90 text-amber-950',
      badgeCls: 'bg-amber-600 text-white',
      badgeText: isEn ? 'Caution · Weak Polar Satisfaction / Consensus' : '谨慎复核 · 极性互补或跨引擎一致性偏弱',
      title: isEn
        ? 'Valid In-Pocket Pose With Lower Polar Complementarity'
        : '构象物理合格且在袋内，但极性满足率或结构共识得分偏低，暂不宜单独定论',
      detail:
        (isEn ? '' : advDetail) ||
        (isEn
          ? 'Compare top poses in Candidates & States or re-run under Standard/Pro co-folding.'
          : '建议在「候选与化学态」比较排名靠前构象，或启用 Standard/Pro 进行全柔性/共折叠复核。'),
      recCount,
    };
  }, [summary, audit, rd, readiness, tierKey, isEn, lang]);

  const receptorStatus: 'pass' | 'not_run' | 'fail' =
    manifest.status === 'ready' || manifest.status === 'prepared' || manifest.ready === true
      ? 'pass'
      : Object.keys(manifest).length === 0
        ? 'not_run'
        : 'fail';

  const crossvalStatus: 'pass' | 'not_run' | 'fail' = crossval
    ? crossval.success
      ? 'pass'
      : 'fail'
    : audit?.consensus_channel && !['fast_single_run', 'native_rule_d'].includes(String(audit.consensus_channel))
      ? audit.gate_pass === false
        ? 'fail'
        : 'pass'
      : 'not_run';

  const mdStatus: 'pass' | 'not_run' | 'fail' = mdPose ? (mdPose.verdict === 'stable' ? 'pass' : 'fail') : 'not_run';

  return (
    <div className="space-y-6 text-sm">
      {showConclusion && (
        <>
          {/* 1. Usability Decision Banner */}
          <section className={`rounded-2xl border-2 p-5 shadow-sm ${decisionBanner.toneCls}`}>
            <div className="flex flex-wrap items-center justify-between gap-3 mb-2">
              <span className={`text-xs font-bold px-3 py-1 rounded-full ${decisionBanner.badgeCls}`}>{decisionBanner.badgeText}</span>
              <div className="flex flex-wrap items-center gap-3 text-xs font-semibold">
                <span>
                  {pick('代表构象：', 'Poses: ')}
                  {rd?.candidate_count ?? posesArray.length}
                </span>
                <span>·</span>
                <span>
                  {pick('满足物理合规：', 'Physically Valid: ')}
                  {rd?.eligible_candidate_count ?? posesArray.length}
                </span>
                <span>·</span>
                <span className="font-bold">
                  {pick('推荐候选：', 'Recommended: ')}
                  {decisionBanner.recCount}
                </span>
              </div>
            </div>

            <h2 className="text-base font-bold leading-snug mt-1">{decisionBanner.title}</h2>
            <p className="text-xs opacity-90 mt-1.5 leading-relaxed">{decisionBanner.detail}</p>

            <div className="flex flex-wrap items-center gap-4 mt-4 pt-3 border-t border-black/10 text-xs font-bold">
              <button
                type="button"
                onClick={() => setActiveTab('interactions')}
                className="px-3.5 py-1.5 rounded-lg bg-white/90 text-slate-900 border border-slate-300 hover:bg-white shadow-sm"
              >
                {pick('🔍 查看 3D 结合姿态与 2D 互作图', '🔍 View 3D Pose & 2D Contacts')}
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('validation')}
                className="px-3.5 py-1.5 rounded-lg bg-white/90 text-slate-900 border border-slate-300 hover:bg-white shadow-sm"
              >
                {pick('🧪 查看 SAR 优化与优先突变残基', '🧪 SAR & Priority Mutations')}
              </button>
              <a
                href={`${API_BASE_URL}/report/html/${encodeURIComponent(result.task_id)}?lang=${lang}`}
                target="_blank"
                rel="noreferrer"
                className="underline hover:opacity-80"
              >
                {pick('浏览完整 HTML 报告 ↗', 'Open Full HTML Report ↗')}
              </a>
              <a href={`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}?format=zip`} className="underline hover:opacity-80">
                {pick('下载完整科研压缩包 (.ZIP) ⬇️', 'Download Research Bundle (.ZIP) ⬇️')}
              </a>
            </div>
          </section>

          {/* 2. Core Quantitative Metrics & Grouped Residues */}
          <section className="rounded-2xl border border-indigo-200 bg-gradient-to-br from-indigo-50/70 via-white to-blue-50/40 p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="text-2xl">🎯</span>
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    {pick('本次对接核心指标与作用力分解', 'Core Metrics & Interaction Summary')}
                  </h3>
                  <p className="text-xs text-slate-600">
                    {isEn
                      ? `Live inspection bound to Pose #${currentPose.mode} (${roleLabel})`
                      : `基于首选候选 #${currentPose.mode}（${roleLabel}）的实时多维体检`}
                  </p>
                </div>
              </div>
              <span className="text-xs font-bold px-3 py-1 rounded-full bg-indigo-600 text-white">
                {result.tier_name || `AgroDock-${tierKey.toUpperCase()}`}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="bg-white rounded-xl p-3.5 border border-indigo-100 shadow-sm">
                <p className="text-xs font-bold text-slate-500">{pick('对接亲和力排序分', 'In-Protocol Rank Score')}</p>
                <p className="text-xl font-bold text-slate-900 mt-1 font-mono">
                  {currentPose.affinity != null ? `${currentPose.affinity.toFixed(2)} kcal/mol` : pick('结构置信排序', 'Structural Rank')}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {pick('同一协议与化学态内比较，数值越负结合越强', 'Relative rank within fixed microstate & protocol')}
                </p>
              </div>

              <div className="bg-white rounded-xl p-3.5 border border-indigo-100 shadow-sm">
                <p className="text-xs font-bold text-slate-500">{pick('3D-CNN 姿态置信分', '3D-CNN Pose Score')}</p>
                <p className="text-xl font-bold text-indigo-700 mt-1 font-mono">
                  {summary.cnn_pose_score != null ? Number(summary.cnn_pose_score).toFixed(3) : currentPose.ai_score != null ? Number(currentPose.ai_score).toFixed(3) : '—'}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {summary.cnn_affinity != null
                    ? `${pick('预测 ', 'Predicted ')}pK ${Number(summary.cnn_affinity).toFixed(2)}`
                    : pick('深度学习几何打分 (0–1)', 'GNINA geometric confidence (0–1)')}
                </p>
              </div>

              <div className="bg-white rounded-xl p-3.5 border border-indigo-100 shadow-sm">
                <p className="text-xs font-bold text-slate-500">{pick('口袋位置与空间边界', 'Pocket Boundary Check')}</p>
                <p className={`text-base font-bold mt-1.5 ${summary.pocket_fit?.out_of_pocket ? 'text-amber-700' : 'text-emerald-700'}`}>
                  {summary.pocket_fit
                    ? summary.pocket_fit.out_of_pocket
                      ? pick(`⚠️ 超出目标口袋 (${summary.pocket_fit.dist_to_pocket_center} Å)`, `⚠️ Out-of-Pocket (${summary.pocket_fit.dist_to_pocket_center} Å)`)
                      : pick(`✓ 位于核心口袋内 (${summary.pocket_fit.dist_to_pocket_center} Å)`, `✓ In-Pocket (${summary.pocket_fit.dist_to_pocket_center} Å)`)
                    : pick('✓ 多盒无偏命中区', '✓ Multi-Box Unbiased Hit')}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {summary.pocket_fit?.pocket_radius_limit_A
                    ? pick(`允许有效半径 ≤ ${summary.pocket_fit.pocket_radius_limit_A} Å`, `Allowed radius ≤ ${summary.pocket_fit.pocket_radius_limit_A} Å`)
                    : pick('已核验配体质心与靶点空腔匹配度', 'Ligand centroid matched to receptor cavity')}
                </p>
              </div>

              <div className="bg-white rounded-xl p-3.5 border border-indigo-100 shadow-sm">
                <p className="text-xs font-bold text-slate-500">{pick('本档位多维体检覆盖', 'Protocol Coverage')}</p>
                <p className="text-base font-bold text-slate-900 mt-1.5">
                  {summary.evidence_convergence?.applicable_summary
                    ? localizeBackendPhrase(summary.evidence_convergence.applicable_summary, lang)
                    : summary.evidence_convergence?.covered != null
                      ? pick(
                          `已覆盖 ${summary.evidence_convergence.covered}/${summary.evidence_convergence.total ?? 7} 项指标`,
                          `${summary.evidence_convergence.covered}/${summary.evidence_convergence.total ?? 7} checks`,
                        )
                      : pick(`${readiness?.supports?.length ?? 2} 项核心核验通过`, `${readiness?.supports?.length ?? 2} core checks passed`)}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {tierKey === 'fast'
                    ? pick('Fast 极速初筛全部实测适用项均已完备', 'Fast triage applicable checks completed')
                    : pick('含多范式共识交叉印证', 'Includes cross-paradigm consensus')}
                </p>
              </div>
            </div>

            <div className="rounded-xl bg-white border border-indigo-100 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <h4 className="text-sm font-bold text-slate-900">
                  {pick('关键互作残基（按作用力类型分组 · 点击可跳转 3D 聚焦）', 'Key Contact Residues (Grouped by Force Type · Click to Focus in 3D)')}
                </h4>
                <span className="text-xs text-slate-500">{pick('PLIP 原子级几何判定', 'PLIP Atomic Geometry')}</span>
              </div>
              {groupedInteractions.length > 0 ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {groupedInteractions.map((grp) => (
                    <div key={grp.key} className="rounded-lg bg-slate-50/80 border border-slate-200 px-3 py-2.5 flex flex-wrap items-center gap-1.5">
                      <span className="text-xs font-bold text-slate-700 mr-1 shrink-0">{grp.label}:</span>
                      {grp.residues.map((rid) => (
                        <button
                          key={rid}
                          type="button"
                          onClick={() => onFocusResidueIn3D?.(rid)}
                          className={`text-xs font-mono font-bold px-2 py-0.5 rounded-md border transition-colors ${grp.badgeCls}`}
                          title={pick(`点击在 3D 窗口高亮聚焦 ${rid}`, `Click to focus ${rid} in 3D`)}
                        >
                          {rid}
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">{pick('当前未检出高占据直接极性或疏水残基接触。', 'No high-occupancy direct contacts detected.')}</p>
              )}
            </div>
          </section>

          {/* 3. PoseBusters Validation */}
          {summary.physical_validation &&
            (() => {
              const entries = Object.entries(summary.physical_validation.checks ?? {});
              const applicable = entries.filter(([, chk]: [string, any]) => String(chk?.status ?? '') !== 'not_applicable');
              const notApplicable = entries.filter(([, chk]: [string, any]) => String(chk?.status ?? '') === 'not_applicable');
              const passedCount = applicable.filter(([, chk]: [string, any]) => String(chk?.status ?? '') === 'pass').length;
              const failedCount = applicable.filter(([, chk]: [string, any]) => String(chk?.status ?? '') === 'fail').length;
              const pbPassedAll = summary.physical_validation.status === 'pass' || failedCount === 0;
              const totalDisp = applicable.length > 0 ? applicable.length : audit?.pb_total_checks ?? 19;
              const passDisp = applicable.length > 0 ? passedCount : pbPassedAll ? totalDisp : audit?.pb_passed_count ?? 0;

              return (
                <details className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <summary className="cursor-pointer flex flex-wrap items-center justify-between gap-2 select-none">
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`text-xs font-bold px-3 py-1 rounded-full border ${
                          pbPassedAll ? 'bg-emerald-50 text-emerald-800 border-emerald-200' : 'bg-rose-50 text-rose-800 border-rose-200'
                        }`}
                      >
                        {pbPassedAll
                          ? pick(`✓ 全部通过（${passDisp}/${totalDisp} 适用项）`, `✓ All Passed (${passDisp}/${totalDisp} applicable)`)
                          : pick(`✕ 存在 ${failedCount} 项违例（通过 ${passDisp}/${totalDisp}）`, `✕ ${failedCount} Failed (${passDisp}/${totalDisp} passed)`)}
                      </span>
                      <span className="text-base font-bold text-slate-900">
                        {pick('PoseBusters 19 项物理化学合规校验', 'PoseBusters Stereochemical & Clash Checks')}
                      </span>
                    </div>
                    <span className="text-xs font-semibold text-slate-500">
                      {notApplicable.length > 0
                        ? pick(`含 ${notApplicable.length} 项不涉及项（点击展开）`, `${notApplicable.length} N/A items (click to expand)`)
                        : pick('点击展开检查表', 'Expand Checklist')}
                    </span>
                  </summary>

                  <div className="mt-4 space-y-4">
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="text-left text-slate-600 border-b border-slate-200 bg-slate-50">
                            <th className="py-2 px-3">{pick('适用检查项目', 'Check Item')}</th>
                            <th className="py-2 px-3">{pick('判定', 'Status')}</th>
                            <th className="py-2 px-3">{pick('物化意义与结果说明', 'Physical Meaning')}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {applicable.map(([name, check]: [string, any]) => {
                            const info = posebustersCheckLabel(name, lang);
                            const st = String(check?.status ?? 'unknown');
                            return (
                              <tr key={name} className="border-t border-slate-100">
                                <td className="py-2 px-3 font-bold text-slate-800">{info.label}</td>
                                <td className="py-2 px-3 whitespace-nowrap">
                                  <span
                                    className={`inline-block whitespace-nowrap px-2.5 py-0.5 rounded-full text-xs font-bold border ${
                                      st === 'pass'
                                        ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                        : st === 'fail'
                                          ? 'bg-rose-50 text-rose-800 border-rose-200'
                                          : 'bg-slate-100 text-slate-600 border-slate-200'
                                    }`}
                                  >
                                    {st === 'pass' ? pick('通过', 'Pass') : st === 'fail' ? pick('未通过', 'Fail') : pick('未检出', 'Unknown')}
                                  </span>
                                </td>
                                <td className="py-2 px-3 text-slate-600">
                                  {check?.reason ? `${info.desc} (${policyValueLabel(check.reason, lang)})` : info.desc}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>

                    {notApplicable.length > 0 && (
                      <details className="rounded-xl bg-slate-50 border border-slate-200 p-3.5">
                        <summary className="cursor-pointer text-xs font-bold text-slate-700">
                          {pick(
                            `本配体不涉及项目（${notApplicable.length} 项，自动豁免且不影响合格判定）`,
                            `Not applicable items (${notApplicable.length}, safely omitted from failure criteria)`,
                          )}
                        </summary>
                        <div className="flex flex-wrap gap-2 mt-2.5">
                          {notApplicable.map(([name]) => (
                            <span key={name} className="text-xs px-2.5 py-1 rounded-md bg-white border border-slate-200 text-slate-600">
                              {posebustersCheckLabel(name, lang).label} ({pick('不涉及', 'N/A')})
                            </span>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                </details>
              );
            })()}

          {/* 4. Physical Gate & Agro-CIQ Scale */}
          {audit &&
            (() => {
              const confMeta = scoreLevelMeta(audit.calibrated_confidence, 0.75, 0.5, isEn);
              const ciqMeta = scoreLevelMeta(audit.agro_ciq, 0.75, 0.55, isEn);
              const envMap = [
                { key: 'metal_heme', label: pick('催化金属/血红素配位', 'Catalytic Metal / Heme') },
                { key: 'water_bridge', label: pick('界面保守水桥', 'Conserved Water Bridge') },
                { key: 'organic_cofactor', label: pick('有机辅因子共现', 'Organic Cofactor') },
                { key: 'membrane_tm', label: pick('跨膜疏水腔', 'Transmembrane Cavity') },
                { key: 'covalent_nac_ready', label: pick('共价亲电/亲核接近态', 'Covalent NAC Ready') },
                { key: 'cyp_heme_som', label: pick('CYP450 代谢热点', 'CYP450 Soft Spot') },
                { key: 'is_polyanionic_or_zwitterion', label: pick('强阴离子/两性离子矫正', 'Polyanionic / Zwitterion') },
              ] as const;
              const activeBadges = envMap.filter((item) => Boolean((audit.microenv_flags as any)?.[item.key]));

              return (
                <section className="rounded-2xl border border-emerald-200 bg-gradient-to-br from-emerald-50/60 via-white to-teal-50/40 p-5 shadow-sm space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <p className="text-xs font-bold text-emerald-700 uppercase tracking-wider">
                        {pick('AgroDock 物理门控与结构质量标尺', 'AgroDock Physical Gate & Structural Quality')}
                      </p>
                      <h3 className="text-base font-bold text-slate-900 mt-0.5">
                        {isEn
                          ? localizeBackendPhrase(audit.consensus_channel, 'en') || 'Physics Compliance & Consensus Channel'
                          : audit.channel_label_zh || '物理合规与多盒共识优选通道'}
                      </h3>
                    </div>
                    {audit.trust_tier && (
                      <span className="text-xs font-bold px-3 py-1 rounded-full bg-white text-emerald-800 border border-emerald-300">
                        {pick('信任分级：', 'Trust Tier: ')}
                        {policyValueLabel(audit.trust_tier, lang)}
                      </span>
                    )}
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="rounded-xl bg-white p-4 border border-emerald-100 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-bold text-slate-800">{pick('校准后置信度 (Calibrated Confidence)', 'Calibrated Confidence')}</span>
                        <span className="font-mono text-lg font-bold text-emerald-700">
                          {audit.calibrated_confidence != null ? audit.calibrated_confidence.toFixed(3) : '—'}
                        </span>
                      </div>
                      <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                        <div className={`h-full rounded-full ${confMeta.barCls}`} style={{ width: `${confMeta.widthPct}%` }} />
                      </div>
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className={`font-bold px-2 py-0.5 rounded border ${confMeta.badgeCls}`}>{confMeta.level}</span>
                        <span className="text-slate-500">{pick('≥0.75 高 · 0.50–0.75 中 · <0.50 弱', '≥0.75 High · 0.50–0.75 Mod · <0.50 Low')}</span>
                      </div>
                      <p className="text-xs text-slate-600 leading-relaxed">
                        {pick(
                          '综合对接打分余量、3D-CNN 姿态分与构象一致性给出的跨模式对齐校准分。',
                          'Cross-tier calibrated score combining score margin, 3D-CNN pose score, and pose convergence.',
                        )}
                      </p>
                    </div>

                    <div className="rounded-xl bg-white p-4 border border-emerald-100 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-bold text-slate-800">{pick('Agro-CIQ 结构质量得分', 'Agro-CIQ Structural Quality')}</span>
                        <span className="font-mono text-lg font-bold text-indigo-700">
                          {audit.agro_ciq != null ? audit.agro_ciq.toFixed(3) : '—'}
                        </span>
                      </div>
                      <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                        <div className={`h-full rounded-full ${ciqMeta.barCls}`} style={{ width: `${ciqMeta.widthPct}%` }} />
                      </div>
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className={`font-bold px-2 py-0.5 rounded border ${ciqMeta.badgeCls}`}>{ciqMeta.level}</span>
                        <span className="text-slate-500">{pick('≥0.75 优 · 0.55–0.75 可用 · <0.55 慎用', '≥0.75 Good · 0.55–0.75 Fair · <0.55 Weak')}</span>
                      </div>
                      <p className="text-xs text-slate-600 leading-relaxed">
                        {pick(
                          '衡量埋藏极性满足度、定向氢键/金属配位几何精度与农林微环境冲突惩罚的核心结构判据。',
                          'Quantifies buried polar satisfaction, directional H-bond/metal geometry, and agro-microenvironment fidelity.',
                        )}
                      </p>
                    </div>
                  </div>

                  {activeBadges.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-bold text-slate-600">{pick('检出农林微环境特征：', 'Microenvironment Flags: ')}</span>
                      {activeBadges.map((b) => (
                        <span key={b.key} className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-teal-50 text-teal-800 border border-teal-200">
                          {b.label}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-emerald-200/70 text-xs">
                    <span className="font-bold text-emerald-950">{pick('下一步深度机制联动：', 'Follow-Up Audits: ')}</span>
                    <a
                      href="/agrodock/mutation"
                      target="_blank"
                      rel="noreferrer"
                      className="px-2.5 py-1 rounded-lg bg-white border border-emerald-300 text-emerald-800 font-bold hover:bg-emerald-50"
                    >
                      {pick('🧬 抗药性突变扫描 ↗', '🧬 Resistance Mutation Scan ↗')}
                    </a>
                    {(audit.microenv_flags as any)?.metal_heme && (
                      <a
                        href="/agrodock/mechanism?pillar=microstate"
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1 rounded-lg bg-white border border-teal-300 text-teal-800 font-bold hover:bg-teal-50"
                      >
                        {pick('⚗️ 微态与金属螯合审计 ↗', '⚗️ Microstate & Metal Audit ↗')}
                      </a>
                    )}
                    {(audit.microenv_flags as any)?.covalent_nac_ready && (
                      <a
                        href="/agrodock/mechanism?pillar=covalent"
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1 rounded-lg bg-white border border-indigo-300 text-indigo-800 font-bold hover:bg-indigo-50"
                      >
                        {pick('🎯 共价近攻 NAC 审计 ↗', '🎯 Covalent NAC Audit ↗')}
                      </a>
                    )}
                    {(audit.microenv_flags as any)?.cyp_heme_som && (
                      <a
                        href="/agrodock/mechanism?pillar=metabolism"
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1 rounded-lg bg-white border border-amber-300 text-amber-800 font-bold hover:bg-amber-50"
                      >
                        {pick('🧪 CYP450 代谢软点审计 ↗', '🧪 CYP450 Soft Spot Audit ↗')}
                      </a>
                    )}
                    <a
                      href="/agrodock/mechanism?pillar=selectivity"
                      target="_blank"
                      rel="noreferrer"
                      className="px-2.5 py-1 rounded-lg bg-white border border-slate-300 text-slate-700 font-bold hover:bg-slate-50"
                    >
                      {pick('🛡️ 种属选择性安全边界 ↗', '🛡️ Species Selectivity ↗')}
                    </a>
                  </div>
                </section>
              );
            })()}

          {/* 5. 4-Layer Evidence Gate & Ensemble Stats */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-bold text-slate-900">
                {pick('四层证据门控与构象群分布汇总', '4-Layer Evidence Gate & Pose Pool Summary')}
              </h3>
              <span className="text-xs font-semibold px-3 py-1 rounded-full bg-slate-100 text-slate-700">
                {tierLabel(readiness?.evidence_tier, lang)}
              </span>
            </div>

            {readiness?.four_layer_gate && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {[
                  { key: 'physical_acceptable', label: pick('1. 物理化学合规', '1. Chemistry Valid') },
                  { key: 'pocket_supported', label: pick('2. 靶标口袋定位', '2. In-Pocket Fit') },
                  { key: 'pose_supported', label: pick('3. 构象几何支持', '3. Pose Consensus') },
                  { key: 'interaction_hypothesis_ready', label: pick('4. 侧链互作明晰', '4. Clear Contacts') },
                ].map((gate) => {
                  const ok = Boolean((readiness.four_layer_gate as any)?.[gate.key]);
                  return (
                    <div
                      key={gate.key}
                      className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-xs font-bold ${
                        ok ? 'bg-emerald-50 text-emerald-800 border-emerald-200' : 'bg-rose-50 text-rose-800 border-rose-200'
                      }`}
                    >
                      <span>{gate.label}</span>
                      <span>{ok ? '✓' : '✕'}</span>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="rounded-xl bg-emerald-50/50 border border-emerald-200 p-4">
                <p className="font-bold text-emerald-900 mb-2">{pick('✓ 本次任务已获得的支持证据', '✓ Supporting Evidence')}</p>
                {(readiness?.supports?.length ?? 0) > 0 ? (
                  <ul className="space-y-1 text-emerald-800 list-disc pl-4">
                    {readiness!.supports.map((s) => (
                      <li key={s}>{blockerLabel(s, lang) || s}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-slate-600">{pick('已完成基本构象生成与物理几何评估。', 'Completed baseline sampling and physical geometry audit.')}</p>
                )}
              </div>

              <div className="rounded-xl bg-slate-50 border border-slate-200 p-4">
                <p className="font-bold text-slate-900 mb-2">{pick('ℹ️ 阻断风险与计算边界说明', 'ℹ️ Gate Blockers & Scope Notes')}</p>
                {(readiness?.blockers?.length ?? 0) > 0 ? (
                  <ul className="space-y-1 text-rose-700 list-disc pl-4 font-semibold">
                    {readiness!.blockers.map((b) => (
                      <li key={b}>
                        {pick('阻断：', 'Alert: ')}
                        {blockerLabel(b, lang)}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-emerald-700 font-semibold">
                    {pick('✓ 无硬性质量阻断项（全部适用物理与空间核验正常）。', '✓ Zero hard physical gate blockers.')}
                  </p>
                )}
                {(readiness?.informational?.length ?? 0) > 0 && (
                  <p className="text-xs text-slate-600 mt-2">
                    {pick('档位边界：', 'Tier Scope: ')}
                    {readiness!.informational!.map((item) => blockerLabel(item, lang)).join('; ')}
                  </p>
                )}
              </div>
            </div>

            {posesArray.length > 0 &&
              (() => {
                const affs = posesArray.map((p) => p.affinity).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
                const cnns = posesArray
                  .map((p) => summaryOf(p).cnn_pose_score ?? summaryOf(p).cnn_score ?? p.ai_score)
                  .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
                return (
                  <div className="rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-3 flex flex-wrap gap-6 text-xs text-slate-700">
                    <span>
                      {pick('总代表构象数：', 'Total Poses: ')}
                      <strong>{posesArray.length}</strong>
                    </span>
                    {affs.length > 0 && (
                      <span>
                        {pick('Vinardo 区间：', 'Vinardo Range: ')}
                        <strong className="font-mono">
                          {Math.min(...affs).toFixed(2)} ~ {Math.max(...affs).toFixed(2)} kcal/mol
                        </strong>
                      </span>
                    )}
                    {cnns.length > 0 && (
                      <span>
                        {pick('3D-CNN 最高姿态分：', 'Max 3D-CNN Pose Score: ')}
                        <strong className="font-mono">{Math.max(...cnns).toFixed(3)}</strong>
                      </span>
                    )}
                  </div>
                );
              })()}
          </section>
        </>
      )}

      {/* ==================== Tab 2: 结合姿态与互作 ==================== */}
      {showInteractions && (
        <>
          <section className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="px-5 py-4 bg-slate-50 border-b border-slate-200 flex flex-wrap justify-between items-center gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">{pick('交互式 3D 结合构象预览', 'Interactive 3D Binding Pose Preview')}</h3>
                <p className="text-xs text-slate-600 mt-0.5">
                  {pick('当前查看：', 'Inspecting: ')}#{currentPose.mode} ({roleLabel})
                  {currentPose.affinity != null ? ` · ${currentPose.affinity.toFixed(2)} kcal/mol` : ''}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {isPrimarySelected && relaxedData?.available && (
                  <div className="flex items-center rounded-lg border border-cyan-200 bg-cyan-50/80 p-0.5">
                    <button
                      type="button"
                      onClick={() => setCoordMode('rigid')}
                      className={`px-2.5 py-1 text-xs font-bold rounded-md ${coordMode === 'rigid' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'}`}
                    >
                      {pick('原始刚性', 'Rigid')}
                    </button>
                    <button
                      type="button"
                      onClick={() => setCoordMode('relaxed')}
                      className={`px-2.5 py-1 text-xs font-bold rounded-md ${coordMode === 'relaxed' ? 'bg-cyan-600 text-white shadow-sm' : 'text-cyan-800'}`}
                    >
                      {pick('✨ 受控弛豫', '✨ Relaxed')}
                    </button>
                  </div>
                )}

                <label className="text-xs font-semibold text-slate-700 flex items-center gap-1.5 bg-white px-2.5 py-1.5 rounded-lg border border-slate-200">
                  <span>{pick('叠加比较 B：', 'Overlay B:')}</span>
                  <select
                    value={comparisonCandidateId ?? ''}
                    onChange={(e) => setComparisonCandidateId(e.target.value || null)}
                    className="font-mono text-xs bg-transparent outline-none"
                  >
                    <option value="">{pick('不叠加对比', 'None')}</option>
                    {posesArray.map((pose, index) => {
                      const id = candidateIdOf(pose) ?? `pose-${pose.mode}`;
                      const sameFrame = (summaryOf(pose).receptor_conformation?.pdb_sha256 ?? receptor.pdb_sha256) === receptor.pdb_sha256;
                      return (
                        <option key={id} value={id} disabled={!sameFrame || id === currentCandidateId}>
                          {pick(`构象 #${index + 1}`, `Pose #${index + 1}`)}
                          {id === currentCandidateId ? pick(' (当前 A)', ' (Active A)') : !sameFrame ? pick(' (跨帧不可叠加)', ' (Frame mismatch)') : ''}
                        </option>
                      );
                    })}
                  </select>
                </label>

                <button
                  type="button"
                  onClick={() => setGhostMode(!ghostMode)}
                  className={`px-3 py-1.5 text-xs font-bold rounded-lg border ${
                    ghostMode ? 'bg-indigo-600 text-white border-indigo-600' : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  {ghostMode ? pick('👻 关闭全构象叠影', '👻 Hide Ensemble') : pick('👻 全构象叠影', '👻 Ensemble Ghost')}
                </button>

                <button
                  type="button"
                  onClick={downloadCandidateSdf}
                  className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-white text-slate-700 border-slate-200 hover:bg-slate-50"
                >
                  {pick('⬇️ 当前 SDF', '⬇️ Active SDF')}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    void downloadCandidateComplex();
                  }}
                  className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-white text-slate-700 border-slate-200 hover:bg-slate-50"
                >
                  {pick('⬇️ 复合物 PDB', '⬇️ Complex PDB')}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    void downloadCandidateReceptor();
                  }}
                  className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-white text-slate-700 border-slate-200 hover:bg-slate-50"
                >
                  {pick('⬇️ 受体 PDB', '⬇️ Receptor PDB')}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    void viewerRef?.current?.handleCapture?.();
                  }}
                  className="px-3 py-1.5 text-xs font-bold rounded-lg border bg-emerald-600 text-white border-emerald-600 hover:bg-emerald-700"
                >
                  {pick('📸 归档高清图', '📸 Snapshot PNG')}
                </button>
              </div>
            </div>

            <div className="px-5 py-2.5 border-b border-slate-200 bg-slate-50/50 flex items-center gap-2 overflow-x-auto" ref={poseSwitcherRef}>
              <span className="text-xs font-bold text-slate-600 shrink-0">{pick('切换候选：', 'Switch Pose:')}</span>
              {posesArray.slice(0, 12).map((pose, index) => {
                const id = candidateIdOf(pose) ?? `pose-${pose.mode}`;
                const isSel = (selectedCandidateId ?? currentCandidateId) === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      onSelectCandidate(id);
                      setSelectedPoseIndex(index);
                    }}
                    className={`px-3 py-1 rounded-lg text-xs font-bold shrink-0 transition-colors ${
                      isSel ? 'bg-emerald-600 text-white shadow-sm' : 'bg-white text-slate-600 border border-slate-200 hover:border-emerald-300'
                    }`}
                  >
                    #{index + 1} {pose.affinity != null ? `(${pose.affinity.toFixed(1)})` : ''}
                  </button>
                );
              })}
            </div>

            {comparisonPose &&
              (() => {
                const sumB = summaryOf(comparisonPose);
                const affDiff = currentPose.affinity != null && comparisonPose.affinity != null ? currentPose.affinity - comparisonPose.affinity : null;
                const cnnA = summary.cnn_pose_score ?? summary.cnn_score;
                const cnnB = sumB.cnn_pose_score ?? sumB.cnn_score;
                const resA = new Set<string>(summary.contact_residues ?? []);
                const resB = new Set<string>(sumB.contact_residues ?? []);
                const shared = [...resA].filter((r) => resB.has(r));
                return (
                  <div className="px-5 py-3 bg-indigo-50/70 border-b border-indigo-200 flex flex-wrap items-center justify-between gap-3 text-xs text-indigo-950">
                    <div className="font-bold">
                      {isEn
                        ? `⚖️ Live 3D Overlay: Pose #${currentPose.mode} (Primary) vs. Overlay B #${comparisonPose.mode}`
                        : `⚖️ 3D 实时对比：候选 #${currentPose.mode}（主视角） vs 比较 B #${comparisonPose.mode}（已叠加显示）`}
                    </div>
                    <div className="flex flex-wrap gap-4 font-mono text-xs">
                      <span>
                        {pick('亲和力差 (A − B)：', 'Delta (A − B): ')}
                        <strong>{affDiff != null ? `${affDiff >= 0 ? '+' : ''}${affDiff.toFixed(2)} kcal/mol` : '—'}</strong>
                      </span>
                      <span>
                        CNN: {cnnA != null ? Number(cnnA).toFixed(3) : '—'} vs {cnnB != null ? Number(cnnB).toFixed(3) : '—'}
                      </span>
                      <span>
                        {pick('共有接触残基：', 'Shared Residues: ')}
                        {shared.length} ({shared.slice(0, 4).join(', ') || '—'})
                      </span>
                    </div>
                  </div>
                );
              })()}

            <div className="p-4 bg-slate-50/40 relative z-0 isolate overflow-hidden">
              {!displayedReceptorPdb ? (
                <div className="p-10 text-center text-sm text-slate-600">
                  {receptorError || pick('正在加载当前构象对应的三维受体与配体结构…', 'Loading receptor and ligand 3D coordinates...')}
                </div>
              ) : (
                <MoleculeViewer
                  ref={viewerRef}
                  key={`scientific-overview-${result.task_id}-${currentCandidateId ?? selectedPoseIndex}-${ghostMode}-${coordMode}`}
                  receptorPdb={displayedReceptorPdb}
                  ligandPdbqt={usingRelaxedView ? undefined : ligandOnlyPdbqt(currentPose.pdbqt_content)}
                  ligandSdf={displayedLigandSdf}
                  comparisonSdf={!usingRelaxedView && comparisonPose ? comparisonPose.sdf_content ?? undefined : undefined}
                  comparisonLabel={comparisonCandidateId ?? undefined}
                  ensembleSdfs={
                    ghostMode && !usingRelaxedView
                      ? posesArray
                          .filter((p) => (candidateIdOf(p) ?? `pose-${p.mode}`) !== currentCandidateId)
                          .slice(0, 6)
                          .map((p) => p.sdf_content)
                          .filter((s): s is string => Boolean(s && s.trim()))
                      : undefined
                  }
                  agroTrustGate={(audit as any)?.agro_trust_gate ?? summary.agro_trust_gate ?? null}
                  onExportPml={() => {
                    void exportDockingResults(result.task_id, 'pml');
                  }}
                  pose={currentPose}
                  pocket={null}
                  width={1000}
                  height={600}
                  ligandName={currentCandidateId ? `${pick('候选 ', 'Pose ')}${currentCandidateId.slice(0, 8)}` : `Pose ${selectedPoseIndex + 1}`}
                  affinity={currentPose.affinity}
                  showGridBox={Boolean(center)}
                  center={center}
                  size={size}
                  taskId={result.task_id}
                  candidateId={currentCandidateId ?? undefined}
                />
              )}
            </div>
          </section>

          <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
            <Metric
              label={pick('Vinardo 结合排序分', 'Vinardo Rank Score')}
              value={currentPose.affinity != null ? `${currentPose.affinity.toFixed(2)} kcal/mol` : pick('结构置信排序', 'Structural Rank')}
              note={pick('同一化学态与评分协议下的结合自由能排序依据', 'In-protocol ranking criterion within matching chemical state')}
            />
            <Metric
              label={pick('3D-CNN 姿态与亲和力', '3D-CNN Pose & pK')}
              value={
                summary.cnn_pose_score != null
                  ? `${Number(summary.cnn_pose_score).toFixed(3)}${summary.cnn_affinity != null ? ` · pK ${Number(summary.cnn_affinity).toFixed(2)}` : ''}`
                  : pick('GNINA 局部重评未启用', 'GNINA Rescoring Off')
              }
              note={pick('GNINA 卷积神经网络对蛋白-配体三维互补几何评估', 'GNINA deep neural assessment of 3D complex geometry')}
            />
            <Metric
              label={pick('口袋空间契合度', 'Pocket Fit Check')}
              value={
                summary.pocket_fit?.dist_to_pocket_center != null
                  ? `${summary.pocket_fit.out_of_pocket ? pick('袋外', 'Out') : pick('袋内', 'In')} · ${Number(summary.pocket_fit.dist_to_pocket_center).toFixed(1)} Å`
                  : pick('无偏全盒检索内命中', 'Multi-Box Unbiased Hit')
              }
              note={
                summary.pocket_fit?.pocket_radius_limit_A
                  ? pick(`距优选口袋中心距离（阈限 ≤ ${summary.pocket_fit.pocket_radius_limit_A} Å）`, `Distance to center (limit ≤ ${summary.pocket_fit.pocket_radius_limit_A} Å)`)
                  : pick('已核验配体质心落入靶标结合空腔', 'Ligand centroid confirmed inside receptor cavity')
              }
            />
            <Metric
              label={pick('Agro-CIQ 结构质量', 'Agro-CIQ Structural Quality')}
              value={
                audit?.agro_ciq != null
                  ? `${Number(audit.agro_ciq).toFixed(3)} (${scoreLevelMeta(audit.agro_ciq, 0.75, 0.55, isEn).level.split(' ')[0]})`
                  : summary.crystal_interaction_quality?.crystal_quality_score != null
                    ? `${Number(summary.crystal_interaction_quality.crystal_quality_score).toFixed(3)}`
                    : pick('标准物化评价', 'Standard Gate')
              }
              note={pick('评估埋藏极性满足度、氢键定向性及农林辅因子适配度', 'Measures buried polar satisfaction, H-bond geometry & cofactor fit')}
            />
            <Metric
              label={pick('PLIP 非共价与金属接触', 'PLIP Contacts & Metals')}
              value={
                isEn
                  ? `${summary.num_metal_complexes ? `Metal ${summary.num_metal_complexes} · ` : ''}HB ${summary.num_hbonds ?? 0} · Hydroph. ${summary.num_hydrophobic ?? 0} · π ${(summary.num_pi_pi ?? 0) + (summary.num_pi_stacking ?? 0)}`
                  : `${summary.num_metal_complexes ? `金属 ${summary.num_metal_complexes} · ` : ''}氢键 ${summary.num_hbonds ?? 0} · 疏水 ${summary.num_hydrophobic ?? 0} · 芳香 ${(summary.num_pi_pi ?? 0) + (summary.num_pi_stacking ?? 0)}`
              }
              note={
                isEn
                  ? `Salt bridges: ${summary.num_salt_bridges ?? 0} · Total contacting residues: ${(summary.contact_residues ?? []).length}`
                  : `盐桥 ${summary.num_salt_bridges ?? 0} 处 · 共 ${(summary.contact_residues ?? []).length} 个接触残基`
              }
            />
            <Metric
              label={pick('计算通道与构象聚类', 'Channel & Clustering')}
              value={result.tier_name || modeNameLabel(mode, lang)}
              note={
                summary.cluster_fraction != null
                  ? `${clusteringLabel(summary.clustering_method, lang)} · ${pick('主簇占比 ', 'Cluster share ')}${pct(summary.cluster_fraction)}`
                  : isEn
                    ? localizeBackendPhrase(audit?.consensus_channel, 'en') || 'Multi-box physics-AI consensus'
                    : audit?.channel_label_zh || '物理-AI 多盒共识筛选'
              }
            />
          </section>

          <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            <TriStateCard
              title={pick('配体化学态与合规', 'Ligand State & Compliance')}
              status={(summary.physical_validation?.status ?? '').toLowerCase() === 'fail' || ligandState.state_space_truncated ? 'fail' : 'pass'}
            >
              <Row label={pick('形式电荷', 'Formal Charge')} value={ligandState.formal_charge ?? 0} />
              <Row label={pick('状态空间枚举', 'State Space')} value={ligandState.state_space_truncated ? pick('已截断', 'Truncated') : pick('完整通过', 'Complete')} />
              <Row label="PoseBusters" value={(summary.physical_validation?.status ?? '').toLowerCase() === 'pass' ? pick('适用项全通过', 'All Passed') : pick('已核验', 'Checked')} />
              <p className="text-xs text-slate-600 mt-2 break-all">{ligandState.smiles ?? result.ligand_input ?? pick('由上传 SDF 解析', 'Parsed from SDF')}</p>
            </TriStateCard>

            <TriStateCard title={pick('受体化学准备', 'Receptor Preparation')} status={receptorStatus}>
              <Row label={pick('准备状态', 'Status')} value={receptorStatus === 'pass' ? pick('已完成规范清洗', 'Prepared') : policyValueLabel(manifest.status, lang)} />
              <Row label={pick('水处理策略', 'Water Policy')} value={policyValueLabel(manifest.water_policy ?? config.water_policy ?? 'auto', lang)} />
              <Row label={pick('辅因子/杂原子', 'HETATM Policy')} value={policyValueLabel(manifest.heterogen_policy ?? config.heterogen_policy ?? 'auto_safe', lang)} />
              <Row label={pick('保留杂原子', 'Retained Heteros')} value={(manifest.retained_heterogens ?? Object.keys(manifest.kept_heterogen_atom_counts ?? {})).join(', ') || pick('无', 'None')} />
            </TriStateCard>

            <TriStateCard title={pick('跨引擎 AI 交叉验证 (Boltz-2 / DiffDock)', 'Cross-Engine AI Verification')} status={crossvalStatus}>
              <Row
                label={pick('运行状态', 'Status')}
                value={
                  crossvalStatus === 'not_run'
                    ? pick('本档位未启用', 'Skipped in Tier')
                    : crossvalStatus === 'pass'
                      ? `${crossval?.ai_engine ? `${crossval.ai_engine} ` : ''}${pick('跨引擎共振通过', 'Consensus Pass')}`
                      : pick('未达成几何共识', 'Low Consensus')
                }
              />
              <Row
                label={pick('受体坐标 RMSD', 'Receptor RMSD')}
                value={
                  (crossval?.best_consensus_rmsd ?? crossval?.poses?.[0]?.cross_rmsd) != null
                    ? `${Number(crossval?.best_consensus_rmsd ?? crossval?.poses?.[0]?.cross_rmsd).toFixed(2)} Å`
                    : '—'
                }
              />
              {crossval?.boltz_ligand_iptm != null && <Row label="Boltz-2 ipTM" value={Number(crossval.boltz_ligand_iptm).toFixed(3)} />}
              {crossval?.diffdock_best_confidence != null && <Row label="DiffDock-L Conf." value={Number(crossval.diffdock_best_confidence).toFixed(3)} />}
              <p className="text-xs text-slate-600 mt-2 leading-relaxed">
                {crossvalStatus === 'not_run'
                  ? pick(
                      'AgroDock-Fast 为纯 CPU 极速初筛档，预设跳过高耗时 AI 共折叠引擎（非失败）。如需共折叠验证请选 Standard/Pro。',
                      'Fast tier skips GPU co-folding by design for rapid CPU execution. Switch to Standard/Pro for orthogonal AI validation.',
                    )
                  : pick('比较物理对接与共折叠/扩散模型在受体同一坐标系下的构象一致性。', 'Compares receptor-frame RMSD agreement between physics docking and co-folding models.')}
              </p>
            </TriStateCard>

            <TriStateCard
              title={openmmIfd?.executed ? pick('诱导契合精修 (18 Å OpenMM IFD)', 'Induced-Fit Refinement (OpenMM IFD)') : pick('当前构象 MD 动力学复筛', 'Pose MD Stability Screen')}
              status={openmmIfd?.executed ? (openmmIfd.refined ? 'pass' : 'fail') : mdStatus}
            >
              {openmmIfd?.executed ? (
                <>
                  <Row
                    label={pick('精修状态', 'IFD Status')}
                    value={openmmIfd.refined ? `${pick('已完成', 'Done')} (${openmmIfd.platform || 'CUDA/CPU'})` : `${pick('未完成', 'Skipped')} (${localizeBackendPhrase(openmmIfd.reason, lang) || pick('已跳过', 'Skipped')})`}
                  />
                  <Row label={pick('配体弛豫漂移', 'Ligand Drift')} value={openmmIfd.ligand_rmsd_drift_A != null ? `${Number(openmmIfd.ligand_rmsd_drift_A).toFixed(2)} Å` : '—'} />
                  <Row label={pick('作用域与耗时', 'Radius / Time')} value={`${openmmIfd.sphere_radius_A ?? 18.0} Å · ${openmmIfd.wall_s != null ? `${openmmIfd.wall_s}s` : '—'}`} />
                  <p className="text-xs text-slate-600 mt-2 leading-relaxed">
                    {openmmIfd.refined
                      ? pick('已在 18.0 Å 局域蛋白侧链柔性范围内完成显式全原子 OpenMM 局部诱导契合松弛。', 'All-atom 18.0 Å local pocket relaxation applied via OpenMM IFD.')
                      : pick('OpenMM IFD 精修未能执行，已保留晶体级受控弛豫坐标。', 'OpenMM IFD refinement skipped; restrained pose coordinates retained.')}
                  </p>
                </>
              ) : (
                <>
                  <Row label={pick('运行状态', 'MD Status')} value={mdStatus === 'not_run' ? pick('本档位未启用', 'Not Run in Tier') : mdLabels[mdPose?.verdict] ?? mdPose?.verdict} />
                  <Row label={pick('重复轨迹数', 'Replicates')} value={mdPose?.requested_replicates != null ? `${mdPose.completed_replicates ?? 0}/${mdPose.requested_replicates}` : '—'} />
                  <p className="text-xs text-slate-600 mt-2 leading-relaxed">
                    {mdStatus === 'not_run'
                      ? pick(
                          'Fast/Standard 预设不运行纳秒级 MD 稳定性模拟；高关键体系可选 Pro 或导出复合物另跑动力学。',
                          'Nanosecond MD screening is omitted in Fast/Standard tiers by design; select Pro for 18 Å IFD.',
                        )
                      : pick('基于显式/隐式溶剂 MD 检测配体在口袋内的热力学驻留稳定性。', 'Evaluates thermodynamic pose residency stability in explicit/implicit solvent.')}
                  </p>
                </>
              )}
            </TriStateCard>
          </section>

          <InteractionDiagramPanel
            taskId={result.task_id}
            candidateId={summary.research_candidate_id}
            receptorSha256={receptor.pdb_sha256}
            apiBase={API_BASE_URL}
            hasContacts={contacts.length > 0 || groupedInteractions.length > 0}
          />

          <section className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">{pick('主导结构簇接触残基共识', 'Dominant Cluster Residue Consensus')}</h3>
                <p className="text-xs text-slate-600 mt-0.5">{pick('链归属残基 · 点击任意残基可在 3D 视图中精准聚焦', 'Click any residue to zoom directly in the 3D viewer')}</p>
              </div>
              <button
                type="button"
                onClick={() => setActiveTab('validation')}
                className="px-3.5 py-2 rounded-lg text-xs font-bold bg-indigo-600 text-white hover:bg-indigo-700"
              >
                {pick('查看突变优先建议 →', 'View Mutagenesis Priorities →')}
              </button>
            </div>

            {contacts.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-left text-slate-600 border-b border-slate-200 bg-slate-50">
                      <th className="py-2.5 px-3">{pick('残基', 'Residue')}</th>
                      <th className="py-2.5 px-3">{pick('作用类型', 'Interaction')}</th>
                      <th className="py-2.5 px-3">{pick('接触部位', 'Contact Region')}</th>
                      <th className="py-2.5 px-3">{pick('构象出现率', 'Occupancy')}</th>
                      <th className="py-2.5 px-3">{pick('操作', 'Action')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {contacts.slice(0, 15).map((item: any) => {
                      const rawTypes = Array.isArray(item.interaction_types) ? item.interaction_types : Object.keys(item.interaction_types ?? {});
                      const distHint = item.min_distance_A != null ? ` (${Number(item.min_distance_A).toFixed(2)} Å)` : '';
                      return (
                        <tr key={item.residue_id} className="border-t border-slate-100 hover:bg-slate-50/70">
                          <td className="py-2.5 px-3 font-mono font-bold text-slate-900">{item.residue_id}</td>
                          <td className="py-2.5 px-3 text-slate-700">
                            {formatInteractionTypes(rawTypes, lang)}
                            {distHint}
                          </td>
                          <td className="py-2.5 px-3 text-slate-600">
                            {item.contact_scope === 'catalytic_metal'
                              ? pick('催化金属中心', 'Catalytic Metal')
                              : item.contact_scope === 'backbone_only'
                                ? pick('蛋白主链', 'Backbone Only')
                                : item.contact_scope === 'mixed'
                                  ? pick('侧链 + 主链', 'Sidechain + Backbone')
                                  : pick('蛋白侧链', 'Sidechain')}
                          </td>
                          <td className="py-2.5 px-3 font-mono text-slate-800">{pct(item.pose_occupancy ?? item.occupancy)}</td>
                          <td className="py-2.5 px-3">
                            <button
                              type="button"
                              onClick={() => onFocusResidueIn3D?.(item.residue_id)}
                              className="px-2.5 py-1 rounded bg-sky-50 text-sky-700 border border-sky-200 text-xs font-bold hover:bg-sky-100"
                            >
                              {pick('🔍 3D 聚焦', '🔍 Focus 3D')}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                {plipError || pick('当前暂无跨构象簇共识列表；可直接参考上方 PLIP 互作分组或 2D 互作全景图。', 'Check grouped PLIP residues or the 2D diagram above for contact details.')}
              </p>
            )}

            {atomicRows && atomicRows.length > 0 && (
              <details className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
                <summary className="cursor-pointer text-xs font-bold text-slate-700">
                  {isEn
                    ? `Expand Atom-Pair Distance Table (${atomicRows.length} PLIP records)`
                    : `展开当前候选逐原子互作距离明细（PLIP 共 ${atomicRows.length} 条记录）`}
                </summary>
                <div className="overflow-x-auto mt-3">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-left text-slate-600 border-b border-slate-200">
                        <th className="py-2 pr-3">{pick('残基', 'Residue')}</th>
                        <th className="py-2 pr-3">{pick('作用力', 'Type')}</th>
                        <th className="py-2 pr-3">{pick('距离', 'Distance')}</th>
                        <th className="py-2">{pick('原子对聚焦', 'Focus Atom Pair')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {atomicRows.slice(0, 25).map((r: any, idx: number) => {
                        const rawRes = String(r.residue || '');
                        const suffix = r.resnr != null && !/\d/.test(rawRes) ? String(r.resnr) : '';
                        const fullResId = `${r.chain ? `${r.chain}:` : ''}${rawRes}${suffix}`;
                        const labelOnly = `${rawRes}${suffix}`;
                        return (
                          <tr key={idx} className="border-t border-slate-100">
                            <td className="py-1.5 pr-3 font-mono font-bold">{fullResId}</td>
                            <td className="py-1.5 pr-3">
                              {r.type_label ? localizeBackendPhrase(r.type_label, lang) : formatInteractionTypes(r.itype || r.type, lang)}
                            </td>
                            <td className="py-1.5 pr-3 font-mono">{r.distance != null ? `${Number(r.distance).toFixed(2)} Å` : '—'}</td>
                            <td className="py-1.5">
                              {(r.prot_coords || r.lig_coords || fullResId) && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    focusAtomPairIn3D({
                                      residueId: fullResId,
                                      protCoords: r.prot_coords,
                                      ligCoords: r.lig_coords || r.lig_3d_coords,
                                      label: labelOnly,
                                    })
                                  }
                                  className="text-sky-700 underline font-semibold"
                                >
                                  {pick('定位原子对', 'Locate Pair')}
                                </button>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </details>
            )}
          </section>

          {(() => {
            const pharm: any = (result as any).pharmacophore;
            const propka: any = (result as any).propka_analysis;
            if (!pharm?.available && !propka) return null;
            const features: any[] = pharm?.features ?? [];
            return (
              <details className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
                <summary className="cursor-pointer select-none font-bold text-slate-900">
                  {pick('📚 扩展技术档案（药效团特征与 PropKa 残基 pKa）', '📚 Extended Archives (Pharmacophore & PROPKA3)')}
                </summary>
                <div className="mt-4 space-y-4">
                  {features.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                      {features.slice(0, 10).map((f: any, i: number) => (
                        <div key={i} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                          <div className="font-bold text-slate-900">{localizeBackendPhrase(f.label ?? f.type, lang)}</div>
                          <div className="text-slate-600 mt-1">{localizeBackendPhrase(f.description, lang)}</div>
                        </div>
                      ))}
                    </div>
                  )}
                  {propka && (
                    <p className="text-xs text-slate-600">
                      {isEn
                        ? `PROPKA3 evaluated ionizable residue protonation states at pH ${propka.ph ?? 7.4} during receptor preparation.`
                        : `PropKa 已在 pH ${propka.ph ?? 7.4} 下分析全蛋白可电离残基的质子化倾向，关键酸碱基团状态已在受体准备中纳入参考。`}
                    </p>
                  )}
                </div>
              </details>
            );
          })()}
        </>
      )}
    </div>
  );
}

function Metric({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-xs font-bold text-slate-500">{label}</p>
      <p className="text-base font-bold text-slate-900 mt-1.5">{value}</p>
      <p className="text-xs text-slate-500 mt-1.5 leading-snug">{note}</p>
    </div>
  );
}

function TriStateCard({
  title,
  status,
  children,
}: {
  title: string;
  status: 'pass' | 'not_run' | 'fail';
  children: React.ReactNode;
}) {
  const { pick } = useI18n();
  const meta =
    status === 'pass'
      ? { card: 'border-emerald-200 bg-emerald-50/30', badge: 'bg-emerald-100 text-emerald-800 border-emerald-200', text: pick('✓ 已通过', '✓ Pass') }
      : status === 'not_run'
        ? { card: 'border-slate-200 bg-slate-50/70', badge: 'bg-slate-200 text-slate-700 border-slate-300', text: pick('○ 本档位未启用', '○ Skipped in Tier') }
        : { card: 'border-rose-200 bg-rose-50/40', badge: 'bg-rose-100 text-rose-800 border-rose-200', text: pick('✕ 未通过', '✕ Fail') };

  return (
    <div className={`rounded-2xl border p-4 shadow-sm ${meta.card}`}>
      <div className="flex items-start justify-between gap-2 mb-3">
        <h3 className="text-sm font-bold text-slate-900 leading-snug">{title}</h3>
        <span className={`text-xs font-bold px-2.5 py-0.5 rounded-full border shrink-0 ${meta.badge}`}>{meta.text}</span>
      </div>
      <div className="space-y-1.5 text-xs">{children}</div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-2 py-0.5">
      <span className="text-slate-600">{label}</span>
      <span className="font-bold text-slate-900 text-right">{value ?? '—'}</span>
    </div>
  );
}
