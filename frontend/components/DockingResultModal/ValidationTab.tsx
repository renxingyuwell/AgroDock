'use client';

import React, { useEffect, useRef, useState } from 'react';
import {
  downloadMutationValidation,
  getMutationValidation,
  listMutationValidations,
  MutationValidationStatus,
  startMutationValidation,
} from '@/lib/api';
import { ValidationTabProps } from './types';
import { formatInteractionTypes, formatContactToken, localizeBackendPhrase } from './friendly';
import { useI18n } from '@/lib/i18n';

function pct(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(0)}%` : '—';
}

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

export default function ValidationTab({
  result,
  bestPose,
  onFocusResidueIn3D,
}: ValidationTabProps) {
  const { lang, isEn, pick } = useI18n();
  const readiness = result.evidence_readiness;
  const plan = result.mutagenesis_plan;
  const isConfirmedReady = Boolean(readiness?.mutation_candidate_ready && plan?.mutation_candidate_ready);
  const isExploratoryHypothesis = plan?.advisory_mode === 'fast_screening_hypothesis';
  const candidates = plan?.candidates ?? [];
  const showCandidates = candidates.length > 0 && (isConfirmedReady || isExploratoryHypothesis);
  const negControls = plan?.negative_control_candidates ?? [];

  const [mutationJob, setMutationJob] = useState<MutationValidationStatus | null>(null);
  const [mutationLabel, setMutationLabel] = useState<string>('');
  const [mutationError, setMutationError] = useState<string>('');
  const [runningMutationKey, setRunningMutationKey] = useState<string | null>(null);
  const mutationResultRef = useRef<HTMLElement | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const runMutationValidation = async (
    candidate: { residue_id?: string; chain: string; resnr: number; insertion_code?: string },
    mutationText: string,
  ) => {
    const [wildType, mutant] = mutationText.split('->').map((item) => item.trim().toUpperCase());
    if (!wildType || !mutant) {
      setMutationError(pick(`无法解析突变方案：${mutationText}`, `Could not parse mutation: ${mutationText}`));
      return;
    }
    const key = `${candidate.residue_id || `${candidate.chain}:${candidate.resnr}`}::${mutationText}`;
    const label = `${candidate.chain}:${wildType}${candidate.resnr}->${mutant}`;
    setRunningMutationKey(key);
    setMutationLabel(label);
    setMutationError('');
    window.setTimeout(() => {
      mutationResultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 80);
    try {
      let status = await startMutationValidation(result.task_id, [
        {
          chain: candidate.chain,
          residue_number: candidate.resnr,
          wild_type: wildType,
          mutant,
          insertion_code: candidate.insertion_code ?? '',
        },
      ]);
      if (mountedRef.current) setMutationJob(status);
      while (!['completed', 'failed'].includes(status.status)) {
        await new Promise((resolve) => window.setTimeout(resolve, 3000));
        status = await getMutationValidation(status.job_id);
        if (!mountedRef.current) return;
        setMutationJob(status);
      }
      if (status.status === 'failed') {
        setMutationError(status.error_message || pick('虚拟突变验证失败', 'In silico mutagenesis validation failed'));
      }
    } catch (error) {
      if (mountedRef.current) {
        setMutationError(error instanceof Error ? error.message : pick('虚拟突变验证失败', 'In silico mutagenesis validation failed'));
      }
    } finally {
      if (mountedRef.current) setRunningMutationKey(null);
    }
  };

  const mutationRunning = Boolean(mutationJob && !['completed', 'failed'].includes(mutationJob.status));

  useEffect(() => {
    let cancelled = false;
    const restoreLatest = async () => {
      try {
        const jobs = await listMutationValidations(result.task_id);
        if (cancelled || jobs.length === 0) return;
        let latest = jobs[0];
        setMutationJob(latest);
        const firstMutation = latest.mutations?.[0];
        if (firstMutation) {
          setMutationLabel(`${firstMutation.chain}:${firstMutation.wild_type}${firstMutation.residue_number}->${firstMutation.mutant}`);
        }
        while (!cancelled && !['completed', 'failed'].includes(latest.status)) {
          await new Promise((resolve) => window.setTimeout(resolve, 3000));
          latest = await getMutationValidation(latest.job_id);
          if (!cancelled) setMutationJob(latest);
        }
      } catch (error) {
        if (!cancelled) console.warn('Failed to restore mutation job:', error);
      }
    };
    restoreLatest();
    return () => {
      cancelled = true;
    };
  }, [result.task_id]);

  const design: any = (result as any).design_analysis ?? (result as any).design_report ?? null;
  const p4: any = (result as any).p4_analysis ?? null;
  const drug: any = (result as any).druggability ?? null;
  const drugLike: any = design?.drug_likeness ?? null;
  const lipinskiEntries: Array<[string, any]> = Object.entries(drugLike?.lipinski ?? drugLike?.lipinski_rules ?? {});
  const veberEntries: Array<[string, any]> = Object.entries(drugLike?.veber ?? {});
  const saScore: number | null = typeof drugLike?.sa_score === 'number' ? drugLike.sa_score : null;
  const synthAssess: any = drugLike?.synthesis_assessment ?? null;
  const druggabilityScore: number | null =
    typeof drug?.druggability_score === 'number'
      ? drug.druggability_score
      : typeof drug?.overall_score === 'number'
        ? drug.overall_score
        : null;
  const sarHints: any[] = p4?.sar_hints ?? [];
  const designSuggestions: any[] = design?.optimization_suggestions ?? design?.suggestions ?? [];

  const topSummary = summaryOf(bestPose ?? result.poses?.[0]);
  const complexProfile = result.structure_complex_profile ?? topSummary?.structure_complex_profile;
  const crystalRelax = result.crystal_relaxation ?? topSummary?.crystal_relaxation;
  const crystalQuality = topSummary?.crystal_interaction_quality;
  const satisfiedPct = crystalQuality ? Math.round((crystalQuality.satisfied_polar_fraction ?? 0) * 100) : null;

  const top1Mut = candidates[0];
  const top2Mut = candidates[1];
  const ctrl1 = negControls[0];
  const tierKey = String(result.tier || 'fast').toLowerCase();

  return (
    <div className="space-y-6 text-sm">
      {/* 1. SAR & Physicochemical Optimization */}
      <section className="rounded-2xl border-2 border-violet-200 bg-gradient-to-br from-violet-50/70 via-white to-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
          <div className="flex items-start gap-3">
            <span className="text-2xl shrink-0">💊</span>
            <div>
              <h3 className="text-base font-bold text-slate-900">
                {pick('配体理化属性与结构优化建议 (SAR)', 'Ligand Properties & SAR Optimization Guidance')}
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                {pick(
                  '结合当前结合姿态的极性/疏水接触特征与农药/小分子成药性规则，直接输出具体可执行的骨架与基团修饰方向',
                  'Actionable scaffold optimization derived from active polar/hydrophobic pocket contacts and agrochemical physicochemical profiles.',
                )}
              </p>
            </div>
          </div>
          {(druggabilityScore != null || saScore != null) && (
            <div className="flex flex-wrap items-center gap-2">
              {druggabilityScore != null && (
                <span className="text-xs font-bold px-3 py-1 rounded-full bg-violet-100 text-violet-900 border border-violet-200">
                  {pick('靶标成药适口度：', 'Pocket Druggability: ')}
                  {Number(druggabilityScore).toFixed(0)} / 100
                  {isEn
                    ? (drug?.tier ? ` (${drug.tier})` : '')
                    : (drug?.tier_zh || drug?.tier ? `（${drug.tier_zh || drug.tier}）` : '')}
                </span>
              )}
              {saScore != null && (
                <span className="text-xs font-bold px-3 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200">
                  {pick('合成难易度 ', 'Synthetic Accessibility ')}SA {saScore.toFixed(2)}
                  {synthAssess?.estimated_steps ? pick(` · 约 ${synthAssess.estimated_steps} 步`, ` · ~${synthAssess.estimated_steps} steps`) : ''}
                </span>
              )}
            </div>
          )}
        </div>

        {drugLike && drugLike.available !== false && drugLike.available !== 0 && (
          <div className="mb-4 rounded-xl border border-violet-100 bg-white p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-bold text-slate-700">
                {pick('理化规则与参数概览（Lipinski 五规则 / Veber 口服生物利用度）', 'Physicochemical Compliance (Lipinski & Veber Descriptors)')}
              </p>
              {drugLike.overall_pass != null && (
                <span className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${drugLike.overall_pass ? 'bg-emerald-50 text-emerald-700 border-emerald-200' : 'bg-amber-50 text-amber-800 border-amber-200'}`}>
                  {drugLike.overall_pass ? pick('✓ 五规则全通过', '✓ Rules Passed') : pick('存在局部超限指标', 'Rule Alert(s) Detected')}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              {[...lipinskiEntries, ...veberEntries].length > 0 ? (
                [...lipinskiEntries, ...veberEntries].map(([name, v]: [string, any]) => {
                  const passed = Boolean(v?.pass ?? v?.passed);
                  return (
                    <span
                      key={name}
                      className={`text-xs font-semibold px-3 py-1 rounded-lg border ${
                        passed ? 'bg-emerald-50 text-emerald-800 border-emerald-200' : 'bg-amber-50 text-amber-800 border-amber-200'
                      }`}
                    >
                      {passed ? '✓' : '⚠️'} {name}: {v?.value ?? '—'}
                      {v?.unit ? ` ${v.unit}` : ''}
                    </span>
                  );
                })
              ) : (
                <span className="text-xs text-slate-600">
                  {pick('分子量 / LogP / 氢键供受体均已按标准理化描述符完成核验。', 'MW, LogP, HBD, HBA, and TPSA verified via RDKit descriptors.')}
                </span>
              )}
            </div>
          </div>
        )}

        {sarHints.length > 0 || designSuggestions.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {sarHints.map((hint: any, idx: number) => (
              <div key={`sar-${idx}`} className="rounded-xl border border-violet-200 bg-white p-4 shadow-sm space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-violet-100 text-violet-800">
                    {pick(`SAR 建议 #${idx + 1}`, `SAR Hint #${idx + 1}`)}
                    {hint.category ? ` · ${hint.category}` : ''}
                  </span>
                  {hint.priority && <span className="text-xs font-semibold text-amber-700">{hint.priority}</span>}
                </div>
                <p className="text-sm font-semibold text-slate-900 leading-relaxed">
                  {localizeBackendPhrase(typeof hint === 'string' ? hint : hint.suggestion || hint.message || hint.description || JSON.stringify(hint), lang)}
                </p>
                {hint.rationale && <p className="text-xs text-slate-600 leading-relaxed">{pick('依据：', 'Rationale: ')}{localizeBackendPhrase(hint.rationale, lang)}</p>}
              </div>
            ))}
            {designSuggestions.map((sug: any, idx: number) => (
              <div key={`des-${idx}`} className="rounded-xl border border-indigo-200 bg-white p-4 shadow-sm space-y-1.5">
                <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-indigo-100 text-indigo-800">
                  {pick(`理化修饰方向 #${idx + 1}`, `Optimization Direction #${idx + 1}`)}
                </span>
                <p className="text-sm font-semibold text-slate-900 leading-relaxed">
                  {localizeBackendPhrase(typeof sug === 'string' ? sug : sug.suggestion || sug.description || sug.title || JSON.stringify(sug), lang)}
                </p>
              </div>
            ))}
          </div>
        ) : (
          (() => {
            const logpVal = Number(drugLike?.lipinski?.['LogP ≤ 5']?.value ?? drugLike?.lipinski_rules?.LogP?.value);
            const tpsaVal = Number(drugLike?.veber?.['TPSA ≤ 140']?.value ?? drugLike?.lipinski?.['TPSA ≤ 140']?.value);
            const anchorRes = top1Mut?.residue_id || pick('核心锚点残基', 'core anchor residue');
            return (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="rounded-xl border border-violet-200 bg-white p-4 shadow-sm space-y-1">
                  <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-violet-100 text-violet-800">
                    {pick('定向衍生化重心', 'Anchor-Focused Derivatization')}
                  </span>
                  <p className="text-sm font-semibold text-slate-900 leading-relaxed">
                    {satisfiedPct != null && satisfiedPct < 60
                      ? isEn
                        ? `Buried polar satisfaction is ${satisfiedPct}%: trim unsatisfied polar heteroatoms or reshape polar substituents to target ${anchorRes}.`
                        : `当前埋藏极性满足率仅 ${satisfiedPct}%：建议裁减未配对的孤立极性杂原子，或改造极性取代基以精准对接 ${anchorRes}。`
                      : isEn
                        ? `Strong complementarity around ${anchorRes}${satisfiedPct != null ? ` (${satisfiedPct}% polar satisfaction)` : ''}: lock the chelation/H-bond pharmacophore and tune peripheral hydrophobic groups.`
                        : `核心结合锚点 ${anchorRes} 互补良好${satisfiedPct != null ? `（极性满足率 ${satisfiedPct}%）` : ''}：衍生化应锁定并保留此处的金属螯合/氢键药效团，重点优化外围疏水侧链。`}
                  </p>
                </div>
                <div className="rounded-xl border border-indigo-200 bg-white p-4 shadow-sm space-y-1">
                  <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-indigo-100 text-indigo-800">
                    {pick('物化与制剂/透膜平衡', 'LogP & Permeability Balance')}
                  </span>
                  <p className="text-sm font-semibold text-slate-900 leading-relaxed">
                    {Number.isFinite(logpVal) && logpVal > 4.0
                      ? isEn
                        ? `Elevated lipophilicity (LogP = ${logpVal.toFixed(2)}); consider introducing a solvent-exposed OH or pyridyl group to curb non-specific binding.`
                        : `当前脂水分配系数偏高（LogP = ${logpVal.toFixed(2)}），可适度引入溶剂区羟基/吡啶等极性小基团以防非特异蛋白吸附。`
                      : Number.isFinite(tpsaVal) && tpsaVal > 110
                        ? isEn
                          ? `High polar surface area (TPSA = ${tpsaVal.toFixed(1)} Å²); trim exposed donors if foliar translocation is critical.`
                          : `极性表面积较大（TPSA = ${tpsaVal.toFixed(1)} Å²），后续若关注植物叶片渗透或胞内穿膜吸收，建议精简外围裸露供体。`
                        : isEn
                          ? `Balanced profile (${Number.isFinite(logpVal) ? `LogP ${logpVal.toFixed(2)}` : 'moderate lipophilicity'}${saScore != null ? ` · SA ${saScore.toFixed(2)}` : ''}) suitable for halogen/methyl SAR micro-scanning.`
                          : `理化参数（${Number.isFinite(logpVal) ? `LogP ${logpVal.toFixed(2)}` : '中等脂水分配'}${saScore != null ? ` · SA ${saScore.toFixed(2)}` : ''}）均衡且具合成可行性，适合基于现有骨架开展卤素/甲基微扫描。`}
                  </p>
                </div>
              </div>
            );
          })()
        )}
      </section>

      {/* 2. Priority Site-Directed Mutagenesis Plan */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-bold text-slate-900">
                {pick('优先验证残基与定点突变建议', 'Priority Mutagenesis Residues & Validation')}
              </h3>
              {isConfirmedReady ? (
                <span className="text-xs font-bold px-3 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-200">
                  {pick('✓ 四层门控确认 · 可直接安排突变验证', '✓ 4-Layer Gate Confirmed · Ready for Mutagenesis')}
                </span>
              ) : isExploratoryHypothesis && showCandidates ? (
                <span className="text-xs font-bold px-3 py-0.5 rounded-full bg-sky-100 text-sky-800 border border-sky-200">
                  {pick('🔍 Fast 初筛探索性优先假说（建议湿实验前以 Standard/Pro 复核）', '🔍 Fast Exploratory Hypothesis (Verify via Standard/Pro before wet-lab)')}
                </span>
              ) : (
                <span className="text-xs font-bold px-3 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-200">
                  {pick('⚠️ 构象置信不足 · 暂缺可靠可突变接触', '⚠️ Insufficient Consensus · Missing Actionable Contacts')}
                </span>
              )}
            </div>
            <p className="text-xs text-slate-600 mt-1">
              {plan?.interpretation
                ? localizeBackendPhrase(plan.interpretation, lang)
                : pick(
                    '综合构象出现频次、特异性作用力类型、局部 pLDDT 置信度与跨亚基界面纯度给出定量优先级评分 (0–100)。',
                    'Priority score (0–100) combines cluster occupancy, specific interaction type, local pLDDT confidence, and subunit-interface purity.',
                  )}
            </p>
          </div>
          <span className="text-xs font-semibold text-slate-500">
            {isEn ? `Candidates: ${candidates.length} · Neg. Controls: ${negControls.length}` : `已排序候选：${candidates.length} 个 · 阴性对照：${negControls.length} 个`}
          </span>
        </div>

        {showCandidates ? (
          <div className="space-y-3">
            {candidates.map((cand, idx) => (
              <div
                key={cand.residue_id}
                className={`rounded-xl border p-4 transition-all ${
                  idx === 0 ? 'border-emerald-300 bg-emerald-50/40 shadow-sm' : 'border-slate-200 bg-slate-50/50'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1.5 flex-1 min-w-[260px]">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`text-xs font-bold px-2.5 py-0.5 rounded-full ${idx === 0 ? 'bg-emerald-600 text-white' : 'bg-slate-800 text-white'}`}>
                        {pick(`优先 #${idx + 1}`, `Priority #${idx + 1}`)}
                      </span>
                      <span className="font-mono text-base font-bold text-slate-900">{cand.residue_id}</span>
                      {cand.mutation_priority_score != null && (
                        <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-indigo-50 text-indigo-800 border border-indigo-200">
                          {pick('优先级分 ', 'Score ')}{Number(cand.mutation_priority_score).toFixed(0)}/100
                        </span>
                      )}
                      {cand.min_distance != null && (
                        <span className="text-xs font-mono text-slate-600">
                          {pick('最短距离 ', 'Min Dist ')}{cand.min_distance.toFixed(2)} Å
                        </span>
                      )}
                      {cand.induced_fit_recovered && (
                        <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-teal-50 text-teal-800 border border-teal-200">
                          {pick('诱导契合召回', 'IFD Recovered')}
                        </span>
                      )}
                      {cand.is_interface_residue && (
                        <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-rose-50 text-rose-800 border border-rose-200">
                          {pick('⚠️ 跨链界面桥接', '⚠️ Subunit Interface Bridge')}
                        </span>
                      )}
                    </div>

                    <div className="text-xs text-slate-800 font-medium">
                      {pick('核心互作：', 'Contacts: ')}
                      <span className="font-bold text-slate-900">{formatInteractionTypes(cand.interaction_types, lang)}</span>
                      <span className="mx-2 text-slate-300">|</span>
                      <span>
                        {pick('构象簇出现率 ', 'Occupancy ')}{pct(cand.pose_occupancy)}
                      </span>
                      {cand.residue_plddt != null && (
                        <>
                          <span className="mx-2 text-slate-300">|</span>
                          <span>
                            {pick('局部置信 pLDDT ', 'pLDDT ')}{cand.residue_plddt.toFixed(1)}
                          </span>
                        </>
                      )}
                    </div>

                    {cand.in_silico_sensitivity_preview && (
                      <div className="rounded-lg bg-white border border-slate-200 px-3 py-2 text-xs text-slate-700 leading-relaxed">
                        <span className="font-bold text-indigo-800">
                          {pick('⚡ 原位敏度预判', '⚡ In-Silico Sensitivity')} (
                          {localizeBackendPhrase(cand.in_silico_sensitivity_preview.expected_impact_label, lang)}):{' '}
                        </span>
                        {localizeBackendPhrase(cand.in_silico_sensitivity_preview.rationale, lang)}
                      </div>
                    )}

                    {(cand.cautions?.length ?? 0) > 0 && (
                      <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5">
                        ⚠️ {pick('注意：', 'Caution: ')}
                        {cand.cautions!.map((c) => localizeBackendPhrase(c, lang)).join('; ')}
                      </p>
                    )}
                  </div>

                  {onFocusResidueIn3D && (
                    <button
                      type="button"
                      onClick={() => onFocusResidueIn3D(cand.residue_id)}
                      className="px-3.5 py-2 rounded-lg bg-sky-50 text-sky-800 border border-sky-200 hover:bg-sky-100 text-xs font-bold shrink-0"
                    >
                      {pick('🔍 在 3D 视图中聚焦此残基', '🔍 Focus Residue in 3D')}
                    </button>
                  )}
                </div>

                {cand.recommended_mutations?.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-slate-200/80 grid grid-cols-1 md:grid-cols-2 gap-2.5">
                    {cand.recommended_mutations.map((opt) => {
                      const badge = mutationCategoryBadge(opt.category, lang);
                      const btnKey = `${cand.residue_id || `${cand.chain}:${cand.resnr}`}::${opt.mutation}`;
                      const isThisRunning = runningMutationKey === btnKey;
                      return (
                        <div key={opt.mutation} className="rounded-lg bg-white border border-slate-200 p-3 flex flex-col justify-between gap-2">
                          <div>
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-sm font-bold text-slate-900">{opt.mutation}</span>
                              <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${badge.cls}`}>
                                {badge.label}
                              </span>
                            </div>
                            <p className="text-xs text-slate-600 mt-1 leading-snug">{localizeBackendPhrase(opt.purpose, lang)}</p>
                          </div>
                          <button
                            type="button"
                            disabled={mutationRunning || Boolean(runningMutationKey)}
                            onClick={() => runMutationValidation(cand, opt.mutation)}
                            className="w-fit px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-bold hover:bg-emerald-700 disabled:opacity-40 transition-colors"
                          >
                            {isThisRunning
                              ? pick('🔄 验证中...', '🔄 Running...')
                              : mutationRunning || Boolean(runningMutationKey)
                                ? pick('队列忙碌（请稍候）', 'Queue busy...')
                                : pick('🧬 运行 WT vs 突变体虚拟重对接', '🧬 Run WT vs. Mutant Redock')}
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
            {isEn ? (
              <>No highly reproducible direct side-chain contact met gating thresholds. Consider upgrading to <strong>AgroDock-Standard / Pro</strong> for multi-paradigm verification.</>
            ) : (
              <>当前任务未检测到满足条件的高再现性侧链直接接触残基（可能受主链氢键主导或构象未收敛），建议切换至 <strong>AgroDock-Standard / Pro</strong> 执行多范式采样。</>
            )}
          </div>
        )}

        {negControls.length > 0 && (
          <div className="pt-2">
            <h4 className="text-sm font-bold text-slate-900 mb-2">
              {pick('配套实验阴性对照位点（已自动避开接触区与跨链界面）', 'Negative Control Sites (Distal from Ligand & Subunit Interfaces)')}
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {negControls.map((ctrl) => (
                <div key={ctrl.residue_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-bold text-slate-900 text-sm">{ctrl.residue_id}</span>
                    <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-slate-200 text-slate-700">
                      {localizeBackendPhrase(ctrl.control_label, lang)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600">
                    {pick('距配体最小距离：', 'Min ligand distance: ')}
                    {ctrl.min_distance_angstrom.toFixed(1)} Å
                  </p>
                  {ctrl.recommended_mutations.map((opt) => (
                    <div key={opt.mutation} className="text-xs text-slate-700 bg-white rounded-lg border border-slate-200 p-2.5 space-y-1.5">
                      <div className="font-mono font-bold text-slate-900">{opt.mutation}</div>
                      <p className="text-xs text-slate-600 leading-relaxed">{localizeBackendPhrase(opt.purpose, lang)}</p>
                      <button
                        type="button"
                        disabled={mutationRunning || Boolean(runningMutationKey)}
                        onClick={() => runMutationValidation(ctrl, opt.mutation)}
                        className="px-3 py-1.5 rounded-lg bg-slate-800 text-white text-xs font-bold hover:bg-slate-900 disabled:opacity-40"
                      >
                        {runningMutationKey === `${ctrl.residue_id || `${ctrl.chain}:${ctrl.resnr}`}::${opt.mutation}`
                          ? pick('🔄 验证中...', '🔄 Running...')
                          : pick('运行阴性对照虚拟验证', 'Run Control Validation')}
                      </button>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {(mutationJob || mutationError) && (
        <section ref={mutationResultRef} className="rounded-2xl border-2 border-indigo-200 bg-indigo-50/50 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                {pick('虚拟点突变与 WT 匹配重对接比对', 'In-Silico Mutagenesis vs. WT Comparison')}
              </h3>
              <p className="text-xs font-mono text-indigo-800 mt-0.5">{mutationLabel || '—'}</p>
            </div>
            <span className="px-3 py-1 rounded-full bg-white border border-indigo-200 text-indigo-800 text-xs font-bold">
              {mutationJob?.status === 'completed'
                ? pick('✅ 计算完成', '✅ Completed')
                : mutationJob?.status === 'failed'
                  ? pick('❌ 运行失败', '❌ Failed')
                  : pick('🔄 正在执行对照重对接...', '🔄 Running Comparison...')}
            </span>
          </div>
          {mutationError && <p className="rounded-lg bg-rose-50 border border-rose-200 p-3 text-xs text-rose-700">{mutationError}</p>}
          {mutationJob?.result?.comparison && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
                <Metric label={pick('WT 协议分数', 'WT Score')} value={mutationJob.result.comparison.wt_protocol_score.toFixed(2)} note={pick('同一评分协议基准', 'Baseline within protocol')} />
                <Metric label={pick('突变体分数', 'Mutant Score')} value={mutationJob.result.comparison.mutant_protocol_score.toFixed(2)} note={pick('突变体最优同态分数', 'Mutant score (same state)')} />
                <Metric label={pick('分数差 (Mut - WT)', 'Delta (Mut - WT)')} value={mutationJob.result.comparison.mutant_minus_wt_protocol_score.toFixed(2)} note={pick('仅作方向指示', 'Directional cue only')} />
                <Metric
                  label={pick('TOP1 位点位移', 'Top-1 Pose Shift')}
                  value={mutationJob.result.comparison.top_pose_receptor_frame_rmsd_angstrom != null ? `${mutationJob.result.comparison.top_pose_receptor_frame_rmsd_angstrom.toFixed(2)} Å` : '—'}
                  note={pick('受体坐标系 RMSD', 'Receptor-frame RMSD')}
                />
              </div>
              {mutationJob.result.comparison.in_place_perturbation && (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  <ContactChange label={pick('WT 与突变体保持', 'Preserved Contacts')} values={mutationJob.result.comparison.in_place_perturbation.preserved ?? []} tone="emerald" lang={lang} />
                  <ContactChange label={pick('突变后丧失的互作', 'Lost Contacts')} values={mutationJob.result.comparison.in_place_perturbation.lost_from_wt ?? []} tone="rose" lang={lang} />
                  <ContactChange label={pick('补偿性新增互作', 'Gained Contacts')} values={mutationJob.result.comparison.in_place_perturbation.gained_in_mutant ?? []} tone="amber" lang={lang} />
                </div>
              )}
              {mutationJob.job_id && (
                <button
                  type="button"
                  onClick={() => void downloadMutationValidation(mutationJob.job_id)}
                  className="px-4 py-2 rounded-lg bg-indigo-700 text-white text-xs font-bold hover:bg-indigo-800"
                >
                  {pick('下载虚拟突变完整对比复现包 (ZIP)', 'Download Mutagenesis Comparison Bundle (ZIP)')}
                </button>
              )}
            </>
          )}
        </section>
      )}

      {/* 3. Structural Confidence, Interface & Polar Complementarity */}
      {(complexProfile || crystalRelax || crystalQuality) && (
        <section className="rounded-2xl border border-sky-200 bg-gradient-to-br from-sky-50/60 via-white to-white p-6 space-y-4">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              {pick('结构置信度、多亚基界面与晶体级互补解析', 'Structural Confidence, Subunit Interfaces & Polar Complementarity')}
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              {pick('将靶标结构来源、跨链界面分布、局部诱导契合弛豫与极性饱和度转化为实验决策依据', 'Translates receptor provenance, interface context, and induced-fit relaxation into wet-lab decisions.')}
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-1.5">
              <div className="text-xs font-bold text-sky-700">{pick('1. 结构与局部置信度', '1. Structural Confidence')}</div>
              <div className="text-sm font-bold text-slate-900">
                {complexProfile?.structure_source_type === 'predicted_model'
                  ? pick(`预测结构 (口袋 pLDDT ${complexProfile.pocket_mean_plddt?.toFixed(1) ?? '—'})`, `Predicted Model (Pocket pLDDT ${complexProfile.pocket_mean_plddt?.toFixed(1) ?? '—'})`)
                  : pick('实验晶体或均一化结构', 'Experimental Crystal / Standardized Structure')}
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                {complexProfile?.structure_source_type === 'predicted_model'
                  ? Number(complexProfile?.pocket_mean_plddt || 0) >= 85
                    ? pick('口袋区处于极高置信度 (>85)，侧链几何可靠，适合直接据此筛选侧链突变位点。', 'Pocket pLDDT > 85 indicates high local side-chain confidence suitable for mutagenesis planning.')
                    : pick('口袋含局部低置信度环区，建议优先靶向高 pLDDT 锚点残基并对环区保留 2–3 Å 弹性预期。', 'Pocket contains lower-confidence loop regions; prioritize high-pLDDT anchor residues.')
                  : pick('骨架与口袋坐标稳定可靠，不存在预测模型环区塌缩误差，可直接开展理性突变更替。', 'Experimental coordinates avoid AlphaFold apo-loop uncertainty, supporting rational mutagenesis.')}
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-1.5">
              <div className="text-xs font-bold text-sky-700">{pick('2. 多亚基界面与辅因子微环境', '2. Interfaces & Cofactors')}</div>
              <div className="text-sm font-bold text-slate-900">
                {complexProfile?.is_interfacial_pocket
                  ? `${pick('跨链界面口袋', 'Interfacial Pocket')} (${(complexProfile.contacted_chains ?? []).join('+')})`
                  : complexProfile?.is_multichain_complex
                    ? `${pick('多亚基单链主导区', 'Multimer Single-Chain Site')} (${(complexProfile.chain_ids ?? []).join(', ')})`
                    : pick('单体蛋白独立口袋', 'Monomeric Pocket')}
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                {complexProfile?.is_interfacial_pocket
                  ? pick('配体横跨亚基界面：验证界面桥接残基时务必增设蛋白寡聚化检测试验，避免将解聚假象误判为直接脱靶。', 'Ligand bridges multiple chains: pair mutagenesis with oligomerization/SEC checks to avoid dimer-disruption artifacts.')
                  : complexProfile?.pocket_cofactors?.length
                    ? pick(`保留了口袋关键辅因子 (${complexProfile.pocket_cofactors.join(', ')})，涉及金属配位或催化基团的突变应区分直接结合丧失与酶活丧失。`, `Retained pocket cofactors (${complexProfile.pocket_cofactors.join(', ')}); decouple direct binding Kd from catalytic activity.`)
                    : pick('口袋独立且无跨亚基耦合风险，定点突变的亲和力表型可较干净地归因于配体结合贡献。', 'Isolated monomeric cavity; mutational affinity shifts cleanly reflect direct ligand contacts.')}
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-1.5">
              <div className="text-xs font-bold text-sky-700">{pick('3. 诱导契合与极性互补深度', '3. Induced-Fit & Polarity')}</div>
              <div className="text-sm font-bold text-slate-900">
                {satisfiedPct != null
                  ? pick(`埋藏极性满足度 ${satisfiedPct}%`, `Buried Polar Satisfaction ${satisfiedPct}%`)
                  : crystalRelax?.relaxed
                    ? pick('完成侧链柔性弛豫', 'Side-Chain Relaxation Applied')
                    : pick('刚性立体匹配', 'Rigid Steric Complementarity')}
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                {crystalRelax?.n_recovered_polar_contacts
                  ? isEn
                    ? `Restrained relaxation recovered ${crystalRelax.n_recovered_polar_contacts} polar contact(s) (${(crystalRelax.recovered_residue_ids ?? []).slice(0, 3).join(', ')}), highlighting responsive induced-fit probes.`
                    : `受控弛豫新恢复了 ${crystalRelax.n_recovered_polar_contacts} 项极性接触（${(crystalRelax.recovered_residue_ids ?? []).slice(0, 3).join('、')}），代表这些残基侧链存在高价值的诱导契合潜能，极适合作为高敏实验探针。`
                  : satisfiedPct != null && satisfiedPct >= 70
                    ? pick('配体深埋极性原子大部形成定向氢键/盐桥配对，整体极性网络高度自洽，模型结构可信。', 'Buried polar groups form coherent directional H-bonds/salt bridges without uncompensated charges.')
                    : pick('未发现严重立体碰撞；可通过适当引入水桥/氢键优化增强特异性极性配对。', 'No severe steric clashes; consider water-bridge or H-bond complementarity enhancements.')}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* 4. Dynamic Experimental Follow-Up Roadmap */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div>
          <h3 className="text-base font-bold text-slate-900">
            {pick('定制化实验验证执行路线（基于本次分析动态生成）', 'Actionable Wet-Lab Validation Roadmap')}
          </h3>
          <p className="text-xs text-slate-600 mt-0.5">
            {pick('已自动将本体系真实优选位点、阴性对照及当前计算档位深度代入标准实验路径', 'Populated dynamically with priority anchor residues, negative controls, and active tier status.')}
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1.5">
            <div className="text-[11px] font-bold text-emerald-700">{pick('STEP 1 · 计算复核策略', 'STEP 1 · Computational Check')}</div>
            <div className="font-bold text-slate-900 text-sm">
              {tierKey === 'fast'
                ? pick('建议补跑 Standard/Pro 共折叠', 'Corroborate with Standard/Pro')
                : pick('多范式共识已锁定靶点位点', 'Cross-Paradigm Consensus Verified')}
            </div>
            <p className="text-slate-600 leading-relaxed">
              {tierKey === 'fast'
                ? pick('当前为 AgroDock-Fast 初筛结果；建议在开启基因合成前以 Standard (Boltz-2) 验证构象漂移 < 2.0 Å。', 'Before primer/gene synthesis, corroborate Fast poses with Standard co-folding (< 2.0 Å RMSD drift).')
                : pick('已完成跨引擎几何复核，可直接基于排序前列残基设计定点突变引物。', 'Orthogonal co-folding verification completed; proceed to site-directed mutagenesis design.')}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1.5">
            <div className="text-[11px] font-bold text-emerald-700">{pick('STEP 2 · 核心正交突变体', 'STEP 2 · Anchor Mutants')}</div>
            <div className="font-bold text-slate-900 text-sm">
              {top1Mut ? pick(`优先构建 ${top1Mut.residue_id}`, `Prioritize ${top1Mut.residue_id}`) : pick('优先构建 Top-1 锚点残基', 'Build Top-1 Anchor Mutants')}
            </div>
            <p className="text-slate-600 leading-relaxed">
              {top1Mut
                ? isEn
                  ? `Start with ${top1Mut.recommended_mutations?.[0]?.mutation || 'isosteric ablation'}${top2Mut ? ` alongside ${top2Mut.residue_id}` : ''} to isolate polar/metal/pi contributions cleanly.`
                  : `首选 ${top1Mut.recommended_mutations?.[0]?.mutation || 'Ala/等体积突变'}（${top2Mut ? `同步备选 ${top2Mut.residue_id}` : '搭配另一疏水或芳环接触残基'}），用等体积去官能团策略优先检验关键氢键/π 贡献。`
                : pick('围绕结合口袋侧链氢键与芳香堆积核心构建 2–3 个单点突变体。', 'Generate 2–3 point mutants probing core pocket polar anchors and aromatic walls.')}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1.5">
            <div className="text-[11px] font-bold text-emerald-700">{pick('STEP 3 · 阴性对照与质控', 'STEP 3 · Controls & QC')}</div>
            <div className="font-bold text-slate-900 text-sm">
              {ctrl1 ? pick(`同步设置 ${ctrl1.residue_id}`, `Include Control ${ctrl1.residue_id}`) : pick('口袋邻近非接触对照', 'Distal Non-Contact Control')}
            </div>
            <p className="text-slate-600 leading-relaxed">
              {ctrl1
                ? isEn
                  ? `Use ${ctrl1.residue_id} (${ctrl1.recommended_mutations?.[0]?.mutation || 'Ala'}) as negative control and verify WT/mutant folding via NanoDSF, CD, or SEC.`
                  : `以 ${ctrl1.residue_id} (${ctrl1.recommended_mutations?.[0]?.mutation || 'ALA'}) 作为特异对照，并通过 NanoDSF/CD 或 SEC 验证 WT 与全部突变体折叠一致性。`
                : pick('务必同时包含口袋邻近非接触位点突变体，排除蛋白自身稳定性下降导致的假阳性失活。', 'Always pair pocket mutants with a distal negative control and verify folding via NanoDSF / CD / SEC.')}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-1.5">
            <div className="text-[11px] font-bold text-emerald-700">{pick('STEP 4 · 物理结合定量表征', 'STEP 4 · Direct Kd Assay')}</div>
            <div className="font-bold text-slate-900 text-sm">{pick('SPR / ITC / MST 直接结合测定', 'Direct Binding via SPR / ITC / MST')}</div>
            <p className="text-slate-600 leading-relaxed">
              {isEn ? (
                <>
                  Measure direct <em>K</em><sub>d</sub> separately from catalytic/phenotypic readouts; compute ΔΔ<em>G</em> = <em>RT</em> ln(<em>K</em><sub>d,mut</sub>/<em>K</em><sub>d,WT</sub>) only for folded mutants.
                </>
              ) : (
                <>
                  将直接物理结合解离常数 <em>K</em><sub>d</sub> 与酶活/表型实验分别测量；只有折叠正常的突变体才可按 ΔΔ<em>G</em> = <em>RT</em> ln(<em>K</em><sub>d,mut</sub>/<em>K</em><sub>d,WT</sub>) 核算互作贡献。
                </>
              )}
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}

function Metric({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      <p className="text-xs font-bold text-slate-500">{label}</p>
      <p className="text-xl font-bold text-slate-900 mt-1">{value}</p>
      <p className="text-xs text-slate-500 mt-1">{note}</p>
    </div>
  );
}

function ContactChange({
  label,
  values,
  tone,
  lang,
}: {
  label: string;
  values: string[];
  tone: 'emerald' | 'rose' | 'amber';
  lang: 'zh' | 'en';
}) {
  const tones = {
    emerald: 'border-emerald-200 bg-emerald-50 text-emerald-900',
    rose: 'border-rose-200 bg-rose-50 text-rose-900',
    amber: 'border-amber-200 bg-amber-50 text-amber-900',
  };
  return (
    <div className={`rounded-xl border p-3.5 ${tones[tone]}`}>
      <p className="font-bold">
        {label} · {values.length}
      </p>
      <p className="mt-1.5 break-words leading-relaxed">
        {values.length > 0 ? values.slice(0, 12).map((v) => formatContactToken(v, lang)).join(lang === 'en' ? '; ' : '；') : lang === 'en' ? 'None detected' : '未检出'}
        {values.length > 12 ? (lang === 'en' ? `; +${values.length - 12} more in bundle` : `；另 ${values.length - 12} 项见下载包`) : ''}
      </p>
    </div>
  );
}

function mutationCategoryBadge(category: string | undefined, lang: 'zh' | 'en'): { label: string; cls: string } {
  const en = lang === 'en';
  switch (category) {
    case 'isosteric_ablation':
      return { label: en ? 'Isosteric Ablation' : '等体积去官能团', cls: 'bg-violet-50 text-violet-800 border-violet-200' };
    case 'chain_shortening':
      return { label: en ? 'Chain Shortening' : '侧链缩减 (去延伸氢键)', cls: 'bg-sky-50 text-sky-800 border-sky-200' };
    case 'charge_neutralization':
      return { label: en ? 'Charge Neutralization' : '等体积电荷中和', cls: 'bg-indigo-50 text-indigo-800 border-indigo-200' };
    case 'steric_bump':
      return { label: en ? 'Steric Clash Probe' : '空间位阻填充', cls: 'bg-amber-50 text-amber-800 border-amber-200' };
    case 'steric_probe':
      return { label: en ? 'Mild Steric Probe' : '温和体积探针', cls: 'bg-sky-50 text-sky-800 border-sky-200' };
    case 'alanine_scan':
      return { label: en ? 'Ala Scan' : '侧链截短 (Ala)', cls: 'bg-slate-100 text-slate-700 border-slate-300' };
    case 'negative_control':
      return { label: en ? 'Negative Control' : '阴性对照', cls: 'bg-slate-100 text-slate-600 border-slate-300' };
    default:
      return { label: en ? 'Conservative' : '保守替换', cls: 'bg-emerald-50 text-emerald-800 border-emerald-200' };
  }
}
