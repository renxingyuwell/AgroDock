'use client';

import React from 'react';
import { PosesTabProps } from './types';
import { localizeBackendPhrase, modeNameLabel } from './friendly';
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

function affinityLabel(aff: number | null | undefined, isEn: boolean): { text: string; color: string } {
  if (aff == null || !Number.isFinite(aff)) {
    return { text: isEn ? 'Structural rank (no energy)' : '无能量分数（结构置信排序）', color: 'text-slate-500' };
  }
  if (aff <= -8.0) return { text: isEn ? 'Strong rank score' : '强亲和力排序分', color: 'text-emerald-700' };
  if (aff <= -6.0) return { text: isEn ? 'Moderate rank score' : '中等亲和力排序分', color: 'text-blue-700' };
  return { text: isEn ? 'Weak rank score' : '偏弱排序分', color: 'text-amber-700' };
}

export default function PosesTab({
  result,
  posesArray,
  selectedCandidateId,
  onSelectCandidate,
  candidateIdOf,
  chemicalStateIdOf,
  stateRoleOf,
  onViewPose,
}: PosesTabProps) {
  const { lang, isEn, pick } = useI18n();
  const config = result.docking_config ?? {};
  const mode = config.docking_mode ?? 'standard';
  const modeLabel: Record<string, string> = {
    research: pick('AgroDock 科研标准', 'AgroDock Research'),
    standard: pick('标准', 'Standard'),
    precise: pick('精确', 'Precise'),
    crossval: pick('交叉验证', 'Cross-Validation'),
  };

  const pageSize = 20;
  const [page, setPage] = React.useState(0);
  const pageCount = Math.max(1, Math.ceil(posesArray.length / pageSize));
  const safePage = Math.min(page, pageCount - 1);
  const pagePoses = posesArray.slice(safePage * pageSize, (safePage + 1) * pageSize);

  return (
    <div className="space-y-5 text-sm">
      {/* Interpretation Guide */}
      <section className="rounded-2xl border border-blue-200 bg-blue-50/70 p-5">
        <div className="flex items-start gap-3">
          <span className="text-2xl shrink-0">💡</span>
          <div className="space-y-2">
            <h3 className="text-base font-bold text-blue-950">
              {pick('候选构象与化学态如何解读？', 'How to Interpret Ranked Poses & Chemical States')}
            </h3>
            <p className="text-sm text-blue-900 leading-relaxed">
              {isEn ? (
                <>
                  Poses are ordered by <strong>final protocol arbitration</strong> (Top-1 is the primary consensus hypothesis passing physical gates, not an automatic crystal-structure claim):
                </>
              ) : (
                <>
                  下表按<strong>协议最终决策顺序</strong>排列全部代表性结合构象（Top-1 不自动等同于实验晶体真值，但代表当前算法与物理合规门控综合选出的首选假说）。请重点关注：
                </>
              )}
            </p>
            <ul className="text-xs text-blue-900 space-y-1 ml-4 list-disc">
              <li>
                <strong>{pick('对接与 AI 评分：', 'Docking & AI Scores: ')}</strong>
                {pick(
                  '同化学态与同评分协议下进行相对比较；3D-CNN 分数（0–1）越高表示结合几何越似真实复合物',
                  'Compare strictly within the same microstate & protocol; higher 3D-CNN scores (0–1) indicate more native-like geometry.',
                )}
              </li>
              <li>
                <strong>{pick('口袋符合度：', 'Pocket Residency: ')}</strong>
                {pick(
                  '绿标表示配体位于结合口袋核心边界内；橙标（口袋外）表示漂移至蛋白外表面',
                  'Green indicates placement inside target pocket bounds; amber marks off-pocket drifting.',
                )}
              </li>
              <li>
                <strong>{pick('物理化学校验：', 'Physical Validation: ')}</strong>
                {pick(
                  'PoseBusters 通过代表键长、键角、平面性、手性与无蛋白立体冲突全部合格',
                  'PoseBusters Pass verifies valid bond lengths/angles, ring flatness, stereochemistry, and zero receptor clash.',
                )}
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* 8-Column Standard Poses Table */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 bg-slate-50/60">
          <div>
            <h3 className="text-base font-bold text-slate-900">{pick('候选结合构象全览', 'Candidate Pose Pool')}</h3>
            <p className="text-xs text-slate-600 mt-0.5">
              {result.tier_name || modeLabel[mode] || modeNameLabel(mode, lang)} ·{' '}
              {isEn ? `${posesArray.length} representative poses` : `共 ${posesArray.length} 个代表性构象`}
            </p>
          </div>
          <span className="text-xs font-semibold px-3 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
            {pick('已按最终决策排序 · 8 栏标准对齐', 'Ordered by Protocol Arbitration')}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead className="bg-slate-100 text-slate-700 border-b border-slate-200">
              <tr>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('排名 / 构象', 'Rank / Pose')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('化学态 / 角色', 'Microstate / Role')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('对接与 AI 评分', 'Score & 3D-CNN')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('口袋符合度', 'Pocket Fit')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('物理化学校验', 'PoseBusters')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('关键互作概览', 'Key Contacts')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('证据与质量', 'Evidence / Quality')}</th>
                <th className="px-4 py-3 text-left font-bold whitespace-nowrap">{pick('操作', 'Action')}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {pagePoses.map((pose, pageIndex) => {
                const index = safePage * pageSize + pageIndex;
                const summary = summaryOf(pose);
                const aff = pose.affinity;
                const affInfo = affinityLabel(aff, isEn);
                const cid = candidateIdOf(pose);
                const stateId = chemicalStateIdOf(pose);
                const role = stateRoleOf(pose);
                const isRecommended = Boolean(summary.is_recommended);
                const pocketFit = summary.pocket_fit;
                const outOfPocket = Boolean(pocketFit?.out_of_pocket);
                const ec = summary.evidence_convergence;
                const refined = summary.refined;
                const cnnScore = summary.cnn_pose_score ?? summary.cnn_score ?? pose.ai_score;
                const cnnAff = summary.cnn_affinity;
                const pbStatus = (summary.physical_validation?.status ?? summary.physical_status ?? 'unknown').toLowerCase();
                const delivery = (summary as any).delivery_status;
                const numHbonds = summary.num_hbonds ?? 0;
                const numHydrophobic = summary.num_hydrophobic ?? 0;
                const numSalt = summary.num_salt_bridges ?? 0;
                const numPi = (summary.num_pi_pi ?? 0) + (summary.num_pi_stacking ?? 0);
                const numMetal = summary.num_metal_complexes ?? (summary.binding_residues?.metal_complex?.length ?? 0);
                const ecScore = ec?.applicable_score ?? ec?.score;

                return (
                  <tr
                    key={`${pose.mode}-${index}`}
                    className={`align-top transition-colors hover:bg-slate-50/80 ${
                      isRecommended ? 'bg-emerald-50/30' : ''
                    } ${
                      selectedCandidateId === cid ? 'ring-2 ring-inset ring-emerald-500 bg-emerald-50/50' : ''
                    }`}
                  >
                    <td className="px-4 py-3.5 whitespace-nowrap">
                      <div className="flex flex-col gap-1.5">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-slate-900 text-sm">#{pose.mode}</span>
                          {isRecommended && (
                            <span
                              className="text-[11px] px-2 py-0.5 rounded-full font-bold bg-emerald-600 text-white"
                              title={localizeBackendPhrase(summary.recommended_reason, lang) || pick('协议首选推荐候选', 'Primary hypothesis')}
                            >
                              {pick('推荐首选', 'Primary')}
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-[11px] text-slate-500" title={cid ?? ''}>
                          ID: {cid ? cid.slice(0, 14) : `pose-${pose.mode}`}
                        </span>
                      </div>
                    </td>

                    <td className="px-4 py-3.5">
                      <div className="flex flex-col gap-1.5">
                        <span
                          className={`text-[11px] px-2 py-0.5 rounded-md font-semibold border w-fit ${
                            role === 'primary'
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : role === 'alternate'
                                ? 'bg-sky-50 text-sky-700 border-sky-200'
                                : 'bg-slate-100 text-slate-600 border-slate-200'
                          }`}
                        >
                          {role === 'primary'
                            ? pick('本态首选', 'State Primary')
                            : role === 'alternate'
                              ? pick('本态备选', 'State Alternate')
                              : pick('候选构象', 'Candidate')}
                        </span>
                        <div className="font-mono text-[11px] text-slate-600" title={stateId ?? pick('中性 / 默认准备态', 'Default state')}>
                          {stateId ? stateId.slice(0, 14) : pick('默认化学态', 'Default state')}
                        </div>
                      </div>
                    </td>

                    <td className="px-4 py-3.5">
                      <div className="font-mono font-bold text-slate-900 text-sm">
                        {aff != null ? `${aff.toFixed(2)} kcal/mol` : '—'}
                      </div>
                      <div className={`text-[11px] font-semibold mt-0.5 ${affInfo.color}`}>{affInfo.text}</div>
                      {cnnScore != null && (
                        <div className="text-[11px] text-slate-600 mt-1 font-mono">
                          CNN {Number(cnnScore).toFixed(3)}
                          {cnnAff != null ? ` · pK ${Number(cnnAff).toFixed(2)}` : ''}
                        </div>
                      )}
                    </td>

                    <td className="px-4 py-3.5 whitespace-nowrap">
                      {pocketFit?.dist_to_pocket_center != null ? (
                        <div className="space-y-1">
                          <span
                            className={`inline-block text-[11px] px-2 py-0.5 rounded-full font-semibold border ${
                              outOfPocket
                                ? 'bg-amber-50 text-amber-800 border-amber-200'
                                : 'bg-emerald-50 text-emerald-800 border-emerald-200'
                            }`}
                          >
                            {outOfPocket ? pick('⚠️ 口袋外', '⚠️ Out-of-Pocket') : pick('✓ 位于口袋内', '✓ In-Pocket')}
                          </span>
                          <div className="text-[11px] text-slate-600 font-mono">
                            {pick('距中心 ', 'Dist ')}{Number(pocketFit.dist_to_pocket_center).toFixed(1)} Å
                          </div>
                        </div>
                      ) : (
                        <span className="text-[11px] text-slate-400">{pick('全蛋白盲搜', 'Unbiased Multi-Box')}</span>
                      )}
                    </td>

                    <td className="px-4 py-3.5 min-w-[138px]">
                      <div className="space-y-1">
                        <span
                          className={`inline-block text-[11px] px-2 py-0.5 rounded-full font-semibold border whitespace-nowrap ${
                            pbStatus === 'pass' || pbStatus === 'eligible'
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : pbStatus === 'fail'
                                ? 'bg-rose-50 text-rose-700 border-rose-200'
                                : 'bg-slate-100 text-slate-600 border-slate-200'
                          }`}
                        >
                          {pbStatus === 'pass' || pbStatus === 'eligible'
                            ? pick('✓ PoseBusters 通过', '✓ PoseBusters Pass')
                            : pbStatus === 'fail'
                              ? pick('✕ 几何违例', '✕ Violation')
                              : pick('未检查', 'Unchecked')}
                        </span>
                        {outOfPocket || delivery === 'out_of_pocket_excluded' ? (
                          <div className="text-[11px] font-semibold text-amber-700 whitespace-nowrap">
                            {pick('袋外偏移 · 已排除推荐', 'Off-pocket · excluded')}
                          </div>
                        ) : delivery === 'qualified_candidate' ? (
                          <div className="text-[11px] font-medium text-emerald-700 whitespace-nowrap">
                            {pick('合格可分析候选', 'Qualified candidate')}
                          </div>
                        ) : delivery === 'hypothesis_pending_specialized_validation' ? (
                          <div className="text-[11px] font-medium text-amber-700 whitespace-nowrap">
                            {pick('基础预测 · 待专项验证', 'Needs specialized audit')}
                          </div>
                        ) : null}
                      </div>
                    </td>

                    <td className="px-4 py-3.5 min-w-[140px]">
                      <div className="flex flex-wrap gap-1.5">
                        {numMetal > 0 && (
                          <span className="text-[11px] px-2 py-0.5 rounded bg-teal-50 text-teal-800 border border-teal-300 font-semibold whitespace-nowrap">
                            {pick('金属配位', 'Metal')} ×{numMetal}
                          </span>
                        )}
                        {numHbonds > 0 && (
                          <span className="text-[11px] px-2 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200 font-semibold whitespace-nowrap">
                            {pick('氢键', 'H-Bond')} ×{numHbonds}
                          </span>
                        )}
                        {numSalt > 0 && (
                          <span className="text-[11px] px-2 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200 font-semibold whitespace-nowrap">
                            {pick('盐桥', 'Salt')} ×{numSalt}
                          </span>
                        )}
                        {numPi > 0 && (
                          <span className="text-[11px] px-2 py-0.5 rounded bg-violet-50 text-violet-700 border border-violet-200 font-semibold whitespace-nowrap">
                            {pick('π堆积', 'π-Stack')} ×{numPi}
                          </span>
                        )}
                        {numHydrophobic > 0 && (
                          <span className="text-[11px] px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-semibold whitespace-nowrap">
                            {pick('疏水', 'Hydroph.')} ×{numHydrophobic}
                          </span>
                        )}
                        {numMetal + numHbonds + numHydrophobic + numSalt + numPi === 0 && (
                          <span className="text-[11px] text-slate-400">{pick('无显著直接接触', 'No direct contacts')}</span>
                        )}
                      </div>
                    </td>

                    <td className="px-4 py-3.5 min-w-[125px]">
                      <div className="flex flex-col gap-1">
                        {ecScore != null ? (
                          <span
                            title={localizeBackendPhrase(ec?.applicable_summary, lang) || pick('本档位实测可用检查项综合得分', 'Applicable compliance score')}
                            className={`text-[11px] font-semibold px-2 py-0.5 rounded w-fit border whitespace-nowrap ${
                              ecScore >= 75
                                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                                : ecScore >= 55
                                  ? 'bg-blue-50 text-blue-700 border-blue-200'
                                  : 'bg-amber-50 text-amber-700 border-amber-200'
                            }`}
                          >
                            {pick('本档合规 ', 'Compliance ')}{Math.round(ecScore)}/100
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-500">
                            {summary.composite_score != null ? `${pick('综合 ', 'Score ')}${Number(summary.composite_score).toFixed(0)}/100` : pick('单引擎评分', 'Single scorer')}
                          </span>
                        )}
                        {refined?.refined_score != null && (
                          <span className="text-[11px] text-slate-600 whitespace-nowrap">
                            {pick('极性精化 ', 'Polar refined ')}{refined.refined_score.toFixed(0)}
                          </span>
                        )}
                      </div>
                    </td>

                    <td className="px-4 py-3.5 whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => {
                          if (cid) onSelectCandidate(cid);
                          onViewPose?.(pose);
                        }}
                        className="px-3.5 py-2 rounded-lg bg-slate-900 text-white font-semibold text-xs hover:bg-emerald-700 transition-colors"
                      >
                        {pick('切换并看 3D', 'Inspect 3D')}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="px-5 py-3.5 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs bg-slate-50/40">
          <span className="text-slate-600">
            {isEn
              ? `Showing ${posesArray.length === 0 ? 0 : safePage * pageSize + 1}–${Math.min((safePage + 1) * pageSize, posesArray.length)} of ${posesArray.length} poses (${pageSize}/page)`
              : `显示第 ${posesArray.length === 0 ? 0 : safePage * pageSize + 1}–${Math.min((safePage + 1) * pageSize, posesArray.length)} 个，共 ${posesArray.length} 个；每页 ${pageSize} 个`}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 0}
              onClick={() => setPage(safePage - 1)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white font-semibold disabled:opacity-40"
            >
              {pick('上一页', 'Prev')}
            </button>
            <span className="font-mono text-slate-700">{safePage + 1} / {pageCount}</span>
            <button
              type="button"
              disabled={safePage >= pageCount - 1}
              onClick={() => setPage(safePage + 1)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white font-semibold disabled:opacity-40"
            >
              {pick('下一页', 'Next')}
            </button>
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-slate-50/70 p-4 text-xs text-slate-700 leading-relaxed">
        <h4 className="font-bold text-slate-900 mb-1.5 text-sm">
          {pick('📌 如何评估排名靠前构象与备选构象？', '📌 Interpreting Primary vs. Alternate Poses')}
        </h4>
        <ul className="space-y-1 ml-4 list-disc">
          <li>
            {isEn
              ? <>Docking scores (kcal/mol) and 3D-CNN scores rank poses strictly within the same receptor and microstate and cannot estimate wet-lab <em>K</em><sub>i</sub>/<em>K</em><sub>d</sub>.</>
              : <>对接亲和力（kcal/mol）与 3D-CNN 姿态分仅作同一受体与同一化学态内排序，不可直接换算湿实验 <em>K</em><sub>i</sub>/<em>K</em><sub>d</sub>。</>}
          </li>
          <li>
            {isEn
              ? <>When Top-1 and alternate poses share similar scores inside the same pocket, enable <strong>Overlay B</strong> under Pose &amp; Interactions to inspect contact differences directly.</>
              : <>若 Top-1 与排名第二构象分数接近但位于相同口袋且形成相似氢键，建议在「结合姿态与互作」中开启 <strong>比较 B</strong> 直观对照。</>}
          </li>
        </ul>
      </section>
    </div>
  );
}
