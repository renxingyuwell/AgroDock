'use client';

import React from 'react';
import { ReliabilityTabProps } from './types';
import {
  INFORMATIONAL_LABELS,
  INFORMATIONAL_LABELS_EN,
  blockerLabel,
  localizeBackendPhrase,
  policyValueLabel,
  tierLabel,
} from './friendly';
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

function pct(value: unknown): string {
  return typeof value === 'number' ? `${(value * 100).toFixed(0)}%` : '—';
}

const SUPPORT_LABELS: Record<string, string> = {
  replicate_pose_cluster_convergence: '多次独立重复采样收敛到同一结合模式',
  candidate_protomer_pose_consistency: '跨候选质子化状态的构象一致性',
  retained_microstate_pose_consistency: '跨保留微状态的构象一致性',
  dominant_pose_reproduced_in_two_thirds_of_replicates: '主导构象在 ≥2/3 重复中被复现',
  receptor_preparation_integrity_passed: '受体准备完整性检查通过',
  conserved_contact_residues_across_replicates: '接触残基跨重复保守',
};

const SUPPORT_LABELS_EN: Record<string, string> = {
  replicate_pose_cluster_convergence: 'Multiple independent replicates converged to the same binding pose',
  candidate_protomer_pose_consistency: 'Pose geometry consistent across candidate protomer states',
  retained_microstate_pose_consistency: 'Pose geometry consistent across retained microstates',
  dominant_pose_reproduced_in_two_thirds_of_replicates: 'Dominant pose reproduced in ≥2/3 of replicates',
  receptor_preparation_integrity_passed: 'Receptor preparation integrity checks passed',
  conserved_contact_residues_across_replicates: 'Interacting pocket residues conserved across replicates',
};

const LABELS: Record<string, string> = {
  selected_pose_md_evidence_missing: '当前构象缺少动力学证据',
  selected_pose_not_passed_short_md_screen: '当前构象未通过动力学筛查',
  selected_pose_md_structure_mismatch: '动力学证据与当前配体结构不一致',
  selected_pose_md_receptor_mismatch: '动力学证据与当前受体不一致',
  selected_pose_md_independent_replicates_incomplete: '动力学独立重复不足或种子重复',
  selected_pose_md_replicates_incomplete: '动力学重复未全部完成',
  selected_pose_md_replicate_not_stable: '至少一次动力学重复未通过筛查',
  selected_pose_md_replicate_identity_mismatch: '动力学重复的配体或受体身份不一致',
  selected_pose_md_initial_reference_not_verified: '动力学原始复合物参照未经核验',
  selected_pose_receptor_reconstruction_failed: '所选构象对应的柔性受体坐标重建失败',
  no_valid_pose: '没有有效构象',
  receptor_preparation_manifest_missing: '受体准备记录缺失',
  selected_pose_chemical_reconstruction_failed: '所选构象的化学身份或原子映射校验失败',
  selected_pose_geometry_invalid: '所选构象未通过几何检查',
  selected_pose_outside_requested_pocket: '所选构象位于指定口袋外',
  selected_pose_score_unavailable: '所选构象缺少有效对接分数',
  receptor_preparation_integrity_failed: '受体准备完整性检查失败',
  receptor_pdbqt_openbabel_fallback_requires_professional_repreparation: '受体 PDBQT 使用 OpenBabel 降级路径',
  receptor_contains_unmodelled_missing_residue_segments: '受体存在未建模的缺失残基片段',
  receptor_structure_provenance_not_documented: '受体结构来源/实验方法未记录',
  predicted_receptor_requires_independent_structural_validation: '预测受体结构缺少独立结构验证',
  multi_model_receptor_state_not_explicitly_selected: '多模型受体未显式选择单一状态',
  receptor_global_resolution_above_3_angstrom_requires_review: '受体全局分辨率低于突变导向精度要求（>3 Å）',
  experimental_receptor_resolution_not_documented: '实验受体未记录分辨率',
  binding_site_alternate_locations_not_resolved: '口袋备用位置（altloc）未裁决',
  binding_site_partial_occupancy_not_resolved: '口袋部分占有率坐标未裁决',
  preserved_heterogen_missing_from_docking_model: '指定保留的 HETATM 未进入对接模型',
  removed_heterogens_require_user_confirmation: '被移除的非聚合物组分尚未由研究者确认',
  requested_site_specific_protonation_not_applied: '位点敏感质子化未成功应用',
  site_specific_protonation_not_preserved_in_docking_model: '位点敏感质子化状态未被证明传递到最终 PDBQT',
  user_constraints_bias_pose_selection: '用户约束参与了构象选择',
  fewer_than_three_completed_replicates: '完成的独立重复少于 3 次',
  dominant_pose_not_reproduced_in_two_thirds_of_replicates: '主导构象未覆盖至少 2/3 重复',
  ligand_microstate_space_truncated: '配体微状态空间被协议预算截断',
  ligand_microstate_requires_manual_review: '配体微状态需要人工化学复核',
  dominant_pose_not_reproduced_across_candidate_protomers: '主导构象未跨候选 protomer 复现',
  dominant_pose_not_reproduced_across_retained_microstates: '主导构象未跨保留微状态复现',
  independent_diffdock_consensus_not_established: 'DiffDock 独立采样一致性未建立',
  diffdock_low_confidence_inconclusive: 'DiffDock 构象置信度不足：独立方法对此组合暂不确定',
  cross_validation_ligand_microstate_not_matched: 'DiffDock 未使用相同配体微状态',
  independent_sampler_coordinate_independence_not_established: '未证明独立采样未复用已选 pose 坐标',
  selected_pose_not_supported_by_diffdock: '最终 Top-1 未获得 DiffDock pose 级支持',
  short_md_instability_screen_not_passed: '短 MD 排查不可用',
  binding_site_waters_removed_without_sensitivity_analysis: '结合位点结构水被移除且未做敏感性分析',
  no_reproducible_chain_resolved_direct_contact: '没有满足四重覆盖的链识别直接接触残基',
  no_experimentally_actionable_reproducible_contact: '没有可清晰解释且可操作的重复接触突变位点',
  final_evidence_gate_execution_failed: '最终证据门控执行失败（已按失败关闭撤销突变准入）',
};

const LABELS_EN: Record<string, string> = {
  selected_pose_md_evidence_missing: 'MD stability evidence missing for active pose',
  selected_pose_not_passed_short_md_screen: 'Active pose did not pass short MD stability screen',
  selected_pose_md_structure_mismatch: 'MD trajectory ligand structure mismatch',
  selected_pose_md_receptor_mismatch: 'MD trajectory receptor mismatch',
  selected_pose_md_independent_replicates_incomplete: 'Insufficient independent MD replicates',
  selected_pose_md_replicates_incomplete: 'MD replicates incomplete',
  selected_pose_md_replicate_not_stable: 'At least one MD replicate failed stability check',
  selected_pose_md_replicate_identity_mismatch: 'MD replicate identity mismatch',
  selected_pose_md_initial_reference_not_verified: 'MD initial complex reference unverified',
  selected_pose_receptor_reconstruction_failed: 'Flexible receptor reconstruction failed for active pose',
  no_valid_pose: 'No physically valid pose generated',
  receptor_preparation_manifest_missing: 'Receptor preparation manifest missing',
  selected_pose_chemical_reconstruction_failed: 'Atom identity or bond mapping check failed',
  selected_pose_geometry_invalid: 'Active pose failed geometry checks',
  selected_pose_outside_requested_pocket: 'Active pose lies outside requested pocket',
  selected_pose_score_unavailable: 'Valid docking score unavailable',
  receptor_preparation_integrity_failed: 'Receptor preparation integrity check failed',
  receptor_pdbqt_openbabel_fallback_requires_professional_repreparation: 'Receptor PDBQT used OpenBabel fallback path',
  receptor_contains_unmodelled_missing_residue_segments: 'Receptor contains unmodelled missing residue segments',
  receptor_structure_provenance_not_documented: 'Receptor experimental provenance undocumented',
  predicted_receptor_requires_independent_structural_validation: 'Predicted receptor requires independent validation',
  multi_model_receptor_state_not_explicitly_selected: 'Multi-model receptor state not explicitly selected',
  receptor_global_resolution_above_3_angstrom_requires_review: 'Receptor resolution >3 Å requires caution for mutagenesis',
  experimental_receptor_resolution_not_documented: 'Experimental resolution not recorded in PDB header',
  binding_site_alternate_locations_not_resolved: 'Pocket alternate locations (altloc) unresolved',
  binding_site_partial_occupancy_not_resolved: 'Pocket partial occupancies unresolved',
  preserved_heterogen_missing_from_docking_model: 'Specified HETATM omitted from docking model',
  removed_heterogens_require_user_confirmation: 'Stripped non-polymer heterogens require review',
  requested_site_specific_protonation_not_applied: 'Site-specific protonation not applied',
  site_specific_protonation_not_preserved_in_docking_model: 'Site-specific protonation not verified in PDBQT',
  user_constraints_bias_pose_selection: 'User pharmacophore constraints biased pose ranking',
  fewer_than_three_completed_replicates: 'Fewer than 3 independent replicates completed',
  dominant_pose_not_reproduced_in_two_thirds_of_replicates: 'Dominant pose not reproduced in ≥2/3 replicates',
  ligand_microstate_space_truncated: 'Ligand microstate enumeration truncated by budget',
  ligand_microstate_requires_manual_review: 'Ligand microstate requires chemical review',
  dominant_pose_not_reproduced_across_candidate_protomers: 'Dominant pose inconsistent across candidate protomers',
  dominant_pose_not_reproduced_across_retained_microstates: 'Dominant pose inconsistent across retained microstates',
  independent_diffdock_consensus_not_established: 'DiffDock consensus not established',
  diffdock_low_confidence_inconclusive: 'DiffDock confidence inconclusive for this complex',
  cross_validation_ligand_microstate_not_matched: 'DiffDock used a different ligand microstate',
  independent_sampler_coordinate_independence_not_established: 'Independent sampling provenance unverified',
  selected_pose_not_supported_by_diffdock: 'Top-1 not corroborated at pose level by DiffDock',
  short_md_instability_screen_not_passed: 'Short MD instability check unavailable',
  binding_site_waters_removed_without_sensitivity_analysis: 'Pocket waters stripped without sensitivity test',
  no_reproducible_chain_resolved_direct_contact: 'No reproducible chain-resolved contact met 4-fold coverage',
  no_experimentally_actionable_reproducible_contact: 'No actionable reproducible mutagenesis residue detected',
  final_evidence_gate_execution_failed: 'Final evidence gate failed (mutation readiness revoked)',
};

export default function ReliabilityTab({ result, posesArray, currentPose, candidateIdOf, chemicalStateIdOf }: ReliabilityTabProps) {
  const { lang, isEn, pick } = useI18n();
  const readiness = result.evidence_readiness;
  const manifest = result.receptor_preparation_manifest ?? {};
  const summary = summaryOf(currentPose);
  const state = summary.ligand_microstate ?? {};
  const currentCandidateId = candidateIdOf(currentPose);
  const currentStateId = chemicalStateIdOf(currentPose);
  const blockers = readiness?.blockers ?? [];
  const supports = readiness?.supports ?? [];
  const issues = [
    ...(result.issues ?? []),
    ...(result.fallback_warnings ?? []),
    ...(manifest.scientific_warnings ?? []),
  ];

  const crossValidation: any = (result as any).cross_validation ?? null;
  const mdValidation: any = (result as any).md_stability_validation ?? null;
  const crossvalFailed = Boolean(crossValidation && !crossValidation.success);
  const mdPose: any = summary.md_stability ?? null;

  let diffdockValue = pick('本模式不执行', 'Skipped in this tier');
  let diffdockNote = pick('仅在 Standard / Pro 跨范式模式下运行', 'Runs under Standard / Pro cross-paradigm modes');
  let diffdockTone: 'neutral' | 'ok' | 'warn' = 'neutral';
  if (crossValidation && crossValidation.success) {
    const overall = String(crossValidation.overall_consensus ?? 'not_validated');
    diffdockValue =
      overall === 'high'
        ? pick('高一致', 'High Consensus')
        : overall === 'medium'
          ? pick('中一致', 'Moderate Consensus')
          : overall === 'low'
            ? pick('低一致', 'Low Consensus')
            : pick('未验证', 'Not Validated');
    diffdockNote =
      crossValidation.diffdock_poses_count != null
        ? isEn
          ? `DiffDock generated ${crossValidation.diffdock_poses_count} poses · orthogonal check`
          : `DiffDock 生成 ${crossValidation.diffdock_poses_count} 个构象 · 独立采样交叉验证`
        : pick('Vina/DiffDock 独立采样交叉验证', 'Vina/DiffDock orthogonal cross-validation');
    diffdockTone = overall === 'high' ? 'ok' : 'warn';
  } else if (crossvalFailed) {
    diffdockValue = pick('❌ 执行失败', '❌ Execution Failed');
    diffdockNote = localizeBackendPhrase(
      (crossValidation.summary ?? crossValidation.error_message ?? pick('DiffDock 交叉验证不可用', 'DiffDock cross-validation unavailable')).slice(0, 80),
      lang,
    );
    diffdockTone = 'warn';
  }

  let mdValue = pick('本模式不执行', 'Skipped in this tier');
  let mdNote = pick('仅在启用 MD / IFD 校验的档位运行', 'Runs in IFD / MD enabled workflows');
  let mdTone: 'neutral' | 'ok' | 'warn' = 'neutral';
  if (mdPose) {
    const verdict = String(mdPose.verdict ?? 'insufficient');
    mdValue =
      verdict === 'stable'
        ? pick('未观察到明显漂移', 'Stable Trajectory')
        : verdict === 'marginal'
          ? pick('边缘', 'Marginal')
          : verdict === 'unstable'
            ? pick('不稳定', 'Unstable')
            : pick('证据不完整', 'Incomplete');
    mdNote =
      mdPose.requested_replicates != null
        ? isEn
          ? `${mdPose.completed_replicates ?? 0}/${mdPose.requested_replicates} reps · ${mdPose.simulation_time_ns ?? mdValidation?.simulation_time_ns ?? '?'} ns · ${mdPose.solvent_model === 'explicit' ? 'Explicit TIP3P' : mdPose.solvent_model === 'implicit' ? 'Implicit OBC2' : 'Solvent unrecorded'}`
          : `${mdPose.completed_replicates ?? 0}/${mdPose.requested_replicates} 次完成 · 每次 ${mdPose.simulation_time_ns ?? mdValidation?.simulation_time_ns ?? '?'} ns · ${mdPose.solvent_model === 'explicit' ? '显式 TIP3P' : mdPose.solvent_model === 'implicit' ? '隐式 OBC2' : '溶剂未注明'}`
        : pick('历史单轨迹记录，未满足三次重复协议', 'Single trajectory only; <3 replicates');
    mdTone = verdict === 'stable' && mdPose.completed_replicates >= 3 ? 'ok' : 'warn';
  } else if (mdValidation) {
    mdValue = pick('当前构象未执行', 'Not Run on Active Pose');
    mdNote = pick('其他构象的动力学证据不能用于当前构象', 'MD metrics from other poses do not transfer');
    mdTone = 'warn';
  }

  const scoreGroups = new Map<string, number[]>();
  posesArray.forEach((pose) => {
    const poseSummary = summaryOf(pose);
    const affinity = pose.affinity;
    if (typeof affinity !== 'number' || !Number.isFinite(affinity)) return;
    const charge = poseSummary.ligand_microstate?.formal_charge;
    const key = `${poseSummary.engine ?? poseSummary.engine_origin ?? 'unknown'} / q=${charge ?? pick('未记录', 'unknown')}`;
    scoreGroups.set(key, [...(scoreGroups.get(key) ?? []), affinity]);
  });

  return (
    <div className="space-y-5">
      <section className="rounded-2xl border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
            {pick('当前候选证据绑定', 'Active Candidate Provenance')}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {(result.agro_audit?.tier_name || result.tier_name) && (
              <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200">
                {result.agro_audit?.tier_name || result.tier_name}
              </span>
            )}
            <span className="font-mono text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700 border border-slate-200" title={currentCandidateId ?? pick('历史显示', 'Archived')}>
              {pick('候选 ', 'Candidate ')}{currentCandidateId ? currentCandidateId.slice(0, 12) : pick('历史显示', 'Archived')}
            </span>
          </div>
        </div>
        <p className="text-xs text-slate-600 mt-1.5">
          {pick('化学微态：', 'Chemical State: ')}
          {currentStateId ? currentStateId.slice(0, 14) : pick('未记录', 'Default')}
          {pick(
            '；本页所有可靠性、互作稳定性与动力学指标均严格对应当前选中候选，不跨化学态混算。',
            '; all evidence metrics below are strictly bound to this candidate and microstate.',
          )}
          {isEn
            ? (result.agro_audit?.consensus_channel ? ` · Channel: ${result.agro_audit.consensus_channel}` : '')
            : (result.agro_audit?.channel_label_zh ? ` · 选优通道：${result.agro_audit.channel_label_zh}` : '')}
          {result.agro_audit?.trust_tier ? ` · AgroTrustGate: ${policyValueLabel(result.agro_audit.trust_tier, lang)}` : ''}
        </p>
      </section>

      <section className="rounded-2xl border border-blue-200 bg-gradient-to-br from-blue-50 to-indigo-50 p-4">
        <div className="flex items-start gap-3">
          <span className="text-xl shrink-0">📖</span>
          <div className="text-xs text-blue-800 leading-relaxed">
            {isEn ? (
              <>
                <strong>What does Evidence Tier mean?</strong> It summarizes replicate convergence, dual-engine consensus, and physical compliance. <strong>High tier != guaranteed crystal pose</strong>, but indicates suitability for careful mutagenesis planning; blockers denote unresolved constraints.
              </>
            ) : (
              <>
                <strong>什么是"证据等级"？</strong> 系统根据多种证据（采样收敛、双打分函数一致、MD 稳定等）综合判定本次结果的可信程度。<strong>等级高 ≠ 一定正确</strong>，但代表"可以谨慎进入下游突变候选设计"；等级较低时结果仅作假说参考。<strong>阻断项</strong>是阻止结果升级的关键短板；<strong>支持项</strong>是提升可信度的证据。
              </>
            )}
          </div>
        </div>
      </section>

      <section className={`rounded-2xl border p-5 ${readiness?.mutation_candidate_ready ? 'border-emerald-200 bg-emerald-50/60' : 'border-amber-200 bg-amber-50/60'}`}>
        <div className="flex flex-wrap justify-between gap-3">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              {pick('证据等级', 'Evidence Tier')}
            </p>
            <h3 className="text-xl font-bold text-slate-900 mt-1">{tierLabel(readiness?.evidence_tier, lang)}</h3>
          </div>
          <div className="text-right">
            <p className="font-bold text-slate-900 text-sm">
              {readiness?.mutation_candidate_ready
                ? pick('可生成突变候选', 'Ready for Mutagenesis Hypothesis')
                : pick('不得据此直接选择突变位点', 'Do Not Rely Directly for Mutagenesis')}
            </p>
            <p className="text-xs text-slate-600 mt-1">
              {pick('保守规则门控 · 不是正确率或概率', 'Conservative rule gate · not a calibrated probability')}
            </p>
          </div>
        </div>
        <p className="text-xs text-slate-700 mt-4 leading-relaxed">
          {readiness?.interpretation
            ? localizeBackendPhrase(readiness.interpretation, lang)
            : pick('当前结果只能作为结构假说。', 'Current result serves as an exploratory structural hypothesis.')}
        </p>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        <Metric
          label={pick('重复采样收敛', 'Replicate Convergence')}
          value={pct(summary.sampling_convergence)}
          note={
            isEn
              ? `${summary.supporting_replicate_count ?? summary.replicate_count ?? 0}/${summary.requested_replicates ?? result.docking_config?.num_replicates ?? 1} supporting (${summary.completed_replicate_count ?? summary.replicate_count ?? 0} completed)`
              : `${summary.supporting_replicate_count ?? summary.replicate_count ?? 0}/${summary.requested_replicates ?? result.docking_config?.num_replicates ?? 1} 次重复支持；完成 ${summary.completed_replicate_count ?? summary.replicate_count ?? 0} 次`
          }
        />
        <Metric
          label={pick('质子化状态覆盖', 'Protomer Coverage')}
          value={pct(summary.cluster_protomer_coverage)}
          note={pick('通过条件内重复检查的候选质子化状态比例', 'Fraction of candidate protomers passing repeat check')}
        />
        <Metric
          label={pick('化学状态覆盖', 'Microstate Coverage')}
          value={pct(summary.cluster_microstate_coverage)}
          note={`${pick('保留的质子化/互变异构状态数：', 'Retained microstates: ')}${state.retained_microstate_count ?? '—'}`}
        />
        <Metric
          label={pick('主导结构簇占比', 'Dominant Cluster Share')}
          value={pct(summary.cluster_fraction)}
          note={pick('所有构象中聚集到主导结合模式的占比', 'Pose fraction clustered into the primary mode')}
        />
        <Metric label={pick('DiffDock AI 交叉验证', 'DiffDock Cross-Validation')} value={diffdockValue} note={diffdockNote} tone={diffdockTone} />
        <Metric label={pick('分子动力学稳定性', 'MD Trajectory Stability')} value={mdValue} note={mdNote} tone={mdTone} />
        <Metric
          label={pick('受体准备方法', 'Receptor Prep Method')}
          value={policyValueLabel(manifest.pdbqt_conversion_method, lang)}
          note={
            manifest.pdbqt_conversion_fallback
              ? pick('使用了降级路径（建议人工复核）', 'Fallback conversion path used (verify manually)')
              : pick('标准路径准备，无拓扑降级', 'Standard preparation without fallback')
          }
        />
        <Metric
          label={pick('受体质子化', 'Receptor Protonation')}
          value={
            manifest.protonation_method === 'PDB2PQR_PROPKA'
              ? pick('位点敏感（PROPKA）', 'Site-Sensitive (PROPKA)')
              : manifest.protonation_method === 'metal_coordination_protected_PDBFixer'
                ? pick('金属保护·PDBFixer', 'Metal-Protected PDBFixer')
                : localizeBackendPhrase(manifest.protonation_method ?? pick('未记录', 'Standard pH 7.4'), lang)
          }
          note={
            manifest.site_specific_protonation_applied
              ? pick('位点敏感方法已应用', 'Site-specific protonation applied')
              : manifest.protonation_metal_protection_skip
                ? pick('含金属离子，有意保护配位场', 'Metals detected; coordination sphere protected')
                : pick('使用 pH 7.4 默认质子化', 'Standard pH 7.4 protonation')
          }
        />
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <ListCard
          title={`${pick('阻断项', 'Blockers')} (${blockers.length})`}
          tone="danger"
          empty={pick('当前模式下没有证据阻断项', 'No active evidence blockers')}
        >
          {blockers.map((item) => (
            <li key={item}>{(isEn ? LABELS_EN[item] : LABELS[item]) ?? blockerLabel(item, lang)}</li>
          ))}
        </ListCard>
        <ListCard
          title={`${pick('支持项', 'Supporting Evidence')} (${supports.length})`}
          tone="good"
          empty={pick('尚无高等级支持项', 'No strong supporting flags recorded')}
        >
          {supports.map((item) => (
            <li key={item}>
              {(isEn ? SUPPORT_LABELS_EN[item] ?? LABELS_EN[item] : SUPPORT_LABELS[item] ?? LABELS[item]) ?? blockerLabel(item, lang)}
            </li>
          ))}
        </ListCard>
      </section>

      {(readiness?.informational?.length ?? 0) > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-slate-50 p-5">
          <h3 className="font-bold text-slate-900">{pick('背景信息（透明提示）', 'Contextual Method Notes')}</h3>
          <p className="text-xs text-slate-500 mt-2">
            {pick('以下信息说明本次计算的输入条件；对应的结构评估要求与处理结果见上方证据记录。', 'Describes run conditions and scope boundaries above.')}
          </p>
          <ul className="list-disc pl-5 mt-3 space-y-1.5 text-xs text-slate-700">
            {(readiness?.informational ?? []).map((item: string) => (
              <li key={item}>{(isEn ? INFORMATIONAL_LABELS_EN[item] : INFORMATIONAL_LABELS[item]) ?? localizeBackendPhrase(item, lang)}</li>
            ))}
          </ul>
        </section>
      )}

      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="font-bold text-slate-900">{pick('协议内分数分布', 'In-Protocol Score Distribution')}</h3>
        <p className="text-xs text-slate-500 mt-2">
          {pick(
            '仅在相同引擎与相同形式电荷组内描述范围；不把这些 pose 当作独立实验样本，也不计算结合自由能置信区间。',
            'Summarizes score spread strictly within matching engine and formal-charge groups; not a free-energy CI.',
          )}
        </p>
        {scoreGroups.size === 0 && (
          <p className="mt-4 text-sm text-slate-600 border border-dashed border-slate-200 rounded-xl p-4">
            {pick(
              '当前任务没有能量分：结构路径的排序依据是模型结构置信度，不是对接能量；不显示 0 或伪 kcal/mol。',
              'No raw docking energy recorded; ranking uses structural confidence rather than fabricated kcal/mol values.',
            )}
          </p>
        )}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3 mt-4">
          {[...scoreGroups.entries()].map(([key, values]) => {
            const min = Math.min(...values);
            const max = Math.max(...values);
            const mean = values.reduce((a, b) => a + b, 0) / values.length;
            return (
              <div key={key} className="rounded-xl bg-slate-50 border border-slate-200 p-3">
                <p className="text-xs font-bold text-slate-800">{key}</p>
                <p className="text-xs font-mono text-slate-600 mt-2">
                  n={values.length} · mean {mean.toFixed(2)}
                </p>
                <p className="text-[11px] text-slate-500 mt-1">
                  range {min.toFixed(2)} to {max.toFixed(2)} kcal/mol
                </p>
              </div>
            );
          })}
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="font-bold text-slate-900">{pick('准备与运行警告', 'Preparation & Runtime Alerts')}</h3>
        <ul className="list-disc pl-5 mt-3 space-y-2 text-xs text-slate-600">
          {issues.length > 0 ? (
            issues.map((item, index) => <li key={`${item}-${index}`}>{localizeBackendPhrase(item, lang)}</li>)
          ) : (
            <li>{pick('没有额外运行警告；仍不代表实验正确。', 'No additional runtime alerts reported.')}</li>
          )}
          {Number(manifest.removed_binding_site_water_atom_count ?? 0) > 0 && (
            <li>
              {isEn
                ? `Removed ${manifest.removed_binding_site_water_atom_count} pocket water atom(s).`
                : `移除了 ${manifest.removed_binding_site_water_atom_count} 个口袋附近水原子。`}
            </li>
          )}
          {(manifest.pdbfixer_missing_residue_segments_not_built ?? []).length > 0 && (
            <li>
              {pick(
                '存在未自动建模的缺失残基片段；需要独立结构建模与敏感性分析。',
                'Unmodelled missing residue segments remain; verify structurally.',
              )}
            </li>
          )}
        </ul>
      </section>
    </div>
  );
}

function Metric({ label, value, note, tone = 'neutral' }: { label: string; value: string; note: string; tone?: 'neutral' | 'ok' | 'warn' }) {
  const toneClass = tone === 'ok' ? 'text-emerald-700' : tone === 'warn' ? 'text-rose-700' : 'text-slate-900';
  const badgeClass =
    tone === 'ok'
      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
      : tone === 'warn'
        ? 'bg-rose-50 text-rose-700 border-rose-200'
        : 'bg-slate-50 text-slate-500 border-slate-200';
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">{label}</p>
      <p className="text-base font-bold mt-2">
        <span className={`${toneClass} ${tone === 'neutral' ? '' : 'px-2 py-0.5 rounded-lg border text-sm inline-block mt-1'} ${badgeClass}`}>{value}</span>
      </p>
      <p className="text-[11px] text-slate-500 mt-2">{note}</p>
    </div>
  );
}

function ListCard({ title, tone, empty, children }: { title: string; tone: 'danger' | 'good'; empty: string; children: React.ReactNode }) {
  const items = React.Children.count(children);
  return (
    <div className={`rounded-2xl border p-5 ${tone === 'danger' ? 'border-rose-200 bg-rose-50/40' : 'border-emerald-200 bg-emerald-50/40'}`}>
      <h3 className="font-bold text-slate-900">{title}</h3>
      {items > 0 ? <ul className="list-disc pl-5 mt-3 space-y-2 text-xs text-slate-700">{children}</ul> : <p className="text-xs text-slate-500 mt-3">{empty}</p>}
    </div>
  );
}
