import { Pose } from '@/lib/api';
import { BindingPotential, DockingModeInfo } from './types';

export function getBindingPotential(affinity: number | null, lang: 'zh' | 'en' = 'zh'): BindingPotential {
  if (lang === 'en') {
    return {
      level: affinity === null ? 'Not Evaluated' : 'In-Protocol Rank',
      color: 'gray',
      description: 'Vina/Vinardo scores rank poses within one protocol only and cannot derive Ki/Kd.',
    };
  }
  return {
    level: affinity === null ? '未评估' : '协议内排序分',
    color: 'gray',
    description: 'Vina/Vinardo 分数不能判定实验结合强弱或换算 Ki/Kd。',
  };
}

export function getDockingModeInfo(
  dockingConfig: Record<string, any> | null | undefined,
  currentPose: Pose | null,
  lang: 'zh' | 'en' = 'zh',
): DockingModeInfo {
  const config = dockingConfig || {};
  const summary =
    typeof currentPose?.interaction_summary === 'string'
      ? (() => {
          try {
            return JSON.parse(currentPose.interaction_summary);
          } catch {
            return null;
          }
        })()
      : currentPose?.interaction_summary;
  const hasConsensusInfo = summary?.consensus?.level !== undefined;

  if (config.docking_mode === 'crossval') {
    return {
      label: lang === 'en' ? 'Cross-Method Pose Consistency' : '跨方法构象一致性',
      tooltip:
        lang === 'en'
          ? 'Receptor-frame pose comparison across physics scorers and independent AI sampling.'
          : '相关评分器基础协议与 DiffDock 独立采样的 receptor-frame 姿势比较。',
      show: true,
    };
  }
  if (config.consensus_mode || hasConsensusInfo) {
    return {
      label: lang === 'en' ? 'Internal Sampling Agreement' : '内部采样一致性',
      tooltip:
        lang === 'en'
          ? 'Vina and Vinardo are correlated functions; agreement does not imply orthogonal validation.'
          : 'Vina 与 Vinardo 是相关评分函数；一致性不是独立验证。',
      show: true,
    };
  }
  if (config.num_replicates > 1) {
    return {
      label: lang === 'en' ? 'Replicate Sampling Coverage' : '重复采样覆盖',
      tooltip:
        lang === 'en'
          ? 'Share of independent replicates converging to the dominant cluster.'
          : '构象簇覆盖的重复运行比例，不是正确率。',
      show: true,
    };
  }
  return {
    label: lang === 'en' ? 'Cluster Coverage' : '结构簇覆盖',
    tooltip:
      lang === 'en'
        ? 'Conformational cluster descriptor (not a calibrated correctness probability).'
        : '构象簇描述，不是可靠性概率。',
    show: currentPose?.reliability_score !== undefined,
  };
}

export function calculatePoseReliability(pose: Pose | null, _allPoses: Pose[]): { total: number } {
  if (!pose) return { total: 0 };
  let summary: any = null;
  try {
    summary =
      typeof pose.interaction_summary === 'string'
        ? JSON.parse(pose.interaction_summary)
        : pose.interaction_summary;
  } catch {
    summary = null;
  }
  const compositeScore = summary?.composite_score;
  if (compositeScore != null) {
    return { total: Math.round(compositeScore) };
  }
  return { total: Math.round((pose.reliability_score ?? 0) * 100) };
}

export function parsePoseSummary(pose: Pose | null | undefined): Record<string, any> | null {
  if (!pose) return null;
  try {
    return typeof pose.interaction_summary === 'string'
      ? JSON.parse(pose.interaction_summary)
      : (pose.interaction_summary as Record<string, any> | null);
  } catch {
    return null;
  }
}
