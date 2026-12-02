import { useMemo } from 'react';
import { DockingResult, Pose, InteractionSummary } from '@/lib/api';

/**
 * 强类型的相互作用摘要，避免各处到处用 any 或手动解析
 */
export interface InteractionSummaryData extends InteractionSummary {
    hydrogen_bonds?: any[];
    hydrophobic_contacts?: any[];
    pi_stacking?: any[];
    salt_bridges?: any[];
    water_bridges?: any[];
    halogen_bonds?: any[];
    metal_complexes?: any[];
    consensus?: {
        level?: string;
        rmsd_between_engines?: number;
    };
    [key: string]: any;
}

export interface ParsedPose extends Omit<Pose, 'interaction_summary'> {
    // 强制转换为已解析对象，各子组件不再需要 JSON.parse
    interaction_summary: InteractionSummaryData;
}

export interface ParsedDockingData {
    parsedPoses: ParsedPose[];
    posesById: Record<string, ParsedPose>;
    candidateIds: string[];
    /** @deprecated Cross-state minimum affinity is not a selection contract. */
    bestPose: ParsedPose | null;
    allSeeds: number[];
}

export function summaryOfPose(pose: ParsedPose | Pose | null | undefined): InteractionSummaryData {
    if (!pose?.interaction_summary) return {} as InteractionSummaryData;
    if (typeof pose.interaction_summary === 'string') {
        try { return JSON.parse(pose.interaction_summary); } catch { return {} as InteractionSummaryData; }
    }
    return pose.interaction_summary as InteractionSummaryData;
}

/**
 * Stable candidate key. Production research results carry
 * summary.research_candidate_id; historical tasks without it are explicitly
 * labelled with a synthetic pose id (never promoted as a production primary).
 */
export function candidateIdOf(pose: ParsedPose | Pose | null | undefined): string | null {
    if (!pose) return null;
    const summary = summaryOfPose(pose);
    const value = summary.research_candidate_id ?? summary.candidate_id ?? (pose as any).candidate_id;
    if (value != null && String(value).trim()) return String(value);
    return null;
}

export function displayCandidateIdOf(pose: ParsedPose | Pose | null | undefined): string | null {
    return candidateIdOf(pose) ?? (pose?.mode != null ? `historical-pose-${pose.mode}` : null);
}

export function chemicalStateIdOf(pose: ParsedPose | Pose | null | undefined): string | null {
    const summary = summaryOfPose(pose);
    const state = summary.ligand_microstate ?? {};
    const value = (state as any).chemical_state_id ?? summary.chemical_state_id;
    return value != null && String(value).trim() ? String(value) : null;
}

export function stateRoleOf(
    pose: ParsedPose | Pose | null | undefined,
    decision: any,
): 'primary' | 'alternate' | 'candidate' {
    const id = candidateIdOf(pose);
    if (!id || !decision) return 'candidate';
    // 新结构交付使用 primary_by_state；旧记录回退到 research_hypotheses_by_state
    const byState: any[] = decision.primary_by_state ?? [];
    for (const row of byState) {
        if (row?.primary_candidate_id === id) return 'primary';
    }
    const hypotheses = decision.research_hypotheses_by_state?.hypotheses ?? [];
    for (const hypothesis of hypotheses) {
        if (hypothesis?.primary_candidate_id === id) return 'primary';
        if ((hypothesis?.alternate_ids ?? []).includes(id)) return 'alternate';
    }
    // 结构路径的补充候选带显式角色字段，作为最后一级回退
    const roleHint = decision?.supplementary_role_by_candidate?.[id];
    if (roleHint === 'enhancement_primary') return 'primary';
    if (roleHint === 'enhancement_alternate') return 'alternate';
    return 'candidate';
}

/**
 * 统一数据处理流水线 (Single Source of Truth)
 * 在 Modal 顶层只执行一次 JSON 解析和高耗时统计，所有下游 Tab 共享此数据。
 */
export function useParsedDockingData(result: DockingResult | null): ParsedDockingData {
    return useMemo(() => {
        if (!result) {
            return { parsedPoses: [], posesById: {}, candidateIds: [], bestPose: null, allSeeds: [] };
        }

        const poses = result.poses || [];

        // 1. 全量解析 Pose
        const parsedPoses: ParsedPose[] = poses.map(pose => {
            let summaryObj = {} as InteractionSummaryData;
            if (typeof pose.interaction_summary === 'string' && pose.interaction_summary.trim().length > 0) {
                try {
                    summaryObj = JSON.parse(pose.interaction_summary);
                } catch (e) {
                    console.warn(`Failed to parse interaction_summary for pose ${pose.mode}`, e);
                }
            } else if (typeof pose.interaction_summary === 'object' && pose.interaction_summary !== null) {
                summaryObj = pose.interaction_summary as InteractionSummaryData;
            }

            return {
                ...pose,
                interaction_summary: summaryObj
            };
        });

        // 2. Candidate-keyed lookup. No cross-state minimum-affinity "best pose".
        const posesById: Record<string, ParsedPose> = {};
        const candidateIds: string[] = [];
        const duplicates: string[] = [];
        parsedPoses.forEach(pose => {
            const id = candidateIdOf(pose);
            if (!id) return;
            if (posesById[id]) {
                duplicates.push(id);
                return;
            }
            posesById[id] = pose;
            candidateIds.push(id);
        });
        if (duplicates.length > 0) {
            console.warn('Duplicate candidate ids in result payload', duplicates.slice(0, 5));
        }

        // 3. 统计全集实验使用的 Seed (主要用于配置中心展示共识模式下的双 Seed)
        const allSeedsSet = new Set<number>();
        const dConfig = result.docking_config as any;
        if (dConfig?.random_seed) {
            allSeedsSet.add(Number(dConfig.random_seed));
        }
        parsedPoses.forEach(p => {
            const sm = p.interaction_summary;
            if (sm?.metadata?.seed) allSeedsSet.add(Number(sm.metadata.seed));
            if (sm?.seed) allSeedsSet.add(Number(sm.seed));
        });
        const allSeeds = Array.from(allSeedsSet);

        return {
            parsedPoses,
            posesById,
            candidateIds,
            bestPose: null,
            allSeeds
        };

    }, [result]); // 仅在入参 result 对象引用变化时重新计算
}