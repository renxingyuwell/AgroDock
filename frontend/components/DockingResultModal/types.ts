/**
 * DockingResultModal 模块化组件 - 共享类型定义
 * 所有 Tab 子组件共用的 Props 接口定义
 */

import { DockingResult, Pose, AutoLookupResult, TargetKnowledgeResponse } from '@/lib/api';
import { ParsedPose } from './useParsedDockingData';
import { MoleculeViewerRef } from '../MoleculeViewer';

/**
 * 亲和力结合潜力评估结果
 */
export interface BindingPotential {
    level: string;
    color: string;
    description: string;
}

/**
 * 对接模式信息
 */
export interface DockingModeInfo {
    label: string;
    tooltip: string;
    show: boolean;
}

/**
 * 所有 Tab 子组件共用的基础 Props
 */
export interface TabBaseProps {
    result: DockingResult;
    posesArray: ParsedPose[];
    currentPose: ParsedPose;
    bestPose: ParsedPose | null;
    bestAffinity: number | null;
    isConsensus: boolean;
    isRepetitive: boolean;
    numReplicates: number;
    bindingPotential: BindingPotential;
    dockingModeInfo: DockingModeInfo;
    calculatePoseReliability: (pose: any, allPoses: any[]) => { total: number };
    allSeeds: number[];
    selectedCandidateId: string | null;
    onSelectCandidate: (candidateId: string) => void;
    candidateIdOf: (pose: ParsedPose) => string | null;
    chemicalStateIdOf: (pose: ParsedPose) => string | null;
    stateRoleOf: (pose: ParsedPose) => 'primary' | 'alternate' | 'candidate';
    onFocusResidueIn3D?: (residueId: string) => void;
}

/**
 * OverviewTab 专属 Props（额外状态管理）
 */
export interface OverviewTabProps extends TabBaseProps {
    /** 'conclusion' shows the decision, hypotheses and evidence gate;
     *  'interactions' shows the 3D pose, 2D diagram and contact table. */
    section?: 'all' | 'conclusion' | 'interactions';
    selectedPoseIndex: number;
    setSelectedPoseIndex: (idx: number) => void;
    ghostMode: boolean;
    setGhostMode: (v: boolean) => void;
    selectedCompoundIdx: number | null;
    setSelectedCompoundIdx: (idx: number | null) => void;
    viewerRef: React.RefObject<MoleculeViewerRef | null>;
    poseSwitcherRef: React.RefObject<HTMLDivElement | null>;
    onViewPose?: (pose: Pose) => void;
    setActiveTab: (tab: TabType) => void;
}

/**
 * PosesTab 专属 Props
 */
export interface PosesTabProps extends TabBaseProps {
    onViewPose?: (pose: Pose) => void;
}

/**
 * ReliabilityTab 专属 Props
 */
export type ReliabilityTabProps = TabBaseProps;

/**
 * ValidationTab 专属 Props
 */
export type ValidationTabProps = TabBaseProps;

/**
 * ConfigTab 专属 Props
 */
export interface ConfigTabProps extends TabBaseProps {
    onExportPdf?: (candidateId?: string) => void;
    onExportHtml?: (candidateId?: string) => void;
    isPdfDownloading: boolean;
    setIsPdfDownloading: (v: boolean) => void;
    onClose: () => void;
}

export type TabType = 'overview' | 'interactions' | 'validation' | 'poses' | 'config';
