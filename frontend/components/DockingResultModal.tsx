'use client';

import React, { useState, useEffect } from 'react';
import { API_BASE_URL, DockingResult, Pose, exportDockingResults } from '@/lib/api';
import type { MoleculeViewerRef } from './MoleculeViewer';
import { TabType } from './DockingResultModal/types';
import OverviewTab from './DockingResultModal/OverviewTab';
import PosesTab from './DockingResultModal/PosesTab';
import ValidationTab from './DockingResultModal/ValidationTab';
import ConfigTab from './DockingResultModal/ConfigTab';

import { useParsedDockingData, candidateIdOf, displayCandidateIdOf, chemicalStateIdOf, stateRoleOf, type ParsedPose } from './DockingResultModal/useParsedDockingData';
import { useI18n } from '@/lib/i18n';

interface DockingResultModalProps {
    result: DockingResult | null;
    isOpen: boolean;
    onClose: () => void;
    onExportPdf?: (candidateId?: string) => void;
    onExportHtml?: (candidateId?: string) => void;
    onViewPose?: (pose: Pose) => void;
}

export type { TabType };

export default function DockingResultModal({
    result,
    isOpen,
    onClose,
    onExportPdf,
    onExportHtml,
    onViewPose,
}: DockingResultModalProps) {
    const { isEn, pick } = useI18n();
    const [activeTab, setActiveTab] = useState<TabType>('overview');
    const [showExportMenu, setShowExportMenu] = useState(false);
    const [isFullscreen, setIsFullscreen] = useState(false);
    // 选中构象索引（仅用于滚动定位；稳定选择键是 candidate_id）
    const [selectedPoseIndex, setSelectedPoseIndex] = useState(0);
    // 当前候选由稳定 candidate_id 驱动，索引仅负责显示位置
    const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
    // 新增：Viewer 引用，用于触发内部功能
    const viewerRef = React.useRef<MoleculeViewerRef>(null);
    // 新增：构象切换器引用，用于自动滚动
    const poseSwitcherRef = React.useRef<HTMLDivElement>(null);
    // 主内容滚动容器引用：切换 Tab 或从 Tab 3 跳转 3D 聚焦时平滑归零回顶
    const contentScrollRef = React.useRef<HTMLDivElement>(null);

    React.useEffect(() => {
        if (contentScrollRef.current) {
            contentScrollRef.current.scrollTo({ top: 0, behavior: 'smooth' });
        }
    }, [activeTab]);

    // 自动滚动构象选择器以确保选中项可见
    useEffect(() => {
        if (poseSwitcherRef.current) {
            const container = poseSwitcherRef.current;
            const activeItem = container.children[selectedPoseIndex] as HTMLElement;
            if (activeItem) {
                const containerWidth = container.offsetWidth;
                const itemOffsetLeft = activeItem.offsetLeft;
                const itemWidth = activeItem.offsetWidth;

                // 计算居中滚动位置
                const scrollPos = itemOffsetLeft - (containerWidth / 2) + (itemWidth / 2);
                container.scrollTo({
                    left: scrollPos,
                    behavior: 'smooth'
                });
            }
        }
    }, [selectedPoseIndex]);
    const [isPdfDownloading, setIsPdfDownloading] = useState(false);
    const [ghostMode, setGhostMode] = useState(false);
    // 相似化合物：选中展开的卡片索引
    const [selectedCompoundIdx, setSelectedCompoundIdx] = useState<number | null>(null);

    // ── 懒加载重型分析字段(pharmacophore/propka/similar_compounds) ──
    const [details, setDetails] = useState<{ pharmacophore: any; propka_analysis: any; similar_compounds_analysis: any } | null>(null);
    const [detailsLoading, setDetailsLoading] = useState(false);
    const [detailsFetched, setDetailsFetched] = useState<string | null>(null); // 缓存 task_id

    // 获取懒加载详情
    useEffect(() => {
        // 包括 overview 在内的常用 tab 都可以触发（为了渲染底部的相似化合物）
        const heavyTabs: TabType[] = ['overview', 'poses', 'validation'];
        if (!result?.task_id) return;
        if (!heavyTabs.includes(activeTab)) return;
        if (detailsFetched === result.task_id) return; // 已请求过，命中缓存
        if (detailsLoading) return;

        setDetailsLoading(true);
        import('@/lib/api').then(({ getResultDetails }) => {
            getResultDetails(result.task_id)
                .then((data) => {
                    setDetails(data);
                    setDetailsFetched(result.task_id);
                })
                .catch((e) => console.warn('懒加载详情失败:', e))
                .finally(() => setDetailsLoading(false));
        });
    }, [activeTab, result?.task_id]);

    // 重置懒加载缓存（任务切换时）
    useEffect(() => {
        setDetails(null);
        setDetailsFetched(null);
    }, [result?.task_id]);

    const handleExport = async (format: 'json' | 'csv' | 'excel' | 'sdf' | 'pdb' | 'pml' | 'zip') => {
        if (!result) return;
        try {
            await exportDockingResults(result.task_id, format);
            setShowExportMenu(false);
        } catch (error) {
            console.error('Export failed:', error);
            // Optionally show toast/alert
            alert("导出失败，请重试");
        }
    };

    // 将懒加载的详情合并到 result（字段为 null 时才覆盖，避免覆盖首次响应中已有的数据）
    const mergedResult = React.useMemo(() => {
        if (!result) return result;
        if (!details) return result;
        return {
            ...result,
            pharmacophore: result.pharmacophore ?? details.pharmacophore,
            propka_analysis: result.propka_analysis ?? details.propka_analysis,
            similar_compounds_analysis:
                (result.similar_compounds_analysis as any)?.status === 'lazy'
                    ? details.similar_compounds_analysis
                    : result.similar_compounds_analysis,
        };
    }, [result, details]);

    const parsedData = useParsedDockingData(mergedResult ?? result);
    const candidateKeyOf = (pose: any): string =>
        candidateIdOf(pose) ?? displayCandidateIdOf(pose) ?? `pose-${pose?.mode}`;

    // 按稳定 candidate_id 选择默认展示构象，避免跨微状态混排误选
    useEffect(() => {
        const poses = parsedData.parsedPoses;
        const taskResult = result;
        if (!taskResult?.task_id || poses.length === 0) {
            setSelectedCandidateId(null);
            return;
        }
        setSelectedCandidateId(prev => {
            if (prev && poses.some(p => candidateKeyOf(p) === prev)) return prev;
            const primary = (taskResult.research_decision as any)?.primary_candidate_id;
            if (primary) {
                const match = poses.find(p => candidateIdOf(p) === primary);
                if (match) return candidateKeyOf(match);
            }
            const delivery = (taskResult.research_decision as any)?.delivery_candidate_id;
            if (delivery) {
                const match = poses.find(p => candidateIdOf(p) === delivery);
                if (match) return candidateKeyOf(match);
            }
            const firstHypothesisPrimary = ((taskResult.research_decision as any)?.research_hypotheses_by_state
                ?.hypotheses ?? []).map((h: any) => h?.primary_candidate_id).find(Boolean);
            if (firstHypothesisPrimary) {
                const match = poses.find(p => candidateIdOf(p) === firstHypothesisPrimary);
                if (match) return candidateKeyOf(match);
            }
            return candidateKeyOf(poses[0]);
        });
    }, [result?.task_id, (result?.research_decision as any)?.decision_id, parsedData.parsedPoses.length]);

    if (!isOpen || !result) return null;

    const posesArray = parsedData.parsedPoses;
    const currentIndex = selectedCandidateId
        ? posesArray.findIndex(p => candidateKeyOf(p) === selectedCandidateId)
        : 0;
    const currentPose = currentIndex >= 0 ? posesArray[currentIndex] : null;
    const pocketSummary = (mergedResult ?? result).multi_pocket_summary;
    const pocketDecision = pocketSummary?.formal_decision;
    const failedPockets = pocketSummary?.calls?.filter(call => call.failure_reason) ?? [];
    const candidateMissing = Boolean(selectedCandidateId) && currentIndex < 0;
    const bestAffinity = (mergedResult ?? result).best_affinity ?? (posesArray.length > 0 ? posesArray[0].affinity : null);
    // Deprecated alias for legacy tabs; candidate-bound tabs use currentPose.
    const bestPose = currentPose;

    // 获取对接模式相关参数
    const config = (mergedResult ?? result).docking_config as any || {};
    const isConsensus = config.consensus_mode === true || config.consensus_mode === 1;
    const numReplicates = Number(config.num_replicates) || 1;
    const isRepetitive = numReplicates > 1;

    // 对接排序分不能推导实验结合强弱；保留该兼容对象仅供旧组件接口使用。
    const getBindingPotential = (affinity: number | null) => {
        return {
            level: affinity === null ? '未评估' : '协议内排序分',
            color: 'gray',
            description: 'Vina/Vinardo 分数不能判定实验结合强弱或换算 Ki/Kd。',
        };
    };

    // 根据对接模式动态确定可靠性指标标签
    // - 共识对接 (consensus_mode): 显示 "共识一致性"
    // - 三轮对接 (num_replicates > 1): 显示 "采样置信度"
    // - 单次对接: 不显示此指标
    const getDockingModeInfo = () => {
        const config = (mergedResult ?? result).docking_config || {};
        // 从 currentPose 的 interaction_summary 检测共识信息
        const summary = typeof currentPose?.interaction_summary === 'string'
            ? (() => { try { return JSON.parse(currentPose.interaction_summary); } catch { return null; } })()
            : currentPose?.interaction_summary;
        const hasConsensusInfo = summary?.consensus?.level !== undefined;

        if (config.docking_mode === 'crossval') {
            return {
                label: '跨方法构象一致性',
                tooltip: 'Vina/Vinardo 相关评分器基础协议与 DiffDock 独立采样的 receptor-frame 姿势比较。',
                show: true
            };
        } else if (config.consensus_mode || hasConsensusInfo) {
            return {
                label: '内部采样一致性',
                tooltip: 'Vina 与 Vinardo 是相关评分函数；一致性仅反映协议内稳健性。',
                show: true
            };
        } else if ((config as any).num_replicates > 1) {
            return {
                label: '重复采样覆盖',
                tooltip: '主导 receptor-frame 构象簇覆盖的重复运行比例，不是正确率。',
                show: true
            };
        } else {
            // 如果有 reliability_score 但不知道模式，仍显示
            return {
                label: '结构簇覆盖',
                tooltip: '单次探索性任务的结构簇描述，不是可靠性概率。',
                show: currentPose?.reliability_score !== undefined
            };
        }
    };
    const dockingModeInfo = getDockingModeInfo();


    const bindingPotential = getBindingPotential(bestAffinity);

    // 兼容字段：明确作为未校准启发式质量分，不作为证据门控或 Top-1 主键。
    const calculatePoseReliability = (pose: Pose | null, _allPoses: Pose[]) => {
        if (!pose) return { total: 0 };
        // 优先使用 composite_score（来自 scientific_scorer）
        let summary: any = null;
        try {
            summary = typeof pose.interaction_summary === 'string'
                ? JSON.parse(pose.interaction_summary)
                : pose.interaction_summary;
        } catch { }
        const compositeScore = summary?.composite_score;
        if (compositeScore != null) {
            return { total: Math.round(compositeScore) };
        }
        // 回退到 reliability_score × 100
        return { total: Math.round((pose.reliability_score ?? 0) * 100) };
    };

    const mutationPool = (mergedResult ?? result).mutagenesis_plan?.candidates ?? [];
    const eligibleMutationCount = mutationPool.length;

    // 五个核心主Tab（将原质量与可信度核心指标收敛至研究结论与方法报告）
    const tabs: { id: TabType; label: string; icon: string }[] = [
        { id: 'overview', label: pick('研究结论', 'Research Summary'), icon: '📊' },
        { id: 'interactions', label: pick('结合姿态与互作', '3D Pose & Interactions'), icon: '🧩' },
        { id: 'validation', label: `${pick('定点突变与优化', 'Mutagenesis & SAR')}${eligibleMutationCount > 0 ? ` (${eligibleMutationCount})` : ''}`, icon: '🧪' },
        { id: 'poses', label: `${pick('候选与化学态', 'Candidates & States')} (${posesArray.length})`, icon: '🧬' },
        { id: 'config', label: pick('方法与科研报告', 'Methods & Reports'), icon: '⚙️' },
    ];

    const onFocusResidueIn3D = (residueId: string) => {
        if (!residueId) return;
        if (typeof window !== 'undefined') {
            (window as any).__agrodockFocusResidue = residueId;
        }
        setActiveTab('interactions');
        window.setTimeout(() => {
            window.dispatchEvent(new CustomEvent('agrodock:focus-residue', { detail: { residueId } }));
        }, 160);
    };

    // ===== 共用 Tab Base Props =====
    const tabBaseProps = {
        result: mergedResult ?? result,
        posesArray,
        currentPose: currentPose as ParsedPose,
        bestPose,
        bestAffinity,
        isConsensus,
        isRepetitive,
        numReplicates,
        bindingPotential,
        dockingModeInfo,
        calculatePoseReliability,
        allSeeds: parsedData.allSeeds,
        selectedCandidateId,
        onSelectCandidate: (candidateId: string) => {
            setSelectedCandidateId(candidateId);
            const index = posesArray.findIndex(p => candidateKeyOf(p) === candidateId);
            if (index >= 0) setSelectedPoseIndex(index);
        },
        candidateIdOf: (pose: ParsedPose) => candidateKeyOf(pose),
        chemicalStateIdOf: (pose: ParsedPose) => chemicalStateIdOf(pose),
        stateRoleOf: (pose: ParsedPose) => stateRoleOf(pose, (mergedResult ?? result).research_decision),
        onFocusResidueIn3D,
    };

    return (
        <div
            className={`fixed inset-0 z-[180] flex items-center justify-center bg-black/60 backdrop-blur-sm ${isFullscreen ? 'p-0' : 'p-4'}`}
            onClick={onClose}
        >
            <div
                className={`relative z-10 w-full flex flex-col bg-white shadow-2xl overflow-hidden ${isFullscreen ? 'h-full max-w-none max-h-none rounded-none' : 'max-w-7xl h-[92vh] rounded-2xl'}`}
                onClick={(e) => e.stopPropagation()}
            >
                {/* 头部 */}
                <div className="shrink-0 relative z-[60] flex items-center justify-between px-6 py-4 border-b border-gray-100 bg-gradient-to-r from-green-50 to-emerald-50">
                    <h2 className="text-xl font-bold text-gray-900 flex items-center gap-3">
                        <span className="w-1.5 h-7 bg-gradient-to-b from-green-500 to-emerald-600 rounded-full"></span>
                        {pick('对接分析结果详情', 'Docking Result Details')}
                    </h2>

                    <div className="flex items-center gap-3">
                        <button
                            type="button"
                            onClick={() => {
                                const next = !isFullscreen;
                                setIsFullscreen(next);
                                setTimeout(() => window.dispatchEvent(new Event('agrodock:fit-view')), 350);
                            }}
                            title={isFullscreen ? pick('退出全屏工作区', 'Exit fullscreen') : pick('全屏工作区', 'Fullscreen workspace')}
                            className="flex items-center gap-2 px-3 py-1.5 bg-white border border-slate-200 text-slate-700 rounded-lg hover:bg-slate-50 transition-colors text-sm font-medium shadow-sm"
                        >
                            <span>{isFullscreen ? '⤡' : '⛶'}</span> {isFullscreen ? pick('退出全屏', 'Exit') : pick('全屏', 'Fullscreen')}
                        </button>
                        {/* 单一导出入口 */}
                        <div className="relative z-50">
                            <button
                                onClick={() => setShowExportMenu(!showExportMenu)}
                                className="flex items-center gap-2 px-3 py-1.5 bg-white border border-green-200 text-green-700 rounded-lg hover:bg-green-50 transition-colors text-sm font-medium shadow-sm"
                            >
                                <span>📥</span> {pick('导出结果', 'Export')}
                                <svg className={`w-4 h-4 transition-transform ${showExportMenu ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                                </svg>
                            </button>

                            {showExportMenu && (
                                <>
                                    <div className="fixed inset-0 z-40" onClick={() => setShowExportMenu(false)}></div>
                                    <div className="absolute right-0 mt-2 w-60 bg-white rounded-lg shadow-xl border border-gray-100 z-50 py-1 overflow-hidden">
                                        <div className="px-3 py-2 text-xs font-semibold text-gray-400 bg-gray-50 border-b border-gray-100">
                                            {pick('选择导出格式', 'Export Format')}
                                        </div>
                                        <button onClick={() => handleExport('zip')} className="w-full text-left px-4 py-3 text-sm font-bold text-gray-800 hover:bg-green-50 hover:text-green-700 flex items-center gap-2 border-b border-gray-100">
                                            📦 {pick('TOP1 验证包 (ZIP)', 'Top-1 Bundle (ZIP)')} <span className="text-xs font-normal text-gray-400 ml-auto">{pick('推荐', 'Recommended')}</span>
                                        </button>
                                        <button onClick={() => handleExport('excel')} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-green-50 hover:text-green-700 flex items-center gap-2">
                                            📊 CSV / Excel
                                        </button>
                                        <button onClick={() => handleExport('sdf')} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-green-50 hover:text-green-700 flex items-center gap-2">
                                            🧪 SDF (Structure)
                                        </button>
                                        <button onClick={() => handleExport('json')} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-green-50 hover:text-green-700 flex items-center gap-2">
                                            📝 JSON Data
                                        </button>
                                        <button onClick={() => handleExport('pdb')} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-green-50 hover:text-green-700 flex items-center gap-2">
                                            🧬 {pick('TOP1 受体–配体复合体 (PDB)', 'Top-1 Complex (PDB)')}
                                        </button>
                                        <button onClick={() => handleExport('pml')} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-green-50 hover:text-green-700 flex items-center gap-2">
                                            🔬 {pick('PyMOL 出版级脚本 (.PML)', 'PyMOL Publication Script (.PML)')}
                                        </button>
                                        <div className="border-t border-gray-100 my-1"></div>
                                        <button
                                            onClick={async (e) => {
                                                e.stopPropagation();
                                                if (!onExportPdf) return;
                                                try {
                                                    setIsPdfDownloading(true);
                                                    await onExportPdf(selectedCandidateId ?? undefined);
                                                    setShowExportMenu(false);
                                                } catch (err) {
                                                    console.error(err);
                                                    alert(pick('PDF 生成失败，请重试', 'PDF generation failed'));
                                                } finally {
                                                    setIsPdfDownloading(false);
                                                }
                                            }}
                                            disabled={isPdfDownloading}
                                            className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-blue-50 hover:text-blue-700 flex items-center gap-2 disabled:bg-gray-50 disabled:text-gray-400 disabled:cursor-wait"
                                        >
                                            {isPdfDownloading ? (
                                                <>
                                                    <svg className="animate-spin h-4 w-4 text-blue-500" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                                                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                                                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                                                    </svg>
                                                    {pick('正在生成 PDF...', 'Generating PDF...')}
                                                </>
                                            ) : (
                                                <>📄 {pick('PDF 报告', 'PDF Report')}</>
                                            )}
                                        </button>
                                        <button onClick={() => { onExportHtml && onExportHtml(selectedCandidateId ?? undefined); setShowExportMenu(false); }} className="w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-blue-50 hover:text-blue-700 flex items-center gap-2">
                                            🌐 {pick('HTML 报告', 'HTML Report')}
                                        </button>
                                    </div>
                                </>
                            )}
                        </div>

                        <button
                            onClick={onClose}
                            className="p-2 text-gray-400 hover:text-gray-600 hover:bg-gray-100 rounded-full transition-colors"
                        >
                            <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                            </svg>
                        </button>
                    </div>
                </div>

                {pocketSummary?.mode === 'native_two_call' && (
                    <div className="flex flex-wrap items-center gap-2 border-b border-slate-100 px-6 py-2 text-sm">
                        {pocketDecision?.primary_candidate_id && (
                            <button type="button" className="rounded-md border border-blue-300 px-3 py-1 text-blue-800"
                                onClick={() => {
                                    tabBaseProps.onSelectCandidate(pocketDecision.primary_candidate_id!);
                                    setActiveTab('interactions');
                                }}>{pick('查看正式位点', 'Inspect Formal Site')}</button>
                        )}
                        {pocketDecision?.alternate_candidate_id && (
                            <button type="button" className="rounded-md border border-slate-300 px-3 py-1 text-slate-800"
                                onClick={() => {
                                    tabBaseProps.onSelectCandidate(pocketDecision.alternate_candidate_id!);
                                    setActiveTab('interactions');
                                }}>{pick('查看备选位点', 'Inspect Alternate Site')}</button>
                        )}
                        {failedPockets.length > 0 && <span className="text-amber-800">{failedPockets.map(call => {
                            const reason: Record<string, string> = {
                                engine_timeout: pick('引擎超时', 'Engine timeout'),
                                engine_failed: pick('引擎执行失败', 'Engine execution failed'),
                                no_qualified_pose: pick('无合格姿态', 'No qualified pose'),
                                pocket_artifact_io_error: pick('结果保存失败', 'Artifact write error'),
                                pocket_receipt_unreadable: pick('运行记录不可读', 'Receipt unreadable'),
                            };
                            return `${call.pocket_id.toUpperCase()} ${reason[call.failure_reason ?? ''] ?? pick('运行未完成', 'Incomplete run')}`;
                        }).join(' · ')}</span>}
                        {pocketSummary.bundle_status === 'retryable' && (
                            <a className="text-blue-700 underline" href={`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}`}>{pick('重试下载科研包', 'Retry Research Bundle')}</a>
                        )}
                    </div>
                )}

                {/* 选项卡导航（固定顶层不被 3D 画布遮挡） */}
                <div className="shrink-0 relative z-30 flex gap-1.5 px-6 pt-3 border-b border-gray-200 bg-gray-50/95 overflow-x-auto overflow-y-hidden">
                    {tabs.map((tab) => (
                        <button
                            key={tab.id}
                            onClick={(event) => {
                                setActiveTab(tab.id as any);
                                event.currentTarget.scrollIntoView({ inline: 'nearest', block: 'nearest' });
                            }}
                            className={`px-5 py-3 text-sm font-bold rounded-t-xl transition-all flex items-center gap-2 border-b-2 whitespace-nowrap shrink-0 ${activeTab === tab.id
                                ? 'bg-white text-emerald-700 border-emerald-600 shadow-[0_-4px_12px_rgba(0,0,0,0.03)]'
                                : 'text-slate-600 border-transparent hover:text-slate-900 hover:bg-white/70'
                                }`}
                        >
                            <span className="text-base">{tab.icon}</span>
                            {tab.label}
                        </button>
                    ))}
                </div>

                {/* 内容区（隔离 z-0 层叠上下文） */}
                <div ref={contentScrollRef} className="flex-1 min-h-0 overflow-y-auto p-6 relative z-0 isolate">

                    {!currentPose ? (
                        <section className="rounded-2xl border border-rose-200 bg-rose-50 p-5">
                            <h3 className="font-black text-rose-900">{pick('当前候选不可用', 'Active Candidate Unavailable')}</h3>
                            <p className="text-sm text-rose-800 mt-2">
                                {isEn ? (
                                    <>
                                        Requested candidate_id <code className="font-mono break-all">{selectedCandidateId ?? '—'}</code> is missing from this task output. No silent fallback to another pose is performed.
                                    </>
                                ) : (
                                    <>
                                        请求的 candidate_id <code className="font-mono break-all">{selectedCandidateId ?? '—'}</code>
                                        不在本次结果中。系统不会回退到全池最低分或另一个姿态。
                                    </>
                                )}
                            </p>
                            <button
                                type="button"
                                onClick={() => {
                                    const first = posesArray[0];
                                    if (first) {
                                        setSelectedCandidateId(candidateKeyOf(first));
                                        setSelectedPoseIndex(0);
                                    }
                                }}
                                className="mt-3 px-3 py-2 rounded-lg bg-rose-700 text-white text-xs font-black"
                            >
                                {pick('返回首个可用候选', 'Return to First Available Candidate')}
                            </button>
                        </section>
                    ) : (<>
                    {/* ==================== Tab 内容路由 ==================== */}
                    {activeTab === 'overview' && (
                        <OverviewTab
                            {...tabBaseProps}
                            section="conclusion"
                            selectedPoseIndex={selectedPoseIndex}
                            setSelectedPoseIndex={setSelectedPoseIndex}
                            ghostMode={ghostMode}
                            setGhostMode={setGhostMode}
                            selectedCompoundIdx={selectedCompoundIdx}
                            setSelectedCompoundIdx={setSelectedCompoundIdx}
                            viewerRef={viewerRef}
                            poseSwitcherRef={poseSwitcherRef}
                            onViewPose={onViewPose}
                            setActiveTab={setActiveTab}
                        />
                    )}
                    {activeTab === 'interactions' && (
                        <OverviewTab
                            {...tabBaseProps}
                            section="interactions"
                            selectedPoseIndex={selectedPoseIndex}
                            setSelectedPoseIndex={setSelectedPoseIndex}
                            ghostMode={ghostMode}
                            setGhostMode={setGhostMode}
                            selectedCompoundIdx={selectedCompoundIdx}
                            setSelectedCompoundIdx={setSelectedCompoundIdx}
                            onViewPose={onViewPose}
                            viewerRef={viewerRef}
                            poseSwitcherRef={poseSwitcherRef}
                            setActiveTab={setActiveTab}
                        />
                    )}

                    {activeTab === 'poses' && (
                        <PosesTab
                            {...tabBaseProps}
                            onViewPose={(pose) => {
                                const cid = candidateKeyOf(pose);
                                if (cid) tabBaseProps.onSelectCandidate(cid);
                                setActiveTab('interactions');
                                onViewPose?.(pose);
                            }}
                        />
                    )}
                    {activeTab === 'validation' && (
                        <ValidationTab {...tabBaseProps} />
                    )}
                    {activeTab === 'config' && (
                        <ConfigTab
                            {...tabBaseProps}
                            onExportPdf={onExportPdf}
                            onExportHtml={onExportHtml}
                            isPdfDownloading={isPdfDownloading}
                            setIsPdfDownloading={setIsPdfDownloading}
                            onClose={onClose}
                        />
                    )}
                    </>)}
                </div>
                {/* 底部操作栏 */}
                <div className="flex items-center justify-end px-6 py-4 border-t border-gray-100 bg-gray-50/50 rounded-b-2xl gap-3">

                    <button
                        onClick={onClose}
                        className="px-4 py-2 bg-white border border-gray-200 text-gray-700 font-bold rounded-lg hover:bg-gray-50 hover:border-gray-300 transition-all shadow-sm active:scale-95 text-sm"
                    >
                        {pick('关闭', 'Close')}
                    </button>
                </div>
            </div>
        </div>
    );
}
