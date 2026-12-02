'use client';

import React from 'react';
import { DockingResult } from '@/lib/api';
import TaskStatus from './TaskStatus';
import { X, ExternalLink, LayoutPanelLeft, StopCircle } from 'lucide-react';
import { useI18n } from '@/lib/i18n';

interface DockingStatusModalProps {
    isOpen: boolean;
    onClose: () => void;
    result: DockingResult | null;
    isLoading: boolean;
    onViewResults: () => void;
    onCancelTask?: (taskId: string) => Promise<void> | void;
    isCancelling?: boolean;
}

export default function DockingStatusModal({
    isOpen,
    onClose,
    result,
    isLoading,
    onViewResults,
    onCancelTask,
    isCancelling = false,
}: DockingStatusModalProps) {
    const { pick } = useI18n();
    if (!isOpen) return null;

    const isCompleted = result?.status === 'completed';
    const isCancelled = result?.status === 'cancelled';
    const isFailed = !isCancelled && result?.status === 'failed';
    const isRunningNow = Boolean(result?.task_id) && !isCompleted && !isFailed && !isCancelled;
    const noQualifiedPose = isCompleted && result?.success === false;
    const exportPending = result?.multi_pocket_summary?.bundle_status === 'retryable';

    return (
        <div className="fixed inset-0 z-[200] flex items-center justify-center p-4">
            {/* Backdrop */}
            <div
                className="absolute inset-0 z-0 bg-gray-900/60 backdrop-blur-sm transition-opacity animate-fade-in"
                onClick={onClose}
            />

            {/* Modal Content */}
            <div className="relative z-10 bg-white rounded-2xl shadow-2xl w-full max-w-xl overflow-hidden animate-modal-in">
                {/* Header */}
                <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                    <div className="flex items-center gap-2.5">
                        <div className="p-2 bg-emerald-100 rounded-lg text-emerald-700">
                            <LayoutPanelLeft className="w-5 h-5" />
                        </div>
                        <div>
                            <h2 className="text-base font-bold text-gray-900">{pick('AgroDock 实时任务执行看板', 'AgroDock Live Task Monitor')}</h2>
                            <p className="text-xs text-gray-500">{pick('透明跟踪各计算阶段与审计进度，可随时切入后台运行', 'Track docking stages & physical audits in real time, or minimize to background')}</p>
                        </div>
                    </div>
                    <button
                        onClick={onClose}
                        className="p-2 hover:bg-gray-100 rounded-full transition-colors text-gray-400 hover:text-gray-600"
                    >
                        <X className="w-5 h-5" />
                    </button>
                </div>

                {/* Body */}
                <div className="p-6">
                    <TaskStatus result={result} isLoading={isLoading} />

                    {(isCompleted || isFailed || isCancelled) && (
                        <div className="mt-4 p-4 rounded-xl bg-gray-50 border border-gray-100 text-sm text-gray-600">
                            {isCancelled ? (
                                <p className="flex items-center gap-2 leading-relaxed text-amber-800">
                                    <span className="text-amber-500 font-bold">●</span>
                                    {pick('任务已由用户主动中止。您可以重新调整档位或参数后再次提交运行。', 'Task cancelled by user. Adjust tier or parameters and resubmit when ready.')}
                                </p>
                            ) : noQualifiedPose ? (
                                <p className="text-amber-800">{pick('搜索已结束。当前输入和搜索条件下未找到通过质量检查的姿态。可查看失败原因。', 'Search finished. No pose passed quality gates under current inputs; inspect failure diagnostics.')}</p>
                            ) : exportPending ? (
                                <p className="text-amber-800">{pick('合格姿态已保存。打开结果后可重试下载科研包。', 'Qualified pose saved. Open results to retry bundle download.')}</p>
                            ) : isCompleted ? (
                                <p className="flex items-center gap-2 leading-relaxed">
                                    <span className="text-green-500 font-bold">●</span>
                                    {pick('计算与结果归档已完成。请查看科研决策、构象验证和相互作用分析。', 'Computation & archiving finished. Inspect decision gates, PoseBusters checks, and interactions.')}
                                </p>
                            ) : (
                                <p className="flex items-center gap-2 leading-relaxed">
                                    <span className="text-red-500 font-bold">●</span>
                                    {pick('本次计算未成功完成。请根据错误记录及可用的失败分析报告定位原因后调整输入或计算条件。', 'Task failed. Inspect error logs and diagnostics before adjusting inputs or tier.')}
                                </p>
                            )}
                        </div>
                    )}
                </div>

                {/* Footer */}
                <div className="px-6 py-4 border-t border-gray-100 bg-gray-50/50 flex items-center justify-between gap-3">
                    <div>
                        {isRunningNow && onCancelTask && result?.task_id && (
                            <button
                                type="button"
                                disabled={isCancelling}
                                onClick={() => void onCancelTask(result.task_id)}
                                className="px-3.5 py-2 border border-rose-200 bg-rose-50 text-rose-700 font-semibold rounded-lg hover:bg-rose-100 hover:border-rose-300 transition-all text-sm flex items-center gap-1.5 disabled:opacity-50"
                            >
                                <StopCircle className="w-4 h-4" />
                                {isCancelling ? pick('正在中止...', 'Cancelling...') : pick('中止任务', 'Cancel Task')}
                            </button>
                        )}
                    </div>

                    <div className="flex items-center gap-3">
                        <button
                            onClick={onClose}
                            className="px-4 py-2 border border-gray-200 text-gray-600 font-semibold rounded-lg hover:bg-white hover:border-gray-300 transition-all active:scale-95 text-sm"
                        >
                            {isCompleted || isFailed || isCancelled ? pick('关闭', 'Close') : pick('后台运行', 'Run in Background')}
                        </button>

                        {isCompleted && (
                            <button
                                onClick={onViewResults}
                                className="px-5 py-2 bg-gradient-to-r from-green-600 to-emerald-600 text-white font-bold rounded-lg shadow-md hover:shadow-lg hover:scale-[1.02] transition-all active:scale-95 text-sm flex items-center gap-2"
                            >
                                <ExternalLink className="w-4 h-4" />
                                {pick('查看对接详情', 'View Docking Results')}
                            </button>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
}
