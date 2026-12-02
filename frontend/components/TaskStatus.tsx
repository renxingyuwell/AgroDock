import { DockingResult, API_BASE_URL } from '@/lib/api';
import { Loader2, CheckCircle2, XCircle, Clock, ChevronRight, Server } from 'lucide-react';
import { useEffect, useState, useRef } from 'react';
import { useI18n } from '@/lib/i18n';

function localizeSseText(text: string, isEn: boolean): string {
  if (!isEn || !text) return text;
  const exactMap: Record<string, string> = {
    '执行中': 'Running',
    '正在执行': 'Running',
    '结构准备': 'Structure Preparation',
    '准备受体': 'Preparing Receptor',
    '准备配体': 'Preparing Ligand',
    '口袋定位': 'Pocket Detection',
    '构象检索': 'Pose Search',
    '多盒物理对接': 'Multi-Box Physics Docking',
    '共折叠采样': 'Co-Folding Sampling',
    '合规审计': 'Physical Compliance Audit',
    '互作与报告': 'Interactions & Report',
    '完成': 'Completed',
  };
  if (exactMap[text.trim()]) return exactMap[text.trim()];
  const patterns: Array<[RegExp, string]> = [
    [/正在准备受体.*/, 'Preparing receptor protonation and heteroatoms...'],
    [/正在准备配体.*/, 'Generating ligand microstates & 3D conformers...'],
    [/正在执行多盒.*/, 'Running multi-box physics docking search...'],
    [/正在执行.*共折叠.*/, 'Running AI co-folding complex prediction...'],
    [/正在进行.*PoseBusters.*/i, 'Running PoseBusters stereochemical validation...'],
    [/正在分析.*互作.*/, 'Analyzing protein-ligand non-covalent & metal interactions...'],
    [/正在生成.*报告.*/, 'Packaging provenance and scientific report...'],
    [/初始化算力资源.*/, 'Initializing compute resources...'],
    [/排队中.*/, 'Queued for execution...'],
    [/完成.*/, 'Step completed.'],
  ];
  for (const [re, replacement] of patterns) {
    if (re.test(text)) return replacement;
  }
  return /[\u4e00-\u9fff]/.test(text) ? 'Executing docking pipeline stage...' : text;
}

interface TaskStatusProps {
  result: DockingResult | null;
  isLoading: boolean;
}

interface SSEProgress {
  task_id: string;
  stage: string;
  stage_name: string;
  progress: number;
  sub_progress: string;
  elapsed_seconds: number;
  elapsed_formatted: string;
  remaining_seconds: number | null;
  remaining_formatted: string;
  message: string;
  error: string | null;
  total_sub_steps: number | null;
  current_sub_step: number;
  docking_config: {
    consensus_mode: boolean;
    num_conformers: number;
    num_replicates: number;
    scoring_function: string;
    adaptive_box: boolean;
    exhaustiveness: number;
  } | null;
  updated_at: string;
}

export default function TaskStatus({ result, isLoading }: TaskStatusProps) {
  const { isEn, pick } = useI18n();
  // SSE 实时进度
  const [sseProgress, setSseProgress] = useState<SSEProgress | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const eventSourceRef = useRef<EventSource | null>(null);

  // 真实阶段时间线：记录后端实际报告过的阶段（不模拟任何进度）
  const [stageTimeline, setStageTimeline] = useState<string[]>([]);
  const [stageLogs, setStageLogs] = useState<Array<{ time: string; stage: string; msg: string }>>([]);
  const [showLogs, setShowLogs] = useState(false);

  // 连接 SSE
  useEffect(() => {
    // 只有在任务进行中时才连接 SSE
    if (!result || result.status === 'completed' || result.status === 'failed' || result.status === 'cancelled') {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }
      return;
    }

    const taskId = result.task_id;
    if (!taskId) return;

    const sseUrl = `${API_BASE_URL}/progress/${taskId}`;

    const eventSource = new EventSource(sseUrl);
    eventSourceRef.current = eventSource;

    eventSource.onopen = () => {
      setIsConnected(true);
    };

    eventSource.addEventListener('progress', (event) => {
      try {
        const data: SSEProgress = JSON.parse(event.data);
        setSseProgress(data);
        if (data.stage_name) {
          setStageTimeline(prev => prev.includes(data.stage_name) ? prev : [...prev, data.stage_name]);
        }
        if (data.message || data.stage_name) {
          const ts = new Date().toLocaleTimeString(isEn ? 'en-US' : 'zh-CN', { hour12: false });
          const stg = String(data.stage_name || data.stage || 'Running');
          const msg = String(data.message || stg);
          setStageLogs(prev => {
            const last = prev[prev.length - 1];
            if (last && last.msg === msg && last.stage === stg) return prev;
            return [...prev.slice(-24), { time: ts, stage: stg, msg }];
          });
        }
      } catch (e) {
        console.error('[SSE] Parse error:', e);
      }
    });

    eventSource.addEventListener('complete', (event) => {
      try {
        const data: SSEProgress = JSON.parse(event.data);
        setSseProgress(data);
        eventSource.close();
        setIsConnected(false);
      } catch (e) {
        console.error('[SSE] Parse error:', e);
      }
    });

    eventSource.onerror = (err) => {
      console.error('[SSE] Error:', err);
      setIsConnected(false);
      // 自动重连会由 EventSource 处理
    };

    return () => {
      eventSource.close();
      eventSourceRef.current = null;
    };
  }, [result?.task_id, result?.status]);

  // 清理 SSE 进度当任务完成
  useEffect(() => {
    if (result?.status === 'completed' || result?.status === 'failed' || result?.status === 'cancelled') {
      setSseProgress(null);
      setStageTimeline([]);
    }
  }, [result?.status]);

  const isProcessing = result ? (result.status === 'processing' || result.status === 'queued') : false;

  // 断线提示：显示最后真实进展与同步状态，不把任务标为失败
  const [syncLost, setSyncLost] = useState(false);
  useEffect(() => {
    if (!isProcessing || isConnected) { setSyncLost(false); return; }
    const timer = setTimeout(() => setSyncLost(true), 8000);
    return () => clearTimeout(timer);
  }, [isProcessing, isConnected]);

  if (isLoading && !result) {
    return (
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-6">
        <div className="flex items-center space-x-4">
          <div className="relative">
            <div className="absolute inset-0 bg-blue-100 rounded-full animate-ping opacity-75"></div>
            <div className="relative bg-blue-50 p-2 rounded-full">
              <Loader2 className="h-6 w-6 text-blue-600 animate-spin" />
            </div>
          </div>
          <div className="flex-1 space-y-2">
            <div className="h-4 bg-gray-100 rounded w-1/3 animate-pulse"></div>
            <div className="h-2 bg-gray-100 rounded w-full"></div>
          </div>
        </div>
      </div>
    );
  }

  if (!result) {
    return null;
  }

  const isCancelled = result.status === 'cancelled';
  const isSuccess = result.status === 'completed' && result.success;
  const isFailed = !isCancelled && (result.status === 'failed' || (result.status === 'completed' && !result.success));

  // 只有后端报告了真实 progress 才显示百分比；没有可靠分母时用活动提示，不编造数字
  const hasRealProgress = typeof sseProgress?.progress === 'number';
  const displayProgress = hasRealProgress ? (sseProgress?.progress as number) : (isProcessing ? null : 100);
  const rawStage = sseProgress?.stage_name || '';
  const displayStage = rawStage
    ? localizeSseText(rawStage, isEn)
    : (isProcessing ? pick('正在执行', 'Running') : '');
  const displayMessage = sseProgress?.message ? localizeSseText(sseProgress.message, isEn) : '';

  // 计算运行时长
  const getDuration = () => {
    if (sseProgress?.elapsed_formatted) {
      return sseProgress.elapsed_formatted;
    }
    if (result.created_at && result.completed_at) {
      const start = new Date(result.created_at).getTime();
      const end = new Date(result.completed_at).getTime();
      const diff = Math.round((end - start) / 1000);
      const mins = Math.floor(diff / 60);
      const secs = diff % 60;
      return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
    }
    return null;
  };

  // 预估剩余时间
  const getRemainingTime = () => {
    if (sseProgress?.remaining_formatted && sseProgress.remaining_formatted !== '--:--') {
      return sseProgress.remaining_formatted;
    }
    return null;
  };

  return (
    <div className={`rounded-xl border shadow-sm overflow-hidden transition-all duration-300 ${isSuccess ? 'bg-white border-green-100 ring-1 ring-green-50' :
      isFailed ? 'bg-white border-red-100 ring-1 ring-red-50' :
        'bg-white border-blue-100 ring-1 ring-blue-50'
      }`}>
      {/* 顶部状态条 */}
      <div className={`h-1 w-full ${isSuccess ? 'bg-gradient-to-r from-green-400 to-emerald-500' :
        isFailed ? 'bg-gradient-to-r from-red-400 to-red-500' :
          'bg-blue-500'
        }`} />

      <div className="p-5">
        <div className="flex items-start justify-between">
          <div className="flex gap-4">
            <div className={`mt-0.5 p-2 rounded-full flex-shrink-0 ${isSuccess ? 'bg-green-50 text-green-600' :
              isFailed ? 'bg-red-50 text-red-600' :
                'bg-blue-50 text-blue-600'
              }`}>
              {isSuccess ? <CheckCircle2 className="h-5 w-5" /> :
                isFailed ? <XCircle className="h-5 w-5" /> :
                  <Loader2 className="h-5 w-5 animate-spin" />}
            </div>

            <div className="flex-1 min-w-0">
              <h3 className="text-base font-bold text-gray-900 flex items-center gap-2 truncate">
                {isSuccess ? pick('对接任务已完成', 'Docking Completed') :
                  isCancelled ? pick('对接任务已中止', 'Docking Cancelled') :
                  isFailed ? pick('对接任务失败', 'Docking Failed') :
                    (sseProgress?.docking_config?.consensus_mode ?
                      <span className="flex items-center gap-2">
                        <span className="bg-purple-100 text-purple-700 text-[11px] uppercase font-bold px-1.5 py-0.5 rounded-sm ring-1 ring-purple-200 shrink-0">Consensus Mode</span>
                        <span className="truncate">{displayStage || pick('正在执行共识对接...', 'Running consensus docking...')}</span>
                      </span>
                      : <span>{displayStage || pick('正在执行对接任务...', 'Running docking job...')}</span>)}
              </h3>

              <div className="mt-1 flex items-center text-sm text-gray-500 gap-2 flex-wrap">
                <span className="font-mono text-xs bg-gray-50 px-1.5 py-0.5 rounded border border-gray-100">ID: {result.task_id.slice(0, 8)}</span>
                {getDuration() && (
                  <>
                    <ChevronRight className="h-3 w-3 text-gray-300" />
                    <span className="flex items-center gap-1 text-xs">
                      <Clock className="h-3 w-3" />
                      {pick('已用 ', 'Elapsed ')}{getDuration()}
                    </span>
                  </>
                )}
                {getRemainingTime() && isProcessing && (
                  <>
                    <span className="text-gray-300">|</span>
                    <span className="text-xs text-blue-600">
                      {pick('预计还需 ', 'ETA ')}{getRemainingTime()}
                    </span>
                  </>
                )}
                {isConnected && isProcessing && (
                  <span className="flex items-center gap-1 text-xs text-green-600">
                    <Server className="h-3 w-3" />
                    {pick('实时更新', 'Live')}
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* 进度/错误/成功详情区域 */}
        <div className="mt-4">
          {isProcessing && (
            <div className="space-y-4">
              <div className="flex justify-between text-xs font-medium text-gray-500 items-end">
                <div className="flex flex-col gap-1 min-w-0 flex-1 mr-4">
                  <span className="flex items-center gap-1.5 truncate">
                    {displayMessage || pick('初始化算力资源...', 'Initializing compute resources...')}
                    {sseProgress?.current_sub_step ? (
                      <span className="text-[11px] bg-blue-50 text-blue-600 px-1.5 py-0.5 rounded-md font-bold shrink-0">
                        Step {sseProgress.current_sub_step} / {sseProgress.total_sub_steps || '?'}
                      </span>
                    ) : null}
                  </span>
                  {sseProgress?.docking_config && (
                    <span className="text-[11px] text-gray-400 font-normal truncate">
                      Config: {sseProgress.docking_config.scoring_function.toUpperCase()} |
                      Exhaust: {sseProgress.docking_config.exhaustiveness} |
                      {sseProgress.docking_config.num_conformers > 1 ? ` Conf: ${sseProgress.docking_config.num_conformers} |` : ''}
                      {sseProgress.docking_config.num_replicates > 1 ? ` Reps: ${sseProgress.docking_config.num_replicates}` : ''}
                    </span>
                  )}
                </div>
                <span className="tabular-nums font-bold text-blue-600 shrink-0">
                  {displayProgress == null ? pick('运行中', 'Running') : `${displayProgress.toFixed(1)}%`}
                </span>
              </div>

              {displayProgress == null ? (
                <div className="h-3 w-full bg-gray-100 rounded-full overflow-hidden p-0.5 border border-gray-50 shadow-inner">
                  <div className="h-full w-1/3 bg-gradient-to-r from-blue-500 via-indigo-500 to-blue-600 rounded-full animate-[progress-slide_1.6s_ease-in-out_infinite]" />
                </div>
              ) : (
                <div className="h-3 w-full bg-gray-100 rounded-full overflow-hidden p-0.5 border border-gray-50 shadow-inner">
                  <div
                    className="h-full bg-gradient-to-r from-blue-500 via-indigo-500 to-blue-600 rounded-full transition-all duration-700 ease-out shadow-sm"
                    style={{ width: `${displayProgress}%` }}
                  />
                </div>
              )}

              {/* 五阶段可视化里程碑 + 真实阶段时间线 */}
              {(() => {
                const stg = (sseProgress?.stage || '').toLowerCase();
                const activeStep =
                  stg.includes('packag') || stg.includes('enrich') || stg === 'completed'
                    ? 4
                    : stg.includes('pb_audit') || stg.includes('valid') || stg.includes('audit')
                      ? 3
                      : stg.includes('dock') || stg.includes('native') || stg.includes('boltz') || stg.includes('protenix') || stg.includes('consensus') || stg.includes('ifd') || stg.includes('md')
                        ? 2
                        : stg.includes('pocket')
                          ? 1
                          : 0;
                const milestones = isEn
                  ? ['1. Prep', '2. Pockets', '3. Search', '4. Audit', '5. Report']
                  : ['1. 结构准备', '2. 口袋定位', '3. 构象检索', '4. 合规审计', '5. 互作与报告'];
                return (
                  <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-2.5">
                    <div className="grid grid-cols-5 gap-1.5">
                      {milestones.map((label, idx) => {
                        const done = idx < activeStep || stg === 'completed';
                        const curr = idx === activeStep && stg !== 'completed';
                        return (
                          <div key={label} className="flex flex-col gap-1">
                            <div
                              className={`h-1.5 rounded-full transition-all duration-300 ${
                                done ? 'bg-emerald-500' : curr ? 'bg-blue-600 animate-pulse' : 'bg-slate-200'
                              }`}
                            />
                            <span
                              className={`text-xs truncate font-medium ${
                                done ? 'text-emerald-700' : curr ? 'text-blue-700 font-bold' : 'text-slate-400'
                              }`}
                            >
                              {label}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                    {stageTimeline.length > 0 && (
                      <div className="flex items-center gap-1 flex-wrap pt-1 border-t border-slate-200/70">
                        {stageTimeline.map((stageName, idx) => {
                          const isActive = stageName === rawStage;
                          const isCompleted = idx < stageTimeline.length - 1;
                          return (
                            <div key={stageName} className="flex items-center">
                              <span
                                className={`px-2 py-0.5 text-xs rounded-full transition-all whitespace-nowrap ${
                                  isCompleted
                                    ? 'bg-emerald-100 text-emerald-700'
                                    : isActive
                                      ? 'bg-blue-100 text-blue-700 font-semibold ring-1 ring-blue-300'
                                      : 'bg-gray-100 text-gray-500'
                                }`}
                              >
                                {localizeSseText(stageName, isEn)}
                              </span>
                              {idx < stageTimeline.length - 1 && (
                                <ChevronRight className={`h-3 w-3 mx-0.5 ${isCompleted ? 'text-emerald-400' : 'text-gray-300'}`} />
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                    {stageLogs.length > 0 && (
                      <div className="pt-1 border-t border-slate-200/70">
                        <button
                          type="button"
                          onClick={() => setShowLogs((v) => !v)}
                          className="text-xs font-semibold text-slate-600 hover:text-slate-900"
                        >
                          {showLogs
                            ? pick('▾ 收起执行日志', '▾ Hide Execution Log')
                            : pick('▸ 展开实时执行日志', '▸ Show Live Execution Log')}
                          {isEn ? ` (${stageLogs.length})` : `（${stageLogs.length} 条）`}
                        </button>
                        {showLogs && (
                          <div className="mt-1.5 max-h-32 overflow-y-auto rounded-lg bg-slate-900 text-slate-100 p-2.5 font-mono text-xs space-y-1">
                            {stageLogs.map((log, i) => (
                              <div key={i} className="leading-snug">
                                <span className="text-slate-400">[{log.time}]</span>{' '}
                                <span className="text-emerald-400 font-semibold">{localizeSseText(log.stage, isEn)}:</span>{' '}
                                <span>{localizeSseText(log.msg, isEn)}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })()}

              {syncLost && isProcessing && (
                <div className="text-xs text-amber-600 bg-amber-50 border border-amber-100 rounded-lg px-3 py-2">
                  {isEn
                    ? `Live stream delayed (last update: ${sseProgress?.updated_at ? new Date(sseProgress.updated_at).toLocaleTimeString('en-US') : 'unknown'}). Computation continues normally on the server.`
                    : `状态暂未同步（最近更新于 ${sseProgress?.updated_at ? new Date(sseProgress.updated_at).toLocaleTimeString('zh-CN') : '未知'}）。计算仍在服务器上继续，页面不会因此判定任务失败。`}
                </div>
              )}
            </div>
          )}

          {isFailed && result.error_message && (
            <div className="bg-red-50 text-red-700 text-sm p-3 rounded-lg border border-red-100 mt-2">
              <strong>Error:</strong> {result.error_message}
            </div>
          )}

          {isFailed && result.research_bundle_available && (
            <div className="flex flex-wrap gap-3 mt-3 text-sm">
              <a className="text-blue-700 underline" target="_blank" rel="noopener noreferrer"
                href={`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}?format=html`}>
                {pick('查看失败分析报告', 'View Failure Report')}
              </a>
              <a className="text-blue-700 underline"
                href={`${API_BASE_URL}/research-bundle/${encodeURIComponent(result.task_id)}?format=zip`}>
                {pick('下载原始记录与复算包', 'Download Raw Artifacts & Repro Bundle')}
              </a>
            </div>
          )}

          {isSuccess && (
            <div className="flex gap-2 mt-2 items-center">
              <div className="px-3 py-1 bg-green-50 text-green-700 text-xs font-medium rounded-full border border-green-100">
                {pick('✓ 完成', '✓ Completed')}
              </div>
              {getDuration() && (
                <span className="text-xs text-gray-500">
                  {pick('总耗时 ', 'Total runtime ')}{getDuration()}
                </span>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
