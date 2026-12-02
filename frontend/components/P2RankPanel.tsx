'use client';

import { useState, useEffect } from 'react';
import { getP2RankStatus, initP2Rank, detectPocketsP2Rank, P2RankStatus, Pocket } from '@/lib/api';
import { useI18n } from '@/lib/i18n';

interface P2RankPanelProps {
    onMethodChange?: (method: 'fpocket' | 'p2rank') => void;
    onPocketsUpdate?: (pockets: Pocket[], bestPocket: Pocket | null, warning: string | null) => void;
    currentMethod?: 'fpocket' | 'p2rank';
    receptorPath?: string | null;  // 受体文件路径，用于 P2Rank 检测
    disabled?: boolean;  // 未上传时禁用
    hasCachedResults?: boolean;
}

export default function P2RankPanel({
    onMethodChange,
    onPocketsUpdate,
    currentMethod = 'p2rank',
    receptorPath = null,
    disabled = false,
    hasCachedResults = false,
}: P2RankPanelProps) {
    const { isEn, pick } = useI18n();
    const [status, setStatus] = useState<P2RankStatus | null>(null);
    const [isLoading, setIsLoading] = useState(false);
    const [isInstalling, setIsInstalling] = useState(false);
    const [isDetecting, setIsDetecting] = useState(false);
    const [error, setError] = useState<string | null>(null);
    // 记录上一次真正做过 P2Rank 检测的受体路径。用于判断缓存是否仍然有效：
    // 若受体变了（重新上传/换文件），即使父组件还持有旧 pockets，也必须重新检测，
    // 否则会把旧受体的口袋坐标用于新受体，导致对接盒子错位。
    const [lastDetectedReceptor, setLastDetectedReceptor] = useState<string | null>(null);

    // 初始化时检查状态
    useEffect(() => {
        checkStatus();
    }, []);

    const checkStatus = async () => {
        try {
            setIsLoading(true);
            setError(null);
            const result = await getP2RankStatus();
            setStatus(result);
        } catch (e: any) {
            setError(e.message || pick('检查 P2Rank 状态失败', 'Failed to check P2Rank status'));
        } finally {
            setIsLoading(false);
        }
    };

    const handleInstall = async () => {
        try {
            setIsInstalling(true);
            setError(null);
            const result = await initP2Rank();
            setStatus(result);
            // 安装成功后刷新状态
            if (result.success) {
                await checkStatus();
            }
        } catch (e: any) {
            setError(e.message || pick('安装 P2Rank 失败', 'Failed to install P2Rank'));
        } finally {
            setIsInstalling(false);
        }
    };

    const handleSelectP2Rank = async () => {
        if (!status?.available || !receptorPath) {
            return;
        }

        // 关键修复：只有“缓存存在 且 缓存就是当前受体”时才直接切换；
        // 若受体已变化（重新上传/换文件），必须重新检测，避免用旧受体坐标。
        const cacheValidForCurrentReceptor = hasCachedResults && lastDetectedReceptor === receptorPath;
        if (cacheValidForCurrentReceptor) {
            onMethodChange?.('p2rank');
            return;
        }

        try {
            setIsDetecting(true);
            setError(null);

            // 调用 P2Rank 检测
            const result = await detectPocketsP2Rank(receptorPath);
            // 记录本次检测对应的受体，作为后续缓存有效性的依据
            setLastDetectedReceptor(receptorPath);

            // 通知父组件更新口袋
            onPocketsUpdate?.(result.pockets, result.best_pocket, result.pocket_warning);
            onMethodChange?.('p2rank');

        } catch (e: any) {
            setError(e.message || pick('P2Rank 检测失败', 'P2Rank pocket detection failed'));
        } finally {
            setIsDetecting(false);
        }
    };

    return (
        <div className="rounded-lg border border-gray-200 bg-gray-50 p-4">
            <div className="flex items-center justify-between mb-3">
                <h4 className="text-sm font-medium text-gray-800">{pick('口袋预测方法', 'Pocket Detection Method')}</h4>
                {(isLoading || isDetecting) && (
                    <span className="text-xs text-gray-500">
                        {isDetecting ? pick('正在使用 P2Rank 检测...', 'Running P2Rank detection...') : pick('检查中...', 'Checking...')}
                    </span>
                )}
            </div>

            {/* 方法选择 */}
            <div className="flex gap-2 mb-3">
                <button
                    onClick={() => onMethodChange?.('fpocket')}
                    disabled={disabled}
                    className={`flex-1 px-3 py-2 text-xs rounded-md border transition-all ${currentMethod === 'fpocket'
                        ? 'bg-blue-50 border-blue-300 text-blue-700'
                        : disabled
                            ? 'bg-gray-100 border-gray-200 text-gray-400 cursor-not-allowed'
                            : 'bg-white border-gray-200 text-gray-600 hover:bg-gray-100'
                        }`}
                >
                    <div className="font-medium">fpocket</div>
                    <div className="text-[11px] opacity-75">{pick('经典几何 · 参考', 'Geometric · Reference')}</div>
                </button>
                <button
                    onClick={handleSelectP2Rank}
                    disabled={!status?.available || !receptorPath || isDetecting}
                    className={`flex-1 px-3 py-2 text-xs rounded-md border transition-all ${currentMethod === 'p2rank'
                        ? 'bg-green-50 border-green-300 text-green-700'
                        : status?.available && receptorPath
                            ? 'bg-white border-gray-200 text-gray-600 hover:bg-gray-100'
                            : 'bg-gray-100 border-gray-200 text-gray-400 cursor-not-allowed'
                        }`}
                >
                    <div className="font-medium">
                        {isDetecting ? pick('检测中...', 'Detecting...') : 'P2Rank'}
                    </div>
                    <div className="text-[11px] opacity-75">{pick('机器学习 · 位点预测', 'ML Pocket Scoring')}</div>
                </button>
            </div>



            {/* 安装按钮 */}
            {status && !status.available && status.java_available && (
                <button
                    onClick={handleInstall}
                    disabled={isInstalling}
                    className="mt-3 w-full px-3 py-2 text-xs font-medium text-white bg-green-600 rounded-md hover:bg-green-700 disabled:bg-gray-400 transition-all"
                >
                    {isInstalling ? pick('正在下载安装 P2Rank...', 'Installing P2Rank...') : pick('一键安装 P2Rank (~50MB)', 'Install P2Rank (~50MB)')}
                </button>
            )}

            {/* 错误或警告 */}
            {error && (
                <div className="mt-2 text-xs text-red-600 bg-red-50 px-2 py-1 rounded">
                    {error}
                </div>
            )}

            {status && !status.java_available && (
                <div className="mt-2 text-xs text-yellow-700 bg-yellow-50 px-2 py-1 rounded">
                    {pick('需要安装 Java 8+ 才能使用 P2Rank。', 'Java 8+ is required to run P2Rank.')}
                    <a
                        href="https://adoptium.net/"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-blue-600 underline ml-1"
                    >
                        {pick('下载 Java', 'Download Java')}
                    </a>
                </div>
            )}

            {/* 自动优选与差异说明 */}
            <div className="mt-2.5 text-xs text-slate-700 bg-slate-50 border border-slate-200 px-3 py-2 rounded-lg leading-relaxed">
                {!receptorPath && status?.available ? (
                    <span>
                        {isEn
                          ? <>💡 After uploading a receptor PDB, AgroDock <strong className="text-slate-900">automatically prioritizes P2Rank ML pocket scoring</strong> and cross-checks fpocket cavities.</>
                          : <>💡 上传受体 PDB 后，系统将<strong className="text-slate-900">自动优先运行 P2Rank 机器学习预测</strong>，并与 fpocket 几何口袋做空间交叉印证。</>}
                    </span>
                ) : currentMethod === 'fpocket' && receptorPath ? (
                    <span className="text-amber-800">
                        {isEn
                          ? <>⚠️ Using <strong>fpocket</strong> (pure geometric cavity scan). Switch to P2Rank above for physicochemical site ranking; Fast/Standard automatically search multiple boxes when binding sites are unknown.</>
                          : <>⚠️ 当前使用 <strong>fpocket</strong>（纯几何凹槽探测，适合深埋疏水腔）。推荐点击上方 P2Rank 查看基于理化微环境特征的自动优选口袋；未知位点时 Fast/Standard 亦会自动多盒搜索。</>}
                    </span>
                ) : currentMethod === 'p2rank' ? (
                    <span className="text-emerald-800">
                        {isEn
                          ? <>✓ <strong className="font-semibold">P2Rank ML pocket ranking active</strong>, cross-validated against fpocket geometry with multi-box unbiased fallback.</>
                          : <>✓ <strong className="font-semibold">已自动优选 P2Rank 机器学习口袋排序</strong>（抗畸形假腔干扰更强），并与 fpocket 几何口袋交叉印证；对未知位点系统还会多盒验证以免遗漏。</>}
                    </span>
                ) : (
                    <span>{pick('💡 支持 P2Rank（机器学习结合面打分，默认推荐）与 fpocket（纯几何空腔探测）双法互补交叉印证。', '💡 Supports complementary P2Rank (ML pocket scoring, default) and fpocket (geometric cavity scan).')}</span>
                )}
            </div>
        </div>
    );
}
