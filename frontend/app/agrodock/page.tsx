'use client';

import { useEffect, useState, useRef } from 'react';
import DockingConfig from '@/components/DockingConfig';
import DockingResultModal from '@/components/DockingResultModal';
import DockingStatusModal from '@/components/DockingStatusModal';
import { policyValueLabel } from '@/components/DockingResultModal/friendly';
import MoleculeViewer from '@/components/MoleculeViewer';
import FileUpload from '@/components/FileUpload';
import P2RankPanel from '@/components/P2RankPanel';
import { Sparkles, ShieldCheck, Layers } from 'lucide-react';
import { useI18n } from '@/lib/i18n';
import {
  uploadFiles,
  runDocking,
  inspectReceptorMode,
  getResults,
  getTasks,
  deleteTask,
  cancelDockingTask,
  getAgroDemoCaseFile,
  downloadDockingReport,
  downloadDockingPdf,
  preEvaluateDocking,
  validateSmiles,
  API_BASE_URL,
  type DockingConfig as DockingConfigType,
  type DockingResult,
  type UploadResponse,
  type ReceptorModeInspection,
  type TaskInfo,
  type Pocket,
  type PreEvaluationResponse,
  type ValidateSmilesResponse,
} from '@/lib/api';

const defaultConfig: DockingConfigType = {
  center_x: 0.0,
  center_y: 0.0,
  center_z: 0.0,
  size_x: 26.0,
  size_y: 26.0,
  size_z: 26.0,
  exhaustiveness: 16,
  num_modes: 20,
  energy_range: 4,
  num_conformers: 1,
  consensus_mode: false,
  adaptive_box: false,
  flexible_docking: false,
  seed: 42,
  docking_mode: 'research',
  tier: 'fast',
  enable_protenix: false,
};

export default function AgroDockWorkbenchPage() {
  const { lang, isEn, pick } = useI18n();
  const [receptorFile, setReceptorFile] = useState<File | null>(null);
  const [receptorPdbPreview, setReceptorPdbPreview] = useState<string | null>(null);
  const [ligandFile, setLigandFile] = useState<File | null>(null);
  const [ligandPreviewContent, setLigandPreviewContent] = useState<string | null>(null);
  const [ligandSmiles, setLigandSmiles] = useState('');
  const [useSmiles, setUseSmiles] = useState(false);
  const [pocketMethod, setPocketMethod] = useState<'fpocket' | 'p2rank'>('p2rank');
  const [config, setConfig] = useState<DockingConfigType>(defaultConfig);
  const [formStep, setFormStep] = useState(1);

  const [uploadData, setUploadData] = useState<UploadResponse | null>(null);
  const [pockets, setPockets] = useState<Pocket[]>([]);
  const [fpocketPockets, setFpocketPockets] = useState<Pocket[]>([]);
  const [p2RankPockets, setP2RankPockets] = useState<Pocket[]>([]);
  const [selectedPocketId, setSelectedPocketId] = useState<number | null>(null);
  const [receptorModeInfo, setReceptorModeInfo] = useState<ReceptorModeInspection | null>(null);
  const [evaluationInfo, setEvaluationInfo] = useState<PreEvaluationResponse | null>(null);

  const [taskId, setTaskId] = useState<string | null>(null);
  const [loadingTaskId, setLoadingTaskId] = useState<string | null>(null);
  const [dockingResult, setDockingResult] = useState<DockingResult | null>(null);
  const [tasks, setTasks] = useState<TaskInfo[]>([]);
  const [currentPoseIndex, setCurrentPoseIndex] = useState(0);

  const [isUploading, setIsUploading] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [taskName, setTaskName] = useState<string>('');
  const [isResultModalOpen, setIsResultModalOpen] = useState(false);
  const [isStatusModalOpen, setIsStatusModalOpen] = useState(false);
  const [historyFilterTier, setHistoryFilterTier] = useState<string>('all');
  const [smilesValidation, setSmilesValidation] = useState<ValidateSmilesResponse | null>(null);
  const [smilesChecking, setSmilesChecking] = useState(false);
  const pollingIntervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    const trimmed = ligandSmiles.trim();
    if (!useSmiles || !trimmed) {
      setSmilesValidation(null);
      setSmilesChecking(false);
      return;
    }
    let cancelled = false;
    setSmilesChecking(true);
    const timer = window.setTimeout(() => {
      validateSmiles(trimmed)
        .then((res) => {
          if (!cancelled) setSmilesValidation(res);
        })
        .catch(() => {
          if (!cancelled) setSmilesValidation({ valid: false, error: pick('SMILES 校验服务暂不可达', 'SMILES validation service unavailable') });
        })
        .finally(() => {
          if (!cancelled) setSmilesChecking(false);
        });
    }, 350);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [useSmiles, ligandSmiles]);

  const applyPocketToConfig = (pocket: Pocket | null, margin = 5.0, minSize = 20.0) => {
    if (!pocket) return;
    setConfig((prev) => ({
      ...prev,
      center_x: pocket.center_x,
      center_y: pocket.center_y,
      center_z: pocket.center_z,
      size_x: Math.max((pocket.size_x || minSize) + margin, minSize),
      size_y: Math.max((pocket.size_y || minSize) + margin, minSize),
      size_z: Math.max((pocket.size_z || minSize) + margin, minSize),
      pocket_predictor: pocket.predictor || null,
      pocket_score: pocket.score ?? null,
      pocket_probability: (pocket as any).probability ?? null,
      box_source: (pocket.predictor as any) || 'p2rank',
      site_policy: 'auto',
    }));
  };

  const refreshTasks = async () => {
    try {
      const data = await getTasks();
      setTasks(data);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    void refreshTasks();
    return () => {
      if (pollingIntervalRef.current) clearInterval(pollingIntervalRef.current);
    };
  }, []);

  useEffect(() => {
    setCurrentPoseIndex(0);
  }, [dockingResult?.task_id]);

  useEffect(() => {
    if (!receptorFile) {
      setReceptorPdbPreview(null);
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => setReceptorPdbPreview((e.target?.result as string) || null);
    reader.readAsText(receptorFile);
  }, [receptorFile]);

  useEffect(() => {
    if (!ligandFile) {
      setLigandPreviewContent(null);
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => setLigandPreviewContent((e.target?.result as string) || null);
    reader.readAsText(ligandFile);
  }, [ligandFile]);

  const handlePocketMethodChange = (method: 'fpocket' | 'p2rank') => {
    setPocketMethod(method);
    if (method === 'fpocket') {
      setPockets(fpocketPockets);
      const best = fpocketPockets[0] ?? null;
      setSelectedPocketId(best ? best.pocket_id : null);
      applyPocketToConfig(best);
    } else if (p2RankPockets.length > 0) {
      setPockets(p2RankPockets);
      const best = p2RankPockets[0] ?? null;
      setSelectedPocketId(best ? best.pocket_id : null);
      applyPocketToConfig(best);
    }
  };

  const handleReceptorFileChange = (file: File | null) => {
    setReceptorFile(file);
    if (!file) {
      setUploadData(null);
      setDockingResult(null);
      setTaskId(null);
      setSelectedPocketId(null);
      setReceptorPdbPreview(null);
      setPockets([]);
      setFpocketPockets([]);
      setP2RankPockets([]);
      setPocketMethod('p2rank');
      setFormStep(1);
    }
  };

  const [loadingDemoId, setLoadingDemoId] = useState<'herb_5ywg' | 'herb_1ybh' | null>(null);
  const loadingDemo = loadingDemoId !== null;
  const handleLoadAgroDemo = async (caseId: 'herb_5ywg' | 'herb_1ybh' = 'herb_5ywg') => {
    try {
      setError(null);
      setLoadingDemoId(caseId);
      const [recRes, ligRes] = await Promise.all([
        getAgroDemoCaseFile(caseId, 'receptor'),
        getAgroDemoCaseFile(caseId, 'ligand'),
      ]);
      const defaultRecName = caseId === 'herb_5ywg' ? 'hppd_5ywg_receptor.pdb' : 'als_1ybh_receptor.pdb';
      const defaultLigName = caseId === 'herb_5ywg' ? 'hppd_92l_ligand.sdf' : 'chlorimuron_ethyl.sdf';
      const recFile = new File([recRes.content], recRes.filename || defaultRecName, { type: 'chemical/x-pdb' });
      const ligFile = new File([ligRes.content], ligRes.filename || defaultLigName, { type: 'chemical/x-mdl-sdfile' });
      setReceptorFile(recFile);
      setLigandFile(ligFile);
      setUseSmiles(false);
      setUploadData(null);
      setDockingResult(null);
      setTaskId(null);
      setSelectedPocketId(null);
      setTaskName(caseId === 'herb_5ywg' ? 'HPPD_5YWG_Mesotrione_Fast_Demo' : 'ALS_1YBH_Chlorimuron_Demo');
      setConfig((prev) => ({
        ...prev,
        tier: caseId === 'herb_1ybh' ? 'standard' : 'fast',
        enable_protenix: false,
      }));
      setFormStep(1);
    } catch (e: any) {
      setError(e?.message || pick('加载农林示范案例失败', 'Failed to load AgroDock demo complex'));
    } finally {
      setLoadingDemoId(null);
    }
  };

  const handleUpload = async () => {
    try {
      setError(null);
      setUploadData(null);
      setDockingResult(null);
      setTaskId(null);
      setFpocketPockets([]);
      setP2RankPockets([]);

      if (!receptorFile) {
        setError(pick('请先上传受体 PDB 文件', 'Please upload a receptor PDB file first'));
        return;
      }
      setIsUploading(true);
      const data = await uploadFiles(receptorFile, ligandFile || null, pocketMethod);
      setUploadData(data);
      if (data.pocket_method) setPocketMethod(data.pocket_method);
      if (data.p2rank_pockets?.length) setP2RankPockets(data.p2rank_pockets);
      if (data.fpocket_pockets?.length) setFpocketPockets(data.fpocket_pockets);
      if (data.pockets) setPockets(data.pockets);
      if (data.best_pocket) {
        applyPocketToConfig(data.best_pocket);
        setSelectedPocketId(data.best_pocket.pocket_id);
      } else if (data.pockets?.[0]) {
        applyPocketToConfig(data.pockets[0]);
        setSelectedPocketId(data.pockets[0].pocket_id);
      }
      if (data.receptor_path) {
        inspectReceptorMode(data.receptor_path)
          .then((info) => setReceptorModeInfo(info))
          .catch(() => setReceptorModeInfo(null));
      }
      if (ligandFile || (useSmiles && ligandSmiles.trim())) {
        preEvaluateDocking(receptorFile, ligandFile || null, useSmiles ? ligandSmiles.trim() : undefined)
          .then((ev) => setEvaluationInfo(ev))
          .catch(() => {});
      }
      setFormStep(4);
    } catch (e: any) {
      setError(e?.message || pick('受体上传与口袋定位失败', 'Receptor upload and pocket detection failed'));
    } finally {
      setIsUploading(false);
    }
  };

  const handleRunDocking = async () => {
    try {
      setError(null);
      setDockingResult(null);
      if (!uploadData?.receptor_path) {
        setError(pick('请先上传受体并完成口袋分析', 'Please upload a receptor and detect pockets first'));
        return;
      }
      if (!ligandFile && !(useSmiles && ligandSmiles.trim())) {
        setError(pick('请上传配体 SDF 文件，或切换为 SMILES 输入', 'Please upload a ligand SDF file or enter a SMILES string'));
        return;
      }
      if (useSmiles && ligandSmiles.trim() && smilesValidation && !smilesValidation.valid) {
        setError(smilesValidation.error || pick('当前输入的 SMILES 格式非法，无法生成 3D 配体构象', 'Invalid SMILES string: unable to generate a 3D ligand conformer'));
        return;
      }
      setIsRunning(true);
      setIsStatusModalOpen(true);

      const activeTier = config.tier || 'fast';
      const resp = await runDocking(
        {
          receptor_path: uploadData.receptor_path,
          ligandFile: ligandFile || null,
          ligandSmiles: ligandSmiles.trim() || undefined,
          ligandIsSmiles: useSmiles,
          taskName: taskName || undefined,
        },
        {
          ...config,
          docking_mode: 'research',
          tier: activeTier,
          enable_protenix: activeTier === 'pro' ? config.enable_protenix !== false : false,
        },
      );

      setTaskName('');
      setTaskId(resp.task_id);
      await refreshTasks();

      const initialResult = await getResults(resp.task_id);
      setDockingResult(initialResult);
      if (initialResult.status === 'completed' || initialResult.status === 'failed' || initialResult.status === 'cancelled') {
        setIsRunning(false);
        await refreshTasks();
        return;
      }

      await new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          clearInterval(statusTimer);
          clearTimeout(guard);
          try {
            source?.close();
          } catch {
            /* ignore */
          }
          resolve();
        };
        const checkStatus = async () => {
          try {
            const list = await getTasks();
            const row = list.find((t: any) => t.task_id === resp.task_id);
            if (row && (row.status === 'completed' || row.status === 'failed' || row.status === 'cancelled')) finish();
          } catch {
            /* retry */
          }
        };
        let source: EventSource | null = null;
        try {
          source = new EventSource(`${API_BASE_URL}/progress/${encodeURIComponent(resp.task_id)}`);
          source.addEventListener('complete', finish);
          source.addEventListener('message', (event: MessageEvent) => {
            try {
              const data = JSON.parse(event.data);
              const state = data?.status ?? data?.stage;
              if (state === 'completed' || state === 'failed' || state === 'cancelled') finish();
            } catch {
              /* ignore */
            }
          });
        } catch {
          /* fallback polling */
        }
        const statusTimer = window.setInterval(() => {
          void checkStatus();
        }, 2000);
        const guard = setTimeout(finish, 45 * 60 * 1000);
      });

      const finalResult = await getResults(resp.task_id);
      setDockingResult(finalResult);
      setIsRunning(false);
      await refreshTasks();
    } catch (e: any) {
      setError(e?.message || pick('AgroDock 对接执行失败', 'AgroDock docking execution failed'));
      setIsRunning(false);
    }
  };

  const handleSelectTask = async (id: string, openModal = true) => {
    try {
      setError(null);
      setTaskId(id);
      setLoadingTaskId(id);
      const result = await getResults(id);
      setDockingResult(result);
      setCurrentPoseIndex(0);
      // 同步左侧工作台与历史任务上下文，防止保留上一个示范的残留显示
      setReceptorPdbPreview(result.receptor_pdb || null);
      if (result.docking_config || result.tier) {
        const dc = (result.docking_config ?? {}) as Partial<DockingConfigType>;
        const nextTier = ((result as any).tier || (result.docking_config as any)?.tier || 'fast') as DockingConfigType['tier'];
        setConfig((prev) => ({
          ...prev,
          ...dc,
          tier: nextTier || prev.tier || 'fast',
        }));
      }
      if (openModal) {
        if (result.status === 'completed') setIsResultModalOpen(true);
        else setIsStatusModalOpen(true);
      }
    } catch (e: any) {
      setError(e?.message || pick('获取任务结果失败', 'Failed to load task results'));
    } finally {
      setLoadingTaskId(null);
    }
  };

  const filteredTasks = tasks.filter((t) => {
    if (historyFilterTier === 'all') return true;
    const tr = String((t as any).tier || (t as any).config?.tier || '').toLowerCase();
    return tr === historyFilterTier;
  });

  const audit = dockingResult?.agro_audit;

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-lg border-2 border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 shadow-sm">
          {error}
        </div>
      )}

      {/* 常驻三档能力卡 */}
      <DockingConfig section="tier" config={config} onConfigChange={setConfig} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2 lg:items-start">
        {/* 左侧：输入、口袋分析与提交 */}
        <div className="space-y-5">
          <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-bold text-gray-900 flex items-center gap-2">
                  <span className="inline-block w-1 h-5 bg-emerald-600 rounded"></span>
                  {pick('靶标受体与配体输入', 'Target Receptor & Ligand Input')}
                </h2>
                <span className="text-xs text-slate-500">
                  {pick('或一键加载下方农林标准示范体系体验全流程', 'Or load a curated agricultural demo complex below')}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <button
                  type="button"
                  data-testid="load-agro-demo-5ywg"
                  onClick={() => void handleLoadAgroDemo('herb_5ywg')}
                  disabled={loadingDemo}
                  className="text-left p-3 rounded-xl border-2 border-emerald-200 bg-emerald-50/60 hover:bg-emerald-100/70 hover:border-emerald-400 transition-all disabled:opacity-50"
                >
                  <div className="flex items-center justify-between gap-1 mb-1">
                    <span className="text-xs font-bold text-emerald-950 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                      {loadingDemoId === 'herb_5ywg'
                        ? pick('正在加载...', 'Loading...')
                        : pick('推荐示范：HPPD 5YWG', 'Demo: HPPD 5YWG')}
                    </span>
                    <span className="text-[11px] font-semibold px-1.5 py-0.5 rounded bg-emerald-600 text-white">
                      {pick('~15s 快速验证', '~15s Fast Demo')}
                    </span>
                  </div>
                  <p className="text-xs text-emerald-800 leading-snug">
                    {pick(
                      '拟南芥 HPPD 除草剂靶标 + 原晶抑制剂（纯 CPU Fast 即达亚埃级命中）',
                      'Arabidopsis HPPD + co-crystal inhibitor (sub-angstrom CPU Fast hit)',
                    )}
                  </p>
                </button>

                <button
                  type="button"
                  data-testid="load-agro-demo-1ybh"
                  onClick={() => void handleLoadAgroDemo('herb_1ybh')}
                  disabled={loadingDemo}
                  className="text-left p-3 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-slate-100/80 hover:border-indigo-300 transition-all disabled:opacity-50"
                >
                  <div className="flex items-center justify-between gap-1 mb-1">
                    <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-indigo-600 shrink-0" />
                      {loadingDemoId === 'herb_1ybh'
                        ? pick('正在加载...', 'Loading...')
                        : pick('进阶难例：ALS 1YBH', 'Hard Case: ALS 1YBH')}
                    </span>
                    <span className="text-[11px] font-semibold px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800">
                      {pick('推荐 Standard/Pro', 'Standard/Pro Rec.')}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600 leading-snug">
                    {pick(
                      '双亚基窄通道靶标 + 氯嘧磺隆（适合检验共折叠跨引擎共识攻坚）',
                      'Two-subunit narrow channel + chlorimuron-ethyl (tests co-folding consensus)',
                    )}
                  </p>
                </button>
              </div>
            </div>

            <FileUpload
              label={pick('受体 PDB 文件', 'Receptor PDB File')}
              accept=".pdb,.PDB"
              file={receptorFile}
              onFileChange={handleReceptorFileChange}
              required
            />

            <div className="pt-2 border-t border-gray-100">
              <div className="flex items-center justify-between mb-2">
                <label className="text-sm font-medium text-gray-700">{pick('配体输入', 'Ligand Input')}</label>
                <div className="flex bg-gray-100 p-1 rounded-lg">
                  <button
                    type="button"
                    onClick={() => setUseSmiles(false)}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-all ${!useSmiles ? 'bg-white text-gray-900 shadow-sm' : 'text-gray-500'}`}
                  >
                    {pick('SDF 文件', 'SDF File')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setUseSmiles(true)}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-all ${useSmiles ? 'bg-white text-gray-900 shadow-sm' : 'text-gray-500'}`}
                  >
                    SMILES
                  </button>
                </div>
              </div>
              {!useSmiles ? (
                <FileUpload label="" accept=".sdf,.SDF" file={ligandFile} onFileChange={setLigandFile} required />
              ) : (
                <div className="space-y-2.5">
                  <textarea
                    value={ligandSmiles}
                    onChange={(e) => setLigandSmiles(e.target.value)}
                    rows={3}
                    spellCheck={false}
                    autoCapitalize="off"
                    autoCorrect="off"
                    className={`w-full rounded-md border px-3 py-2 text-sm font-mono focus:outline-none focus:ring-2 ${
                      smilesValidation && !smilesValidation.valid
                        ? 'border-rose-400 bg-rose-50/40 focus:ring-rose-400'
                        : smilesValidation?.valid
                          ? 'border-emerald-400 bg-emerald-50/20 focus:ring-emerald-500'
                          : 'border-gray-300 focus:ring-emerald-500'
                    }`}
                    placeholder={pick('输入规范 SMILES 字符串，例如 CC(=O)Oc1ccccc1C(=O)O...', 'Enter canonical SMILES, e.g. CC(=O)Oc1ccccc1C(=O)O...')}
                  />
                  {smilesChecking && (
                    <div className="text-xs text-slate-500">{pick('正在通过 RDKit 实时解析化学结构...', 'Validating SMILES structure via RDKit...')}</div>
                  )}
                  {!smilesChecking && smilesValidation && (
                    smilesValidation.valid ? (
                      <div className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3 flex flex-wrap items-center gap-3">
                        {smilesValidation.svg && (
                          <div
                            className="w-[156px] h-[98px] rounded border border-emerald-200 bg-white overflow-hidden shrink-0 flex items-center justify-center [&>svg]:max-w-full [&>svg]:max-h-full"
                            dangerouslySetInnerHTML={{ __html: smilesValidation.svg }}
                          />
                        )}
                        <div className="flex-1 min-w-[180px] space-y-1 text-xs">
                          <div className="font-bold text-emerald-900">{pick('✓ 结构合法（RDKit 即时确认）', '✓ Valid SMILES (RDKit verified)')}</div>
                          <div className="font-mono text-slate-700">
                            {smilesValidation.formula} · MW {smilesValidation.mw} Da · LogP {smilesValidation.logp}
                          </div>
                          <div className="text-slate-600">
                            {pick(
                              `氢键供体 ${smilesValidation.hbd} · 受体 ${smilesValidation.hba} · 旋转键 ${smilesValidation.rotatable_bonds} · 环数 ${smilesValidation.ring_count}`,
                              `HBD ${smilesValidation.hbd} · HBA ${smilesValidation.hba} · RotBonds ${smilesValidation.rotatable_bonds} · Rings ${smilesValidation.ring_count}`,
                            )}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800 font-semibold">
                        ✕ {smilesValidation.error || pick('SMILES 语法不合法，请检查括号闭合与价态', 'Invalid SMILES syntax or valence')}
                      </div>
                    )
                  )}
                </div>
              )}
            </div>

            {!uploadData ? (
              <button
                type="button"
                onClick={() => void handleUpload()}
                disabled={!receptorFile || isUploading}
                className="w-full rounded-lg bg-gradient-to-r from-green-600 to-emerald-600 px-4 py-2.5 text-sm font-bold text-white shadow-md hover:from-green-700 hover:to-emerald-700 disabled:from-gray-400 disabled:to-gray-400 transition-all"
              >
                {isUploading ? pick('正在定位活性口袋...', 'Detecting binding pockets...') : pick('上传并自动定位口袋', 'Upload & Detect Pockets')}
              </button>
            ) : (
              <div className="flex items-center justify-between bg-emerald-50 px-4 py-2.5 rounded-lg border border-emerald-200 text-xs">
                <span className="font-bold text-emerald-800">
                  {pick('✓ 受体解析与口袋就绪（当前档位：AgroDock-', '✓ Receptor parsed & pockets ready (Tier: AgroDock-')}{(config.tier || 'fast').toUpperCase()}{isEn ? ')' : '）'}
                </span>
                <button
                  type="button"
                  onClick={() => handleReceptorFileChange(null)}
                  className="text-gray-500 hover:text-red-600 underline"
                >
                  {pick('重置', 'Reset')}
                </button>
              </div>
            )}
          </div>

          {uploadData && (
            <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
              {evaluationInfo && (
                <div className="p-3 rounded-lg bg-emerald-50/70 border border-emerald-200 text-xs text-emerald-900">
                  💡 {isEn
                    ? (evaluationInfo.reason_en || 'Research protocol configured: prepares protonation/tautomer states, performs replicate sampling, checks physical validity, and ranks candidates.')
                    : evaluationInfo.reason}
                </div>
              )}
              {receptorModeInfo && (
                <div className={`p-3 rounded-lg border text-xs ${
                  (receptorModeInfo.auto_cofactors?.length ?? 0) > 0
                    ? 'bg-amber-50 border-amber-200 text-amber-900'
                    : 'bg-emerald-50/50 border-emerald-200 text-emerald-900'
                }`}>
                  {pick('微环境嗅探：', 'Microenvironment check: ')}
                  {isEn
                    ? (receptorModeInfo.recommendation_reason_en || 'Receptor geometry verified and ready for docking.')
                    : receptorModeInfo.recommendation_reason}
                </div>
              )}

              <div>
                <label className="block text-xs font-bold text-gray-700 mb-1">{pick('任务名称（选填）', 'Task Name (Optional)')}</label>
                <input
                  type="text"
                  value={taskName}
                  onChange={(e) => setTaskName(e.target.value)}
                  placeholder={pick('为本次 AgroDock 任务命名...', 'Label this AgroDock run...')}
                  className="w-full border border-gray-300 rounded-lg text-sm px-3 py-2"
                />
              </div>

              <P2RankPanel
                currentMethod={pocketMethod}
                onMethodChange={handlePocketMethodChange}
                receptorPath={uploadData.receptor_path}
                disabled={false}
                hasCachedResults={p2RankPockets.length > 0}
                onPocketsUpdate={(newPockets, bestPocket) => {
                  setPockets(newPockets);
                  setP2RankPockets(newPockets);
                  if (bestPocket) {
                    setSelectedPocketId(bestPocket.pocket_id);
                    applyPocketToConfig(bestPocket);
                  }
                }}
              />

              <DockingConfig
                section={formStep === 2 ? 'site' : formStep === 3 ? 'research' : 'none'}
                config={config}
                onConfigChange={setConfig}
                pockets={pockets}
                selectedPocketId={selectedPocketId}
                onPocketChange={setSelectedPocketId}
                pocketWarning={isEn ? (uploadData?.pocket_warning_en ?? null) : (uploadData?.pocket_warning ?? null)}
              />

              <div className="flex flex-wrap gap-2 text-xs">
                {[2, 3, 4].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setFormStep(s)}
                    className={`px-3 py-1 rounded-full border font-bold ${formStep === s ? 'bg-emerald-600 text-white border-emerald-600' : 'bg-white text-gray-600 border-gray-200 hover:border-emerald-300'}`}
                  >
                    {s === 2
                      ? pick('位点微调', 'Site Refinement')
                      : s === 3
                        ? pick('科研设置', 'Research Config')
                        : pick('核对并启动', 'Review & Launch')}
                  </button>
                ))}
              </div>

              <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 px-3.5 py-2.5 text-xs text-emerald-900 leading-relaxed">
                {isEn ? (
                  <>
                    ✅ <strong className="font-semibold">Optimal defaults ready</strong>: Tier (<span className="font-mono font-bold">AgroDock-{(config.tier || 'fast').charAt(0).toUpperCase() + (config.tier || 'fast').slice(1)}</span>), top pocket coordinates, and physical gating are configured.
                  </>
                ) : (
                  <>
                    ✅ <strong className="font-semibold">默认最优配置已就绪</strong>：当前档位（<span className="font-mono font-bold">AgroDock-{(config.tier || 'fast').charAt(0).toUpperCase() + (config.tier || 'fast').slice(1)}</span>）、自动优选口袋与保守物理准备方案均已自动配置为最佳实践状态，直接点击下方启动即可。
                  </>
                )}
              </div>

              <button
                type="button"
                data-testid="start-agrodock-btn"
                onClick={() => void handleRunDocking()}
                disabled={isRunning || !receptorFile || (!ligandFile && !(useSmiles && ligandSmiles.trim()))}
                className="w-full py-3.5 bg-gradient-to-r from-green-600 to-emerald-600 text-white font-bold rounded-lg shadow-lg hover:from-green-700 hover:to-emerald-700 disabled:opacity-50 transition-all text-sm"
              >
                {isRunning
                  ? pick('正在运行 AgroDock 对接...', 'Running AgroDock...')
                  : `${pick('启动', 'Launch')} AgroDock-${(config.tier || 'fast').charAt(0).toUpperCase() + (config.tier || 'fast').slice(1)}`}
              </button>
            </div>
          )}
        </div>

        {/* 右侧：3D 视图、AgroDock 审计摘要卡与历史筛选 */}
        <div className="space-y-5">
          {audit && dockingResult && (
            <div className="bg-white rounded-xl shadow-sm border-2 border-emerald-200 p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-5 h-5 text-emerald-600" />
                  <span className="text-sm font-black text-emerald-950">{audit.tier_name} {pick('物理与共识审计', 'Physical & Consensus Audit')}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setIsResultModalOpen(true)}
                  className="text-xs font-bold px-3 py-1 rounded-lg bg-emerald-600 text-white hover:bg-emerald-700"
                >
                  {pick('打开完整结果报告', 'Open Full Report')}
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                <div className="rounded-lg bg-emerald-50 p-2 border border-emerald-100">
                  <div className="text-[11px] text-emerald-700 font-bold">{pick('仲裁通道', 'Channel')}</div>
                  <div className="font-bold text-emerald-950 truncate mt-0.5">{isEn ? audit.consensus_channel : (audit.channel_label_zh || audit.consensus_channel)}</div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                  <div className="text-[11px] text-slate-500 font-bold">{pick('PoseBusters 合规', 'PoseBusters')}</div>
                  <div className="font-black text-slate-900 mt-0.5">
                    {audit.pb_valid ? pick('✓ 通过', '✓ Pass') : pick('✕ 未通过', '✕ Fail')} ({audit.pb_passed_count ?? 0}/{audit.pb_total_checks ?? 19})
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                  <div className="text-[11px] text-slate-500 font-bold">{pick('Agro-CIQ / 信任档', 'Agro-CIQ / Trust')}</div>
                  <div className="font-black text-indigo-800 mt-0.5">
                    {audit.agro_ciq != null ? audit.agro_ciq.toFixed(3) : '—'} · {audit.trust_tier ? (isEn ? audit.trust_tier : policyValueLabel(audit.trust_tier)) : '—'}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                  <div className="text-[11px] text-slate-500 font-bold">{pick('物化门控', 'Phys. Gate')}</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {audit.gate_pass ? pick('通过', 'Pass') : `${pick('阻断', 'Blocked')} (${audit.hard_blockers?.length || 0})`}
                  </div>
                </div>
              </div>
              <div className="rounded-lg bg-emerald-50/60 border border-emerald-200 px-3 py-2 text-xs text-slate-700 leading-relaxed">
                <strong className="text-emerald-950">{pick('行动建议：', 'Next Step: ')}</strong>
                {!audit.pb_valid || !audit.gate_pass
                  ? pick(
                      '存在物理违例或门控阻断项，请打开完整报告查看备选构象或升级 AgroDock-Standard / Pro 复核。',
                      'Physical violations or hard gate blockers detected. Open the full report to inspect alternatives or re-run under Standard / Pro.',
                    )
                  : (audit.agro_ciq != null && audit.agro_ciq >= 0.75 && String(dockingResult.tier || '').toLowerCase() !== 'fast')
                    ? pick(
                        '构象质量与物理门控均达高置信标准，可打开完整报告导出定点突变方案，或前往「抗药性突变扫描」评估耐药风险。',
                        'High-confidence geometry and physical compliance achieved. Export mutagenesis plans or evaluate resistance in Resistance Mutation Scan.',
                      )
                    : String(dockingResult.tier || '').toLowerCase() === 'fast'
                      ? pick(
                          'Fast 初筛物理几何合格，建议关键靶标进入湿实验前补充一次 Standard 共折叠复核，并前往「四大机制审计」核查微环境。',
                          'Fast triage pose is physically valid. Corroborate key targets with Standard co-folding before wet-lab work, and check microenvironments in 4-Pillar Audit.',
                        )
                      : pick(
                          '构象物理合格，建议查看完整报告中的 SAR 优化方向与定点突变优先级，或进一步开展抗药性与机制审计。',
                          'Physically valid pose. Review SAR cues and mutagenesis priorities in the full report, or proceed to resistance & mechanism audits.',
                        )}
              </div>
            </div>
          )}

          <div className="relative z-0 isolate overflow-hidden rounded-xl bg-white p-5 shadow-sm border border-gray-200 min-h-[340px]">
            <h2 className="mb-3 text-base font-bold text-gray-900 flex items-center gap-2">
              <span className="inline-block w-1 h-5 bg-emerald-600 rounded"></span>
              {pick('靶标-配体三维构象预览', '3D Target-Ligand Pose Preview')}
            </h2>
            {!receptorPdbPreview && !dockingResult ? (
              <p className="text-xs text-gray-500">
                {pick(
                  '上传受体 PDB 或点击上方「推荐示范：HPPD 5YWG / 进阶难例：ALS 1YBH」后即可交互预览受体口袋与对接构象。',
                  'Upload a receptor PDB or load one of the curated demos (HPPD 5YWG / ALS 1YBH) to inspect 3D pockets and docked poses.',
                )}
              </p>
            ) : (
              <MoleculeViewer
                receptorPdb={receptorPdbPreview || dockingResult?.receptor_pdb || undefined}
                ligandSdf={ligandPreviewContent || undefined}
                ligandName={ligandFile?.name.replace(/\.[^/.]+$/, '')}
                pose={dockingResult?.poses?.[currentPoseIndex]}
                pocket={selectedPocketId ? pockets.find((p) => p.pocket_id === selectedPocketId) : null}
                showGridBox={!dockingResult}
                center={{ x: config.center_x, y: config.center_y, z: config.center_z }}
                size={{ x: config.size_x, y: config.size_y, z: config.size_z }}
                width={900}
                height={440}
                taskId={taskId}
                onExportPdf={dockingResult ? (cid?: string) => downloadDockingPdf(dockingResult.task_id, cid, lang) : undefined}
              />
            )}
          </div>

          <div className="rounded-xl bg-white shadow-sm border border-gray-200 overflow-hidden">
            <div className="p-4 border-b border-gray-100 bg-gray-50 flex flex-wrap justify-between items-center gap-2">
              <div className="flex items-center gap-2 text-sm font-bold text-gray-900">
                <Layers className="w-4 h-4 text-emerald-600" />
                <span>{pick('对接历史与三档筛选', 'Docking History & Tier Filter')}</span>
              </div>
              <div className="flex items-center gap-1.5 text-[11px]">
                {(['all', 'fast', 'standard', 'pro'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setHistoryFilterTier(f)}
                    className={`px-2 py-0.5 rounded font-bold ${historyFilterTier === f ? 'bg-emerald-600 text-white' : 'bg-white border border-gray-200 text-gray-600'}`}
                  >
                    {f === 'all' ? pick('全部', 'ALL') : f.toUpperCase()}
                  </button>
                ))}
                <button type="button" onClick={() => void refreshTasks()} className="ml-1 text-gray-500 hover:text-gray-900">
                  {pick('刷新', 'Refresh')}
                </button>
              </div>
            </div>
            <div className="max-h-72 overflow-y-auto p-2 space-y-2 bg-gray-50/40">
              {filteredTasks.length === 0 ? (
                <p className="text-center text-xs text-gray-400 py-6">{pick('暂无符合条件的对接任务', 'No matching docking tasks')}</p>
              ) : (
                filteredTasks.map((task) => {
                  const tTier = (task as any).tier_name || (task as any).tier || (task as any).config?.tier;
                  return (
                    <div
                      key={task.task_id}
                      onClick={() => void handleSelectTask(task.task_id, true)}
                      className={`p-3 rounded-lg border cursor-pointer transition-all ${taskId === task.task_id ? 'border-emerald-500 bg-white ring-1 ring-emerald-100' : 'border-gray-200 bg-white hover:border-emerald-300'}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-gray-900 truncate">{task.task_name || pick('未命名任务', 'Untitled Task')}</span>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {tTier && <span className="text-[11px] font-bold px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200">{String(tTier)}</span>}
                          <span className="text-[11px] px-1.5 py-0.5 rounded bg-gray-100 text-gray-700">{task.status}</span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              void deleteTask(task.task_id).then(refreshTasks);
                            }}
                            className="text-gray-400 hover:text-red-600 px-1"
                          >
                            ✕
                          </button>
                        </div>
                      </div>
                      <div className="text-[11px] font-mono text-gray-400 mt-1 flex justify-between">
                        <span>{task.task_id.slice(0, 8)}</span>
                        <span>{loadingTaskId === task.task_id ? pick('加载中...', 'Loading...') : new Date(task.created_at).toLocaleString()}</span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </div>

      <DockingResultModal
        result={dockingResult}
        isOpen={isResultModalOpen}
        onClose={() => setIsResultModalOpen(false)}
        onExportHtml={dockingResult ? (cid?: string) => downloadDockingReport(dockingResult.task_id, cid, lang).catch((e: any) => alert(e.message)) : undefined}
        onExportPdf={dockingResult ? (cid?: string) => downloadDockingPdf(dockingResult.task_id, cid, lang).catch((e: any) => alert(e.message)) : undefined}
        onViewPose={(pose) => {
          if (pose.mode > 0) setCurrentPoseIndex(pose.mode - 1);
        }}
      />

      <DockingStatusModal
        isOpen={isStatusModalOpen}
        onClose={() => setIsStatusModalOpen(false)}
        result={dockingResult}
        isLoading={isRunning}
        onCancelTask={async (tid: string) => {
          try {
            await cancelDockingTask(tid);
            const updated = await getResults(tid).catch(() => null);
            if (updated) setDockingResult(updated);
            else setDockingResult((prev) => (prev && prev.task_id === tid ? { ...prev, status: 'cancelled' } : prev));
            setIsRunning(false);
            await refreshTasks();
          } catch (e: any) {
            setError(e?.message || pick('中止任务失败', 'Failed to cancel docking task'));
          }
        }}
        onViewResults={() => {
          setIsStatusModalOpen(false);
          setIsResultModalOpen(true);
        }}
      />
    </div>
  );
}
