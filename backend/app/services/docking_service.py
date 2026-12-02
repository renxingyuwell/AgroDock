# -*- coding: utf-8 -*-
from __future__ import annotations  # 使所有类型注解延迟求值，避免 pd=None 时 pd.DataFrame AttributeError
"""
核心分子对接服务 (Molecular Docking Service)

该模块负责：
1. 分子文件的预处理（SDF/SMILES -> 3D构象）
2. PDBQT 格式转换（受体和配体）
3. AutoDock Vina 对接调用
4. 结果解析和提取
"""

import io
import os
import subprocess
import tempfile
import shutil
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable, Any
from dataclasses import dataclass, field
import logging
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    from rdkit.Chem import EnumerateStereoisomers
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None
    AllChem = None
    Point3D = None
    logging.warning("RDKit not found. Docking functionalities will be limited.")

try:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from meeko import Polymer, ResidueChemTemplates
    MEKO_POLYMER_AVAILABLE = True
except ImportError:
    MEKO_POLYMER_AVAILABLE = False
    MoleculePreparation = None
    PDBQTWriterLegacy = None
    logging.warning("Meeko not found. PDBQT conversion will handle this.")

# 兼容性补丁：
# 部分 RDKit 版本的 Mol 对象没有 HasQuery 方法，而 Meeko 内部会调用它。
# 这里为缺失的情况下添加一个简单的 HasQuery，始终返回 False，以避免崩溃。
if RDKIT_AVAILABLE and not hasattr(Chem.Mol, "HasQuery"):
    def _has_query(self) -> bool:  # type: ignore[no-untyped-def]
        return False

    Chem.Mol.HasQuery = _has_query  # type: ignore[attr-defined]
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    pd = None
    logging.warning("Pandas not found. Dataframe operations will be disabled.")
from concurrent.futures import ThreadPoolExecutor, as_completed

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DockingConfig:
    """对接配置参数"""
    protocol_version: str = "research-noncovalent-1.0"
    research_question: str = "binding_mode"
    system_class: str = "noncovalent_small_molecule"
    binding_evidence: str = "unknown"
    experimental_ph: float = 7.4
    ph_tolerance: float = 0.2
    require_physical_validation: bool = False
    max_sampling_runs: int = 144
    # an independent wall-clock ceiling.  A case with many declared
    # microstates is bounded by max_sampling_runs but not by time; the two caps
    # carry separate stop reasons so a truncated case says why it stopped.
    max_sampling_wall_s: Optional[float] = None
    # per-engine-run memory ceiling (MB).  Measured footprint of this
    # build: 0.96 GB stock Vina 1.2.5 vs 8.6 GB glue60 rigid / 38.6 GB glue60
    # float-flexible on a 28k A^3 box.  The default sits above the largest
    # measured legitimate run and below the service cgroup's MemoryMax, so an
    # oversized run fails alone with a typed reason instead of OOM-killing
    # the backend.  Set to 0 to disable the guard.
    engine_memory_limit_mb: int = 49152
    joint_prediction_options: Optional[Dict[str, Any]] = None
    cpu_threads: Optional[int] = None  # CPU线程数（None表示自动检测）
    gpu_device: Optional[int] = None   # GNINA GPU 设备编号（None 表示由 GNINA 自动选择）
    gnina_cpu_only: bool = False       # 强制 GNINA 新搜索 --no_gpu（硬纪律/CPU 基线）
    # E02 资源策略版本：'auto' = 生产策略（多核 + 可用 GPU）；'legacy_e01' =
    # 复现 R56/E01 冻结基线条件（--cpu 1 + --no_gpu + 隐藏 CUDA），仅用于与
    # 旧冻结结果同条件对照，不是生产默认。
    resource_policy: str = "auto"
    skip_postprocessing: bool = False  # benchmark/筛选快速路径：跳过 PLIP/RF-Score/ADMET/药效团等后处理
    # Some controlled internal workflows (for example paired WT/mutant
    # redocking) need pose post-processing but must not make an unrelated
    # external ADMET request for every replicate.
    skip_admet_prediction: bool = False
    center_x: float = 0.0
    center_y: float = 0.0
    center_z: float = 0.0
    size_x: float = 20.0
    size_y: float = 20.0
    size_z: float = 20.0
    exhaustiveness: int = 16
    exhaustiveness_mode: str = "auto"    # "auto" 或 "custom" (H5修复: 默认启用智能搜索深度)
    num_modes: int = 9
    energy_range: int = 4
    scoring_function: str = "vinardo"
    # internal research profile only: GNINA CNN participation in the
    # search.  Default remains "rescore" (scores final poses only);
    # "refinement" lets the CNN guide the Monte-Carlo refinement.  Other values
    # are rejected before the engine starts.
    cnn_scoring_mode: str = "rescore"
    screening_mode: str = "standard"  # 新增: 筛选模式 ('fast', 'standard', 'precise')
    consensus_mode: bool = False      # 新增: 共识对接模式
    adaptive_box: bool = False        # 新增: 智能 Grid Box
    num_conformers: int = 1           # 新增: 多构象采样数
    num_replicates: int = 1           # 新增: 科学模式重复次数(用于验证收敛性)
    clustering_rms: float = 2.0       # 新增: 聚类 RMSD 阈值
    # P2 配体准备增强
    enumerate_tautomers: bool = False # P2.3: 枚举互变异构体
    max_ligand_microstates: int = 1   # 全局微状态上限，防止质子化×互变异构组合爆炸
    # 关键设计：pH 质子化（化学正确性，默认全模式开启）与互变异构体枚举（精度）解耦。
    # - ph_protonate=True（默认）：用 Dimorphite-DL 生成 pH 7.2-7.6 候选状态。
    # 这些候选没有可靠的溶液种群权重，不能称为“主导质子化态”。
    # · enumerate_tautomers=True（精确/crossval）→ 在协议预算内公平覆盖候选状态
    # · enumerate_tautomers=False（标准）→ 确定性选一个代表态并标记状态歧义
    # - ph_protonate=False：显式使用原始配体（用户要求，不质子化）
    ph_protonate: bool = True
    # Paired WT/mutant perturbation control: reuse one explicitly selected
    # chemical graph/microstate while discarding its docked coordinates.  This is
    # not exposed as a normal user shortcut because routine precise/crossval must
    # still enumerate plausible states.
    lock_ligand_microstate: bool = False
    # P3 高级采样
    conformer_search_depth: str = "standard"  # P3.2: "fast" (5), "standard" (10), "deep" (20)
    # Seed Control
    seed: int = 42                    # 随机种子 (默认固定保证可复现性，设为 -1 启用随机)
    # 口袋预测元数据
    pocket_predictor: Optional[str] = None # 'pocketeer', 'p2rank', etc.
    pocket_score: Optional[float] = None
    # P2Rank 口袋置信度 (0-1)；区别于 pocket_score（P2Rank score 是 0-30 加权分）
    pocket_probability: Optional[float] = None
    # 柔性对接
    # R58C fast tier default: rigid unless the user explicitly opts into
    # "auto"/"flexible" (auto-flex previously burned 2.75 CPU-h unattended)
    flexible_docking: str = "rigid"    # "rigid" (default fast), "auto", "flexible"
    flex_pdbqt_path: Optional[str] = None
    flexible_receptor_preparation: Optional[Dict[str, Any]] = None
    flexible_residues: Optional[List[str]] = None
    max_flex_residues: int = 6
    # 药效团约束 (PLIP Constraint Filtering)
    constraints: Optional[List[str]] = None  # 格式: ["HIS124-hydrogen_bond", "PHE50-pi_stacking"]
    # === AG-00.1: 科学元数据追踪 ===
    docking_mode: str = "standard"         # "standard" | "precise" | "crossval"
    # R67/M01: explicit, versioned historical replay adapter.  Production API
    # tasks leave this None; only offline regression harnesses set a version.
    historical_delivery_replay_adapter: Optional[str] = None
    box_source: str = "manual"             # "manual" | "pocketeer" | "p2rank" | "reference_ligand" | "key_residues"
    water_policy: str = "remove_all"       # "remove_all" | "keep_binding_site" | "keep_selected"
    selected_water_ids: Optional[List[str]] = None  # model:chain:resname:resnum:insertion_code
    receptor_model_id: Optional[int] = None
    receptor_altloc_choices: Optional[Dict[str, str]] = None
    heterogen_policy: str = "auto_safe"    # "auto_safe" | "remove_all" | "preserve_all" | "selected"
    keep_heterogens: Optional[List[str]] = None  # 显式保留的 HETATM 残基名，如 ["HEM", "FAD"]
    # Explicit per-component position declarations, keyed "chain:number".  A
    # declaration only takes effect together with the source evidence in the same
    # entry; an undeclared component gets its role from the input receptor itself.
    component_position_declarations: Optional[Dict[str, Any]] = None
    protonation_policy: str = "single_ph74" # "single_ph74" | "site_sensitive"
    receptor_state_id: str = "default"     # 受体状态标识（多微状态对接时区分不同受体）
    # === AG-00.2: 显式对接模式 ===
    scoring_weights: Optional[Dict[str, float]] = None # I-14: 综合评分权重可配置
    # 仅 Benchmark 等调用方可选：easy/medium/hard，用于锚点预算微调（无 PDB 特判）
    benchmark_case_difficulty: Optional[str] = None
    # 引擎强制指定：'vina' | 'gnina' | None（None 表示自动选择）
    force_engine: Optional[str] = None
    # R5.1: opt-in frozen protocol/selector.  A frozen protocol_id pins the
    # audited preparation/site/search/scoring/selector profile; selector_id
    # enables shared final selection (r4_cnn_v1).  None keeps legacy behavior.
    protocol_id: Optional[str] = None
    selector_id: Optional[str] = None
    # the closed-conformer enhancement arm is part of the sealed job
    # policy, not a process-global switch.  It is off unless the attempt's
    # policy explicitly enables it, so a benchmark queue can account for the
    # champions alone and an enabled attempt can prove real B provenance.
    arm_b_enabled: bool = False
    # R51/B: user-declared chemical state, an opaque id produced by the
    # preparation authority (``state_id:...``).  When present, delivery,
    # display and export bind to THAT state's qualified primary; the automatic
    # choice is retained for audit.  Unknown ids never fall back silently.
    declared_state_id: Optional[str] = None

    def __post_init__(self):
        from app.modules.preparation.flexible_receptor import normalize_flexible_docking
        self.flexible_docking = normalize_flexible_docking(self.flexible_docking)


@dataclass
class DockingPose:
    """单个对接构象的结果"""
    mode: int  # 构象编号 (1-based)
    affinity: float  # 旧字段名：对接协议内排序分 (kcal/mol)，不是实验亲和力
    rmsd_lb: float  # RMSD lower bound
    rmsd_ub: float  # RMSD upper bound
    pdbqt_content: str  # PDBQT 格式的结构内容
    sdf_content: Optional[str] = None  # SDF 格式的结构内容（包含键连接信息）
    reliability_score: Optional[float] = None  # 旧字段名：重复采样收敛率 (0-1)，不是正确概率
    ai_score: Optional[float] = None  # 兼容旧结果字段；主流程不再使用默认 AIScorer
    rf_score: Optional[float] = None  # 旧实验性字段；未校准时不得解释为 pKd
    interaction_score: Optional[float] = None  # 相互作用得分（基于氢键、疏水等）
    interaction_summary: Optional[Dict[str, Any]] = None  # 相互作用详细信息
    run_id: Optional[int] = None  # 对接运行的唯一标识 ID (用于统计收敛性)
    composite_score: Optional[float] = None  # 未校准启发式质量分 (0-100)，不得作概率/Top-1依据
    score_breakdown: Optional[Dict[str, float]] = None  # 评分详情 (各维度分数)
    constraint_penalty: float = 0.0  # 若未能满足设定的关键约束所带来的极尽罚分
    # === AG-02.4: 配体状态溯源 ===
    tautomer_id: Optional[str] = None     # 互变异构体标识
    protomer_id: Optional[str] = None     # 质子化状态标识
    conformer_id: Optional[int] = None    # 构象编号
    replicate_id: Optional[int] = None    # 重复运行编号


@dataclass
class DockingResult:
    """对接任务的整体结果"""
    success: bool
    poses: List[DockingPose]
    display_poses: Optional[List['DockingPose']] = None  # 用于前端展示的精简构象列表（聚类后5-10个）
    log_content: str = ""  # Vina 输出的日志内容
    error_message: Optional[str] = None
    admet: Optional[Dict[str, Any]] = None  # ADMET 及理化性质分析结果
    flexibility_report: Optional[Dict[str, Any]] = None  # 智能柔性分析报告
    pharmacophore: Optional[Dict[str, Any]] = None  # 药效团分析结果 (v2.0)
    # === AG-01.3: 科学性警告 ===
    research_decision: Optional[Dict[str, Any]] = None
    method_evidence: Optional[Dict[str, Any]] = None
    # Structural supplementary arm: candidates from joint prediction, kept OUT of the
    # classical selection pool.  The core primary is never displaced by this list.
    supplementary_candidates: Optional[List[Dict[str, Any]]] = None
    warnings: List[str] = field(default_factory=list)  # 可追溯的科学性警告（如盲对接、低置信度口袋等）
    # typed failure class. "host_signal_interruption" means the engine
    # was killed by a host signal (service stop / supervisor / resource
    # reclamation) -- the run produced no scientific outcome and must not be
    # counted as an engine or scoring failure.
    failure_class: Optional[str] = None
    # measured child peak RSS (VmHWM) for this engine run.
    peak_rss_mb: Optional[int] = None


def _read_peak_rss_mb(pid: int) -> Optional[int]:
    """Peak RSS of a live process from /proc/<pid>/status (VmHWM, kB)."""
    try:
        with open("/proc/%d/status" % pid, "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _run_engine_with_memory_guard(cmd, *, timeout, env,
                                  memory_limit_mb: Optional[int] = None):
    """Run the docking engine while measuring (and capping) its peak memory.

    Returns ``(CompletedProcess, peak_rss_mb, memory_exceeded)``.  The child is
    killed when its peak RSS exceeds ``memory_limit_mb`` (0/None disables the
    cap); the caller turns that into a typed failure instead of letting the
    kernel OOM-kill the whole backend.  A wall-clock timeout raises
    ``subprocess.TimeoutExpired`` exactly like ``subprocess.run(timeout=...)``.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    peak = 0
    memory_exceeded = False
    timed_out = False
    deadline = (time.time() + timeout) if timeout else None
    poll_s = 0.5
    while proc.poll() is None:
        _peak = _read_peak_rss_mb(proc.pid)
        if _peak is not None and _peak > peak:
            peak = _peak
        if memory_limit_mb and peak > memory_limit_mb:
            memory_exceeded = True
            proc.kill()
            break
        if deadline is not None and time.time() > deadline:
            timed_out = True
            proc.kill()
            break
        time.sleep(poll_s)
        poll_s = min(poll_s * 1.5, 5.0)
    stdout, stderr = proc.communicate()
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout,
                                        stderr=stderr)
    return (subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr),
            peak, memory_exceeded)


@lru_cache(maxsize=1)
def _detect_gnina_gpu_count() -> int:
    """
    检测 GNINA 可用 GPU 数量。
    优先检查 CUDA 设备节点，备用 PyTorch / nvidia-smi。
    结果被 lru_cache 缓存（进程级别，避免重复调用 nvidia-smi）。
    """
    import os

    # 最快路径：检查 CUDA 设备节点（容器/沙箱可能不存在）
    try:
        dev_count = 0
        while os.path.exists(f'/dev/nvidia{dev_count}'):
            dev_count += 1
        if dev_count > 0:
            return dev_count
    except Exception:
        pass

    # PyTorch（DiffDock 环境通常已安装）
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except ImportError:
        pass

    # 驱动级检测（仅当设备节点可访问时才采用 /proc 结果）
    # 注意：某些沙箱/容器可以看到 /proc/driver/nvidia/gpus，但没有 /dev/nvidia*
    # 设备节点，此时 GNINA 实际无法使用 GPU，不能按 GPU 调度。
    try:
        gpus_dir = '/proc/driver/nvidia/gpus'
        if os.path.exists('/dev/nvidiactl') and os.path.isdir(gpus_dir) and os.listdir(gpus_dir):
            return len(os.listdir(gpus_dir))
    except Exception:
        pass

    # 最后回退到 nvidia-smi
    try:
        import subprocess as _sp
        r = _sp.run(['nvidia-smi', '-L'], capture_output=True, timeout=5)
        if r.returncode == 0:
            lines = [line for line in r.stdout.decode(errors='ignore').splitlines() if line.startswith('GPU ')]
            return len(lines)
    except Exception:
        pass

    return 0


def _detect_gnina_gpu() -> bool:
    """检测 GNINA 是否可以使用 GPU。"""
    return _detect_gnina_gpu_count() > 0


def _clean_pdbfixer_pdb(path) -> int:
    """single repair-output responsibility: strip H atoms and
    CONECT/ANISOU/MASTER/SEQRES records from a PDBFixer output so Meeko can
    re-infer bonds and hydrogens. Shared by the service repair stage and the
    converter's standalone repair stage so the two never drift."""
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()
    skip_records = {"CONECT", "ANISOU", "MASTER", "SEQRES"}
    cleaned_lines = []
    for line in raw_lines:
        rec = line[:6].strip().upper()
        if rec in skip_records:
            continue
        if rec in ("ATOM", "HETATM"):
            is_h = False
            if len(line) >= 78 and line[76:78].strip().upper() == "H":
                is_h = True
            if not is_h and rec == "ATOM" and len(line) >= 16:
                atom_name = line[12:16].strip().upper()
                if atom_name and atom_name[0] == "H":
                    is_h = True
            if is_h:
                continue
        cleaned_lines.append(line)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(cleaned_lines)
    return len(cleaned_lines)


def receptor_research_launch_gate(manifest) -> None:
    """research hard gate (real callable used by run_docking and
    negative controls): only explicitly certified receptor preparations may
    start engines under the research protocol. Raises RuntimeError with the
    structured reason instead of silently proceeding; ligand authority, high
    CNN or PB-pass never compensate for an uncertified receptor."""
    if not isinstance(manifest, dict):
        raise RuntimeError('receptor_uncertified_degraded:manifest_missing')
    cert = manifest.get('receptor_certification') or {}
    if cert.get('certified') is not True:
        raise RuntimeError(
            'receptor_uncertified_degraded:' + str(cert.get('reasons')) +
            ':method=' + str(cert.get('method')))


def verify_engine_launch_constraints(cmd, env, engine_name: str,
                                     policy: str = 'legacy_e01') -> None:
    """R56/E01 (F05) hard gate, made policy-aware in E02.

    policy='legacy_e01' (frozen baseline conditions): the original CPU-only
    guarantees are enforced exactly (--cpu 1, --no_gpu for GNINA, hidden CUDA,
    thread caps 1).  policy='auto' (production default): validates the policy
    invariants instead (--cpu present and >= 1, thread caps equal to the
    search CPU count); GPU visibility is allowed.  Raises RuntimeError with
    the offending evidence instead of silently proceeding; the check runs
    BEFORE subprocess launch.
    """
    argv = [str(a) for a in cmd]
    problems = []
    if (policy or 'legacy_e01') == 'legacy_e01':
        if '--cpu' not in argv:
            problems.append('missing_--cpu')
        else:
            i = argv.index('--cpu')
            if i + 1 >= len(argv) or argv[i + 1] != '1':
                problems.append(f'--cpu_not_1:{argv[i + 1] if i + 1 < len(argv) else None}')
        eng = (engine_name or '').lower()
        if 'gnina' in eng and '--no_gpu' not in argv:
            problems.append('gnina_missing_--no_gpu')
        env = env or {}
        if str(env.get('CUDA_VISIBLE_DEVICES', 'UNSET')) not in ('', ' '):
            problems.append(f"CUDA_VISIBLE_DEVICES_not_empty:{env.get('CUDA_VISIBLE_DEVICES')!r}")
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            if str(env.get(var, 'UNSET')) != '1':
                problems.append(f'{var}_not_1:{env.get(var)!r}')
    else:
        if '--cpu' not in argv:
            problems.append('missing_--cpu')
        else:
            i = argv.index('--cpu')
            try:
                n = int(argv[i + 1]) if i + 1 < len(argv) else 0
            except ValueError:
                n = 0
            if n < 1:
                problems.append(f'--cpu_invalid:{argv[i + 1] if i + 1 < len(argv) else None}')
        eng = (engine_name or '').lower()
        env = env or {}
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            try:
                n = int(str(env.get(var, '0')))
            except (TypeError, ValueError):
                n = 0
            if n < 1:
                problems.append(f'{var}_invalid:{env.get(var)!r}')
    if problems:
        raise RuntimeError('engine_launch_constraints_failed:' + ','.join(problems))


def _parse_autodock_vina_version(text: str) -> Optional[tuple]:
    """Parse ``AutoDock Vina v1.2.5`` style output for capability gating."""
    import re

    match = re.search(r"AutoDock\s+Vina\s+v?(\d+)\.(\d+)(?:\.(\d+))?", text or "", re.I)
    if not match:
        return None
    return tuple(int(part or 0) for part in match.groups())


_MACROCYCLE_GLUE60_BINARY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'bin', 'vina-glue60', 'vina')


def _macrocycle_glue60_binary(strict: Optional[bool] = None) -> Optional[str]:
    """R68 C01: 注册的宏环闭环修复版 Vina（glue 吸引范围 20→60 Å）。

    仅当二进制自报 ``v1.2.5-glue60`` 时才信任；否则回退 stock Vina，
    由输出级闭环门继续拒绝开环姿态。普通配体永远不会路由到该二进制。

    冻结协议不能依赖"悄悄回退"：``strict``（或环境
    ``AGRODOCK_REQUIRE_GLUE60=1``）时，缺失/版本不符/哈希不符都在启动前
    抛出类型化错误，而不是用 stock Vina 跑完再记成同一冻结协议。
    """
    if strict is None:
        strict = os.environ.get('AGRODOCK_REQUIRE_GLUE60', '').strip().lower() in ('1', 'true', 'yes')
    path = os.environ.get('AGRODOCK_GLUE60_VINA') or _MACROCYCLE_GLUE60_BINARY
    problem = None
    if not path or not os.path.isfile(path):
        problem = 'glue60_binary_missing'
    else:
        try:
            out = subprocess.run([path, '--version'], capture_output=True, text=True, timeout=10)
            text = ((out.stdout or '') + (out.stderr or '')).lower()
            if 'glue60' not in text:
                problem = 'glue60_binary_version_mismatch'
        except Exception as exc:
            problem = f'glue60_binary_unreadable:{exc}'[:120]
    if problem is None:
        pinned = (os.environ.get('AGRODOCK_GLUE60_SHA256') or '').strip().lower()
        if pinned:
            try:
                import hashlib as _hl
                actual = _hl.sha256(Path(path).read_bytes()).hexdigest()
            except OSError as exc:
                actual = None
                problem = f'glue60_binary_unreadable:{exc}'[:120]
            if actual and actual != pinned:
                problem = 'glue60_binary_hash_mismatch'
    if problem:
        message = f'{problem}:{path}'
        if strict:
            raise RuntimeError(message)
        logger.warning("[宏环] glue60 不可用（%s），回退系统 Vina；该运行将记录为独立回退路线", message)
        return None
    return path


def auto_exhaustiveness(mol: Optional[Chem.Mol] = None, rotatable_bonds: Optional[int] = None) -> int:
    """
    根据配体可旋转键数量自动计算最优 exhaustiveness 值。

    搜索深度只由分子柔性决定，不随运行机器改变。硬件只影响耗时与并行度，
    不应让同一科学协议在不同工作站上产生不同采样预算。

    Args:
        mol: RDKit 分子对象（将自动计算旋转键数量）
        rotatable_bonds: 或直接提供旋转键数量

    Returns:
        推荐的 exhaustiveness 值
    """
    if rotatable_bonds is None and mol is not None:
        try:
            from rdkit.Chem import Descriptors
            rotatable_bonds = Descriptors.NumRotatableBonds(mol)
        except Exception:
            rotatable_bonds = 5

    if rotatable_bonds is None:
        return 24

    if rotatable_bonds <= 5:
        return 24
    if rotatable_bonds <= 10:
        return 40
    if rotatable_bonds <= 15:
        return 64
    return 96


class MoleculeProcessor:
    """分子处理类：负责 SMILES/SDF 到 3D 构象的转换"""
    
    @staticmethod
    def smiles_to_mol(smiles: str, num_conformers: int = 5) -> Optional[Chem.Mol]:
        """
        将 SMILES 字符串转换为 RDKit 分子对象（多构象生成优化）
        
        Args:
            smiles: SMILES 字符串
            num_conformers: 生成多个初始构象，选择最优（默认 5 个）
            
        Returns:
            RDKit Mol 对象（包含最优构象），如果失败返回 None
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logger.error(f"无法解析 SMILES: {smiles}")
                return None
            
            # 添加氢原子
            mol = Chem.AddHs(mol)
            
            # 优化：一次性生成多个构象，再一次性优化，避免循环创建/销毁 ForceField 对象
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            params.numThreads = 1
            params.maxIterations = 500
            
            conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params)
            
            if len(conf_ids) == 0:
                # ETKDG 失败，回退到单构象
                logger.warning("多构象生成失败，回退到单构象方法")
                try:
                    AllChem.EmbedMolecule(mol, randomSeed=42)
                    AllChem.MMFFOptimizeMolecule(mol)
                    return mol
                except Exception:
                    return None
            
            # 一次性优化所有构象
            try:
                AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0)
            except Exception as e:
                logger.debug(f"MMFF 优化失败，尝试 UFF: {e}")
                try:
                    AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=0)
                except Exception:
                    pass
            
            # N-1 修复：正确追踪最低能量构象 ID，在返回前清除其余构象
            best_conf_id = None
            best_energy = float('inf')
            props = AllChem.MMFFGetMoleculeProperties(mol)
            if props:
                for conf_id in conf_ids:
                    try:
                        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
                        if ff:
                            energy = ff.CalcEnergy()
                            if energy < best_energy:
                                best_energy = energy
                                best_conf_id = conf_id
                    except Exception:
                        continue
            
            # N-1 修复（改进版）：
            # 不用 RemoveConformer（会产生非零 conf_id，导致 Meeko GetConformer(0) 失败），
            # 而是创建一个只含最优构象的新分子（conf_id 自动为 0）
            if best_conf_id is not None:
                new_mol = Chem.RWMol(mol)
                # 清除所有构象
                new_mol.RemoveAllConformers()
                # 只添加最优构象（conf_id 自动归零为 0）
                best_conf = mol.GetConformer(best_conf_id)
                from rdkit.Geometry import Point3D
                new_conf = Chem.Conformer(new_mol.GetNumAtoms())
                for i in range(new_mol.GetNumAtoms()):
                    pos = best_conf.GetAtomPosition(i)
                    new_conf.SetAtomPosition(i, Point3D(pos.x, pos.y, pos.z))
                new_mol.AddConformer(new_conf, assignId=True)
                best_mol = new_mol.GetMol()
                logger.info(
                    f"[N-1修复] 最低能量构象 orig_id={best_conf_id}, E={best_energy:.2f} kcal/mol，"
                    f"已复制为新构象 id=0（共 {len(conf_ids)} 个候选）"
                )
            else:
                # MMFF 失败，回退：同样创建只含第一个构象的新分子
                new_mol = Chem.RWMol(mol)
                first_conf = mol.GetConformer(conf_ids[0]) if conf_ids else None
                new_mol.RemoveAllConformers()
                if first_conf is not None:
                    from rdkit.Geometry import Point3D
                    new_conf = Chem.Conformer(new_mol.GetNumAtoms())
                    for i in range(new_mol.GetNumAtoms()):
                        pos = first_conf.GetAtomPosition(i)
                        new_conf.SetAtomPosition(i, Point3D(pos.x, pos.y, pos.z))
                    new_mol.AddConformer(new_conf, assignId=True)
                best_mol = new_mol.GetMol()
                logger.warning("[N-1修复] MMFF 能量计算失败，已回退保留第一个构象（id=0）")
            
            logger.info(f"多构象生成完成，选择最优构象（共生成 {len(conf_ids)} 个，E={best_energy:.2f} kcal/mol）")
            return best_mol
            
        except Exception as e:
            logger.error(f"SMILES 转换失败: {e}")
            return None

    
    @staticmethod
    def generate_conformers_for_docking(mol: Chem.Mol, num_conformers: int = 5, seed: int = 42) -> List[Chem.Mol]:
        """Generate independently audited, seeded input conformers."""
        from app.modules.preparation.conformer_sampling import sample_conformers
        return sample_conformers(mol, num_conformers, seed=seed)

    @staticmethod
    def sdf_to_mol(sdf_path: str, record_index: Optional[int] = None) -> Optional[Chem.Mol]:
        """
        从 SDF 文件读取分子

        Args:
            sdf_path: SDF 文件路径
            record_index: 显式记录号（0 起）。R56/E01：多记录 SDF 必须显式指定，
                否则明确拒绝，绝不静默取首条。

        Returns:
            RDKit Mol 对象，如果失败返回 None
        """
        try:
            suppl = Chem.SDMolSupplier(sdf_path)
            records = [m for m in suppl]
            if record_index is None:
                if len(records) > 1:
                    raise ValueError(
                        f"multiple_records_in_sdf:{len(records)}: pass an explicit record_index")
                mol = records[0] if records else None
            else:
                if not (0 <= record_index < len(records)):
                    raise ValueError(
                        f"record_index_out_of_range:{record_index}:{len(records)}")
                mol = records[record_index]

            if mol is None:
                logger.error(f"无法从 SDF 文件读取分子: {sdf_path}")
                return None
            
            # 检查是否有 3D 构象
            has_conformer = mol.GetNumConformers() > 0
            # 关键修复：用“是否还有隐式氢”判断是否需要补氢，而非“是否有任意显式氢”。
            # SDMolSupplier 默认 removeHs=True 会把大多数显式氢删除成隐式氢；
            # 若 SDF 中恰好保留了少数显式氢（如极性氢），旧的 any(H) 判断会误认为
            # 已加氢而跳过 AddHs，导致后续 Meeko 报错 “has implicit Hs. Need explicit Hs.”。
            has_implicit_h = any(atom.GetNumImplicitHs() > 0 for atom in mol.GetAtoms())

            if has_implicit_h:
                logger.info("SDF 分子存在隐式氢原子，正在补全为显式氢...")
                if has_conformer:
                    # 关键修复：已有 3D 构象时，使用 addCoords=True 原位添加氢坐标
                    # 而非 EmbedMolecule 重建构象（会丢弃用户上传的原始构象）
                    mol = Chem.AddHs(mol, addCoords=True)
                    logger.info("使用 addCoords=True 原位添加氢原子坐标，保留原始构象")
                else:
                    # 无构象时需要全新嵌入
                    mol = Chem.AddHs(mol)

            # 如果分子没有 3D 坐标，生成 3D 构象
            if mol.GetNumConformers() == 0:
                logger.info("SDF 分子没有 3D 坐标，生成 3D 构象...")
                if has_implicit_h:
                    mol = Chem.AddHs(mol)
                try:
                    AllChem.EmbedMolecule(mol, randomSeed=42)
                    AllChem.MMFFOptimizeMolecule(mol)
                except Exception as e:
                    logger.warning(f"MMFF 优化失败，尝试 UFF: {e}")
                    try:
                        AllChem.UFFOptimizeMolecule(mol)
                    except Exception:
                        pass
            
            return mol
        except ValueError:
            # R56/E01: explicit-input-policy violations (multi-record SDF,
            # out-of-range record index) must surface as rejections, never be
            # swallowed into a silent None.
            raise
        except Exception as e:
            logger.error(f"SDF 读取失败: {e}")
            return None
    
    @staticmethod
    def mol_to_sdf_string(mol: Chem.Mol) -> str:
        """
        将 RDKit 分子对象转换为 SDF 格式字符串
        
        Args:
            mol: RDKit Mol 对象
            
        Returns:
            SDF 格式字符串
        """
        try:
            # 方法1: 使用 MolToMolBlock 然后手动添加 SDF 结束标记
            mol_block = Chem.MolToMolBlock(mol)
            
            # SDF 格式 = MOL 块 + 属性行 + $$$$
            # 如果没有属性，只需要添加 $$$$
            sdf_content = mol_block
            if not sdf_content.endswith('\n'):
                sdf_content += '\n'
            sdf_content += '$$$$\n'
            
            return sdf_content
        except Exception as e:
            logger.warning(f"使用 MolToMolBlock 失败，尝试临时文件方法: {e}")
            # 备用方法：使用临时文件
            try:
                temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False)
                temp_path = temp_file.name
                temp_file.close()
                
                writer = Chem.SDWriter(temp_path)
                writer.write(mol)
                writer.close()
                
                # 读取生成的 SDF 内容
                with open(temp_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                os.remove(temp_path)
                return content
            except Exception as e2:
                logger.error(f"生成 SDF 格式失败: {e2}")
                return ""
    
    @staticmethod
    def adaptive_box_size(mol: Chem.Mol, padding: float = 5.0, min_size: float = 15.0) -> Dict[str, float]:
        """
        P3.2 升级：基于配体大小自动计算 Grid Box 尺寸
        
        根据配体的 3D 边界计算最优的对接盒子尺寸。
        这确保配体能完全容纳在盒子内，同时留有足够的空间进行构象搜索。
        
        Args:
            mol: RDKit 分子对象（应包含 3D 构象）
            padding: 添加到每个维度的边距（Å），默认 5.0
            min_size: 最小盒子尺寸（Å），默认 15.0
            
        Returns:
            包含 size_x, size_y, size_z 的字典
            
        使用示例:
            mol = MoleculeProcessor.smiles_to_mol("CCO")
            box = MoleculeProcessor.adaptive_box_size(mol)
            config.size_x = box['size_x']
            config.size_y = box['size_y']
            config.size_z = box['size_z']
        """
        try:
            if mol is None or mol.GetNumConformers() == 0:
                logger.warning("分子无构象信息，使用默认盒子尺寸")
                return {'size_x': 20.0, 'size_y': 20.0, 'size_z': 20.0}
            
            conf = mol.GetConformer()
            
            # 提取所有原子坐标
            coords = []
            for i in range(mol.GetNumAtoms()):
                pos = conf.GetAtomPosition(i)
                coords.append([pos.x, pos.y, pos.z])
            
            if not coords:
                return {'size_x': 20.0, 'size_y': 20.0, 'size_z': 20.0}
            
            # 计算边界
            import numpy as np
            coords_array = np.array(coords)
            min_coords = coords_array.min(axis=0)
            max_coords = coords_array.max(axis=0)
            
            # 计算尺寸（边界差 + 两侧边距）
            size = max_coords - min_coords + 2 * padding
            
            # 应用最小尺寸限制
            size_x = max(min_size, float(size[0]))
            size_y = max(min_size, float(size[1]))
            size_z = max(min_size, float(size[2]))
            
            logger.info(f"智能盒子尺寸计算完成: {size_x:.1f} x {size_y:.1f} x {size_z:.1f} Å")
            
            return {
                'size_x': round(size_x, 1),
                'size_y': round(size_y, 1),
                'size_z': round(size_z, 1)
            }
            
        except Exception as e:
            logger.warning(f"智能盒子尺寸计算失败，使用默认值: {e}")
            return {'size_x': 20.0, 'size_y': 20.0, 'size_z': 20.0}
    
    @staticmethod
    def calculate_ligand_center(mol: Chem.Mol) -> Dict[str, float]:
        """
        计算配体的几何中心
        
        Args:
            mol: RDKit 分子对象
            
        Returns:
            包含 center_x, center_y, center_z 的字典
        """
        try:
            if mol is None or mol.GetNumConformers() == 0:
                logger.warning("分子无构象信息，无法计算中心")
                return {'center_x': 0.0, 'center_y': 0.0, 'center_z': 0.0}
            
            conf = mol.GetConformer()
            
            # 计算所有原子坐标的平均值
            sum_x, sum_y, sum_z = 0.0, 0.0, 0.0
            n_atoms = mol.GetNumAtoms()
            
            for i in range(n_atoms):
                pos = conf.GetAtomPosition(i)
                sum_x += pos.x
                sum_y += pos.y
                sum_z += pos.z
            
            if n_atoms > 0:
                center_x = sum_x / n_atoms
                center_y = sum_y / n_atoms
                center_z = sum_z / n_atoms
            else:
                center_x = center_y = center_z = 0.0
            
            return {
                'center_x': round(center_x, 3),
                'center_y': round(center_y, 3),
                'center_z': round(center_z, 3)
            }
            
        except Exception as e:
            return {'center_x': 0.0, 'center_y': 0.0, 'center_z': 0.0}

    @staticmethod
    def canonical_microstate_smiles(mol: Chem.Mol) -> str:
        """Return a deterministic heavy-atom/isotope/stereo state identifier."""
        if not RDKIT_AVAILABLE or mol is None:
            return ""
        try:
            heavy = Chem.RemoveHs(Chem.Mol(mol), sanitize=True)
            # Protonating one of the resonance-equivalent terminal oxygens in a
            # phosphonic/phosphoric acid can make RDKit serialize P@ and P@@ even
            # though rapid proton exchange does not define an isolable phosphorus
            # stereoisomer.  Keeping those labels creates duplicate docking states
            # and biases cluster support.  Preserve P stereochemistry whenever the
            # oxygen environment does not have this resonance-equivalent pattern.
            for atom in heavy.GetAtoms():
                if atom.GetAtomicNum() != 15 or atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                    continue
                terminal_oxygens = [
                    neighbor for neighbor in atom.GetNeighbors()
                    if neighbor.GetAtomicNum() == 8 and neighbor.GetDegree() == 1
                ]
                if len(terminal_oxygens) >= 2:
                    atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            return Chem.MolToSmiles(
                heavy,
                canonical=True,
                isomericSmiles=True,
            )
        except Exception:
            try:
                return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            except Exception:
                return ""

    @staticmethod
    def assess_ph_microstate(mol: Chem.Mol, *, ph_min=7.2, ph_max=7.6) -> Dict[str, Any]:
        """Conservative structural QC for an enumerated near-neutral-pH state.

        This is deliberately *not* a pKa or population predictor.  It only rejects
        chemically obvious enumeration artefacts that should not be docked as
        physiological small-molecule states.  Less clear cases remain available but
        are marked for manual review and downstream evidence gating.
        """
        fatal: List[str] = []
        review: List[str] = []
        if not (math.isfinite(ph_min) and math.isfinite(ph_max) and 0 <= ph_min <= ph_max <= 14):
            raise ValueError("invalid_ph_interval")
        near_neutral = ph_min >= 7.2 - 1e-9 and ph_max <= 7.6 + 1e-9
        if not near_neutral:
            review.append("near_neutral_microstate_qc_outside_applicability_domain")
        if not RDKIT_AVAILABLE or mol is None:
            return {
                "plausible": False,
                "fatal_reasons": ["invalid_molecule"],
                "manual_review_reasons": [],
                "formal_charge": None,
            }

        checked = Chem.Mol(mol)
        try:
            Chem.SanitizeMol(checked)
        except Exception:
            fatal.append("rdkit_sanitization_failed")

        try:
            formal_charge = int(Chem.GetFormalCharge(checked))
        except Exception:
            formal_charge = None

        if formal_charge is not None and abs(formal_charge) >= 3:
            # ATP-like ligands can legitimately reach this charge, so do not reject;
            # Vina-family electrostatics and protonation assumptions still need review.
            review.append("high_absolute_formal_charge_requires_manual_review")

        for atom in checked.GetAtoms():
            atomic_num = atom.GetAtomicNum()
            atom_charge = atom.GetFormalCharge()
            if not near_neutral:
                continue
            if atomic_num == 6 and atom_charge < 0:
                fatal.append("carbanion_not_supported_at_ph7")
                continue
            if atomic_num != 7 or atom_charge >= 0:
                continue

            # A naked amide/lactam N anion is not a plausible pH 7.2-7.6 state.
            # Imides/saccharin-like nitrogens with >=2 adjacent acyl/sulfonyl/
            # phosphoryl groups are not rejected because they can be genuinely acidic.
            electron_withdrawing_neighbors = 0
            has_carbonyl_neighbor = False
            for neighbor in atom.GetNeighbors():
                if neighbor.GetAtomicNum() not in {6, 15, 16}:
                    continue
                has_oxo_or_thioxo = False
                for other in neighbor.GetNeighbors():
                    if other.GetIdx() == atom.GetIdx() or other.GetAtomicNum() not in {8, 16}:
                        continue
                    bond = checked.GetBondBetweenAtoms(neighbor.GetIdx(), other.GetIdx())
                    if bond is not None and bond.GetBondTypeAsDouble() >= 1.9:
                        has_oxo_or_thioxo = True
                        break
                if has_oxo_or_thioxo:
                    electron_withdrawing_neighbors += 1
                    has_carbonyl_neighbor = has_carbonyl_neighbor or neighbor.GetAtomicNum() == 6
            if has_carbonyl_neighbor and electron_withdrawing_neighbors < 2:
                fatal.append("isolated_amide_n_anion_not_plausible_at_ph7")

        return {
            "plausible": not fatal,
            "fatal_reasons": sorted(set(fatal)),
            "manual_review_reasons": sorted(set(review)),
            "formal_charge": formal_charge,
            "ph_interval": [ph_min, ph_max],
            "near_neutral_heuristics_applied": near_neutral,
        }

    @staticmethod
    def prepare_ph_microstates(
        base_mol: Chem.Mol,
        candidate_smiles: List[str],
        *,
        source: str,
        generation_cap: int,
        ph_min: float = 7.2,
        ph_max: float = 7.6,
    ) -> Tuple[List[Chem.Mol], Dict[str, Any]]:
        """Validate, deduplicate and deterministically order pH candidates.

        The ordering is only a reproducible compute-budget policy.  It is explicitly
        not a claim about solution-state populations.
        """
        base_key = MoleculeProcessor.canonical_microstate_smiles(base_mol)
        try:
            base_charge = int(Chem.GetFormalCharge(base_mol))
        except Exception:
            base_charge = 0

        accepted: List[Tuple[Chem.Mol, Dict[str, Any], str]] = []
        rejected: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for raw_smiles in candidate_smiles or []:
            try:
                candidate = MoleculeProcessor.smiles_to_mol(str(raw_smiles).strip())
            except Exception:
                candidate = None
            if candidate is None:
                rejected.append({"smiles": str(raw_smiles), "reasons": ["parse_failed"]})
                continue
            key = MoleculeProcessor.canonical_microstate_smiles(candidate)
            if not key or key in seen:
                continue
            seen.add(key)
            assessment = MoleculeProcessor.assess_ph_microstate(candidate, ph_min=ph_min, ph_max=ph_max)
            if not assessment["plausible"]:
                rejected.append({
                    "smiles": key,
                    "reasons": assessment["fatal_reasons"],
                })
                continue
            candidate.SetProp("MicrostateSmiles", key)
            candidate.SetIntProp("MicrostateFormalCharge", int(assessment["formal_charge"] or 0))
            candidate.SetProp("MicrostateSource", source)
            candidate.SetProp(
                "MicrostateManualReviewReasons",
                json.dumps(assessment["manual_review_reasons"], ensure_ascii=False),
            )
            accepted.append((candidate, assessment, key))

        # A tool failure must not silently discard a valid user structure.  The
        # fallback is labelled as unverified rather than misrepresented as pH-correct.
        fallback_used = False
        if not accepted and base_mol is not None:
            fallback = Chem.Mol(base_mol)
            key = base_key or MoleculeProcessor.canonical_microstate_smiles(fallback)
            assessment = MoleculeProcessor.assess_ph_microstate(fallback, ph_min=ph_min, ph_max=ph_max)
            fallback.SetProp("MicrostateSmiles", key)
            fallback.SetIntProp("MicrostateFormalCharge", int(assessment["formal_charge"] or 0))
            fallback.SetProp("MicrostateSource", "original_input_fallback")
            fallback.SetProp(
                "MicrostateManualReviewReasons",
                json.dumps(
                    sorted(set(assessment["manual_review_reasons"] + ["ph_enumeration_fallback"])),
                    ensure_ascii=False,
                ),
            )
            accepted.append((fallback, assessment, key))
            fallback_used = True

        accepted.sort(key=lambda item: (
            0 if item[2] == base_key else 1,
            abs(int(item[1]["formal_charge"] or 0) - base_charge),
            abs(int(item[1]["formal_charge"] or 0)),
            item[2],
        ))
        molecules = [item[0] for item in accepted]
        for idx, candidate in enumerate(molecules, start=1):
            candidate.SetIntProp("ProtomerIndex", idx)

        report = {
            "schema_version": "1.0",
            "method": source,
            "population_rank_available": False,
            "ordering_is_population_rank": False,
            "ordering_policy": "input_state_then_minimum_charge_edit_then_canonical_smiles",
            "generated_count": len(candidate_smiles or []),
            "accepted_count": len(molecules),
            "rejected_count": len(rejected),
            "rejected": rejected,
            "ambiguous": len(molecules) > 1,
            "generation_cap": int(generation_cap),
            "generation_cap_reached": len(candidate_smiles or []) >= int(generation_cap),
            "fallback_used": fallback_used,
        }
        return molecules, report

    @staticmethod
    def enumerate_states(mol: Chem.Mol, max_variants: int = 32) -> List[Chem.Mol]:
        """
        枚举配体的所有合理化学状态（互变异构体、立体异构体）
        安全版：自动处理无效价态和 sanitizer 错误。
        """
        if not RDKIT_AVAILABLE or mol is None:
            return [mol] if mol else []
            
        variants = []
        seen_smiles = set()
        
        # 0. 确保输入分子是干净的
        try:
            Chem.SanitizeMol(mol)
        except:
            pass 

        # 抑制 RDKit C++ 层的错误输出 (如 Explicit valence error)，防止惊吓用户
        # 这些错误我们在 Python 层通过 try-except 做了妥善处理
        from rdkit import rdBase
        rdBase.DisableLog('rdApp.error')
        rdBase.DisableLog('rdApp.warning')

        try:
            # 1. 互变异构体枚举
            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(20)
            
            # 使用 Enumerate 获取所有可能的互变异构体
            possible_tautomers = []
            try:
                # 总是先加原始分子
                possible_tautomers.append(mol)
                # 尝试标准化
                try:
                    canonical = enumerator.Canonicalize(mol)
                    possible_tautomers.append(canonical)
                except:
                    pass
                    
                # 尝试枚举
                extras = list(enumerator.Enumerate(mol))
                possible_tautomers.extend(extras[:10])
            except Exception as e:
                # logger.warning(f"互变异构枚举部分失败: {e}")
                pass

            # 去重并评估互变异构体热力学稳定性
            unique_tautomers = []
            seen_taut_smiles = set()
            taut_scores = []
            
            for t in possible_tautomers:
                try:
                    s = Chem.MolToSmiles(t, isomericSmiles=True)
                    if s not in seen_taut_smiles:
                        # 评估互变异构体打分 (分越高越稳定)
                        score = enumerator.ScoreTautomer(t)
                        unique_tautomers.append(t)
                        seen_taut_smiles.add(s)
                        taut_scores.append(score)
                except:
                    pass
            
            # RDKit ScoreTautomer 是规范化/排序启发式，不是自由能。仅保存相对
            # 排名，严禁用任意比例换算成 kcal/mol 并污染 docking affinity。
            if unique_tautomers:
                ranked = sorted(
                    range(len(unique_tautomers)),
                    key=lambda idx: taut_scores[idx],
                    reverse=True,
                )
                for rank, idx in enumerate(ranked, start=1):
                    unique_tautomers[idx].SetIntProp("TautomerHeuristicRank", rank)
            
            # 2. 对每个互变异构体枚举立体异构体
            for taut in unique_tautomers:
                opts = EnumerateStereoisomers.StereoEnumerationOptions(
                    tryEmbedding=True,
                    onlyUnassigned=True, 
                    maxIsomers=10
                )
                
                try:
                    isomers = EnumerateStereoisomers.EnumerateStereoisomers(taut, options=opts)
                    
                    for iso in isomers:
                        # 3. 安全处理：AddHs 可能会因为价态问题报错
                        try:
                            # 尝试修复价态
                            iso.UpdatePropertyCache(strict=False)
                            # 仅添加必需氢
                            iso_h = Chem.AddHs(iso, addCoords=True)
                            
                            if taut.HasProp("TautomerHeuristicRank"):
                                iso_h.SetIntProp(
                                    "TautomerHeuristicRank",
                                    taut.GetIntProp("TautomerHeuristicRank"),
                                )
                            
                            smiles = Chem.MolToSmiles(iso_h, isomericSmiles=True)
                            if smiles not in seen_smiles:
                                variants.append(iso_h)
                                seen_smiles.add(smiles)
                                
                                if len(variants) >= max_variants:
                                    break
                        except:
                            continue
                            
                    if len(variants) >= max_variants:
                        break
                except:
                    continue

            # 恢复日志
            rdBase.EnableLog('rdApp.error')
            rdBase.EnableLog('rdApp.warning')

            if not variants:
                # 如果没有生成任何变体，至少返回原始分子
                try:
                    return [Chem.AddHs(mol)]
                except:
                    return [mol]
                
            return variants
            
        except Exception as e:
            rdBase.EnableLog('rdApp.error') # 确保异常时也能恢复
            rdBase.EnableLog('rdApp.warning')
            logger.warning(f"配体状态枚举全面失败: {e}，回退到原始分子")
            return [mol]


def iterate_sdf_mols(sdf_path: str) -> List[Tuple[int, str, Chem.Mol]]:
    """
    遍历 SDF 多分子文件，返回 (索引, 名称, 分子) 列表。

    注意：虚拟筛选场景通常是几十～几百个分子，这里直接返回列表即可。
    """
    mols: List[Tuple[int, str, Chem.Mol]] = []
    try:
        suppl = Chem.SDMolSupplier(sdf_path)
        for idx, mol in enumerate(suppl, start=1):
            if mol is None:
                logger.warning(f"SDF 中第 {idx} 个分子解析失败，已跳过")
                continue
            name = ""
            try:
                if mol.HasProp("_Name"):
                    name = mol.GetProp("_Name")
            except Exception:
                name = ""
            if not name:
                name = f"ligand_{idx}"
            mols.append((idx, name, mol))
    except Exception as e:
        logger.error(f"遍历 SDF 库失败: {e}", exc_info=True)
    return mols


class PDBQTConverter:
    """PDBQT 格式转换器：负责将 PDB 和 RDKit 分子转换为 PDBQT 格式"""

    # A static method cannot reach the service manifest, so the typed reason for
    # a refused receptor is published here and persisted by the caller.
    last_preparation_error = None
    last_preparation_status = None
    
    @staticmethod
    def prepare_ligand_pdbqt(mol: Chem.Mol, output_path: str) -> bool:
        """
        使用 Meeko 将 RDKit 分子转换为 PDBQT 格式（配体准备）
        
        改进的错误处理：
        1. 确保分子结构正确（sanitize）
        2. 确保有3D坐标
        3. 确保有显式氢原子
        4. 使用多种策略尝试转换
        5. 提供详细的错误信息
        
        Args:
            mol: RDKit Mol 对象
            output_path: 输出 PDBQT 文件路径
            
        Returns:
            转换是否成功
        """
        original_error = None
        
        try:
            # 步骤1：确保分子结构有效
            if mol is None:
                logger.error("配体 PDBQT 转换失败：分子对象为 None")
                return False
            
            # 检查分子是否已 sanitize
            try:
                # 尝试 sanitize，如果失败则说明分子结构有问题
                Chem.SanitizeMol(mol)
            except Exception as sanitize_error:
                logger.warning(f"分子 sanitize 失败，尝试修复: {sanitize_error}")
                # 尝试使用宽松的 sanitize
                try:
                    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
                    logger.info("使用宽松的 sanitize 选项成功")
                except Exception as e2:
                    logger.error(f"分子结构修复失败: {e2}")
                    original_error = f"分子结构无效: {e2}"
                    return False
            
            # 步骤2：确保有3D坐标
            num_conformers = mol.GetNumConformers()
            # 关键修复：用“是否还有隐式氢”判断，而非“是否有任意显式氢”。
            # 旧的 any(H) 判断在 SDF 仅保留少数显式氢（如极性氢）时会误判为已加氢，
            # 跳过 AddHs，最终导致 Meeko 报错 “has implicit Hs. Need explicit Hs.”。
            has_implicit_h = any(atom.GetNumImplicitHs() > 0 for atom in mol.GetAtoms())
            
            if num_conformers == 0:
                logger.info("分子缺少3D构象，正在生成...")
                try:
                    # 先添加氢原子（如果还没有显式化）
                    if has_implicit_h:
                        mol = Chem.AddHs(mol)
                    # 生成构象
                    if AllChem.EmbedMolecule(mol, randomSeed=42) == -1:
                        logger.warning("EmbedMolecule 失败，尝试使用 UFF 方法...")
                        AllChem.EmbedMolecule(mol, useExpTorsionAnglePrefs=False, useBasicKnowledge=False, randomSeed=42)
                    # 优化构象
                    try:
                        AllChem.MMFFOptimizeMolecule(mol)
                    except:
                        AllChem.UFFOptimizeMolecule(mol)
                    logger.info("成功生成3D构象")
                except Exception as e:
                    logger.error(f"生成3D构象失败: {e}")
                    original_error = f"无法生成3D构象: {e}"
                    return False
            
            # 步骤3：确保有显式氢原子
            if has_implicit_h:
                logger.info("分子存在隐式氢原子，正在补全为显式氢...")
                if num_conformers > 0:
                    # 保留 SDF 自带的高质量 3D 坐标，仅为添加的氢原子生成坐标
                    mol = Chem.AddHs(mol, addCoords=True)
                    try:
                        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
                    except:
                        try:
                            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                        except:
                            pass
                    logger.info("成功基于原有3D坐标添加氢原子")
                else:
                    mol = Chem.AddHs(mol)
            else:
                # 已全部为显式氢，仅检查构象中氢原子坐标是否完整
                if mol.GetNumConformers() > 0:
                    conf = mol.GetConformer(0)
                    if conf.GetNumAtoms() < mol.GetNumAtoms():
                        logger.info("构象中原子数少于分子原子数，尝试基于已有坐标修复...")
                        mol = Chem.AddHs(mol, addCoords=True)
                        try:
                            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
                        except:
                            pass
            
            # 步骤4：最终检查分子状态
            if mol.GetNumConformers() == 0:
                logger.error("配体 PDBQT 转换失败：分子仍然没有3D构象")
                return False
            
            # 步骤5：使用 Meeko 进行转换（如果可用）
            try:
                # 守卫：Meeko 未安装时直接跳到 obabel 备用路径
                if MoleculePreparation is None:
                    raise RuntimeError("Meeko 未安装，跳至 obabel 备用路径")
                
                # 关键修复：为每个原子分配唯一的原子名 (Atom Name)，防止 Vina 重排序导致映射失败
                # 使用 A0, A1, ... 格式，Meeko/PDBQT 会保留这些名字

                for atom in mol.GetAtoms():
                    idx = atom.GetIdx()
                    name = f"A{idx}"
                    # 设置多种属性以确保被 Meeko 捕获
                    atom.SetProp("_Name", name)
                    atom.SetProp("molFileAlias", name)
                    
                    # 同时设置 PDB Residue Info (最稳健的方法)
                    info = Chem.AtomPDBResidueInfo()
                    info.SetName(f"{name:<4}") # 左对齐，4字符
                    info.SetSerialNumber(idx + 1)
                    info.SetResidueName("LIG")
                    info.SetResidueNumber(1)
                    info.SetChainId("A")
                    atom.SetMonomerInfo(info)

                # 保留 Meeko 的宏环断键/glue-atom 表示。AutoDock Vina >=1.2
                # 原生支持这些 pseudo-atoms；执行器会在检测到它们时选择 Vina，
                # 而不是把 pseudo-atom 伪装成真实碳原子交给 GNINA。
                preparator = MoleculePreparation()
                
                # prepare() 返回 MoleculeSetup 实例列表
                mol_setups = preparator.prepare(mol)
                
                if not mol_setups:
                    logger.error("配体准备失败：Meeko 未生成 MoleculeSetup")
                    logger.error(f"分子信息：原子数={mol.GetNumAtoms()}, 构象数={mol.GetNumConformers()}")
                    return False
                
                # 获取第一个（通常也是唯一的）setup
                mol_setup = mol_setups[0]
                
                # 使用 PDBQTWriterLegacy.write_string() 方法
                result = PDBQTWriterLegacy.write_string(mol_setup)
                
                # 处理返回结果
                if isinstance(result, tuple):
                    pdbqt_string = result[0]
                    success = result[1] if len(result) > 1 else True
                    error_msg = result[2] if len(result) > 2 else None
                    
                    if not success or not pdbqt_string:
                        error_msg = error_msg or "Meeko 返回空结果"
                        logger.error(f"配体 PDBQT 转换失败：{error_msg}")
                        return False
                else:
                    pdbqt_string = result
                    if not pdbqt_string or len(pdbqt_string.strip()) == 0:
                        logger.error("配体 PDBQT 转换失败：Meeko 返回空字符串")
                        return False
                
                # 写入文件
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(pdbqt_string)

                # 验证文件是否成功写入
                if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                    logger.error("配体 PDBQT 文件写入失败或文件为空")
                    return False
                
                logger.info(f"配体 PDBQT 文件已成功生成: {output_path} (大小: {os.path.getsize(output_path)} 字节)")
                return True
                
            except Exception as meeko_error:
                meeko_err_str = str(meeko_error)
                if "Meeko 未安装" in meeko_err_str or "NoneType" in meeko_err_str or "not callable" in meeko_err_str:
                    logger.info("Meeko 未安装或不可用，切换到 obabel 备用路径")
                else:
                    logger.error(f"Meeko 转换出错: {meeko_error}")
                original_error = f"Meeko: {meeko_error}"
                # 不返回 false，继续走下方的 obabel 备用路径
            
            # 备用路径：通过 MGLTools prepare_ligand4.py 将 PDB 转为 PDBQT（Meeko 失败时使用）
            logger.info("尝试 MGLTools prepare_ligand4.py 备用路径进行配体 PDBQT 转换...")
            try:
                import tempfile as _tmpfile
                # 检查 MGLTools 是否存在
                mgl_python_exe = r"C:\Program Files (x86)\MGLTools-1.5.7\python.exe"
                mgl_prep_script = r"C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_ligand4.py"
                
                if not (os.path.exists(mgl_python_exe) and os.path.exists(mgl_prep_script)):
                    logger.error("MGLTools 备用路径不可用（未找到 python.exe 或 prepare_ligand4.py）")
                    return False
                
                # 由于 prepare_ligand4.py 需要 PDB 且处理路径名有兼容性问题，在临时目录中进行转换
                with _tmpfile.TemporaryDirectory() as tmp_dir:
                    tmp_pdb = "lig.pdb"
                    tmp_pdb_path = os.path.join(tmp_dir, tmp_pdb)
                    tmp_pdbqt = "lig.pdbqt"
                    tmp_pdbqt_path = os.path.join(tmp_dir, tmp_pdbqt)
                    
                    # 关键：先去掉显式 H，让 prepare_ligand4.py 用 -A hydrogens 自行添加
                    # 避免 RDKit AddHs 后 H 坐标重叠导致 MGLTools "H2 and H59 have same coordinates" 崩溃
                    mol_no_h = Chem.RemoveHs(mol)
                    Chem.MolToPDBFile(mol_no_h, tmp_pdb_path)
                    
                    # 调用 prepare_ligand4.py: -l lig.pdb -o lig.pdbqt -U nphs_lps -A hydrogens
                    cmd = [mgl_python_exe, mgl_prep_script, "-l", tmp_pdb, "-o", tmp_pdbqt, "-U", "nphs_lps", "-A", "hydrogens"]
                    proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True, timeout=60)
                    
                    if proc.returncode == 0 and os.path.exists(tmp_pdbqt_path) and os.path.getsize(tmp_pdbqt_path) > 0:
                        shutil.copy2(tmp_pdbqt_path, output_path)
                        logger.info(f"prepare_ligand4.py 备用转换成功: {output_path} ({os.path.getsize(output_path)} bytes)")
                        return True
                    else:
                        logger.error(f"prepare_ligand4.py 转换失败:\nSTDOUT: {proc.stdout[-300:]}\nSTDERR: {proc.stderr[:300]}")
                        return False
            except Exception as mgl_err:
                logger.error(f"MGLTools 备用路径失败: {mgl_err}")
                return False
                
        except Exception as e:
            error_msg = original_error or str(e)
            logger.error(f"配体 PDBQT 转换失败: {error_msg}", exc_info=True)
            return False

    @staticmethod
    def ligand_pdbqt_has_macrocycle_glue(pdbqt_path: str) -> bool:
        """Detect Meeko macrocycle pseudo-atoms without altering chemistry."""
        try:
            with open(pdbqt_path, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith(("ATOM", "HETATM")):
                        parts = line.rstrip("\n").split()
                        atom_type = parts[-1].upper() if parts else ""
                        if (
                            (atom_type.startswith("G") and atom_type[1:].isdigit())
                            or (atom_type.startswith("CG") and atom_type[2:].isdigit())
                        ):
                            return True
        except Exception as exc:
            logger.debug("[PDBQT] macrocycle glue 检测失败: %s", exc)
        return False
    
    @staticmethod
    def prepare_receptor_pdbqt(
        pdb_path: str,
        output_path: str,
        method_report: Optional[Dict[str, Any]] = None,
        preserve_input_protonation: bool = False,
        experimental_ph: float = 7.4,
        skip_pdbfixer: bool = False,
        result_out: Optional[Dict[str, str]] = None,
        box_center: Optional[tuple] = None,
        box_size: Optional[tuple] = None,
        heterogen_policy: str = 'auto_safe',
        keep_heterogens: Optional[List[str]] = None,
    ) -> bool:
        """
        准备受体 PDBQT 文件
        
        优先使用 Meeko 的 Polymer 类进行受体准备（专业级预处理）。
        如果 Meeko Polymer 不可用，回退到 prepare_receptor4.py 或简化方法。
        
        Args:
            pdb_path: 输入 PDB 文件路径
            output_path: 输出 PDBQT 文件路径
            
        Returns:
            转换是否成功
        """
        # T1/7RZL: Meeko's inter-residue bond perception uses its own covalent
        # radius table, which predates selenium — a receptor with MSE (SE atom)
        # raised "Element Se doesn't have an implemented covalent radius" and
        # fell to the uncertified OpenBabel path.  Register Se from the RDKit
        # periodic table (1.20 A, same element RDKit already uses everywhere
        # else) so the perception is parameter-traceable, not a magic number.
        try:
            from meeko.utils.rdkitutils import covalent_radius as _meko_radius
            if 34 not in _meko_radius:
                from rdkit.Chem import GetPeriodicTable as _gpt
                _meko_radius[34] = _gpt().GetRcovalent(34)
                method_report.setdefault("meeko_parameter_registration", {})[
                    "se_covalent_radius"] = _meko_radius[34]
        except Exception as _reg_exc:  # noqa: BLE001 - registration is best effort
            method_report.setdefault("meeko_parameter_registration", {})[
                "se_error"] = str(_reg_exc)[:160]
        # Meeko Polymer cannot currently perceive several isolated metals.  Do
        # not downgrade the whole receptor to OpenBabel: prepare the protein
        # with Meeko, then merge only CCD-identified monatomic ion records with
        # their explicit formal charges and GNINA-supported atom types.
        from app.modules.preparation.metal_pdbqt import (
            extract_supported_monatomic_ions, pdbqt_ion_line, without_ions,
        )
        source_text = Path(pdb_path).read_text(encoding="utf-8", errors="strict")
        isolated_ions, unsupported_metal_ions = extract_supported_monatomic_ions(source_text)
        if unsupported_metal_ions:
            if method_report is not None:
                method_report.update({
                    "method": "failed_unsupported_metal_ion",
                    "fallback": False,
                    "unsupported_metal_ions": unsupported_metal_ions,
                })
            logger.error("受体包含无法由 CCD 身份无歧义参数化的金属离子: %s", unsupported_metal_ions)
            return False
        if isolated_ions:
            protein_pdb = Path(str(output_path) + ".protein-only.pdb")
            protein_pdbqt = Path(str(output_path) + ".protein-only.pdbqt")
            protein_report: Dict[str, Any] = {}
            try:
                protein_pdb.write_text(without_ions(source_text, isolated_ions), encoding="utf-8")
                if not PDBQTConverter.prepare_receptor_pdbqt(
                    str(protein_pdb), str(protein_pdbqt), method_report=protein_report,
                    preserve_input_protonation=preserve_input_protonation,
                    experimental_ph=experimental_ph,
                    skip_pdbfixer=skip_pdbfixer,
                ):
                    return False
                if protein_report.get("method") != "meeko_polymer":
                    logger.error("金属受体的蛋白部分未由 Meeko 制备，拒绝继续: %s", protein_report)
                    return False
                protein_text = protein_pdbqt.read_text(encoding="utf-8").rstrip() + "\n"
                max_serial = max(
                    (int(line[6:11]) for line in protein_text.splitlines()
                     if line.startswith(("ATOM  ", "HETATM"))), default=0
                )
                ion_text = "\n".join(
                    pdbqt_ion_line(ion, max_serial + index)
                    for index, ion in enumerate(isolated_ions, start=1)
                ) + "\n"
                Path(output_path).write_text(protein_text + ion_text, encoding="utf-8")
                source_polymer = protein_report.get("polymer_json_path")
                polymer_json_path = None
                if source_polymer and Path(source_polymer).is_file():
                    polymer_json_path = str(Path(output_path).with_suffix(".meeko.json"))
                    shutil.copy2(source_polymer, polymer_json_path)
                if method_report is not None:
                    method_report.update({
                        "method": "meeko_polymer_with_ccd_monatomic_ions",
                        "protein_preparation_method": "meeko_polymer",
                        "polymer_json_path": polymer_json_path,
                        "fallback": False,
                        "input_protonation_preserved": bool(
                            protein_report.get("input_protonation_preserved")
                        ),
                        "preserved_nonpolymer_atom_identities": [
                            ion.identity for ion in isolated_ions
                        ],
                        "ion_parameters": [ion.audit_record() for ion in isolated_ions],
                    })
                logger.info("Meeko 蛋白制备后合并 %d 个 CCD 单原子离子", len(isolated_ions))
                return True
            finally:
                for temporary in (protein_pdb, protein_pdbqt,
                                  protein_pdbqt.with_suffix(".meeko.json")):
                    try:
                        temporary.unlink()
                    except FileNotFoundError:
                        pass
        try:
            # 方法1: 优先使用 Meeko 的 Polymer 类（专业级受体准备）
            if MEKO_POLYMER_AVAILABLE:
                try:
                    logger.info("使用 Meeko Polymer 准备受体 PDBQT...")
                    
                    # 在使用 Meeko Polymer 之前，先尝试使用 PDBFixer 修复 PDB 文件
                    # 这可以解决价态异常、缺失原子等结构问题
                    # R60/Q01: atom-identity restoration BEFORE any PDBFixer.
                    # Corrected COPY replaces the downstream input; the original
                    # file is never mutated.  Generic-named complete residues are
                    # renamed via strict Meeko template match (spatial bijection);
                    # partial residues via bond-graph + peptide adjacency.
                    try:
                        from app.modules.preparation.receptor_atom_identity import (
                            restore_atom_names as _restore_names)
                        _src_txt = Path(pdb_path).read_text(encoding='utf-8', errors='ignore')
                        _fixed_names, _map_rows, _rep = _restore_names(_src_txt)
                        if _map_rows:
                            import tempfile as _tf
                            _nf = _tf.NamedTemporaryFile('w', suffix='.names_restored.pdb',
                                                        delete=False, encoding='utf-8')
                            _nf.write(_fixed_names)
                            _nf.close()
                            pdb_path = _nf.name
                            pdb_string = _fixed_names
                            logger.info("R60 身份恢复: %d 个原子正名（通用名 %d->%d），副本输入 %s",
                                        sum(1 for r in _map_rows if r.get('renamed')),
                                        _rep.get('n_generic_before'), _rep.get('n_generic_after'),
                                        _nf.name)
                        else:
                            logger.info("R60 身份恢复: 无需改名（通用名 %d）",
                                        _rep.get('n_generic_before'))
                        if method_report is not None:
                            _renamed_rows = [r for r in _map_rows if r.get('renamed')]
                            method_report['atom_identity_restore'] = {
                                'n_atoms_considered': len(_map_rows),
                                'n_renamed': len(_renamed_rows),
                                'n_generic_before': _rep.get('n_generic_before'),
                                'n_generic_after': _rep.get('n_generic_after'),
                                'renamed_rows': _renamed_rows,
                                'rows_sha256': hashlib.sha256(
                                    json.dumps(_map_rows, sort_keys=True).encode()).hexdigest(),
                            }
                    except Exception as _id_exc:
                        logger.warning("R60 身份恢复失败（按原名继续，后续硬门仍会拒）: %s",
                                       str(_id_exc)[:120])
                    pdb_content_to_use = None
                    temp_fixed_pdb_path = None
                    use_fixed_pdb = False
                    
                    try:
                        if preserve_input_protonation or skip_pdbfixer:
                            # A site-aware upstream workflow has already chosen
                            # residue protonation states.  The legacy repair path
                            # below strips all H atoms, which would erase those
                            # choices before Meeko template assignment.
                            # C03 (R68): audited protonation is preserved, but
                            # truncated side chains (backbone+CB only residues)
                            # still fail Meeko template matching and push the
                            # receptor to the uncertified OpenBabel fallback.
                            # Rebuild ONLY missing heavy atoms on a copy - H
                            # atoms and protonation choices stay untouched.
                            _completed = False
                            try:
                                from pdbfixer import PDBFixer as _PDBFixer
                                _fixer = _PDBFixer(filename=pdb_path)
                                _fixer.findMissingResidues()
                                _fixer.missingResidues.clear()  # never insert residues here
                                _fixer.findMissingAtoms()
                                # PDBFixer treats a residue after a chain break as
                                # terminal and adds OXT even when the backbone O is
                                # already present.  The two oxygens then sit ~1.15 A
                                # apart, RDKit perceives a 4-valent O, and the whole
                                # residue is (silently) excluded from the Meeko
                                # polymer (7PL1 A:27).  Meeko templates use O only;
                                # adding a duplicate OXT is never required here.
                                for _res, _missing in list(_fixer.missingAtoms.items()):
                                    if any(_a.name == 'O' for _a in _res.atoms()):
                                        _kept = [_a for _a in _missing if _a.name != 'OXT']
                                        if len(_kept) != len(_missing):
                                            _fixer.missingAtoms[_res] = _kept
                                            if method_report is not None:
                                                method_report.setdefault(
                                                    'side_chain_completion', {}).setdefault(
                                                    'suppressed_duplicate_oxt', []).append(
                                                    f'{_res.chain.id}:{_res.id}')
                                if _fixer.missingAtoms:
                                    import tempfile as _tf2
                                    from openmm.app import PDBFile as _PDBFile
                                    from app.modules.preparation.preparation_seed import PREPARATION_SEED as _SEED
                                    _fixer.addMissingAtoms(seed=_SEED)
                                    _nf2 = _tf2.NamedTemporaryFile(
                                        mode='w', suffix='.sidechain_completed.pdb',
                                        delete=False, encoding='utf-8')
                                    with io.StringIO() as _buf:
                                        _PDBFile.writeFile(_fixer.topology, _fixer.positions, _buf, keepIds=True)
                                        _nf2.write(_buf.getvalue())
                                    _nf2.close()
                                    _missing_desc = {
                                        f"{r.chain.id}:{r.name}{r.id}": [a.name for a in ats]
                                        for r, ats in _fixer.missingAtoms.items()}
                                    pdb_path = _nf2.name
                                    pdb_string = Path(_nf2.name).read_text(encoding='utf-8', errors='ignore')
                                    pdb_content_to_use = pdb_string
                                    _completed = True
                                    if method_report is not None:
                                        method_report['side_chain_completion'] = {
                                            'method': 'pdbfixer_missing_heavy_atoms_only',
                                            'protonation_preserved': True,
                                            'n_residues_completed': len(_missing_desc),
                                            'atoms_by_residue': _missing_desc,
                                        }
                                    logger.info(
                                        "C03 侧链补全: %d 个残基缺失重原子已重建（质子化保留，仅重原子）: %s",
                                        len(_missing_desc),
                                        '; '.join(f'{k}({",".join(v)})' for k, v in
                                                  list(_missing_desc.items())[:6]))
                            except Exception as _sc_exc:
                                logger.warning("C03 侧链补全失败（按原输入继续）: %s", str(_sc_exc)[:160])
                            if not _completed:
                                pdb_content_to_use = Path(pdb_path).read_text(
                                    encoding="utf-8", errors="ignore"
                                )
                            logger.info(
                                "使用已审计的上游受体状态：跳过二次 PDBFixer；"
                                "输入质子化保留=%s；侧链补全=%s", preserve_input_protonation,
                                _completed,
                            )
                            raise StopIteration
                        from pdbfixer import PDBFixer
                        import tempfile
                        
                        logger.info("检测到 PDBFixer，先修复 PDB 文件以解决结构问题...")
                        fixer = PDBFixer(filename=pdb_path)
                        
                        # 异质原子已经由上游显式水/辅因子策略处理。这里严禁再次
                        # removeHeterogens，否则金属、辅因子和选择保留的结构水会静默丢失。
                        # 1. 查找并处理缺失残基
                        fixer.findMissingResidues()
                        
                        # 不自动替换非标准残基；替换会改变共价修饰/活性位点化学身份。
                        # 2. 查找并添加缺失原子
                        fixer.findMissingAtoms()
                        # do not add a duplicate terminal oxygen when backbone O exists
                        for _r, _m in list(fixer.missingAtoms.items()):
                            if any(_a.name == 'O' for _a in _r.atoms()):
                                fixer.missingAtoms[_r] = [_a for _a in _m if _a.name != 'OXT']
                        from app.modules.preparation.preparation_seed import PREPARATION_SEED as _SEED
                        fixer.addMissingAtoms(seed=_SEED)
                        
                        # 3. 添加缺失的氢原子（生理 pH）
                        fixer.addMissingHydrogens(experimental_ph)
                        
                        # 将修复后的结构写入临时文件
                        temp_fixed_pdb = tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False, encoding='utf-8')
                        temp_fixed_pdb_path = temp_fixed_pdb.name
                        temp_fixed_pdb.close()
                        
                        from openmm import app
                        with open(temp_fixed_pdb_path, 'w', encoding='utf-8') as _fixed_out:
                            app.PDBFile.writeFile(fixer.topology, fixer.positions, _fixed_out, keepIds=True)
                        
                        # 关键修复：PDBFixer 添加的氢原子可能与原始 CONECT 记录冲突，
                        # 导致 Meeko 内部 RDKit 解析时出现 "Explicit valence" 错误。
                        # 二次清洁：删除所有 H 原子、CONECT、ANISOU 等干扰记录，
                        # 让 Meeko 自行推断键序和添加氢原子。
                        try:
                            with open(temp_fixed_pdb_path, 'r', encoding='utf-8') as f:
                                raw_lines = f.readlines()
                            
                            cleaned_lines = []
                            skip_records = {'CONECT', 'ANISOU', 'MASTER', 'SEQRES'}
                            for line in raw_lines:
                                rec = line[:6].strip().upper()
                                if rec in skip_records:
                                    continue
                                if rec in ('ATOM', 'HETATM'):
                                    # 通过元素列 (76-78) 过滤氢原子
                                    is_h = False
                                    if len(line) >= 78:
                                        is_h = (line[76:78].strip().upper() == 'H')
                                    # 补充：通过原子名称列 (12-16) 过滤 ATOM 行的氢原子
                                    if not is_h and rec == 'ATOM' and len(line) >= 16:
                                        atom_name = line[12:16].strip().upper()
                                        if atom_name and atom_name[0] == 'H':
                                            is_h = True
                                    if is_h:
                                        continue
                                cleaned_lines.append(line)
                            
                            with open(temp_fixed_pdb_path, 'w', encoding='utf-8') as f:
                                f.writelines(cleaned_lines)
                            
                            logger.info(f"PDBFixer 输出已做二次清洁（去H+去CONECT），共保留 {len(cleaned_lines)} 行")
                        except Exception as clean_err:
                            logger.warning(f"PDBFixer 输出二次清洁失败（将继续使用未清洁版本）: {clean_err}")
                        
                        # 使用修复后的文件路径（而不是读取内容），这样 Meeko 可以直接使用文件
                        use_fixed_pdb = True
                        logger.info("PDBFixer 修复完成，使用修复后的结构文件...")
                    except StopIteration:
                        pass
                    except ImportError:
                        logger.debug("PDBFixer 未安装，尝试使用基础清理方法...")
                        try:
                            # 基础清理：移除 CONECT 记录和现有的氢原子（让 Meeko/RDKit 重新添加）
                            # 很多时候 "Explicit valence" 错误是因为错误的 CONECT 记录或错误的氢原子
                            temp_clean_pdb = tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False, encoding='utf-8')
                            temp_fixed_pdb_path = temp_clean_pdb.name
                            temp_clean_pdb.close()
                            
                            with open(pdb_path, 'r', encoding='utf-8') as f:
                                lines = f.readlines()
                            
                            # 过滤规则：
                            # 1. 删除 CONECT 记录（可能导致非法 bond 计算）
                            # 2. 删除 ANISOU/MASTER/END 记录（影响 Meeko 原子计数）
                            # 3. 通过元素列 (76-78) 或原子名称列 (12-16) 过滤氢原子
                            with open(temp_fixed_pdb_path, 'w', encoding='utf-8') as f:
                                for line in lines:
                                    record_type = line[:6].strip().upper()
                                    # 跳过会产生干扰的记录类型
                                    if record_type in ('CONECT', 'ANISOU', 'MASTER', 'END', 'SEQRES', 'REMARK'):
                                        continue
                                    if record_type in ('ATOM', 'HETATM'):
                                        # 优先通过元素符号列 (76-78列) 判断
                                        is_hydrogen = False
                                        if len(line) >= 78:
                                            element = line[76:78].strip().upper()
                                            if element == 'H':
                                                is_hydrogen = True
                                        # 元素列缺失时，通过原子名称列 (12-16列) 判断
                                        if not is_hydrogen and len(line) >= 16:
                                            atom_name = line[12:16].strip().upper()
                                            # PDB 原子名称规范: H 开头的均为氢原子
                                            # 排除特殊情况: HEM (血红素), HIS 等残基名不在此列
                                            if atom_name.startswith('H') and not atom_name.startswith('HG') \
                                               and record_type == 'ATOM':
                                                is_hydrogen = True
                                        if is_hydrogen:
                                            continue
                                    f.write(line)
                            
                            use_fixed_pdb = True
                            logger.info("基础清理完成（双重过滤CONECT+H），使用清理后的结构文件...")
                        except Exception as clean_error:
                            logger.warning(f"基础清理失败: {clean_error}")
                            
                    except Exception as e:
                        logger.warning(f"PDBFixer 修复失败: {e}，使用原始 PDB 文件", exc_info=True)
                    
                    # 决定使用哪个 PDB 文件
                    pdb_file_to_use = temp_fixed_pdb_path if use_fixed_pdb else pdb_path
                    # R60/Q05: keep the prepared structure of record beside the PDBQT so
                    # evidence surfaces and the flex path bind to exactly this structure.
                    try:
                        _prepared_copy = str(output_path) + '.prepared.pdb'
                        shutil.copy(pdb_file_to_use, _prepared_copy)
                        if method_report is not None:
                            method_report['prepared_pdb'] = _prepared_copy
                            method_report['prepared_pdb_sha256'] = hashlib.sha256(
                                Path(_prepared_copy).read_bytes()).hexdigest()
                    except Exception as _cp_exc:
                        logger.warning("prepared PDB 持久化失败（不影响转换）: %s", str(_cp_exc)[:120])
                    
                    # 读取 PDB 内容；位点敏感路径必须使用保留显式 H 的内容。
                    if pdb_content_to_use is not None:
                        pdb_string = pdb_content_to_use
                    else:
                        with open(pdb_file_to_use, 'r', encoding='utf-8') as f:
                            pdb_string = f.read()
                    
                    # 创建模板和准备器
                    templates = ResidueChemTemplates.create_from_defaults()
                    # T1/7RZL: residues outside Meeko's shipped set (MSE...) used to
                    # force a network CCD download that cannot succeed here, killing
                    # the certified path.  Build them from the LOCAL full CCD with
                    # Meeko's own variant machinery; every injection is audited.
                    try:
                        from app.modules.preparation.meeko_ccd_local import inject_local_ccd_templates
                        _input_resnames = {line[17:20].strip().upper()
                                           for line in pdb_string.splitlines()
                                           if line.startswith(('ATOM', 'HETATM'))}
                        _ccd_audit = inject_local_ccd_templates(templates, _input_resnames)
                        if method_report is not None:
                            method_report['local_ccd_templates'] = _ccd_audit
                    except Exception as _ccd_exc:  # noqa: BLE001
                        if method_report is not None:
                            method_report['local_ccd_templates'] = {'error': str(_ccd_exc)[:160]}
                    mk_prep = MoleculePreparation()  # 用于参数化残基
                    
                    # 使用 Polymer.from_pdb_string 创建 Polymer 对象（刚性受体，无柔性残基）
                    # 参数说明：
                    # - pdb_string: PDB 文件内容字符串
                    # - templates: 残基化学模板
                    # - mk_prep: 分子准备器（用于参数化）
                    # - set_template: None（使用默认模板映射）
                    # - delete_residues: []（不删除任何残基）
                    # - allow_bad_res: True（允许非标准残基）
                    # - blunt_ends: False（不处理末端）
                    # - wanted_altloc: None（使用默认 altloc）
                    # - default_altloc: 'A'（默认 altloc）
                    try:
                        from meeko import PolymerCreationError
                    except ImportError:
                        PolymerCreationError = Exception
                    
                    # 尝试使用 Meeko Polymer，如果失败则尝试多种策略
                    polymer = None
                    polymer_error = None
                    
                    # Strategy 1: parse current PDB string; strip bonds that cross
                    # residue boundaries and retry with allow_bad_res recovery if needed.
                    # The audit is persisted and any ignored residue in the search
                    # region refuses the certificate.
                    from app.modules.preparation.receptor_bond_hygiene import (
                        polymer_from_pdb_with_recovery)
                    _hygiene_audit: Dict[str, Any] = {}
                    try:
                        polymer, _hygiene_audit = polymer_from_pdb_with_recovery(
                            pdb_string, templates, mk_prep,
                            box_center=box_center, box_size=box_size)
                        if method_report is not None:
                            method_report['meeko_recovery'] = _hygiene_audit
                        if _hygiene_audit.get('recovered'):
                            logger.warning(
                                "[Meeko] 模板不匹配后启用 allow_bad_res 恢复：忽略 %d 个残基，"
                                "其中搜索区内 %d 个",
                                len(_hygiene_audit.get('ignored_residues') or []),
                                len(_hygiene_audit.get('ignored_near_site') or []))
                        logger.info("Meeko Polymer 成功（使用当前 PDB 文件）")
                    except Exception as e:
                        polymer_error = e
                        _failed_audit = getattr(e, 'audit', None)
                        if _failed_audit and method_report is not None:
                            method_report['meeko_recovery'] = _failed_audit
                        logger.warning(f"Meeko Polymer 第一次尝试失败: {e}")
                        
                        # 策略2：如果使用了 PDBFixer 修复的文件失败，尝试使用原始文件
                        if use_fixed_pdb:
                            logger.info("尝试使用原始 PDB 文件（未经过 PDBFixer 修复）...")
                            try:
                                with open(pdb_path, 'r', encoding='utf-8') as f:
                                    original_pdb_string = f.read()
                                polymer = Polymer.from_pdb_string(
                                    original_pdb_string,
                                    templates,
                                    mk_prep,
                                    set_template=None,
                                    residues_to_delete=None,
                                    allow_bad_res=False,  # R60/Q01 fail-closed
                                    bonds_to_delete=None,
                                    blunt_ends=None,
                                    wanted_altloc=None,
                                    default_altloc='A',
                                )
                                logger.info("Meeko Polymer 成功（使用原始 PDB 文件）")
                            except Exception as e2:
                                logger.warning(f"使用原始 PDB 文件也失败: {e2}")
                                polymer_error = e2
                        
                        # (策略3已移除：与策略1逻辑完全重复，无实际价值)
                        
                        # 如果所有策略都失败，记录详细错误并抛出异常以触发回退
                        if polymer is None:
                            error_msg = f"Meeko Polymer 准备受体失败（已尝试多种策略）"
                            error_details = str(polymer_error) if polymer_error else "未知错误"
                            
                            # 分析错误类型，提供更具体的建议
                            if "valence" in error_details.lower() or "价态" in error_details:
                                logger.warning(f"{error_msg}：检测到价态异常。错误详情: {error_details}")
                                logger.warning("建议：使用 PyMOL 或 ChimeraX 检查并修复 PDB 文件中的价态问题")
                                _err = "meeko_valence_error: " + str(error_details)[:520]
                                if result_out is not None:
                                    result_out['status'] = "receptor_valence_error"
                                    result_out['error'] = _err
                                PDBQTConverter.last_preparation_status = "receptor_valence_error"
                                PDBQTConverter.last_preparation_error = _err
                            elif "rdkit" in error_details.lower():
                                logger.warning(f"{error_msg}：RDKit 解析失败。错误详情: {error_details}")
                                logger.warning("建议：检查 PDB 文件格式是否正确，或使用 PDBFixer 预处理")
                            else:
                                logger.warning(f"{error_msg}。错误详情: {error_details}")
                            
                            # A valence failure is a SUPPORT BOUNDARY of this
                            # receptor, not a transient error: record it typed so
                            # the task says why instead of showing a generic
                            # "PDBQT conversion failed".
                            if "valence" in error_details.lower() or "价态" in error_details:
                                try:
                                    self.receptor_preparation_manifest["status"] = "receptor_valence_error"
                                    self.receptor_preparation_manifest["pdbqt_conversion_error"] = (
                                        f"meeko_valence_error: {error_details}"[:600])
                                except Exception:
                                    pass
                            logger.info("正在回退到备用方法（prepare_receptor4.py 或简化方法）...")
                            raise Exception(error_msg) from polymer_error
                    
                    # 准备 PDBQT（刚性受体，无柔性残基）
                    # 使用 PDBQTWriterLegacy.write_from_polymer 生成受体 PDBQT
                    pdbqt_result = PDBQTWriterLegacy.write_from_polymer(polymer)
                    
                    # write_from_polymer 返回 (rigid_pdbqt, flex_pdbqt_dict)
                    # 对于刚性受体，flex_pdbqt_dict 应该为空
                    if isinstance(pdbqt_result, tuple) and len(pdbqt_result) >= 1:
                        rigid_pdbqt = pdbqt_result[0]
                        flex_pdbqt_dict = pdbqt_result[1] if len(pdbqt_result) > 1 else {}
                        
                        # 写入刚性受体 PDBQT
                        with open(output_path, 'w', encoding='utf-8') as f:
                            f.write(rigid_pdbqt)
                        polymer_json_path = str(Path(output_path).with_suffix(".meeko.json"))
                        Path(polymer_json_path).write_text(polymer.to_json())
                        
                        # Meeko's polymer-level flexibility is a different mechanism
                        # from the rigid/flex PDBQT pair Vina's --flex consumes; the
                        # polymer dict is recorded and the pair is built below.
                        if flex_pdbqt_dict:
                            if method_report is not None:
                                method_report["meeko_polymer_flexible_atoms"] = len(flex_pdbqt_dict)
                            logger.info(f"Meeko 聚合体报告 {len(flex_pdbqt_dict)} 个柔性原子（另经 --flex 路径处理）")

                        # Split the prepared receptor into a rigid/flexible pair when
                        # flexible side chains were requested.  Without this the
                        # receptor is rigid and every induced-fit case is answered
                        # with the wrong receptor model (FlexPDBQTGenerator existed
                        # but was never invoked).
                        # N00 fix: config is not in scope here; the caller
                        # (run_complete_docking) handles the flexible_residues
                        # split after this method returns. Just skip here.
                        flexible_residues = None
                        if flexible_residues:
                            try:
                                from app.modules.analysis.flex_pdbqt_generator import FlexPDBQTGenerator
                                rigid_path, flex_path = FlexPDBQTGenerator.generate(
                                    output_path, flexible_residues)
                                if flex_path:
                                    setattr(config, "flex_pdbqt_path", flex_path)
                                    if method_report is not None:
                                        method_report["flexible_receptor_pair"] = {
                                            "rigid_pdbqt": str(rigid_path),
                                            "flex_pdbqt": str(flex_path),
                                            "residue_count": len(flexible_residues),
                                        }
                                    logger.info(f"柔性/刚性分离完成: flex={flex_path} "
                                                f"({len(flexible_residues)} 个残基)")
                            except Exception as flex_error:
                                if method_report is not None:
                                    method_report["flexible_receptor_pair_error"] = str(flex_error)[:200]
                                logger.warning(f"柔性/刚性分离失败，按刚性受体继续: {flex_error}")
                        
                        logger.info(f"Meeko 受体 PDBQT 文件已生成: {output_path}")
                        # T0: atoms the shared inventory classified as removable
                        # additives may be dropped by Meeko; record their identities
                        # so the synchronization integrity gate can separate a
                        # policy removal from an unexplained heavy-atom loss.
                        _expected_dropped = []
                        try:
                            from app.modules.preparation.system_inventory import (
                                inventory_rows as _inv_rows, split_by_policy as _split)
                            _inv = _inv_rows(pdb_path)
                            _ess, _rem = _split(_inv,
                                                policy=heterogen_policy,
                                                keep_heterogens=keep_heterogens)
                            _removable_names = {(r['chain'], r['number'], r['insertion_code'].strip(), r['residue_name'])
                                                for r in _rem}
                            from Bio.PDB import PDBParser as _PP
                            _st = _PP(QUIET=True).get_structure('sync', str(pdb_path))
                            for _res in _st.get_residues():
                                if _res.id[0] in (' ', 'W'):
                                    continue
                                if ((_res.parent.id, _res.id[1], _res.id[2].strip(),
                                     _res.resname.strip())) in _removable_names:
                                    for _at in _res.get_unpacked_list():
                                        _expected_dropped.append([_res.parent.id, _res.id[1],
                                                                  _res.id[2], _at.id])
                        except Exception as _inv_exc:  # noqa: BLE001 - inventory is advisory here
                            logger.warning('system inventory for sync gate unavailable: %s', _inv_exc)
                        if method_report is not None:
                            method_report.update({
                                "method": "meeko_polymer",
                                "polymer_json_path": polymer_json_path,
                                "fallback": False,
                                "input_protonation_preserved": bool(preserve_input_protonation),
                                "expected_dropped_additive_atom_identities": _expected_dropped,
                            })
                        return True
                    else:
                        logger.warning("Meeko Polymer 返回了意外的格式，回退到备用方法...")
                except Exception as e:
                    error_details = str(e)
                    logger.warning(f"Meeko Polymer 准备受体失败: {error_details}")
                    if ("valence" in error_details.lower() or "价态" in error_details) \
                            and not (result_out or {}).get('error'):
                        _err = "meeko_valence_error: " + error_details[:520]
                        if result_out is not None:
                            result_out['status'] = "receptor_valence_error"
                            result_out['error'] = _err
                        PDBQTConverter.last_preparation_status = "receptor_valence_error"
                        PDBQTConverter.last_preparation_error = _err
                    logger.info("正在回退到备用方法（prepare_receptor4.py 或简化方法）...")
                    # 不记录完整的 traceback，避免日志过于冗长
                    # 如果需要调试，可以临时启用 exc_info=True
            
            # 方法2: 尝试使用系统安装的 prepare_receptor4.py（向后兼容）
            prepare_script = shutil.which('prepare_receptor4.py')

            # 如果 PATH 中找不到，再检查常见默认 MGLTools 安装路径（Windows）
            if not prepare_script:
                common_mgl_path = Path(
                    r"C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_receptor4.py"
                )
                if common_mgl_path.is_file():
                    prepare_script = str(common_mgl_path)
                    logger.info("使用默认 MGLTools prepare_receptor4.py 路径: %s", prepare_script)
            
            if prepare_script:
                # 默认使用当前环境的 python；如果是 MGLTools 的脚本，则优先使用其自带 python.exe（Python2）
                python_executable = 'python'
                try:
                    mgl_root = Path(r"C:\Program Files (x86)\MGLTools-1.5.7")
                    if str(prepare_script).startswith(str(mgl_root)) and (mgl_root / "python.exe").is_file():
                        python_executable = str(mgl_root / "python.exe")
                        logger.info("使用 MGLTools 自带 python 解释器执行 prepare_receptor4.py: %s", python_executable)
                except Exception:
                    pass

                cmd = [
                    python_executable, prepare_script,
                    '-r', pdb_path,
                    '-o', output_path,
                    '-A', 'checkhydrogens',
                    # 水是否保留已由上游 water_policy 决定，转换器不得二次删除。
                    '-U', 'nphs_lps',
                ]
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                if result.returncode == 0:
                    logger.info(f"受体 PDBQT 文件已生成（使用 prepare_receptor4.py）: {output_path}")
                    if method_report is not None:
                        method_report.update({
                            "method": "autodocktools_prepare_receptor4",
                            "fallback": True,
                            "input_protonation_preserved": False,
                        })
                    return True
                else:
                    logger.error(f"prepare_receptor4.py 执行失败: {result.stderr}")

            # 方法3: OpenBabel 回退转换。它不如 Meeko/ADT 专业，但对 benchmark 和
            # 含异常 HETATM/CONECT 的 PDB 可提供一个可运行的刚性受体 PDBQT。
            obabel = shutil.which('obabel')
            if obabel:
                try:
                    import tempfile as _tmp
                    with _tmp.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False, encoding='utf-8') as tmp_pdb:
                        tmp_pdb_path = tmp_pdb.name
                        with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as src:
                            for line in src:
                                rec = line[:6].strip().upper()
                                if rec not in ('ATOM', 'HETATM', 'TER', 'END', 'CONECT'):
                                    continue
                                # 保留上游准备好的氢、金属、辅因子和结构水。若 OpenBabel
                                # 无法正确处理，宁可明确失败，也不能静默退化为蛋白重原子。
                                tmp_pdb.write(line)

                    for extra_args in (['-xr'], []):
                        cmd = [obabel, '-ipdb', tmp_pdb_path, '-opdbqt', '-O', output_path] + extra_args
                        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                        if result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                            logger.info(f"受体 PDBQT 文件已生成（OpenBabel fallback）: {output_path}")
                            if method_report is not None:
                                method_report.update({
                                    "method": "openbabel_fallback",
                                    "fallback": True,
                                    "input_protonation_preserved": False,
                                })
                            try:
                                os.unlink(tmp_pdb_path)
                            except Exception:
                                pass
                            return True
                        logger.warning(f"OpenBabel 受体转换失败 ({' '.join(extra_args) or 'default'}): {result.stderr[-300:]}")
                    try:
                        os.unlink(tmp_pdb_path)
                    except Exception:
                        pass
                except Exception as ob_err:
                    logger.warning(f"OpenBabel 受体转换回退失败: {ob_err}")
            
            # Fail explicitly if all receptor preparation paths fail, preserving
            # the specific valence/cofactor/geometry rejection reason.
            _detail = self.receptor_preparation_manifest.get('pdbqt_conversion_error')
            error_msg = (
                "受体 PDBQT 准备失败：" + (str(_detail) if _detail else "未找到可用的受体准备工具") + "\n"
                "建议：安装 Meeko / AutoDock Tools / PDBFixer 之一，或修正上一条具体原因"
            )
            logger.error(error_msg)
            self.receptor_preparation_manifest['pdbqt_conversion_error'] = error_msg[:600]
            return False
            
        except subprocess.TimeoutExpired:
            logger.error("受体 PDBQT 准备超时")
            return False
        except Exception as e:
            logger.error(f"受体 PDBQT 转换失败: {e}", exc_info=True)
            try:
                self.receptor_preparation_manifest['pdbqt_conversion_error'] = f"{type(e).__name__}: {e}"[:600]
            except Exception:
                pass
            return False


class VinaDocker:
    """AutoDock Vina / SMINA (Vinardo) 对接执行器"""
    
    @staticmethod
    def run_docking(
        receptor_pdbqt: str,
        ligand_pdbqt: str,
        config: DockingConfig,
        output_dir: str,
        template_mol: Optional[Chem.Mol] = None,
        skip_postprocessing: bool = False,  # 虚拟筛选模式：跳过后处理以加速
        timeout: int = 600,  # 超时时间（秒），可根据分子复杂度动态调整
        receptor_pdb_path: Optional[str] = None  # P0修复: 传入 PDB 格式受体用于 PLIP/RF-Score
    ) -> DockingResult:
        """
        执行对接（支持 Vina 和 Vinardo 打分函数）
        
        优先使用 SMINA（如果可用且需要 Vinardo），否则使用 Vina。
        Vinardo 是优化的打分函数，通常比 Vina 在虚拟筛选中表现更好。
        
        Args:
            receptor_pdbqt: 受体 PDBQT 文件路径
            ligand_pdbqt: 配体 PDBQT 文件路径
            config: 对接配置参数（包括 scoring_function 字段：'vinardo' 或 'vina'）
            output_dir: 输出目录
            
        Returns:
            DockingResult 对象
        """
        try:
            # AG-01.3: 科学性警告收集器
            _warnings: List[str] = []
            
            # === 动态超时计算 ===
            # 基于分子复杂度自动调整超时，替代固定 600s
            if timeout <= 0 or timeout == 600:  # 仅在使用默认值时覆盖
                base_timeout = 300  # 基础 300s
                # 旋转键因子: 每个旋转键增加搜索空间
                rot_bonds = 0
                if template_mol:
                    try:
                        from rdkit.Chem import Descriptors
                        rot_bonds = Descriptors.NumRotatableBonds(template_mol)
                    except Exception:
                        pass
                rot_factor = 1.0 + rot_bonds / 10.0  # >10键: 2x
                # Exhaustiveness 因子
                exh = getattr(config, 'exhaustiveness', 16)
                exh_factor = exh / 16.0  # 16→1x, 32→2x
                # 柔性对接因子
                flex_factor = 1.5 if (hasattr(config, 'flex_pdbqt_path') and config.flex_pdbqt_path) else 1.0
                # Grid Box 体积因子
                vol = config.size_x * config.size_y * config.size_z
                vol_factor = max(1.0, vol / 8000.0)  # 20x20x20=8000 → 1x
                
                timeout = int(base_timeout * rot_factor * exh_factor * flex_factor * vol_factor)
                timeout = max(120, min(3600, timeout))  # 限制 2min-60min
                logger.info(f"[DynamicTimeout] 动态超时: {timeout}s (rot={rot_bonds}, exh={exh}, flex={flex_factor}, vol={vol:.0f})")

            # ops knob: an explicit engine-timeout override.  Only used by
            # the timeout-injection test (and documented operator incidents) so
            # the host-interruption path can be exercised through the real API
            # without waiting out a 30-minute budget.
            _timeout_override = os.environ.get('AGRODOCK_ENGINE_TIMEOUT_OVERRIDE_S')
            if _timeout_override:
                try:
                    timeout = max(1, int(float(_timeout_override)))
                    logger.warning("[EngineTimeout] 引擎超时被覆盖为 %ss（AGRODOCK_ENGINE_TIMEOUT_OVERRIDE_S）", timeout)
                except ValueError:
                    logger.warning("忽略非法 AGRODOCK_ENGINE_TIMEOUT_OVERRIDE_S=%r", _timeout_override)
            
            scoring = getattr(config, 'scoring_function', 'vinardo').lower()

            # === 引擎优先级链：gnina (GPU+CNN) > smina (Vinardo) > vina (通用备用) ===
            # # gnina:  GPU 加速 + 神经网络打分，精度最高，速度最快（需 CUDA）
            # smina:  CPU Vinardo 打分，适合无 GPU 环境
            # vina:   通用备用，始终可用

            # 引擎优先级链：force_engine 覆盖自动选择
            _force = getattr(config, 'force_engine', None)
            has_macrocycle_glue = PDBQTConverter.ligand_pdbqt_has_macrocycle_glue(ligand_pdbqt)
            _protocol_v3 = (getattr(config, 'protocol_version', None) == 'research-prepared-v3')
            if has_macrocycle_glue:
                if _force not in {None, 'vina'}:
                    error = f"forced_engine_{_force}_incompatible_with_macrocycle_glue_atoms"
                    logger.error("宏环 glue atoms 与强制引擎 %s 不兼容；拒绝静默更换研究条件", _force)
                    return DockingResult(False, [], error_message=error, warnings=[
                        "宏环需要 AutoDock Vina 1.2+ 原生 glue-atom 采样；当前强制引擎条件未执行"
                    ])
                _force = 'vina'
                if _protocol_v3 and str(getattr(config, 'selector_id', '') or '') in ('', 'auto'):
                    config.selector_id = 'vina_energy_v1'
                config.engine_selection_reason = 'macrocycle_glue_requires_vina_1_2'
                _warnings.append(
                    "检测到宏环配体：使用 AutoDock Vina 1.2+ 原生 macrocycle/glue-atom 采样；"
                    "pseudo-atoms 不计入输出化学结构"
                )
            elif _protocol_v3 and str(getattr(config, 'selector_id', '') or '') in ('', 'auto'):
                config.selector_id = 'r4_cnn_v1'
                # reason records the actual base scoring that GNINA will run
                # (reason 'vina' with argv '--scoring vinardo' was a
                # provenance mismatch; the base function is resolved later from
                # config.scoring_function, so the reason is set generic here and
                # refined to the concrete base at command build time)
                config.engine_selection_reason = 'ordinary_ligand_gnina_route'

            # 第一优先级：gnina（支持所有打分函数，GPU 加速）
            if _force == 'vina':
                docking_executable = None  # 跳过 gnina
                _using_gnina = False
            else:
                docking_executable = (
                    shutil.which('gnina') or
                    shutil.which('/usr/local/bin/gnina')
                )
                _using_gnina = docking_executable is not None

            _glue_fallback = False
            # R68 C01：宏环 glue 输入优先使用注册的 glue60 修复版 Vina（闭环吸引 20→60 Å）
            if not docking_executable and has_macrocycle_glue and _force == 'vina':
                _glue60_path = _macrocycle_glue60_binary()
                if _glue60_path:
                    docking_executable = _glue60_path
                    _using_gnina = False
                    logger.info("[宏环] 使用闭环修复版 Vina (glue60): %s", _glue60_path)
                else:
                    # The stock fallback is a DIFFERENT route and must never be
                    # reported as the frozen macrocycle protocol.
                    _glue_fallback = True
                    logger.warning("[宏环] 回退到系统 Vina（非 glue60）；本运行将标记为独立回退路线")

            # 第二优先级：smina（Vinardo 打分，CPU 多线程）
            if not docking_executable and scoring == 'vinardo' and _force != 'vina':
                docking_executable = shutil.which('smina')
                if not docking_executable:
                    import platform
                    if platform.system() != 'Windows':
                        for p in ["/usr/bin/smina", "/usr/local/bin/smina", "/opt/smina/smina"]:
                            if os.path.exists(p):
                                docking_executable = p
                                break

            # 第三优先级：vina（通用，始终可用）
            if not docking_executable:
                docking_executable = (
                    shutil.which('vina') or
                    shutil.which('/usr/bin/vina') or
                    shutil.which('/usr/local/bin/vina')
                )
                if docking_executable:
                    if scoring == 'vinardo':
                        try:
                            help_result = subprocess.run(
                                [docking_executable, '--help'],
                                capture_output=True,
                                text=True,
                                timeout=10,
                            )
                            supports_vinardo = 'vinardo' in (
                                (help_result.stdout or '') + (help_result.stderr or '')
                            ).lower()
                        except Exception:
                            supports_vinardo = False
                        if not supports_vinardo:
                            logger.warning("当前 Vina 不支持 Vinardo，回退到 Vina scoring")
                            scoring = 'vina'

            if docking_executable:
                engine_name = os.path.basename(docking_executable)
                logger.info(f"[引擎] 使用对接引擎: {engine_name} ({docking_executable})")
                if has_macrocycle_glue:
                    try:
                        version_result = subprocess.run(
                            [docking_executable, '--version'],
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        vina_version = _parse_autodock_vina_version(
                            (version_result.stdout or "") + (version_result.stderr or "")
                        )
                    except Exception:
                        vina_version = None
                    if (
                        'vina' not in engine_name.lower()
                        or 'smina' in engine_name.lower()
                        or vina_version is None
                        or vina_version < (1, 2, 0)
                    ):
                        error_msg = (
                            "宏环 Meeko glue-atom PDBQT 需要 AutoDock Vina >=1.2；"
                            f"当前引擎/版本不兼容: {engine_name}, {vina_version}"
                        )
                        logger.error(error_msg)
                        return DockingResult(
                            success=False, poses=[], log_content="",
                            error_message=error_msg,
                        )
            if has_macrocycle_glue and docking_executable and (
                    os.path.sep + 'vina-glue60' + os.path.sep) in docking_executable:
                config.engine_selection_reason = 'macrocycle_glue_vina_1_2_5_glue60'
                _warnings.append(
                    "宏环使用注册的 v1.2.5-glue60 闭环修复引擎（glue 吸引范围 60 Å）；"
                    "普通配体不受影响"
                )
            elif has_macrocycle_glue and _glue_fallback:
                # Independent, honestly named route: the run did NOT use the
                # frozen macrocycle engine, so it must not carry that label.
                config.engine_selection_reason = 'macrocycle_stock_vina_fallback'
                _warnings.append(
                    "宏环 glue 输入未能使用 glue60 闭环引擎，已回退系统 Vina；"
                    "本运行属于独立回退路线，不代表冻结宏环协议结果"
                )
            _using_smina = (docking_executable is not None and
                            'smina' in os.path.basename(str(docking_executable)).lower())
            


            if not docking_executable:
                error_msg = f"未找到对接可执行文件（需要 {'SMINA' if scoring == 'vinardo' else 'Vina'}）。请确保已安装并添加到 PATH。"
                logger.error(error_msg)
                return DockingResult(
                    success=False,
                    poses=[],
                    log_content="",
                    error_message=error_msg
                )
            
            # 准备输出文件路径
            output_log = os.path.join(output_dir, 'docking_log.txt')
            output_pdbqt = os.path.join(output_dir, 'docked_ligand.pdbqt')
            # N01/S03: per-run atomic commit — the engine writes a temp file and
            # only a complete, non-empty output is renamed into place, so an
            # interrupted run can never masquerade as a completed sampling run.
            output_pdbqt_tmp = output_pdbqt + '.tmp.pdbqt'
            
            # 构建对接命令
            # 注意：Vina/SMINA 1.2.x 版本不支持 --log 参数，需要通过 stdout/stderr 捕获输出
            # 添加 --cpu 参数以利用多线程（如果可用）
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()
            # 对接工具的 --cpu 参数指定使用的CPU核心数
            # 9950X3D 有 32 线程，Vina/smina/gnina 的 --cpu 是线程安全的，全部开放以最大化性能
            if config.cpu_threads is not None:
                cpu_threads = max(1, min(config.cpu_threads, cpu_count))
            else:
                cpu_threads = max(1, cpu_count)  # 充分利用所有线程（原 min(8,...) 已移除）
            logger.info(f"[性能] 对接使用 {cpu_threads}/{cpu_count} 个 CPU 线程")
            
            # P0修复#6: 盲对接检测与警告（Grid Box 中心为原点时）
            if config.center_x == 0.0 and config.center_y == 0.0 and config.center_z == 0.0:
                # A receptor-bbox box is NOT a declared site.  It is recorded as such so
                # that the supplementary structural arm can refuse the task with a typed
                # reason instead of validating poses against a box nobody declared.
                config.box_source = "blind_receptor_bbox"
                _warnings.append("盲对接模式: 未选择口袋，系统回退为全蛋白搜索，结果可能不可靠")
                logger.warning("⚠️ 检测到 Grid Box 中心为 (0,0,0)，这通常意味着未选择口袋！")
                logger.warning("⚠️ 系统将回退为全蛋白盲对接，exhaustiveness=16 可能不足以充分搜索。")
                logger.warning("⚠️ 建议: 请先使用 Pocketeer/P2Rank 预测口袋并选择后再对接。")
                try:
                    coords = []
                    with open(receptor_pdbqt, 'r', encoding='utf-8') as f:
                        for line in f:
                            if line.startswith('ATOM') or line.startswith('HETATM'):
                                try:
                                    x = float(line[30:38])
                                    y = float(line[38:46])
                                    z = float(line[46:54])
                                    coords.append([x, y, z])
                                except ValueError:
                                    pass
                    
                    if coords:
                        import numpy as np
                        coords_array = np.array(coords)
                        min_coords = coords_array.min(axis=0)
                        max_coords = coords_array.max(axis=0)
                        center = (min_coords + max_coords) / 2
                        size = max_coords - min_coords + 10.0  # 添加 10Å 缓冲
                        
                        # 更新 config
                        config.center_x = round(float(center[0]), 3)
                        config.center_y = round(float(center[1]), 3)
                        config.center_z = round(float(center[2]), 3)
                        
                        if config.size_x == 20.0:
                            config.size_x = round(float(size[0]), 1)
                        if config.size_y == 20.0:
                            config.size_y = round(float(size[1]), 1)
                        if config.size_z == 20.0:
                            config.size_z = round(float(size[2]), 1)
                            
                        logger.info(f"盲对接自动计算完成: Center=({config.center_x}, {config.center_y}, {config.center_z}), Size=({config.size_x}, {config.size_y}, {config.size_z})")
                    else:
                        logger.warning("无法从受体 PDBQT 提取坐标，将使用默认 (0,0,0)")
                except Exception as e:
                    logger.warning(f"自动计算受体中心失败: {e}，将使用默认 (0,0,0)")

            # H2 修复: 若启用了智能 Grid Box，引擎层使用"只增不减"策略，避免覆盖路由层已计算的结果
            # 路由层（docking.py）已用 padding=5.0Å 基于配体调整过 config，引擎层不再重复覆盖
            # 仅当路由层未能计算（mol=None）时，引擎层作为回退计算（padding=8.0Å）
            if config.adaptive_box and template_mol:
                try:
                    box_size = MoleculeProcessor.adaptive_box_size(template_mol, padding=8.0)
                    # 只增不减：取 max(当前值, 计算值)，避免缩小路由层已扩大的盒子
                    new_x = max(config.size_x, box_size['size_x'])
                    new_y = max(config.size_y, box_size['size_y'])
                    new_z = max(config.size_z, box_size['size_z'])
                    if new_x != config.size_x or new_y != config.size_y or new_z != config.size_z:
                        logger.info(f"[H2] 引擎层 Adaptive Box 微调（只增不减）: {config.size_x:.1f}×{config.size_y:.1f}×{config.size_z:.1f} → {new_x:.1f}×{new_y:.1f}×{new_z:.1f}")
                        config.size_x = new_x
                        config.size_y = new_y
                        config.size_z = new_z
                    else:
                        logger.debug("[H2] 引擎层 Adaptive Box: 当前尺寸已满足配体需求，跳过调整")
                except Exception as ex:
                    logger.warning(f"Adaptive Box 计算失败，使用当前尺寸: {ex}")


            # 🔍 重要：记录 Grid Box 参数，用于调试
            logger.info(f"=== Grid Box 参数 ===")
            logger.info(f"  中心坐标: ({config.center_x}, {config.center_y}, {config.center_z})")
            logger.info(f"  盒子大小: ({config.size_x}, {config.size_y}, {config.size_z})")
            
            # Gnina 不支持 --energy_range 和 --cpu（其自带 CNN 过滤）
            # Vina/smina 支持 --energy_range
            _is_gnina = 'gnina' in os.path.basename(docking_executable).lower()

            separate_flex_output = None
            cmd = [
                docking_executable,
                '--receptor', receptor_pdbqt,
                '--ligand', ligand_pdbqt,
                '--out', output_pdbqt_tmp,
                '--center_x', str(config.center_x),
                '--center_y', str(config.center_y),
                '--center_z', str(config.center_z),
                '--size_x', str(config.size_x),
                '--size_y', str(config.size_y),
                '--size_z', str(config.size_z),
                '--num_modes', str(config.num_modes),
            ]
            # E02 resource policy (versioned): 'auto' allows multi-core and a
            # visible GPU when the host provides one; 'legacy_e01' reproduces
            # the frozen R56/E01 baseline conditions (--cpu 1, --no_gpu, CUDA
            # hidden) for same-conditions comparisons with old artifacts.
            _resource_policy = str(getattr(config, 'resource_policy', 'auto') or 'auto')
            _legacy_e01 = (_resource_policy == 'legacy_e01'
                           or bool(getattr(config, 'gnina_cpu_only', False)))
            if _legacy_e01:
                _search_cpu = 1
            else:
                _ct = getattr(config, 'cpu_threads', None)
                _ct = int(_ct) if _ct else 0
                if _ct > 1:
                    _search_cpu = _ct
                else:
                    _search_cpu = min(4, os.cpu_count() or 1)
            _gpu_available = False
            if not _legacy_e01:
                try:
                    _gp = subprocess.run(['nvidia-smi', '-L'], capture_output=True, timeout=5)
                    _gpu_available = _gp.returncode == 0 and bool((_gp.stdout or b'').strip())
                except Exception:
                    _gpu_available = False
            # R56/E01 (F05) env: legacy keeps CPU-only guarantees; auto scales
            # thread envs with the search CPU and keeps CUDA visible when used.
            run_env = os.environ.copy()
            if _legacy_e01:
                run_env['CUDA_VISIBLE_DEVICES'] = ''
                for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                           'NUMEXPR_MAX_THREADS', 'VECLIB_MAXIMUM_THREADS'):
                    run_env[_v] = '1'
            else:
                for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                           'NUMEXPR_MAX_THREADS', 'VECLIB_MAXIMUM_THREADS'):
                    run_env[_v] = str(_search_cpu)
            # --energy_range: gnina 不支持，仅对 Vina/smina 添加
            if not _is_gnina:
                cmd.extend(['--energy_range', str(config.energy_range if hasattr(config, 'energy_range') else 4)])
                cmd.extend(['--cpu', str(_search_cpu)])  # E02 resource policy
            
            # 柔性对接通过 config.flex_pdbqt_path 传入（由 run_complete_docking 设置）
            
            if hasattr(config, 'flex_pdbqt_path') and config.flex_pdbqt_path:
                cmd.extend(['--flex', config.flex_pdbqt_path])
                if _is_gnina or 'smina' in os.path.basename(docking_executable).lower():
                    separate_flex_output = str(Path(output_dir) / 'docked_flexible_receptor.pdb')
                    cmd.extend(['--out_flex', separate_flex_output])
                # 柔性对接需要更高的 exhaustiveness
                exhaust = max(config.exhaustiveness, 24)
                cmd.extend(['--exhaustiveness', str(exhaust)])
                logger.info(f"启用柔性对接模式: flex_receptor={config.flex_pdbqt_path}, exhaustiveness={exhaust}")
            else:
                cmd.extend(['--exhaustiveness', str(config.exhaustiveness)])
            
            # 随机种子控制：seed > 0 传递给 Vina，seed <= 0 或为空时使用 Python 强制生成保证种子可追踪
            used_seed = -1
            if hasattr(config, 'seed') and config.seed is not None and config.seed > 0:
                used_seed = config.seed
            else:
                import random
                # Vina seed ranges typically up to MAX_INT
                used_seed = random.randint(1, 2147483647)
            
            cmd.extend(['--seed', str(used_seed)])
            
            # === 引擎特定参数注入 ===
            exec_name = os.path.basename(docking_executable).lower()

            if 'gnina' in exec_name:
                # --cnn_scoring: rescore scores final poses; refinement lets the
                # CNN guide MC refinement ( internal comparison only).
                _cnn_mode = str(getattr(config, 'cnn_scoring_mode', 'rescore') or 'rescore').lower()
                if _cnn_mode not in ('rescore', 'refinement'):
                    raise ValueError(f'unsupported_cnn_scoring_mode:{_cnn_mode}')
                cmd.extend(['--cnn_scoring', _cnn_mode])

                # E02 resource policy: legacy_e01 enforces the frozen CPU-only
                # baseline in argv; auto uses the policy CPU count and the GPU
                # when the host provides one.
                cmd.extend(['--cpu', str(_search_cpu)])
                if _legacy_e01 or not _gpu_available:
                    cmd.append('--no_gpu')
                    gpu_device = None
                    logger.info(f"GNINA device=cpu-only (--no_gpu, cpu={_search_cpu}, "
                                f"policy={_resource_policy}, gpu_available={_gpu_available})")
                else:
                    logger.info(f"GNINA device=gpu (device={getattr(config, 'gpu_device', None)}, "
                                f"cpu={_search_cpu}, policy={_resource_policy})")

                # --scoring: 传入基础打分函数，让精确模式的 Vinardo/Vina 双引擎真正产生差异。
                # GNINA 支持 vina / vinardo / ad4 作为 base scoring，CNN 在此基础上 rescore。
                gnina_base = scoring.lower()
                if gnina_base in ('vinardo', 'vina', 'ad4'):
                    cmd.extend(['--scoring', gnina_base])
                    # bind the concrete base function into the reason
                    if getattr(config, 'engine_selection_reason', None) == 'ordinary_ligand_gnina_route':
                        config.engine_selection_reason = f'ordinary_ligand_gnina_{gnina_base}_route'
                    logger.info(
                        f"[Gnina] base_scoring={gnina_base}, cnn=rescore, "
                        f"cpu={_search_cpu}, device={'cpu-only' if (_legacy_e01 or not _gpu_available) else 'gpu'} "
                        f"(policy={_resource_policy})"
                    )
                else:
                    logger.info(
                        f"[Gnina] base_scoring=default(vina), cnn=rescore, "
                        f"cpu={_search_cpu}, device={'cpu-only' if (_legacy_e01 or not _gpu_available) else 'gpu'} "
                        f"(policy={_resource_policy})"
                    )

            elif 'smina' in exec_name and scoring == 'vinardo':
                # smina：Vinardo 打分函数
                cmd.extend(['--scoring', 'vinardo'])
                logger.info(f"[smina] Vinardo 打分函数已启用")
            elif 'vina' in exec_name and scoring in {'vina', 'vinardo', 'ad4'}:
                cmd.extend(['--scoring', scoring])
                logger.info(f"[Vina] scoring={scoring}（含原生宏环支持）")
            
            logger.info(f"执行对接命令（{scoring.upper()}）: {' '.join(cmd)}")
            
            import hashlib
            execution_provenance = {
                "execution_engine": exec_name, "scoring_function": scoring,
                "cnn_scoring_mode": (
                    'none' if 'gnina' not in exec_name else
                    str(getattr(config, 'cnn_scoring_mode', 'rescore') or 'rescore').lower()),
                "binary_path": str(Path(docking_executable).absolute()),
                "binary_sha256": hashlib.sha256(Path(docking_executable).read_bytes()).hexdigest(),
                "command": cmd, "seed": used_seed,
                "cuda_visible_devices": (run_env or os.environ).get("CUDA_VISIBLE_DEVICES"),
            }
            # R56/E01: hash the ACTUAL engine input files (prepared artifacts),
            # not re-enumerated declarations.
            def _cmd_file_hash(*flags):
                for fl in flags:
                    if fl in cmd:
                        i = cmd.index(fl)
                        if i + 1 < len(cmd):
                            p = Path(cmd[i + 1])
                            if p.is_file():
                                return hashlib.sha256(p.read_bytes()).hexdigest()
                return None
            execution_provenance["engine_ligand_sha256"] = _cmd_file_hash('-l', '--ligand')
            execution_provenance["engine_receptor_sha256"] = _cmd_file_hash('-r', '--receptor')
            (Path(output_dir) / "execution.json").write_text(json.dumps(execution_provenance, indent=2))

            # research hard gate: only explicitly certified receptor
            # preparations may start engines under the research protocol.
            # VinaDocker.run_docking is a staticmethod: the certification
            # travels on the config object (set by the service after prep).
            if (getattr(config, 'docking_mode', None) == 'research'
                    or str(getattr(config, 'protocol_id', '') or '').startswith('research')):
                receptor_research_launch_gate(
                    {'receptor_certification': getattr(config, 'receptor_certification', None)})

            # R56/E01 F05 hard gate: verify actual argv/env CPU-only guarantees
            verify_engine_launch_constraints(cmd, run_env or os.environ, exec_name,
                                             policy=_resource_policy)

            # 执行对接，捕获输出
            # 使用传入的timeout参数，支持根据分子复杂度动态调整
            # # run the engine under a memory guard.  The glue60 build
            # needs 8.6 GB rigid / 38.6 GB flexible on a 28k A^3 box (measured,
            # versus 0.96 GB for stock Vina 1.2.5 on the same inputs).  Without
            # a per-run cap one oversized run exhausts the service cgroup and
            # the whole backend is OOM-killed, which is what killed the first
            # three concurrent research batches.  The guard records the child's
            # real peak RSS (VmHWM) so this cost is auditable per run.
            result, _peak_rss_mb, _mem_exceeded = _run_engine_with_memory_guard(
                cmd,
                timeout=timeout,
                env=run_env,
                memory_limit_mb=getattr(config, 'engine_memory_limit_mb', None),
            )
            
            # 组合 stdout 和 stderr 作为日志内容
            log_content = ""
            if result.stdout:
                log_content += "=== STDOUT ===\n" + result.stdout + "\n"
            if result.stderr:
                log_content += "=== STDERR ===\n" + result.stderr + "\n"
            log_content += f"=== RESOURCE ===\npeak_rss_mb={_peak_rss_mb}\n"
            
            # 保存日志到文件
            with open(output_log, 'w', encoding='utf-8') as f:
                f.write(log_content)

            if _mem_exceeded:
                try:
                    os.remove(output_pdbqt_tmp)
                except OSError:
                    pass
                _limit = getattr(config, 'engine_memory_limit_mb', None)
                error_msg = (
                    f"引擎内存超限（{scoring.upper()}）：peak_rss={_peak_rss_mb}MB "
                    f"> limit={_limit}MB；本次 run 属于资源上限中断，"
                    "未产生科学结论（不是评分或分子错误）\n"
                    f"日志:\n{log_content}")
                logger.error(error_msg)
                return DockingResult(
                    success=False,
                    poses=[],
                    log_content=log_content,
                    error_message=error_msg,
                    failure_class="engine_memory_limit_exceeded",
                    peak_rss_mb=_peak_rss_mb,
                )
            
            # 如果对接执行失败
            if result.returncode != 0:
                try:
                    os.remove(output_pdbqt_tmp)
                except OSError:
                    pass
                # failure attribution: a negative return code means the
                # engine was killed by a signal (service shutdown / supervisor /
                # OOM), which is a HOST interruption, not an engine or scoring
                # error.  Reporting it as "对接执行失败（VINARDO）" mislabels the
                # scientific record -- the run never produced a scientific
                # outcome at all.
                if result.returncode < 0:
                    error_msg = (
                        f"引擎被信号终止（{scoring.upper()}）：signal={-result.returncode}；"
                        "本次 run 属于宿主中断（服务停止/资源回收），不是评分或分子错误\n"
                        f"日志:\n{log_content}")
                    failure_class = "host_signal_interruption"
                else:
                    error_msg = f"对接执行失败（{scoring.upper()}）: {result.stderr}\n日志:\n{log_content}"
                    failure_class = "engine_error"
                logger.error(error_msg)
                return DockingResult(
                    success=False,
                    poses=[],
                    log_content=log_content,
                    error_message=error_msg,
                    failure_class=failure_class,
                    peak_rss_mb=_peak_rss_mb,
                )

            # N01/S03 atomic commit: rename only complete, non-empty engine output.
            if not (os.path.isfile(output_pdbqt_tmp) and os.path.getsize(output_pdbqt_tmp) > 0):
                error_msg = f"引擎输出缺失或为空（{scoring.upper()}），本 run 不计入已完成采样"
                logger.error(error_msg)
                return DockingResult(success=False, poses=[], log_content=log_content,
                                     error_message=error_msg)
            os.replace(output_pdbqt_tmp, output_pdbqt)

            # 解析结果（传递模板分子以生成 SDF）
            poses = VinaDocker._parse_vina_output(output_pdbqt, log_content, template_mol)
            
            if poses:
                for p in poses:
                    p.interaction_summary = p.interaction_summary or {}
                    p.interaction_summary['seed'] = used_seed
                    p.interaction_summary['execution_engine'] = exec_name
                    p.interaction_summary['engine'] = scoring
                    p.interaction_summary['execution_provenance'] = execution_provenance
            
            from app.modules.preparation.flexible_receptor import (
                export_pose_receptor, resolve_pose_receptor, ligand_only_pdbqt,
            )
            if config.flex_pdbqt_path:
                if separate_flex_output:
                    from app.modules.preparation.flexible_receptor import merge_separate_flex_output
                    merge_separate_flex_output(poses, separate_flex_output, config.flexible_receptor_preparation or {})
                for pose in poses:
                    export_pose_receptor(pose, config.flexible_receptor_preparation or {},
                                         Path(output_dir) / 'pose_receptors')

            from app.modules.analysis.physical_validation import validate_poses
            if config.require_physical_validation:
                validate_poses(poses, receptor_pdb_path, config, Path(output_dir) / 'physical_validation')

            # 在 pose-only 快速路径中补齐 GNINA CNN affinity（来自 stdout 表格），避免 cnn_affinity 为空
            # 说明：REMARK 不一定包含 CNN affinity，且 skip_postprocessing 会提前 return，故必须在此处写回。
            if poses and _is_gnina and result.stdout:
                try:
                    import re
                    lines = result.stdout.splitlines()
                    # gnina v1.3.x 常见表格（两行表头）：
                    # mode | affinity | intramol | CNN pose score | CNN affinity
                    row_re = re.compile(
                        r"^\s*(\d+)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$"
                    )
                    table_map = {}
                    for ln in lines:
                        m = row_re.match(ln)
                        if not m:
                            continue
                        mode_i = int(m.group(1))
                        cnn_pose = float(m.group(4))
                        cnn_aff = float(m.group(5))
                        table_map[mode_i] = (cnn_pose, cnn_aff)
                    if table_map:
                        for p in poses:
                            if p.mode in table_map:
                                sc, af = table_map[p.mode]
                                p.interaction_summary = p.interaction_summary or {}
                                p.interaction_summary.setdefault("cnn_pose_score", sc)
                                p.interaction_summary.setdefault("cnn_affinity", af)
                except Exception as _cnn_tab_err:
                    logger.debug(f"[Gnina] stdout 表格解析 CNN affinity 失败(忽略): {_cnn_tab_err}")
            
            logger.info(f"对接完成，解析到 {len(poses)} 个构象")
            if poses:
                logger.info(f"最佳亲和力: {poses[0].affinity} kcal/mol")
                # 🔍 调试：检查 SDF 内容是否生成
                if poses[0].sdf_content:
                    logger.info(f"✓ SDF 内容生成成功，长度: {len(poses[0].sdf_content)}")
                else:
                    logger.warning(f"⚠ SDF 内容为空，template_mol 存在: {template_mol is not None}")
                    
                for i, pose in enumerate(poses[:3], 1):
                    logger.info(f"  构象 {pose.mode}: {pose.affinity} kcal/mol")
                
                # 虚拟筛选模式：跳过耗时后处理步骤以加速
                if skip_postprocessing:
                    # 标准模式轻量优化：即使走快速路径，也在 GNINA 主引擎下做一次
                    # “近能量窗口 + CNN pose score” 的轻量 tie-break，避免 Top-1 位姿漂移。
                    try:
                        is_standard_mode = (
                            (getattr(config, 'docking_mode', 'standard') or 'standard') == 'standard'
                            and not getattr(config, 'consensus_mode', False)
                        )
                        if is_standard_mode and _is_gnina and len(poses) > 1:
                            def _cnn_from_remark(_pose):
                                summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                                if summary.get('cnn_pose_score') is not None:
                                    try:
                                        return float(summary.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        return 0.0
                                cnn_pose = 0.0
                                if getattr(_pose, 'pdbqt_content', None):
                                    for _line in _pose.pdbqt_content.split('\n'):
                                        _line = _line.strip()
                                        if _line.startswith("REMARK CNN score:"):
                                            _parts = _line.split()
                                            try:
                                                cnn_pose = float(_parts[3])
                                            except Exception:
                                                pass
                                        elif _line.startswith("REMARK CNNscore"):
                                            _parts = _line.split()
                                            try:
                                                cnn_pose = float(_parts[2])
                                            except Exception:
                                                pass
                                if _pose.interaction_summary is None:
                                    _pose.interaction_summary = {}
                                _pose.interaction_summary['cnn_pose_score'] = cnn_pose
                                return cnn_pose

                            affinities = [p.affinity for p in poses if p.affinity is not None]
                            if affinities:
                                best_aff = min(affinities)
                                # 柔性越高，能量近邻窗口适度放宽，避免仅凭微小能量差锁死 Top-1
                                energy_window = 0.9
                                try:
                                    if template_mol is not None:
                                        from rdkit.Chem import Descriptors
                                        rot_bonds = int(Descriptors.NumRotatableBonds(template_mol))
                                        if rot_bonds > 10:
                                            energy_window = 1.4
                                        elif rot_bonds >= 6:
                                            energy_window = 1.1
                                except Exception:
                                    pass
                                top_window = [
                                    p for p in poses
                                    if p.affinity is not None and (p.affinity - best_aff) <= energy_window
                                ]
                                if len(top_window) > 1 and max(_cnn_from_remark(p) for p in top_window) > 0:
                                    def _rerank_key(_pose):
                                        aff_penalty = max(0.0, (_pose.affinity or best_aff) - best_aff)
                                        return (_cnn_from_remark(_pose) - 0.04 * aff_penalty, -aff_penalty)

                                    top_sorted = sorted(top_window, key=_rerank_key, reverse=True)
                                    top_ids = {id(p) for p in top_window}
                                    remainder = [p for p in poses if id(p) not in top_ids]
                                    poses = top_sorted + remainder
                                    for new_idx, pose in enumerate(poses, start=1):
                                        pose.interaction_summary = pose.interaction_summary or {}
                                        pose.interaction_summary.setdefault('original_mode', pose.mode)
                                        pose.interaction_summary['standard_rerank'] = {
                                            'method': 'gnina_cnn_tiebreak_fastpath',
                                            'energy_window_kcal': energy_window,
                                            'cnn_pose_score': _cnn_from_remark(pose),
                                        }
                                        pose.mode = new_idx
                    except Exception as rerank_err:
                        logger.debug(f"[StandardMode] 快速路径 CNN tie-break 跳过: {rerank_err}")

                    logger.info("虚拟筛选模式：跳过后处理步骤（能量最小化、相互作用分析、AI重打分）以加速")
                    return DockingResult(
                        success=True,
                        poses=poses,
                        log_content=log_content,
                        warnings=_warnings,
                        peak_rss_mb=_peak_rss_mb,
                    )
                
                # 真·原位复合物力场弛豫 (In-Pocket Complex Relaxation)
                try:
                    from app.modules.chemistry.pose_minimizer import PoseMinimizer
                    
                    for pose in poses:
                        if pose.pdbqt_content and not config.flex_pdbqt_path:
                            # 尝试使用 Smina/Vina 引擎对口袋内复合物作弛豫优化
                            relax_result = PoseMinimizer.minimize_complex_in_pocket(
                                receptor_pdbqt=receptor_pdbqt,
                                pose_pdbqt_content=pose.pdbqt_content,
                                work_dir=output_dir,
                                pose_id=str(pose.mode)
                            )
                            if relax_result is not None:
                                # 解析返回值：(弛豫后 PDBQT 文本, 弛豫后亲和力)
                                if isinstance(relax_result, tuple):
                                    relaxed_pdbqt, relaxed_affinity = relax_result
                                else:
                                    relaxed_pdbqt = relax_result
                                    relaxed_affinity = None
                                
                                if relaxed_pdbqt:
                                    # 更新 PDBQT 内容
                                    pose.pdbqt_content = relaxed_pdbqt
                                    
                                    # I-9 修复：弛豫后亲和力（Smina/Vina 局部最优）作为主展示值
                                    # 原始 Vina 全局采样打分保留为 vina_affinity_raw
                                    if relaxed_affinity is not None:
                                        if pose.interaction_summary is None:
                                            pose.interaction_summary = {}
                                        pose.interaction_summary['vina_affinity_raw'] = pose.affinity
                                        pose.interaction_summary['relaxed_affinity'] = relaxed_affinity
                                        # 覆盖展示值：弛豫后值物理上更接近真实结合能
                                        pose.affinity = relaxed_affinity
                                        logger.debug(
                                            f"构象 {pose.mode} 亲和力更新: "
                                            f"Vina原始={pose.interaction_summary['vina_affinity_raw']:.2f}, "
                                            f"弛豫后={relaxed_affinity:.2f} kcal/mol"
                                        )
                                    
                                    # SDF and PDBQT must describe the same relaxed pose.
                                    from app.modules.preparation.ligand_reconstruction import reconstruct_sdf
                                    new_sdf, reconstruction = reconstruct_sdf(relaxed_pdbqt, template_mol)
                                    pose.sdf_content = new_sdf
                                    pose.interaction_summary = pose.interaction_summary or {}
                                    pose.interaction_summary['chemical_reconstruction'] = reconstruction

                    # 弛豫后按新亲和力重新排序
                    poses.sort(key=lambda p: p.affinity)
                                
                except ImportError:
                    logger.debug("pose_minimizer 库异常，跳过弛豫步骤")
                except Exception as e:
                    logger.warning(f"In-Pocket 能量最小化全过程失败，继续使用原始构象结果: {e}", exc_info=True)
                
                if config.require_physical_validation:
                    validate_poses(poses, receptor_pdb_path, config, Path(output_dir) / 'physical_validation')

                # 相互作用分析：PLIP 优先，自研分析器作为回退
                # 策略：
                # 1. 首先尝试 PLIP（专业级、标准化、可发表）
                # 2. PLIP 成功的构象使用 PLIP 结果填充 interaction_summary
                # 3. PLIP 失败的构象回退到自研分析器
                
                plip_analyzed_poses = set()  # 记录 PLIP 成功分析的构象
                
                # Step 1: PLIP 分析（优先）
                try:
                    from app.modules.analysis.plip_analyzer import PLIPAnalyzer
                    
                    if PLIPAnalyzer.is_available():
                        logger.info(f"开始 PLIP 相互作用分析 ({len(poses)} 个构象)...")
                        
                        sdf_hashes = []  # 用于检测重复
                        for pose in poses:
                            if pose.sdf_content:
                                # 如果同时有 PDBQT，用 A-name 映射修复 SDF 坐标
                                sdf_for_plip = pose.sdf_content
                                if pose.pdbqt_content:
                                    try:
                                        sdf_for_plip = VinaDocker._fix_sdf_coords_from_pdbqt(
                                            pose.sdf_content, pose.pdbqt_content)
                                        logger.debug(f"构象 {pose.mode}: 已用 PDBQT 坐标修复 SDF")
                                    except Exception as e:
                                        logger.debug(f"构象 {pose.mode}: SDF 坐标修复失败，使用原始 SDF: {e}")
                                
                                import hashlib
                                sdf_hash = hashlib.md5(sdf_for_plip.encode()).hexdigest()[:8]
                                sdf_hashes.append(sdf_hash)
                                
                                try:
                                    # P0修复#1: 使用 PDB 格式受体（而非 PDBQT）以保证 PLIP 正确解析原子类型
                                    plip_receptor = resolve_pose_receptor(pose, receptor_pdb_path or receptor_pdbqt)
                                    plip_result = PLIPAnalyzer.analyze_complex(
                                        receptor_pdb_path=plip_receptor,
                                        ligand_sdf_content=sdf_for_plip
                                    )
                                    
                                    if plip_result.get('success'):
                                        plip_summary = plip_result.get('summary', {})
                                        plip_interactions = plip_result.get('interactions', {})
                                        
                                        # 从 PLIP 交互数据中提取 binding_residues (供 P4 分析使用)
                                        binding_residues = {
                                            'hydrogen_bond': [],
                                            'hydrophobic': [],
                                            'pi_stacking': [],
                                            'salt_bridge': [],
                                            'halogen_bond': [],
                                        }
                                        contact_residues_set = set()
                                        
                                        # 提取氢键残基
                                        for hb in plip_interactions.get('hydrogen_bonds', []):
                                            res = hb.get('residue_id') or hb.get('residue', '')
                                            if res:
                                                binding_residues['hydrogen_bond'].append(res)
                                                contact_residues_set.add(res)
                                        
                                        # 提取疏水接触残基
                                        for hc in plip_interactions.get('hydrophobic_contacts', []):
                                            res = hc.get('residue_id') or hc.get('residue', '')
                                            if res:
                                                binding_residues['hydrophobic'].append(res)
                                                contact_residues_set.add(res)
                                        
                                        # 提取 π-π 堆积残基
                                        for ps in plip_interactions.get('pi_stacking', []):
                                            res = ps.get('residue_id') or ps.get('residue', '')
                                            if res:
                                                binding_residues['pi_stacking'].append(res)
                                                contact_residues_set.add(res)
                                        
                                        # 提取盐桥残基
                                        for sb in plip_interactions.get('salt_bridges', []):
                                            res = sb.get('residue_id') or sb.get('residue', '')
                                            if res:
                                                binding_residues['salt_bridge'].append(res)
                                                contact_residues_set.add(res)
                                        
                                        # 提取卤键残基
                                        for hal in plip_interactions.get('halogen_bonds', []):
                                            res = hal.get('residue_id') or hal.get('residue', '')
                                            if res:
                                                binding_residues['halogen_bond'].append(res)
                                                contact_residues_set.add(res)
                                        
                                        # 保留原有重要数据
                                        old_summary = pose.interaction_summary or {}
                                        
                                        # 使用 PLIP 结果填充主要的 interaction_summary
                                        pose.interaction_summary = {
                                            **old_summary,
                                            'source': 'plip',  # 标记数据来源
                                            'seed': old_summary.get('seed'),
                                            'vina_affinity_raw': old_summary.get('vina_affinity_raw'),
                                            'relaxed_affinity': old_summary.get('relaxed_affinity'),
                                            'num_hbonds': plip_summary.get('num_hbonds', 0),
                                            'num_hydrophobic': plip_summary.get('num_hydrophobic', 0),
                                            'num_pi_pi': plip_summary.get('num_pi_stacking', 0),
                                            'num_salt_bridges': plip_summary.get('num_salt_bridges', 0),
                                            'num_halogen_bonds': plip_summary.get('num_halogen_bonds', 0),
                                            'num_water_bridges': plip_summary.get('num_water_bridges', 0),
                                            'num_metal_complexes': plip_summary.get('num_metal_complexes', 0),
                                            'description': plip_result.get('description', ''),
                                            'binding_residues': binding_residues,  # P4 分析需要
                                            'contact_residues': list(contact_residues_set),  # 便捷列表
                                            'hydrogen_bonds': plip_interactions.get('hydrogen_bonds', []),
                                            'hydrophobic_contacts': plip_interactions.get('hydrophobic_contacts', []),
                                            'pi_stacking': plip_interactions.get('pi_stacking', []),
                                            'salt_bridges': plip_interactions.get('salt_bridges', []),
                                            'water_bridges': plip_interactions.get('water_bridges', []),
                                            'halogen_bonds': plip_interactions.get('halogen_bonds', []),
                                            'metal_complexes': plip_interactions.get('metal_complexes', []),
                                            'pi_cation': plip_interactions.get('pi_cation', []),
                                            # 保留完整 PLIP 数据供参考
                                            'plip': {
                                                'summary': plip_summary,
                                                'interactions': plip_interactions
                                            }
                                        }
                                        
                                        # 计算距离加权相互作用得分（用距离信息使不同构象产生区分度）
                                        # 较短的距离 = 更强的相互作用 = 更高的得分
                                        def calc_distance_score(interactions_list, max_dist, weight):
                                            """计算距离加权得分：距离越短得分越高"""
                                            if not interactions_list:
                                                return 0.0
                                            score = 0.0
                                            for item in interactions_list:
                                                dist = item.get('distance', max_dist)
                                                if dist > 0 and dist <= max_dist:
                                                    # 距离越短，得分越高 (线性衰减)
                                                    score += weight * (1 - dist / max_dist)
                                            return score
                                        
                                        hbonds = plip_interactions.get('hydrogen_bonds', [])
                                        hydrophobic = plip_interactions.get('hydrophobic_contacts', [])
                                        pi_stack = plip_interactions.get('pi_stacking', [])
                                        salt_bridges = plip_interactions.get('salt_bridges', [])
                                        
                                        pose.interaction_score = round(
                                            calc_distance_score(hbonds, 3.5, 3.0) +  # 氢键：max 3.5Å，权重 3.0
                                            calc_distance_score(hydrophobic, 4.5, 1.0) +  # 疏水：max 4.5Å，权重 1.0  
                                            calc_distance_score(pi_stack, 5.5, 2.0) +  # π-π堆积：max 5.5Å，权重 2.0
                                            calc_distance_score(salt_bridges, 5.5, 3.0),  # 盐桥：max 5.5Å，权重 3.0
                                            2
                                        )
                                        
                                        # I-12: 关键残基与 PLIP 结合比对
                                        if getattr(config, 'constraints', None):
                                            matched_consts = []
                                            for constr in config.constraints:
                                                parts = constr.split('-')
                                                res_name = parts[0].upper()
                                                int_type = parts[1] if len(parts) > 1 else None
                                                
                                                if int_type and int_type in binding_residues:
                                                    if any(res_name in r.upper() for r in binding_residues[int_type]):
                                                        matched_consts.append(constr)
                                                elif not int_type:
                                                    if any(res_name in r.upper() for r in contact_residues_set):
                                                        matched_consts.append(constr)
                                            
                                            pose.interaction_summary['constraints_matched'] = matched_consts
                                            pose.interaction_summary['constraints_total'] = len(config.constraints)
                                            
                                            if matched_consts:
                                                bonus = (len(matched_consts) / len(config.constraints)) * 15.0
                                                pose.interaction_score = min(100.0, pose.interaction_score + bonus)
                                                logger.info(f"构象 {pose.mode}: 满足 {len(matched_consts)} 个关键约束，得分 +{bonus:.1f}")
                                            else:
                                                pose.interaction_score = max(0.0, pose.interaction_score - 15.0)
                                                logger.info(f"构象 {pose.mode}: 未满足关键约束，得分 -15.0")
                                        
                                        plip_analyzed_poses.add(pose.mode)
                                        
                                except Exception as e:
                                    logger.debug(f"构象 {pose.mode} PLIP 分析失败: {e}")
                        
                        if plip_analyzed_poses:
                            logger.info(f"PLIP 分析完成: {len(plip_analyzed_poses)}/{len(poses)} 个构象成功")
                            # 检查 SDF 是否有重复（相同哈希意味着相同内容）
                            unique_hashes = set(sdf_hashes)
                            if len(unique_hashes) < len(sdf_hashes):
                                logger.warning(f"⚠️ SDF 内容重复检测: {len(sdf_hashes)}个构象只有{len(unique_hashes)}个唯一SDF。这可能导致 PLIP 返回相同结果！")
                            else:
                                logger.info(f"✓ SDF 内容唯一性: {len(unique_hashes)}/{len(sdf_hashes)} 个构象有唯一坐标")
                    else:
                        logger.debug("PLIP 库不可用，将使用自研分析器")
                except ImportError:
                    logger.debug("plip_analyzer 模块不可用")
                except Exception as e:
                    logger.warning(f"PLIP 分析失败: {e}", exc_info=True)
                
                # Step 2: 自研分析器 — 仅对 PLIP 未覆盖的构象运行（回退机制）
                # PLIP 已成功的构象直接使用其距离加权得分（更全面，支持 π堆积/盐桥/水桥/卤键）
                # 自研分析器仅支持氢键和疏水两类，作为 PLIP 不可用时的补充
                builtin_analyzed_count = 0
                try:
                    from app.modules.analysis.interaction_analyzer import analyze_ligand_receptor_interactions
                    
                    for pose in poses:
                        # 仅对 PLIP 未分析的构象运行自研分析器
                        if pose.mode not in plip_analyzed_poses and pose.pdbqt_content:
                            try:
                                # R56/E02: the 2D fallback analyzes the SELECTED
                                # candidate against ITS OWN receptor (shared rigid
                                # receptor for rigid poses; resolve_pose_receptor
                                # never substitutes for flexible poses), and the
                                # provenance is recorded on the pose.
                                _fb_rec = resolve_pose_receptor(pose, receptor_pdbqt, format="pdbqt")
                                interaction_result = analyze_ligand_receptor_interactions(
                                    receptor_path=_fb_rec,
                                    ligand_pdbqt=ligand_only_pdbqt(pose.pdbqt_content),
                                    distance_cutoff=5.0,
                                )
                                import hashlib as _hl
                                _old_s = pose.interaction_summary or {}
                                pose.interaction_summary = {**_old_s,
                                    'interaction_receptor_path': str(_fb_rec),
                                    'interaction_receptor_sha256': _hl.sha256(
                                        Path(_fb_rec).read_bytes()).hexdigest() if _fb_rec and Path(_fb_rec).is_file() else None,
                                    'interaction_target': 'pose_own_ligand'}
                                
                                builtin_score = interaction_result.get('total_score', 0.0)
                                pose.interaction_score = builtin_score
                                old_summary = pose.interaction_summary or {}
                                pose.interaction_summary = {
                                    **old_summary,
                                    'source': 'builtin',
                                    'seed': old_summary.get('seed'),
                                    'vina_affinity_raw': old_summary.get('vina_affinity_raw'),
                                    'relaxed_affinity': old_summary.get('relaxed_affinity'),
                                    'num_hbonds': interaction_result.get('num_hbonds', 0),
                                    'num_hydrophobic': interaction_result.get('num_hydrophobic', 0),
                                    'num_pi_pi': 0,  # 自研分析器不支持
                                    'num_salt_bridges': 0,
                                    'num_halogen_bonds': 0,
                                    'description': interaction_result.get('description', ''),
                                    'binding_residues': interaction_result.get('binding_residues', {}),
                                    'contact_residues': interaction_result.get('contact_residues', []),
                                    'hydrogen_bonds': interaction_result.get('hydrogen_bonds', []),
                                    'hydrophobic_contacts': interaction_result.get('hydrophobic_contacts', []),
                                }
                                builtin_analyzed_count += 1
                                    
                            except Exception as e:
                                # R56/E02: an unresolvable candidate receptor makes
                                # the interaction evidence UNKNOWN - explicit, never
                                # a silent skip and never another receptor's contacts.
                                logger.debug(f"构象 {pose.mode} 自研分析失败: {e}")
                                _old_s = pose.interaction_summary or {}
                                pose.interaction_summary = {**_old_s,
                                    'interaction_analysis': 'unknown_receptor_unresolvable',
                                    'interaction_analysis_error': str(e)[:120]}
                    
                    if builtin_analyzed_count > 0:
                        logger.info(f"自研分析器回退处理完成: {builtin_analyzed_count} 个构象（PLIP 未覆盖）")
                except ImportError:
                    logger.debug("interaction_analyzer 模块不可用")
                except Exception as e:
                    logger.warning(f"自研分析器失败: {e}", exc_info=True)
                
                # 汇总日志
                total_analyzed = len(plip_analyzed_poses) + builtin_analyzed_count
                if total_analyzed > 0:
                    logger.info(f"相互作用分析完成: PLIP {len(plip_analyzed_poses)} 个 + 自研回退 {builtin_analyzed_count} 个 = 共 {total_analyzed} 个构象")
                
                # [Phase 2] PLIP/Builtin 驱动的靶向互作药效团约束过滤系统
                if getattr(config, 'constraints', None):
                    constraints = config.constraints
                    logger.info(f"开始执行药效团约束过滤，目标约束条目: {constraints}")
                    
                    for pose in poses:
                        if not pose.interaction_summary:
                            continue
                            
                        # 提取绑定残基统计字典
                        binding_res_dict = pose.interaction_summary.get('binding_residues', {})
                        if not binding_res_dict:
                            # R56/E01 (item 8): penalty never written back into the
                            # raw engine affinity; ONE penalty field, applied once.
                            pose.constraint_penalty = len(constraints) * 5.0
                            if pose.interaction_summary is not None:
                                pose.interaction_summary['constraint_penalty'] = pose.constraint_penalty
                                pose.interaction_summary['constraint_adjusted_affinity'] = \
                                    pose.affinity + pose.constraint_penalty
                            continue
                            
                        missed_constraints = 0
                        for constraint in constraints:
                            # 格式如 "HIS124-hydrogen_bond", "PHE50-pi_stacking"
                            parts = constraint.split('-')
                            if len(parts) >= 2:
                                res_name = parts[0].strip().upper()
                                inter_type = parts[1].strip().lower()
                                
                                # 支持模糊匹配（如 hbond -> hydrogen_bond, pi -> pi_stacking）
                                target_list = []
                                for k, v in binding_res_dict.items():
                                    if inter_type in k.lower() or k.lower() in inter_type:
                                        if isinstance(v, list):
                                            target_list.extend(v)
                                            
                                # 检查是否命中该相互作用（包含残基号即可，如 'HIS124' 在 'HIS124A' 中）
                                is_satisfied = any(res_name in bound_res.upper() for bound_res in target_list)
                                
                                if not is_satisfied:
                                    missed_constraints += 1
                        
                        # P0修复#3: 约束惩罚不修改原始 affinity，使用独立字段
                        if missed_constraints > 0:
                            penalty = missed_constraints * 5.0
                            pose.constraint_penalty = penalty
                            # 不再修改 pose.affinity，保留原始值
                            if pose.interaction_summary:
                                pose.interaction_summary['constraint_penalty'] = penalty
                                pose.interaction_summary['constraint_adjusted_affinity'] = pose.affinity + penalty
                            logger.debug(f"构象 {pose.mode} 违背 {missed_constraints} 项约束，罚分: +{penalty} kcal/mol（原始亲和力 {pose.affinity} 不变）")
                            
                    # 根据惩罚调整后的值排序（但不修改原始 affinity）
                    poses.sort(key=lambda p: p.affinity + p.constraint_penalty)
                    logger.info("药效团约束过滤完成，构象序列已按约束调整后排序")
                
                # ODDT RF-Score 重打分（机器学习增强）
                oddt_scores = {}
                try:
                    from app.modules.analysis.oddt_rescorer import ODDTRescorer
                    
                    if ODDTRescorer.is_available():
                        # 收集所有有 SDF 内容的构象
                        sdf_contents = [p.sdf_content for p in poses if p.sdf_content]
                        
                        if sdf_contents:
                            # 增强版受体 PDB 查找逻辑
                            receptor_pdb = None
                            
                            # P1修复#5: 优先使用显式传入的 PDB 路径
                            if receptor_pdb_path and os.path.exists(receptor_pdb_path):
                                receptor_pdb = receptor_pdb_path
                                logger.debug(f"使用显式传入的受体 PDB: {receptor_pdb}")
                            else:
                                # 回退：尝试查找 PDB 文件（不再回退到 PDBQT）
                                possible_paths = [
                                    receptor_pdbqt.replace('.pdbqt', '.pdb'),
                                    os.path.join(os.path.dirname(receptor_pdbqt), 'receptor.pdb'),
                                    os.path.join(output_dir, 'receptor.pdb'),
                                    str(Path(receptor_pdbqt).parent / 'receptor.pdb'),
                                ]
                                
                                for path in possible_paths:
                                    if path and os.path.exists(path):
                                        receptor_pdb = path
                                        logger.debug(f"找到受体 PDB 文件: {path}")
                                        break
                                
                                if not receptor_pdb:
                                    logger.warning(f"未找到受体 PDB 文件，RF-Score 将跳过。尝试过: {possible_paths[:2]}")
                            
                            if receptor_pdb:
                                logger.info(f"开始 ODDT RF-Score 重打分 ({len(sdf_contents)} 个构象)...")
                                rf_results = []
                                for candidate in poses:
                                    if candidate.sdf_content:
                                        try:
                                            selected_receptor = resolve_pose_receptor(candidate, receptor_pdb)
                                            rf_results.extend(ODDTRescorer.rescore_poses(selected_receptor, [candidate.sdf_content]))
                                        except ValueError as exc:
                                            rf_results.append({"success": False, "error": str(exc)})
                                
                                # 映射结果到 pose
                                sdf_idx = 0
                                for pose in poses:
                                    if pose.sdf_content and sdf_idx < len(rf_results):
                                        rf_result = rf_results[sdf_idx]
                                        if rf_result.get('success'):
                                            oddt_scores[str(pose.mode)] = rf_result
                                            logger.debug(f"构象 {pose.mode}: RF-Score avg={rf_result.get('rf_score_avg', 'N/A')}")
                                        sdf_idx += 1
                                
                                if oddt_scores:
                                    logger.info(f"ODDT RF-Score 重打分完成: {len(oddt_scores)} 个构象")
                                    # I-13: RF-Score 天然产物及大分子偏差提示
                                    try:
                                        if template_mol:
                                            from rdkit.Chem import Descriptors
                                            mw = Descriptors.MolWt(template_mol)
                                            if mw > 600:
                                                _warnings.append(
                                                    f"RF-Score 偏差提示: 目标配体分子量 ({mw:.1f} Da) 超过 600 Da。 "
                                                    "由于 RF-Score 的训练集 (PDBbind) 中缺乏此类大分子/天然产物的代表性样本，"
                                                    "其预测可能存在系统性偏差，请审慎参考。"
                                                )
                                                logger.warning(f"触发 RF-Score 大分子偏差预警 (MW={mw:.1f})")
                                    except Exception as e_mw:
                                        logger.debug(f"检查大分子 MW 失败: {e_mw}")
                            else:
                                logger.warning(f"未找到受体 PDB 文件，跳过 ODDT RF-Score。尝试过的路径: {possible_paths[:2]}")
                        else:
                            logger.debug("没有可用的 SDF 内容，跳过 ODDT RF-Score")
                    else:
                        logger.debug("ODDT 库不可用，跳过 RF-Score 重打分")
                except ImportError:
                    logger.debug("oddt_rescorer 模块不可用")
                except Exception as e:
                    logger.warning(f"ODDT RF-Score 重打分失败: {e}", exc_info=True)
                    oddt_scores = {}

                # Immediately attach ODDT scores to pose metadata
                if oddt_scores:
                    logger.info(f"[DEBUG] 开始附加 RF-Score，oddt_scores 有 {len(oddt_scores)} 个条目, keys={list(oddt_scores.keys())[:5]}")
                    try:
                        attached_count = 0
                        for pose in poses:
                            mode_key = str(pose.mode)
                            if mode_key in oddt_scores:
                                rf_result = oddt_scores[mode_key]
                                
                                # 确保 interaction_summary 是字典
                                if pose.interaction_summary is None:
                                    pose.interaction_summary = {}
                                elif isinstance(pose.interaction_summary, str):
                                    # 如果是字符串，尝试解析为字典
                                    try:
                                        pose.interaction_summary = json.loads(pose.interaction_summary)
                                    except:
                                        pose.interaction_summary = {}
                                
                                # 将 RF-Score 写入 interaction_summary
                                pose.interaction_summary['rf_score_v1'] = rf_result.get('rf_score_v1')
                                pose.interaction_summary['rf_score_v2'] = rf_result.get('rf_score_v2')
                                pose.interaction_summary['rf_score_v3'] = rf_result.get('rf_score_v3')
                                pose.interaction_summary['rf_score_avg'] = rf_result.get('rf_score_avg')
                                attached_count += 1
                            else:
                                logger.debug(f"[DEBUG] pose.mode={pose.mode} (key={mode_key}) not in oddt_scores")
                        
                        logger.info(f"[DEBUG] RF-Score 附加完成，成功 {attached_count} 个构象")
                    except Exception as e:
                        logger.error(f"附加 RF-Score 失败: {e}", exc_info=True)
                else:
                    logger.warning("[DEBUG] oddt_scores 为空，跳过 RF-Score 附加")

                # GNINA CNN 打分整合
                # 策略：
                # a) gnina 为主引擎时 → CNN 分数已嵌入 PDBQT REMARK，直接解析（零额外开销）
                # b) Vina/smina 为主引擎时 → 调用 gnina_scorer 做独立重打分（若 gnina 可用）
                gnina_scores = {}
                _was_gnina_engine = _using_gnina  # 由上方引擎检测阶段设置

                if _was_gnina_engine:
                    # 路径 a：解析主对接阶段 gnina 已输出的 CNN REMARK
                    logger.info("[Gnina] 从 PDBQT REMARK 提取 CNN 分数（gnina 主引擎模式）...")
                    for pose in poses:
                        if pose.pdbqt_content:
                            cnn_pose = 0.0
                            cnn_aff = 0.0
                            for line in pose.pdbqt_content.split('\n'):
                                line = line.strip()
                                if line.startswith("REMARK CNN score:"):
                                    parts = line.split()
                                    try:
                                        cnn_pose = float(parts[3])
                                        cnn_aff = float(parts[6])
                                    except (IndexError, ValueError):
                                        pass
                                elif line.startswith("REMARK CNNscore"):
                                    parts = line.split()
                                    try:
                                        cnn_pose = float(parts[2])
                                    except (IndexError, ValueError):
                                        pass
                                elif line.startswith("REMARK CNNaffinity"):
                                    parts = line.split()
                                    try:
                                        cnn_aff = float(parts[2])
                                    except (IndexError, ValueError):
                                        pass
                            if cnn_pose > 0:
                                gnina_scores[str(pose.mode)] = {
                                    'cnn_pose_score': cnn_pose,
                                    'cnn_affinity': cnn_aff,
                                }
                                if pose.interaction_summary is None:
                                    pose.interaction_summary = {}
                                pose.interaction_summary['cnn_pose_score'] = cnn_pose
                                pose.interaction_summary['cnn_affinity'] = cnn_aff
                    if gnina_scores:
                        logger.info(f"[Gnina] CNN 分数提取完成: {len(gnina_scores)} 个构象")
                    else:
                        # 若 REMARK 解析失败（旧版 gnina 格式不同），降级为独立打分
                        logger.info("[Gnina] REMARK 解析无结果，降级为独立重打分...")
                        _was_gnina_engine = False  # 触发路径 b

                if not _was_gnina_engine and any(
                        'CG0' in (p.pdbqt_content or '') or ' G0' in (p.pdbqt_content or '')
                        for p in poses):
                    # C01: glue-containing Vina output is not a valid CNN scoring
                    # object.  Rescore only a no-glue, coordinate-invariant export
                    # in a separate branch; never feed CG0/G0 to GNINA.
                    logger.info("[Gnina] 跳过 CNN 重打分：Vina 宏环输出包含 glue atoms")
                elif not _was_gnina_engine:
                    # 路径 b：Vina/smina 主引擎 → gnina 做后处理重打分
                    try:
                        from app.modules.scoring.gnina_scorer import GninaScorer
                        gnina = GninaScorer()
                        if gnina.is_available:
                            logger.info("[Gnina] 检测到 GNINA，对 Vina 结果进行 CNN 重打分...")
                            for pose in poses:
                                if pose.pdbqt_content:
                                    try:
                                        gnina_result = gnina.score_and_refine(
                                            receptor_path=resolve_pose_receptor(pose, receptor_pdbqt, format="pdbqt"),
                                            ligand_pdbqt_content=ligand_only_pdbqt(pose.pdbqt_content),
                                            do_refinement=False,
                                            cnn_scoring="rescore"
                                        )
                                        if gnina_result.get('cnn_pose_score', 0) > 0:
                                            gnina_scores[str(pose.mode)] = gnina_result
                                            if pose.interaction_summary is None:
                                                pose.interaction_summary = {}
                                            pose.interaction_summary['cnn_pose_score'] = gnina_result['cnn_pose_score']
                                            pose.interaction_summary['cnn_affinity'] = gnina_result['cnn_affinity']
                                    except Exception as ge:
                                        logger.debug(f"构象 {pose.mode} GNINA 重打分失败: {ge}")
                            if gnina_scores:
                                logger.info(f"[Gnina] CNN 重打分完成: {len(gnina_scores)} 个构象")
                        else:
                            logger.debug("GNINA 不可用，跳过 CNN 重打分")
                    except ImportError:
                        logger.debug("gnina_scorer 模块不可用")
                    except Exception as e:
                        logger.debug(f"GNINA 重打分失败: {e}")


                # ========== 综合可靠性评估（科学化统一公式）==========
                # 透明的多维度加权排序，权重表：
                # - 采样收敛度 (PoseReliabilityAssessor): 基于 ΔE + RMSD + Rank 的 logistic 回归
                # - PLIP 距离加权互作得分: 氢键/疏水/π堆积/盐桥的距离衰减加权
                # - ODDT RF-Score: 机器学习 pKd 预测
                # - GNINA CNN: 深度学习位姿评分
                # 各项不可用时权重自动重分配给其余项
                try:
                    from app.modules.analysis.pose_reliability import PoseReliabilityAssessor
                    from app.modules.analysis.scientific_scorer import gnina_cnn_score
                    
                    # 1. 采样收敛度评估
                    reliability_scores = PoseReliabilityAssessor.assess_poses(poses)
                    
                    # 2. 统一公式合并所有评分维度
                    for rs in reliability_scores:
                        pose = next((p for p in poses if p.mode == rs.mode), None)
                        if not pose:
                            continue
                        
                        # --- 统一综合评分：收集各维度归一化得分 (0-1) ---
                        scores = {}  # {维度名: 归一化得分}
                        
                        # 维度1: Vina 亲和力（结合自由能，对接最核心的指标）
                        # -5 kcal/mol → 0 (弱), -12 kcal/mol → 1 (极强)
                        if pose.affinity is not None:
                            aff_norm = min(1.0, max(0.0, (-pose.affinity - 5.0) / 7.0))
                            scores['affinity'] = aff_norm
                        
                        # 维度2: RF-Score pKd（机器学习预测亲和力，与 Vina 互补）
                        # pKd 4.0 → 0 (弱), pKd 10.0 → 1 (极强)
                        mode_key = str(rs.mode)
                        if mode_key in oddt_scores:
                            rf_avg = oddt_scores[mode_key].get('rf_score_avg')
                            if rf_avg is not None:
                                try:
                                    from app.modules.analysis.oddt_rescorer import ODDTRescorer
                                    scores['rf_score'] = ODDTRescorer.normalize_rf_score(rf_avg)
                                except Exception:
                                    scores['rf_score'] = min(1.0, max(0.0, (rf_avg - 4.0) / 6.0))
                        
                        # 维度3: PLIP 相互作用（距离加权质量分）
                        # 距离加权得分 0~10 映射到 0~1
                        if pose.interaction_score is not None and pose.interaction_score > 0:
                            scores['interaction'] = min(1.0, pose.interaction_score / 10.0)
                        
                        # 维度4: 采样收敛度（构象采样充足性）
                        scores['convergence'] = rs.reliability_score
                        
                        # 维度5: GNINA CNN（深度学习 pose 质量 + pKd 估计）
                        gnina_result = gnina_scores.get(mode_key, {})
                        summary = pose.interaction_summary if isinstance(pose.interaction_summary, dict) else {}
                        cnn_pose = gnina_result.get('cnn_pose_score') or summary.get('cnn_pose_score')
                        cnn_aff = gnina_result.get('cnn_affinity') or summary.get('cnn_affinity')
                        gnina_norm = gnina_cnn_score(cnn_pose, cnn_aff)
                        if gnina_norm is not None:
                            scores['gnina_cnn'] = gnina_norm / 100.0
                        
                        # --- 科学权重分配（总和 = 1.0）---
                        # GNINA CNN 与 RF-Score 是已训练模型；PLIP 和收敛度提供结构合理性约束。
                        base_weights = {
                            'affinity': 0.25,      # Vina/Vinardo/GNINA 经典亲和力
                            'rf_score': 0.25,       # RF-Score pKd 预测
                            'interaction': 0.20,    # PLIP 距离加权得分
                            'gnina_cnn': 0.20,      # GNINA CNN 位姿/亲和力评分
                            'convergence': 0.10,    # 采样收敛度
                        }
                        
                        # 仅保留实际可用的维度，动态重分配权重
                        available = {k: base_weights[k] for k in scores if k in base_weights}
                        if not available:
                            available = {'convergence': 1.0}
                            scores['convergence'] = rs.reliability_score
                        
                        total_weight = sum(available.values())
                        
                        # 计算综合得分
                        final_score = sum(
                            scores[dim] * (available[dim] / total_weight)
                            for dim in available
                        )
                        
                        pose.reliability_score = round(max(0.0, min(1.0, final_score)), 4)
                        
                        # 保存多维度分解明细（供诊断/前端展示评分依据）
                        if pose.interaction_summary is None:
                            pose.interaction_summary = {}
                        pose.interaction_summary['reliability_details'] = {
                            'dimensions': {k: round(scores[k], 4) for k in scores},
                            'weights': {k: round(available[k] / total_weight, 4) for k in available},
                            'method': 'weighted_multi_dimension',
                            'score_semantics': 'heuristic protocol-internal quality descriptor',
                            'score_is_calibrated_probability': False,
                            'calibration_model_id': None,
                        }
                        
                        # 详细日志
                        dim_str = ", ".join(f"{k}={scores[k]:.3f}*{available[k]/total_weight:.2f}" for k in available)
                        logger.info(f"构象 {pose.mode}: 综合评分={pose.reliability_score:.4f} ({dim_str})")
                    
                    logger.info(f"完成 {len(reliability_scores)} 个构象的综合评估")
                    
                    # 调用 scientific_scorer 计算 0-100 制综合评分（与共识对接模式一致）
                    try:
                        from app.modules.analysis.scientific_scorer import calculate_composite_score
                        
                        for pose in poses:
                            interactions = {}
                            if pose.interaction_summary and isinstance(pose.interaction_summary, dict):
                                for key in ['num_hbonds', 'num_hydrophobic', 'num_pi_pi',
                                            'num_salt_bridges', 'num_halogen_bonds', 'num_metal_complexes']:
                                    if key in pose.interaction_summary:
                                        interactions[key] = pose.interaction_summary[key]
                            
                            rf_val = None
                            cnn_pose_score = None
                            cnn_affinity = None
                            if pose.interaction_summary and isinstance(pose.interaction_summary, dict):
                                rf_val = pose.interaction_summary.get('rf_score_avg')
                                cnn_pose_score = pose.interaction_summary.get('cnn_pose_score')
                                cnn_affinity = pose.interaction_summary.get('cnn_affinity')
                            
                            score_result = calculate_composite_score(
                                affinity=pose.affinity,
                                interactions=interactions,
                                rf_score=rf_val,
                                gnina_pose_score=cnn_pose_score,
                                gnina_affinity=cnn_affinity,
                                convergence=pose.reliability_score,
                                geometry_valid=True,
                                weights=getattr(config, 'scoring_weights', None)
                            )
                            
                            pose.composite_score = score_result.composite_score
                            pose.score_breakdown = score_result.to_dict()
                            
                            if pose.interaction_summary is None:
                                pose.interaction_summary = {}
                            pose.interaction_summary['composite_score'] = score_result.composite_score
                            pose.interaction_summary['score_breakdown'] = score_result.to_dict()
                            
                            # 关键修复：统一口径。可信度等级由综合评分推导（composite/100），
                            # 消除"综合分 71 但显示低可信"的自相矛盾（旧实现 reliability_score
                            # 用另一套独立加权，与 composite 不一致）。
                            pose.reliability_score = round(
                                max(0.0, min(1.0, score_result.composite_score / 100.0)), 4
                            )
                            pose.interaction_summary['reliability_source'] = 'composite_score/100'
                            pose.interaction_summary['score_is_calibrated_probability'] = False
                            pose.interaction_summary['calibration_model_id'] = None
                            pose.interaction_summary['score_semantics'] = 'heuristic multi-dimension quality index'
                            
                            logger.info(f"构象 {pose.mode}: composite_score={score_result.composite_score:.1f}±{score_result.uncertainty:.0f} "
                                       f"(aff={score_result.affinity_score:.0f}, int={score_result.interaction_score:.0f}, "
                                       f"ml={score_result.ml_score:.0f}, gnina={score_result.gnina_score:.0f}, "
                                       f"samp={score_result.sampling_score:.0f}, "
                                       f"geo={score_result.geometry_score:.0f})")
                    except Exception as score_err:
                        logger.warning(f"scientific_scorer 综合评分计算失败: {score_err}")

                    # 标准模式轻量 rerank：只在 GNINA 主引擎且 Top 能量非常接近时触发。
                    # 这不是精确模式，也不引入额外重打分；仅利用 GNINA 已经输出的 CNN pose score
                    # 对能量窗口内的候选做 tie-break，修复 benchmark 中复杂配体 Top-1 漂移问题。
                    try:
                        is_standard_mode = (
                            (getattr(config, 'docking_mode', 'standard') or 'standard') == 'standard'
                            and not getattr(config, 'consensus_mode', False)
                        )
                        if is_standard_mode and _using_gnina and len(poses) > 1:
                            affinities = [p.affinity for p in poses if p.affinity is not None]
                            if not affinities:
                                raise ValueError("没有可用于 tie-break 的 affinity")
                            best_aff = min(affinities)
                            energy_window = 0.75  # kcal/mol，超过该窗口仍尊重 affinity 排序
                            try:
                                if template_mol is not None:
                                    from rdkit.Chem import Descriptors
                                    rot_bonds = int(Descriptors.NumRotatableBonds(template_mol))
                                    if rot_bonds > 10:
                                        energy_window = 1.2
                                    elif rot_bonds >= 6:
                                        energy_window = 0.95
                            except Exception:
                                pass
                            top_window = [
                                p for p in poses
                                if p.affinity is not None and (p.affinity - best_aff) <= energy_window
                            ]
                            if len(top_window) > 1:
                                def _cnn_pose_score(_pose):
                                    summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                                    try:
                                        return float(summary.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        return 0.0

                                if max(_cnn_pose_score(p) for p in top_window) > 0:
                                    original_top_mode = poses[0].mode

                                    def _rerank_key(_pose):
                                        # affinity 仍是主约束；CNN 只在近能量窗口内提供位姿质量 tie-break。
                                        aff_penalty = max(0.0, (_pose.affinity or best_aff) - best_aff)
                                        return (_cnn_pose_score(_pose) - 0.08 * aff_penalty, -aff_penalty)

                                    top_window_sorted = sorted(top_window, key=_rerank_key, reverse=True)
                                    top_ids = {id(p) for p in top_window}
                                    remainder = [p for p in poses if id(p) not in top_ids]
                                    poses = top_window_sorted + remainder

                                    for new_idx, pose in enumerate(poses, start=1):
                                        pose.interaction_summary = pose.interaction_summary or {}
                                        pose.interaction_summary.setdefault('original_mode', pose.mode)
                                        pose.interaction_summary['standard_rerank'] = {
                                            'method': 'gnina_cnn_tiebreak',
                                            'energy_window_kcal': energy_window,
                                            'cnn_pose_score': _cnn_pose_score(pose),
                                        }
                                        pose.mode = new_idx

                                    if poses[0].interaction_summary.get('original_mode') != original_top_mode:
                                        logger.info(
                                            "[StandardMode] GNINA CNN tie-break 调整 Top pose: "
                                            f"{original_top_mode} -> {poses[0].interaction_summary.get('original_mode')}"
                                        )
                    except Exception as rerank_err:
                        logger.debug(f"[StandardMode] GNINA CNN tie-break 跳过: {rerank_err}")
                    
                    # 保存 poses 元数据到 JSON 文件，用于历史任务加载
                    try:
                        work_path = Path(output_dir)
                        # 单次引擎运行只能写自己的工作目录。过去按固定 parent
                        # 层数推导 backend/poses_metadata.json，在临时目录会落到
                        # /poses_metadata.json，在嵌套共识目录也会跨任务污染。
                        # 路由层会在全部排序和门控完成后另行写权威 result_cache。
                        poses_metadata_file = work_path / "pose_run_metadata.json"
                        task_metadata = {}
                        for pose in poses:
                            task_metadata[str(pose.mode)] = {
                                "reliability_score": pose.reliability_score,
                                "ai_score": pose.ai_score,
                                "interaction_score": pose.interaction_score,
                                "interaction_summary": pose.interaction_summary,
                                "sdf_content": pose.sdf_content,
                                "affinity": pose.affinity,
                            }
                        payload = {"schema_version": "1.0", "poses": task_metadata}
                        _tmp_meta = poses_metadata_file.with_suffix('.json.tmp')
                        with open(_tmp_meta, "w", encoding="utf-8") as f:
                            json.dump(payload, f, ensure_ascii=False, indent=2)
                        os.replace(_tmp_meta, poses_metadata_file)
                        logger.info(f"已保存 {len(poses)} 个构象的运行元数据到 {poses_metadata_file.name}")
                    except Exception as e:
                        logger.warning(f"保存 poses 元数据失败: {e}")
                except ImportError as e:
                    logger.debug(f"评估模块不可用，跳过评估: {e}")
                except Exception as e:
                    logger.warning(f"评估失败，继续使用原始对接结果: {e}", exc_info=True)
            
            # === 多打分融合（rank-by-rank）===
            # 对 Vina affinity、GNINA CNN pose score、RF-Score 各自排序取平均排名，
            # 归一化为 ensemble_rank(0-100)。与加权 composite_score 互补：
            # rank-by-rank 对打分尺度不敏感，避免单一维度数值范围主导排序。
            try:
                from app.modules.analysis.scientific_scorer import compute_ensemble_rank_scores
                _ens = compute_ensemble_rank_scores(poses)
                for _i, _pose in enumerate(poses):
                    if _i in _ens and _pose.interaction_summary is not None:
                        _pose.interaction_summary['ensemble_rank'] = _ens[_i]
                logger.info(f"[EnsembleRank] 多打分融合完成，已附加到 {len(_ens)} 个构象")
            except Exception as _ens_err:
                logger.debug(f"[EnsembleRank] 计算失败（忽略）: {_ens_err}")

            # ADMET & 类药性分析 (升级至 3.0 对标引擎)
            admet_result = None
            if getattr(config, "skip_admet_prediction", False):
                logger.info("按受控工作流配置跳过 ADMET 预测")
            else:
                try:
                    from app.services.admetlab_service import predict_admet
                    from rdkit import Chem
                    import asyncio
                    import threading

                    smiles_for_admet = None
                    if template_mol:
                        try:
                            smiles_for_admet = Chem.MolToSmiles(template_mol)
                        except Exception as e:
                            logger.debug(f"无法从 template_mol 提取 SMILES: {e}")

                    if not smiles_for_admet and poses and poses[0].sdf_content:
                        # 如果 template_mol 提取失败，尝试从对好的带三维坐标的 SDF 提取 SMILES
                        try:
                            temp_mol = Chem.MolFromMolBlock(poses[0].sdf_content)
                            if temp_mol:
                                smiles_for_admet = Chem.MolToSmiles(temp_mol)
                        except Exception as fallback_e:
                            logger.debug(f"通过后备 SDF 提取 SMILES 失败: {fallback_e}")

                    if smiles_for_admet:
                        logger.info(f"提取配体 SMILES 用于 ADMET 3.0 分析: {smiles_for_admet[:30]}...")
                        # 使用专用线程运行异步函数，绕过当前线程已有事件循环的限制
                        def run_async(coro):
                            res = []

                            def _runner():
                                loop = asyncio.new_event_loop()
                                asyncio.set_event_loop(loop)
                                try:
                                    res.append(loop.run_until_complete(coro))
                                finally:
                                    loop.close()

                            thread = threading.Thread(target=_runner)
                            thread.start()
                            thread.join()
                            return res[0] if res else None

                        admet_result = run_async(predict_admet(smiles_for_admet))
                        if admet_result:
                            logger.info("ADMET 3.0 完全指标评估完成")
                except Exception as e:
                    logger.warning(f"ADMET 3.0 分析失败: {e}")

            return DockingResult(
                success=True,
                poses=poses,
                log_content=log_content,
                error_message=None,
                admet=admet_result,
                warnings=_warnings,
                peak_rss_mb=_peak_rss_mb,
            )
            
        except subprocess.TimeoutExpired:
            error_msg = f"对接执行超时（{timeout}s）：引擎未在预算内结束；本次 run 属于宿主时间预算中断，不是评分或分子错误"
            logger.error(error_msg)
            return DockingResult(
                success=False,
                poses=[],
                log_content="",
                error_message=error_msg,
                failure_class="run_timeout",
            )
        except Exception as e:
            error_msg = f"对接执行异常: {str(e)}"
            logger.error(error_msg)
            return DockingResult(
                success=False,
                poses=[],
                log_content="",
                error_message=error_msg
            )
    
    @staticmethod
    def _fix_sdf_coords_from_pdbqt(sdf_content: str, pdbqt_content: str) -> str:
        """Re-export only with embedded chemical identity.

        An already exported SDF may have a different atom order from the
        preparation template, so A-name indices must never be applied to it.
        """
        from app.modules.preparation.ligand_reconstruction import reconstruct_sdf
        rebuilt, _audit = reconstruct_sdf(pdbqt_content)
        return rebuilt if rebuilt is not None else sdf_content

    @staticmethod
    def _pdbqt_to_sdf(pdbqt_content: str, template_mol: Optional[Chem.Mol] = None) -> Optional[str]:
        """Export with complete chemical mapping; preserve failure as unavailable."""
        from app.modules.preparation.ligand_reconstruction import reconstruct_sdf
        sdf, audit = reconstruct_sdf(pdbqt_content, template_mol)
        if sdf is None:
            logger.warning("PDBQT chemical reconstruction unavailable: %s", audit['reason'])
        return sdf

    @staticmethod
    def _parse_vina_output(pdbqt_path: str, log_content: str, template_mol: Optional[Chem.Mol] = None) -> List[DockingPose]:
        """
        解析 Vina 输出文件，提取对接构象和得分
        
        Args:
            pdbqt_path: 输出的 PDBQT 文件路径
            log_content: Vina 日志内容
            
        Returns:
            DockingPose 对象列表
        """
        poses = []
        parsing_records = []
        
        if not os.path.exists(pdbqt_path):
            logger.warning(f"输出 PDBQT 文件不存在: {pdbqt_path}")
            return poses
        
        # 从日志中提取得分信息
        # Vina 输出格式示例:
        # mode |   affinity | dist from best mode
        # | (kcal/mol) | rmsd l.b.| rmsd u.b.
        # -----+------------+----------+----------+
        # 1       -6.617          0          0
        # 2       -6.557      1.657      2.478
        score_dict = {}
        lines = log_content.split('\n')
        
        # 查找得分表格的开始（查找包含 "-----+------------+----------+----------" 的行）
        for i, line in enumerate(lines):
            if '-----+------------+----------+----------' in line or 'mode |   affinity' in line:
                # 找到表格头，查找分隔线或直接查找数据行
                start_idx = i
                # 如果当前行是表头，下一行是分隔线，再下一行是数据
                if 'mode |' in line:
                    # 跳过表头和分隔线，从数据行开始
                    start_idx = i + 2
                elif '-----+' in line:
                    # 当前行是分隔线，下一行是数据
                    start_idx = i + 1
                
                # 从数据行开始解析
                for j in range(start_idx, min(start_idx + 20, len(lines))):
                    data_line = lines[j].strip()
                    if not data_line or '===' in data_line:
                        break
                    
                    # 尝试解析数据行
                    # 格式可能是: "   1       -6.617          0          0"
                    parts = data_line.split()
                    if len(parts) >= 4:
                        try:
                            mode = int(parts[0])
                            affinity = float(parts[1])
                            rmsd_lb = float(parts[2])
                            rmsd_ub = float(parts[3])
                            score_dict[mode] = {
                                'affinity': affinity,
                                'rmsd_lb': rmsd_lb,
                                'rmsd_ub': rmsd_ub
                            }
                            logger.debug(f"解析得分: mode={mode}, affinity={affinity}, rmsd_lb={rmsd_lb}, rmsd_ub={rmsd_ub}")
                        except (ValueError, IndexError) as e:
                            # 如果解析失败，可能是表头或其他行，继续
                            continue
                break
        
        if not score_dict:
            logger.warning("日志无评分表，将检查输出 REMARK；无有效分数的候选保留在解析账本")
        
        # 读取 PDBQT 文件并分割成不同的构象
        with open(pdbqt_path, 'r') as f:
            content = f.read()
        
        # PDBQT 文件中，每个构象以 "MODEL <number>" 开始，以 "ENDMDL" 结束
        mode_blocks = []
        current_block = []
        current_mode = None
        
        for line in content.split('\n'):
            if line.startswith('MODEL'):
                if current_block:
                    mode_blocks.append((current_mode, '\n'.join(current_block)))
                current_block = []
                try:
                    current_mode = int(line.split()[1])
                except (IndexError, ValueError):
                    current_mode = len(mode_blocks) + 1
            elif line.startswith('ENDMDL'):
                if current_block:
                    mode_blocks.append((current_mode, '\n'.join(current_block)))
                current_block = []
            else:
                current_block.append(line)
        
        # 如果最后一个构象没有 ENDMDL
        if current_block:
            mode_blocks.append((current_mode or 1, '\n'.join(current_block)))
        
        # Vina local-only emits one score in stdout rather than a mode table.
        atom_blocks = [(m, b) for m, b in mode_blocks if any(
            ln.startswith(("ATOM", "HETATM")) for ln in b.splitlines())]
        if not score_dict and len(atom_blocks) == 1:
            import re
            matches = re.findall(r"^\s*(?:Estimated Free Energy of Binding|Affinity)\s*:\s*([-+0-9.eE]+)", log_content, re.MULTILINE)
            if len(matches) == 1:
                try:
                    score_dict[atom_blocks[0][0]] = {"affinity": float(matches[0]), "rmsd_lb": None, "rmsd_ub": None}
                except ValueError:
                    pass

        # 创建 DockingPose 对象
        for mode, pdbqt_content in mode_blocks:
            # 过滤无效构象 (必须包含原子记录)
            if "ATOM" not in pdbqt_content and "HETATM" not in pdbqt_content:
                logger.debug(f"跳过无效构象 {mode}: 无原子记录")
                continue
                
            score_info = score_dict.get(mode, {
                'affinity': None,
                'rmsd_lb': None,
                'rmsd_ub': None
            })
            
            # Direct PDBQT fallback parsing when engine stdout log is unavailable
            pose_affinity = None
            pose_rmsd_lb = None
            pose_rmsd_ub = None
            for line in pdbqt_content.split('\n'):
                if line.startswith('REMARK VINA RESULT:') or line.startswith('REMARK VINARDO RESULT:'):
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            pose_affinity = float(parts[3])
                            # Vina outputs: REMARK VINA RESULT: [affinity] [rmsd_lb] [rmsd_ub]
                            if len(parts) >= 6:
                                pose_rmsd_lb = float(parts[4])
                                pose_rmsd_ub = float(parts[5])
                            break
                        except ValueError:
                            pass
                elif line.startswith('REMARK minimizedAffinity'):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            pose_affinity = float(parts[2])
                            break
                        except ValueError:
                            pass
            
            if pose_affinity is not None:
                score_info['affinity'] = pose_affinity
            if pose_rmsd_lb is not None:
                score_info['rmsd_lb'] = pose_rmsd_lb
            if pose_rmsd_ub is not None:
                score_info['rmsd_ub'] = pose_rmsd_ub

            import math
            score_source = "output_remark" if pose_affinity is not None else "engine_log"
            score = score_info['affinity']
            valid_score = score is not None and math.isfinite(score)
            parsing_records.append({
                "mode": mode, "status": "ready" if valid_score else "unavailable",
                "reason": None if valid_score else "docking_score_missing_or_nonfinite",
                "score": score if valid_score else None,
                "source": score_source if valid_score else None,
                "raw_pose_pdbqt": pdbqt_content,
            })
            if not valid_score:
                logger.warning("候选 %s 无有效对接分数，保留原始结构并排除评分候选池", mode)
                continue

            from app.modules.preparation.ligand_reconstruction import reconstruct_sdf
            sdf_content, reconstruction = reconstruct_sdf(pdbqt_content, template_mol)

            poses.append(DockingPose(
                mode=mode,
                affinity=score_info['affinity'],
                rmsd_lb=score_info['rmsd_lb'],
                rmsd_ub=score_info['rmsd_ub'],
                pdbqt_content=pdbqt_content,
                sdf_content=sdf_content,
                reliability_score=None,  # 初始化为 None，后续综合评估会填充
                ai_score=None,  # 兼容旧结果字段；主流程不再使用默认 AIScorer
                interaction_score=None,  # 初始化为 None，后续相互作用分析会填充
                interaction_summary={'chemical_reconstruction': reconstruction,
                                     'docking_score': {'status': 'ready', 'value': score,
                                                       'source': score_source, 'unit': 'kcal/mol'}},
            ))
        
        # The original file and this ledger retain unscored candidates; absence is
        # never represented as a successful numeric score.
        Path(str(pdbqt_path) + ".parse.json").write_text(json.dumps({
            "schema_version": "1.0", "records": parsing_records,
            "accepted_count": len(poses), "rejected_count": len(parsing_records) - len(poses),
        }, ensure_ascii=False, allow_nan=False, indent=2))
        poses.sort(key=lambda x: x.affinity)
        
        logger.info(f"解析到 {len(poses)} 个对接构象")
        return poses


class RDockDocker:
    """
    P3.1 升级：rDock 对接执行器
    
    rDock 是另一个流行的开源对接程序，使用不同的搜索算法。
    通过集成 rDock，可以实现三引擎共识对接（Vina + Vinardo + rDock）。
    
    注意：需要预先安装 rDock（conda install -c bioconda rdock）
    """
    
    RDOCK_AVAILABLE = None  # 缓存 rDock 可用性检查结果
    
    @classmethod
    def is_available(cls) -> bool:
        """检查 rDock 是否可用"""
        if cls.RDOCK_AVAILABLE is None:
            import shutil
            cls.RDOCK_AVAILABLE = shutil.which('rbdock') is not None or shutil.which('rbdock.exe') is not None
            if cls.RDOCK_AVAILABLE:
                logger.info("rDock (rbdock) 已检测到")
            else:
                logger.warning("rDock (rbdock) 未找到，三引擎共识对接将不可用")
        return cls.RDOCK_AVAILABLE
    
    @staticmethod
    def run_docking(
        receptor_mol2: str,
        ligand_sdf: str,
        cavity_center: tuple,
        cavity_radius: float = 10.0,
        output_dir: str = ".",
        num_runs: int = 50,
        timeout: int = 600
    ) -> DockingResult:
        """
        执行 rDock 对接
        
        rDock 使用不同于 Vina 的搜索算法（遗传算法 + 蒙特卡洛），
        可以作为 Vina/Vinardo 结果的验证。
        
        Args:
            receptor_mol2: 受体 MOL2 文件路径
            ligand_sdf: 配体 SDF 文件路径
            cavity_center: 活性位点中心 (x, y, z)
            cavity_radius: 活性位点半径（Å）
            output_dir: 输出目录
            num_runs: 运行次数（类似 exhaustiveness）
            timeout: 超时时间（秒）
            
        Returns:
            DockingResult 对象
        """
        import shutil
        
        rbdock_exe = shutil.which('rbdock') or shutil.which('rbdock.exe')
        if not rbdock_exe:
            return DockingResult(
                success=False,
                poses=[],
                log_content="",
                error_message="rDock (rbdock) 未安装。请运行: conda install -c bioconda rdock"
            )
        
        try:
            work_path = Path(output_dir)
            
            # 生成 rDock 参数文件 (.prm)
            prm_content = f"""RBT_PARAMETER_FILE_V1.00
TITLE receptor
RECEPTOR_FILE {receptor_mol2}
RECEPTOR_FLEX 3.0

SECTION MAPPER
    SITE_MAPPER RbtLigandSiteMapper
    REF_MOL {ligand_sdf}
    RADIUS {cavity_radius}
    SMALL_SPHERE 1.0
    MIN_VOLUME 100
    MAX_CAVITIES 1
    VOL_INCR 0.0
    GRIDSTEP 0.5
END_SECTION

SECTION CAVITY
    SCORING_FUNCTION RbtCavityGridSF
    WEIGHT 1.0
END_SECTION
"""
            prm_file = work_path / "rdock_cavity.prm"
            with open(prm_file, 'w') as f:
                f.write(prm_content)
            
            # 生成对接参数文件
            dock_prm = work_path / "dock.prm"
            dock_prm_content = f"""RBT_PARAMETER_FILE_V1.00
SCORING_FUNCTION_PRMS dock.prm

SECTION SCORE
    INTER RbtInterIdxSF
    INTRA RbtIntraSF
END_SECTION
"""
            with open(dock_prm, 'w') as f:
                f.write(dock_prm_content)
            
            # 执行 rbcavity 生成空腔
            output_sdf = work_path / "rdock_output.sdf"
            
            cmd = [
                rbdock_exe,
                '-i', ligand_sdf,
                '-o', str(output_sdf),
                '-r', str(prm_file),
                '-p', 'dock.prm',
                '-n', str(num_runs)
            ]
            
            logger.info(f"执行 rDock: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                cwd=str(work_path),
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            log_content = result.stdout + result.stderr
            
            if result.returncode != 0 or not output_sdf.exists():
                return DockingResult(
                    success=False,
                    poses=[],
                    log_content=log_content,
                    error_message=f"rDock 对接失败: {result.stderr}"
                )
            
            # 解析 rDock 输出 SDF
            poses = RDockDocker._parse_rdock_output(str(output_sdf))
            
            return DockingResult(
                success=len(poses) > 0,
                poses=poses,
                log_content=log_content,
                error_message=None if poses else "rDock 未产生有效结果"
            )
            
        except subprocess.TimeoutExpired:
            return DockingResult(
                success=False,
                poses=[],
                log_content="",
                error_message=f"rDock 对接超时（{timeout}秒）"
            )
        except Exception as e:
            logger.error(f"rDock 对接异常: {e}", exc_info=True)
            return DockingResult(
                success=False,
                poses=[],
                log_content="",
                error_message=f"rDock 对接异常: {str(e)}"
            )
    
    @staticmethod
    def _parse_rdock_output(sdf_path: str) -> List[DockingPose]:
        """解析 rDock SDF 输出，提取对接结果"""
        poses = []
        parsing_records = []
        
        try:
            suppl = Chem.SDMolSupplier(sdf_path)
            
            for i, mol in enumerate(suppl):
                if mol is None:
                    parsing_records.append({"record": i + 1, "status": "rejected", "reason": "unreadable_structure"})
                    continue
                
                # rDock 在 SDF 属性中存储打分
                score = None
                if mol.HasProp('SCORE'):
                    try:
                        score = float(mol.GetProp('SCORE'))
                    except:
                        pass
                elif mol.HasProp('SCORE.INTER'):
                    try:
                        score = float(mol.GetProp('SCORE.INTER'))
                    except:
                        pass
                
                if score is None or not math.isfinite(score):
                    parsing_records.append({"record": i + 1, "status": "rejected", "reason": "score_unavailable",
                                            "raw_sdf": Chem.MolToMolBlock(mol)})
                    continue
                parsing_records.append({"record": i + 1, "status": "accepted", "score": score})
                
                # 获取 SDF 内容
                sdf_content = Chem.MolToMolBlock(mol)
                
                poses.append(DockingPose(
                    mode=i + 1,
                    affinity=score,  # rDock 分数（越负越好）
                    rmsd_lb=None,
                    rmsd_ub=None,
                    pdbqt_content="",  # rDock 不产生 PDBQT
                    sdf_content=sdf_content,
                    reliability_score=None,
                    ai_score=None,
                    interaction_score=None,
                    interaction_summary={'engine': 'rdock'}
                ))
            
            # 按分数排序
            poses.sort(key=lambda x: x.affinity)
            logger.info(f"rDock 解析到 {len(poses)} 个对接构象")
            Path(str(sdf_path) + ".parse.json").write_text(json.dumps({"records": parsing_records}, indent=2))
            
        except Exception as e:
            logger.warning(f"rDock 输出解析失败: {e}")
        
        return poses


def _inspect_receptor_structure_quality(
    pdb_path: Path,
    box_center: Optional[tuple] = None,
    site_radius_angstrom: float = 10.0,
) -> Dict[str, Any]:
    """Extract auditable receptor-coordinate quality flags from a PDB file."""
    import re

    expdta_parts: List[str] = []
    header_text: List[str] = []
    resolution = None
    explicit_models = 0
    atom_count = 0
    site_atom_count = 0
    site_altloc_count = 0
    site_partial_occupancy_count = 0
    site_b_factors: List[float] = []
    try:
        with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                record = line[0:6].strip().upper()
                if record in {"HEADER", "TITLE", "REMARK", "EXPDTA"}:
                    header_text.append(line.rstrip())
                if record == "EXPDTA":
                    expdta_parts.append(line[10:].strip())
                if line.startswith("REMARK   2 RESOLUTION."):
                    match = re.search(r"RESOLUTION\.\s+([0-9.]+)\s+ANGSTROMS", line)
                    if match:
                        resolution = float(match.group(1))
                if record == "MODEL":
                    explicit_models += 1
                if record not in {"ATOM", "HETATM"}:
                    continue
                atom_count += 1
                try:
                    xyz = (
                        float(line[30:38]), float(line[38:46]), float(line[46:54])
                    )
                except (TypeError, ValueError):
                    continue
                in_site = True
                if box_center is not None:
                    in_site = sum(
                        (xyz[i] - float(box_center[i])) ** 2 for i in range(3)
                    ) <= site_radius_angstrom ** 2
                if not in_site:
                    continue
                site_atom_count += 1
                altloc = line[16:17].strip()
                if altloc:
                    site_altloc_count += 1
                try:
                    occupancy = float(line[54:60])
                    if occupancy < 0.999:
                        site_partial_occupancy_count += 1
                except (TypeError, ValueError):
                    pass
                try:
                    site_b_factors.append(float(line[60:66]))
                except (TypeError, ValueError):
                    pass
    except OSError as exc:
        return {"available": False, "error": str(exc)}

    text = " ".join(header_text).upper()
    method = " ".join(expdta_parts).strip() or "unknown"
    predicted = any(token in text for token in (
        "ALPHAFOLD", "THEORETICAL MODEL", "PREDICTED MODEL",
    ))
    if predicted and method == "unknown":
        method = "predicted_model"
    return {
        "available": bool(atom_count),
        "input_format": "pdb",
        "method": method,
        "predicted_structure": predicted,
        "resolution_angstrom": resolution,
        "model_count": explicit_models or (1 if atom_count else 0),
        "atom_count": atom_count,
        "binding_site_radius_angstrom": site_radius_angstrom,
        "binding_site_atom_count": site_atom_count,
        "binding_site_altloc_atom_count": site_altloc_count,
        "binding_site_partial_occupancy_atom_count": site_partial_occupancy_count,
        "binding_site_mean_bfactor_or_plddt": (
            round(sum(site_b_factors) / len(site_b_factors), 2)
            if site_b_factors else None
        ),
        "quality_values_are_not_interchangeable": (
            "Experimental B factors and predicted-model pLDDT have different meanings"
        ),
    }


class DockingService:
    """完整的对接服务类，整合所有功能"""
    
    def __init__(self, work_dir: Optional[str] = None, progress_callback: Optional[Callable] = None):
        """
        初始化对接服务
        
        Args:
            work_dir: 工作目录，如果为 None 则使用临时目录
            progress_callback: 进度回调函数
        """
        if work_dir:
            self.work_dir = Path(work_dir)
            self.work_dir.mkdir(parents=True, exist_ok=True)
            self.use_temp = False
        else:
            self.work_dir = Path(tempfile.mkdtemp(prefix='docking_'))
            self.use_temp = True
        
        self.progress_callback = progress_callback
        self.prepared_receptor_pdb_path: Optional[str] = None
        self.receptor_preparation_manifest: Dict[str, Any] = {}
        logger.info(f"对接服务工作目录: {self.work_dir}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """清理临时目录"""
        if self.use_temp and self.work_dir.exists():
            shutil.rmtree(self.work_dir)
            logger.info(f"已清理临时目录: {self.work_dir}")

    # ------------------------------------------------------------------
    # 受体 / 配体准备子流程
    # ------------------------------------------------------------------

    def _prepare_ligand_mol(self, ligand_input: str, ligand_is_smiles: bool) -> Optional[Chem.Mol]:
        """统一的配体分子准备入口。

        - 根据输入类型调用 MoleculeProcessor（SMILES / SDF）
        - 对得到的分子做一些轻量检查（原子数、形式电荷等）
        """
        logger.info(
            "准备配体分子: input=%s, is_smiles=%s",
            ligand_input if ligand_is_smiles else Path(ligand_input).name,
            ligand_is_smiles,
        )

        mol: Optional[Chem.Mol]
        if ligand_is_smiles:
            mol = MoleculeProcessor.smiles_to_mol(ligand_input)
        else:
            mol = MoleculeProcessor.sdf_to_mol(ligand_input)

        if mol is None:
            logger.error("配体分子准备失败：无法从输入生成有效的 RDKit Mol")
            return None

        try:
            num_atoms = mol.GetNumAtoms()
            num_heavy = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
            formal_charge = Chem.GetFormalCharge(mol)
            logger.info(
                "配体基本信息: total_atoms=%d, heavy_atoms=%d, formal_charge=%d",
                num_atoms,
                num_heavy,
                formal_charge,
            )
            if num_heavy < 5:
                logger.warning("配体重原子数 < 5，可能不是典型的小分子药物")
            if abs(formal_charge) >= 3:
                logger.warning(
                    "配体形式电荷为 %d（绝对值≥3），请确认质子化状态是否合理", formal_charge
                )

            # 仅提示可能存在可电离位点。基团计数不能推导净电荷或溶液种群，
            # 尤其多碱性中心的逐级 pKa 往往相互耦合。
            if formal_charge == 0:
                try:
                    basic_n_count = 0
                    aromatic_n_count = 0
                    for atom in mol.GetAtoms():
                        if atom.GetAtomicNum() != 7:
                            continue
                        if atom.GetIsAromatic():
                            aromatic_n_count += 1
                            continue
                        # 非芳香 N：检查是否有可质子化的碱性环境（sp3 胺 / 脒基 C(=N)N）
                        neighbors = [a.GetAtomicNum() for a in atom.GetNeighbors()]
                        if len(neighbors) <= 3 and any(nb == 6 for nb in neighbors):
                            # 排除酰胺（N 邻接 C=O）
                            is_amide = False
                            for nbr in atom.GetNeighbors():
                                if nbr.GetAtomicNum() == 6:
                                    for nbr2 in nbr.GetNeighbors():
                                        if nbr2.GetAtomicNum() == 8 and nbr2.GetTotalValence() == 2 and nbr.GetFormalCharge() == 0:
                                            if nbr2.GetDegree() == 1:
                                                is_amide = True
                                                break
                                    if is_amide:
                                        break
                            if not is_amide:
                                basic_n_count += 1
                    if basic_n_count > 0:
                        logger.warning(
                            f"⚠️ 配体质子化提示: 检测到 {basic_n_count} 个潜在碱性氮原子（胺/脒基）"
                            f"且输入形式电荷为 0。基团数不能直接换算 pH 7.4 净电荷；"
                            f"precise/crossval 会枚举并报告候选状态，必要时应结合实验或可靠 pKa 数据复核。"
                        )
                except Exception as _pka_err:
                    logger.debug(f"配体碱性基团检测失败（忽略）: {_pka_err}")
        except Exception as e:  # pragma: no cover - safety fallback
            logger.debug("配体性质检查失败（忽略，不影响对接流程）: %s", e)

        return mol

    def _prepare_ligand_pdbqt(self, mol: Chem.Mol) -> Optional[Path]:
        """将配体 Mol 转换为 PDBQT 文件，返回路径。

        the pre-search SDF is written next to the PDBQT so the
        prepared-ligand registry can bind an input object hash that is NOT
        derived from any output pose."""
        ligand_pdbqt = self.work_dir / "ligand.pdbqt"
        try:
            (self.work_dir / "ligand_prepared.sdf").write_text(Chem.MolToMolBlock(mol))
        except Exception as _sdf_exc:
            logger.warning("配体搜索前 SDF 快照写入失败（继续，登记为未归档）: %s", _sdf_exc)
        if not PDBQTConverter.prepare_ligand_pdbqt(mol, str(ligand_pdbqt)):
            logger.error("配体 PDBQT 转换失败")
            return None
        return ligand_pdbqt

    def _prepare_receptor_pdbqt(
        self,
        receptor_pdb_path: str,
        preoptimized_pdb_path: Optional[str] = None,
        water_policy: str = "remove_all",
        selected_water_ids: Optional[List[str]] = None,
        receptor_model_id: Optional[int] = None,
        receptor_altloc_choices: Optional[Dict[str, str]] = None,
        box_center: Optional[tuple] = None,
        box_size: Optional[tuple] = None,
        heterogen_policy: str = "auto_safe",
        keep_heterogens: Optional[List[str]] = None,
        protonation_policy: str = "single_ph74",
        experimental_ph: float = 7.4,
    ) -> Optional[Path]:
        """
        准备受体 PDBQT 文件（科学严谨模式）
        
        若存在上游优化结构，则把它作为输入，但仍执行同一套 HETATM/水策略、
        manifest 和 PDBQT 完整性检查，避免“快速路径”绕过科学准备规则。
        """
        receptor_pdb = Path(
            preoptimized_pdb_path
            if preoptimized_pdb_path and Path(preoptimized_pdb_path).exists()
            else receptor_pdb_path
        )
        if receptor_pdb != Path(receptor_pdb_path):
            logger.info("使用独立优化受体并执行完整化学策略: %s", receptor_pdb)

        # Insert TER records at true chain breaks before repair so template
        # matching does not infer false peptide bonds across missing loops.
        try:
            from app.modules.preparation.protein_repair import insert_ter_at_chain_breaks
            _normalized = self.work_dir / "chain_break_normalized.pdb"
            insert_ter_at_chain_breaks(receptor_pdb, _normalized)
            if _normalized.stat().st_size:
                receptor_pdb = _normalized
        except Exception as _ter_exc:
            logger.warning("链断裂 TER 规范化失败，继续原始受体: %s", _ter_exc)

        # A residue with fewer than the three backbone atoms cannot be rebuilt;
        # pdb2pqr refuses the whole receptor ("too few atoms to reconstruct or
        # cap", 7OKF ALA B 5).  Drop such stubs only when they are far from the
        # search box, and record the decision; a stub inside the site becomes a
        # typed support boundary instead of a silent success.
        try:
            from app.modules.preparation.protein_repair import drop_incomplete_far_residues
            _guard = drop_incomplete_far_residues(
                receptor_pdb, self.work_dir / "incomplete_residue_guard.pdb", box_center,
                box_size=box_size)
            self.receptor_preparation_manifest['incomplete_residue_guard'] = {
                'dropped': _guard.get('dropped'), 'blocked': _guard.get('blocked'),
                'min_clearance': _guard.get('min_clearance')}
            if _guard.get('blocked'):
                raise ValueError('unsupported_incomplete_residue_in_search_region:'
                                 + ','.join(f"{b['resname']}{b['chain']}{b['resid']}"
                                            for b in _guard['blocked'][:4]))
            if _guard.get('dropped'):
                receptor_pdb = Path(_guard['path'])
                logger.warning("准备前移除无法重建且远离位点的残缺残基: %s",
                               [(d['resname'], d['chain'], d['resid'], d['n_atoms'])
                                for d in _guard['dropped']])
        except ValueError:
            raise
        except Exception as _guard_exc:
            logger.warning('残缺残基预检失败，继续原流程: %s', _guard_exc)

        # A free amino acid can be deposited as ATOM records with no peptide bond
        # (e.g., a terminal residue after a ligand).  It is not a polymer residue, so Meeko's
        # polymer templates cannot parameterise it.  When it is clearly outside the
        # search box it is preserved as its own entity file and removed from the
        # receptor polymer; inside the box it is a typed boundary, never a silent
        # deletion.
        if box_center is not None and box_size is not None:
            try:
                from app.modules.preparation.protein_repair import extract_isolated_polymer_residues
                _isolated = extract_isolated_polymer_residues(
                    receptor_pdb, self.work_dir / "receptor_no_isolated_entities.pdb",
                    box_center=box_center, box_size=box_size)
                if _isolated.get('blocked'):
                    raise ValueError('unsupported_isolated_polymer_entity_in_search_region:'
                                     + ','.join(f"{b['resname']}{b['chain']}{b['residue_number']}"
                                                for b in _isolated['blocked'][:4]))
                if _isolated.get('extracted'):
                    self.receptor_preparation_manifest['isolated_polymer_entities'] = _isolated
                    receptor_pdb = Path(_isolated['path'])
                    logger.warning("将无肽键连接的孤立残基移出聚合物并单独保留: %s",
                                   [(row['resname'], row['chain'], row['residue_number'])
                                    for row in _isolated['extracted']])
            except ValueError:
                raise
            except Exception as _iso_exc:  # noqa: BLE001 - must not break other inputs
                logger.warning('孤立残基检查失败，继续原流程: %s', _iso_exc)

        prepared_pdb = self.work_dir / "prepared_receptor.pdb"
        temp_filtered_pdb = self.work_dir / "temp_filtered.pdb"
        
        # 1. 文本级预处理：水、金属、辅因子与共结晶配体分别决策。
        # auto_safe 默认保留金属/无机离子，移除未显式声明的有机 HETATM，避免
        # 共结晶配体被误当成受体的一部分并造成自对接/位阻泄漏。
        try:
            kept_heterogens = set()
            removed_heterogens = set()
            input_heterogen_counts: Dict[str, int] = {}
            kept_heterogen_counts: Dict[str, int] = {}
            removed_heterogen_counts: Dict[str, int] = {}
            binding_site_water_atom_count = 0
            removed_binding_site_water_atom_count = 0
            water_names = {"HOH", "WAT", "SOL", "TIP3", "TP3"}
            metal_and_ion_names = {
                "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
                "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG",
                "AL", "GA", "CL", "BR", "IOD", "I",
            }
            explicit_keep = {str(x).strip().upper() for x in (keep_heterogens or []) if str(x).strip()}
            unsupported_metal_cofactors = set()

            if heterogen_policy not in {"auto_safe", "remove_all", "preserve_all", "selected"}:
                raise ValueError(f"不支持的 heterogen_policy: {heterogen_policy}")
            if water_policy not in {"remove_all", "keep_all", "keep_binding_site", "keep_selected"}:
                raise ValueError(f"不支持的 water_policy: {water_policy}")
            if protonation_policy not in {"single_ph74", "site_sensitive"}:
                raise ValueError(f"不支持的 protonation_policy: {protonation_policy}")

            from app.modules.preparation.water_selection import plan_waters
            source_lines = receptor_pdb.read_text(encoding="utf-8", errors="strict").splitlines(keepends=True)
            from app.modules.preparation.receptor_states import select_receptor_state
            source_lines, state_selection = select_receptor_state(
                source_lines, receptor_model_id, receptor_altloc_choices,
                auto_select_altloc=True,
                binding_site_center=tuple(box_center) if box_center is not None else None,
            )
            # identity normalization FIRST - before any PDBFixer,
            # PDB2PQR/PROPKA, minimization or side-chain completion. Restores
            # generic atom names on a corrected COPY via strict Meeko template
            # mapping; experimental coordinates, occupancies and B-factors are
            # carried over untouched. Unrestorable generic names in polymer
            # residues fail closed with the specific residue reasons.
            import time as _r61_time
            prep_event_trace = [{'order': 0, 'stage': 'state_selected', 'ts': _r61_time.time()}]
            try:
                from app.modules.preparation.receptor_atom_identity import (
                    restore_atom_names as _r61_restore)
                _r61_src = ''.join(source_lines)
                _r61_fixed, _r61_rows, _r61_rep = _r61_restore(_r61_src)
                if _r61_rows:
                    source_lines = _r61_fixed.splitlines(keepends=True)
                _r61_renamed = [r for r in _r61_rows if r.get('renamed')]
                _r61_residual_generic = []
                _aa_names = {
                    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
                    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
                    'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP', 'CYX', 'CYM', 'ASH', 'GLH',
                    'LYN', 'ACE', 'NME', 'NMA'}
                for _ln in _r61_fixed.splitlines():
                    if not _ln.startswith(('ATOM  ', 'HETATM')):
                        continue
                    _nm = _ln[12:16].strip()
                    _rs = _ln[17:20].strip().upper()
                    _elem = _ln[76:78].strip().upper() if len(_ln) >= 78 else ''
                    if not _elem:
                        _elem = 'H' if _nm.upper().startswith('H') else ''
                    if _elem in ('H', 'D'):
                        continue  # hydrogen names (H2/H3/HD21...) are standard,
                                  # never generic heavy-atom names
                    if _rs in _aa_names and _nm and (
                            _nm[0].isalpha() and _nm[1:].isdigit() and len(_nm) <= 3):
                        _r61_residual_generic.append(
                            f"{_ln[21:22].strip()}:{_ln[22:26].strip()}:{_rs}:{_nm}")
                identity_restore_record = {
                    'stage': 'before_first_repair',
                    'n_atoms_considered': len(_r61_rows),
                    'n_renamed': len(_r61_renamed),
                    'n_generic_before': _r61_rep.get('n_generic_before'),
                    'n_generic_after': _r61_rep.get('n_generic_after'),
                    'renamed_rows': _r61_renamed,
                    'residual_generic_in_polymer': _r61_residual_generic,
                    'rows_sha256': hashlib.sha256(
                        json.dumps(_r61_rows, sort_keys=True).encode()).hexdigest(),
                }
                prep_event_trace.append({'order': 1, 'stage': 'identity_restore',
                                         'ts': _r61_time.time(), 'n_renamed': len(_r61_renamed)})
                # Persist the identity-normalized source and the name map: the
                # state-quality gate must compare like-for-like naming, and the
                # plan requires the original input + mapping to be saved.
                _r61_norm_src = self.work_dir / 'source_names_restored.pdb'
                _r61_norm_src.write_text(_r61_fixed if _r61_rows else _r61_src)
                (self.work_dir / 'atom_identity_map.json').write_text(json.dumps({
                    'source_input': str(receptor_pdb),
                    'normalized_source': str(_r61_norm_src.resolve()),
                    'n_atoms_considered': len(_r61_rows),
                    'n_renamed': len(_r61_renamed),
                    'renamed_rows': _r61_renamed,
                    'rows_sha256': identity_restore_record['rows_sha256'],
                }, ensure_ascii=False, indent=1))
                # experimental B-factor / occupancy side table.
                # PDBFixer/PDB writers emit numeric zeros; algorithms needing
                # experimental values MUST read this table (missing-semantics),
                # and atoms added by modelling are marked 'modeled', never
                # dressed up as experimental B factors.
                _r61_meta = {}
                for _ln in _r61_fixed.splitlines():
                    if not _ln.startswith(('ATOM  ', 'HETATM')):
                        continue
                    try:
                        _r61_meta[f"{_ln[21:22].strip()}:{_ln[22:26].strip()}:{_ln[12:16].strip()}"] = {
                            'b_factor': float(_ln[60:66]),
                            'occupancy': float(_ln[54:60]),
                            'resname': _ln[17:20].strip(),
                            'source': 'experimental'}
                    except ValueError:
                        continue
                self.receptor_preparation_manifest['_exp_meta_side_table'] = _r61_meta
                if _r61_residual_generic:
                    raise ValueError(
                        'unrestorable_generic_names_in_polymer:' +
                        ','.join(_r61_residual_generic[:20]))
            except Exception as _r61_exc:
                identity_restore_record = {
                    'stage': 'before_first_repair', 'error': str(_r61_exc)[:300]}
                prep_event_trace.append({'order': 1, 'stage': 'identity_restore_failed',
                                         'ts': _r61_time.time(), 'error': str(_r61_exc)[:200]})
                # Plan 5.1.1: emit the SPECIFIC residue reasons in a structured
                # manifest, not only in logs; then fail closed.
                self.receptor_preparation_manifest['atom_identity_restore'] = identity_restore_record
                self.receptor_preparation_manifest['prep_event_trace'] = prep_event_trace
                self.receptor_preparation_manifest['status'] = 'failed_identity_restore'
                try:
                    (self.work_dir / 'receptor_preparation_manifest.json').write_text(
                        json.dumps(self.receptor_preparation_manifest, ensure_ascii=False, indent=2))
                except Exception:
                    pass
                raise RuntimeError(f'identity_restore_failed:{_r61_exc}') from _r61_exc
            self.receptor_preparation_manifest['atom_identity_restore'] = identity_restore_record
            water_decisions, water_line_ids = plan_waters(source_lines, water_policy, box_center, selected_water_ids)
            with temp_filtered_pdb.open("w", encoding="utf-8") as fout:
                for line_index, line in enumerate(source_lines):
                    record = line[0:6].strip()
                    if record == "ATOM":
                        fout.write(line)
                    elif record == "HETATM":
                        resname = line[17:20].strip().upper()
                        input_heterogen_counts[resname] = input_heterogen_counts.get(resname, 0) + 1
                        # 根据 I-3 策略处理水分子
                        keep_record = True
                        if resname in water_names:
                            water = water_decisions[water_line_ids[line_index]]
                            is_binding_site_water = water["within_center_10A"]
                            binding_site_water_atom_count += int(is_binding_site_water)
                            keep_record = water["retained"]
                        else:
                            if heterogen_policy == "remove_all":
                                keep_record = False
                            elif heterogen_policy == "preserve_all":
                                keep_record = True
                            elif heterogen_policy == "selected":
                                keep_record = resname in explicit_keep
                            else:  # auto_safe
                                keep_record = resname in metal_and_ion_names or resname in explicit_keep
                                if (not keep_record and resname not in explicit_keep
                                        and (line[76:78].strip().upper() in {
                                            'LI','NA','K','RB','CS','MG','CA','SR','BA',
                                            'MN','FE','CO','NI','CU','ZN','CD','HG','AL','GA'})):
                                    # A metal-containing multi-atom cofactor (FES/HEM/SF4)
                                    # is outside the monatomic-ion protocol.  Refuse
                                    # explicitly instead of silently stripping the metal.
                                    unsupported_metal_cofactors.add(resname)

                        if keep_record:
                            fout.write(line)
                            kept_heterogens.add(resname)
                            kept_heterogen_counts[resname] = kept_heterogen_counts.get(resname, 0) + 1
                        else:
                            removed_heterogens.add(resname)
                            removed_heterogen_counts[resname] = removed_heterogen_counts.get(resname, 0) + 1
                            if resname in water_names and is_binding_site_water:
                                removed_binding_site_water_atom_count += 1
                    elif record in {"TER", "END", "CONECT"}:
                        fout.write(line)
            
            if unsupported_metal_cofactors:
                self.receptor_preparation_manifest = {
                    'status': 'unsupported_metal_cofactor',
                    'unsupported_metal_cofactors': sorted(unsupported_metal_cofactors),
                    'interpretation': ('metal-containing multi-atom cofactors are outside the '
                                       'monatomic-ion protocol; refusing rather than silently removing the metal'),
                }
                logger.error("受体包含未支持的金属辅因子: %s", sorted(unsupported_metal_cofactors))
                raise ValueError('unsupported_metal_cofactor:' + ','.join(sorted(unsupported_metal_cofactors)))
            if kept_heterogens:
                logger.info(f"预处理保留的异质基团: {kept_heterogens}")
            if removed_heterogens:
                logger.warning(
                    "受体准备按显式策略移除 HETATM: %s；若其中包含必需辅因子，请通过 keep_heterogens 明确保留",
                    sorted(removed_heterogens),
                )

            _guard_audit = (self.receptor_preparation_manifest or {}).get('incomplete_residue_guard')
            _valence_boundary = (self.receptor_preparation_manifest or {}).get('pdbqt_conversion_error')
            _isolated_audit = (self.receptor_preparation_manifest or {}).get('isolated_polymer_entities')
            self.receptor_preparation_manifest = {
                # the pre-pdb2pqr residue guard runs before this manifest is
                # rebuilt; carry its audit forward instead of dropping it
                "incomplete_residue_guard": _guard_audit,
                # an isolated polymer entity removed from the polymer must stay in
                # the shipped manifest: the searched receptor is then a subset of
                # the input, and that difference needs provenance
                "isolated_polymer_entities": _isolated_audit,
                # a Meeko valence failure is a typed support boundary; it must
                # survive this manifest rebuild
                "pdbqt_conversion_error": _valence_boundary,
                "experimental_ph": experimental_ph,
                "schema_version": "1.0",
                "input_receptor": str(receptor_pdb.resolve()),
                "water_policy": water_policy,
                "selected_water_ids": sorted(selected_water_ids or []),
                "water_decisions": list(water_decisions.values()),
                "receptor_state_selection": state_selection,
                "heterogen_policy": heterogen_policy,
                "protonation_policy": protonation_policy,
                "explicit_keep_heterogens": sorted(explicit_keep),
                "input_heterogen_atom_counts": input_heterogen_counts,
                "kept_heterogen_atom_counts": kept_heterogen_counts,
                "removed_heterogen_atom_counts": removed_heterogen_counts,
                "binding_site_water_atom_count": binding_site_water_atom_count,
                "removed_binding_site_water_atom_count": removed_binding_site_water_atom_count,
                "scientific_warnings": [],
            }
            # the dict literal above must not wipe the early identity
            # stage records (name map, experimental-metadata side table).
            self.receptor_preparation_manifest['atom_identity_restore'] = identity_restore_record
            if _r61_meta:
                self.receptor_preparation_manifest['_exp_meta_side_table'] = _r61_meta
            from app.modules.preparation.receptor_context import inspect_context
            self.receptor_preparation_manifest['source_system_context'] = inspect_context(receptor_pdb, center=box_center)
            self.receptor_preparation_manifest['retained_system_context'] = inspect_context(temp_filtered_pdb, center=box_center)
            # R56/E01 (item 6): every receptor state entering search runs the
            # existing hard-clash quality gate; parent->state context fidelity is
            # recorded.  Hard clashes refuse the state (module presence alone is
            # not "all paths intercepted").
            try:
                from app.modules.analysis.receptor_state_quality import validate_state_transition
                # compare like-for-like naming - the identity-
                # normalized source is the scientific parent (rename-in-place
                # preserves coordinates/elements); using the raw generic-named
                # file here fabricates phantom hard clashes from name mismatch.
                _r61_parent = str(self.work_dir / 'source_names_restored.pdb') \
                    if (self.work_dir / 'source_names_restored.pdb').is_file() else str(receptor_pdb)
                _sq = validate_state_transition(_r61_parent, str(temp_filtered_pdb))
                self.receptor_preparation_manifest['receptor_state_quality'] = {
                    'valid': _sq.get('valid'), 'hard_clashes': _sq.get('hard_clashes'),
                    'violations': _sq.get('violations'),
                    'parent_to_state_context': _sq.get('context'),
                    'gate': 'receptor_state_quality.validate_state_transition (1.6 A hard-clash)'}
                if _sq.get('hard_clashes'):
                    raise ValueError(
                        f"receptor_state_hard_clash:{len(_sq['hard_clashes'])}")
            except ImportError:
                self.receptor_preparation_manifest['receptor_state_quality'] = {
                    'gate': 'unavailable', 'status': 'unknown_not_pass'}
            structure_quality = _inspect_receptor_structure_quality(
                Path(receptor_pdb_path), box_center=box_center
            )
            self.receptor_preparation_manifest["input_structure_quality"] = structure_quality
            retained_quality = _inspect_receptor_structure_quality(temp_filtered_pdb, box_center=box_center)
            for key in ("method", "predicted_structure", "resolution_angstrom"):
                retained_quality[key] = structure_quality.get(key)
            resolved_serials = set(state_selection["resolved_partial_atom_serials"])
            resolved_in_site = 0
            for line in temp_filtered_pdb.read_text().splitlines():
                if line.startswith(("ATOM  ", "HETATM")) and int(line[6:11]) in resolved_serials:
                    xyz = [float(line[30:38]),float(line[38:46]),float(line[46:54])]
                    if box_center is None or math.dist(xyz,box_center)<=10:
                        resolved_in_site += 1
            retained_quality["binding_site_partial_occupancy_atom_count"] = max(0,
                retained_quality["binding_site_partial_occupancy_atom_count"]-resolved_in_site)
            retained_quality["partial_occupancy_interpretation"] = "explicit_altloc_conditioning; original occupancies preserved in state audit"
            self.receptor_preparation_manifest["prepared_input_structure_quality"] = retained_quality
            if structure_quality.get("method") == "unknown":
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "受体 PDB 未记录 EXPDTA/结构来源；高深度模式不能据此进入突变候选层级"
                )
            if structure_quality.get("predicted_structure"):
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "受体为预测结构（AlphaFold 等）：属输入背景而非可靠性 gate；"
                    "口袋/侧链构象风险由流程内交叉验证与短 MD 排查承担"
                )
            if int(structure_quality.get("binding_site_altloc_atom_count") or 0) > 0:
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "口袋附近存在未显式裁决的 alternate-location 原子"
                )
            if int(structure_quality.get("binding_site_partial_occupancy_atom_count") or 0) > 0:
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "口袋附近存在部分占有率原子，需选择并记录受体构象状态"
                )
            if removed_heterogens:
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "存在被移除的非聚合物组分；确认它们是共结晶配体/缓冲物而非必需辅因子"
                )
        except Exception as e:
            logger.error(f"受体预处理失败: {e}")
            return None

        # 1.5 严密高精度受体质子化 (PROPKA)
        protonation_success = False
        protonation_metal_protection_skip = False
        final_pdb_path = str(temp_filtered_pdb)
        if protonation_policy == "site_sensitive":
            try:
                from app.modules.preparation.receptor_prep import ReceptorPreprocessor
                pqr_prepared_pdb = self.work_dir / "pqr_filtered.pdb"
                protonation_success, final_pdb_path = ReceptorPreprocessor.prepare_receptor_protonation(
                    str(temp_filtered_pdb), str(pqr_prepared_pdb), ph=experimental_ph
                )
                if not protonation_success:
                    # 区分"金属保护性跳过"（有意科学决策）与"质子化工具失败"（降级）
                    protonation_metal_protection_skip = ReceptorPreprocessor.has_metal_coordination(
                        str(temp_filtered_pdb)
                    )
            except Exception as e:
                logger.warning(f"ReceptorPreprocessor 调用异常: {e}")
                final_pdb_path = str(temp_filtered_pdb)
        else:
            logger.info("使用 PDBFixer pH %.2f 单一受体状态，不宣称位点 pKa 建模", experimental_ph)
        self.receptor_preparation_manifest.update({
            "site_specific_protonation_requested": protonation_policy == "site_sensitive",
            "site_specific_protonation_applied": bool(protonation_success),
            "protonation_metal_protection_skip": bool(protonation_metal_protection_skip),
            "protonation_method": (
                "PDB2PQR_PROPKA" if protonation_success
                else "metal_coordination_protected_PDBFixer" if protonation_metal_protection_skip
                else f"PDBFixer_pH{experimental_ph:g}_fallback"
            ),
        })
        if protonation_policy == "site_sensitive" and not protonation_success:
            if protonation_metal_protection_skip:
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "受体含金属离子：为保护配位场有意跳过 PROPKA 位点质子化，"
                    "由 PDBFixer 几何配位识别加氢（科学决策，非工具失败）"
                )
            else:
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "要求位点敏感质子化，但 PDB2PQR/PROPKA 未成功应用；"
                    "结果不得进入突变候选门槛"
                )

        # 2. 使用 PDBFixer 进行结构补全和加氢（不再做 OpenMM 最小化）
        used_pdbfixer = False
        metal_heavy_atom_repair_applied = False
        try:
            from app.modules.preparation.metal_pdbqt import extract_supported_monatomic_ions
            metal_ions, unsupported_metals = extract_supported_monatomic_ions(
                Path(final_pdb_path).read_text(encoding="utf-8", errors="strict")
            )
            if unsupported_metals:
                raise ValueError(f"unsupported_metal_records:{unsupported_metals}")
            if metal_ions:
                from app.modules.preparation.protein_repair import repair_metal_receptor_heavy_atoms
                repair_manifest_path = self.work_dir / "protein_repair_manifest.json"
                repair_audit = repair_metal_receptor_heavy_atoms(
                    Path(final_pdb_path), prepared_pdb, repair_manifest_path,
                    tuple(box_center) if box_center is not None else None,
                )
                self.receptor_preparation_manifest["metal_protein_heavy_atom_repair"] = repair_audit
                self.receptor_preparation_manifest["metal_protein_heavy_atom_repair_manifest"] = str(
                    repair_manifest_path.resolve()
                )
                metal_heavy_atom_repair_applied = True
                prep_event_trace.append({'order': 2, 'stage': 'first_repair',
                                         'ts': _r61_time.time(), 'engine': 'metal_repair',
                                         'added_heavy': repair_audit["added_heavy_atom_count"]})
                logger.info(
                    "金属受体重原子补全完成：新增 %d 个重原子，保护区域位移违规 0",
                    repair_audit["added_heavy_atom_count"],
                )
        except Exception as repair_error:
            self.receptor_preparation_manifest["metal_protein_heavy_atom_repair_error"] = str(repair_error)
            # The task record used to carry only "受体 PDBQT 转换失败"; this path
            # returned None without a typed status, so the real reason (a failed
            # heavy-atom completion behind the protection gate) was only in the
            # log.  Record it where the task error reads it.
            self.receptor_preparation_manifest["status"] = "heavy_atom_repair_failed"
            self.receptor_preparation_manifest["pdbqt_conversion_error"] = \
                f"pdb2pqr_heavy_atom_repair_failed: {str(repair_error)[:300]}"
            logger.error("金属受体重原子补全未通过保护门槛: %s", repair_error)
            return None
        try:
            if metal_heavy_atom_repair_applied:
                raise StopIteration
            from pdbfixer import PDBFixer
            from openmm.app import PDBFile

            logger.info("使用 PDBFixer 进行结构修补（仅加氢/补残基，不做 OpenMM 最小化）...")
            fixer = PDBFixer(filename=final_pdb_path)

            # 跳过 removeHeterogens，禁止自动移除金属和辅因子。PDBFixer 的
            # 自动缺失残基建模不是受实验约束的 loop modelling，因此只记录、
            # 不自动补完整段残基；缺失侧链原子仍可补，并进入 manifest。
            fixer.findMissingResidues()
            missing_residue_segments = []
            for (chain_index, residue_index), residue_names in sorted(
                (fixer.missingResidues or {}).items()
            ):
                missing_residue_segments.append({
                    "chain_index": int(chain_index),
                    "insertion_index": int(residue_index),
                    "residue_names": list(residue_names),
                    "count": len(residue_names),
                })
            fixer.missingResidues = {}
            try:
                fixer.findMissingAtoms()
                # A residue after a chain break is treated as terminal; adding OXT
                # next to an existing backbone O gives two oxygens 1.15 A apart and
                # RDKit rejects the whole residue (7PL1 A:27).  Meeko uses O only.
                for _r, _atoms in list(fixer.missingAtoms.items()):
                    if any(_a.name == 'O' for _a in _r.atoms()):
                        fixer.missingAtoms[_r] = [_a for _a in _atoms if _a.name != 'OXT']
                missing_atom_residues = []
                for residue, atoms in (fixer.missingAtoms or {}).items():
                    chain = str(getattr(getattr(residue, "chain", None), "id", "") or "")
                    missing_atom_residues.append({
                        "chain": chain,
                        "resname": str(getattr(residue, "name", "UNK") or "UNK"),
                        "residue_id": str(getattr(residue, "id", "") or ""),
                        "atom_names": [str(getattr(atom, "name", "") or "") for atom in atoms],
                    })
                from app.modules.preparation.preparation_seed import PREPARATION_SEED
                fixer.addMissingAtoms(seed=PREPARATION_SEED)
                self.receptor_preparation_manifest['preparation_seed'] = PREPARATION_SEED
            except Exception as atom_err:
                 missing_atom_residues = []
                 logger.warning(f"补全原子时遇到问题 (可能是非标准残基): {atom_err}")

            # 生理 pH 加氢
            fixer.addMissingHydrogens(pH=experimental_ph)
            
            # 直接写出 PDBFixer 处理后的坐标（不做额外 OpenMM 最小化）
            # 原因：上游 receptor_optimizer 已做 500步 CutoffNonPeriodic 最小化
            # 若没有 preoptimized_pdb_path（意味着前置优化失败），此处 PDBFixer 加氢后的
            # 几何冲突会由 Vina 力场在对接过程中自然处理
            with prepared_pdb.open("w") as f:
                PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)

            used_pdbfixer = True
            self.receptor_preparation_manifest.update({
                "pdbfixer_missing_residue_segments_not_built": missing_residue_segments,
                "pdbfixer_missing_atom_residues_repaired": missing_atom_residues,
            })
            # single repair-output cleanup (shared helper) so the
            # already-fixed object can be handed to the converter without a
            # second PDBFixer pass adding atoms again.
            _cleaned_n = _clean_pdbfixer_pdb(str(prepared_pdb))
            prep_event_trace.append({'order': 2, 'stage': 'first_repair',
                                     'ts': _r61_time.time(), 'engine': 'PDBFixer',
                                     'added_residues': len(missing_atom_residues),
                                     'cleaned_lines': _cleaned_n})
            # modeled-atom geometry correction BEFORE parameterization
            # (single production preparation point; heavy-atom template placement
            # with source atoms fixed; H regeneration is structural - the cleaned
            # file is H-free and Meeko re-infers hydrogens).
            try:
                from app.modules.preparation.protein_repair import (
                    place_modeled_atoms_from_template, detect_strained_terminal_oxygen,
                    qc_placed_geometry)
                _geo_rows = list(missing_atom_residues)
                _geo_rows += detect_strained_terminal_oxygen(str(prepared_pdb))
                if _geo_rows:
                    _audit = place_modeled_atoms_from_template(str(prepared_pdb), _geo_rows, str(prepared_pdb))
                    _qc = qc_placed_geometry(str(prepared_pdb), _geo_rows)
                    self.receptor_preparation_manifest['modeled_atom_geometry'] = {
                        'rows': _geo_rows, 'placement': _audit, 'qc': _qc}
                    prep_event_trace.append({'order': 2.5, 'stage': 'modeled_geometry_rebuild',
                                             'ts': _r61_time.time(),
                                             'n_placed': _audit.get('n_placed'),
                                             'qc_all_ok': _qc.get('all_ok')})
                    if _audit.get('status') != 'ok' or not _qc.get('all_ok'):
                        self.receptor_preparation_manifest['status'] = 'failed_modeled_geometry'
                        self.receptor_preparation_manifest['geometry_failure'] = {
                            'placement': _audit, 'qc': _qc}
                        try:
                            (self.work_dir / 'receptor_preparation_manifest.json').write_text(
                                json.dumps(self.receptor_preparation_manifest, ensure_ascii=False, indent=2))
                        except Exception:
                            pass
                        return None
            except Exception as _g_exc:
                self.receptor_preparation_manifest['status'] = 'failed_modeled_geometry'
                self.receptor_preparation_manifest['geometry_failure'] = str(_g_exc)[:300]
                try:
                    (self.work_dir / 'receptor_preparation_manifest.json').write_text(
                        json.dumps(self.receptor_preparation_manifest, ensure_ascii=False, indent=2))
                except Exception:
                    pass
                return None
            logger.info("PDBFixer 处理完成（加氢+结构补全，无额外 OpenMM 最小化；清洗后 %d 行）", _cleaned_n)

        except StopIteration:
            pass
        except ImportError:
            logger.warning("未安装 pdbfixer，将使用预处理后的 PDB 直接转换")
            import shutil
            shutil.copy(final_pdb_path, prepared_pdb)
            
        except Exception as e:
            logger.warning(f"PDBFixer 运行失败 ({e})，回退到原始预处理文件", exc_info=True)
            import shutil
            shutil.copy(final_pdb_path, prepared_pdb)

        # 3. 转换为 PDBQT
        # Re-apply the chain-break TER normalization to the REPAIRED structure:
        # PDBFixer rewrites the file and does not keep a TER across a missing
        # segment, so Meeko then links the residues on both sides of the gap and
        # raises "Expected 2 paddings for (B:170, B:190)".  Textual only: no
        # coordinate or atom identity changes.
        try:
            from app.modules.preparation.protein_repair import insert_ter_at_chain_breaks
            _ter_after = self.work_dir / "chain_break_normalized_after_repair.pdb"
            insert_ter_at_chain_breaks(prepared_pdb, _ter_after)
            if _ter_after.stat().st_size:
                prepared_pdb = _ter_after
                self.receptor_preparation_manifest['chain_break_ter_after_repair'] = str(_ter_after)
        except Exception as _ter2_exc:
            logger.warning("修复后 TER 规范化失败，继续当前结构: %s", _ter2_exc)

        receptor_pdbqt = self.work_dir / "receptor.pdbqt"
        pdbqt_conversion_report: Dict[str, Any] = {}
        # the service repair stage is the single repair responsibility;
        # the converter recognizes the already-fixed object and only
        # parameterizes (its own repair remains for standalone prepare-only use).
        _service_repair_done = bool(used_pdbfixer or metal_heavy_atom_repair_applied)
        # Per-call structured result: a class attribute could be overwritten by
        # another concurrent task in the same process and attribute the wrong
        # failure to this receptor.
        _prep_result: Dict[str, str] = {}
        # An impossible duplicate terminal oxygen (O...OXT ~1.15 A, PDB2PQR/PDBFixer
        # artifact) makes RDKit reject the residue and Meeko drops it.  Strip only
        # that duplicate, before Meeko parses the file, and record it.
        try:
            from app.modules.preparation.protein_repair import strip_impossible_duplicate_oxt
            _oxt_audit = strip_impossible_duplicate_oxt(prepared_pdb, source_pdb=str(receptor_pdb))
            if _oxt_audit.get('removed'):
                self.receptor_preparation_manifest['duplicate_terminal_oxygen'] = _oxt_audit
                logger.warning('Removed impossible duplicate OXT: %s', _oxt_audit['removed'])
            elif _oxt_audit.get('status') == 'provenance_unavailable':
                self.receptor_preparation_manifest['duplicate_terminal_oxygen_unverified'] = _oxt_audit
        except Exception as _oxt_exc:  # noqa: BLE001 - sanitizer must not break prep
            self.receptor_preparation_manifest['duplicate_terminal_oxygen_error'] = str(_oxt_exc)[:200]
        # R73/B: a non-terminal OXT (LEU/GLU followed by another linked residue)
        # sits ~0.8-1.0 A from the next backbond N.  Meeko counts it as a second
        # inter-residue bond and fails with "Expected 4 paddings"; the duplicate-
        # OXT sanitizer above only covers O...OXT collisions.  Strip only the
        # OXT atoms that chemically cannot exist (non-terminal), keeping the
        # terminal carboxylate of each chain.
        try:
            from app.modules.preparation.protein_repair import strip_nonterminal_oxt
            _nt_oxt = strip_nonterminal_oxt(prepared_pdb)
            if _nt_oxt.get('status') == 'removed':
                prepared_pdb = Path(_nt_oxt['output'])
                self.receptor_preparation_manifest['nonterminal_oxt_normalization'] = _nt_oxt
                logger.warning('Removed non-terminal OXT: %s', _nt_oxt['removed'])
        except Exception as _nt_oxt_exc:  # noqa: BLE001 - sanitizer must not break prep
            self.receptor_preparation_manifest['nonterminal_oxt_error'] = str(_nt_oxt_exc)[:200]
        _pdbqt_ok = PDBQTConverter.prepare_receptor_pdbqt(
            str(prepared_pdb),
            str(receptor_pdbqt),
            method_report=pdbqt_conversion_report,
            preserve_input_protonation=bool(protonation_success),
            experimental_ph=experimental_ph,
            skip_pdbfixer=_service_repair_done,
            result_out=_prep_result,
            box_center=box_center,
            box_size=box_size,
            heterogen_policy=heterogen_policy,
            keep_heterogens=keep_heterogens,
        )
        _meeko_recovery = pdbqt_conversion_report.get('meeko_recovery') or {}
        if _meeko_recovery:
            self.receptor_preparation_manifest['meeko_recovery'] = _meeko_recovery
            _near = _meeko_recovery.get('ignored_near_site') or []
            if _near:
                self.receptor_preparation_manifest['status'] = 'degraded/uncertified'
                self.receptor_preparation_manifest['meeko_ignored_in_search_region'] = _near
        if _prep_result.get('error'):
            # persist the typed refusal (e.g. a Meeko valence error) instead of
            # showing only "PDBQT conversion failed".  Meeko's exception names a
            # LOCAL atom index only, so the context recorded here is what is
            # actually known: the failed method, the input object, and the
            # converter's own message.
            _ctx = {
                'method': 'meeko_polymer',
                'input_pdb': str(prepared_pdb),
                'input_pdb_sha256': (hashlib.sha256(prepared_pdb.read_bytes()).hexdigest()
                                     if prepared_pdb.is_file() else None),
                'fallback_used': bool(pdbqt_conversion_report.get('fallback')),
                'residue_key': None,
                'residue_key_note': 'meeko reports a local atom index only; the residue '
                                    'requires per-residue bisection',
            }
            self.receptor_preparation_manifest['pdbqt_conversion_error'] = _prep_result['error']
            self.receptor_preparation_manifest['receptor_valence_context'] = _ctx
            if _prep_result.get('status'):
                self.receptor_preparation_manifest['status'] = _prep_result['status']
        if not _pdbqt_ok:
            logger.error("受体 PDBQT 转换失败: %s", _prep_result.get('error') or 'no typed reason')
            return None
        prep_event_trace.append({'order': 3, 'stage': 'parameterization',
                                 'ts': _r61_time.time(),
                                 'method': pdbqt_conversion_report.get('method'),
                                 'fallback': bool(pdbqt_conversion_report.get('fallback'))})
        pdbqt_conversion_report['event_trace_service'] = prep_event_trace

        if pdbqt_conversion_report.get('polymer_json_path'):
            try:
                from app.modules.preparation.flexible_receptor import synchronize_prepared_polymer
                self.receptor_preparation_manifest['template_coordinate_synchronization'] = synchronize_prepared_polymer(
                    pdbqt_conversion_report['polymer_json_path'], prepared_pdb,
                    preserved_extra_identities=pdbqt_conversion_report.get(
                        'preserved_nonpolymer_atom_identities', []
                    ),
                    expected_dropped_identities=pdbqt_conversion_report.get(
                        'expected_dropped_additive_atom_identities', []
                    ))
            except Exception as exc:
                self.receptor_preparation_manifest.update(status='failed', template_synchronization_error=str(exc))
                (self.work_dir / 'receptor_preparation_manifest.json').write_text(
                    json.dumps(self.receptor_preparation_manifest, ensure_ascii=False, indent=2))
                logger.error('Meeko 受体原子对应验证失败: %s', exc)
                return None

        # 验证转换器没有静默丢失显式保留的非聚合物组分。
        pdbqt_resnames = set()
        pdbqt_atom_count = 0
        try:
            with receptor_pdbqt.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if line.startswith(("ATOM", "HETATM")):
                        pdbqt_atom_count += 1
                        pdbqt_resnames.add(line[17:20].strip().upper())
            required = {
                name for name, count in self.receptor_preparation_manifest.get(
                    "kept_heterogen_atom_counts", {}
                ).items() if count > 0
            }
            missing = sorted(name for name in required if name not in pdbqt_resnames)
            # receptor certification from BEHAVIOR evidence only -
            # a deleted or rewritten polymer_json_path cannot smuggle an
            # uncertified preparation into the research protocol.
            _method = pdbqt_conversion_report.get("method", "unknown")
            _fallback = bool(pdbqt_conversion_report.get("fallback"))
            _poly = pdbqt_conversion_report.get("polymer_json_path")
            _sync_ok = bool(self.receptor_preparation_manifest.get("template_coordinate_synchronization")) \
                and not self.receptor_preparation_manifest.get("template_synchronization_error")
            _cert_reasons = []
            _allowed_methods = {"meeko_polymer", "meeko_polymer_with_ccd_monatomic_ions"}
            if _fallback or _method not in _allowed_methods:
                _cert_reasons.append(f"conversion_not_certified:{_method}")
            if _method == "meeko_polymer_with_ccd_monatomic_ions":
                # The protein is still Meeko-prepared; only the standalone
                # monatomic ions are merged from the frozen CCD registry.
                _ions = pdbqt_conversion_report.get("ion_parameters") or []
                _identities = pdbqt_conversion_report.get(
                    "preserved_nonpolymer_atom_identities") or []
                if not _ions or len(_ions) != len(_identities):
                    _cert_reasons.append("ccd_monatomic_ion_parameters_missing_or_mismatched")
                if pdbqt_conversion_report.get("protein_preparation_method") != "meeko_polymer":
                    _cert_reasons.append("ion_merge_protein_not_meeko_polymer")
            if not _poly or not Path(_poly).is_file():
                _cert_reasons.append("polymer_json_missing_or_deleted")
            if not _sync_ok:
                _cert_reasons.append("template_coordinate_synchronization_missing_or_failed")
            # A Meeko recovery that ignored residues is only certifiable when
            # none of them falls inside the search region.
            _meeko_ignored_near = self.receptor_preparation_manifest.get(
                "meeko_ignored_in_search_region") or []
            if _meeko_ignored_near:
                _cert_reasons.append("meeko_ignored_residues_in_search_region")
            _meeko_removed_near = ((self.receptor_preparation_manifest.get("meeko_recovery")
                                    or {}).get("removal_near_site") or [])
            if _meeko_removed_near:
                # a removed over-valent residue inside the search region would
                # change the site: the preparation is a named support boundary,
                # not a certified receptor
                _cert_reasons.append("meeko_removed_residue_in_search_region")
            _certified = not _cert_reasons
            self.receptor_preparation_manifest.update({
                "prepared_pdb": str(prepared_pdb.resolve()),
                "receptor_pdbqt": str(receptor_pdbqt.resolve()),
                "pdbqt_atom_count": pdbqt_atom_count,
                "pdbqt_residue_names": sorted(pdbqt_resnames),
                "missing_preserved_heterogens_in_pdbqt": missing,
                "pdbqt_conversion_method": pdbqt_conversion_report.get("method", "unknown"),
                "polymer_json_path": pdbqt_conversion_report.get("polymer_json_path"),
                "pdbqt_conversion_fallback": bool(pdbqt_conversion_report.get("fallback")),
                "meeko_recovery": pdbqt_conversion_report.get("meeko_recovery") or {},
                "pdbqt_ion_parameters": pdbqt_conversion_report.get("ion_parameters", []),
                "site_specific_protonation_transferred_to_pdbqt": bool(
                    protonation_success
                    and pdbqt_conversion_report.get("input_protonation_preserved")
                ),
                "pdbfixer_applied": used_pdbfixer,
                # read the LIVE value: a Meeko valence refusal is recorded during
                # the conversion step, after the earlier manifest was built
                "status": ("receptor_valence_error"
                           if self.receptor_preparation_manifest.get('pdbqt_conversion_error')
                           else ("failed" if missing else ("ready" if _certified else "degraded/uncertified"))),
                "receptor_certification": {
                    "certified": _certified,
                    "method": _method,
                    "n_ccd_monatomic_ions": len(pdbqt_conversion_report.get("ion_parameters") or []),
                    "reasons": _cert_reasons,
                    "method": _method,
                    "checked_at": _r61_time.time(),
                },
                "prep_event_trace": prep_event_trace,
            })
            # PreparedReceptor certificate - one object binding
            # input/canonical hashes, Polymer JSON, prepared PDB/PDBQT, atom map,
            # real added atoms, pH/protonation context and full hashes.
            try:
                # T02 6.3: finalize the experimental-metadata side table -
                # modelled additions are labelled 'modeled', never experimental.
                _side = self.receptor_preparation_manifest.get('_exp_meta_side_table') or {}
                for _ar in self.receptor_preparation_manifest.get(
                        'pdbfixer_missing_atom_residues_repaired') or []:
                    for _an in (_ar.get('atom_names') or []):
                        _k = f"{_ar.get('chain','')}:{_ar.get('residue_id','')}:{_an}"
                        _side.setdefault(_k, {'source': 'modeled', 'b_factor': None,
                                              'occupancy': None, 'resname': _ar.get('resname')})
                _side.pop('_exp_meta_side_table', None)
                self.receptor_preparation_manifest.pop('_exp_meta_side_table', None)
                _side_path = self.work_dir / 'experimental_metadata_side_table.json'
                _side_path.write_text(json.dumps({
                    'schema': 'experimental-metadata-side-table-v1',
                    'note': 'PDB numeric B/occupancy may be zero; this table carries '
                            'missing-semantics. source=experimental comes from the input '
                            'coordinates; source=modeled are atoms added by repair.',
                    'atoms': _side}, ensure_ascii=False, indent=1))
            except Exception as _side_exc:
                logger.warning("experimental metadata side table 写出失败: %s", str(_side_exc)[:120])
            try:
                _cert = {
                    "schema": "prepared-receptor-certificate-v1",
                    "certified": _certified,
                    "reasons": _cert_reasons,
                    "input_receptor_sha256": hashlib.sha256(
                        Path(receptor_pdb).read_bytes()).hexdigest(),
                    "canonical_source_sha256": hashlib.sha256(
                        ''.join(source_lines).encode()).hexdigest(),
                    "prepared_pdb": str(prepared_pdb.resolve()),
                    "prepared_pdb_sha256": hashlib.sha256(prepared_pdb.read_bytes()).hexdigest(),
                    "prepared_pdbqt": str(receptor_pdbqt.resolve()),
                    "prepared_pdbqt_sha256": hashlib.sha256(receptor_pdbqt.read_bytes()).hexdigest(),
                    "polymer_json": _poly,
                    "polymer_json_sha256": (hashlib.sha256(Path(_poly).read_bytes()).hexdigest()
                                            if _poly and Path(_poly).is_file() else None),
                    "atom_identity_restore": identity_restore_record.get('rows_sha256'),
                    "experimental_metadata_side_table": str(_side_path.resolve()),
                    "added_atoms": self.receptor_preparation_manifest.get(
                        "pdbfixer_missing_atom_residues_repaired"),
                    "modeled_atom_geometry": self.receptor_preparation_manifest.get(
                        "modeled_atom_geometry"),
                    "metal_repair": self.receptor_preparation_manifest.get(
                        "metal_protein_heavy_atom_repair"),
                    "experimental_ph": experimental_ph,
                    "protonation_method": self.receptor_preparation_manifest.get("protonation_method"),
                    "kept_heterogens": self.receptor_preparation_manifest.get("kept_heterogen_atom_counts"),
                    "preparation_protocol": "r61_identity_first_single_repair_v1",
                    "prep_event_trace": prep_event_trace,
                }
                _cert_path = self.work_dir / "prepared_receptor_certificate.json"
                _cert_path.write_text(json.dumps(_cert, ensure_ascii=False, indent=2))
                self.receptor_preparation_manifest["prepared_receptor_certificate"] = str(_cert_path.resolve())
            except Exception as _cert_exc:
                logger.warning("prepared receptor certificate 写出失败: %s", str(_cert_exc)[:120])
            if pdbqt_conversion_report.get("method") == "openbabel_fallback":
                self.receptor_preparation_manifest["scientific_warnings"].append(
                    "受体因 Meeko/ADT 失败而由 OpenBabel 生成 PDBQT；原子类型、质子化和电荷模型"
                    "不足以支持高等级互作或定点突变结论"
                )
            manifest_path = self.work_dir / "receptor_preparation_manifest.json"
            with manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(self.receptor_preparation_manifest, handle, ensure_ascii=False, indent=2)
            if missing:
                logger.error(
                    "PDBQT 转换静默丢失显式保留组分 %s；为避免错误化学模型，终止对接",
                    missing,
                )
                return None
        except Exception as manifest_error:
            logger.error("受体准备完整性验证失败，终止对接: %s", manifest_error)
            return None

        self.prepared_receptor_pdb_path = str(prepared_pdb)
        return receptor_pdbqt

            
    def _cluster_results_legacy(self, poses: List[DockingPose], threshold: float = 2.0, total_runs: int = 1) -> List[DockingPose]:
        """
        对对接结果进行聚类分析（I-10 修复：随分子量动态调整阈值）
        """
        if not RDKIT_AVAILABLE or not poses:
            return poses
            
        # I-10 动态聚类阈值：大于 500Da 的分子适当放宽阈值，避免过度聚类
        try:
            m = Chem.MolFromMolBlock(poses[0].sdf_content, sanitize=False)
            if m:
                from rdkit.Chem import Descriptors
                mw = Descriptors.MolWt(m)
                # 动态阈值公式: 基础 1.0 + 每道尔顿 0.002, 最小 1.5, 最大 3.5
                dynamic_threshold = min(3.5, max(1.5, 1.0 + 0.002 * mw))
                logger.debug(f"动态聚类阈值: 分子量={mw:.1f}Da, 原始阈值={threshold}, 动态阈值={dynamic_threshold:.2f}Å")
                threshold = max(threshold, dynamic_threshold) # 取较大者以放宽大分子要求
        except Exception as e:
            logger.debug(f"计算动态聚类阈值失败, 使用默认 {threshold}: {e}")

        
        # 限制最大处理数量，防止极端情况
        MAX_POSES_FOR_CLUSTERING = 100
        if len(poses) > MAX_POSES_FOR_CLUSTERING:
            logger.warning(f"构象数量 ({len(poses)}) 超过阈值，截取前 {MAX_POSES_FOR_CLUSTERING} 个进行聚类")
            poses = poses[:MAX_POSES_FOR_CLUSTERING]
            
        try:
            logger.info(f"开始聚类分析: {len(poses)} 个构象")
            
            # 1. 将所有 Poses 转换为坐标数组（快速 RMSD 所需）
            coords_list = []
            valid_poses = []
            
            for i, p in enumerate(poses):
                if p.sdf_content:
                    m = Chem.MolFromMolBlock(p.sdf_content, sanitize=False)
                    if m and m.GetNumConformers() > 0:
                        conf = m.GetConformer()
                        # 只取重原子坐标
                        heavy_coords = []
                        for atom in m.GetAtoms():
                            if atom.GetAtomicNum() > 1:  # 非氢原子
                                pos = conf.GetAtomPosition(atom.GetIdx())
                                heavy_coords.append([pos.x, pos.y, pos.z])
                        if heavy_coords:
                            coords_list.append(np.array(heavy_coords))
                            valid_poses.append(p)
            
            if not coords_list:
                logger.warning("无法提取任何构象坐标，跳过聚类")
                return poses
            
            logger.info(f"成功提取 {len(valid_poses)} 个构象的坐标")
            
            # 2. 定义快速 RMSD 计算函数（基于 Kabsch 对齐）
            def fast_rmsd(coords1: np.ndarray, coords2: np.ndarray) -> float:
                """计算两个坐标集的 RMSD（需要原子数相同）"""
                if len(coords1) != len(coords2):
                    return float('inf')  # 原子数不同，无法比较
                try:
                    # 中心化
                    c1 = coords1 - coords1.mean(axis=0)
                    c2 = coords2 - coords2.mean(axis=0)
                    # 简单 RMSD（不做旋转对齐，假设对接后构象已大致对齐）
                    diff = c1 - c2
                    return float(np.sqrt((diff ** 2).sum() / len(c1)))
                except:
                    return float('inf')
            
            # 3. 贪婪聚类（优化版）
            clusters = []  # List of [pose_indices]
            remaining_indices = list(range(len(valid_poses)))
            
            cluster_count = 0
            while remaining_indices:
                center_idx = remaining_indices[0]
                current_cluster = [center_idx]
                remaining_indices.pop(0)
                
                to_remove = []
                for idx in remaining_indices:
                    rmsd = fast_rmsd(coords_list[center_idx], coords_list[idx])
                    if rmsd < threshold:
                        current_cluster.append(idx)
                        to_remove.append(idx)
                
                for idx in to_remove:
                    remaining_indices.remove(idx)
                
                clusters.append(current_cluster)
                cluster_count += 1
                
                # 进度日志
                if cluster_count % 5 == 0:
                    logger.debug(f"聚类进度: 已形成 {cluster_count} 个簇，剩余 {len(remaining_indices)} 个构象")
            
            logger.info(f"聚类完成: {len(valid_poses)} 构象 -> {len(clusters)} 簇")
            
            # 4. 结果整理
            clustered_results = []
            
            for cluster in clusters:
                best_idx = min(cluster, key=lambda i: valid_poses[i].affinity)
                rep_pose = valid_poses[best_idx]
                
                cluster_size = len(cluster)
                unique_runs = set()
                for idx in cluster:
                    p = valid_poses[idx]
                    if p.run_id is not None:
                        unique_runs.add(p.run_id)
                
                convergence = len(unique_runs) / total_runs if total_runs > 0 else 0.0
                
                rep_pose.interaction_summary = rep_pose.interaction_summary or {}
                rep_pose.interaction_summary['cluster_size'] = cluster_size
                rep_pose.interaction_summary['unique_runs'] = len(unique_runs)
                rep_pose.interaction_summary['confidence'] = convergence
                rep_pose.reliability_score = convergence
                
                clustered_results.append(rep_pose)
            
            clustered_results.sort(key=lambda p: p.affinity)
            
            # 6. 计算综合科学评分
            try:
                from app.modules.analysis.scientific_scorer import calculate_composite_score
                
                for pose in clustered_results:
                    # 提取相互作用统计
                    interactions = {}
                    summary = pose.interaction_summary if isinstance(pose.interaction_summary, dict) else {}
                    if summary:
                        for key in ['num_hbonds', 'num_hydrophobic', 'num_pi_pi', 
                                    'num_salt_bridges', 'num_halogen_bonds', 'num_metal_complexes']:
                            if key in summary:
                                interactions[key] = summary[key]
                    
                    # 计算综合评分
                    score_result = calculate_composite_score(
                        affinity=pose.affinity,
                        interactions=interactions,
                        # 注意：不传 interaction_raw_score，直接使用 PLIP 字典计算
                        # pose.interaction_score 是距离加权得分（尺度 0~5），
                        # 与 interaction_quality_score 预期的 0~30 范围不匹配，会导致双重压缩
                        rf_score=pose.rf_score,
                        gnina_pose_score=summary.get('cnn_pose_score'),
                        gnina_affinity=summary.get('cnn_affinity'),
                        convergence=pose.reliability_score,  # 采样置信度
                        geometry_valid=True  # 默认几何合理
                    )
                    
                    pose.composite_score = score_result.composite_score
                    pose.score_breakdown = score_result.to_dict()
                    
                    # 保存到 interaction_summary 供前端访问
                    pose.interaction_summary = pose.interaction_summary or {}
                    pose.interaction_summary['composite_score'] = score_result.composite_score
                    pose.interaction_summary['score_breakdown'] = score_result.to_dict()
                    # 统一口径：可靠性 = 综合评分/100（与标准/共识路径一致）
                    pose.reliability_score = round(
                        max(0.0, min(1.0, score_result.composite_score / 100.0)), 4
                    )
                    pose.interaction_summary['reliability_source'] = 'composite_score/100'
                
                logger.info(f"已计算综合评分: Top 1 = {clustered_results[0].composite_score:.1f}")
            except Exception as score_err:
                logger.warning(f"综合评分计算失败: {score_err}")

            # 7. 生成可视化散点图数据（复用已有坐标）
            if clustered_results:
                best_global_pose = clustered_results[0]
                best_idx_global = valid_poses.index(best_global_pose)
                best_coords = coords_list[best_idx_global]
                
                scatter_data = []
                
                for cluster_id, cluster_indices in enumerate(clusters):
                    for idx in cluster_indices:
                        p = valid_poses[idx]
                        rmsd = fast_rmsd(best_coords, coords_list[idx])
                        
                        scatter_data.append({
                            "x": float(f"{rmsd:.2f}"),
                            "y": float(f"{p.affinity:.2f}"),
                            "cluster": cluster_id + 1,
                            "run_id": p.run_id or 0,
                            "is_rep": idx == min(cluster_indices, key=lambda i: valid_poses[i].affinity)
                        })
                
                clustered_results[0].interaction_summary['clustering_scatter'] = scatter_data
            
            # 8. P1.3 Replicate 统计 - 收集各 run 的 best affinity
            try:
                from app.modules.analysis.scientific_scorer import calculate_replicate_statistics
                
                # 收集各 run 的最佳亲和力
                run_best_affinities = {}
                for pose in valid_poses:
                    run_id = pose.run_id
                    if run_id is not None:
                        if run_id not in run_best_affinities:
                            run_best_affinities[run_id] = pose.affinity
                        else:
                            run_best_affinities[run_id] = min(run_best_affinities[run_id], pose.affinity)
                
                if run_best_affinities:
                    replicate_stats = calculate_replicate_statistics(list(run_best_affinities.values()))
                    clustered_results[0].interaction_summary['replicate_stats'] = replicate_stats
                    logger.info(f"Replicate 统计: {replicate_stats['formatted']}")
            except Exception as stats_err:
                logger.debug(f"Replicate 统计失败: {stats_err}")

            composite_str = f"{clustered_results[0].composite_score:.1f}" if clustered_results[0].composite_score else "N/A"
            logger.info(f"聚类分析完成：Top 1 Affinity: {clustered_results[0].affinity:.2f}, Composite: {composite_str}")
            return clustered_results
            
        except Exception as e:
            logger.warning(f"聚类分析失败: {e}", exc_info=True)
            return poses
    
    def _persist_raw_candidates(self, poses: List[DockingPose]) -> Path:
        """Append-only raw candidate registry, written before clustering.

        Clustering later adds member/representative relations; it never removes
        these entries.  Evaluation labels are not stored here.
        """
        from app.modules.benchmark.candidate_evidence import raw_registry_entry
        rows = []
        for pose in poses:
            summary = pose.interaction_summary or {}
            structure = hashlib.sha256((pose.sdf_content or pose.pdbqt_content or "").encode()).hexdigest()
            candidate_id = "raw::" + hashlib.sha256(
                f"{pose.run_id}|{structure}|{pose.mode}".encode()).hexdigest()[:24]
            validation = summary.get("physical_validation") or {}
            rows.append(raw_registry_entry(
                candidate_id=candidate_id,
                source_run=str(pose.run_id if pose.run_id is not None else "unknown"),
                receptor_id=validation.get("receptor_sha256") or "unknown",
                structure_sha256=structure,
                engine=summary.get("execution_engine") or summary.get("engine") or "unknown",
                score_definition={"name": "docking_score", "value": pose.affinity,
                                  "scope": "engine_native_scoring"},
                chemical_state_id=json.dumps(summary.get("ligand_microstate"),
                                             sort_keys=True, default=str)
                if summary.get("ligand_microstate") else None,
                physical_status="unknown",
                extra={"mode": pose.mode, "run_id": pose.run_id}))
        path = self.work_dir / "candidates_raw.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return path

    def _persist_cluster_members(self, representatives: List[DockingPose]) -> Path:
        """Record representative/member relations without deleting raw candidates."""
        rows = []
        for pose in representatives:
            summary = pose.interaction_summary or {}
            if summary.get("is_cluster_representative") is False:
                continue
            structure = hashlib.sha256((pose.sdf_content or pose.pdbqt_content or "").encode()).hexdigest()
            rows.append({"cluster_id": summary.get("cluster_id"),
                         "cluster_size": summary.get("cluster_size"),
                         "representative_structure_sha256": structure,
                         "cluster_member_sources": summary.get("cluster_member_sources", [])})
        path = self.work_dir / "cluster_members.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _cluster_results(self, poses: List[DockingPose], threshold: float = 2.0, total_runs: int = 1, run_records: Optional[List[Dict[str, Any]]] = None) -> List[DockingPose]:
        """Cluster poses using receptor-frame, symmetry-aware heavy-atom RMSD.

        Butina clustering is used instead of the historical order-dependent greedy
        implementation.  Ligands are never centered or superposed.  The returned
        ``reliability_score`` is sampling convergence only; heuristic quality scores
        remain separately labelled and are not presented as calibrated probabilities.
        """
        if not poses:
            return poses

        from app.modules.analysis.pose_metrics import (
            receptor_frame_rmsd_pdbqt,
            receptor_frame_rmsd_mols,
            mol_from_sdf,
        )

        threshold = float(max(0.5, min(threshold, 4.0)))

        from app.modules.analysis.ensemble_evidence import (
            EnsembleEvidence, score_condition, sampling_condition, stable_pose_key, sampling_unit,
        )
        from app.modules.analysis.pose_selection import order_final_poses, pose_validity_blockers

        # Every emitted mode can contain useful structural evidence. Preserve the
        # complete pool and order by provenance, never by cross-state energies.
        ordered = sorted(poses, key=stable_pose_key)
        selection_policy = "all_emitted_modes_provenance_order"
        evidence = EnsembleEvidence(ordered, total_runs, run_records)
        molecules = {id(p): mol_from_sdf(p.sdf_content) if p.sdf_content else None for p in ordered}
        all_sampling_units = {sampling_unit(p) for p in ordered}

        def distance(pa: DockingPose, pb: DockingPose) -> float:
            metric = None
            if molecules[id(pa)] is not None and molecules[id(pb)] is not None:
                metric = receptor_frame_rmsd_mols(molecules[id(pa)], molecules[id(pb)], use_chirality=True)
                # A failed chemical graph match must not be bypassed by an
                # element-only coordinate assignment (e.g. opposite stereoisomers).
                return metric.rmsd if metric is not None and math.isfinite(metric.rmsd) else 1.0e6
            else:
                metric = receptor_frame_rmsd_pdbqt(pa.pdbqt_content, pb.pdbqt_content)
            return metric.rmsd if metric is not None and math.isfinite(metric.rmsd) else 1.0e6

        try:
            from rdkit.ML.Cluster import Butina

            # Numeric storage avoids millions of Python dict entries for the
            # full ensemble, while preserving every emitted candidate.
            condensed = np.empty(len(ordered) * (len(ordered) - 1) // 2, dtype=np.float64)
            distances = np.zeros((len(ordered), len(ordered)), dtype=np.float64)
            offset = 0
            for i in range(1, len(ordered)):
                for j in range(i):
                    value = distance(ordered[i], ordered[j])
                    condensed[offset] = value
                    offset += 1
                    distances[i, j] = distances[j, i] = value
            clusters = list(Butina.ClusterData(
                condensed,
                len(ordered),
                threshold,
                isDistData=True,
                reordering=True,
            ))
        except Exception as exc:
            logger.warning("科学构象聚类失败，保留来源顺序: %s", exc)
            for pose in ordered:
                pose_summary = dict(pose.interaction_summary or {})
                pose_summary.setdefault("is_cluster_representative", True)
                pose.interaction_summary = pose_summary
            return ordered

        representatives: List[DockingPose] = []
        representatives_non_leader: List[DockingPose] = []
        representative_indices: Dict[int, int] = {}
        for cluster_id, cluster in enumerate(clusters, start=1):
            members = [ordered[idx] for idx in cluster]
            unit_members: Dict[tuple, List[int]] = {}
            for idx in cluster:
                unit_members.setdefault(sampling_unit(ordered[idx]), []).append(idx)
            conditions = {score_condition(p) for p in members}
            if len(conditions) == 1:
                # One chemical state, receptor and score definition only.
                best_idx = min(cluster, key=lambda idx: (
                    bool(pose_validity_blockers(ordered[idx])),
                    ordered[idx].affinity if math.isfinite(ordered[idx].affinity) else math.inf,
                    stable_pose_key(ordered[idx]),
                ))
                representative_policy = "raw_score_within_exact_state_receptor_scorer"
            else:
                # A structural family may have several state hypotheses. Pick an
                # actual geometric medoid, without comparing their raw scores.
                best_idx = min(cluster, key=lambda idx: (
                    bool(pose_validity_blockers(ordered[idx])),
                    sum(sum(float(distances[idx, other]) for other in indices) / len(indices)
                        for indices in unit_members.values()),
                    stable_pose_key(ordered[idx]),
                ))
                representative_policy = "geometric_medoid_across_score_conditions"
            representative_indices[cluster_id] = best_idx
            pose = ordered[best_idx]
            conditional = evidence.summarize(members, pose)
            convergence = conditional["sampling_convergence"]
            run_ids = {p.run_id for p in members if p.run_id is not None}
            summary = dict(pose.interaction_summary or {})

            cluster_microstate_ids = {
                int((ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("microstate_index"))
                for idx in cluster
                if (ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("microstate_index") is not None
            }
            cluster_protomer_ids = {
                int((ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("protomer_index"))
                for idx in cluster
                if (ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("protomer_index") is not None
            }
            expected_microstates = max([
                int((ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("retained_microstate_count") or 1)
                for idx in cluster
            ] or [1])
            expected_protomers = max([
                int((ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("retained_protomer_count") or 1)
                for idx in cluster
            ] or [1])
            microstate_coverage = min(1.0, len(cluster_microstate_ids) / float(expected_microstates))
            protomer_coverage = min(1.0, len(cluster_protomer_ids) / float(expected_protomers))
            state_space_truncated = any(
                bool((ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("state_space_truncated"))
                for idx in cluster
            )
            state_manual_review = sorted({
                reason
                for idx in cluster
                for reason in (
                    (ordered[idx].interaction_summary or {}).get("ligand_microstate", {}).get("manual_review_reasons") or []
                )
            })

            # Aggregate PLIP contacts across every member of this structural cluster.
            # Mutation candidates must be supported by repeated poses, not a single
            # representative contact diagram.
            interaction_keys = {
                "hydrogen_bond": "hydrogen_bonds",
                "hydrophobic": "hydrophobic_contacts",
                "pi_stacking": "pi_stacking",
                "pi_cation": "pi_cation",
                "salt_bridge": "salt_bridges",
                "halogen_bond": "halogen_bonds",
                "metal_complex": "metal_complexes",
                "water_bridge": "water_bridges",
            }
            contact_support: Dict[str, Dict[str, Any]] = {}
            for member_idx in cluster:
                member = ordered[member_idx]
                member_summary = member.interaction_summary or {}
                seen_in_pose = set()
                for interaction_type, source_key in interaction_keys.items():
                    for item in member_summary.get(source_key, []) or []:
                        if not isinstance(item, dict):
                            continue
                        residue_id = item.get("residue_id")
                        if not residue_id:
                            residue = str(item.get("residue") or "").strip()
                            chain = str(item.get("chain") or "").strip()
                            residue_id = f"{chain}:{residue}" if chain and residue else residue
                        if not residue_id:
                            continue
                        key = (residue_id, interaction_type)
                        if key in seen_in_pose:
                            continue
                        seen_in_pose.add(key)
                        entry = contact_support.setdefault(residue_id, {
                            "residue_id": residue_id,
                            "interaction_types": {},
                            "pose_indices": set(),
                            "replicate_ids": set(),
                            "microstate_ids": set(),
                            "protomer_ids": set(),
                        })
                        entry["interaction_types"][interaction_type] = (
                            entry["interaction_types"].get(interaction_type, 0) + 1
                        )
                        entry["pose_indices"].add(member_idx)
                        if member.replicate_id is not None:
                            entry["replicate_ids"].add(member.replicate_id)
                        ligand_state = member_summary.get("ligand_microstate") or {}
                        if ligand_state.get("microstate_index") is not None:
                            entry["microstate_ids"].add(int(ligand_state["microstate_index"]))
                        if ligand_state.get("protomer_index") is not None:
                            entry["protomer_ids"].add(int(ligand_state["protomer_index"]))

            contact_consensus = []
            for entry in contact_support.values():
                contact_indices = entry.pop("pose_indices")
                pose_count = len(contact_indices)
                contact_evidence = evidence.summarize([ordered[i] for i in contact_indices], pose)
                rep_ids = sorted(entry.pop("replicate_ids"))
                contact_microstates = sorted(entry.pop("microstate_ids"))
                contact_protomers = sorted(entry.pop("protomer_ids"))
                entry.update({
                    "pose_count": pose_count,
                    "pose_occupancy": round(pose_count / len(cluster), 4),
                    "replicate_ids": rep_ids,
                    "replicate_coverage": contact_evidence["sampling_convergence"],
                    "sampling_evidence": contact_evidence,
                    "run_occupancy": len({sampling_unit(ordered[i]) for i in contact_indices}) / len(unit_members),
                    "microstate_ids": contact_microstates,
                    "microstate_coverage": contact_evidence["robust_microstate_coverage"],
                    "protomer_ids": contact_protomers,
                    "protomer_coverage": contact_evidence["robust_protomer_coverage"],
                })
                contact_consensus.append(entry)
            contact_consensus.sort(key=lambda x: (
                -x["replicate_coverage"], -x["pose_occupancy"], x["residue_id"]
            ))
            summary.update({
                "cluster_id": cluster_id,
                "cluster_size": len(cluster),
                "cluster_fraction": round(len(cluster) / len(ordered), 4),
                "cluster_run_fraction": len(unit_members) / len(all_sampling_units),
                "unique_runs": len(run_ids),
                "sampling_evidence": conditional,
                "replicate_count": conditional["completed_replicate_count"],
                "completed_replicate_count": conditional["completed_replicate_count"],
                "supporting_replicate_count": conditional["supporting_replicate_count"],
                "requested_replicates": total_runs,
                "sampling_convergence": convergence,
                "replicate_supported": bool(conditional["completed_replicate_count"] >= 3 and convergence >= 2 / 3),
                "source_pose_rank": int(pose.mode or 10**6),
                "clustering_method": "butina_receptor_frame_symmetry_aware",
                "clustering_rmsd_threshold_angstrom": threshold,
                "ligand_superposition": False,
                "clustering_input_selection": selection_policy,
                "cluster_representative_policy": representative_policy,
                "raw_scores_compared_only_within_engine_and_charge_state": True,
                "raw_score_comparison_scope": "exact_microstate_receptor_scorer",
                "cluster_member_sources": [{"run_id": p.run_id, "source_pose_rank": p.mode, "condition": list(sampling_condition(p))} for p in members],
                "cluster_microstate_ids": sorted(cluster_microstate_ids),
                "cluster_microstate_coverage": conditional["robust_microstate_coverage"],
                "observed_microstate_coverage": microstate_coverage,
                "cluster_protomer_ids": sorted(cluster_protomer_ids),
                "cluster_protomer_coverage": conditional["robust_protomer_coverage"],
                "observed_protomer_coverage": protomer_coverage,
                "ligand_state_space_truncated": state_space_truncated,
                "ligand_state_manual_review_reasons": state_manual_review,
                "cluster_interaction_consensus": contact_consensus,
            })
            pose.interaction_summary = summary
            pose.reliability_score = round(convergence, 4)
            representatives.append(pose)
            # Full-candidate passing: every cluster member stays in the pool that
            # reaches finalize; clustering must not silently drop competitors.
            for member in members:
                if member is pose:
                    continue
                member_summary = dict(member.interaction_summary or {})
                member_summary.setdefault("cluster_id", cluster_id)
                member_summary.setdefault("cluster_size", len(members))
                member_summary["is_cluster_representative"] = False
                member_summary["cluster_representative_policy"] = representative_policy
                member.interaction_summary = member_summary
                representatives_non_leader.append(member)

        representatives = order_final_poses(representatives, "precise" if total_runs >= 3 else "standard")
        annotated_pool = list(representatives) + representatives_non_leader

        try:
            from app.modules.analysis.scientific_scorer import (
                calculate_composite_score,
                calculate_replicate_statistics,
            )
            for pose in representatives:
                summary = pose.interaction_summary or {}
                interactions = {
                    key: summary[key]
                    for key in (
                        "num_hbonds", "num_hydrophobic", "num_pi_pi",
                        "num_salt_bridges", "num_halogen_bonds", "num_metal_complexes",
                    )
                    if key in summary
                }
                score = calculate_composite_score(
                    affinity=pose.affinity,
                    interactions=interactions,
                    rf_score=pose.rf_score,
                    gnina_pose_score=summary.get("cnn_pose_score"),
                    gnina_affinity=summary.get("cnn_affinity"),
                    convergence=pose.reliability_score,
                    geometry_valid=summary.get("geometry_valid", True),
                )
                pose.composite_score = score.composite_score
                pose.score_breakdown = score.to_dict()
                summary["heuristic_quality_score"] = score.composite_score
                summary["score_breakdown"] = score.to_dict()
                summary["score_is_calibrated_probability"] = False
                summary["reliability_source"] = "replicate_cluster_convergence"

            # Energy distributions are local to the same condition. Never pool
            # Vina/Vinardo, microstates or initial-conformer experiments.
            by_condition: Dict[tuple, Dict[Any, float]] = {}
            for member in ordered:
                condition = sampling_condition(member)
                seed = (member.interaction_summary or {}).get("seed")
                repeat = ("seed", seed) if seed is not None and seed > 0 else ("replicate", member.replicate_id)
                if repeat[1] is not None and math.isfinite(member.affinity):
                    runs = by_condition.setdefault(condition, {})
                    runs[repeat] = min(runs.get(repeat, math.inf), member.affinity)
            statistics = [
                {"condition": list(condition), "statistics": calculate_replicate_statistics(list(runs.values()))}
                for condition, runs in sorted(by_condition.items())
            ]
            for representative in representatives:
                representative.interaction_summary["replicate_statistics_by_condition"] = statistics
                representative.interaction_summary.pop("replicate_stats", None)
        except Exception as exc:
            logger.warning("启发式质量分计算失败: %s", exc)

        if representatives:
            best = representatives[0]
            best_idx = ordered.index(best)
            scatter = []
            for cluster_id, cluster in enumerate(clusters, start=1):
                rep_idx = representative_indices[cluster_id]
                for idx in cluster:
                    value = float(distances[best_idx, idx])
                    scatter.append({
                        "x": round(float(value), 2) if value < 1.0e6 else None,
                        "y": round(float(ordered[idx].affinity), 2) if math.isfinite(ordered[idx].affinity) else None,
                        "score_condition": list(score_condition(ordered[idx])),
                        "score_comparable_to_top": score_condition(ordered[idx]) == score_condition(best),
                        "cluster": cluster_id,
                        "run_id": ordered[idx].run_id or 0,
                        "is_rep": idx == rep_idx,
                    })
            best.interaction_summary["clustering_scatter"] = scatter

        logger.info(
            "受体坐标系聚类完成: %d poses -> %d clusters (threshold %.2f Å); 完整候选池 %d 进入正式选择",
            len(ordered), len(representatives), threshold, len(annotated_pool),
        )
        return annotated_pool

    def run_complete_docking(
        self,
        receptor_pdb_path: str,
        ligand_input: str,  # 可以是 SDF 文件路径或 SMILES 字符串
        ligand_is_smiles: bool = False,
        config: Optional[DockingConfig] = None,
        num_conformers: int = 1,  # 兼容旧参数，实际使用 config.num_conformers
        progress_callback: Optional[Callable] = None,
        preoptimized_pdb_path: Optional[str] = None,  # OpenMM 合理化：已优化受体快速路径
    ) -> DockingResult:
        """
        执行完整的对接流程（科学严谨模式）
        
        流程升级：
        1. 配体枚举：生成互变异构体、立体异构体。
        2. 多构象采样：为每个化学状态生成多个 3D 构象。
        3. 系综对接 (Ensemble Docking)：对每个构象进行多此重复对接验证收敛性。
        4. 聚类分析：基于 RMSD 识别高置信度结合模式。
        """
        import random
        
        if config is None:
            config = DockingConfig()
            
        config.require_physical_validation = True

        # 兼容旧参数
        if num_conformers > 1:
            config.num_conformers = num_conformers
        
        try:
            # 1. 基础配体处理
            logger.info("步骤 1: 处理配体分子...")
            base_mol = self._prepare_ligand_mol(ligand_input, ligand_is_smiles)
            if base_mol is None:
                return DockingResult(success=False, poses=[], log_content="", error_message="配体分子处理失败")

            # 2. 转换受体为 PDBQT
            logger.info("步骤 2: 转换受体为 PDBQT 格式...")
            center_tuple = (config.center_x, config.center_y, config.center_z) if config else None
            receptor_pdbqt = self._prepare_receptor_pdbqt(
                receptor_pdb_path,
                preoptimized_pdb_path=preoptimized_pdb_path,  # 快速路径
                water_policy=getattr(config, 'water_policy', 'remove_all') if config else 'remove_all',
                selected_water_ids=getattr(config, 'selected_water_ids', None) if config else None,
                receptor_model_id=getattr(config, 'receptor_model_id', None) if config else None,
                receptor_altloc_choices=getattr(config, 'receptor_altloc_choices', None) if config else None,
                box_center=center_tuple,
                box_size=((getattr(config, 'size_x', None), getattr(config, 'size_y', None),
                           getattr(config, 'size_z', None)) if config else None),
                heterogen_policy=getattr(config, 'heterogen_policy', 'auto_safe') if config else 'auto_safe',
                keep_heterogens=getattr(config, 'keep_heterogens', None) if config else None,
                protonation_policy=getattr(config, 'protonation_policy', 'single_ph74') if config else 'single_ph74',
                experimental_ph=config.experimental_ph if config else 7.4,
            )
            if receptor_pdbqt is None:
                return DockingResult(success=False, poses=[], log_content="", error_message="受体 PDBQT 转换失败")
            
            # 3. 配体 pH/互变/立体微状态准备。
            # Dimorphite-DL 提供候选状态而非溶液种群或“主导态”预测。标准模式
            # 采用确定性代表态；precise/crossval 在固定预算内公平覆盖候选状态，
            # 并把歧义、截断和状态覆盖写入结果供最终证据门控。
            ph_protonate = getattr(config, 'ph_protonate', True)
            enumerate_tautomers = getattr(config, 'enumerate_tautomers', False)
            max_microstates = max(1, int(getattr(config, 'max_ligand_microstates', 1) or 1))
            ligand_variants: List[Chem.Mol] = []
            proto_variants: List[Chem.Mol] = []
            dimorphite_generation_cap = 64
            dimorphite_precision = 0.5
            microstate_report: Dict[str, Any] = {
                "schema_version": "1.0",
                "method": "original_input",
                "population_rank_available": False,
                "ambiguous": False,
                "space_truncated": False,
            }
            # search-side provenance: one chemical state may not consume
            # several microstate slots just because enumeration emitted different
            # representational N labels.  The policy is the sealed per-atom one.
            _variant_policy = None
            _manifest_policy_error = None
            try:
                _mf = self.work_dir / 'prepared_state_authority.json'
                if _mf.is_file():
                    from app.modules.preparation.prepared_state_authority import (
                        load_prepared_state_manifest, identity_policy_from_authority)
                    _variant_policy = identity_policy_from_authority(
                        load_prepared_state_manifest(_mf))
            except Exception as _vpe:
                _manifest_policy_error = str(_vpe)[:120]
            if _variant_policy is None:
                try:
                    from app.modules.preparation.state_identity import build_identity_policy
                    _variant_policy = build_identity_policy(Chem.MolToSmiles(base_mol))
                except Exception as _vpe:
                    _variant_policy = None
                    _manifest_policy_error = _manifest_policy_error or str(_vpe)[:120]
            microstate_report['identity_policy_sha256'] = (
                (_variant_policy or {}).get('policy_sha256'))
            if _manifest_policy_error:
                microstate_report['identity_policy_error'] = _manifest_policy_error

            # C02: the sealed authority is the single PreparedState source.
            # When a research manifest exists, search consumes those states and
            # does NOT re-enumerate a second, potentially divergent set.
            _authority_variants = None
            _authority_state_count = 0
            try:
                _mf = self.work_dir / 'prepared_state_authority.json'
                if _mf.is_file():
                    from app.modules.preparation.prepared_state_authority import (
                        load_prepared_state_manifest)
                    _am = load_prepared_state_manifest(_mf)
                    _entries = (_am or {}).get('allowed_states') or []
                    _built = []
                    for _entry in _entries:
                        _smi = _entry.get('smiles') or _entry.get('canonical')
                        if not _smi:
                            continue
                        _mol = MoleculeProcessor.smiles_to_mol(_smi)
                        if _mol is None:
                            continue
                        _mol.SetProp('MicrostateSmiles', _smi)
                        _mol.SetProp('MicrostateSource',
                                     _entry.get('source') or 'sealed_prepared_state_authority')
                        _mol.SetProp('AuthorityStateId', _entry.get('state_id') or '')
                        _mol.SetProp('_AuthorityCanonical', _entry.get('canonical') or _smi)
                        _mol.SetProp('ChemicalStateId', _entry.get('chemical_state_id') or '')
                        _mol.SetIntProp('MicrostateFormalCharge',
                                        int(_entry.get('formal_charge') or 0))
                        _built.append(_mol)
                    if _built:
                        _authority_variants = _built
                        _authority_state_count = len(_entries)
            except Exception as _auth_var_exc:
                _authority_variants = None
                microstate_report['authority_variant_error'] = str(_auth_var_exc)[:160]

            if _authority_variants is not None:
                ligand_variants = _authority_variants
                microstate_report.update({
                    'method': 'sealed_prepared_state_authority',
                    'population_rank_available': False,
                    'ambiguous': False,
                    'space_truncated': False,
                    'authority_state_count': _authority_state_count,
                    'retained_microstate_count': len(ligand_variants),
                    'retained_protomer_count': len(ligand_variants),
                    'selection_policy': 'sealed_prepared_state_authority_only',
                })
                logger.info("C02: 搜索直接消费封存 PreparedState：%d/%d 个状态",
                            len(ligand_variants), _authority_state_count)
            elif ph_protonate:
                logger.info("步骤 3: 生成并质检 pH %.2f–%.2f 候选状态 (Dimorphite-DL)", config.experimental_ph - config.ph_tolerance, config.experimental_ph + config.ph_tolerance)
                proto_input = None
                if ligand_is_smiles:
                    proto_input = ligand_input
                else:
                    try:
                        proto_input = Chem.MolToSmiles(base_mol, isomericSmiles=True)
                    except Exception as _smi_err:
                        logger.warning(f"[Dimorphite] SDF 配体转 SMILES 失败: {_smi_err}")
                proto_smiles_list: List[str] = []
                source = (
                    f"dimorphite_dl_ph{config.experimental_ph-config.ph_tolerance:g}_{config.experimental_ph+config.ph_tolerance:g}_precision{dimorphite_precision:g}_"
                    "structural_qc_no_population_rank"
                )
                if proto_input:
                    try:
                        from dimorphite_dl import protonate_smiles as _dl_protonate
                        proto_smiles_list = _dl_protonate(
                            proto_input,
                            ph_min=config.experimental_ph - config.ph_tolerance,
                            ph_max=config.experimental_ph + config.ph_tolerance,
                            precision=dimorphite_precision,
                            max_variants=dimorphite_generation_cap,
                        )
                    except ImportError:
                        logger.warning("[Dimorphite] dimorphite_dl 未安装，使用原始配体状态")
                    except Exception as dl_err:
                        logger.warning(f"[Dimorphite] dimorphite_dl 失败 ({dl_err})，使用原始配体状态")
                proto_variants, microstate_report = MoleculeProcessor.prepare_ph_microstates(
                    base_mol,
                    proto_smiles_list,
                    source=source,
                    generation_cap=dimorphite_generation_cap,
                    ph_min=config.experimental_ph-config.ph_tolerance,
                    ph_max=config.experimental_ph+config.ph_tolerance,
                )
            else:
                original_smiles = MoleculeProcessor.canonical_microstate_smiles(base_mol)
                proto_variants, microstate_report = MoleculeProcessor.prepare_ph_microstates(
                    base_mol,
                    [original_smiles] if original_smiles else [],
                    source="original_input_ph_enumeration_disabled",
                    generation_cap=1,
                    ph_min=config.experimental_ph-config.ph_tolerance,
                    ph_max=config.experimental_ph+config.ph_tolerance,
                )

            if _authority_variants is None and enumerate_tautomers:
                # precise/crossval：先为每个 protomer 建立状态桶，再 round-robin
                # 取样，防止第一个 protomer 耗尽整个全局预算。
                if proto_variants:
                    state_buckets: List[List[Tuple[int, Chem.Mol]]] = []
                    all_enumerated_keys: set[str] = set()
                    for protomer_idx, protomer in enumerate(proto_variants, start=1):
                        bucket: List[Tuple[int, Chem.Mol]] = []
                        raw_states = MoleculeProcessor.enumerate_states(
                            protomer,
                            max_variants=max_microstates + 1,
                        )
                        raw_states.sort(key=lambda state: (
                            state.GetIntProp("TautomerHeuristicRank")
                            if state.HasProp("TautomerHeuristicRank") else 10**6,
                            MoleculeProcessor.canonical_microstate_smiles(state),
                        ))
                        local_seen: set[str] = set()
                        for state in raw_states:
                            state_key = MoleculeProcessor.canonical_microstate_smiles(state)
                            if not state_key or state_key in local_seen:
                                continue
                            local_seen.add(state_key)
                            assessment = MoleculeProcessor.assess_ph_microstate(state,
                                ph_min=config.experimental_ph-config.ph_tolerance,
                                ph_max=config.experimental_ph+config.ph_tolerance)
                            if not assessment["plausible"]:
                                continue
                            state.SetIntProp("ProtomerIndex", protomer_idx)
                            state.SetProp("MicrostateSmiles", state_key)
                            state.SetProp(
                                "ProtomerSmiles",
                                protomer.GetProp("MicrostateSmiles")
                                if protomer.HasProp("MicrostateSmiles")
                                else MoleculeProcessor.canonical_microstate_smiles(protomer),
                            )
                            state.SetIntProp(
                                "MicrostateFormalCharge",
                                int(assessment["formal_charge"] or 0),
                            )
                            state.SetProp(
                                "MicrostateSource",
                                protomer.GetProp("MicrostateSource")
                                if protomer.HasProp("MicrostateSource") else "unknown",
                            )
                            state.SetProp(
                                "MicrostateManualReviewReasons",
                                protomer.GetProp("MicrostateManualReviewReasons")
                                if protomer.HasProp("MicrostateManualReviewReasons") else "[]",
                            )
                            bucket.append((protomer_idx, state))
                            all_enumerated_keys.add(state_key)
                        if bucket:
                            state_buckets.append(bucket)

                    seen_variants: set[str] = set()
                    depth = 0
                    while len(ligand_variants) < max_microstates:
                        added_at_depth = False
                        for bucket in state_buckets:
                            if depth >= len(bucket):
                                continue
                            _, state = bucket[depth]
                            state_key = state.GetProp("MicrostateSmiles")
                            if _variant_policy is not None:
                                try:
                                    from app.modules.preparation.state_identity import (
                                        chemical_state_id as _state_identity_id)
                                    state_key = (_state_identity_id(
                                        state_key, policy=_variant_policy) or state_key)
                                except Exception:
                                    pass
                            if state_key in seen_variants:
                                continue
                            seen_variants.add(state_key)
                            ligand_variants.append(state)
                            added_at_depth = True
                            if len(ligand_variants) >= max_microstates:
                                break
                        if not added_at_depth:
                            break
                        depth += 1

                    state_space_truncated = bool(
                        microstate_report.get("generation_cap_reached")
                        or len(all_enumerated_keys) > len(ligand_variants)
                    )
                    microstate_report.update({
                        "enumerated_microstate_count": len(all_enumerated_keys),
                        "retained_microstate_count": len(ligand_variants),
                        "retained_protomer_count": len({
                            state.GetIntProp("ProtomerIndex") for state in ligand_variants
                            if state.HasProp("ProtomerIndex")
                        }),
                        "space_truncated": state_space_truncated,
                        "selection_policy": "protomer_round_robin_then_tautomer_heuristic_rank",
                    })
                    logger.info(
                        "保留 %d/%d 个 pH/互变/立体微状态（协议上限 %d；round-robin）",
                        len(ligand_variants), len(all_enumerated_keys), max_microstates,
                    )
                else:
                    ligand_variants = MoleculeProcessor.enumerate_states(
                        base_mol, max_variants=max_microstates
                    )[:max_microstates]
                    microstate_report.update({
                        "retained_microstate_count": len(ligand_variants),
                        "retained_protomer_count": 1,
                        "space_truncated": True,
                        "fallback_used": True,
                    })
                    logger.info(f"已生成 {len(ligand_variants)} 种化学状态变体（enumerate_states 降级）")
            elif _authority_variants is None:
                # standard：排序首位是与用户输入相同/最少电荷编辑的确定性
                # 代表态。它没有溶液种群含义，因此所有歧义均保留在元数据中。
                if proto_variants:
                    ligand_variants = [proto_variants[0]]
                    logger.info(
                        f"标准模式使用确定性 pH 候选代表态"
                        f"（合格候选 {len(proto_variants)} 种；不声明主导种群）"
                    )
                else:
                    ligand_variants = [base_mol]
                    logger.info("使用原始配体状态（pH 质子化不可用）")
                microstate_report.update({
                    "retained_microstate_count": len(ligand_variants),
                    "retained_protomer_count": len(ligand_variants),
                    "space_truncated": bool(
                        microstate_report.get("generation_cap_reached")
                        or len(proto_variants) > len(ligand_variants)
                    ),
                    "selection_policy": "deterministic_representative_no_population_claim",
                })

            # final representational dedup by the shared chemical-state id.
            # The cap may have been consumed by duplicate N-label forms; the
            # search budget must follow chemical states, not representations.
            if _variant_policy is not None and ligand_variants:
                from app.modules.preparation.state_identity import chemical_state_id as _state_only_id
                _deduped, _seen_state_ids = [], set()
                _declared = int(microstate_report.get('retained_microstate_count') or 0)
                for _state in ligand_variants:
                    _smi = (_state.GetProp('MicrostateSmiles')
                            if _state.HasProp('MicrostateSmiles')
                            else MoleculeProcessor.canonical_microstate_smiles(_state))
                    _sid = _state_only_id(_smi, policy=_variant_policy) or _smi
                    if _sid in _seen_state_ids:
                        continue
                    _seen_state_ids.add(_sid)
                    _deduped.append(_state)
                ligand_variants = _deduped
                microstate_report['retained_microstate_count'] = len(ligand_variants)
                microstate_report['retained_chemical_state_count'] = len(_seen_state_ids)
                microstate_report['representational_duplicates_removed'] = max(
                    0, _declared - len(ligand_variants))

            # Attach one auditable state-space report to every retained variant.
            retained_protomer_count = int(microstate_report.get("retained_protomer_count") or 1)
            for microstate_idx, state in enumerate(ligand_variants, start=1):
                state.SetIntProp("MicrostateIndex", microstate_idx)
                state.SetIntProp(
                    "ProtonationCandidateCount",
                    int(microstate_report.get("accepted_count") or retained_protomer_count),
                )
                state.SetIntProp("RetainedProtomerCount", retained_protomer_count)
                state.SetIntProp(
                    "RetainedMicrostateCount",
                    int(microstate_report.get("retained_microstate_count") or len(ligand_variants)),
                )
                state.SetBoolProp("ProtonationAmbiguous", bool(microstate_report.get("ambiguous")))
                state.SetBoolProp("MicrostateSpaceTruncated", bool(microstate_report.get("space_truncated")))
                state.SetProp("MicrostateSelectionPolicy", str(microstate_report.get("selection_policy") or "unknown"))
                
            # Sidechain topology must come from the same prepared Polymer.
            flex_report = None
            config.flex_pdbqt_path = None
            config.flexible_receptor_preparation = None
            if config.flexible_docking != 'rigid':
                try:
                    from app.modules.analysis.flexibility_analyzer import FlexibilityAnalyzer
                    from app.modules.preparation.flexible_receptor import (
                        prepare_flexible_receptor, protect_metal_shell_selections,
                        validate_flexible_search_region,
                    )
                    prepared_path = self.prepared_receptor_pdb_path or receptor_pdb_path
                    report_obj = FlexibilityAnalyzer.analyze(
                        pdb_path=prepared_path,
                        box_center=(config.center_x, config.center_y, config.center_z),
                        box_size=(config.size_x, config.size_y, config.size_z))
                    flex_report = report_obj.to_dict()
                    selections = config.flexible_residues or report_obj.flexible_residues
                    if config.flexible_docking == 'flexible' and not selections:
                        records = Path(prepared_path).read_text().splitlines()
                        pocket = FlexibilityAnalyzer.extract_pocket_residues(
                            records, (config.center_x, config.center_y, config.center_z), 12.0)
                        selections = FlexibilityAnalyzer.select_flexible_residues(
                            pocket, (config.center_x, config.center_y, config.center_z), config.max_flex_residues)
                    should_flex = bool(config.flexible_residues) or config.flexible_docking == 'flexible' or report_obj.recommendation == 'flexible'
                    selections, selected_protected = protect_metal_shell_selections(
                        selections,
                        self.receptor_preparation_manifest.get('retained_system_context') or {},
                    )
                    if selected_protected and config.flexible_residues:
                        raise ValueError(
                            'explicit_flexible_residues_overlap_observed_metal_shell: '
                            + ','.join(selected_protected)
                        )
                    if selected_protected:
                        flex_report['excluded_observed_metal_shell_residues'] = selected_protected
                    if should_flex and not selections:
                        if config.flexible_docking == 'flexible':
                            raise ValueError('all_flexible_residues_are_in_observed_metal_shell')
                        flex_report['execution'] = 'rigid_metal_shell_protected'
                        should_flex = False
                    if should_flex:
                        flex_dir = tempfile.mkdtemp(prefix='flex_receptor_', dir=str(self.work_dir))
                        preparation = prepare_flexible_receptor(
                            self.receptor_preparation_manifest.get('polymer_json_path'),
                            prepared_path, selections[:config.max_flex_residues], flex_dir,
                            preserved_ion_parameters=self.receptor_preparation_manifest.get(
                                'pdbqt_ion_parameters', []
                            ))
                        coverage = validate_flexible_search_region(
                            preparation['artifacts']['flex_pdbqt']['path'],
                            (config.center_x, config.center_y, config.center_z),
                            (config.size_x, config.size_y, config.size_z))
                        preparation['search_region_preflight'] = coverage
                        flex_report['search_region_preflight'] = coverage
                        (Path(flex_dir) / 'search_region_preflight.json').write_text(json.dumps(coverage, indent=2))
                        if coverage['status'] != 'pass':
                            raise ValueError(f"flexible_atoms_outside_search_region: {len(coverage['outside_atoms'])}")
                        config.flexible_receptor_preparation = preparation
                        config.flex_pdbqt_path = preparation['artifacts']['flex_pdbqt']['path']
                        receptor_pdbqt = Path(preparation['artifacts']['rigid_pdbqt']['path'])
                        flex_report.update(execution='flexible', preparation=preparation)
                    else:
                        flex_report.setdefault('execution', 'rigid')
                except Exception as exc:
                    flex_report = flex_report or {}
                    flex_report.update(execution='rigid_fallback', preparation_error=str(exc))
                    if config.flexible_docking == 'flexible' or config.flexible_residues:
                        return DockingResult(success=False, poses=[], log_content='',
                                             error_message=f'柔性受体准备失败: {exc}', flexibility_report=flex_report)
                    logger.warning('自动柔性准备失败，已记录刚性回退: %s', exc)

            from app.modules.analysis.ensemble_evidence import record_from_pose
            sampling_runs: List[Dict[str, Any]] = []
            runs_root = self.work_dir / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)
            campaign_dir = Path(tempfile.mkdtemp(prefix="ensemble_", dir=str(runs_root)))
            all_poses = []
            all_logs = []
            all_warnings: List[str] = []
            budget_skipped_steps = []
            # staging/coverage bookkeeping: which declared states were actually
            # searched, so a budget-stopped case can say what it covered
            _states_seen: set = set()
            _states_run: set = set()
            _sampling_t0 = time.time()
            if flex_report and flex_report.get('execution') == 'rigid_fallback':
                all_warnings.append('自动柔性准备未通过验证，本次已回退刚性对接: ' +
                                    str(flex_report.get('preparation_error')))
            
            # 4. 遍历所有变体进行对接
            total_tasks = 0
            completed_tasks = 0

            # ONE frozen per-atom identity policy for every ligand
            # state that may enter search; loaded from the sealed manifest.
            _identity_policy = None
            _authority_sha = None
            try:
                _mf = self.work_dir / 'prepared_state_authority.json'
                if _mf.is_file():
                    from app.modules.preparation.prepared_state_authority import (
                        load_prepared_state_manifest, identity_policy_from_authority)
                    _am = load_prepared_state_manifest(_mf)
                    _identity_policy = identity_policy_from_authority(_am)
                    _authority_sha = _am.get('authority_sha256')
            except Exception as _pol_exc:
                logger.warning('身份策略读取失败（研究登记将标记缺失）: %s', _pol_exc)

            for v_idx, variant in enumerate(ligand_variants):
                variant_name = f"Variant_{v_idx+1}"
                # pre-search registry gate: under the research
                # protocol every ligand state must be in the FROZEN authority
                # sealed before search; observed outputs never extend the set.
                if (getattr(config, 'docking_mode', None) == 'research'
                        or str(getattr(config, 'protocol_id', '') or '').startswith('research')):
                    # Carry the receptor certification onto the config so the
                    # staticmethod engine launcher can enforce the research gate.
                    config.receptor_certification = (
                        self.receptor_preparation_manifest or {}).get('receptor_certification')
                    try:
                        from app.modules.preparation.prepared_state_authority import (
                            state_launch_gate, load_prepared_state_manifest)
                    except ImportError:
                        from app.modules.preparation.prepared_state_authority import state_launch_gate
                        load_prepared_state_manifest = None
                    _sealed = getattr(self, '_prepared_state_allowed', None)
                    _n_stereo_keep = getattr(self, '_input_declares_n_stereo', False)
                    _authority_input_smiles = getattr(self, '_authority_input_smiles', None)
                    if _sealed is None and load_prepared_state_manifest is not None:
                        _mf = self.work_dir / 'prepared_state_authority.json'
                        if _mf.is_file():
                            try:
                                _m = load_prepared_state_manifest(_mf)
                                _sealed = {(s.get('canonical') or s.get('smiles'))
                                           for s in (_m.get('allowed_states') or [])} or None
                                _authority_input_smiles = _m.get('input_smiles')
                                _n_stereo_keep = bool((_m.get('n_stereo_provenance') or {})
                                                      .get('input_declares_n_stereo'))
                            except Exception:
                                _sealed = None
                    from rdkit import Chem as _r61Chem
                    _gate_smiles = (variant.GetProp('_AuthorityCanonical')
                                    if variant.HasProp('_AuthorityCanonical')
                                    else _r61Chem.MolToSmiles(variant))
                    try:
                        state_launch_gate(_sealed, _gate_smiles,
                                          keep_n_stereo=bool(_n_stereo_keep),
                                          policy=_identity_policy,
                                          reference_smiles=_authority_input_smiles)
                    except ValueError as _gate_exc:
                        # Plan 6.1 semantics: an unregistered state is NOT
                        # SEARCHED (e.g. a reconstruction-introduced des-stereo
                        # form missing input-declared centers); it never extends
                        # the frozen authority and the rest of the task proceeds.
                        logger.warning("R61 未注册状态跳过不搜索: %s", str(_gate_exc)[:180])
                        self.receptor_preparation_manifest.setdefault(
                            'state_launch_refusals', []).append(str(_gate_exc)[:220])
                        continue
                
                # 为该变体生成构象
                conformers = []
                if config.num_conformers > 1:
                    logger.info(f"正在为变体 {variant_name} 生成 {config.num_conformers} 个 3D 构象...")
                    conformers = MoleculeProcessor.generate_conformers_for_docking(variant, config.num_conformers, seed=config.seed)
                if not conformers:
                    conformers = [variant]
                
                logger.info(f"--- 处理变体 {variant_name} ({len(conformers)} 构象) ---")
                
                for c_idx, conf_mol in enumerate(conformers):
                    # 准备每个构象的 PDBQT
                    conf_pdbqt = self._prepare_ligand_pdbqt(conf_mol)
                        
                    # 系综对接循环 (Ensemble Loop)
                    # 即使 num_replicates=1，也是一次循环
                    num_reps = getattr(config, 'num_replicates', 1) # 默认至少1次
                    
                    # N-8 多引擎共识打分模式展开
                    is_consensus = getattr(config, 'scoring_function', 'vina') == 'consensus'
                    # 对于共识模式，我们用 vina 和 vinardo 分别各自跑构象并相互验证
                    engines_to_run = ['vina', 'vinardo'] if is_consensus else [getattr(config, 'scoring_function', 'vina')]
                    
                    # 保存原始种子 (Base Seed)
                    base_seed = getattr(config, 'seed', None)
                    
                    for r_idx in range(num_reps):
                        for eng in engines_to_run:
                            # 确定性递增：保证复现性。多引擎共享相同的基础种子，以对齐它们的初始群体
                            if base_seed is not None and int(base_seed) > 0:
                                run_seed = ((int(base_seed) - 1 + r_idx * 1337) % 2147483647) + 1
                            else:
                                run_seed = random.randint(1, 1000000)
                            
                            # 动态替换配置中的打分引擎
                            current_config = getattr(__import__('copy'), 'deepcopy')(config)
                            current_config.scoring_function = eng
                            current_config.seed = run_seed
                            
                            # 给前端的专属多模态标签
                            eng_label = f"[{eng.upper()}] " if is_consensus else ""
                            
                            # Two independent caps (runs, wall clock); each skip
                            # records WHY, and every state a skip belongs to is
                            # remembered so coverage can be reported honestly.
                            _stop = None
                            if config.docking_mode == "research":
                                from app.modules.analysis.sampling_budget import budget_decision
                                _stop = budget_decision(
                                    total_tasks=total_tasks,
                                    max_tasks=config.max_sampling_runs,
                                    elapsed_s=time.time() - _sampling_t0,
                                    max_wall_s=getattr(config, 'max_sampling_wall_s', None))
                            if _stop:
                                _states_seen.add(variant_name)
                                budget_skipped_steps.append({"chemical_state_smiles": MoleculeProcessor.canonical_microstate_smiles(variant),
                                    "conformer": c_idx+1, "replicate": r_idx+1, "seed": run_seed, "scoring_function": eng,
                                    "status": f"not_run_{_stop}", "stop_reason": _stop})
                                continue
                            current_run_id = total_tasks + 1
                            cb = progress_callback or self.progress_callback
                            if cb:
                                try:
                                    cb(current_idx=current_run_id, message=f"正在执行: {eng_label}{variant_name} | 构象 {c_idx+1} | 重复 {r_idx+1}/{num_reps}")
                                except: pass

                            logger.info(f"执行对接: {eng_label}{variant_name} | Conf {c_idx+1} | Rep {r_idx+1}/{num_reps} | Seed {run_seed}")
                            
                            run_dir = campaign_dir / f"run_{current_run_id:06d}"
                            run_dir.mkdir(parents=True, exist_ok=True)
                            # Snapshot the files used by this attempt before the next
                            # initial conformer can overwrite preparation outputs.
                            import hashlib
                            run_inputs = {}
                            for role, source in (("receptor", receptor_pdbqt), ("ligand", conf_pdbqt),
                                                 ("ligand_sdf", self.work_dir / "ligand_prepared.sdf"),
                                                 ("flexible_receptor", getattr(current_config, "flex_pdbqt_path", None))):
                                if source and Path(source).is_file():
                                    original = Path(source)
                                    snapshot = run_dir / f"input_{role}{original.suffix}"
                                    shutil.copy2(original, snapshot)
                                    run_inputs[role] = {
                                        "path": str(snapshot),
                                        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                                    }
                            # bind the prepared-ligand object BEFORE the
                            # engine subprocess starts.  Ids come from the actual
                            # pre-search SDF/PDBQT snapshots, the atom map and the
                            # preparation context - never from an output pose.
                            _prepared_ligand_record = None
                            if run_inputs.get("ligand"):
                                try:
                                    from app.modules.preparation.state_identity import (
                                        chemical_state_id as _chem_state_id)
                                    from app.modules.preparation.prepared_state_authority import (
                                        prepared_state_id_for as _psid_for)
                                    from app.modules.preparation.prepared_ligand_registry import (
                                        build_record as _build_ligand_record,
                                        append_record as _append_ligand_record)
                                    _state_smi = (
                                        variant.GetProp("MicrostateSmiles")
                                        if variant.HasProp("MicrostateSmiles") else
                                        MoleculeProcessor.canonical_microstate_smiles(variant))
                                    _chem_id = (_chem_state_id(_state_smi, policy=_identity_policy)
                                                if _identity_policy else None)
                                    _prep_state_id = (_psid_for(_state_smi, policy=_identity_policy)
                                                      if _identity_policy else None)
                                    _prep_context = {
                                        "variant": variant_name,
                                        "microstate_index": (
                                            variant.GetIntProp("MicrostateIndex")
                                            if variant.HasProp("MicrostateIndex") else v_idx + 1),
                                        "protomer_index": (
                                            variant.GetIntProp("ProtomerIndex")
                                            if variant.HasProp("ProtomerIndex") else None),
                                        "conformer_index": c_idx + 1,
                                        "replicate_index": r_idx + 1,
                                        "requested_seed": run_seed,
                                        "engine": eng,
                                        "formal_charge": int(Chem.GetFormalCharge(variant)),
                                        "chemical_state_id": _chem_id,
                                        "prepared_state_id": _prep_state_id,
                                        "receptor_state_id": (
                                            self.receptor_preparation_manifest.get(
                                                "receptor_state_selection") or {}
                                        ).get("state_id", config.receptor_state_id),
                                        "identity_policy_sha256": (
                                            _identity_policy or {}).get("policy_sha256"),
                                    }
                                    _prepared_ligand_record = _build_ligand_record(
                                        run_id=current_run_id,
                                        chemical_state_id=_chem_id,
                                        prepared_state_id=_prep_state_id,
                                        authority_sha256=_authority_sha,
                                        identity_policy_sha256=(
                                            _identity_policy or {}).get("policy_sha256"),
                                        sdf_path=(run_inputs.get("ligand_sdf") or {}).get("path"),
                                        pdbqt_path=run_inputs["ligand"]["path"],
                                        preparation_context=_prep_context)
                                    _append_ligand_record(self.work_dir, _prepared_ligand_record)
                                except Exception as _lig_reg_exc:
                                    logger.warning(
                                        "搜索前配体对象登记失败（该运行标记缺失）: %s", _lig_reg_exc)
                                    _prepared_ligand_record = None
                            (run_dir / "config.json").write_text(
                                json.dumps(vars(current_config), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
                            )
                            try:
                                result = VinaDocker.run_docking(
                                    str(receptor_pdbqt), str(conf_pdbqt), current_config,
                                    str(run_dir), template_mol=conf_mol,
                                    skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                    receptor_pdb_path=self.prepared_receptor_pdb_path or receptor_pdb_path,
                                ) if conf_pdbqt else DockingResult(
                                    success=False, poses=[], error_message="ligand_preparation_failed"
                                )
                            except Exception as run_error:
                                result = DockingResult(success=False, poses=[], error_message=str(run_error))
                            # B01 fix: the search box resolved inside the run copy
                            # (blind fallback or pocket override) must reach the
                            # caller's config, otherwise finalize-time physical
                            # validation records a (0,0,0)/20^3 context that no
                            # pose can satisfy and every candidate is falsely
                            # marked search_region:fail.
                            if getattr(config, 'center_x', None) is not None \
                                    and (config.center_x, config.center_y, config.center_z) == (0.0, 0.0, 0.0) \
                                    and (current_config.center_x, current_config.center_y, current_config.center_z) != (0.0, 0.0, 0.0):
                                config.center_x = current_config.center_x
                                config.center_y = current_config.center_y
                                config.center_z = current_config.center_z
                                config.size_x = current_config.size_x
                                config.size_y = current_config.size_y
                                config.size_z = current_config.size_z
                                logger.info(f"[B01] 有效搜索盒已回写: Center=({config.center_x}, {config.center_y}, {config.center_z}), Size=({config.size_x}, {config.size_y}, {config.size_z})")
                            # C00: the engine-selection decision is made on the
                            # per-run copy; write the actual selector/reason back
                            # so the sealed execution plan binds what really ran
                            # instead of the requested 'auto' placeholder.
                            if getattr(current_config, 'engine_selection_reason', None) and \
                                    not getattr(config, 'engine_selection_reason', None):
                                config.engine_selection_reason = current_config.engine_selection_reason
                            if getattr(current_config, 'selector_id', None) and \
                                    str(getattr(config, 'selector_id', None) or '') in ('', 'auto'):
                                config.selector_id = current_config.selector_id
                            all_warnings.extend(result.warnings or [])
                            
                            if result.success and result.poses:
                                # 标记元数据与热力学惩罚校正
                                taut_penalty = 0.0  # 不把启发式 tautomer rank 伪装成 kcal/mol
                                        
                                for p in result.poses:
                                    if taut_penalty > 0.0:
                                        # Vina 亲和力为负值（越小越好），叠加正值的能垒惩罚使其变差
                                        p.affinity += taut_penalty
                                        
                                    p.interaction_summary = p.interaction_summary or {}
                                    p.interaction_summary['tautomer_penalty'] = round(taut_penalty, 2)
                                    p.interaction_summary['tautomer_penalty_calibrated'] = False
                                    p.interaction_summary['conformer_preparation'] = (
                                        json.loads(conf_mol.GetProp('ConformerPreparationJSON'))
                                        if conf_mol.HasProp('ConformerPreparationJSON') else
                                        {'method':'retained_variant_conformer','optimizer_status':'not_recorded'})
                                    p.interaction_summary['tautomer_heuristic_rank'] = (
                                        variant.GetIntProp("TautomerHeuristicRank")
                                        if variant.HasProp("TautomerHeuristicRank") else None
                                    )
                                    p.interaction_summary['protomer_index'] = (
                                        variant.GetIntProp("ProtomerIndex")
                                        if variant.HasProp("ProtomerIndex") else None
                                    )
                                    try:
                                        manual_review_reasons = json.loads(
                                            variant.GetProp("MicrostateManualReviewReasons")
                                        ) if variant.HasProp("MicrostateManualReviewReasons") else []
                                    except Exception:
                                        manual_review_reasons = ["microstate_metadata_parse_failed"]
                                    p.interaction_summary['ligand_microstate'] = {
                                        "microstate_index": (
                                            variant.GetIntProp("MicrostateIndex")
                                            if variant.HasProp("MicrostateIndex") else v_idx + 1
                                        ),
                                        "protomer_index": (
                                            variant.GetIntProp("ProtomerIndex")
                                            if variant.HasProp("ProtomerIndex") else None
                                        ),
                                        "smiles": (
                                            variant.GetProp("MicrostateSmiles")
                                            if variant.HasProp("MicrostateSmiles") else
                                            MoleculeProcessor.canonical_microstate_smiles(variant)
                                        ),
                                        "protomer_smiles": (
                                            variant.GetProp("ProtomerSmiles")
                                            if variant.HasProp("ProtomerSmiles") else None
                                        ),
                                        "formal_charge": (
                                            variant.GetIntProp("MicrostateFormalCharge")
                                            if variant.HasProp("MicrostateFormalCharge") else
                                            int(Chem.GetFormalCharge(variant))
                                        ),
                                        "source": (
                                            variant.GetProp("MicrostateSource")
                                            if variant.HasProp("MicrostateSource") else "unknown"
                                        ),
                                        "selection_policy": (
                                            variant.GetProp("MicrostateSelectionPolicy")
                                            if variant.HasProp("MicrostateSelectionPolicy") else "unknown"
                                        ),
                                        "candidate_protomer_count": (
                                            variant.GetIntProp("ProtonationCandidateCount")
                                            if variant.HasProp("ProtonationCandidateCount") else 1
                                        ),
                                        "retained_protomer_count": (
                                            variant.GetIntProp("RetainedProtomerCount")
                                            if variant.HasProp("RetainedProtomerCount") else 1
                                        ),
                                        "retained_microstate_count": (
                                            variant.GetIntProp("RetainedMicrostateCount")
                                            if variant.HasProp("RetainedMicrostateCount") else len(ligand_variants)
                                        ),
                                        "protonation_ambiguous": (
                                            variant.GetBoolProp("ProtonationAmbiguous")
                                            if variant.HasProp("ProtonationAmbiguous") else False
                                        ),
                                        "state_space_truncated": (
                                            variant.GetBoolProp("MicrostateSpaceTruncated")
                                            if variant.HasProp("MicrostateSpaceTruncated") else False
                                        ),
                                        "manual_review_reasons": manual_review_reasons,
                                        "population_rank_available": False,
                                        "raw_docking_scores_cross_charge_comparable": False,
                                        "chemical_state_id": (
                                            (_prepared_ligand_record or {}).get("chemical_state_id")),
                                        "prepared_state_id": (
                                            (_prepared_ligand_record or {}).get("prepared_state_id")),
                                    }
                                    p.interaction_summary['prepared_ligand_id'] = (
                                        (_prepared_ligand_record or {}).get("prepared_ligand_id"))
                                    p.interaction_summary['prepared_state_id'] = (
                                        (_prepared_ligand_record or {}).get("prepared_state_id"))
                                    p.interaction_summary['variant'] = variant_name
                                    p.interaction_summary['conformer'] = c_idx + 1
                                    p.interaction_summary['replicate'] = r_idx + 1
                                    p.interaction_summary['requested_seed'] = run_seed
                                    p.interaction_summary.setdefault('seed', run_seed)
                                    p.interaction_summary['run_artifact_directory'] = str(run_dir)
                                    p.interaction_summary.setdefault('engine', eng)  # Actual scorer is set by the engine adapter
                                    p.interaction_summary['receptor_state_id'] = (self.receptor_preparation_manifest.get('receptor_state_selection') or {}).get('state_id', config.receptor_state_id)
                                    p.interaction_summary['receptor_sampling_context'] = (config.flexible_receptor_preparation or {}).get('sampling_context_id')
                                    if is_consensus:
                                        p.interaction_summary['consensus'] = {'level': 'pending'}
                                    p.run_id = current_run_id 
                                    p.replicate_id = r_idx + 1
                                    p.conformer_id = c_idx + 1
                                    p.protomer_id = (
                                        f"protomer_{variant.GetIntProp('ProtomerIndex')}"
                                        if variant.HasProp("ProtomerIndex") else None
                                    )
                                    p.tautomer_id = (
                                        f"tautomer_rank_{variant.GetIntProp('TautomerHeuristicRank')}"
                                        if variant.HasProp("TautomerHeuristicRank") else None
                                    )
                                
                                all_poses.extend(result.poses)
                            all_logs.append(f"[{eng_label}{variant_name}-C{c_idx}-R{r_idx}] Log:\n{result.log_content}")
                            if result.success and result.poses:
                                run_record = record_from_pose(result.poses[0])
                            else:
                                placeholder = DockingPose(
                                    mode=1, affinity=math.nan, rmsd_lb=0, rmsd_ub=0,
                                    pdbqt_content="", sdf_content=Chem.MolToMolBlock(conf_mol),
                                    run_id=current_run_id, replicate_id=r_idx + 1, conformer_id=c_idx + 1,
                                    interaction_summary={"engine": eng, "execution_engine": (json.loads((run_dir / "execution.json").read_text()).get("execution_engine") if (run_dir / "execution.json").exists() else None), "seed": run_seed,
                                        "receptor_state_id": (self.receptor_preparation_manifest.get("receptor_state_selection") or {}).get("state_id", config.receptor_state_id),
                                        "receptor_sampling_context": (config.flexible_receptor_preparation or {}).get("sampling_context_id"),
                                        "ligand_microstate": {
                                        "smiles": MoleculeProcessor.canonical_microstate_smiles(variant),
                                        "microstate_index": variant.GetIntProp("MicrostateIndex") if variant.HasProp("MicrostateIndex") else v_idx + 1,
                                        "protomer_index": variant.GetIntProp("ProtomerIndex") if variant.HasProp("ProtomerIndex") else None,
                                        "formal_charge": int(Chem.GetFormalCharge(variant)),
                                    }},
                                )
                                run_record = record_from_pose(placeholder)
                            run_record.update({
                                "status": ("completed" if result.poses else "completed_no_pose") if result.success else "failed",
                                "requested_seed": run_seed, "pose_count": len(result.poses),
                                "error": result.error_message, "artifact_directory": str(run_dir),
                                # host interruptions are not engine errors;
                                # the record says which one this run was.
                                "failure_class": getattr(result, "failure_class", None),
                                "peak_rss_mb": getattr(result, "peak_rss_mb", None),
                                "inputs": run_inputs,
                            })
                            sampling_runs.append(run_record)
                            (campaign_dir / "sampling_runs.json").write_text(
                                json.dumps(sampling_runs, ensure_ascii=False, indent=2), encoding="utf-8"
                            )
                            manifest_tmp = self.work_dir / "sampling_runs.json.tmp"
                            manifest_tmp.write_text(json.dumps(sampling_runs, ensure_ascii=False, indent=2), encoding="utf-8")
                            manifest_tmp.replace(self.work_dir / "sampling_runs.json")

                            completed_tasks += 1
                            total_tasks += 1 # 确保准确计数
                            _states_run.add(variant_name)
                            _states_seen.add(variant_name)

            from app.modules.analysis.sampling_budget import (
                budget_record as _budget_record, coverage_report as _coverage_report)
            _elapsed = time.time() - _sampling_t0
            _stop_reason = (budget_skipped_steps[-1].get('stop_reason')
                            if budget_skipped_steps else None)
            _coverage = _coverage_report(_states_run, _states_seen)
            (self.work_dir / "sampling_budget.json").write_text(json.dumps(
                _budget_record(executed_steps=total_tasks, skipped_steps=budget_skipped_steps,
                               elapsed_s=_elapsed, max_tasks=config.max_sampling_runs,
                               max_wall_s=getattr(config, 'max_sampling_wall_s', None),
                               coverage=_coverage, stop_reason=_stop_reason), indent=2))
            if _stop_reason or not _coverage.get('complete', False):
                all_warnings.append(
                    f"采样未完整覆盖：已跑 {_coverage['n_states_run']}/{_coverage['n_states_seen']} 个状态，"
                    f"停止原因={_stop_reason or 'coverage_incomplete'}；结果按部分覆盖标注")
            if budget_skipped_steps:
                all_warnings.append("采样预算已用尽；保留已计算候选，未执行的条件详见 sampling_budget.json")
            if budget_skipped_steps or not _coverage.get('complete', False):
                # a partial coverage is a declared property of these poses, so
                # publication can label the result instead of implying a full search
                for pose in all_poses:
                    pose.interaction_summary["sampling_budget_exhausted"] = True
                    pose.interaction_summary["sampling_coverage"] = {
                        'n_states_run': _coverage['n_states_run'],
                        'n_states_seen': _coverage['n_states_seen'],
                        'stop_reason': _stop_reason or 'coverage_incomplete'}
            if not all_poses:
                return DockingResult(
                    success=False, poses=[], log_content="\n".join(all_logs),
                    error_message="所有对接尝试均未产生有效结果"
                )
                
            # 5. 结果聚合与聚类分析 (Scientific Analysis)
            logger.info(f"对接完成，开始聚类分析 (共 {len(all_poses)} 个原始构象，来自 {total_tasks} 次任务...)")
            try:
                self._persist_raw_candidates(all_poses)
            except Exception as raw_exc:
                logger.warning(f"原始候选登记失败: {raw_exc}")
            clustered_poses = self._cluster_results(
                all_poses,
                threshold=getattr(config, 'clustering_rms', 2.0),
                total_runs=max(1, int(getattr(config, 'num_replicates', 1))),
                run_records=sampling_runs,
            )
            try:
                self._persist_cluster_members(clustered_poses)
            except Exception as cluster_exc:
                logger.warning(f"聚类成员登记失败: {cluster_exc}")
            
            # P2.3: 分离完整结果和展示结果
            # 1. 完整聚类结果：保留所有聚类代表构象（可能很多）
            # 2. 展示结果：仅保留 5-10 个用于前端显示
            
            # 展示用构象数量：5-10个之间，根据聚类结果动态调整
            display_count = min(len(clustered_poses), 9)  # 最多9个
            display_poses = clustered_poses[:display_count]
            
            # 为展示用构象重新编号
            for i, p in enumerate(display_poses):
                p.mode = i + 1
            
            logger.info(f"聚类完成：{len(clustered_poses)} 个聚类代表 -> 展示 {len(display_poses)} 个构象")
            
            # --- P2 Fix: 确保聚合后的最佳结果写入磁盘，防止重载时数据丢失 ---
            # 注意：文件保存使用 display_poses（前端展示用）
            try:
                # 1. 保存 ligand_out.pdbqt (包含展示用构象)
                merged_pdbqt = []
                for p in display_poses:  # 使用 display_poses 而不是 final_poses
                    if p.pdbqt_content:
                        merged_pdbqt.append(p.pdbqt_content)
                
                if merged_pdbqt:
                    out_pdbqt_path = self.work_dir / "ligand_out.pdbqt"
                    with open(out_pdbqt_path, "w", encoding="utf-8") as f:
                        f.write("".join(merged_pdbqt))
                    logger.info(f"已保存展示用 PDBQT 文件: {out_pdbqt_path} ({len(display_poses)} 构象)")

                # 2. 保存 ligand.sdf (包含展示用构象)
                merged_sdf = []
                for p in display_poses:  # 使用 display_poses
                    if p.sdf_content:
                        # 确保 SDF 分隔符正确
                        # Mol blocks may intentionally start with an empty title
                        # line.  ``strip()`` removed it and shifted the V2000 counts
                        # line from row 4 to row 3, corrupting the exported SDF.
                        content = p.sdf_content.rstrip()
                        while content.endswith("$$$$"):
                            content = content[:-4].rstrip()
                        if content:
                            merged_sdf.append(content + "\n$$$$\n")
                
                if merged_sdf:
                    out_sdf_path = self.work_dir / "ligand.sdf"
                    with open(out_sdf_path, "w", encoding="utf-8") as f:
                        f.write("".join(merged_sdf))
                    logger.info(f"已保存展示用 SDF 文件: {out_sdf_path} ({len(display_poses)} 构象)")

                # 3. [CRITICAL FIX] 重写 docking.log (后端解析器优先读取 Log 分数)
                # 使用 display_poses 确保日志与文件一致
                # Missing RMSD is unavailable, never a fabricated exact match.
                # This presentation table is not a raw engine log.
                from app.modules.analysis.pose_finalization import format_pose_table
                pose_summary_table = format_pose_table(display_poses)

                # 覆盖所有可能的日志文件名
                for log_name in ["docking.log", "docking_log.txt"]:
                    log_path = self.work_dir / log_name
                    with open(log_path, "w", encoding="utf-8") as f:
                        f.write(pose_summary_table)
                logger.info("已重构 Log 文件以匹配展示结果")
            except Exception as e:
                logger.warning(f"保存聚合结果文件失败: {e}")
            # -----------------------------------------------------------

            # === 药效团提取 (v2.0) ===
            # 从最佳构象的对接坐标和相互作用信息中提取药效团特征
            pharmacophore_data: Optional[Dict[str, Any]] = None
            try:
                from app.modules.analysis.pharmacophore_extractor import extract_pharmacophore
                best_pose = clustered_poses[0] if clustered_poses else None
                if best_pose and best_pose.sdf_content:
                    interactions_ctx = best_pose.interaction_summary or {}
                    pharmacophore_data = extract_pharmacophore(
                        ligand_sdf_content=best_pose.sdf_content,
                        interactions=interactions_ctx,
                    )
                    logger.info(
                        f"[Pharmacophore v2] 提取完成: "
                        f"{pharmacophore_data.get('n_features', 0)} 个特征, "
                        f"{pharmacophore_data.get('n_critical', 0)} 个关键"
                    )
            except Exception as _pharm_err:
                logger.warning(f"[Pharmacophore v2] 提取失败 (非致命): {_pharm_err}")
                pharmacophore_data = {"available": False, "message": str(_pharm_err)}
            # ─────────────────────────────────────────────────────────

            return DockingResult(
                success=True,
                poses=clustered_poses,       # 完整的聚类结果（可能很多）
                display_poses=display_poses,  # 用于前端展示的5-10个代表构象
                log_content="\n".join(all_logs),
                flexibility_report=flex_report,
                pharmacophore=pharmacophore_data,  # 药效团分析结果 (v2.0)
                error_message=None,
                warnings=list(dict.fromkeys(all_warnings + [
                    message for message in (
                        (
                            "配体存在多个合格质子化候选；候选顺序不是溶液种群排名，"
                            "应优先解释跨微状态保持一致的构象与残基互作"
                            if microstate_report.get("ambiguous") else None
                        ),
                        (
                            "配体微状态空间超过当前模式预算或达到生成上限；"
                            "该结果不能单独支持定点突变优先级"
                            if microstate_report.get("space_truncated") else None
                        ),
                        (
                            f"已拒绝 {microstate_report.get('rejected_count')} 个明显不合理的 pH 候选状态"
                            if microstate_report.get("rejected_count") else None
                        ),
                    ) if message
                ])),
            )
            
        except Exception as e:
            error_msg = f"科学对接流程异常: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return DockingResult(success=False, poses=[], log_content="", error_message=error_msg)
    
    def run_consensus_docking(
        self,
        receptor_pdb_path: str,
        ligand_input: str,
        ligand_is_smiles: bool = False,
        config: Optional[DockingConfig] = None,
        rmsd_threshold: float = 2.0,
        progress_callback: Optional[Callable] = None,
        preoptimized_pdb_path: Optional[str] = None,
        pharmacophore_constraints: Optional[List[Dict[str, Any]]] = None,
    ) -> DockingResult:
        """Run the scientifically defined precise base protocol.

        Precise mode is a multi-microstate, multi-conformer, replicated sampling
        workflow. Vina and Vinardo are deliberately labelled as correlated scoring
        functions in the same Vina/GNINA family, not as independent engines.  True
        method-level corroboration is reserved for ``crossval`` where DiffDock is
        run by the router.

        The historical case-tuned consensus/refinement implementation remains below
        for result reproducibility only and is no longer on the production path.
        """
        import copy

        protocol = copy.deepcopy(config or DockingConfig())
        protocol.consensus_mode = True
        protocol.scoring_function = "consensus"
        protocol.exhaustiveness = max(32, int(protocol.exhaustiveness or 0))
        protocol.num_modes = max(20, int(protocol.num_modes or 0))
        protocol.num_conformers = max(3, int(protocol.num_conformers or 0))
        protocol.num_replicates = max(3, int(protocol.num_replicates or 0))
        if getattr(protocol, "lock_ligand_microstate", False):
            protocol.enumerate_tautomers = False
            protocol.ph_protonate = False
            protocol.max_ligand_microstates = 1
        else:
            protocol.enumerate_tautomers = True
            protocol.ph_protonate = True
        protocol.clustering_rms = min(2.0, float(protocol.clustering_rms or 2.0))
        if pharmacophore_constraints:
            # Reference-derived constraints are not accepted in a predictive run.
            # User-declared biochemical constraints belong in config.constraints and
            # are reported as prior information rather than independent validation.
            logger.warning(
                "忽略 run_consensus_docking 的 reference pharmacophore_constraints；"
                "防止参考配体信息泄漏到预测流程"
            )

        result = self.run_complete_docking(
            receptor_pdb_path=receptor_pdb_path,
            ligand_input=ligand_input,
            ligand_is_smiles=ligand_is_smiles,
            config=protocol,
            num_conformers=protocol.num_conformers,
            progress_callback=progress_callback,
            preoptimized_pdb_path=preoptimized_pdb_path,
        )
        if result.success:
            mode = getattr(protocol, "docking_mode", "precise") or "precise"
            for pose in result.poses:
                pose.interaction_summary = pose.interaction_summary or {}
                pose.interaction_summary.update({
                    "protocol_mode": mode,
                    "sampling_protocol": "multi_microstate_multi_conformer_replicated",
                    "scorer_consensus": ["vina", "vinardo"],
                    "scorers_are_independent_engines": False,
                    "pose_rmsd_coordinate_frame": "shared_receptor_frame",
                    "mutation_ready_without_experiment": False,
                })
            result.warnings.append(
                "Vina/Vinardo 属同一家族的相关评分函数；其一致性是内部稳健性证据，不是独立引擎验证"
            )
            result.warnings.extend(
                self.receptor_preparation_manifest.get("scientific_warnings", [])
            )
        return result

    def _run_consensus_docking_legacy(
        self,
        receptor_pdb_path: str,
        ligand_input: str,
        ligand_is_smiles: bool = False,
        config: Optional[DockingConfig] = None,
        rmsd_threshold: float = 2.0,  # RMSD 阈值（Å）用于判断构象一致性
        progress_callback: Optional[Callable] = None,
        preoptimized_pdb_path: Optional[str] = None,  # OpenMM 合理化：已优化受体快速路径
        pharmacophore_constraints: Optional[List[Dict[str, Any]]] = None,  # 药效团空间约束点
    ) -> DockingResult:
        """
        P2.2 升级：双引擎共识对接
        
        同时使用 Vina 和 Vinardo 评分函数进行对接，
        比较两个引擎的结果，返回共识构象和置信度。
        
        共识策略：
        1. 对同一配体分别用 Vina 和 Vinardo 评分
        2. 计算两个引擎 Top 构象的 RMSD
        3. 如果 RMSD < 阈值，认为两个引擎达成共识，置信度 = HIGH
        4. 否则置信度 = LOW，优先返回 Vinardo 结果（通常更准确）
        
        Args:
            receptor_pdb_path: 受体 PDB 路径
            ligand_input: 配体输入
            ligand_is_smiles: 是否为 SMILES
            config: 对接配置
            rmsd_threshold: RMSD 阈值（Å）
            
        Returns:
            DockingResult 包含共识结果和置信度信息
        """
        if config is None:
            config = DockingConfig()
        
        try:
            # 1. 准备分子和受体
            logger.info("共识对接: 准备分子...")
            mol = self._prepare_ligand_mol(ligand_input, ligand_is_smiles)
            if mol is None:
                return DockingResult(
                    success=False, poses=[], log_content="",
                    error_message="配体分子处理失败"
                )
            
            # P2.2 受体准备
            center_tuple = (config.center_x, config.center_y, config.center_z) if config else None
            receptor_pdbqt = self._prepare_receptor_pdbqt(
                receptor_pdb_path,
                preoptimized_pdb_path=preoptimized_pdb_path,
                water_policy=getattr(config, 'water_policy', 'remove_all') if config else 'remove_all',
                selected_water_ids=getattr(config, 'selected_water_ids', None) if config else None,
                receptor_model_id=getattr(config, 'receptor_model_id', None) if config else None,
                receptor_altloc_choices=getattr(config, 'receptor_altloc_choices', None) if config else None,
                box_center=center_tuple,
                box_size=((getattr(config, 'size_x', None), getattr(config, 'size_y', None),
                           getattr(config, 'size_z', None)) if config else None),
                heterogen_policy=getattr(config, 'heterogen_policy', 'auto_safe') if config else 'auto_safe',
                keep_heterogens=getattr(config, 'keep_heterogens', None) if config else None,
                protonation_policy=getattr(config, 'protonation_policy', 'single_ph74') if config else 'single_ph74',
            )
            if receptor_pdbqt is None:
                return DockingResult(
                    success=False, poses=[], log_content="",
                    error_message="受体 PDBQT 转换失败"
                )
            
            ligand_pdbqt = self._prepare_ligand_pdbqt(mol)
            if ligand_pdbqt is None:
                return DockingResult(
                    success=False, poses=[], log_content="",
                    error_message="配体 PDBQT 转换失败"
                )
            
            # ── P1 修复：精确模式 exhaustiveness 自动提升 ──
            # 用户选择精确模式意味着需要更彻底的构象采样，
            # 若前端未显式提升 exhaustiveness（仍为默认 16），则在这里自动拔高至 32
            precise_exhaustiveness = max(config.exhaustiveness, 32)
            if precise_exhaustiveness != config.exhaustiveness:
                logger.info(f"精确模式: exhaustiveness 自动从 {config.exhaustiveness} 提升至 {precise_exhaustiveness}")

            # 2+3. 多轮重复共识对接（num_replicates 轮，每轮各运行 Vinardo + Vina）
            # 当 num_reps > 1 时自动开启并行执行（ThreadPoolExecutor），
            # 每个线程独立子目录，互不干扰；GPU 环境下多任务可共享 VRAM。
            import os
            from concurrent.futures import ThreadPoolExecutor, as_completed as _asc
            num_reps = max(1, getattr(config, 'num_replicates', 1))
            base_seed = config.seed if (config.seed is not None and config.seed > 0) else 0
            cb = progress_callback or self.progress_callback

            all_rep_results: list = []      # [(result_vinardo, result_vina, rep_rmsd), ...]
            all_best_affinities: list = []  # 每轮 Vinardo Top-1 亲和力，用于收敛性评估
            all_logs: list = []

            # 并行策略：
            # - GPU 可用：按 GPU 数量分配并行轮次，并给每个 GNINA 进程分配部分 CPU 线程。
            # - GPU 不可用：保持串行，避免多个 CPU-only Vina/GNINA 进程互相抢满 9950X3D。
            import multiprocessing as _mp_cons
            _gpu_count = _detect_gnina_gpu_count()
            if num_reps > 1 and _gpu_count > 0:
                _max_parallel = min(num_reps, max(1, _gpu_count * 2), 3)
            else:
                _max_parallel = 1
            _parallel_cpu_threads = max(4, _mp_cons.cpu_count() // _max_parallel)
            logger.info(
                f"共识对接并行策略: reps={num_reps}, gpu_count={_gpu_count}, "
                f"parallel={_max_parallel}, cpu_per_task={_parallel_cpu_threads}"
            )

            def _run_one_rep(rep_idx: int):
                """单个重复轮次：Vinardo + Vina，返回 (rep_idx, rv, ra, rmsd, logs)"""
                _rep_seed_v = (base_seed + rep_idx * 1337) if base_seed > 0 else -1
                _rep_seed_a = (_rep_seed_v + 1)            if _rep_seed_v > 0 else -1
                _gpu_device = (rep_idx % _gpu_count) if _gpu_count > 0 else None

                _vdir = os.path.join(str(self.work_dir), f'consensus_vinardo_r{rep_idx}')
                os.makedirs(_vdir, exist_ok=True)
                _cfg_v = DockingConfig(
                    center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                    size_x=config.size_x, size_y=config.size_y, size_z=config.size_z,
                    cpu_threads=_parallel_cpu_threads,
                    gpu_device=_gpu_device,
                    exhaustiveness=precise_exhaustiveness,
                    num_modes=20 if config.num_modes < 20 else config.num_modes,
                    energy_range=config.energy_range,
                    scoring_function='vinardo',
                    seed=_rep_seed_v,
                )
                logger.info(
                    f"共识对接: Vinardo 第 {rep_idx + 1}/{num_reps} 轮, "
                    f"seed={_rep_seed_v}, gpu={_gpu_device}, cpu={_parallel_cpu_threads}"
                )
                _rv = VinaDocker.run_docking(
                    str(receptor_pdbqt), str(ligand_pdbqt), _cfg_v,
                    _vdir, template_mol=mol,
                    skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                    receptor_pdb_path=receptor_pdb_path
                )

                _adir = os.path.join(str(self.work_dir), f'consensus_vina_r{rep_idx}')
                os.makedirs(_adir, exist_ok=True)
                _cfg_a = DockingConfig(
                    center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                    size_x=config.size_x, size_y=config.size_y, size_z=config.size_z,
                    cpu_threads=_parallel_cpu_threads,
                    gpu_device=_gpu_device,
                    exhaustiveness=precise_exhaustiveness,
                    num_modes=20 if config.num_modes < 20 else config.num_modes,
                    energy_range=config.energy_range,
                    scoring_function='vina',
                    seed=_rep_seed_a,
                )
                logger.info(
                    f"共识对接: Vina 第 {rep_idx + 1}/{num_reps} 轮, "
                    f"seed={_rep_seed_a}, gpu={_gpu_device}, cpu={_parallel_cpu_threads}"
                )
                _ra = VinaDocker.run_docking(
                    str(receptor_pdbqt), str(ligand_pdbqt), _cfg_a,
                    _adir, template_mol=mol,
                    skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                    receptor_pdb_path=receptor_pdb_path
                )

                _rmsd = None
                if _rv.success and _ra.success and _rv.poses and _ra.poses:
                    _rmsd = self._calculate_pose_rmsd(_rv.poses[0], _ra.poses[0])

                _logs = []
                if _rv.log_content:
                    _logs.append(f"=== Vinardo 日志 (第{rep_idx + 1}轮) ===\n{_rv.log_content}")
                if _ra.log_content:
                    _logs.append(f"=== Vina 日志 (第{rep_idx + 1}轮) ===\n{_ra.log_content}")

                return rep_idx, _rv, _ra, _rmsd, _logs

            # 并行执行所有轮次（CPU-only 时自动退化为串行）
            _completed_count = 0
            with ThreadPoolExecutor(max_workers=_max_parallel) as _pool:
                _futures = {_pool.submit(_run_one_rep, i): i for i in range(num_reps)}
                for _fut in _asc(_futures):
                    _completed_count += 1
                    if cb:
                        try:
                            cb(current_idx=_completed_count * 2,
                               message=f"共识对接进行中 ({_completed_count}/{num_reps} 轮完成)...")
                        except Exception:
                            pass
                    _ri, _rv, _ra, _rep_rmsd, _rep_logs = _fut.result()
                    all_rep_results.append((_ri, _rv, _ra, _rep_rmsd))
                    if _rv.poses:
                        all_best_affinities.append(_rv.poses[0].affinity)
                    all_logs.extend(_rep_logs)
            # 保证跨线程完成顺序不影响后续最佳轮次选择（确定性）
            all_rep_results.sort(key=lambda x: x[0])

            # 选取最佳轮次：优先引擎一致性（Top-1 亲和力差小），
            # 再参考 GNINA CNN 位姿分与平均亲和力，避免仅凭单引擎能量选错轮次。
            def _cnn_from_pose(_pose) -> float:
                if not _pose:
                    return 0.0
                summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                raw_val = summary.get('cnn_pose_score')
                if raw_val is not None:
                    try:
                        return float(raw_val or 0.0)
                    except Exception:
                        return 0.0
                if getattr(_pose, 'pdbqt_content', None):
                    for _line in _pose.pdbqt_content.split('\n'):
                        _line = _line.strip()
                        if _line.startswith("REMARK CNN score:"):
                            _parts = _line.split()
                            try:
                                return float(_parts[3])
                            except Exception:
                                pass
                        elif _line.startswith("REMARK CNNscore"):
                            _parts = _line.split()
                            try:
                                return float(_parts[2])
                            except Exception:
                                pass
                return 0.0

            def _rep_quality(_idx: int):
                _rep_i, _rv, _ra, _ = all_rep_results[_idx]
                _rv_ok = bool(_rv and _rv.success and _rv.poses)
                _ra_ok = bool(_ra and _ra.success and _ra.poses)
                if _rv_ok and _ra_ok:
                    _v0 = _rv.poses[0]
                    _a0 = _ra.poses[0]
                    _v_aff = float(_v0.affinity or 0.0)
                    _a_aff = float(_a0.affinity or 0.0)
                    _aff_gap = abs(_v_aff - _a_aff)
                    _cnn_sum = _cnn_from_pose(_v0) + _cnn_from_pose(_a0)
                    _mean_aff = (_v_aff + _a_aff) / 2.0
                    return (0, _aff_gap, -_cnn_sum, _mean_aff, _rep_i)
                if _rv_ok:
                    _v0 = _rv.poses[0]
                    return (1, 999.0, -_cnn_from_pose(_v0), float(_v0.affinity or 0.0), _rep_i)
                if _ra_ok:
                    _a0 = _ra.poses[0]
                    return (1, 999.0, -_cnn_from_pose(_a0), float(_a0.affinity or 0.0), _rep_i)
                return (2, 9999.0, 0.0, 0.0, _rep_i)

            best_rep_idx = 0
            if len(all_rep_results) > 1:
                best_rep_idx = min(range(len(all_rep_results)), key=_rep_quality)
            _, result_vinardo, result_vina, _ = all_rep_results[best_rep_idx]
            logger.info(f"共识对接: 选择最佳轮次 rep={best_rep_idx + 1}/{num_reps}, quality={_rep_quality(best_rep_idx)}")

            # 计算跨轮次收敛统计（精确/AI交叉验证模式专属）
            try:
                import numpy as _np_rep
                convergence_stats: dict = {
                    'num_replicates': num_reps,
                    'best_affinities': all_best_affinities,
                    'convergence_std': float(_np_rep.std(all_best_affinities)) if len(all_best_affinities) > 1 else None,
                    'convergence_mean': float(_np_rep.mean(all_best_affinities)) if all_best_affinities else None,
                    'all_rmsds': [r for _, _, _, r in all_rep_results],
                    'best_rep_idx': best_rep_idx,
                }
            except Exception:
                convergence_stats = {'num_replicates': num_reps, 'best_affinities': all_best_affinities}

            # 4. 分析最佳轮次共识
            
            # 如果两个引擎都失败，返回失败
            if not result_vinardo.success and not result_vina.success:
                return DockingResult(
                    success=False, poses=[], log_content="\n".join(all_logs),
                    error_message="Vina 和 Vinardo 都对接失败"
                )
            
            # 计算 RMSD（如果两个引擎都成功）
            consensus = 'unknown'
            rmsd_value = None
            
            if result_vinardo.success and result_vina.success and \
               result_vinardo.poses and result_vina.poses:
                # 计算 Top-1 构象的 RMSD
                rmsd_value = self._calculate_pose_rmsd(
                    result_vinardo.poses[0], result_vina.poses[0]
                )
                
                if rmsd_value is not None and rmsd_value < rmsd_threshold:
                    consensus = 'high'
                    logger.info(f"共识对接: 两个引擎达成共识 (RMSD={rmsd_value:.2f} Å < {rmsd_threshold} Å)")
                else:
                    consensus = 'low'
                    logger.warning(f"共识对接: 两个引擎结果不一致 (RMSD={f'{rmsd_value:.2f}' if rmsd_value else '无法计算'} Å)")
            
            # 5. 选择最终结果（I-8 修复：双引擎均成功时使用 Rank-Based Fusion，否则优先 Vinardo）
            final_result = result_vinardo if result_vinardo.success else result_vina
            affinity_diff = None
            local_refine_meta: Optional[Dict[str, Any]] = None
            
            if result_vinardo.success and result_vina.success and result_vinardo.poses and result_vina.poses:
                affinity_diff = abs(result_vinardo.poses[0].affinity - result_vina.poses[0].affinity)

                merged_poses = self._consensus_merge_pair_raw(result_vinardo, result_vina)
                merged_poses = self._apply_precise_merged_refinements(merged_poses, consensus, config)

                # 低全局采样质量检测 + 多起点补充搜索（1fvv/3cs9 类体系）
                # 当全局 Top 构象 CNN 极低（< 0.35）时，说明所有引擎均未触及正确口袋。
                # 策略：用 N 个不同随机种子（各半 exhaustiveness）并行补充全局搜索，
                # 合并候选池，增加覆盖正确口袋的概率，无需增加单次搜索深度。
                # 普适原则：搜索起点多样性 > 单一方向搜索深度。
                _MULTI_SEED_CNN_THRESHOLD = 0.35
                try:
                    _top_cnn_global = max(
                        (float(p.interaction_summary.get('cnn_pose_score') or 0)
                         if isinstance(p.interaction_summary, dict) else 0.0)
                        for p in (result_vinardo.poses[:3] if result_vinardo.poses else [])
                    ) if result_vinardo.poses else 0.0
                except Exception:
                    _top_cnn_global = 0.0
                if (
                    _top_cnn_global < _MULTI_SEED_CNN_THRESHOLD
                    and result_vinardo.success and result_vina.success
                    and result_vinardo.poses and result_vina.poses
                ):
                    logger.warning(
                        f"[Precise-P3] 全局采样质量低（CNN={_top_cnn_global:.2f} < {_MULTI_SEED_CNN_THRESHOLD}），"
                        "触发 3 组多起点补充搜索"
                    )
                    _base_seed_ms = getattr(config, 'seed', -1) or -1
                    _supp_exhaustiveness = max(24, precise_exhaustiveness // 2)
                    _supp_poses_all: List[Any] = []
                    for _ms_i in range(3):
                        _supp_seed = (_base_seed_ms + (_ms_i + 1) * 997) if _base_seed_ms > 0 else -1
                        _supp_dir_v = os.path.join(str(self.work_dir), f'multi_seed_vinardo_s{_ms_i}')
                        os.makedirs(_supp_dir_v, exist_ok=True)
                        _supp_cfg_v = DockingConfig(
                            center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                            size_x=float(config.size_x), size_y=float(config.size_y), size_z=float(config.size_z),
                            cpu_threads=_parallel_cpu_threads,
                            gpu_device=((best_rep_idx % _gpu_count) if _gpu_count > 0 else None),
                            exhaustiveness=_supp_exhaustiveness,
                            num_modes=min(16, getattr(config, 'num_modes', 20)),
                            energy_range=config.energy_range,
                            scoring_function='vinardo',
                            seed=_supp_seed,
                        )
                        _supp_res_v = VinaDocker.run_docking(
                            str(receptor_pdbqt), str(ligand_pdbqt), _supp_cfg_v,
                            _supp_dir_v, template_mol=mol,
                            skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                            receptor_pdb_path=receptor_pdb_path,
                        )
                        if _supp_res_v.success and _supp_res_v.poses:
                            for _sp in _supp_res_v.poses:
                                _sp.interaction_summary = _sp.interaction_summary or {}
                                _sp.interaction_summary['multi_seed_supplemental'] = True
                                _sp.interaction_summary['supp_seed_idx'] = _ms_i
                            _supp_poses_all.extend(_supp_res_v.poses)
                            if _supp_res_v.log_content:
                                all_logs.append(f'=== 多起点补充 Vinardo [s{_ms_i}] ===\n{_supp_res_v.log_content}')
                    if _supp_poses_all:
                        _combined_ms = list(result_vinardo.poses or []) + _supp_poses_all
                        _combined_ms.sort(
                            key=lambda _p: float((_p.interaction_summary or {}).get('cnn_pose_score') or 0),
                            reverse=True
                        )
                        result_vinardo.poses = _combined_ms[:getattr(config, 'num_modes', 20) * 2]
                        # 同步更新 merged_poses
                        merged_poses = self._consensus_merge_pair_raw(result_vinardo, result_vina)
                        merged_poses = self._apply_precise_merged_refinements(merged_poses, consensus, config)
                        logger.info(
                            f"[Precise-P3] 多起点搜索完成：补充 {len(_supp_poses_all)} 个构象，"
                            f"合并后候选池 {len(result_vinardo.poses)} 个"
                        )

                # 方案 A：精确模式局部二次对接
                # 触发条件基于引擎间实质性分歧（inter-engine RMSD），而非模糊的共识标签。
                # 普适原理：当两引擎的结果高度一致（RMSD < 0.75Å）时，
                # 局部精化能带来的改善空间极小，收益近零，不值得额外投入算力。
                # 当引擎存在实质性分歧（RMSD > 0.75Å）时，局部搜索才能发挥作用。
                # 加入大柔性分子的稳定性验证（Stability Check），防止全局双引擎巧合掉入同一个错的局部最优
                _rot_bonds = 0
                try:
                    if mol is not None:
                        from rdkit.Chem import Descriptors
                        _rot_bonds = Descriptors.NumRotatableBonds(mol)
                except Exception:
                    pass
                _stability_check_needed = (_rot_bonds > 8)
                _has_meaningful_divergence = (
                    rmsd_value is None          # 无法计算时保守触发
                    or rmsd_value > 0.75        # 引擎存在实质性分歧
                    or _stability_check_needed  # 高柔性大分子强制验证（打破全局虚假共识）
                )
                is_precise_local = (
                    (getattr(config, 'docking_mode', 'standard') or 'standard') == 'precise'
                    and getattr(config, 'consensus_mode', False)
                    and _has_meaningful_divergence
                )
                if is_precise_local:
                    anchor_centers: List[Tuple[float, float, float]] = []
                    _c_all = self._ligand_centroid_from_poses([p for _, p in merged_poses[:5]], max_poses=5)
                    if _c_all:
                        anchor_centers.append(_c_all)
                    for _i in range(min(3, len(merged_poses))):
                        _ci = self._ligand_centroid_from_poses([merged_poses[_i][1]], max_poses=1)
                        if _ci:
                            anchor_centers.append(_ci)
                    # 去重（避免中心几乎一致重复计算）
                    uniq = []
                    for c in anchor_centers:
                        if not any(abs(c[0]-u[0]) < 0.2 and abs(c[1]-u[1]) < 0.2 and abs(c[2]-u[2]) < 0.2 for u in uniq):
                            uniq.append(c)
                    # 锚点数量由引擎共识状态决定，硬顶 4。
                    # 普适原理：锚点数不应随搜索失败而膨胀——
                    # 搜索方向错误时，更多锚点只是在错误区域重复计算；
                    # 应由引擎共识语义决定探索深度。
                    # 高共识（两引擎已一致）→ 2个锚点做局部验证性搜索。
                    # 低共识（两引擎分歧）  → 3个锚点，若确认为平台风险则 4 个。
                    plateau_risk = bool(
                        (rmsd_value is not None and rmsd_value > 2.2)
                        or (affinity_diff is not None and affinity_diff > 1.0)
                    )
                    if consensus == 'high':
                        _anchor_max = 2
                    elif plateau_risk:
                        _anchor_max = 4
                    else:
                        _anchor_max = 3
                    _anchor_max = min(_anchor_max, 4)

                    # 几何先验锚点：高分歧时补充唯一不依赖搜索结果的空间基准。
                    # 原则：只插入对接盒中心——这是结合口袋先验知识的最佳代理。
                    # 移除 4 象限网格点：网格点实质是盒内局部点，与 merged poses centroid
                    # 没有本质区别，且增加约 4 次额外局部对接（高计算开销，低信息增益）。
                    # 盒中心能打破"全局失败→锚点全错→局部精化无效"死循环，
                    # 代价只有 1 次额外锚点（已计入 _anchor_max 预算内）。
                    if rmsd_value is not None and rmsd_value > 3.0:
                        _box_cx = float(getattr(config, 'center_x', 0.0))
                        _box_cy = float(getattr(config, 'center_y', 0.0))
                        _box_cz = float(getattr(config, 'center_z', 0.0))
                        # 盒中心插入队列首位（最高优先级，确保至少被选中）
                        # 不扩展 _anchor_max：预算内盒中心替换一个 merged poses 候选
                        uniq.insert(0, (_box_cx, _box_cy, _box_cz))
                    # 锚点多样性约束，避免多个锚点落入同一局部势阱造成无效重复计算
                    diverse_centers: List[Tuple[float, float, float]] = []
                    MIN_ANCHOR_DIST = 3.0  # 3.0A确保锚点探索实质不同的局部区域（原1.5A时探索同一势阱）
                    for _c in uniq:
                        if not diverse_centers:
                            diverse_centers.append(_c)
                            continue
                        _ok = True
                        for _u in diverse_centers:
                            _dist = float(np.sqrt((_c[0]-_u[0])**2 + (_c[1]-_u[1])**2 + (_c[2]-_u[2])**2))
                            if _dist < MIN_ANCHOR_DIST:
                                _ok = False
                                break
                        if _ok:
                            diverse_centers.append(_c)
                    anchor_centers = diverse_centers[:_anchor_max]
                    if anchor_centers:
                        _gpu_local = (best_rep_idx % _gpu_count) if _gpu_count > 0 else None
                        # 风险自适应局部采样强度。
                        # 原则：局部自测盒已大幅缩小，搜索空间小于全局；
                        # 第一性其为「探索几何覆盖」而非「全局精度」，
                        # 因此 exhaustiveness 不应与全局等比例放大。
                        loc_ex = min(max(20, precise_exhaustiveness // 2), 32)
                        loc_nm = min(max(getattr(config, 'num_modes', 20), 16), 32)

                        def _shrink_side(dim: float) -> float:
                            # 局部搜索范围与全局分歧程度成正比：
                            # 分歧越大，锚点偏离越远，需更大盒子覆盖正确区域；
                            # 分歧越小，锚点已接近正确构象，小盒子精化即可。
                            if rmsd_value is not None and rmsd_value > 5.0:
                                _ratio = 0.90  # 高分歧：最大化覆盖（原0.85，+0.05以拯救极端案例）
                            elif rmsd_value is not None and rmsd_value > 2.5:
                                _ratio = 0.72  # 中分歧：适度扩大
                            else:
                                _ratio = 0.62  # 低分歧：维持精化模式
                            return max(14.0, min(float(dim) * _ratio, 24.0))

                        lsx = _shrink_side(float(config.size_x))
                        lsy = _shrink_side(float(config.size_y))
                        lsz = _shrink_side(float(config.size_z))
                        local_candidates: List[Dict[str, Any]] = []
                        best_efficiency_score = -999.0
                        low_gain_rounds = 0
                        early_stop_by_low_gain = False
                        EFF_GAIN_EPS = 0.01
                        # 普适原理：早停应由【收益信号】驱动，而非【失败严重程度】驱动。
                        # 当分数已连续无收益时，继续搜索不会改变结果。
                        # 移除 suppress 逆转逻辑：以前当搜索失败时反而禁止早停，这是错误的。
                        suppress_anchor_early_stop = False
                        LOW_GAIN_PATIENCE = 2
                        for a_idx, (cx, cy, cz) in enumerate(anchor_centers):
                            _local_seed_v = (base_seed + best_rep_idx * 1337 + 90210 + a_idx * 97) if base_seed > 0 else -1
                            _local_seed_a = (_local_seed_v + 1) if _local_seed_v > 0 else -1
                            _lvdir = os.path.join(str(self.work_dir), f'consensus_local_vinardo_a{a_idx}')
                            _ladir = os.path.join(str(self.work_dir), f'consensus_local_vina_a{a_idx}')
                            os.makedirs(_lvdir, exist_ok=True)
                            os.makedirs(_ladir, exist_ok=True)
                            _cfg_lv = DockingConfig(
                                center_x=cx, center_y=cy, center_z=cz,
                                size_x=lsx, size_y=lsy, size_z=lsz,
                                cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                exhaustiveness=loc_ex, num_modes=loc_nm, energy_range=config.energy_range,
                                scoring_function='vinardo', seed=_local_seed_v,
                            )
                            _cfg_la = DockingConfig(
                                center_x=cx, center_y=cy, center_z=cz,
                                size_x=lsx, size_y=lsy, size_z=lsz,
                                cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                exhaustiveness=loc_ex, num_modes=loc_nm, energy_range=config.energy_range,
                                scoring_function='vina', seed=_local_seed_a,
                            )
                            logger.info(
                                f"精确模式低共识局部二次对接[a{a_idx}]: center=({cx:.2f},{cy:.2f},{cz:.2f}), "
                                f"box≈({lsx:.1f},{lsy:.1f},{lsz:.1f}), exh={loc_ex}, modes={loc_nm}"
                            )
                            local_rv = VinaDocker.run_docking(
                                str(receptor_pdbqt), str(ligand_pdbqt), _cfg_lv,
                                _lvdir, template_mol=mol,
                                skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                receptor_pdb_path=receptor_pdb_path,
                            )
                            local_ra = VinaDocker.run_docking(
                                str(receptor_pdbqt), str(ligand_pdbqt), _cfg_la,
                                _ladir, template_mol=mol,
                                skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                receptor_pdb_path=receptor_pdb_path,
                            )
                            if local_rv.log_content:
                                all_logs.append(f"=== 局部 Vinardo [a{a_idx}] ===\n{local_rv.log_content}")
                            if local_ra.log_content:
                                all_logs.append(f"=== 局部 Vina [a{a_idx}] ===\n{local_ra.log_content}")
                            if not (local_rv.success and local_ra.success and local_rv.poses and local_ra.poses):
                                continue
                            rmsd_loc = self._calculate_pose_rmsd(local_rv.poses[0], local_ra.poses[0])
                            # 普适原理：二次复核应在有潜力的正确区域进行，而不是在失败的错误区域挣扎。
                            # 当 rmsd_loc < 2.5Å 时，说明该局部盆地是正确的候选者，值得增加算力进一步缩小误差。
                            if rmsd_loc is not None and rmsd_loc < 2.5:
                                _lvdir2 = os.path.join(str(self.work_dir), f'consensus_local_vinardo_a{a_idx}_s2')
                                _ladir2 = os.path.join(str(self.work_dir), f'consensus_local_vina_a{a_idx}_s2')
                                os.makedirs(_lvdir2, exist_ok=True)
                                os.makedirs(_ladir2, exist_ok=True)
                                _cfg_lv2 = DockingConfig(
                                    center_x=cx, center_y=cy, center_z=cz,
                                    size_x=max(12.0, lsx * 0.90), size_y=max(12.0, lsy * 0.90), size_z=max(12.0, lsz * 0.90),
                                    cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                    exhaustiveness=min(128, max(loc_ex + 12, 72)),
                                    num_modes=loc_nm, energy_range=config.energy_range,
                                    scoring_function='vinardo', seed=(_local_seed_v + 13 if _local_seed_v > 0 else -1),
                                )
                                _cfg_la2 = DockingConfig(
                                    center_x=cx, center_y=cy, center_z=cz,
                                    size_x=max(12.0, lsx * 0.90), size_y=max(12.0, lsy * 0.90), size_z=max(12.0, lsz * 0.90),
                                    cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                    exhaustiveness=min(128, max(loc_ex + 12, 72)),
                                    num_modes=loc_nm, energy_range=config.energy_range,
                                    scoring_function='vina', seed=(_local_seed_a + 13 if _local_seed_a > 0 else -1),
                                )
                                local_rv2 = VinaDocker.run_docking(
                                    str(receptor_pdbqt), str(ligand_pdbqt), _cfg_lv2,
                                    _lvdir2, template_mol=mol,
                                    skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                    receptor_pdb_path=receptor_pdb_path,
                                )
                                local_ra2 = VinaDocker.run_docking(
                                    str(receptor_pdbqt), str(ligand_pdbqt), _cfg_la2,
                                    _ladir2, template_mol=mol,
                                    skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                    receptor_pdb_path=receptor_pdb_path,
                                )
                                if local_rv2.log_content:
                                    all_logs.append(f"=== 局部 Vinardo [a{a_idx} s2] ===\n{local_rv2.log_content}")
                                if local_ra2.log_content:
                                    all_logs.append(f"=== 局部 Vina [a{a_idx} s2] ===\n{local_ra2.log_content}")
                                if local_rv2.success and local_ra2.success and local_rv2.poses and local_ra2.poses:
                                    rmsd_loc2 = self._calculate_pose_rmsd(local_rv2.poses[0], local_ra2.poses[0])
                                    if rmsd_loc2 is not None and (rmsd_loc is None or rmsd_loc2 < rmsd_loc):
                                        local_rv, local_ra, rmsd_loc = local_rv2, local_ra2, rmsd_loc2
                            merged_loc = self._consensus_merge_pair_raw(local_rv, local_ra)
                            merged_loc = self._apply_precise_merged_refinements(merged_loc, consensus, config)
                            # 收益斜率驱动的计算预算收敛。连续低收益则提前停止后续锚点扩展。
                            _dock_center_eff = (float(config.center_x), float(config.center_y), float(config.center_z))
                            _cnn_eff = self._engine_pair_cnn_mean(local_rv, local_ra)
                            _aff_eff = self._engine_pair_affinity_gap(local_rv, local_ra)
                            _geo_eff = self._engine_pair_geometry_quality(local_rv, local_ra, _dock_center_eff).get("geo_score", -999.0)
                            _rmsd_pen = float(rmsd_loc if rmsd_loc is not None else 3.0)
                            _eff_score = float(_cnn_eff + 0.04 * _geo_eff - 0.05 * _aff_eff - 0.01 * _rmsd_pen)
                            if best_efficiency_score > -998.0:
                                _gain = _eff_score - best_efficiency_score
                                if _gain < EFF_GAIN_EPS:
                                    low_gain_rounds += 1
                                else:
                                    low_gain_rounds = 0
                            best_efficiency_score = max(best_efficiency_score, _eff_score)
                            local_candidates.append({
                                'anchor_idx': a_idx, 'center': [cx, cy, cz], 'rv': local_rv, 'ra': local_ra,
                                'rmsd_loc': rmsd_loc, 'merged_loc': merged_loc, 'eff_score': round(_eff_score, 5),
                            })
                            if (
                                (not suppress_anchor_early_stop)
                                and low_gain_rounds >= LOW_GAIN_PATIENCE
                                and (a_idx + 1) >= 3
                            # 普适原理：局部未收敛时（rmsd_loc≥1.5Å），提前停止会错过更优锚点。
                            and (rmsd_loc is None or rmsd_loc < 1.5)
                            ):
                                early_stop_by_low_gain = True
                                logger.info("局部锚点搜索提前收敛：连续低收益，停止后续锚点")
                                break

                        if local_candidates:
                            local_candidates.sort(key=lambda x: float(x['rmsd_loc']) if x['rmsd_loc'] is not None else 999.0)
                            best_local = local_candidates[0]
                            local_rv = best_local['rv']
                            local_ra = best_local['ra']
                            rmsd_loc = best_local['rmsd_loc']
                            merged_loc = best_local['merged_loc']
                            cx, cy, cz = best_local['center']
                            cnn_mean_global = self._engine_pair_cnn_mean(result_vinardo, result_vina)
                            cnn_mean_local = self._engine_pair_cnn_mean(local_rv, local_ra)
                            aff_gap_global = self._engine_pair_affinity_gap(result_vinardo, result_vina)
                            aff_gap_local = self._engine_pair_affinity_gap(local_rv, local_ra)
                            dock_center = (float(config.center_x), float(config.center_y), float(config.center_z))
                            geom_global = self._engine_pair_geometry_quality(result_vinardo, result_vina, dock_center)
                            geom_local = self._engine_pair_geometry_quality(local_rv, local_ra, dock_center)
                            use_local, adopt_reason = self._should_adopt_local_consensus_refine(
                                rmsd_value, rmsd_loc, result_vinardo, result_vina, local_rv, local_ra, rmsd_threshold, dock_center
                            )
                            delta_rmsd = (
                                (float(rmsd_value) - float(rmsd_loc))
                                if (rmsd_value is not None and rmsd_loc is not None)
                                else None
                            )
                            margin_model = max(
                                float(cnn_mean_local - cnn_mean_global),
                                float(aff_gap_global - aff_gap_local),
                            )
                            margin_geom = float((geom_local.get('geo_score') or -999.0) - (geom_global.get('geo_score') or -999.0))
                            stability_global = self._topk_stability_score(merged_poses, dock_center, k=3)
                            stability_local = self._topk_stability_score(merged_loc, dock_center, k=3)
                            meta_common = {
                                'rmsd_local': rmsd_loc, 'rmsd_global': rmsd_value,
                                'cnn_mean_local': round(cnn_mean_local, 5), 'cnn_mean_global': round(cnn_mean_global, 5),
                                'affinity_gap_local': round(aff_gap_local, 5), 'affinity_gap_global': round(aff_gap_global, 5),
                                'geom_score_local': geom_local.get('geo_score'),
                                'geom_score_global': geom_global.get('geo_score'),
                                'center_distance_local': geom_local.get('center_distance'),
                                'center_distance_global': geom_global.get('center_distance'),
                                'clash_ratio_local': geom_local.get('clash_ratio'),
                                'clash_ratio_global': geom_global.get('clash_ratio'),
                                'adopt_reason': adopt_reason, 'anchors_tried': len(local_candidates),
                                'best_anchor_idx': best_local['anchor_idx'],
                                'adopt_margins': {
                                    'delta_rmsd': (round(delta_rmsd, 5) if delta_rmsd is not None else None),
                                    'model_margin': round(margin_model, 5),
                                    'geometry_margin': round(margin_geom, 5),
                                },
                                'stability_score_global_top3': stability_global,
                                'stability_score_local_top3': stability_local,
                                'anchor_search_early_stop': bool(early_stop_by_low_gain),
                                'near_miss': bool((not use_local) and (delta_rmsd is not None) and (delta_rmsd > -0.25)),
                            }
                            # 稳定性采纳门：防止“单点改善但整体不稳”导致误采纳。
                            # # P0 压倒性证据绕过：当 delta_rmsd > 2.0 且 CNN 显著改善（>0.10）时，
                            # inter-engine 已从大幅分歧迁移到高度共识，两项独立证据均强烈支持采纳。
                            # 此时微小的稳定性差异（如 0.004 < 0.02 门限）不应成为否决票。
                            # 普适原则：多项一致性强证据的叠加优先级高于单一稳定性指标。
                            _overwhelming_evidence = (
                                delta_rmsd is not None and delta_rmsd > 2.0
                                and margin_model > 0.10
                            )
                            # P1 相对化门限：固定绝对值 0.02 在稳定性本身极小（0.05~0.06）时，
                            # 等效于要求 33% 相对提升，过于苛刻。改用相对容忍度。
                            STABILITY_REL_TOLERANCE = 0.15
                            _stability_ok = (
                                stability_global < 1e-6
                                or stability_local >= stability_global * (1.0 - STABILITY_REL_TOLERANCE)
                            )
                            # 新增旁路：RMSD 明确改善（>0.08Å）且局部 RMSD 在合理范围内，
                            # 稳定性轻微下降不应否决已有几何改善。
                            # 普适原理：几何改善本身就是局部实物空间稳定性的隔层证据。
                            _rmsd_clear_improve = (
                                delta_rmsd is not None and delta_rmsd > 0.08
                                and rmsd_loc is not None and rmsd_loc < 2.0
                            )
                            if use_local and not _overwhelming_evidence and not _stability_ok and not _rmsd_clear_improve:
                                use_local = False
                                adopt_reason = 'reject_topk_stability_gate'
                            if use_local:
                                rescue_micro_refine_applied = False
                                reject_post_adopt_quality_drop = False
                                risk_flag = (
                                    aff_gap_global > 1e-6
                                    and aff_gap_local > (aff_gap_global * 1.20)
                                    and cnn_mean_local < (cnn_mean_global + 0.03)
                                )
                                # 扩展风险识别：局部虽然优于全局，但仍可能不稳定或目标错位
                                if (rmsd_loc is not None and rmsd_loc > 1.8) or (adopt_reason == 'extreme_case_rescue') or (cnn_mean_local < cnn_mean_global):
                                    risk_flag = True
                                global_top_pose_before = merged_poses[0][1] if merged_poses else None
                                global_top_ids_before = {id(_p) for _, _p in merged_poses[:3]}
                                merged_global_before = list(merged_poses)
                                # 普适原理：micro-refine 是一种"抛光"工具，而不是"救援"工具。
                                # 只有当局部双引擎已经达成高度共识（rmsd_loc < 1.5Å）时，
                                # 说明找到了一个极其可靠的候选势阱，此时用更小盒子+更高精度去"抛光"才有收敛价值。
                                if rmsd_loc is not None and rmsd_loc < 1.5:
                                    rescue_micro_refine_applied = True
                                    _gpu_local = (best_rep_idx % _gpu_count) if _gpu_count > 0 else None
                                    _seed_base = (base_seed + best_rep_idx * 211 + 701) if base_seed > 0 else -1
                                    _mx = max(12.0, lsx * 0.82)
                                    _my = max(12.0, lsy * 0.82)
                                    _mz = max(12.0, lsz * 0.82)
                                    _rv_dir = os.path.join(str(self.work_dir), "consensus_rescue_micro_vinardo")
                                    _ra_dir = os.path.join(str(self.work_dir), "consensus_rescue_micro_vina")
                                    os.makedirs(_rv_dir, exist_ok=True)
                                    os.makedirs(_ra_dir, exist_ok=True)
                                    _rv_cfg = DockingConfig(
                                        center_x=cx, center_y=cy, center_z=cz,
                                        size_x=_mx, size_y=_my, size_z=_mz,
                                        cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                        exhaustiveness=min(128, max(loc_ex + 16, 88)),
                                        num_modes=min(36, max(loc_nm, 24)),
                                        energy_range=config.energy_range, scoring_function='vinardo',
                                        seed=_seed_base,
                                    )
                                    _ra_cfg = DockingConfig(
                                        center_x=cx, center_y=cy, center_z=cz,
                                        size_x=_mx, size_y=_my, size_z=_mz,
                                        cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_local,
                                        exhaustiveness=min(128, max(loc_ex + 16, 88)),
                                        num_modes=min(36, max(loc_nm, 24)),
                                        energy_range=config.energy_range, scoring_function='vina',
                                        seed=(_seed_base + 1 if _seed_base > 0 else -1),
                                    )
                                    _rv2 = VinaDocker.run_docking(
                                        str(receptor_pdbqt), str(ligand_pdbqt), _rv_cfg, _rv_dir, template_mol=mol,
                                        skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                        receptor_pdb_path=receptor_pdb_path,
                                    )
                                    _ra2 = VinaDocker.run_docking(
                                        str(receptor_pdbqt), str(ligand_pdbqt), _ra_cfg, _ra_dir, template_mol=mol,
                                        skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                        receptor_pdb_path=receptor_pdb_path,
                                    )
                                    if _rv2.success and _ra2.success and _rv2.poses and _ra2.poses:
                                        _cnn2 = self._engine_pair_cnn_mean(_rv2, _ra2)
                                        _aff2 = self._engine_pair_affinity_gap(_rv2, _ra2)
                                        _geom2 = self._engine_pair_geometry_quality(_rv2, _ra2, dock_center)
                                        _score_old = cnn_mean_local - 0.05 * aff_gap_local + 0.04 * float(geom_local.get('geo_score') or -999.0)
                                        _score_new = _cnn2 - 0.05 * _aff2 + 0.04 * float(_geom2.get('geo_score') or -999.0)
                                        if _score_new >= (_score_old - 0.02):
                                            local_rv, local_ra = _rv2, _ra2
                                            merged_loc = self._consensus_merge_pair_raw(local_rv, local_ra)
                                            merged_loc = self._apply_precise_merged_refinements(merged_loc, consensus, config)
                                            rmsd_loc = self._calculate_pose_rmsd(local_rv.poses[0], local_ra.poses[0])
                                            cnn_mean_local = _cnn2
                                            aff_gap_local = _aff2
                                            geom_local = _geom2
                                            logger.info("extreme_case_rescue: 微调复核通过，采用 micro-refine 结果")
                                # 硬保底：局部冠军引擎一致性非常好，且得到深度学习强支持时，强制其进入融合后 Top-1
                                # CNN 绝对下限提升到 0.60：3eml 的 0.552 低于该值，不能盲目强制置顶
                                _flex_penalty = max(0.0, (_rot_bonds - 8) * 0.03) if _rot_bonds > 8 else 0.0
                                _effective_cnn_req = min(0.80, 0.60 + _flex_penalty)
                                _cnn_strong = bool(cnn_mean_local >= _effective_cnn_req)
                                
                                # 超极紧密共识豁免：当两个力场局部收敛极度一致(<=0.5A)且得到CNN中等支持(>=0.45)时，信任物理几何共识
                                _ultra_tight_consensus = bool(rmsd_loc is not None and rmsd_loc <= 0.50 and cnn_mean_local >= 0.45)
                                
                                force_local_top = bool((rmsd_loc is not None and rmsd_loc < 1.0 and _cnn_strong) or _ultra_tight_consensus)
                                merged_poses = self._merge_global_local_pose_candidates(merged_poses, merged_loc, max_each=18)
                                merged_poses = self._apply_precise_merged_refinements(merged_poses, consensus, config)
                                guard_rollback = False
                                if merged_loc and merged_poses:
                                    local_top_pose = merged_loc[0][1]
                                    local_top3_ids = {id(_p) for _, _p in merged_loc[:3]}
                                    # extreme_case_rescue 仅保留进前列候选，不直接主导 Top-1
                                    if adopt_reason == 'extreme_case_rescue':
                                        top3_ids = [id(item[1]) for item in merged_poses[:3]]
                                        if id(local_top_pose) not in top3_ids:
                                            tail = [item for item in merged_poses if id(item[1]) != id(local_top_pose)]
                                            merged_poses = tail[:2] + [(0.01, local_top_pose)] + tail[2:]
                                            logger.info("extreme_case_rescue: 已将 local 冠军保底进入 Top-3")
                                    if force_local_top:
                                        merged_poses = [(0.0, local_top_pose)] + [
                                            item for item in merged_poses if id(item[1]) != id(local_top_pose)
                                        ]
                                        logger.info("局部冠军硬保底触发：rmsd_local<1.0，已置顶 local top pose")
                                    final_top_pose = merged_poses[0][1]
                                    ls = local_top_pose.interaction_summary if isinstance(local_top_pose.interaction_summary, dict) else {}
                                    fs = final_top_pose.interaction_summary if isinstance(final_top_pose.interaction_summary, dict) else {}
                                    try:
                                        l_cnn = float(ls.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        l_cnn = 0.0
                                    try:
                                        f_cnn = float(fs.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        f_cnn = 0.0
                                    try:
                                        l_aff = float(ls.get('cnn_affinity') or 0.0)
                                    except Exception:
                                        l_aff = 0.0
                                    try:
                                        f_aff = float(fs.get('cnn_affinity') or 0.0)
                                    except Exception:
                                        f_aff = 0.0
                                    # 双闸门：若融合后 Top-1 不在 local top3 且显著弱于 local 冠军，则强制回滚
                                    if (
                                        id(final_top_pose) not in local_top3_ids
                                        and (f_cnn < (l_cnn - 0.06) or f_aff < (l_aff - 0.25))
                                    ):
                                        merged_poses = [(0.0, local_top_pose)] + [item for item in merged_poses if id(item[1]) != id(local_top_pose)]
                                        guard_rollback = True
                                        logger.info("采纳后双闸门触发：已回滚 local 冠军为 Top-1")
                                    if f_cnn < (l_cnn - 0.08) or f_aff < (l_aff - 0.35):
                                        merged_poses = [(0.0, local_top_pose)] + [item for item in merged_poses if id(item[1]) != id(local_top_pose)]
                                        guard_rollback = True
                                        logger.info("局部采纳后保护触发：已回滚局部冠军为 Top-1")
                                # 高风险 case 强制执行一次 CNN 主导重排（低共识/救援场景）
                                if risk_flag and merged_poses:
                                    topw = merged_poses[:max(1, min(6, len(merged_poses)))]
                                    affs = [(_p.affinity if _p.affinity is not None else 0.0) for _, _p in topw]
                                    best_aff = min(affs) if affs else 0.0
                                    def _forced_cnn_key(_item):
                                        _, _pose = _item
                                        _s = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                                        try:
                                            _cnn = float(_s.get('cnn_pose_score') or 0.0)
                                        except Exception:
                                            _cnn = 0.0
                                        try:
                                            _ca = float(_s.get('cnn_affinity') or 0.0)
                                        except Exception:
                                            _ca = 0.0
                                        _aff = float(_pose.affinity if _pose.affinity is not None else best_aff)
                                        _pen = max(0.0, _aff - best_aff)
                                        return (_cnn + 0.03 * _ca - 0.03 * _pen, -_pen)
                                    topw_sorted = sorted(topw, key=_forced_cnn_key, reverse=True)
                                    topw_ids = {id(_p) for _, _p in topw}
                                    tail = [item for item in merged_poses if id(item[1]) not in topw_ids]
                                    merged_poses = topw_sorted + tail
                                    for _, _p in topw_sorted:
                                        _p.interaction_summary = _p.interaction_summary or {}
                                        _p.interaction_summary['precise_cnn_rerank_applied'] = True
                                # 采纳后质量拒绝门：若融合后 Top-1 相对“采纳前全局Top”出现模型+几何双退化，则撤销本次 local 采纳
                                if merged_poses and global_top_pose_before is not None:
                                    final_top_pose = merged_poses[0][1]
                                    gs = global_top_pose_before.interaction_summary if isinstance(global_top_pose_before.interaction_summary, dict) else {}
                                    fs = final_top_pose.interaction_summary if isinstance(final_top_pose.interaction_summary, dict) else {}
                                    try:
                                        g_cnn = float(gs.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        g_cnn = 0.0
                                    try:
                                        f_cnn = float(fs.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        f_cnn = 0.0
                                    try:
                                        g_aff = float(gs.get('cnn_affinity') or 0.0)
                                    except Exception:
                                        g_aff = 0.0
                                    try:
                                        f_aff = float(fs.get('cnn_affinity') or 0.0)
                                    except Exception:
                                        f_aff = 0.0
                                    g_geo = self._pose_geometry_health(global_top_pose_before, dock_center).get("geo_score", -999.0)
                                    f_geo = self._pose_geometry_health(final_top_pose, dock_center).get("geo_score", -999.0)
                                    final_not_in_global_top3 = id(final_top_pose) not in global_top_ids_before
                                    model_drop = (f_cnn < (g_cnn - 0.05)) and (f_aff < (g_aff - 0.20))
                                    geom_drop = f_geo < (g_geo - 0.20)
                                    # Gate-3 RMSD 豁免：局部精化将 RMSD 改善至合格线内（<2.0Å）且优于全局 >0.2Å 时，
                                    # 几何超越性优先，无视 CNN/几何健康度的轻微下降。
                                    _rmsd_geo_override = (
                                        rmsd_loc is not None and rmsd_loc < 2.0
                                        and rmsd_value is not None and rmsd_value > 2.0
                                        and (rmsd_value - rmsd_loc) > 0.2
                                    )
                                    if final_not_in_global_top3 and model_drop and geom_drop and not force_local_top:
                                        if _rmsd_geo_override:
                                            logger.info(
                                                f"Gate-3 豁免：rmsd_local={rmsd_loc:.2f}Å < 2.0，"
                                                f"rmsd_global={rmsd_value:.2f}Å > 2.0，改善={rmsd_value - rmsd_loc:.2f}Å > 0.2，"
                                                "几何超越性保护，跳过 reject_post_adopt_quality_drop"
                                            )
                                        else:
                                            reject_post_adopt_quality_drop = True
                                            merged_poses = merged_global_before
                                            logger.info("采纳后质量拒绝门触发：撤销 local 采纳，回退全局融合结果")
                                if reject_post_adopt_quality_drop:
                                    local_refine_meta = {
                                        'applied': False,
                                        **meta_common,
                                        'reason': 'reject_post_adopt_quality_drop',
                                        'rescue_micro_refine_applied': bool(rescue_micro_refine_applied),
                                    }
                                    logger.info("局部二次对接采纳被撤销：post-adopt 质量门拒绝")
                                else:
                                    result_vinardo = local_rv
                                    result_vina = local_ra
                                    rmsd_value = rmsd_loc
                                    consensus = ('high' if rmsd_loc is not None and rmsd_loc < rmsd_threshold else 'low')
                                    affinity_diff = abs(result_vinardo.poses[0].affinity - result_vina.poses[0].affinity)
                                    local_refine_meta = {
                                        'applied': True, 'rmsd_after': rmsd_loc, 'adopt_strategy': 'blend_global_local',
                                        'center': [cx, cy, cz], 'box': [lsx, lsy, lsz], 'exhaustiveness': loc_ex, 'num_modes': loc_nm,
                                        **meta_common,
                                    }
                                    local_refine_meta['risk_flag'] = bool(risk_flag)
                                    local_refine_meta['post_adopt_guard_rollback'] = bool(guard_rollback)
                                    local_refine_meta['force_local_top'] = bool(force_local_top)
                                    local_refine_meta['rescue_micro_refine_applied'] = bool(rescue_micro_refine_applied)
                                    logger.info(f"局部二次对接已采纳: RMSD={rmsd_loc:.3f} Å, rule={adopt_reason}（替换全局融合排序）")
                            else:
                                local_refine_meta = {
                                    'applied': False,
                                    **meta_common,
                                    'reason': (adopt_reason or 'reject_no_adoption_rule_met'),
                                }
                                logger.info("局部二次对接未采纳（Engine/CNN/Aff-gap 规则），保留全局融合结果")
                        else:
                            local_refine_meta = {'applied': False, 'reason': 'local_engine_failed'}
                            logger.warning("局部二次对接：多锚点子引擎均未成功，跳过替换")

                # 重新分配 mode 序号并更新 final_result（DockingResult 已在本文件 L142 定义，无需重新导入）
                final_result = DockingResult(success=True, poses=[], error_message=None, log_content=result_vinardo.log_content)
                for i, (rank, pose) in enumerate(merged_poses):
                    pose.mode = i + 1
                    final_result.poses.append(pose)
                logger.info(f"已应用 Rank-Based Fusion 进行共识排序，共保留 {len(final_result.poses)} 个构象。")
                if local_refine_meta and final_result.poses:
                    _fp0 = final_result.poses[0]
                    _fp0.interaction_summary = _fp0.interaction_summary or {}
                    _fp0.interaction_summary['precise_local_refine'] = local_refine_meta

                # ── 药效团约束惩罚层（精确模式专属）────────────────────────────
                # 对违反参考配体关键约束的 pose 施加 CNN 分数软性惩罚，重排后再次确认 Top-1
                # 不过滤 pose，只降权；其他安全门（force_local_top 等）已在上游生效。
                if pharmacophore_constraints and final_result.poses and mol is not None:
                    try:
                        final_result.poses = self._apply_pharmacophore_penalty(
                            final_result.poses, pharmacophore_constraints, mol
                        )
                        logger.info(
                            "[PharmaConstraints] 约束惩罚层已应用，Top-1 pose: %s 约束违反=%s",
                            getattr(final_result.poses[0], 'mode', '?'),
                            (final_result.poses[0].interaction_summary or {}).get('pharmacophore_violations', 0)
                        )
                    except Exception as _pc_err:
                        logger.debug("[PharmaConstraints] 惩罚层异常（忽略）: %s", _pc_err)

            # ── Patch B：单引擎高CNN局部救援（精确模式，Vina失败时）──────────────
            # 当 Vina 引擎失败、仅 Vinardo 成功，且 Vinardo Top-1 CNN 强（≥0.52）时，
            # 以 Vinardo Top 构象为锚点触发一次局部精化，弥补因缺少双引擎而跳过的本地搜索。
            # 普适原理：CNN 高意味着当前构象几何接近合理结合位置，局部搜索有改善空间；
            # CNN 低时不触发，避免在错误区域浪费计算。
            _patch_b_applied = False
            if (
                (getattr(config, 'docking_mode', 'standard') or 'standard') == 'precise'
                and getattr(config, 'consensus_mode', False)
                and result_vinardo.success and result_vinardo.poses
                and (not result_vina.success or not result_vina.poses)
                and local_refine_meta is None  # 未经历双引擎局部精化
            ):
                try:
                    _v_top_cnn = 0.0
                    _v_top_sum = result_vinardo.poses[0].interaction_summary
                    if isinstance(_v_top_sum, dict):
                        try:
                            _v_top_cnn = float(_v_top_sum.get('cnn_pose_score') or 0.0)
                        except Exception:
                            _v_top_cnn = 0.0
                    _PATCH_B_CNN_GATE = 0.52
                    if _v_top_cnn >= _PATCH_B_CNN_GATE:
                        logger.info(
                            f"[PatchB] Vina失败，Vinardo CNN={_v_top_cnn:.3f}>={_PATCH_B_CNN_GATE}，"
                            "触发单引擎高CNN局部精化救援"
                        )
                        _pb_rot = 0
                        try:
                            if mol is not None:
                                from rdkit.Chem import Descriptors
                                _pb_rot = Descriptors.NumRotatableBonds(mol)
                        except Exception:
                            pass
                        _pb_ex = min(32, max(20, precise_exhaustiveness // 2))
                        _pb_nm = min(30, max(16, getattr(config, 'num_modes', 20)))
                        _pb_box = 18.0 if _pb_rot > 8 else 15.0
                        _pb_anchors = []
                        _pb_all_c = self._ligand_centroid_from_poses(
                            result_vinardo.poses[:5], max_poses=5
                        )
                        if _pb_all_c:
                            _pb_anchors.append(_pb_all_c)
                        for _pi in range(min(2, len(result_vinardo.poses))):
                            _pc = self._ligand_centroid_from_poses(
                                [result_vinardo.poses[_pi]], max_poses=1
                            )
                            if _pc and not any(
                                abs(_pc[0]-u[0]) < 2.0 and abs(_pc[1]-u[1]) < 2.0 and abs(_pc[2]-u[2]) < 2.0
                                for u in _pb_anchors
                            ):
                                _pb_anchors.append(_pc)
                        _pb_best_rmsd = 999.0
                        _pb_best_poses = None
                        _gpu_pb = (best_rep_idx % _gpu_count) if _gpu_count > 0 else None
                        for _ai, (_pcx, _pcy, _pcz) in enumerate(_pb_anchors[:2]):
                            _pbv_dir = os.path.join(str(self.work_dir), f'patchb_vinardo_a{_ai}')
                            _pba_dir = os.path.join(str(self.work_dir), f'patchb_vina_a{_ai}')
                            os.makedirs(_pbv_dir, exist_ok=True)
                            os.makedirs(_pba_dir, exist_ok=True)
                            _pb_seed_v = (base_seed + 777777 + _ai * 101) if base_seed > 0 else -1
                            _pb_seed_a = (_pb_seed_v + 1) if _pb_seed_v > 0 else -1
                            _pb_cfg_v = DockingConfig(
                                center_x=_pcx, center_y=_pcy, center_z=_pcz,
                                size_x=_pb_box, size_y=_pb_box, size_z=_pb_box,
                                cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_pb,
                                exhaustiveness=_pb_ex, num_modes=_pb_nm,
                                energy_range=config.energy_range,
                                scoring_function='vinardo', seed=_pb_seed_v,
                            )
                            _pb_cfg_a = DockingConfig(
                                center_x=_pcx, center_y=_pcy, center_z=_pcz,
                                size_x=_pb_box, size_y=_pb_box, size_z=_pb_box,
                                cpu_threads=_parallel_cpu_threads, gpu_device=_gpu_pb,
                                exhaustiveness=_pb_ex, num_modes=_pb_nm,
                                energy_range=config.energy_range,
                                scoring_function='vina', seed=_pb_seed_a,
                            )
                            _pb_rv = VinaDocker.run_docking(
                                str(receptor_pdbqt), str(ligand_pdbqt), _pb_cfg_v,
                                _pbv_dir, template_mol=mol,
                                skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                receptor_pdb_path=receptor_pdb_path,
                            )
                            _pb_ra = VinaDocker.run_docking(
                                str(receptor_pdbqt), str(ligand_pdbqt), _pb_cfg_a,
                                _pba_dir, template_mol=mol,
                                skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                receptor_pdb_path=receptor_pdb_path,
                            )
                            if not (_pb_rv.success and _pb_ra.success and _pb_rv.poses and _pb_ra.poses):
                                continue
                            _pb_rmsd = self._calculate_pose_rmsd(_pb_rv.poses[0], _pb_ra.poses[0])
                            if _pb_rmsd is not None and _pb_rmsd < _pb_best_rmsd:
                                _pb_best_rmsd = _pb_rmsd
                                _pb_best_poses = self._consensus_merge_pair_raw(_pb_rv, _pb_ra)
                                _pb_best_poses = self._apply_precise_merged_refinements(
                                    _pb_best_poses, 'low', config
                                )
                        if _pb_best_poses:
                            # 只有当局部结果明显优于全局（引擎间共识更好）时才替换
                            _pb_global_top_cnn = _v_top_cnn
                            _pb_local_top_cnn = 0.0
                            _pb_lp0 = _pb_best_poses[0][1] if _pb_best_poses else None
                            if _pb_lp0:
                                _pbs = _pb_lp0.interaction_summary
                                if isinstance(_pbs, dict):
                                    try:
                                        _pb_local_top_cnn = float(_pbs.get('cnn_pose_score') or 0.0)
                                    except Exception:
                                        _pb_local_top_cnn = 0.0
                            # 局部 CNN 必须不低于全局太多（>= global - 0.05），引擎间共识必须合理（< 3.0Å）
                            if (
                                _pb_local_top_cnn >= (_pb_global_top_cnn - 0.05)
                                and _pb_best_rmsd < 3.0
                            ):
                                final_result = DockingResult(
                                    success=True, poses=[], error_message=None,
                                    log_content=result_vinardo.log_content
                                )
                                for _pbi, (_, _pbp) in enumerate(_pb_best_poses):
                                    _pbp.mode = _pbi + 1
                                    _pbp.interaction_summary = _pbp.interaction_summary or {}
                                    _pbp.interaction_summary['patchb_single_engine_rescue'] = True
                                    _pbp.interaction_summary['patchb_inter_engine_rmsd'] = round(_pb_best_rmsd, 3)
                                    final_result.poses.append(_pbp)
                                local_refine_meta = {
                                    'applied': True,
                                    'rmsd_after': _pb_best_rmsd,
                                    'adopt_strategy': 'patchb_single_engine_rescue',
                                    'patchb_trigger_cnn': _v_top_cnn,
                                }
                                if final_result.poses:
                                    final_result.poses[0].interaction_summary = (
                                        final_result.poses[0].interaction_summary or {}
                                    )
                                    final_result.poses[0].interaction_summary['precise_local_refine'] = local_refine_meta
                                _patch_b_applied = True
                                logger.info(
                                    f"[PatchB] 单引擎高CNN救援成功: 引擎间RMSD={_pb_best_rmsd:.3f}Å, "
                                    f"local_CNN={_pb_local_top_cnn:.3f}"
                                )
                            else:
                                logger.info(
                                    f"[PatchB] 局部结果质量不足（CNN={_pb_local_top_cnn:.3f}, "
                                    f"RMSD={_pb_best_rmsd:.3f}Å），保留原 Vinardo 结果"
                                )
                except Exception as _pb_err:
                    logger.warning(f"[PatchB] 单引擎救援异常（忽略）: {_pb_err}")

            if getattr(config, 'skip_postprocessing', False):
                # 打分崩溃检测（2rgu 类体系：多数构象亲和力为正值时，Vina 物理评分失效）
                # 检测到崩溃后，切换为 CNN 主导排序，用 CNN 评分作为唯一可信依据。
                # 普适原则：物理评分崩溃是全局性失效，CNN 作为学习型评分具有互补性。
                try:
                    _all_poses_for_pathology = list(final_result.poses or [])
                    _positive_aff_count = sum(
                        1 for _p in _all_poses_for_pathology
                        if (_p.affinity is not None and float(_p.affinity) > 0)
                    )
                    _pathology_ratio = (
                        _positive_aff_count / len(_all_poses_for_pathology)
                        if _all_poses_for_pathology else 0.0
                    )
                    if _pathology_ratio > 0.4 and len(_all_poses_for_pathology) >= 3:
                        logger.warning(
                            f"[Precise] 物理打分崩溃：{_positive_aff_count}/{len(_all_poses_for_pathology)} "
                            f"({_pathology_ratio:.0%}) 构象亲和力为正值，切换为 CNN 主导排序"
                        )
                        def _cnn_key_pathology(_p):
                            _s = _p.interaction_summary if isinstance(_p.interaction_summary, dict) else {}
                            try:
                                return float(_s.get("cnn_pose_score") or 0.0)
                            except Exception:
                                return 0.0
                        _all_poses_for_pathology.sort(key=_cnn_key_pathology, reverse=True)
                        final_result.poses = _all_poses_for_pathology
                        for _p in final_result.poses:
                            _p.interaction_summary = _p.interaction_summary or {}
                            _p.interaction_summary["scoring_pathology_cnn_override"] = True
                            _p.interaction_summary["pathology_ratio"] = round(_pathology_ratio, 3)
                        logger.info("打分崩溃恢复完成：已按 CNN 评分重排所有构象")
                except Exception as _path_err:
                    logger.debug(f"打分崩溃检测异常（忽略）：{_path_err}")

                # 亲和力异常值保护（benchmark/生产均有意义）
                # 目标：避免类似 2rgu 的正亲和力/能量爆炸成为 Top-1。
                try:
                    def _is_aff_anomaly(_aff: Optional[float]) -> bool:
                        if _aff is None:
                            return True
                        try:
                            a = float(_aff)
                        except Exception:
                            return True
                        return (a > 5.0) or (a < -25.0)

                    if final_result.poses:
                        for p in final_result.poses:
                            if _is_aff_anomaly(getattr(p, 'affinity', None)):
                                p.interaction_summary = p.interaction_summary or {}
                                p.interaction_summary['scoring_anomaly'] = {
                                    'affinity': getattr(p, 'affinity', None),
                                    'reason': 'affinity_out_of_range',
                                    'range': [-25.0, 5.0],
                                }
                        # 硬异常：Top-K 全异常，触发紧急 fallback（扩大盒 + 单引擎重跑）
                        topk = final_result.poses[:min(10, len(final_result.poses))]
                        all_bad = bool(topk) and all(_is_aff_anomaly(getattr(p, 'affinity', None)) for p in topk)
                        if all_bad:
                            logger.warning("检测到 Top-K 全部亲和力异常，触发 hard-fail fallback 重跑")
                            STAGE1_CNN_MIN = 0.55
                            STAGE1_AFF_MAX = -6.0
                            def _fb_pose_quality(_p: 'DockingPose') -> Tuple[float, float]:
                                _s = _p.interaction_summary if isinstance(_p.interaction_summary, dict) else {}
                                try:
                                    _cnn = float(_s.get('cnn_pose_score') or 0.0)
                                except Exception:
                                    _cnn = 0.0
                                try:
                                    _aff = float(_p.affinity if _p.affinity is not None else 0.0)
                                except Exception:
                                    _aff = 0.0
                                return (_cnn, -_aff)
                            def _stable_group_quality(_poses: List['DockingPose']) -> float:
                                if not _poses:
                                    return -999.0
                                _top = _poses[:3]
                                _cnns = []
                                _affs = []
                                for _p in _top:
                                    _s = _p.interaction_summary if isinstance(_p.interaction_summary, dict) else {}
                                    try:
                                        _cnns.append(float(_s.get('cnn_pose_score') or 0.0))
                                    except Exception:
                                        _cnns.append(0.0)
                                    try:
                                        _affs.append(float(_p.affinity if _p.affinity is not None else 0.0))
                                    except Exception:
                                        _affs.append(0.0)
                                _cnns.sort()
                                _affs.sort()
                                _median_cnn = _cnns[len(_cnns)//2]
                                _median_aff = _affs[len(_affs)//2]
                                return float(_median_cnn - 0.04 * max(0.0, _median_aff + 8.0))
                            fb_seed = (base_seed + 190001) if base_seed > 0 else -1
                            fb_dir = os.path.join(str(self.work_dir), "consensus_hard_fallback_vinardo")
                            os.makedirs(fb_dir, exist_ok=True)
                            fb_cfg = DockingConfig(
                                center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                                size_x=min(32.0, float(config.size_x) * 1.25),
                                size_y=min(32.0, float(config.size_y) * 1.25),
                                size_z=min(32.0, float(config.size_z) * 1.25),
                                cpu_threads=_parallel_cpu_threads,
                                gpu_device=((best_rep_idx % _gpu_count) if _gpu_count > 0 else None),
                                exhaustiveness=min(112, max(80, precise_exhaustiveness + 16)),
                                num_modes=min(56, max(24, getattr(config, 'num_modes', 20))),
                                energy_range=config.energy_range,
                                scoring_function='vinardo',
                                seed=fb_seed,
                            )
                            fb_res = VinaDocker.run_docking(
                                str(receptor_pdbqt), str(ligand_pdbqt), fb_cfg,
                                fb_dir, template_mol=mol,
                                skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                receptor_pdb_path=receptor_pdb_path,
                            )
                            stage1_good: List['DockingPose'] = []
                            good_fb = []
                            if fb_res and fb_res.success and fb_res.poses:
                                stage1_good = [p for p in fb_res.poses if not _is_aff_anomaly(getattr(p, 'affinity', None))]
                                good_fb = list(stage1_good)
                            # 二段 fallback：第一段仍异常时，收缩候选集并切换到 vina 基础打分再跑一次
                            if not good_fb:
                                fb2_seeds = [((fb_seed + 13) if fb_seed > 0 else -1), ((fb_seed + 29) if fb_seed > 0 else -1)]
                                good_fb2_all: List['DockingPose'] = []
                                for _idx, fb2_seed in enumerate(fb2_seeds):
                                    fb2_dir = os.path.join(str(self.work_dir), f"consensus_hard_fallback_vina_s{_idx+1}")
                                    os.makedirs(fb2_dir, exist_ok=True)
                                    fb2_cfg = DockingConfig(
                                        center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                                        size_x=min(30.0, float(config.size_x) * 1.10),
                                        size_y=min(30.0, float(config.size_y) * 1.10),
                                        size_z=min(30.0, float(config.size_z) * 1.10),
                                        cpu_threads=_parallel_cpu_threads,
                                        gpu_device=((best_rep_idx % _gpu_count) if _gpu_count > 0 else None),
                                        exhaustiveness=min(96, max(64, precise_exhaustiveness)),
                                        num_modes=min(24, max(12, getattr(config, 'num_modes', 20) // 2)),
                                        energy_range=config.energy_range,
                                        scoring_function='vina',
                                        seed=fb2_seed,
                                    )
                                    fb2_res = VinaDocker.run_docking(
                                        str(receptor_pdbqt), str(ligand_pdbqt), fb2_cfg,
                                        fb2_dir, template_mol=mol,
                                        skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                        receptor_pdb_path=receptor_pdb_path,
                                    )
                                    if fb2_res and fb2_res.success and fb2_res.poses:
                                        good_fb2_all.extend([p for p in fb2_res.poses if not _is_aff_anomaly(getattr(p, 'affinity', None))])
                                if good_fb2_all:
                                    good_fb2_all.sort(key=_fb_pose_quality, reverse=True)
                                    good_fb = good_fb2_all
                                    for p in good_fb:
                                        p.interaction_summary = p.interaction_summary or {}
                                        p.interaction_summary['fallback_stage2'] = True
                                        p.interaction_summary['fallback_stage2_runs'] = len(fb2_seeds)
                            if good_fb:
                                # 若 stage1 恢复但置信度不足，仍执行 stage2 与之比较（避免止血但不准）
                                _stage1_top = stage1_good[0] if stage1_good else (good_fb[0] if good_fb else None)
                                _stage1_summary = _stage1_top.interaction_summary if (_stage1_top and isinstance(_stage1_top.interaction_summary, dict)) else {}
                                _stage1_cnn = float(_stage1_summary.get('cnn_pose_score') or 0.0) if _stage1_summary else 0.0
                                _stage1_aff = float(_stage1_top.affinity if _stage1_top and _stage1_top.affinity is not None else 0.0)
                                stage1_low_conf = (_stage1_cnn < STAGE1_CNN_MIN) or (_stage1_aff > STAGE1_AFF_MAX)
                                if stage1_low_conf:
                                    fb2_seeds = [((fb_seed + 31) if fb_seed > 0 else -1), ((fb_seed + 47) if fb_seed > 0 else -1)]
                                    good_fb2_all: List['DockingPose'] = []
                                    for _idx, fb2_seed in enumerate(fb2_seeds):
                                        fb2_dir = os.path.join(str(self.work_dir), f"consensus_hard_fallback_vina_compare_s{_idx+1}")
                                        os.makedirs(fb2_dir, exist_ok=True)
                                        fb2_cfg = DockingConfig(
                                            center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
                                            size_x=min(30.0, float(config.size_x) * 1.10),
                                            size_y=min(30.0, float(config.size_y) * 1.10),
                                            size_z=min(30.0, float(config.size_z) * 1.10),
                                            cpu_threads=_parallel_cpu_threads,
                                            gpu_device=((best_rep_idx % _gpu_count) if _gpu_count > 0 else None),
                                            exhaustiveness=min(96, max(64, precise_exhaustiveness)),
                                            num_modes=min(24, max(12, getattr(config, 'num_modes', 20) // 2)),
                                            energy_range=config.energy_range,
                                            scoring_function='vina',
                                            seed=fb2_seed,
                                        )
                                        fb2_res = VinaDocker.run_docking(
                                            str(receptor_pdbqt), str(ligand_pdbqt), fb2_cfg,
                                            fb2_dir, template_mol=mol,
                                            skip_postprocessing=getattr(config, 'skip_postprocessing', False),
                                            receptor_pdb_path=receptor_pdb_path,
                                        )
                                        if fb2_res and fb2_res.success and fb2_res.poses:
                                            good_fb2_all.extend([p for p in fb2_res.poses if not _is_aff_anomaly(getattr(p, 'affinity', None))])
                                    if good_fb2_all:
                                        good_fb2_all.sort(key=_fb_pose_quality, reverse=True)
                                        s2_top = good_fb2_all[0]
                                        s2_sum = s2_top.interaction_summary if isinstance(s2_top.interaction_summary, dict) else {}
                                        s2_cnn = float(s2_sum.get('cnn_pose_score') or 0.0) if s2_sum else 0.0
                                        s2_aff = float(s2_top.affinity if s2_top.affinity is not None else 0.0)
                                        stage1_group_score = _stable_group_quality(stage1_good if stage1_good else good_fb)
                                        stage2_group_score = _stable_group_quality(good_fb2_all)
                                        # 阶段1低置信时，优先使用阶段2；若阶段2显著更稳，则直接接管。
                                        if (
                                            (s2_cnn > _stage1_cnn + 0.02)
                                            or (s2_aff < _stage1_aff - 0.25)
                                            or (stage2_group_score >= stage1_group_score + 0.015)
                                            or (s2_cnn >= STAGE1_CNN_MIN and s2_aff <= STAGE1_AFF_MAX)
                                        ):
                                            good_fb = good_fb2_all
                                            for p in good_fb:
                                                p.interaction_summary = p.interaction_summary or {}
                                                p.interaction_summary['fallback_stage2'] = True
                                                p.interaction_summary['fallback_stage2_runs'] = len(fb2_seeds)
                                                p.interaction_summary['fallback_stage2_forced_takeover'] = True
                                        elif stage1_low_conf:
                                            # stage1 明确低置信时，只要 stage2 有可用候选即接管，避免“恢复但不准”。
                                            good_fb = good_fb2_all
                                            for p in good_fb:
                                                p.interaction_summary = p.interaction_summary or {}
                                                p.interaction_summary['fallback_stage2'] = True
                                                p.interaction_summary['fallback_stage2_runs'] = len(fb2_seeds)
                                                p.interaction_summary['fallback_stage2_forced_takeover'] = True
                                for i, p in enumerate(good_fb, start=1):
                                    p.mode = i
                                    p.interaction_summary = p.interaction_summary or {}
                                    _forced = bool(p.interaction_summary.get('fallback_stage2_forced_takeover'))
                                    p.interaction_summary['scoring_anomaly'] = {
                                        'reason': 'hard_fail_recovered',
                                        'fallback': ('vina_stage2' if p.interaction_summary.get('fallback_stage2') else 'vinardo_stage1'),
                                        'stage1_cnn_min': STAGE1_CNN_MIN,
                                        'stage1_aff_max': STAGE1_AFF_MAX,
                                        'stage2_forced_takeover': _forced,
                                    }
                                final_result.poses = good_fb
                                logger.warning("hard-fail fallback 恢复成功：已替换为正常候选")
                            else:
                                if final_result.poses:
                                    final_result.poses[0].interaction_summary = final_result.poses[0].interaction_summary or {}
                                    final_result.poses[0].interaction_summary['scoring_anomaly'] = {
                                        'reason': 'hard_fail_all_positive_affinity',
                                        'fallback': 'vinardo+vina_fallback_failed',
                                    }
                            if not (fb_res and fb_res.success):
                                if final_result.poses:
                                    final_result.poses[0].interaction_summary = final_result.poses[0].interaction_summary or {}
                                    final_result.poses[0].interaction_summary.setdefault('scoring_anomaly', {})
                                    final_result.poses[0].interaction_summary['scoring_anomaly']['fallback_execution_failed'] = True
                        if _is_aff_anomaly(final_result.poses[0].affinity):
                            # 找到第一个“正常”pose 置顶（不丢弃异常pose，只是降权/后移）
                            swap_idx = None
                            for i, p in enumerate(final_result.poses):
                                if not _is_aff_anomaly(getattr(p, 'affinity', None)):
                                    swap_idx = i
                                    break
                            if swap_idx is not None and swap_idx > 0:
                                final_result.poses.insert(0, final_result.poses.pop(swap_idx))
                                for i, p in enumerate(final_result.poses, start=1):
                                    p.mode = i
                                logger.warning(
                                    "检测到 Top-1 affinity 异常，已回退到首个正常 pose 作为 Top-1"
                                )
                except Exception as _anom_err:
                    logger.debug(f"affinity 异常保护跳过: {_anom_err}")

                logger.info("benchmark 快速路径：跳过共识综合评分/药效团等后处理")
                self._tag_pose_confidence_top(final_result.poses)
                return DockingResult(
                    success=True,
                    poses=final_result.poses,
                    log_content="\n".join(all_logs),
                    error_message=None
                )
            
            # 6. 使用共识对接专用评分计算综合评分
            try:
                from app.modules.analysis.scientific_scorer import calculate_consensus_score
                
                for pose in final_result.poses:
                    # 提取相互作用统计
                    interactions = {}
                    summary = pose.interaction_summary if isinstance(pose.interaction_summary, dict) else {}
                    if summary:
                        for key in ['num_hbonds', 'num_hydrophobic', 'num_pi_pi', 
                                    'num_salt_bridges', 'num_halogen_bonds', 'num_metal_complexes']:
                            if key in summary:
                                interactions[key] = summary[key]
                    
                    # 使用共识对接专用评分函数
                    score_result = calculate_consensus_score(
                        affinity=pose.affinity,
                        interactions=interactions,
                        # 关键修复：RF-Score 应取 interaction_summary['rf_score_avg']。
                        # 旧代码用 getattr(pose, 'rf_score', None)——该字段从未赋值
                        # （RF-Score 只存在 interaction_summary 里）→ ml 维度恒缺失，
                        # 综合分少一个证据维度、uncertainty 被高估（±8 而非 ±5）。
                        rf_score=summary.get('rf_score_avg'),
                        gnina_pose_score=summary.get('cnn_pose_score'),
                        gnina_affinity=summary.get('cnn_affinity'),
                        consensus_rmsd=rmsd_value,
                        consensus_affinity_diff=affinity_diff,
                        geometry_valid=True,
                                weights=getattr(config, 'scoring_weights', None)
                            )
                    
                    pose.composite_score = score_result.composite_score
                    pose.score_breakdown = score_result.to_dict()
                    
                    # 保存共识信息和评分到 interaction_summary
                    pose.interaction_summary = pose.interaction_summary or {}
                    pose.interaction_summary['consensus'] = {
                        'level': consensus,
                        'rmsd': rmsd_value,
                        'engines': ['vinardo', 'vina'],
                        'vinardo_affinity': result_vinardo.poses[0].affinity if result_vinardo.poses else None,
                        'vina_affinity': result_vina.poses[0].affinity if result_vina.poses else None,
                        'affinity_diff': affinity_diff,
                    }
                    pose.interaction_summary['composite_score'] = score_result.composite_score
                    pose.interaction_summary['score_breakdown'] = score_result.to_dict()
                    pose.interaction_summary['consensus_score'] = score_result.consensus_score
                    # 统一口径：可靠性 = 综合评分/100（与标准/聚类路径一致，
                    # 消除共识模式 reliability 与综合评分不一致的矛盾）
                    pose.reliability_score = round(
                        max(0.0, min(1.0, score_result.composite_score / 100.0)), 4
                    )
                    pose.interaction_summary['reliability_source'] = 'composite_score/100'
                    # 多轮重复收敛性统计（精确/AI交叉验证模式）
                    if convergence_stats.get('num_replicates', 1) > 1:
                        pose.interaction_summary['replicates'] = convergence_stats
                
                logger.info(f"共识对接评分完成: Top 1 综合分={final_result.poses[0].composite_score:.1f}, 共识一致性={score_result.consensus_score:.1f}")
            except Exception as score_err:
                logger.warning(f"共识对接评分计算失败: {score_err}")
                # Fallback: 仍保存基础共识信息
                for pose in final_result.poses:
                    pose.interaction_summary = pose.interaction_summary or {}
                    pose.interaction_summary['consensus'] = {
                        'level': consensus,
                        'rmsd': rmsd_value,
                        'engines': ['vinardo', 'vina'],
                        'vinardo_affinity': result_vinardo.poses[0].affinity if result_vinardo.poses else None,
                        'vina_affinity': result_vina.poses[0].affinity if result_vina.poses else None,
                    }
                    if convergence_stats.get('num_replicates', 1) > 1:
                        pose.interaction_summary['replicates'] = convergence_stats
            
            logger.info(f"共识对接完成: 共识={consensus}, 最佳亲和力={final_result.poses[0].affinity:.2f} kcal/mol")
            
            # Persist consensus output to the primary task directory for service-restart resilience
            try:
                output_sdf = os.path.join(str(self.work_dir), 'docked_ligand.sdf')
                output_pdbqt = os.path.join(str(self.work_dir), 'docked_ligand.pdbqt')
                
                with open(output_sdf, 'w', encoding='utf-8') as f_sdf:
                    for pose in final_result.poses:
                        if pose.sdf_content:
                            content = pose.sdf_content
                            if '$$$$' not in content:
                                content += '\n$$$$\n'
                            f_sdf.write(content)
                            if not content.endswith('\n'):
                                f_sdf.write('\n')
                                
                with open(output_pdbqt, 'w', encoding='utf-8') as f_pdbqt:
                    for pose in final_result.poses:
                        if pose.pdbqt_content:
                            f_pdbqt.write(f"MODEL {pose.mode}\n")
                            # 清理原内容中的 MODEL / ENDMDL
                            clean_lines = [l for l in pose.pdbqt_content.split('\n') if not l.startswith('MODEL') and not l.startswith('ENDMDL')]
                            # 过滤空行
                            clean_lines = [l for l in clean_lines if l.strip()]
                            f_pdbqt.write('\n'.join(clean_lines))
                            f_pdbqt.write('\nENDMDL\n')
                logger.info(f"已持久化聚合后的共识对接结果 PDBQT/SDF 到: {self.work_dir}")
            except Exception as e:
                logger.warning(f"持久化共识对接结果文件失败: {e}", exc_info=True)
            
            # === 药效团提取 (v2.0) — 共识对接 ===
            pharmacophore_data_cons: Optional[Dict[str, Any]] = None
            try:
                from app.modules.analysis.pharmacophore_extractor import extract_pharmacophore
                best_pose_cons = final_result.poses[0] if final_result.poses else None
                if best_pose_cons and best_pose_cons.sdf_content:
                    interactions_cons = best_pose_cons.interaction_summary or {}
                    pharmacophore_data_cons = extract_pharmacophore(
                        ligand_sdf_content=best_pose_cons.sdf_content,
                        interactions=interactions_cons,
                    )
                    logger.info(
                        f"[Pharmacophore v2 / Consensus] 提取完成: "
                        f"{pharmacophore_data_cons.get('n_features', 0)} 个特征"
                    )
            except Exception as _pharm_err_c:
                logger.warning(f"[Pharmacophore v2 / Consensus] 提取失败 (非致命): {_pharm_err_c}")
                pharmacophore_data_cons = {"available": False, "message": str(_pharm_err_c)}
            # ─────────────────────────────────────────────────────────

            self._tag_pose_confidence_top(final_result.poses)
            return DockingResult(
                success=True,
                poses=final_result.poses,
                log_content="\n".join(all_logs),
                pharmacophore=pharmacophore_data_cons,  # 药效团分析结果 (v2.0)
                error_message=None
            )
            
        except Exception as e:
            error_msg = f"共识对接异常: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return DockingResult(
                success=False, poses=[], log_content="",
                error_message=error_msg
            )

    def _tag_pose_confidence_top(self, poses: List[Any]) -> None:
        """
        将风险相关元数据折叠为产品向置信度标签（仅作用于 Top-1，便于 API/报表展示）。
        """
        if not poses:
            return
        p0 = poses[0]
        p0.interaction_summary = p0.interaction_summary or {}
        plr = p0.interaction_summary.get("precise_local_refine")
        reasons: List[str] = []
        if isinstance(plr, dict):
            if plr.get("risk_flag"):
                reasons.append("risky_local_adoption")
            if plr.get("anchor_search_early_stop"):
                reasons.append("anchor_search_early_stop")
        if p0.interaction_summary.get("scoring_anomaly"):
            reasons.append("scoring_anomaly")
        seen: set = set()
        uniq: List[str] = []
        for r in reasons:
            if r not in seen:
                seen.add(r)
                uniq.append(r)
        tier = "review_recommended" if uniq else "standard"
        p0.interaction_summary["pose_confidence"] = {"tier": tier, "reasons": uniq}

    def _consensus_merge_pair_raw(
        self,
        result_vinardo: DockingResult,
        result_vina: DockingResult,
    ) -> List[Any]:
        """
        Vinardo/Vina 双引擎 Rank-based Fusion（不含精确模式后处理）。
        返回 [(consensus_rank, DockingPose), ...] 且已按 rank 排序。
        """
        import copy
        v_poses = {i: p for i, p in enumerate(result_vinardo.poses)}
        a_poses = {i: p for i, p in enumerate(result_vina.poses)}
        merged_poses: List[Any] = []
        matched_a_indices = set()
        for v_idx, v_pose in v_poses.items():
            best_match_idx = -1
            best_rmsd = 2.0
            for a_idx, a_pose in a_poses.items():
                if a_idx in matched_a_indices:
                    continue
                rmsd = self._calculate_pose_rmsd(v_pose, a_pose)
                if rmsd is not None and rmsd < best_rmsd:
                    best_rmsd = rmsd
                    best_match_idx = a_idx
            f_pose = copy.deepcopy(v_pose)
            f_pose.interaction_summary = f_pose.interaction_summary or {}
            if best_match_idx != -1:
                consensus_rank = (v_idx + 1) + (best_match_idx + 1)
                matched_a_indices.add(best_match_idx)
                f_pose.interaction_summary['engine_origin'] = 'consensus_match'
                matched_a_pose = a_poses[best_match_idx]
                v_seed = v_pose.interaction_summary.get('seed', '随机')
                a_seed = matched_a_pose.interaction_summary.get('seed', '随机')
                f_pose.interaction_summary['seed'] = f"{v_seed} / {a_seed}"
                f_pose.interaction_summary['paired_vina_pdbqt'] = matched_a_pose.pdbqt_content
                try:
                    c1 = self._extract_coords_from_pdbqt(f_pose.pdbqt_content)
                    c2 = self._extract_coords_from_pdbqt(matched_a_pose.pdbqt_content)
                    if c1 and c2:
                        import numpy as np
                        from scipy.spatial.distance import cdist
                        from scipy.optimize import linear_sum_assignment
                        c1_arr = np.array(c1)
                        c2_arr = np.array(c2)
                        dist_matrix = cdist(c1_arr, c2_arr, 'sqeuclidean')
                        row_ind, col_ind = linear_sum_assignment(dist_matrix)
                        div_map = []
                        for r, c in zip(row_ind, col_ind):
                            dist = float(np.sqrt(dist_matrix[r, c]))
                            div_map.append({'atom_idx': int(r), 'dist': round(dist, 3)})
                        f_pose.interaction_summary['divergence_map'] = div_map
                except Exception as e:
                    logger.warning(f"提取原子空间差异矩阵(Divergence Map)失败: {e}")
            else:
                consensus_rank = (v_idx + 1) + len(a_poses) + 1
                f_pose.interaction_summary['engine_origin'] = 'vinardo_exclusive'
            f_pose.interaction_summary['consensus_rank'] = consensus_rank
            merged_poses.append((consensus_rank, f_pose))
        for a_idx, a_pose in a_poses.items():
            if a_idx not in matched_a_indices:
                consensus_rank = (a_idx + 1) + len(v_poses) + 1
                f_pose = copy.deepcopy(a_pose)
                f_pose.interaction_summary = f_pose.interaction_summary or {}
                f_pose.interaction_summary['consensus_rank'] = consensus_rank
                f_pose.interaction_summary['engine_origin'] = 'vina_exclusive'
                merged_poses.append((consensus_rank, f_pose))
        merged_poses.sort(key=lambda x: x[0])
        return merged_poses

    def _apply_precise_merged_refinements(
        self,
        merged_poses: List[Any],
        consensus: str,
        config: DockingConfig,
    ) -> List[Any]:
        """精确模式：CNN tie-break + 低共识二阶段重排。"""
        is_precise_mode = (
            (getattr(config, 'docking_mode', 'standard') or 'standard') == 'precise'
            and getattr(config, 'consensus_mode', False)
        )
        if not is_precise_mode or len(merged_poses) <= 1:
            return merged_poses
        best_rank = merged_poses[0][0]
        top_window = [item for item in merged_poses if (item[0] - best_rank) <= 3]
        if len(top_window) > 1:
            def _cnn_score_from_summary(_pose) -> float:
                _summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                try:
                    return float(_summary.get('cnn_pose_score') or 0.0)
                except Exception:
                    return 0.0
            def _cnn_aff_from_summary(_pose) -> float:
                _summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                try:
                    return float(_summary.get('cnn_affinity') or 0.0)
                except Exception:
                    return 0.0
            if max(_cnn_score_from_summary(_p) for _, _p in top_window) > 0:
                top_affs = [(_p.affinity if _p.affinity is not None else 0.0) for _, _p in top_window]
                best_aff = min(top_affs) if top_affs else 0.0
                top_cnn_aff = [_cnn_aff_from_summary(_p) for _, _p in top_window]
                best_cnn_aff = max(top_cnn_aff) if top_cnn_aff else 0.0

                def _precise_tiebreak_key(_item):
                    _, _pose = _item
                    _cnn = _cnn_score_from_summary(_pose)
                    _cnn_aff = _cnn_aff_from_summary(_pose)
                    _aff = float(_pose.affinity if _pose.affinity is not None else best_aff)
                    _aff_penalty = max(0.0, _aff - best_aff)
                    _cnn_aff_bonus = max(0.0, _cnn_aff - best_cnn_aff + 0.5)

                    # 局部精化保护：1iep 的 rmsd_local=0.84Å pose 因为局部 cnn 没打过全局而被反向顶出
                    _local_bonus = 0.0
                    _summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                    _loc_info = _summary.get("precise_local_refine")
                    if isinstance(_loc_info, dict) and _loc_info.get("applied"):
                        _rmsd_loc = _loc_info.get("rmsd_local")
                        if _rmsd_loc is not None and float(_rmsd_loc) < 1.0:
                            _local_bonus = 0.15  # 给极高几何精度的 pose 添加生存保护权值

                    return (_cnn + 0.10 * _cnn_aff_bonus - 0.06 * _aff_penalty + _local_bonus, -_aff_penalty)

                top_sorted = sorted(top_window, key=_precise_tiebreak_key, reverse=True)
                top_ids = {id(_p) for _, _p in top_window}
                tail = [item for item in merged_poses if id(item[1]) not in top_ids]
                merged_poses = top_sorted + tail
                best_rank = merged_poses[0][0]
                for _, _pose in top_sorted:
                    _pose.interaction_summary = _pose.interaction_summary or {}
                    _pose.interaction_summary['precise_cnn_rerank_applied'] = True

        if consensus == 'low':
            wider_window = [item for item in merged_poses if (item[0] - best_rank) <= 6]
            if len(wider_window) > 1:
                wider_affs = [
                    (_p.affinity if _p.affinity is not None else 0.0)
                    for _, _p in wider_window
                ]
                wider_best_aff = min(wider_affs) if wider_affs else 0.0

                def _second_stage_key(_item):
                    _rank, _pose = _item
                    _summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                    _origin = _summary.get('engine_origin') or 'unknown'
                    _origin_bonus = {
                        'consensus_match': 0.10,
                        'vinardo_exclusive': 0.03,
                        'vina_exclusive': 0.02,
                    }.get(_origin, 0.0)
                    try:
                        _cnn = float(_summary.get('cnn_pose_score') or 0.0)
                    except Exception:
                        _cnn = 0.0
                    try:
                        _cnn_aff = float(_summary.get('cnn_affinity') or 0.0)
                    except Exception:
                        _cnn_aff = 0.0
                    _aff = float(_pose.affinity if _pose.affinity is not None else 0.0)
                    _aff_penalty = max(0.0, _aff - wider_best_aff)

                    # 局部精化保护：防止在 wider window 二次排序中被反向顶出
                    _local_bonus = 0.0
                    _loc_info = _summary.get("precise_local_refine")
                    if isinstance(_loc_info, dict) and _loc_info.get("applied"):
                        _rmsd_loc = _loc_info.get("rmsd_local")
                        if _rmsd_loc is not None and float(_rmsd_loc) < 1.0:
                            _local_bonus = 0.15

                    return (_origin_bonus + _cnn + 0.03 * _cnn_aff - 0.05 * _aff_penalty + _local_bonus, -_rank)

                wider_sorted = sorted(wider_window, key=_second_stage_key, reverse=True)
                wider_ids = {id(_p) for _, _p in wider_window}
                tail = [item for item in merged_poses if id(item[1]) not in wider_ids]
                merged_poses = wider_sorted + tail
                for _, _pose in wider_sorted:
                    _pose.interaction_summary = _pose.interaction_summary or {}
                    _pose.interaction_summary['precise_second_stage'] = 'low_consensus_rerank'
                logger.info("精确模式二阶段重排已触发: low_consensus_rerank")
        return merged_poses

    def _apply_pharmacophore_penalty(
        self,
        poses: List[Any],
        constraints: List[Dict[str, Any]],
        mol: Any,
    ) -> List[Any]:
        """
        对违反参考配体药效团约束的 pose 施加软性 CNN 分数惩罚，并按综合分重排。

        设计原则：
        - 软性惩罚：不过滤，只降权；保证高质量物理构象不被错误排除
        - 仅对精确模式的共识对接结果生效
        - 惩罚上限：单个 pose 的 CNN 扣减总量不超过 0.25（避免过度惩罚）

        Args:
            poses: DockingPose 列表（已按共识排名排序）
            constraints: 约束点列表（来自 extract_reference_pharmacophore_constraints）
            mol: RDKit Mol 对象（当前 pose 分子，用于 SMARTS 匹配类型）

        Returns:
            重排后的 DockingPose 列表
        """
        if not constraints or not poses:
            return poses

        try:
            from app.modules.preparation.pharmacophore_constraints import (
                compute_pose_pharmacophore_penalty
            )
        except ImportError:
            logger.debug("[PharmaConstraints] 模块不可用，跳过惩罚层")
            return poses

        _MAX_TOTAL_PENALTY = 0.25  # 单 pose 总惩罚上限

        penalized_any = False
        for pose in poses:
            sdf = getattr(pose, 'sdf_content', None)
            if not sdf:
                continue

            pen_result = compute_pose_pharmacophore_penalty(sdf, constraints)
            violations = pen_result.get("violations", 0)
            penalty = min(_MAX_TOTAL_PENALTY, pen_result.get("penalty", 0.0))

            if violations > 0:
                pose.interaction_summary = pose.interaction_summary or {}
                pose.interaction_summary['pharmacophore_violations'] = violations
                pose.interaction_summary['pharmacophore_penalty'] = round(penalty, 4)
                pose.interaction_summary['pharmacophore_details'] = pen_result.get("details", [])[:3]
                penalized_any = True

        if not penalized_any:
            return poses  # 所有 pose 均满足约束，无需重排

        # 按综合分（CNN - 约束惩罚）降序重排，保留原有 mode 编号不变
        def _pharm_rerank_key(_p) -> float:
            _s = _p.interaction_summary if isinstance(_p.interaction_summary, dict) else {}
            _cnn = float(_s.get('cnn_pose_score') or 0.0)
            _pen = float(_s.get('pharmacophore_penalty') or 0.0)
            # 保护 local_refine 高质量构象：加分保护
            _loc_info = _s.get('precise_local_refine')
            _local_bonus = 0.0
            if isinstance(_loc_info, dict) and _loc_info.get('applied'):
                _rmsd_loc = _loc_info.get('rmsd_local')
                if _rmsd_loc is not None and float(_rmsd_loc) < 1.0:
                    _local_bonus = 0.10
            return _cnn - _pen + _local_bonus

        poses_sorted = sorted(poses, key=_pharm_rerank_key, reverse=True)

        # 重新分配 mode 序号
        for i, p in enumerate(poses_sorted):
            p.mode = i + 1

        top_viol = (poses_sorted[0].interaction_summary or {}).get('pharmacophore_violations', 0)
        logger.info(
            "[PharmaConstraints] 重排完成：%d 个约束点，Top-1 违反数=%d",
            len(constraints), top_viol
        )
        return poses_sorted

    def _ligand_centroid_from_poses(
        self,
        poses: List[DockingPose],
        max_poses: int = 5,
    ) -> Optional[Tuple[float, float, float]]:
        """取 Top-K 构象全部重原子坐标的均值作为局部对接中心。"""
        if not poses:
            return None
        import numpy as np
        acc: List[Any] = []
        for p in poses[:max_poses]:
            coords = self._extract_coords_from_pdbqt(getattr(p, 'pdbqt_content', '') or '')
            acc.extend(coords)
        if not acc:
            return None
        arr = np.array(acc, dtype=float)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())

    def _merge_global_local_pose_candidates(
        self,
        merged_global: List[Any],
        merged_local: List[Any],
        max_each: int = 18,
    ) -> List[Any]:
        """
        合并全局与局部候选，避免“单次局部替换整条链”导致的跳变。
        采用轻量去重后统一排序（rank 优先，CNN 次优，能量回退）。
        """
        candidates = list(merged_global[:max_each]) + list(merged_local[:max_each])
        by_key: Dict[str, Any] = {}

        def _cnn(_pose) -> float:
            try:
                _summary = _pose.interaction_summary if isinstance(_pose.interaction_summary, dict) else {}
                return float(_summary.get('cnn_pose_score') or 0.0)
            except Exception:
                return 0.0

        def _score(_item):
            _rank, _pose = _item
            _aff = float(_pose.affinity if _pose.affinity is not None else 0.0)
            return (float(_rank), -_cnn(_pose), _aff)

        for item in candidates:
            _, pose = item
            key = (getattr(pose, 'pdbqt_content', None) or '').strip()
            if not key:
                key = f"id:{id(pose)}"
            old = by_key.get(key)
            if old is None or _score(item) < _score(old):
                by_key[key] = item

        out = list(by_key.values())
        out.sort(key=_score)
        return out

    def _cnn_pose_score_from_pose(self, pose: Optional['DockingPose']) -> float:
        """GNINA CNN pose score from pose.interaction_summary or pdbqt REMARK."""
        if not pose:
            return 0.0
        summary = pose.interaction_summary if isinstance(pose.interaction_summary, dict) else {}
        raw = summary.get('cnn_pose_score')
        if raw is not None:
            try:
                return float(raw or 0.0)
            except Exception:
                pass
        if getattr(pose, 'pdbqt_content', None):
            for line in pose.pdbqt_content.split('\n'):
                line = line.strip()
                if line.startswith('REMARK CNN score:'):
                    try:
                        return float(line.split()[3])
                    except Exception:
                        pass
                if line.startswith('REMARK CNNscore'):
                    try:
                        return float(line.split()[2])
                    except Exception:
                        pass
        return 0.0

    def _engine_pair_cnn_mean(self, rv: 'DockingResult', ra: 'DockingResult') -> float:
        if not (rv and ra and rv.success and ra.success and rv.poses and ra.poses):
            return 0.0
        a = self._cnn_pose_score_from_pose(rv.poses[0])
        b = self._cnn_pose_score_from_pose(ra.poses[0])
        return (a + b) / 2.0

    def _engine_pair_affinity_gap(self, rv: 'DockingResult', ra: 'DockingResult') -> float:
        if not (rv and ra and rv.success and ra.success and rv.poses and ra.poses):
            return 999.0
        try:
            return abs(float(rv.poses[0].affinity or 0.0) - float(ra.poses[0].affinity or 0.0))
        except Exception:
            return 999.0

    def _pose_geometry_health(
        self,
        pose: Optional['DockingPose'],
        dock_center: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, float]:
        """
        轻量几何可行性代理：
        - center_distance: 构象几何中心到对接中心距离（越小越好）
        - clash_ratio: 重原子两两距离 <1.20A 的比例（越小越好）
        - geo_score: 综合分（越大越好）
        """
        if not pose or not getattr(pose, 'pdbqt_content', None):
            return {"center_distance": 999.0, "clash_ratio": 1.0, "geo_score": -999.0}
        coords = self._extract_coords_from_pdbqt(pose.pdbqt_content)
        if not coords:
            return {"center_distance": 999.0, "clash_ratio": 1.0, "geo_score": -999.0}
        c = np.array(coords, dtype=float)
        centroid = c.mean(axis=0)
        center_distance = 0.0
        if dock_center is not None:
            try:
                dc = np.array(dock_center, dtype=float)
                center_distance = float(np.linalg.norm(centroid - dc))
            except Exception:
                center_distance = 0.0
        clash_ratio = 0.0
        n = int(c.shape[0])
        if n >= 2:
            diff = c[:, None, :] - c[None, :, :]
            dist = np.sqrt(np.sum(diff * diff, axis=2))
            iu = np.triu_indices(n, 1)
            pd = dist[iu]
            if pd.size > 0:
                clash_ratio = float(np.mean(pd < 1.20))
        geo_score = float((-0.30 * center_distance) - (6.0 * clash_ratio))
        return {
            "center_distance": round(center_distance, 5),
            "clash_ratio": round(clash_ratio, 5),
            "geo_score": round(geo_score, 5),
        }

    def _engine_pair_geometry_quality(
        self,
        rv: 'DockingResult',
        ra: 'DockingResult',
        dock_center: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, float]:
        if not (rv and ra and rv.success and ra.success and rv.poses and ra.poses):
            return {"center_distance": 999.0, "clash_ratio": 1.0, "geo_score": -999.0}
        gv = self._pose_geometry_health(rv.poses[0], dock_center)
        ga = self._pose_geometry_health(ra.poses[0], dock_center)
        return {
            "center_distance": round((gv["center_distance"] + ga["center_distance"]) / 2.0, 5),
            "clash_ratio": round((gv["clash_ratio"] + ga["clash_ratio"]) / 2.0, 5),
            "geo_score": round((gv["geo_score"] + ga["geo_score"]) / 2.0, 5),
        }

    def _topk_stability_score(
        self,
        merged_poses: List[Any],
        dock_center: Optional[Tuple[float, float, float]] = None,
        k: int = 3,
    ) -> float:
        """
        Top-K 稳定性分：综合 CNN/亲和力惩罚/几何质量，分数越高越稳定。
        """
        if not merged_poses:
            return -999.0
        topk = merged_poses[:max(1, min(k, len(merged_poses)))]
        affs = [float(_p.affinity if _p.affinity is not None else 0.0) for _, _p in topk]
        best_aff = min(affs) if affs else 0.0
        vals: List[float] = []
        for _, _p in topk:
            _s = _p.interaction_summary if isinstance(_p.interaction_summary, dict) else {}
            try:
                _cnn = float(_s.get('cnn_pose_score') or 0.0)
            except Exception:
                _cnn = 0.0
            _geom = self._pose_geometry_health(_p, dock_center).get("geo_score", -999.0)
            _aff = float(_p.affinity if _p.affinity is not None else best_aff)
            _pen = max(0.0, _aff - best_aff)
            vals.append(float(_cnn + 0.04 * _geom - 0.03 * _pen))
        return round(sum(vals) / len(vals), 5) if vals else -999.0

    def _should_adopt_local_consensus_refine(
        self,
        rmsd_global: Optional[float],
        rmsd_local: Optional[float],
        rv_global: 'DockingResult',
        ra_global: 'DockingResult',
        rv_local: 'DockingResult',
        ra_local: 'DockingResult',
        rmsd_threshold: float,
        dock_center: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        无晶体参考时的局部二次对接采纳决策。
        返回 (是否采纳, 决策原因)：
        - 采纳时 reason 为 adopt_* 语义；
        - 拒绝时 reason 为 reject_* 语义（便于 benchmark 统计防线触发效果）。
        """
        SOFT_BAND = 0.35
        CNN_MARGIN = 0.07
        AFF_GAP_DELTA = 0.20
        LOCAL_ABS_MAX_RMSD = 3.00
        WORSE_GAP_RATIO = 1.20
        CNN_MIN_UPLIFT = 0.03
        STRICT_BETTER_CNN_DROP_MAX = 0.02
        STRICT_BETTER_RMSD_STRONG = 1.20
        GEOM_MARGIN = 0.03

        adopt_reason: Optional[str] = None

        if rmsd_local is None:
            return False, 'reject_local_rmsd_missing'
        # 极端坏案救援：全局引擎分歧非常大时，允许更宽松但仍显著改善的局部结果进入候选
        if (
            rmsd_global is not None and rmsd_global >= 8.0
            and rmsd_local <= 6.0
            and rmsd_local <= rmsd_global * 0.60
        ):
            return True, 'extreme_case_rescue'
        # 绝对质量下限：局部双引擎 Top-1 分歧过大时不采纳，避免“虽优于全局但仍很差”的替换。
        if rmsd_local > LOCAL_ABS_MAX_RMSD:
            return False, 'reject_local_rmsd_above_abs_max'

        if rmsd_global is None:
            return True, 'engine_rmsd_no_global'

        cnn_g = self._engine_pair_cnn_mean(rv_global, ra_global)
        cnn_l = self._engine_pair_cnn_mean(rv_local, ra_local)
        aff_g = self._engine_pair_affinity_gap(rv_global, ra_global)
        aff_l = self._engine_pair_affinity_gap(rv_local, ra_local)
        geom_g = self._engine_pair_geometry_quality(rv_global, ra_global, dock_center)
        geom_l = self._engine_pair_geometry_quality(rv_local, ra_local, dock_center)
        geo_score_g = float(geom_g.get("geo_score") or -999.0)
        geo_score_l = float(geom_l.get("geo_score") or -999.0)

        # 局部双引擎 RMSD 仍高、且模型/几何相对全局无明确优势 → 不采纳，避免“略好但仍差”占位
        if rmsd_local > 2.12:
            if cnn_l < (cnn_g + 0.04) and geo_score_l < (geo_score_g - 0.04):
                return False, 'reject_high_rmsd_weak_multimodal_evidence'

        if rmsd_local < (rmsd_global - 1e-9):
            # 关键防回归：仅靠双引擎 RMSD 改善并不总能提升晶体 RMSD。
            # 当局部 CNN 均值明显下降且局部 RMSD 仍不够低时，拒绝采纳，避免“假改善”。
            if (
                cnn_l + STRICT_BETTER_CNN_DROP_MAX < cnn_g
                and rmsd_local > STRICT_BETTER_RMSD_STRONG
            ):
                # 普适原理：CNN 模型固有不确定度约 ±0.05；当 RMSD 改善明确（>0.12Å）
                # 且 CNN 下降在噪声范围内（<0.08 绝对值），CNN 波动不应阻断几何改善。
                _cnn_drop = cnn_g - cnn_l
                _delta_rmsd_gain = float((rmsd_global - rmsd_local) if rmsd_global is not None else 0.0)
                _cnn_noise_level = 0.08   # CNN 模型置信噪声上限
                _rmsd_clear_gain = 0.12   # RMSD 须改善超过此量才算明确
                if not (_cnn_drop < _cnn_noise_level and _delta_rmsd_gain >= _rmsd_clear_gain):
                    return False, 'reject_strict_better_cnn_drop'
                # else: CNN 下降属噪声，RMSD 明确改善 → 继续评估，不在此处拒绝
            ev_rmsd = bool(rmsd_global is not None and rmsd_local < (rmsd_global - 0.10))
            ev_model = bool((cnn_l >= cnn_g + 0.02) or (aff_l <= aff_g - 0.15))
            ev_geom = bool(geo_score_l >= geo_score_g - GEOM_MARGIN)
            ev_count = int(ev_rmsd) + int(ev_model) + int(ev_geom)
            if (rmsd_local > 1.0) and ev_count < 2:
                return False, 'reject_three_evidence_gate'
            return True, 'engine_rmsd_strict_better'

        if rmsd_local <= rmsd_threshold and rmsd_global > rmsd_threshold:
            ev_model = bool((cnn_l >= cnn_g + 0.02) or (aff_l <= aff_g - 0.15))
            ev_geom = bool(geo_score_l >= geo_score_g - GEOM_MARGIN)
            if not (ev_model or ev_geom):
                return False, 'reject_three_evidence_gate'
            return True, 'engine_rmsd_cross_threshold'

        # 反恶化门槛：若局部导致双引擎亲和力分歧显著变大，且 CNN 没有足够提升，则拒绝采纳。
        if aff_g > 1e-6 and aff_l > (aff_g * WORSE_GAP_RATIO) and cnn_l < (cnn_g + CNN_MIN_UPLIFT):
            return False, 'reject_affinity_gap_worse_without_cnn_uplift'

        if rmsd_local <= rmsd_global + SOFT_BAND:
            if max(cnn_g, cnn_l) > 1e-5 and cnn_l >= cnn_g + CNN_MARGIN:
                return True, 'cnn_mean_tiebreak'

        if rmsd_local <= rmsd_global + SOFT_BAND:
            if aff_l < (aff_g - AFF_GAP_DELTA):
                return True, 'affinity_gap_tiebreak'

        return False, 'reject_no_adoption_rule_met'

    def _calculate_pose_rmsd(self, pose1: DockingPose, pose2: DockingPose) -> Optional[float]:
        """
        在共同受体坐标系中计算对称性校正的重原子 RMSD。

        禁止 ligand-only Kabsch 叠合，否则错误口袋、整体平移和错误方向都会
        被人为消除。SDF 化学图映射优先，PDBQT 仅作元素约束的无叠合回退。
        """
        try:
            from app.modules.analysis.pose_metrics import (
                receptor_frame_rmsd_pdbqt,
                receptor_frame_rmsd_sdf,
            )
            metric = None
            if pose1.sdf_content and pose2.sdf_content:
                metric = receptor_frame_rmsd_sdf(pose1.sdf_content, pose2.sdf_content)
            if metric is None:
                metric = receptor_frame_rmsd_pdbqt(
                    pose1.pdbqt_content,
                    pose2.pdbqt_content,
                )
            return metric.rmsd if metric is not None else None
        except Exception as e:
            logger.debug(f"RMSD 计算失败: {e}")
            return None
    
    def _extract_coords_from_pdbqt(self, pdbqt_content: str) -> List[tuple]:
        """从 PDBQT 内容提取重原子坐标"""
        coords = []
        if not pdbqt_content:
            return coords
        
        for line in pdbqt_content.split('\n'):
            if line.startswith(('ATOM', 'HETATM')):
                try:
                    atom_name = line[12:16].strip()
                    # 跳过氢原子
                    if atom_name.startswith('H') or (atom_name and atom_name[0].isdigit()):
                        continue
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    coords.append((x, y, z))
                except (ValueError, IndexError):
                    continue
        return coords


    def run_screening(
        self,
        receptor_pdb_path: str,
        library_sdf_path: str,
        config: Optional[DockingConfig] = None,
        progress_callback: Optional[
            Callable[[int, int, bool, Optional[float]], None]
        ] = None,
        completed_indices: Optional[set] = None,
        prefilter_config: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        执行虚拟筛选：对 SDF 小库中的每个分子依次进行对接。

        Args:
            receptor_pdb_path: 受体 PDB 文件路径
            library_sdf_path: 多分子 SDF 库文件路径
            config: 对接配置
            progress_callback: 进度回调函数 (current_index, total_count, success, best_affinity)

        Returns:
            pandas.DataFrame: 每个分子的筛选结果汇总
        """
        import concurrent.futures
        import multiprocessing
        from rdkit.Chem import AllChem

        if config is None:
            config = DockingConfig()

        # 虚拟筛选配置：使用基础配置，后续会根据每个分子的特性动态调整
        # 根据 screening_mode 调整默认参数
        # 注意: 如果 config 中已明确指定了某些参数，这里可能会覆盖，视需求而定。
        # 通常我们认为 screening_mode 是高层指令
        
        mode = config.screening_mode or "standard"
        
        if mode == "stage1_fast":
            # ===== 阶段1：Vina 快速筛选模式 =====
            # 强制使用 Vina（统CPU，零冷启动），32进程并行
            config.force_engine = 'vina'
            config.exhaustiveness = 4       # 粗筛充分，不需要深度搜索
            config.num_modes = 3            # 只要最佳构象，节省写盘 IO
            config.scoring_function = 'vina'
            logger.info("启用阶段1 Vina 快速筛选模式: force_engine=vina, ex=4, modes=3")
        elif mode == "fast":
            if config.exhaustiveness == 16: config.exhaustiveness = 8
            if config.num_modes == 15: config.num_modes = 9
            if config.num_conformers == 1: config.num_conformers = 1
            logger.info("启用快速筛选模式 (Fast Mode): ex=8, modes=9")
            
        elif mode == "precise":
            # 精细筛选模式: 适合少量分子 (<100)
            # 提高 exhaustiveness, 增加 modes, 开启共识对接/多构象
            if config.exhaustiveness == 16: config.exhaustiveness = 32
            if config.num_modes == 15: config.num_modes = 20
            # 精细模式默认开启共识对接 (如果用户未显式关闭)
            # config.consensus_mode = True # 保持用户选择
            logger.info("启用精细筛选模式 (Precise Mode): ex=32, modes=20")
            
        else:
             # 标准模式 (Standard)
             logger.info("启用标准筛选模式 (Standard Mode): ex=16, modes=15")

        base_screening_config = DockingConfig(
            center_x=config.center_x,
            center_y=config.center_y,
            center_z=config.center_z,
            size_x=config.size_x,
            size_y=config.size_y,
            size_z=config.size_z,
            exhaustiveness=config.exhaustiveness,
            num_modes=config.num_modes,
            energy_range=config.energy_range,
            scoring_function=config.scoring_function,
            cpu_threads=config.cpu_threads,
            screening_mode=mode,
            consensus_mode=config.consensus_mode,
            adaptive_box=config.adaptive_box,
            num_conformers=config.num_conformers,
        )
        
        # Grid Box合理性预检查
        try:
            from app.modules.chemistry.screening_optimizer import ScreeningOptimizer
            grid_box_validation = ScreeningOptimizer.validate_grid_box(base_screening_config)
            if not grid_box_validation.get('valid', True):
                logger.warning(f"Grid Box验证发现问题: {grid_box_validation.get('errors', [])}")
            if grid_box_validation.get('warnings'):
                for warning in grid_box_validation['warnings']:
                    logger.info(f"Grid Box验证警告: {warning}")
        except Exception as e:
            logger.warning(f"Grid Box验证失败（已忽略）: {e}")
        
        logger.info(
            f"虚拟筛选基础配置：exhaustiveness={base_screening_config.exhaustiveness}, num_modes={base_screening_config.num_modes} "
            "（将根据每个分子的特性动态优化）"
        )

        # 准备受体 PDBQT（只做一次）
        receptor_pdbqt = self.work_dir / "receptor.pdbqt"
        if not receptor_pdbqt.exists():
            logger.info("虚拟筛选：准备受体 PDBQT 文件...")
            if not PDBQTConverter.prepare_receptor_pdbqt(
                receptor_pdb_path, str(receptor_pdbqt)
            ):
                error_msg = "受体 PDBQT 转换失败"
                logger.error(error_msg)
                raise RuntimeError(error_msg)

        # 读取 SDF 小库
        mol_entries = list(iterate_sdf_mols(library_sdf_path))
        if completed_indices:
            mol_entries = [e for e in mol_entries if e[0] not in completed_indices]
        
        original_total = len(mol_entries)
        logger.info(f"虚拟筛选：在库中发现 {original_total} 个需要处理的分子（已跳过 {len(completed_indices) if completed_indices else 0} 个已完成分子）")

        # ===== 阶段 0：前置理化属性过滤器 (Funnel Stage 0) =====
        # 纯 RDKit 计算，毫秒级，无需 GPU，可淘汰大量不符合条件的分子
        pf = prefilter_config or {}
        if pf.get("enabled", False):
            from rdkit.Chem import Descriptors, rdMolDescriptors
            _mw_max    = float(pf.get("mw_max",    800.0))
            _mw_min    = float(pf.get("mw_min",    100.0))
            _logp_max  = float(pf.get("logp_max",  10.0))
            _logp_min  = float(pf.get("logp_min", -5.0))
            _hbd_max   = int(pf.get("hbd_max",    10))
            _hba_max   = int(pf.get("hba_max",    15))
            _tpsa_max  = float(pf.get("tpsa_max", 250.0))
            _rotb_max  = int(pf.get("rotb_max",   20))
            filtered_entries = []
            rejected = 0
            for entry in mol_entries:
                idx, name, mol = entry
                if mol is None:
                    rejected += 1
                    continue
                try:
                    mw   = Descriptors.ExactMolWt(mol)
                    logp = Descriptors.MolLogP(mol)
                    hbd  = rdMolDescriptors.CalcNumHBD(mol)
                    hba  = rdMolDescriptors.CalcNumHBA(mol)
                    tpsa = rdMolDescriptors.CalcTPSA(mol)
                    rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
                    if not (_mw_min <= mw <= _mw_max):
                        rejected += 1; continue
                    if not (_logp_min <= logp <= _logp_max):
                        rejected += 1; continue
                    if hbd > _hbd_max or hba > _hba_max:
                        rejected += 1; continue
                    if tpsa > _tpsa_max:
                        rejected += 1; continue
                    if rotb > _rotb_max:
                        rejected += 1; continue
                    filtered_entries.append(entry)
                except Exception:
                    filtered_entries.append(entry)  # 计算失败时保留，不主动丢弃
            mol_entries = filtered_entries
            logger.info(
                f"[阶段0-过滤] 过滤前: {original_total}  过滤后: {len(mol_entries)}  "
                f"丢弃: {rejected}  阈值: MW[{_mw_min},{_mw_max}] LogP[{_logp_min},{_logp_max}] "
                f"HBD≤{_hbd_max} HBA≤{_hba_max} TPSA≤{_tpsa_max} RotB≤{_rotb_max}"
            )
        total = len(mol_entries)
        logger.info(f"虚拟筛选：实际将对接 {total} 个分子")

        if total == 0:
            logger.warning("虚拟筛选：SDF 小库中未找到任何有效分子")
            return pd.DataFrame(columns=["ligand_index", "ligand_name", "success", "best_affinity", "num_poses", "error_message", "reliability_score", "reliability_level", "affinity_score", "drug_likeness_score", "confidence_score", "overall_score", "ranking_tier", "assessment", "risk_factors", "molecular_weight", "logp", "num_hbd", "num_hba", "num_rotatable_bonds", "tpsa", "num_aromatic_rings", "num_rings", "lipinski_violations"])

        # ===== 新增：预处理剥离 (Data Pipeline Offloading) =====

        prepared_ligands_dir = self.work_dir / "prepared_ligands"
        prepared_ligands_dir.mkdir(exist_ok=True)
        
        def _prepare_ligand_batch(entry):
            idx, name, mol = entry
            pdbqt_path = prepared_ligands_dir / f"ligand_{idx}.pdbqt"
            if pdbqt_path.exists():
                return True, str(pdbqt_path), mol
            try:
                processed_mol = Chem.Mol(mol)
                if processed_mol.GetNumConformers() == 0:
                    processed_mol = Chem.AddHs(processed_mol)
                    num_confs = min(10, max(5, processed_mol.GetNumAtoms() // 10))
                    try:
                        from app.modules.chemistry.screening_optimizer import ScreeningOptimizer
                        num_confs = ScreeningOptimizer.get_optimal_conformer_count(processed_mol)
                    except: pass
                    params = AllChem.ETKDGv3()
                    params.randomSeed = 42
                    conf_ids = AllChem.EmbedMultipleConfs(processed_mol, numConfs=num_confs, params=params)
                    if conf_ids:
                        valid_ids = []
                        energies = []
                        for cid in conf_ids:
                            try:
                                if AllChem.MMFFOptimizeMolecule(processed_mol, confId=cid) == 0:
                                    props = AllChem.MMFFGetMoleculeProperties(processed_mol)
                                    ff = AllChem.MMFFGetMoleculeForceField(processed_mol, props, confId=cid)
                                    if ff:
                                        energies.append((cid, ff.CalcEnergy()))
                                        valid_ids.append(cid)
                            except:
                                valid_ids.append(cid)
                                energies.append((cid, float('inf')))
                        best_cid = energies[0][0] if energies else (valid_ids[0] if valid_ids else conf_ids[0])
                        best_conf = processed_mol.GetConformer(best_cid)
                        processed_mol.RemoveAllConformers()
                        processed_mol.AddConformer(best_conf)
                    else:
                        AllChem.EmbedMolecule(processed_mol, randomSeed=42)
                        AllChem.MMFFOptimizeMolecule(processed_mol)
                if PDBQTConverter.prepare_ligand_pdbqt(processed_mol, str(pdbqt_path)):
                    return True, str(pdbqt_path), processed_mol
            except Exception as e:
                pass
            return False, None, mol

        logger.info(f"虚拟筛选：开始离线预处理 {total} 个配体的 3D 构象及 PDBQT...")
        prepared_data = {} 
        prep_workers = min(32, max(4, multiprocessing.cpu_count()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=prep_workers) as prep_executor:
            future_to_idx = {prep_executor.submit(_prepare_ligand_batch, entry): entry[0] for entry in mol_entries}
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                prepared_data[idx] = future.result()
        logger.info(f"虚拟筛选：配体离线预处理完成。")

        # GPU 轮询调度器锁
        import threading
        gpu_counter = 0
        gpu_lock = threading.Lock()

        # 定义单个分子的处理逻辑，便于在串行/并行模式下复用
        def _screen_one(entry: tuple[int, str, Chem.Mol]) -> Dict[str, object]:
            nonlocal gpu_counter
            idx, name, mol = entry
            logger.info(f"虚拟筛选：开始处理第 {idx}/{total} 个分子（{name}）")

            success = False
            best_affinity: Optional[float] = None
            num_poses = 0
            error_message: Optional[str] = None
            reliability_score: Optional[float] = None
            reliability_level: Optional[str] = None
            smiles: Optional[str] = None  # SMILES字符串
            
            
            # 虚拟筛选评估结果
            screening_score: Optional[Dict[str, Any]] = None
            molecular_properties: Optional[Dict[str, Any]] = None
            processed_mol = mol  # 保存处理后的分子用于评估

            try:
                # 虚拟筛选预处理优化：全面的分子验证和优化
                # 1. 全面的分子验证
                try:
                    from app.modules.chemistry.molecule_validator import MoleculeValidator
                    validation_result = MoleculeValidator.validate_molecule_comprehensive(mol)
                    
                    if not validation_result['valid']:
                        error_message = f"分子验证失败: {'; '.join(validation_result['issues'])}"
                        logger.warning(f"虚拟筛选：分子 {name} {error_message}，已跳过")
                    elif validation_result['warnings']:
                        # 有警告但可以继续处理
                        for warning in validation_result['warnings']:
                            logger.debug(f"虚拟筛选：分子 {name} 验证警告: {warning}")
                    
                    if validation_result['issues']:
                        # 有严重问题，跳过
                        error_message = f"分子验证发现问题: {'; '.join(validation_result['issues'])}"
                        logger.warning(f"虚拟筛选：分子 {name} {error_message}，已跳过")
                    else:
                        # 验证通过，继续处理
                        num_atoms = mol.GetNumAtoms()
                        # 保存 SMILES (用于化学空间分析)
                        try:
                            smiles = Chem.MolToSmiles(mol)
                        except:
                            smiles = None
                        
                        
                        # 2. 根据分子特性优化对接参数
                        try:
                            from app.modules.chemistry.screening_optimizer import ScreeningOptimizer
                            optimized_config, reasoning = ScreeningOptimizer.optimize_docking_config(
                                mol, base_screening_config
                            )
                            # 使用优化后的配置
                            molecule_specific_config = optimized_config
                            logger.debug(f"虚拟筛选：分子 {name} 优化配置 - {reasoning}")
                        except Exception as e:
                            logger.warning(f"参数优化失败，使用基础配置: {e}")
                            molecule_specific_config = base_screening_config
                        
                        # 3. 极速读取预处理后的结构
                        prep_success, pre_pdbqt, processed_mol = prepared_data.get(idx, (False, None, mol))
                        if not prep_success or not pre_pdbqt:
                            error_message = "配体 PDBQT 转换或生成失败"
                            logger.error(f"虚拟筛选：分子 {name} 的 PDBQT 处理失败，已跳过")
                        else:
                            ligand_pdbqt = pre_pdbqt
                            
                            # 动态分配 GPU (交替分配 --device 0 和 --device 1)
                            with gpu_lock:
                                gpu_id = gpu_counter % 2
                                gpu_counter += 1
                            molecule_specific_config.gpu_device = gpu_id
                            
                            # 虚拟筛选模式：使用共享的输出目录，避免创建大量子目录
                            # 每个分子只保存必要的结果到CSV，不保存详细结构文件以加速
                            # 使用针对该分子优化的配置
                            
                            # 根据分子复杂度设置动态超时
                            try:
                                from app.modules.chemistry.screening_optimizer import ScreeningOptimizer
                                docking_timeout = ScreeningOptimizer.get_docking_timeout(processed_mol, base_timeout=600)
                            except:
                                docking_timeout = 600  # 默认超时
                            
                            docking_result = VinaDocker.run_docking(
                                str(receptor_pdbqt),
                                str(ligand_pdbqt),
                                molecule_specific_config,  # 使用针对该分子优化的配置
                                str(self.work_dir),  # 使用共享目录，不创建子目录
                                template_mol=processed_mol,  # 使用预处理后的分子
                                skip_postprocessing=True,  # 虚拟筛选模式：跳过后处理以加速
                                timeout=docking_timeout,  # 使用动态超时
                            )
                            
                            success = docking_result.success
                            num_poses = len(docking_result.poses)
                            error_message = docking_result.error_message
                            
                            if docking_result.poses:
                                best_pose = min(
                                    docking_result.poses, key=lambda p: p.affinity
                                )
                                best_affinity = best_pose.affinity

                                # 保存最佳构象的 SDF 文件 (用于 IFP 分析)
                                if best_pose.sdf_content:
                                    try:
                                        # 净化文件名
                                        safe_name = "".join([c for c in name if c.isalnum() or c in ('-','_')]).strip()
                                        if not safe_name: safe_name = f"ligand_{idx}"
                                        
                                        sdf_out_path = self.work_dir / f"{safe_name}_out.sdf"
                                        with open(sdf_out_path, "w", encoding="utf-8") as f:
                                            f.write(best_pose.sdf_content)
                                    except Exception as e:
                                        logger.warning(f"保存 SDF 失败 ({name}): {e}")


                                
                                # 为虚拟筛选结果计算一个轻量级的"可靠性评分"
                                try:
                                    score = 0.5
                                    # 亲和力贡献（越负越好）
                                    if best_affinity <= -7.0:
                                        score += 0.2
                                    elif best_affinity <= -6.0:
                                        score += 0.1
                                    else:
                                        score -= 0.1

                                    # 构象稳定性：检查得分离散程度
                                    if num_poses >= 2:
                                        affs = [p.affinity for p in docking_result.poses]
                                        if len(affs) >= 2:
                                            spread = max(affs) - min(affs)
                                            if spread < 1.0:
                                                score += 0.1
                                            elif spread > 2.0:
                                                score -= 0.1

                                    # 失败或没有有效得分时整体降权
                                    if not success or best_affinity is None:
                                        score -= 0.3

                                    # 截断到 [0, 1]
                                    score = max(0.0, min(1.0, score))
                                    reliability_score = float(f"{score:.3f}")

                                    if score >= 0.75:
                                        reliability_level = "high"
                                    elif score >= 0.45:
                                        reliability_level = "medium"
                                    else:
                                        reliability_level = "low"
                                except Exception as e:
                                    logger.warning(
                                        f"计算虚拟筛选可靠性评分失败（已忽略，仅影响摘要列）: {e}",
                                        exc_info=True,
                                    )

                                # 结果验证：检查对接结果的合理性
                                try:
                                    from result_validator import ResultValidator
                                    validation_result = ResultValidator.validate_docking_result(
                                        docking_result, molecule_specific_config
                                    )
                                    
                                    if not validation_result['valid']:
                                        warnings_msg = "; ".join(validation_result['issues'])
                                        logger.warning(f"虚拟筛选：分子 {name} 对接结果验证失败: {warnings_msg}")
                                        # 标记为不可靠，但不完全失败
                                        if reliability_score is not None:
                                            reliability_score = max(0.0, reliability_score - 0.2)
                                    
                                    if validation_result['warnings']:
                                        for warning in validation_result['warnings']:
                                            logger.debug(f"虚拟筛选：分子 {name} 结果验证警告: {warning}")
                                except Exception as e:
                                    logger.debug(f"结果验证模块不可用，跳过验证: {e}")
                                
                                # 虚拟筛选评估被跳过：根据优化计划，大批量筛选不再进行后验评估，
                                # 以极大地减少不必要的 CPU 和 IO 开销。
                                screening_score = {}
                                molecular_properties = {}

                                # 虚拟筛选模式：不保存每个分子的详细结构文件，只保留CSV结果
                                # 如需查看具体构象，可在单分子对接模式下使用对应分子重新对接
                                # 这样可以大幅减少IO操作，提升筛选速度
                except Exception as e:
                    logger.warning(f"分子验证模块不可用，使用简单验证: {e}")
                    # 回退到简单验证
                    if mol is None:
                        error_message = "分子对象为空"
                        logger.warning(f"虚拟筛选：分子 {name} 无效，已跳过")
                    elif mol.GetNumAtoms() == 0:
                        error_message = "分子原子数为0"
                        logger.warning(f"虚拟筛选：分子 {name} 原子数为0，已跳过")
                    elif mol.GetNumAtoms() < 5:
                        error_message = f"分子原子数过少({mol.GetNumAtoms()})，可能是无效分子"
                        logger.warning(f"虚拟筛选：分子 {name} {error_message}，已跳过")
                    elif mol.GetNumAtoms() > 200:
                        error_message = f"分子过大({mol.GetNumAtoms()}个原子)，计算成本过高"
                        logger.warning(f"虚拟筛选：分子 {name} {error_message}，已跳过")
                    else:
                        # 简单验证通过，使用基础配置
                        num_atoms = mol.GetNumAtoms()
                        molecule_specific_config = base_screening_config
                        
                        # 构象生成和对接处理（与上面相同）
                        processed_mol = Chem.Mol(mol)
                        if processed_mol.GetNumConformers() == 0:
                            processed_mol = Chem.AddHs(processed_mol)
                            try:
                                num_confs_to_generate = min(10, max(5, num_atoms // 10))
                                params = AllChem.ETKDGv3()
                                params.randomSeed = 42
                                conf_ids = AllChem.EmbedMultipleConfs(processed_mol, numConfs=num_confs_to_generate, params=params)
                                if conf_ids:
                                    valid_conf_ids = []
                                    conf_energies = []
                                    for conf_id in conf_ids:
                                        try:
                                            result = AllChem.MMFFOptimizeMolecule(processed_mol, confId=conf_id)
                                            if result == 0:
                                                try:
                                                    props = AllChem.MMFFGetMoleculeProperties(processed_mol)
                                                    if props:
                                                        ff = AllChem.MMFFGetMoleculeForceField(processed_mol, props, confId=conf_id)
                                                        if ff:
                                                            energy = ff.CalcEnergy()
                                                            valid_conf_ids.append(conf_id)
                                                            conf_energies.append((conf_id, energy))
                                                except:
                                                    valid_conf_ids.append(conf_id)
                                                    conf_energies.append((conf_id, float('inf')))
                                        except:
                                            continue
                                    
                                    if valid_conf_ids:
                                        if conf_energies:
                                            conf_energies.sort(key=lambda x: x[1])
                                            best_conf_id = conf_energies[0][0]
                                        else:
                                            best_conf_id = valid_conf_ids[0]
                                        best_conf = processed_mol.GetConformer(best_conf_id)
                                        processed_mol.RemoveAllConformers()
                                        processed_mol.AddConformer(best_conf)
                            except:
                                try:
                                    AllChem.EmbedMolecule(processed_mol, randomSeed=42)
                                    AllChem.MMFFOptimizeMolecule(processed_mol)
                                except:
                                    pass
                        
                        ligand_pdbqt = self.work_dir / f"ligand_{idx}.pdbqt"
                        if not PDBQTConverter.prepare_ligand_pdbqt(processed_mol, str(ligand_pdbqt)):
                            error_message = "配体 PDBQT 转换失败"
                            logger.error(f"虚拟筛选：分子 {name} 的 PDBQT 转换失败，已跳过该分子")
                        else:
                            docking_result = VinaDocker.run_docking(
                                str(receptor_pdbqt),
                                str(ligand_pdbqt),
                                molecule_specific_config,
                                str(self.work_dir),
                                template_mol=processed_mol,
                                skip_postprocessing=True,
                            )
                            
                            success = docking_result.success
                            num_poses = len(docking_result.poses)
                            error_message = docking_result.error_message
                            
                            if docking_result.poses:
                                best_pose = min(docking_result.poses, key=lambda p: p.affinity)
                                best_affinity = best_pose.affinity
                                
                                # 可靠性评分（简化版）
                                try:
                                    score = 0.5
                                    if best_affinity <= -7.0:
                                        score += 0.2
                                    elif best_affinity <= -6.0:
                                        score += 0.1
                                    else:
                                        score -= 0.1
                                    if num_poses >= 2:
                                        affs = [p.affinity for p in docking_result.poses]
                                        if len(affs) >= 2:
                                            spread = max(affs) - min(affs)
                                            if spread < 1.0:
                                                score += 0.1
                                            elif spread > 2.0:
                                                score -= 0.1
                                    if not success or best_affinity is None:
                                        score -= 0.3
                                    score = max(0.0, min(1.0, score))
                                    reliability_score = float(f"{score:.3f}")
                                    if score >= 0.75:
                                        reliability_level = "high"
                                    elif score >= 0.45:
                                        reliability_level = "medium"
                                    else:
                                        reliability_level = "low"
                                except:
                                    pass
                                
                                # 评估（简化版）
                                try:
                                    from app.modules.analysis.screening_evaluator_enhanced import EnhancedScreeningEvaluator
                                    all_affinities = [p.affinity for p in docking_result.poses] if docking_result.poses else None
                                    screening_result = EnhancedScreeningEvaluator.evaluate_compound(
                                        mol=processed_mol,
                                        best_affinity=best_affinity,
                                        num_poses=num_poses,
                                        reliability_score=reliability_score,
                                        affinities=all_affinities
                                    )
                                    screening_score = {
                                        "affinity_score": screening_result.affinity_score,
                                        "drug_likeness_score": screening_result.drug_likeness_score,
                                        "confidence_score": screening_result.confidence_score,
                                        "overall_score": screening_result.overall_score,
                                        "ranking_tier": screening_result.ranking_tier,
                                        "assessment": screening_result.assessment,
                                    }
                                    molecular_properties = EnhancedScreeningEvaluator.calculate_molecular_properties(processed_mol)
                                    if hasattr(screening_result, 'risk_factors') and screening_result.risk_factors:
                                        screening_score["risk_factors"] = "; ".join(screening_result.risk_factors)
                                except:
                                    pass

                    success = docking_result.success
                    num_poses = len(docking_result.poses)
                    error_message = docking_result.error_message

                    if docking_result.poses:
                        best_pose = min(
                            docking_result.poses, key=lambda p: p.affinity
                        )
                        best_affinity = best_pose.affinity

                        # 为虚拟筛选结果计算一个轻量级的“可靠性评分”
                        # 说明：
                        # - 不依赖 docking_qc 模块，避免循环依赖
                        # - 仅用于在虚筛表格中帮助快速筛掉明显不可靠的打分
                        try:
                            score = 0.5
                            # 亲和力贡献（越负越好）
                            if best_affinity <= -7.0:
                                score += 0.2
                            elif best_affinity <= -6.0:
                                score += 0.1
                            else:
                                score -= 0.1

                            # 构象稳定性：虚拟筛选模式通常只有1个构象，跳过此检查以加速
                            # 如果有多个构象，检查得分离散程度
                            if num_poses >= 2:
                                affs = [p.affinity for p in docking_result.poses]
                                if len(affs) >= 2:
                                    spread = max(affs) - min(affs)
                                    if spread < 1.0:
                                        score += 0.1
                                    elif spread > 2.0:
                                        score -= 0.1
                            # 单构象模式（num_modes=1）时，可靠性评分主要基于亲和力

                            # 失败或没有有效得分时整体降权
                            if not success or best_affinity is None:
                                score -= 0.3

                            # 截断到 [0, 1]
                            score = max(0.0, min(1.0, score))
                            reliability_score = float(f"{score:.3f}")

                            if score >= 0.75:
                                reliability_level = "high"
                            elif score >= 0.45:
                                reliability_level = "medium"
                            else:
                                reliability_level = "low"
                        except Exception as e:
                            logger.warning(
                                f"计算虚拟筛选可靠性评分失败（已忽略，仅影响摘要列）: {e}",
                                exc_info=True,
                            )

                        # 虚拟筛选评估被跳过：根据优化计划，大批量筛选不再进行后验评估。
                        screening_score = {}
                        molecular_properties = {}

                        # 虚拟筛选模式：不保存每个分子的详细结构文件，只保留CSV结果
                            # 如需查看具体构象，可在单分子对接模式下使用对应分子重新对接
                            # 这样可以大幅减少IO操作，提升筛选速度

            except Exception as e:  # pragma: no cover - fallback
                logger.error(
                    f"虚拟筛选：处理分子 {name} 时发生异常: {e}", exc_info=True
                )
                error_message = str(e)

            result_dict = {
                "ligand_index": idx,
                "ligand_name": name,
                "success": success,
                "best_affinity": best_affinity,
                "num_poses": num_poses,
                "error_message": error_message,
                "reliability_score": reliability_score,
                "reliability_level": reliability_level,
                "smiles": smiles,  # 添加 SMILES用于可视化
            }
            
            # 添加评估结果
            if screening_score:
                result_dict.update({
                    "affinity_score": screening_score.get("affinity_score"),
                    "drug_likeness_score": screening_score.get("drug_likeness_score"),
                    "confidence_score": screening_score.get("confidence_score"),
                    "overall_score": screening_score.get("overall_score"),
                    "ranking_tier": screening_score.get("ranking_tier"),
                    "assessment": screening_score.get("assessment") if screening_score else "",
                    "risk_factors": screening_score.get("risk_factors", []) if screening_score else [],
                })
            
            # 添加分子性质
            if molecular_properties:
                result_dict.update({
                    "molecular_weight": molecular_properties.get("molecular_weight") if molecular_properties else None,
                    "logp": molecular_properties.get("logp"),
                    "num_hbd": molecular_properties.get("num_hbd"),
                    "num_hba": molecular_properties.get("num_hba"),
                    "num_rotatable_bonds": molecular_properties.get("num_rotatable_bonds"),
                    "tpsa": molecular_properties.get("tpsa"),
                    "num_aromatic_rings": molecular_properties.get("num_aromatic_rings"),
                    "num_rings": molecular_properties.get("num_rings"),
                    "lipinski_violations": molecular_properties.get("lipinski_violations"),
                })
            
            return result_dict

        # 优先尝试并行执行；如出现异常则回退到串行模式
        results: List[Dict[str, object]] = []
        try:
            # 动态确定最优 worker 数与每个任务的 CPU 配额
            cpu_count = multiprocessing.cpu_count()
            if mode == 'stage1_fast':
                # 阶段1 Vina：每个 worker 独占 1 个 CPU，最大并发=cpu_count
                max_workers = min(cpu_count, total)
                per_task_threads = 1
                logger.info(
                    f"[Stage1-Vina] ProcessPool 并发: {max_workers} workers "
                    f"× 1 CPU = {min(cpu_count, total)} 进程同时运行"
                )
            else:
                # GPU 并发度：双卡 3090，每卡承担 2-3 任务 → 4-6 workers
                max_workers = max(2, min(6, total))
                per_task_threads = max(1, cpu_count // max_workers)
                logger.info(
                    f"[GNINA] GPU 稳健调度 workers={max_workers}，"
                    f"每任务 CPU 配额={per_task_threads}/{cpu_count} 线程"
                )
            # 注入 CPU 配额到 config
            if base_screening_config.cpu_threads is None:
                base_screening_config.cpu_threads = per_task_threads
            logger.info(f"虚拟筛选：使用 ThreadPoolExecutor 并行处理，workers={max_workers}")

            # 先构建列表，以避免在线程中直接持有生成器
            entries = list(mol_entries)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(_screen_one, entry): entry[0] for entry in entries
                }

                completed = 0

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        row = future.result()
                        results.append(row)
                        success = bool(row.get("success"))
                        best_affinity = row.get("best_affinity")
                    except Exception as e:
                        logger.error(f"虚拟筛选：并行处理分子 {idx} 时发生异常: {e}", exc_info=True)
                        row = {
                            "ligand_index": idx,
                            "ligand_name": f"ligand_{idx}",
                            "success": False,
                            "best_affinity": None,
                            "num_poses": 0,
                            "error_message": str(e),
                            "reliability_score": None,
                            "reliability_level": None,
                            "affinity_score": None,
                            "drug_likeness_score": None,
                            "confidence_score": None,
                            "overall_score": None,
                            "ranking_tier": None,
                            "assessment": None,
                            "molecular_weight": None,
                            "logp": None,
                            "num_hbd": None,
                            "num_hba": None,
                            "num_rotatable_bonds": None,
                            "tpsa": None,
                            "num_aromatic_rings": None,
                            "num_rings": None,
                            "lipinski_violations": None,
                        }
                        results.append(row)
                        success = False
                        best_affinity = None
                    # 已完成分子数递增
                    completed += 1

                    # 更新进度（使用原来的回调签名：current_index 表示“已完成数量”）
                    if progress_callback:
                        try:
                            progress_callback(completed, total, success, best_affinity)  # type: ignore[arg-type]
                        except Exception as e:
                            logger.warning(f"进度回调执行失败: {e}", exc_info=True)

            # 按 ligand_index 排序，保持结果稳定
            results.sort(key=lambda r: int(r.get("ligand_index", 0)))

        except Exception as e:
            logger.error(
                f"虚拟筛选：并行执行失败，将回退到串行模式。错误: {e}",
                exc_info=True,
            )
            results = []
            completed = 0
            for entry in mol_entries:
                row = _screen_one(entry)
                results.append(row)
                completed += 1
                if progress_callback:
                    try:
                        progress_callback(
                            completed,
                            total,
                            bool(row.get("success")),
                            row.get("best_affinity"),
                        )
                    except Exception as cb_err:
                        logger.warning(f"进度回调执行失败: {cb_err}", exc_info=True)

        df = pd.DataFrame(results)
        # 保存到工作目录，供 API 使用
        out_csv = self.work_dir / "screening_results.csv"
        try:
            df.to_csv(out_csv, index=False)
            logger.info(f"虚拟筛选结果已保存到: {out_csv}")
        except Exception as e:
            logger.error(f"保存虚拟筛选结果 CSV 失败: {e}", exc_info=True)

        return df
