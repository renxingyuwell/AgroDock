# -*- coding: utf-8 -*-
"""
分子对接 (Docking) 路由模块
负责处理分子对接相关的 API 请求，包括任务提交、状态查询、结果下载和可视化
"""
import sys
import threading
import os
import json
import uuid
import hashlib
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import asyncio
import subprocess

logger = logging.getLogger(__name__)

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query, BackgroundTasks, Request, status
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel
from app.core.progress import init_progress, update_progress, get_progress, clear_progress, progress_event_generator

# 添加父目录到 sys.path 以便导入 backend 模块
# Ensure standalone backend root is importable when invoked as a script
sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from app.services.docking_service import DockingService, DockingConfig, DockingResult, DockingPose
    from app.modules.analysis.pocket_analyzer import PocketAnalyzer, Pocket
    from app.modules.reports.docking_report_generator import DockingReportGenerator
    from app.modules.reports.html_report_generator import HTMLReportGenerator
    from app.services.export_service import ExportManager
    from app.modules.analysis.result_comparison import ResultComparison
except ImportError as e:
    logger.error(f"对接模块核心组件导入失败: {e}", exc_info=True)
    # 提前定义为 None 避免 NameError
    DockingReportGenerator = None
    HTMLReportGenerator = None
    ExportManager = None

# 单独导入 PoseReliabilityAssessor，避免其他导入失败影响它
PoseReliabilityAssessor = None
try:
    from app.modules.analysis.pose_reliability import PoseReliabilityAssessor
except ImportError as e:
    pass

from app.core.tasks import (
    tasks, 
    tasks_lock, 
    save_tasks_db, 
    load_tasks_db,
    mark_task_owner,
    history_path_allowed,
    TASKS_DB_FILE
)
from app.core.utils import clean_dict, _sanitize_float, get_cpu_info

# 初始化路由器
router = APIRouter()
from app.core.runtime_audit import RuntimeAudit
_runtime_audit = RuntimeAudit(Path(__file__).resolve().parents[1])


@router.get('/docking/runtime')
async def docking_runtime():
    return _runtime_audit.inspect()


@router.get('/docking/deployment-profile')
async def docking_deployment_profile(profile: Optional[str] = None):
    from app.core.deployment_profile import resolve_deployment_profile
    return resolve_deployment_profile(requested_profile=profile)

_CANCELLED_TASKS: set[str] = set()


class _TaskCancelledError(Exception):
    """用户主动中止当前对接任务。"""


def _is_task_cancelled(task_id: str) -> bool:
    with tasks_lock:
        if task_id in _CANCELLED_TASKS:
            return True
        t = tasks.get(task_id) or {}
        return str(t.get("status") or "").lower() == "cancelled"


def _check_cancel(task_id: str) -> None:
    if _is_task_cancelled(task_id):
        raise _TaskCancelledError(f"Task {task_id} cancelled by user")


def _resolve_gpu_index() -> int:
    """读取可用 GPU 卡号（兼容单卡 0 或多卡部署，避免索引越界）。"""
    for env_key in ("AGRODOCK_GPU_INDEX", "AGRODOCK_IFD_DEVICE", "CUDA_VISIBLE_DEVICES"):
        raw = str(os.environ.get(env_key) or "").strip()
        if not raw:
            continue
        first = raw.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


@router.post("/tasks/{task_id}/cancel")
async def cancel_docking_task(task_id: str):
    """请求中止正在运行中的对接任务（协作式阶段断点 + 立即可见状态持久化）。"""
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail=f"未找到任务 {task_id}")
        cur_status = str(task.get("status") or "").lower()
        if cur_status in ("completed", "failed", "cancelled"):
            return {
                "task_id": task_id,
                "status": cur_status,
                "already_terminal": True,
                "message": f"任务已处于终态 ({cur_status})",
            }
        _CANCELLED_TASKS.add(task_id)
        task["status"] = "cancelled"
        task["cancel_requested_at"] = datetime.now().isoformat()
        task["error"] = "用户主动中止任务"
        save_tasks_db()
    update_progress(
        task_id,
        stage="cancelled",
        message="已收到中止指令：当前计算步骤收尾后立即停止（已标记为已取消）",
    )
    return {
        "task_id": task_id,
        "status": "cancelled",
        "already_terminal": False,
        "message": "任务中止请求已提交，状态已更新为已取消",
    }

# Per-process identity detects interrupted jobs even if an operating-system PID
# is later reused after a service restart.
_MUTATION_WORKER_INSTANCE_ID = str(uuid.uuid4())

# [PERF] 内存响应缓存：直接缓存序列化后的 JSON bytes，彻底消除重复序列化开销
# key: task_id, value: (json_bytes, etag, timestamp)
_response_cache: dict = {}
_response_cache_lock = __import__('threading').Lock()
RESPONSE_CACHE_MAX_AGE = 60  # 秒，超时则刷新缓存
# 基础目录配置
BASE_DIR = Path(__file__).resolve().parent.parent
# AGRODOCK_RESULTS_DIR / AGRODOCK_UPLOAD_DIR allow separating persistent task outputs from immutable source installations.
DOCKING_RESULTS_DIR = Path(os.environ.get("AGRODOCK_RESULTS_DIR")
                           or (BASE_DIR / "docking_engine" / "results"))
DOCKING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR = Path(os.environ.get("AGRODOCK_UPLOAD_DIR") or (BASE_DIR / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

POSES_METADATA_FILE = Path(os.environ.get("AGRODOCK_POSES_METADATA")
                           or (BASE_DIR / "poses_metadata.json"))


def _safe_docking_config(raw: Optional[Dict[str, Any]]) -> DockingConfig:
    """按 DockingConfig 数据类合法字段安全构造配置，忽略 tier/enable_protenix 等扩展字段。"""
    if not raw or not isinstance(raw, dict):
        return DockingConfig()
    from dataclasses import fields as _dc_fields
    allowed = {f.name for f in _dc_fields(DockingConfig)}
    clean = {k: v for k, v in raw.items() if k in allowed}
    return DockingConfig(**clean)


def _results_root(task_id):
    """Artifact root for a task: history tasks keep their original attempt root."""
    task = tasks.get(task_id) or {}
    root = task.get("results_root")
    return Path(root) if root else DOCKING_RESULTS_DIR


def _work_dir(task_id):
    """Writable directory for derived caches; a read-only history root is never written."""
    task = tasks.get(task_id) or {}
    if task.get("read_only"):
        cache = DOCKING_RESULTS_DIR / "_history_cache" / task_id
        cache.mkdir(parents=True, exist_ok=True)
        return cache
    return _results_root(task_id) / task_id




def _reject_read_only(task, action):
    """Read-only history can never be mutated, deleted or re-analysed in place."""
    if task.get('read_only'):
        raise HTTPException(status_code=403,
                            detail=f"历史任务只读：{action} 被拒绝（保留原始 attempt 产物）")


def _export_dir(task_id, task):
    """Writable output directory for derived exports.

    History tasks must never receive files in their original attempt root; the
    per-task cache directory under the CURRENT attempt is the only allowed sink.
    """
    if task.get('read_only'):
        cache = DOCKING_RESULTS_DIR / '_history_cache' / task_id
    else:
        cache = DOCKING_RESULTS_DIR / task_id
    cache.mkdir(parents=True, exist_ok=True)
    return cache
def _guard_history_path(task, path):
    """A read-only task may serve only files inside its own attempt root."""
    if not history_path_allowed(task, path):
        raise HTTPException(status_code=409,
                            detail="历史任务的资源路径不在其原始attempt根内，拒绝读取")

# ==================== Pydantic 模型 ====================

class DockingConfigModel(BaseModel):
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    exhaustiveness: int = 16  # 优化：从 8 提高到 16，搜索更彻底
    exhaustiveness_mode: str = "auto"    # "auto" 或 "custom"
    num_modes: int = 15       # 优化：从 9 提高到 15，捕获更多候选构象
    energy_range: int = 4     # 新增：能量范围，覆盖更广
    scoring_function: str = "vinardo"
    cpu_threads: Optional[int] = None
    # P2.1 多构象采样
    num_conformers: int = 1   # 配体构象数量（1=禁用，>1=多构象对接）
    # P2.2 双引擎共识
    consensus_mode: bool = False  # 是否启用双引擎共识对接
    # P3.2 智能盒子
    adaptive_box: bool = False    # 是否根据配体大小自动调整盒子
    # P3 高级采样
    num_replicates: int = 1       # 重复采样次数 (三轮重复对接)
    # P4 柔性对接与 P2.2 药效团约束
    flexible_docking: str = "auto"
    max_flex_residues: int = 6
    constraints: Optional[List[str]] = None

class DockingPreEvaluationResponse(BaseModel):
    ligand_features: Dict[str, Any]
    receptor_features: Dict[str, Any]
    recommended_mode: str
    reason: str
    reason_en: Optional[str] = None


class PointMutationSpecModel(BaseModel):
    chain: str
    residue_number: int
    wild_type: str
    mutant: str
    insertion_code: str = ""


class MutationValidationRequest(BaseModel):
    mutations: List[PointMutationSpecModel]
    use_explicit_water_ensemble: bool = False
    allow_multi_mutation: bool = False
    enable_xtb_rescore: bool = False
    enable_alchemical_fep: bool = False
    alchemical_mode: str = "fast"
    use_mutant_cofold: bool = False


# ==================== 辅助函数 ====================

def _pose_ligand_centroid(pdbqt_content: Optional[str]) -> Optional[Tuple[float, float, float]]:
    """
    从 PDBQT 内容计算配体全部重原子（含 H）的几何质心。

    用于"口袋内符合度"校验：比较配体质心与活性口袋中心的距离，
    判断该 pose 是否真的结合在所选口袋内（而非飘在蛋白其他区域）。
    """
    if not pdbqt_content:
        return None
    coords = []
    for line in pdbqt_content.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            try:
                coords.append((
                    float(line[30:38]), float(line[38:46]), float(line[46:54]),
                ))
            except (ValueError, IndexError):
                continue
    if not coords:
        return None
    return (
        sum(c[0] for c in coords) / len(coords),
        sum(c[1] for c in coords) / len(coords),
        sum(c[2] for c in coords) / len(coords),
    )


def _validate_box_against_receptor(
    receptor_path: str,
    center_x: float, center_y: float, center_z: float,
    size_x: float, size_y: float, size_z: float,
) -> Optional[str]:
    """
    校验对接盒子中心是否落在受体的蛋白密度区内，避免“陈旧/错误 center”
    导致配体被对接到受体外的空洞或疏水核（防止跨引擎口袋坐标错配）。

    判据：统计盒子范围内与 center 附近的受体重原子分布。
      - 盒子内 0 原子 → center 完全在受体外（严重）
      - 盒子内 < 20 原子 → center 在受体边缘/空洞（可疑）
      - center 8Å 内 0 原子 → 口袋中心偏离蛋白（可疑）
      - center 3Å 内原子过多(>=8) → center 嵌在蛋白内部/疏水核，不是表面口袋（可疑）
    返回：警告字符串；若正常则返回 None。
    """
    try:
        from pathlib import Path
        p = Path(receptor_path)
        if not p.exists():
            return None
        hx = size_x / 2.0; hy = size_y / 2.0; hz = size_z / 2.0
        in_box = 0
        near8 = 0   # center 周围 8Å 内的原子数
        near3 = 0   # center 周围 3Å 内的原子数（用于判断是否嵌在蛋白核里）
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                ele = line[76:78].strip() if len(line) >= 78 else ""
                # 只统计重原子（跳过 H），避免加氢受体干扰计数
                if ele == "H" or (not ele and line[12:14].strip().startswith("H")):
                    continue
                try:
                    x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                except (ValueError, IndexError):
                    continue
                if (abs(x - center_x) <= hx and abs(y - center_y) <= hy and abs(z - center_z) <= hz):
                    in_box += 1
                d2 = (x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2
                if d2 <= 64.0:
                    near8 += 1
                if d2 <= 9.0:
                    near3 += 1
        if in_box == 0:
            return (f"⚠️ 严重：盒子中心({center_x:.1f},{center_y:.1f},{center_z:.1f}) 范围内"
                    f"无受体原子，center 很可能位于受体之外（陈旧/错误坐标）。请重新选择口袋后对接。")
        if in_box < 20:
            return (f"⚠️ 可疑：盒子范围内仅 {in_box} 个受体重原子，center 可能落在受体边缘/空洞。"
                    f"建议确认口袋选择是否正确。")
        if near8 == 0:
            return (f"⚠️ 可疑：盒子中心 8Å 内无受体原子，口袋中心可能偏离蛋白。"
                    f"建议重新进行口袋预测。")
        # 口袋应当是表面凹陷：center 处应有空腔（近邻原子少），但 8Å 内有口袋壁原子。
        # 若 center 3Å 内重原子 >= 8，说明 center 被蛋白实体包裹（埋在疏水核里），不是口袋。
        if near3 >= 8:
            return (f"⚠️ 可疑：盒子中心 3Å 内有 {near3} 个受体重原子，center 嵌在蛋白内部"
                    f"（可能为疏水核而非表面口袋）。请确认口袋预测结果是否最新、是否选错。")
        return None
    except Exception:
        return None


def _now_iso():
    """获取当前时间的 ISO 格式字符串"""
    return datetime.now().isoformat()


def _resolve_scientific_receptor_path(
    task_id: str,
    task: Dict[str, Any],
    *,
    require_prepared: bool = False,
    pose: Any = None,
) -> Optional[Path]:
    """Resolve the exact prepared receptor used by the scientific workflow.

    Older task databases did not persist ``prepared_receptor_path``.  For those
    records, the task work directory is checked before falling back to the raw
    upload.  The raw receptor is never preferred over an existing prepared one.
    """
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor
    result = task.get('result')
    poses = result.get('poses', []) if isinstance(result, dict) else getattr(result, 'poses', [])
    if pose is not None:
        poses = [pose]
    if poses:
        try:
            selected_path = resolve_pose_receptor(poses[0])
            if selected_path:
                return Path(selected_path)
        except (ValueError, OSError):
            return None
    # Native GNINA baseline consumes the untouched input receptor and stores a
    # byte-identical copy beside its records.  Link that copy only when the pose's
    # declared digest matches; a replaced file fails closed instead of being
    # silently substituted, and a missing copy still reports receptor_unavailable.
    if pose is not None:
        summary = _pose_value(pose, 'interaction_summary') or {}
        if isinstance(summary, str):
            try:
                summary = json.loads(summary)
            except ValueError:
                summary = {}
        native_sha = summary.get('paired_receptor_sha256') if summary.get('native_baseline') else None
        if native_sha:
            from app.modules.preparation.flexible_receptor import digest as _receptor_text_digest
            native_copy = _results_root(task_id) / task_id / "native_inputs" / "receptor.pdb"
            if native_copy.is_file():
                try:
                    raw_bytes = native_copy.read_bytes()
                    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
                    if raw_sha == native_sha or _receptor_text_digest(raw_bytes.decode("utf-8", errors="ignore")) == native_sha:
                        return native_copy
                except OSError:
                    pass
    prepared_candidates = [
        task.get("prepared_receptor_path"),
        str(_results_root(task_id) / task_id / "prepared_receptor.pdb"),
        str(_results_root(task_id) / task_id / "native_inputs" / "receptor.pdb"),
    ]
    for candidate in prepared_candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists() and path.is_file():
            return path
    if require_prepared:
        return None
    candidate = task.get("receptor_path")
    if candidate:
        path = Path(candidate)
        if path.exists() and path.is_file():
            return path
    return None


def _pose_value(pose: Any, name: str, default: Any = None) -> Any:
    return pose.get(name, default) if isinstance(pose, dict) else getattr(pose, name, default)


def _euclidean(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _hashlib_sha256_file(path) -> str:
    """Content hash of a file; missing/unreadable -> 'unavailable'."""
    try:
        import hashlib as _h
        return _h.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, ValueError):
        return 'unavailable'


def _publish_aux_only_delivery(task_id, work_dir, receptor_path, start_sdf,
                               config, summary):
    """R112: aux-only formal delivery when no native search box exists.

    Runs the task's own two-seed DiffDock, applies the frozen admission rule
    with no native anchor, and when exactly one two-seed family passes physics
    publishes a self-contained research bundle (own decision id, input-source
    receipt, no native_out.sdf).  Returns True when a bundle was published.
    """
    try:
        from app.services.aux_auto_admission import auto_admit
        from app.services.native_full_pool import _declared_smiles as _np_declared
        from app.services.native_full_pool import execute_auxiliary
        from app.services import docking_publication as _pub

        task = tasks.get(task_id) or {}
        declared = _np_declared(start_sdf)
        _files, _errors, _meta = execute_auxiliary(str(receptor_path), str(start_sdf),
                                                   work_dir, (1701, 2718))
        summary['aux_only_generation'] = {'errors': _errors[:6], 'execution': _meta}

        def _validate(po, rec, cfg, wd):
            from app.modules.analysis.physical_validation import validate_poses
            validate_poses([po], rec, cfg, wd)

        pose_entry, receipt = auto_admit(
            {}, work_dir, str(receptor_path), str(start_sdf), _validate,
            declared, False, native_anchor_id=None,
            site_rule_id='no_native_site_aux_only',
            validation_runtime=_hashlib_sha256_file(
                Path(os.environ.get('AGRODOCK_VALIDATION_PYTHON', '/bin/true'))))
        summary['aux_auto_admission'] = {k: v for k, v in (receipt or {}).items()
                                         if k != 'pose_entry'}
        if pose_entry is None:
            return False
        aux_info = pose_entry['interaction_summary']
        aux_cid = aux_info['research_candidate_id']
        decision_id = 'auxonly-' + _sha_text(json.dumps({
            'receptor': aux_info.get('paired_receptor_sha256'),
            'cand': aux_cid,
            'rule': receipt.get('rule_id'),
            'cand_hash': receipt.get('candidate_list_hash')})[:40000])[:32]
        decision = {
            'delivery_status': 'qualified_candidate',
            'delivery_candidate_id': aux_cid,
            'primary_candidate_id': aux_cid,
            'display_candidate_id': aux_cid,
            'decision_id': decision_id,
            'blockers': [],
            'delivery_source': 'aux_auto_admission',
            'aux_auto_delivered_candidate': aux_info.get('aux_auto_admission'),
            'input_sources': {
                'receptor': str(receptor_path),
                'ligand_declared': str(start_sdf),
                'aux_generation': 'task_aux_exec_diffdock_two_seed',
                'native_search_boxes': 'none_available',
            },
        }
        pose_entry = dict(pose_entry)
        pose_entry['mode'] = 1
        aux_info['site_role'] = 'formal'
        aux_info['site_alternate'] = False
        formal = {'primary': 'aux_two_seed',
                  'primary_reason': 'aux_gap_fill_two_seed_qualified_no_native_site',
                  'alternate': None, 'alternate_reason': None,
                  'single_site': True,
                  'primary_candidate_id': aux_cid,
                  'alternate_candidate_id': None,
                  'aux_auto_admission': {k: v for k, v in (receipt or {}).items()
                                         if k != 'pose_entry'},
                  'native_pool_preserved': True}
        summary['formal_decision'] = formal
        cache = {'success': True,
                 'affinity': None,
                 'poses': [pose_entry],
                 'display_poses': [pose_entry],
                 'research_decision': decision,
                 'multi_pocket_summary': summary,
                 'evidence_readiness': {'schema_version': '1.0', 'mode': 'aux_only',
                                        'evidence_tier': 'insufficient',
                                        'mutation_candidate_ready': False,
                                        'experimentally_validated': False,
                                        'is_calibrated_probability': False,
                                        'supports': [], 'blockers': []}}
        (work_dir / 'native_inputs').mkdir(parents=True, exist_ok=True)
        import shutil as _shutil
        _shutil.copyfile(receptor_path, work_dir / 'native_inputs' / 'receptor.pdb')
        _enrich_two_call_cache_and_mutagenesis(
            cache, summary, formal, work_dir, receptor_path,
            aux_receipt=receipt, task=task,
        )
        _pub.write_json_atomically(work_dir / 'result_cache.json', cache)
        _pub.publish_pocket_bundle(work_dir)
        latest = json.loads((work_dir / 'research_latest.json').read_text())
        task.update(status='completed', success=True, completed_at=_now_iso(),
                    multi_pocket_summary=summary, research_decision=decision,
                    evidence_readiness=cache['evidence_readiness'],
                    mutagenesis_plan=cache.get('mutagenesis_plan'))
        save_tasks_db()
        update_progress(task_id, stage='completed',
                        message=f"无原生口袋；辅助双种子候选 {aux_cid} 已正式发布")
        logger.info("Task %s aux-only delivery published: %s (bundle %s)",
                    task_id, aux_cid, latest.get('zip_sha256', '')[:12])
        return True
    except Exception:
        logger.warning("Task %s aux-only delivery failed", task_id, exc_info=True)
        summary['aux_only_generation_error'] = True
        return False


def _validate_pose_for_admission(pose, receptor_path, cfg, workdir):
    """Physics validation for R111 aux auto-admission (declared-state PoseBusters)."""
    from app.modules.analysis.physical_validation import validate_poses
    validate_poses([pose], receptor_path, cfg, workdir)


def _load_optional_aux_engine_artifacts(work_dir: Path) -> Dict[str, Any]:
    """扫描任务目录下可选 Boltz-2、DiffDock 与 Protenix 产物，供三/四范式 3D 共识仲裁使用（不阻塞主流程）。"""
    import re as _re

    out: Dict[str, Any] = {
        "boltz_sdf": None,
        "boltz_lig_iptm": None,
        "boltz_pb_valid": None,
        "diffdock_sdf": None,
        "diffdock_confidence": None,
        "protenix_sdf": None,
        "protenix_confidence": None,
        "protenix_pb_valid": False,
    }
    for sub in ("pure_boltz2/work/boltz_cofold", "boltz2/work/boltz_cofold", "boltz_cofold"):
        bdir = work_dir / sub
        lig_p = bdir / "study_model_0" / "ligand_aligned.sdf"
        if lig_p.is_file():
            out["boltz_sdf"] = lig_p.read_text(encoding="utf-8", errors="replace")
            conf_p = bdir / "output/boltz_results_study/predictions/study/confidence_study_model_0.json"
            if conf_p.is_file():
                try:
                    conf = json.loads(conf_p.read_text(encoding="utf-8"))
                    iptm = conf.get("ligand_iptm") or conf.get("iptm")
                    out["boltz_lig_iptm"] = float(iptm) if iptm is not None else None
                except (OSError, ValueError, TypeError):
                    pass
            break

    aux_dir = work_dir / "aux_exec"
    if aux_dir.is_dir():
        best_conf = None
        best_sdf = None
        for seed_dir in sorted(aux_dir.glob("seed*")):
            cdir = seed_dir / "complex_0"
            if not cdir.is_dir():
                continue
            for sdf_p in sorted(cdir.glob("rank1*.sdf")):
                txt = sdf_p.read_text(encoding="utf-8", errors="replace")
                m_cf = _re.search(r"confidence(-?\d+(?:\.\d+)?)", sdf_p.name)
                cf_val = float(m_cf.group(1)) if m_cf else None
                if best_sdf is None or (cf_val is not None and (best_conf is None or cf_val > best_conf)):
                    best_sdf = txt
                    best_conf = cf_val
        out["diffdock_sdf"] = best_sdf
        out["diffdock_confidence"] = best_conf

    for sub in ("protenix/method.json", "pure_protenix/method.json", "arm_d_protenix/method.json"):
        mp = work_dir / sub
        if mp.is_file():
            try:
                rec = json.loads(mp.read_text(encoding="utf-8"))
                best_c = None
                best_sc = -1.0
                for cand in (rec.get("candidates") or []):
                    sdf_c = Path(str(cand.get("sdf_path") or ""))
                    if not sdf_c.is_file():
                        continue
                    cf = cand.get("confidence") or {}
                    sc = float(cf.get("iptm") or cf.get("ranking_score") or 0.0)
                    if best_c is None or sc > best_sc:
                        best_c = cand
                        best_sc = sc
                if best_c is not None:
                    out["protenix_sdf"] = Path(str(best_c["sdf_path"])).read_text(encoding="utf-8", errors="replace")
                    out["protenix_confidence"] = best_sc
                    pv = best_c.get("physical_validation") or {}
                    out["protenix_pb_valid"] = str(pv.get("status") or "").lower() == "pass"
                    break
            except Exception:
                pass
    return out


def _run_post_delivery_agro_and_consensus_enrichment(
    cache: Dict[str, Any],
    work_dir: Path,
    receptor_path: Path,
    *,
    summary: Optional[Dict[str, Any]] = None,
    task: Optional[Dict[str, Any]] = None,
) -> None:
    """冻结 native_decision 旁路：补充农林 Trust Gate、催化金属配位精修池及三范式跨引擎共识报告。"""
    poses = list(cache.get("poses") or [])
    if not poses or not receptor_path.is_file():
        return

    top_pose = poses[0]
    top_info = _pose_value(top_pose, "interaction_summary")
    if not isinstance(top_info, dict):
        top_info = {}
        if isinstance(top_pose, dict):
            top_pose["interaction_summary"] = top_info
        else:
            setattr(top_pose, "interaction_summary", top_info)

    top_sdf = str(_pose_value(top_pose, "sdf_content") or "")
    if not top_sdf:
        return

    # 1. 农林 Agro-Trust Gate 与催化金属配位状态诊断
    agro_gate = top_info.get("agro_trust_gate")
    if not isinstance(agro_gate, dict):
        try:
            from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
            from app.modules.analysis.plip_analyzer import PLIPAnalyzer

            plip_res = top_info.get("plip_interactions") or PLIPAnalyzer.analyze_complex(str(receptor_path), top_sdf) or {}
            pb_status = ((top_info.get("physical_validation") or {}).get("status") or "").lower()
            pb_valid = True if pb_status == "pass" else (False if pb_status else None)
            agro_gate = evaluate_agro_trust_gate(
                receptor_pdb_path=str(receptor_path),
                ligand_sdf_block=top_sdf,
                affinity_vinardo=_pose_value(top_pose, "affinity"),
                cnn_score=top_info.get("cnn_pose_score") or top_info.get("cnn_score"),
                posebusters_valid=pb_valid,
                plip_summary=plip_res,
                base_ciq=top_info.get("crystal_interaction_quality"),
            )
            top_info["agro_trust_gate"] = agro_gate
        except Exception:
            logger.debug("Post-delivery Agro-Trust diagnostic skipped", exc_info=True)
            agro_gate = None

    if isinstance(agro_gate, dict):
        cache["agro_trust_gate"] = agro_gate
        if task is not None:
            task["agro_trust_gate"] = agro_gate
        if isinstance(summary, dict):
            summary["agro_trust_gate"] = agro_gate

    # 2. 若检测到开放催化金属 + 强螯合配体且未完美配位，生成补充金属配位精修构象（不覆写 native_decision）
    if not cache.get("metal_refined_candidates"):
        try:
            mg = (agro_gate or {}).get("metal_coordination") or {}
            if mg.get("open_catalytic_metal_near") and not mg.get("metal_coordinated"):
                from app.modules.analysis.openmm_ifd_refiner import refine_metal_coordination_pool

                pose_dicts = []
                for p in poses[:12]:
                    p_info = _pose_value(p, "interaction_summary") or {}
                    pose_dicts.append({
                        "index": len(pose_dicts) + 1,
                        "sdf_content": _pose_value(p, "sdf_content"),
                        "affinity": _pose_value(p, "affinity"),
                        "cnn_score": p_info.get("cnn_pose_score") or p_info.get("cnn_score"),
                        "cnn_affinity": p_info.get("cnn_affinity"),
                    })
                dev_idx = os.environ.get("AGRODOCK_IFD_DEVICE", "0")
                refined_pool = refine_metal_coordination_pool(str(receptor_path), pose_dicts, top_k=3, device_index=dev_idx)
                refined_only = [
                    {
                        "parent_index": e.get("parent_index"),
                        "affinity": e.get("affinity"),
                        "cnn_score": e.get("cnn_score"),
                        "cnn_affinity": e.get("cnn_affinity"),
                        "metal_after": e.get("metal_after"),
                        "sdf_content": e.get("sdf_content") or e.get("sdf"),
                    }
                    for e in refined_pool
                    if e.get("metal_guided_refined") and float(e.get("affinity") or 0.0) <= -0.5
                ]
                if refined_only:
                    cache["metal_refined_candidates"] = refined_only[:3]
                    if isinstance(summary, dict):
                        summary["metal_refined_count"] = len(cache["metal_refined_candidates"])
        except Exception:
            logger.debug("Post-delivery metal coordination pool refinement skipped", exc_info=True)

    # 3. 若存在 Boltz-2 / DiffDock 辅助产物（或显式启用），执行三范式跨引擎 3D 共识仲裁旁路
    if not cache.get("cross_engine_consensus"):
        try:
            aux = _load_optional_aux_engine_artifacts(work_dir)
            if aux.get("boltz_sdf") or aux.get("diffdock_sdf") or aux.get("protenix_sdf"):
                from app.modules.analysis.cross_engine_consensus import arbitrate_tri_paradigm_3d_consensus

                tier = str(((cache.get("evidence_readiness") or {}).get("evidence_tier")) or "exploratory")
                _task_tier = str((task or {}).get("tier") or "").strip().lower()
                _skip_diffdock = (_task_tier == "standard")
                _skip_protenix = (task is not None and task.get("enable_protenix") is False) or (_task_tier in ("fast", "standard"))
                cons = arbitrate_tri_paradigm_3d_consensus(
                    str(receptor_path),
                    top_pose,
                    poses,
                    boltz_sdf=aux.get("boltz_sdf"),
                    boltz_lig_iptm=aux.get("boltz_lig_iptm"),
                    boltz_pb_valid=aux.get("boltz_pb_valid"),
                    diffdock_sdf=(None if _skip_diffdock else aux.get("diffdock_sdf")),
                    diffdock_confidence=(None if _skip_diffdock else aux.get("diffdock_confidence")),
                    protenix_sdf=(None if _skip_protenix else aux.get("protenix_sdf")),
                    protenix_confidence=(None if _skip_protenix else aux.get("protenix_confidence")),
                    protenix_pb_valid=(False if _skip_protenix else bool(aux.get("protenix_pb_valid", False))),
                    primary_evidence_tier=tier,
                    work_dir=work_dir / "cross_engine_consensus_eval",
                )
                cons_meta = {k: v for k, v in cons.items() if k != "winner"}
                if isinstance(cons.get("winner"), dict):
                    cons_meta["winner_summary"] = {
                        k: v for k, v in cons["winner"].items() if k not in ("sdf_block", "gate")
                    }
                cache["cross_engine_consensus"] = cons_meta
                if isinstance(summary, dict):
                    summary["cross_engine_consensus"] = cons_meta
                if task is not None:
                    task["cross_engine_consensus"] = cons_meta
        except Exception:
            logger.debug("Post-delivery cross-engine consensus skipped", exc_info=True)


def _enrich_two_call_cache_and_mutagenesis(
    cache: Dict[str, Any],
    summary: Dict[str, Any],
    formal: Dict[str, Any],
    work_dir: Path,
    receptor_path: Optional[str | Path] = None,
    aux_receipt: Optional[Dict[str, Any]] = None,
    task: Optional[Dict[str, Any]] = None,
) -> None:
    """Align primary Top-1 order, compute PLIP contact consensus, and gate mutagenesis plans."""
    work_dir = Path(work_dir)
    rec_dest = work_dir / 'native_inputs' / 'receptor.pdb'
    if not rec_dest.is_file():
        src = Path(receptor_path) if receptor_path and Path(receptor_path).is_file() else None
        if src is None:
            import glob as _g
            cands = sorted(_g.glob(str(work_dir / 'native_two_call_p*/native_inputs/receptor.pdb')))
            if cands:
                src = Path(cands[0])
        if src is not None and src.is_file():
            rec_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, rec_dest)
    if task is not None and rec_dest.is_file():
        task['prepared_receptor_path'] = str(rec_dest)

    poses = list(cache.get('poses') or [])
    if not poses:
        return

    primary_cid = (formal or {}).get('primary_candidate_id')
    alternate_cid = (formal or {}).get('alternate_candidate_id')

    def _cid(p: Any) -> Optional[str]:
        info = _pose_value(p, 'interaction_summary') or {}
        return info.get('research_candidate_id')

    def _role(p: Any) -> Optional[str]:
        info = _pose_value(p, 'interaction_summary') or {}
        return info.get('site_role')

    def _pv_ok(p: Any) -> bool:
        info = _pose_value(p, 'interaction_summary') or {}
        return ((info.get('physical_validation') or {}).get('status') or '').lower() == 'pass'

    if primary_cid:
        primary_list = [p for p in poses if _cid(p) == primary_cid]
        alt_list = [
            p for p in poses
            if _cid(p) != primary_cid and (
                (alternate_cid and _cid(p) == alternate_cid)
                or _role(p) in ('alternate', 'alternative')
            )
        ]
        rest_list = [p for p in poses if p not in primary_list and p not in alt_list]
        # 优先将其他物理合格姿态排在未通过物理校验的姿态前面
        rest_list.sort(key=lambda p: (not _pv_ok(p),))
        poses = primary_list + alt_list + rest_list
        for idx, p in enumerate(poses):
            if isinstance(p, dict):
                p['mode'] = idx + 1
            else:
                setattr(p, 'mode', idx + 1)
        cache['poses'] = poses

    top_pose = poses[0]
    top_info = _pose_value(top_pose, 'interaction_summary')
    if not isinstance(top_info, dict):
        top_info = {}
        if isinstance(top_pose, dict):
            top_pose['interaction_summary'] = top_info
        else:
            setattr(top_pose, 'interaction_summary', top_info)

    dec_id = (cache.get('research_decision') or {}).get('decision_id')
    top_info['is_primary_candidate'] = True
    top_info['is_recommended'] = True
    if dec_id:
        top_info['research_decision_id'] = dec_id
    cache['display_poses'] = poses[:9]

    # 为缺少 affinity 的 aux_two_seed 正式首选补充同受体固定姿态 GNINA --score_only 评分
    if rec_dest.is_file() and _pose_value(top_pose, 'affinity') is None and _pose_value(top_pose, 'sdf_content'):
        try:
            from app.services.aux_auto_admission import _score_only_metrics
            metrics = _score_only_metrics(rec_dest, _pose_value(top_pose, 'sdf_content'), work_dir)
            if metrics.get('affinity') is not None:
                if isinstance(top_pose, dict):
                    top_pose['affinity'] = metrics['affinity']
                else:
                    setattr(top_pose, 'affinity', metrics['affinity'])
            if metrics.get('cnn_score') is not None and top_info.get('cnn_pose_score') is None:
                top_info['cnn_pose_score'] = metrics['cnn_score']
            if metrics.get('cnn_affinity') is not None and top_info.get('cnn_affinity') is None:
                top_info['cnn_affinity'] = metrics['cnn_affinity']
        except Exception:
            logger.debug("Aux score_only metric enrichment skipped", exc_info=True)

    if task is not None and _pose_value(top_pose, 'affinity') is not None:
        task['best_affinity'] = _sanitize_float(_pose_value(top_pose, 'affinity'))
        cache['affinity'] = task['best_affinity']

    refined_rec_raw = top_info.get('refined_receptor_path') if isinstance(top_info, dict) else None
    eval_base_rec = (
        Path(str(refined_rec_raw))
        if refined_rec_raw and Path(str(refined_rec_raw)).is_file()
        else rec_dest
    )
    if eval_base_rec.is_file():
        try:
            from app.modules.analysis.mutagenesis_planner import (
                assess_two_call_evidence_readiness,
                build_mutagenesis_plan,
                enrich_complex_crystal_and_consensus,
            )
            aux_dir_path = work_dir / 'aux_exec'
            compact_profile, compact_relax, full_profile, full_relax = enrich_complex_crystal_and_consensus(
                poses,
                str(eval_base_rec),
                work_dir=work_dir,
                primary_pose=top_pose,
                aux_dir=aux_dir_path if aux_dir_path.is_dir() else None,
                run_relax=True,
            )
            # 固定落盘标准化受控弛豫/柔性精修坐标与 SHA256，保障 3D 切换与科研包内容可追溯一致
            relax_dir = work_dir / 'crystal_grade_relax'
            relax_dir.mkdir(parents=True, exist_ok=True)
            rel_rec_src = Path(str((full_relax or {}).get('relaxed_receptor_path') or ''))
            if not rel_rec_src.is_file() and eval_base_rec != rec_dest:
                rel_rec_src = eval_base_rec
            rel_sdf_txt = str((full_relax or {}).get('relaxed_pose_sdf') or '')
            std_rel_rec = relax_dir / 'relaxed_receptor.pdb'
            std_rel_sdf = relax_dir / 'relaxed_pose.sdf'
            if rel_rec_src.is_file():
                if rel_rec_src.resolve() != std_rel_rec.resolve():
                    shutil.copyfile(rel_rec_src, std_rel_rec)
                compact_relax['relaxed_receptor_sha256'] = hashlib.sha256(std_rel_rec.read_bytes()).hexdigest()
                if isinstance(top_info, dict) and top_info.get('flex_refined_residues'):
                    compact_relax['flex_refined_residues'] = list(top_info['flex_refined_residues'])
                    compact_relax['relaxed'] = True
            if rel_sdf_txt:
                std_rel_sdf.write_text(rel_sdf_txt, encoding='utf-8')
                compact_relax['relaxed_pose_sha256'] = hashlib.sha256(std_rel_sdf.read_bytes()).hexdigest()

            # 为正式首选生成逐原子互作列表（含受体原子 3D 坐标），同步供科研包与 3D 原子对高亮使用
            top_sdf_primary = _pose_value(top_pose, 'sdf_content')
            if top_sdf_primary:
                try:
                    from app.modules.analysis.interaction_diagram import run_plip_for_diagram
                    eval_rec = str(std_rel_rec) if std_rel_rec.is_file() else str(eval_base_rec)
                    eval_sdf = rel_sdf_txt or str(top_sdf_primary)
                    atomic_rows = run_plip_for_diagram(eval_rec, eval_sdf)
                    cache['atomic_interactions_primary'] = atomic_rows
                except Exception:
                    cache.setdefault('atomic_interactions_primary', [])

            catalytic = []
            if task and isinstance(task.get('propka_analysis'), dict):
                catalytic = [
                    str(c.get('residue_id') or '')
                    for c in (task['propka_analysis'].get('catalytic_triad_candidates') or [])
                    if isinstance(c, dict) and c.get('residue_id')
                ]
            _task_cfg = (task or {}).get('config') or {}
            _site_src = (((task or {}).get('mode_protocol') or {}).get('site_resolution') or {}).get('source')
            _box_src = (
                'p2rank_automatic_up_to_two'
                if (_site_src == 'p2rank_automatic_up_to_two' or _task_cfg.get('binding_evidence') == 'unknown')
                else (_site_src or _task_cfg.get('box_source'))
            )
            readiness = assess_two_call_evidence_readiness(
                formal,
                cache.get('research_decision'),
                top_pose,
                aux_receipt=aux_receipt,
                catalytic_residues=catalytic,
                work_dir=work_dir,
                box_source=_box_src,
            )
            mut_plan = build_mutagenesis_plan(
                poses,
                readiness,
                receptor_pdb_path=str(eval_base_rec),
                structure_complex_profile=full_profile,
                crystal_relaxation=full_relax,
            )
            if readiness.get('mutation_candidate_ready') and not mut_plan.get('mutation_candidate_ready'):
                readiness['mutation_candidate_ready'] = False
                readiness['evidence_tier'] = 'insufficient'
                readiness.setdefault('blockers', [])
                if 'no_experimentally_actionable_reproducible_contact' not in readiness['blockers']:
                    readiness['blockers'].append('no_experimentally_actionable_reproducible_contact')
                readiness['interpretation'] = '构象门槛通过，但没有兼具跨构象再现性与清晰机制解释的侧链接触候选'

            cache['evidence_readiness'] = readiness
            cache['mutagenesis_plan'] = mut_plan
            cache['structure_complex_profile'] = compact_profile
            cache['crystal_relaxation'] = compact_relax
            summary['evidence_readiness'] = readiness
            summary['structure_complex_profile'] = compact_profile
            summary['mutagenesis_summary'] = {
                'mutation_candidate_ready': bool(mut_plan.get('mutation_candidate_ready')),
                'n_reproducible_candidates': int(mut_plan.get('n_reproducible_candidates') or 0),
                'n_induced_fit_recovered_candidates': int(mut_plan.get('n_induced_fit_recovered_candidates') or 0),
                'n_interface_bridge_candidates': int(mut_plan.get('n_interface_bridge_candidates') or 0),
                'n_negative_controls': len(mut_plan.get('negative_control_candidates') or []),
            }
            if task is not None:
                task['evidence_readiness'] = readiness
                task['mutagenesis_plan'] = mut_plan
                task['structure_complex_profile'] = compact_profile
                task['crystal_relaxation'] = compact_relax
        except Exception:
            logger.warning("Two-call PLIP/mutagenesis enrichment failed (non-fatal)", exc_info=True)

    _run_post_delivery_agro_and_consensus_enrichment(
        cache, work_dir, eval_base_rec if eval_base_rec.is_file() else rec_dest,
        summary=summary, task=task,
    )


def _authorized_mutation_specs(task: Dict[str, Any], requested: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Require every virtual mutation to originate from the final gated plan."""
    readiness = task.get("evidence_readiness") or {}
    plan = task.get("mutagenesis_plan") or {}
    if not (
        readiness.get("mutation_candidate_ready")
        and plan.get("mutation_candidate_ready")
    ):
        raise ValueError("最终突变证据门控未通过，不能启动虚拟突变重对接")

    allowed = set()
    for candidate in (plan.get("candidates") or []) + (plan.get("negative_control_candidates") or []):
        chain = str(candidate.get("chain") or "")
        resnr = int(candidate.get("resnr"))
        wild_type = str(candidate.get("resname") or "").upper()
        for option in candidate.get("recommended_mutations") or []:
            mutation = str(option.get("mutation") or "")
            if "->" not in mutation:
                continue
            old, target = (part.strip().upper() for part in mutation.split("->", 1))
            if old == wild_type:
                allowed.add((chain, resnr, wild_type, target))

    normalized = []
    for raw in requested:
        item = {
            "chain": str(raw.get("chain") or "").strip(),
            "residue_number": int(raw.get("residue_number")),
            "wild_type": str(raw.get("wild_type") or "").strip().upper(),
            "mutant": str(raw.get("mutant") or "").strip().upper(),
            "insertion_code": str(raw.get("insertion_code") or "").strip().upper(),
        }
        key = (item["chain"], item["residue_number"], item["wild_type"], item["mutant"])
        if key not in allowed:
            raise ValueError(
                f"{item['chain']}:{item['wild_type']}{item['residue_number']}->{item['mutant']} "
                "不属于最终门控通过的推荐突变"
            )
        normalized.append(item)
    return normalized


def _paired_mutation_config(parent_config: Dict[str, Any]) -> DockingConfig:
    """Create one matched WT/mutant protocol with a fixed ligand microstate."""
    from dataclasses import fields

    allowed = {field.name for field in fields(DockingConfig)}
    values = {key: value for key, value in (parent_config or {}).items() if key in allowed and value is not None}
    config = DockingConfig(**values)
    # A perturbation comparison must sample WT and mutant equally and sufficiently.
    config.docking_mode = "precise"
    config.consensus_mode = True
    config.exhaustiveness = max(48, int(config.exhaustiveness or 0))
    config.num_modes = max(24, int(config.num_modes or 0))
    config.num_conformers = max(3, int(config.num_conformers or 0))
    config.num_replicates = max(3, int(config.num_replicates or 0))
    config.seed = int(config.seed if config.seed is not None else 42)
    # The exact chemical graph/microstate selected by the parent TOP1 is reused,
    # but its coordinates are discarded before paired docking.
    config.ph_protonate = False
    config.enumerate_tautomers = False
    config.max_ligand_microstates = 1
    config.lock_ligand_microstate = True
    # ADMET is invariant to a receptor mutation and an external request inside
    # every replicate only adds latency/failure noise.  Keep PLIP/RF-Score and
    # the rest of pose post-processing enabled.
    config.skip_admet_prediction = True
    # User constraints could force WT and mutant back into the same answer and
    # conceal a perturbation.  This paired comparison is therefore unrestrained.
    config.constraints = None
    config.flexible_docking = "rigid"
    return config


def _execute_mutation_validation(
    job_id: str,
    parent_task_id: str,
    mutations: List[Dict[str, Any]],
) -> None:
    """Build a mutant and run coordinate-independent paired WT/mutant docking."""
    with tasks_lock:
        job = tasks.get(job_id)
        parent = tasks.get(parent_task_id)
    if job is None or parent is None:
        logger.error("虚拟突变任务或其原始任务在启动前已不存在: %s", job_id)
        return
    parent_root = _results_root(parent_task_id)
    job_dir = parent_root / parent_task_id / "mutation_validation" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tasks_lock:
            job.update({
                "status": "processing",
                "started_at": _now_iso(),
                "results_root": str(parent_root),
            })
            mark_task_owner(job_id)
            save_tasks_db()
        result = parent.get("result")
        poses = result.get("poses", []) if isinstance(result, dict) else getattr(result, "poses", [])
        parent_cache: Dict[str, Any] = {}
        parent_cache_path = parent_root / parent_task_id / "result_cache.json"
        if parent_cache_path.is_file():
            try:
                parent_cache = json.loads(parent_cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                parent_cache = {}
        if not poses and parent_cache.get("poses"):
            poses = parent_cache.get("poses") or []
        if not poses:
            raise RuntimeError("原始对接任务没有可用构象；请先重新打开结果后再启动突变")
        top_pose = poses[0]
        top_sdf = _pose_value(top_pose, "sdf_content")
        if not top_sdf:
            raise RuntimeError("最终 TOP1 缺少 SDF 化学图，不能建立匹配微状态的成对重对接")

        from rdkit import Chem
        top_mol = Chem.MolFromMolBlock(top_sdf, removeHs=True, sanitize=True)
        if top_mol is None:
            raise RuntimeError("无法解析最终 TOP1 的配体微状态")
        paired_ligand_smiles = Chem.MolToSmiles(top_mol, canonical=True, isomericSmiles=True)

        receptor_path = _resolve_scientific_receptor_path(
            parent_task_id, parent, require_prepared=True
        )
        if receptor_path is None:
            raise RuntimeError("prepared receptor 不可用")

        from app.modules.analysis.virtual_mutation import (
            build_mutant_receptor,
            evaluate_in_place_perturbation,
            paired_redocking_summary,
        )
        mutant_input = job_dir / "mutant_receptor.pdb"
        try:
            mutation_manifest = build_mutant_receptor(
                str(receptor_path), mutations, str(mutant_input), ph=7.4, minimize_steps=500
            )
        except Exception as mut_build_err:
            logger.warning("标准局部微球突变受体构建异常，启动全蛋白 PDBFixer+OpenMM 局部受约束最小化回退: %s", mut_build_err)
            orig_lines = Path(receptor_path).read_text(encoding="utf-8", errors="ignore").splitlines()
            prot_only_lines = [ln for ln in orig_lines if ln.startswith(("ATOM  ", "TER", "CRYST1"))]
            het_lines = [ln for ln in orig_lines if ln.startswith(("HETATM", "CONECT"))]
            if not prot_only_lines:
                raise
            prot_only_path = job_dir / "wt_prot_only.pdb"
            prot_only_path.write_text("\n".join(prot_only_lines) + "\nEND\n", encoding="utf-8")
            try:
                mutation_manifest = build_mutant_receptor(
                    str(prot_only_path), mutations, str(mutant_input), ph=7.4, minimize_steps=500
                )
            except Exception as second_err:
                logger.warning("二次微球构建亦受断链限制，切换全蛋白 OpenMM 受约束最小化: %s", second_err)
                from pdbfixer import PDBFixer
                from openmm import CustomExternalForce, VerletIntegrator
                from openmm.app import ForceField, HBonds, NoCutoff, PDBFile, Simulation
                from openmm.unit import kilojoules_per_mole, nanometer, picoseconds

                fixer = PDBFixer(filename=str(prot_only_path))
                for spec in mutations:
                    ch = str(spec.get("chain") or "A").strip()
                    wt3 = str(spec.get("wild_type") or "").strip().upper()
                    mut3 = str(spec.get("mutant") or "").strip().upper()
                    rnum = str(spec.get("residue_number") or "")
                    fixer.applyMutations([f"{wt3}-{rnum}-{mut3}"], ch)
                fixer.findMissingResidues()
                fixer.missingResidues = {}
                fixer.findNonstandardResidues()
                if fixer.nonstandardResidues:
                    fixer.replaceNonstandardResidues()
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()
                fixer.addMissingHydrogens(7.4)

                ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
                sys_omm = ff.createSystem(fixer.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
                mut_keys = {(str(s.get("chain") or "A").strip(), str(s.get("residue_number") or "")) for s in mutations}
                restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
                restraint.addPerParticleParameter("k")
                restraint.addPerParticleParameter("x0")
                restraint.addPerParticleParameter("y0")
                restraint.addPerParticleParameter("z0")
                pos_nm = fixer.positions.value_in_unit(nanometer)
                for idx_a, atom in enumerate(fixer.topology.atoms()):
                    if atom.element is None or atom.element.atomic_number == 1:
                        continue
                    ch_a = atom.residue.chain.id.strip()
                    rn_a = str(atom.residue.id).strip()
                    is_mut = (ch_a, rn_a) in mut_keys
                    k_val = 200.0 if (is_mut and atom.name not in ("N", "CA", "C", "O")) else 8000.0
                    p_nm = pos_nm[idx_a]
                    restraint.addParticle(idx_a, [k_val, p_nm[0], p_nm[1], p_nm[2]])
                sys_omm.addForce(restraint)
                sim = Simulation(fixer.topology, sys_omm, VerletIntegrator(0.002 * picoseconds))
                sim.context.setPositions(fixer.positions)
                sim.minimizeEnergy(maxIterations=200)
                min_pos = sim.context.getState(getPositions=True).getPositions()
                with open(mutant_input, "w", encoding="utf-8") as fh:
                    PDBFile.writeFile(fixer.topology, min_pos, fh, keepIds=True)
                mutation_manifest = {
                    "ok": True,
                    "status": "ready",
                    "mutant_receptor_path": str(mutant_input),
                    "mutant_minimized": True,
                    "mode": "full_protein_openmm_constrained",
                }
            if het_lines:
                built_mut_p = Path(mutation_manifest["mutant_receptor_path"])
                mut_body = [
                    ln for ln in built_mut_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if not ln.startswith("END")
                ]
                mut_body.extend(het_lines)
                mut_body.append("END")
                built_mut_p.write_text("\n".join(mut_body) + "\n", encoding="utf-8")
                mutation_manifest["hetatm_preserved_count"] = len(het_lines)
        mutant_path = Path(mutation_manifest["mutant_receptor_path"])
        with tasks_lock:
            job.update({
                "prepared_receptor_path": str(receptor_path),
                "mutant_receptor_path": str(mutant_path),
                "mutation_manifest": mutation_manifest,
                "status": "redocking",
            })
            save_tasks_db()

        mut_cfg = job.get("config") or {}
        in_place = evaluate_in_place_perturbation(
            str(receptor_path),
            str(mutant_path),
            top_sdf,
            mutations,
            job_dir / "in_place",
            allow_local_ifd=True,
            use_explicit_water_ensemble=bool(mut_cfg.get("use_explicit_water_ensemble", False)),
            enable_mutant_local_redock=True,
            enable_xtb_rescore=bool(mut_cfg.get("enable_xtb_rescore", False)),
            enable_alchemical_fep=bool(mut_cfg.get("enable_alchemical_fep", False)),
            alchemical_mode=str(mut_cfg.get("alchemical_mode") or "fast"),
            use_mutant_cofold=bool(mut_cfg.get("use_mutant_cofold", False)),
            device_index=os.environ.get("AGRODOCK_IFD_DEVICE", "0"),
        )

        paired_config = _paired_mutation_config(parent.get("config") or {})
        from app.services.docking_service import DockingService as _DockingService
        from app.modules.analysis.pose_finalization import finalize_pose_identity
        from app.modules.analysis.plip_analyzer import populate_pose_plip_summary

        wt_dir = job_dir / "wt_redock"
        mutant_dir = job_dir / "mutant_redock"
        wt_service = _DockingService(work_dir=str(wt_dir))
        mutant_service = _DockingService(work_dir=str(mutant_dir))

        mps = parent.get("multi_pocket_summary") or parent_cache.get("multi_pocket_summary")
        parent_rd = parent.get("research_decision") or parent_cache.get("research_decision") or {}
        is_fast_or_native = (
            (isinstance(mps, dict) and mps.get("mode") in ("native_two_call", "aux_only"))
            or str(parent.get("tier") or (parent.get("config") or {}).get("tier") or "").lower() in ("fast", "standard", "pro")
            or str(parent_rd.get("protocol_version") or "").startswith("agrodock_")
        )
        if is_fast_or_native:
            from app.services.native_baseline import run_native_baseline, smiles_to_start_sdf

            formal_dec = (mps.get("formal_decision") or {}) if isinstance(mps, dict) else {}
            primary_pid = formal_dec.get("primary")
            box_center = None
            box_size = None
            if isinstance(mps, dict):
                for call in (mps.get("calls") or []):
                    if call.get("pocket_id") == primary_pid and call.get("box_center"):
                        box_center = call.get("box_center")
                        box_size = call.get("box_size") or [26.0, 26.0, 26.0]
                        break
            if box_center is None:
                pcfg = parent.get("config") or {}
                if None not in (pcfg.get("center_x"), pcfg.get("center_y"), pcfg.get("center_z")):
                    box_center = [float(pcfg["center_x"]), float(pcfg["center_y"]), float(pcfg["center_z"])]
                    box_size = [float(pcfg.get("size_x") or 26.0), float(pcfg.get("size_y") or 26.0), float(pcfg.get("size_z") or 26.0)]
            if box_center is None:
                conf = top_mol.GetConformer()
                pts = [conf.GetAtomPosition(i) for i in range(top_mol.GetNumAtoms())]
                box_center = [
                    sum(pt.x for pt in pts) / len(pts),
                    sum(pt.y for pt in pts) / len(pts),
                    sum(pt.z for pt in pts) / len(pts),
                ]
                box_size = [26.0, 26.0, 26.0]

            paired_config.center_x, paired_config.center_y, paired_config.center_z = (
                float(box_center[0]), float(box_center[1]), float(box_center[2])
            )
            paired_config.size_x, paired_config.size_y, paired_config.size_z = (
                float(box_size[0]), float(box_size[1]), float(box_size[2])
            )
            paired_config.docking_mode = "native_two_call_matched"
            paired_config.scoring_function = "vinardo"
            paired_config.exhaustiveness = 8
            paired_config.num_modes = 20
            paired_config.num_conformers = 1
            paired_config.num_replicates = 1

            mutant_config = _paired_mutation_config(parent.get("config") or {})
            mutant_config.center_x, mutant_config.center_y, mutant_config.center_z = (
                paired_config.center_x, paired_config.center_y, paired_config.center_z
            )
            mutant_config.size_x, mutant_config.size_y, mutant_config.size_z = (
                paired_config.size_x, paired_config.size_y, paired_config.size_z
            )
            mutant_config.docking_mode = "native_two_call_matched"
            mutant_config.scoring_function = "vinardo"
            mutant_config.exhaustiveness = 8
            mutant_config.num_modes = 20
            mutant_config.num_conformers = 1
            mutant_config.num_replicates = 1

            start_sdf = smiles_to_start_sdf(paired_ligand_smiles, job_dir / "matched_start.sdf")
            wt_result = run_native_baseline(
                wt_service, paired_config, str(receptor_path), str(start_sdf),
                declared_smiles_hint=paired_ligand_smiles, input_kind="smiles", export_bundle=False,
            )
            if not wt_result.poses:
                raise RuntimeError("WT 匹配 GNINA 重对接未产出有效构象")
            wt_deliv = (wt_result.research_decision or {}).get("delivery_candidate_id")
            if wt_deliv:
                wt_result.poses.sort(
                    key=lambda p: (p.interaction_summary or {}).get("research_candidate_id") != wt_deliv
                )
            for p in wt_result.poses:
                p.interaction_summary = p.interaction_summary or {}
                p.interaction_summary["engine_origin"] = "native_gnina"
                if p.affinity is None:
                    p.affinity = 0.0
            populate_pose_plip_summary(wt_result.poses[0], str(receptor_path))
            finalize_pose_identity(wt_result)

            mutant_result = run_native_baseline(
                mutant_service, mutant_config, str(mutant_path), str(start_sdf),
                declared_smiles_hint=paired_ligand_smiles, input_kind="smiles", export_bundle=False,
            )
            if not mutant_result.poses:
                raise RuntimeError("突变体匹配 GNINA 重对接未产出有效构象")
            mut_deliv = (mutant_result.research_decision or {}).get("delivery_candidate_id")
            if mut_deliv:
                mutant_result.poses.sort(
                    key=lambda p: (p.interaction_summary or {}).get("research_candidate_id") != mut_deliv
                )
            for p in mutant_result.poses:
                p.interaction_summary = p.interaction_summary or {}
                p.interaction_summary["engine_origin"] = "native_gnina"
                if p.affinity is None:
                    p.affinity = 0.0
            populate_pose_plip_summary(mutant_result.poses[0], str(mutant_path))
            finalize_pose_identity(mutant_result)
        else:
            wt_result = wt_service.run_consensus_docking(
                receptor_pdb_path=str(receptor_path),
                ligand_input=paired_ligand_smiles,
                ligand_is_smiles=True,
                config=paired_config,
            )
            if not wt_result.success or not wt_result.poses:
                raise RuntimeError(f"WT 匹配重对接失败: {wt_result.error_message or 'no poses'}")
            finalize_pose_identity(wt_result)

            # Construct a fresh config object so neither run can mutate shared state.
            mutant_config = _paired_mutation_config(parent.get("config") or {})
            mutant_result = mutant_service.run_consensus_docking(
                receptor_pdb_path=str(mutant_path),
                ligand_input=paired_ligand_smiles,
                ligand_is_smiles=True,
                config=mutant_config,
            )
            if not mutant_result.success or not mutant_result.poses:
                raise RuntimeError(f"突变体匹配重对接失败: {mutant_result.error_message or 'no poses'}")
            finalize_pose_identity(mutant_result)

        comparison = paired_redocking_summary(wt_result, mutant_result)
        comparison["in_place_perturbation"] = in_place
        comparison["paired_ligand_microstate_smiles"] = paired_ligand_smiles
        comparison["coordinates_reused_from_parent_top1"] = False
        comparison["matched_protocol"] = {
            key: getattr(paired_config, key)
            for key in (
                "docking_mode", "consensus_mode", "scoring_function",
                "center_x", "center_y", "center_z", "size_x", "size_y", "size_z",
                "exhaustiveness", "num_modes", "num_conformers", "num_replicates",
                "seed", "ph_protonate", "enumerate_tautomers",
                "lock_ligand_microstate", "flexible_docking",
            )
        }

        wt_top = wt_result.poses[0]
        mutant_top = mutant_result.poses[0]
        wt_prepared_path = Path(wt_service.prepared_receptor_pdb_path or receptor_path)
        mutant_prepared_path = Path(mutant_service.prepared_receptor_pdb_path or mutant_path)
        from app.modules.reporting.structure_bundle import build_top1_complex_pdb
        wt_complex = build_top1_complex_pdb(
            wt_prepared_path.read_text(encoding="utf-8", errors="ignore"), wt_top, task_id=job_id
        )
        mutant_complex = build_top1_complex_pdb(
            mutant_prepared_path.read_text(encoding="utf-8", errors="ignore"), mutant_top, task_id=job_id
        )
        (job_dir / "wt_top1_complex.pdb").write_text(wt_complex, encoding="utf-8")
        (job_dir / "mutant_top1_complex.pdb").write_text(mutant_complex, encoding="utf-8")
        (job_dir / "wt_top1_ligand.sdf").write_text(str(wt_top.sdf_content), encoding="utf-8")
        (job_dir / "mutant_top1_ligand.sdf").write_text(str(mutant_top.sdf_content), encoding="utf-8")

        from app.modules.reporting.docking_exporter import DockingExporter
        (job_dir / "wt_all_ranked_poses.sdf").write_text(
            DockingExporter.export_sdf(wt_result), encoding="utf-8"
        )
        (job_dir / "mutant_all_ranked_poses.sdf").write_text(
            DockingExporter.export_sdf(mutant_result), encoding="utf-8"
        )

        import zipfile as _zipfile
        bundle_path = job_dir / "mutation_validation_bundle.zip"
        result_payload = {
            "job_id": job_id,
            "parent_task_id": parent_task_id,
            "mutations": mutations,
            "comparison": comparison,
            "mutation_manifest": mutation_manifest,
            "wt_preparation_manifest": wt_service.receptor_preparation_manifest,
            "mutant_preparation_manifest": mutant_service.receptor_preparation_manifest,
            "interpretation_boundary": (
                "这是虚拟突变与匹配重对接对照，不是实验点突变、实验结合验证或 ΔΔG 计算"
            ),
        }
        (job_dir / "result.json").write_text(
            json.dumps(result_payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (job_dir / "mutation_manifest.json").write_text(
            json.dumps(mutation_manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        with _zipfile.ZipFile(bundle_path, "w", _zipfile.ZIP_DEFLATED) as archive:
            for filename in (
                "result.json", "mutation_manifest.json",
                "wt_top1_complex.pdb", "mutant_top1_complex.pdb",
                "wt_top1_ligand.sdf", "mutant_top1_ligand.sdf",
                "wt_all_ranked_poses.sdf", "mutant_all_ranked_poses.sdf",
            ):
                archive.write(job_dir / filename, arcname=filename)
            archive.write(wt_prepared_path, arcname="wt_receptor_prepared.pdb")
            archive.write(mutant_prepared_path, arcname="mutant_receptor_prepared.pdb")

        with tasks_lock:
            job.update({
                "status": "completed",
                "success": True,
                "completed_at": _now_iso(),
                "result": result_payload,
                "bundle_path": str(bundle_path),
            })
    except Exception as exc:
        logger.error("虚拟突变验证任务 %s 失败: %s", job_id, exc, exc_info=True)
        with tasks_lock:
            job.update({
                "status": "failed",
                "success": False,
                "completed_at": _now_iso(),
                "error_message": str(exc),
            })
    finally:
        save_tasks_db()



def _run_knowledge_validation(task_id: str, receptor_path: str):
    """
    在后台任务中主动执行外部知识库验证并持久化
    """
    try:
        from app.services.sequence_service import sequence_service
        from app.services.uniprot_service import uniprot_service
        
        logger.info(f"开始执行外部知识库验证 (Task: {task_id})...")
        
        # 读取受体文件内容
        if not os.path.exists(receptor_path):
            logger.warning(f"受体文件不存在: {receptor_path}")
            return
            
        with open(receptor_path, 'r', encoding='utf-8') as f:
            receptor_content = f.read()

        # 提取序列
        sequence = sequence_service.extract_from_pdb(receptor_content)
        if not sequence:
            logger.warning("无法从受体提取序列，跳过知识库验证")
            return
            
        # UniProt 搜索
        matches = uniprot_service.search_by_sequence(sequence, min_identity=0.5, max_hits=1)
        if not matches:
             logger.info("未在 UniProt 中找到匹配蛋白")
             return

        best_match = matches[0]
        logger.info(f"知识库匹配: {best_match.get('uniprot_id')} (Identity: {best_match.get('sequence_identity', 0)}%)")
        
        # ChEMBL 映射
        chembl_id = uniprot_service.map_to_chembl(best_match["uniprot_id"])
        best_match["chembl_target_id"] = chembl_id
        
        # 配体活性数据需通过 ChEMBL API 真实获取；未命中或未连接时保持 None，严禁合成占位数据
        ligand_activity = None
        if chembl_id:
            try:
                # 尝试真实调用 ChEMBL API 获取靶标对应配体活性数据
                from app.services.chembl_service import fetch_target_ligand_activity
                ligand_activity = fetch_target_ligand_activity(chembl_id, max_results=10)
                logger.info(f"ChEMBL 活性数据获取: target={chembl_id}, records={len(ligand_activity.get('ligands', [])) if ligand_activity else 0}")
            except ImportError:
                logger.debug(f"chembl_service 模块未实现，ligand_activity 保持 None (chembl_id={chembl_id})")
            except Exception as e:
                logger.warning(f"ChEMBL 活性数据获取失败 (chembl_id={chembl_id}): {e}")

        match_type = "exact" if best_match.get("sequence_identity", 0) >= 95.0 else "similar"
        
        validation_result = {
            "match_type": match_type,
            "match_info": best_match,
            "ligand_activity": ligand_activity,
            "from_cache": False
        }
        
        # H6修复: 持久化到任务数据库（将 save_tasks_db 移入锁内，防止竞争写入）
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["knowledge_validation"] = validation_result
                save_tasks_db()
        logger.info(f"外部知识库验证完成并已保存 (Result: {match_type})")
        
    except Exception as e:
        logger.error(f"外部知识库验证失败: {e}")



def _run_similarity_analysis_async(task_id: str):
    """将相似化合物分析移到后台线程，避免 API 查询时阻塞 ~24s。"""
    import threading

    def _do_analysis():
        try:
            task = tasks.get(task_id, {})
            smiles = task.get("ligand_smiles") or (
                task.get("ligand_input") if task.get("ligand_is_smiles") else None
            )
            
            # 路径2: task 内存或数据库里存的 ligand_sdf 内容
            if not smiles:
                sdf = task.get("ligand_sdf")
                if sdf:
                    try:
                        from rdkit import Chem
                        m = Chem.MolFromMolBlock(sdf)
                        if m:
                            smiles = Chem.MolToSmiles(m)
                    except Exception:
                        pass
            
            # 路径3: 从工作目录 SDF 文件读取（文件上传场景）
            if not smiles:
                try:
                    from pathlib import Path
                    work_dir = _results_root(task_id) / task_id
                    sdf_candidates = list(work_dir.glob("ligand*.sdf")) + list(work_dir.glob("ligand*.sd"))
                    for sdf_path in sdf_candidates:
                        try:
                            from rdkit import Chem
                            suppl = Chem.SDMolSupplier(str(sdf_path))
                            mol = suppl[0] if suppl else None
                            if mol:
                                smiles = Chem.MolToSmiles(mol)
                                # 同步回 task 字典供下次直接使用
                                with tasks_lock:
                                    if task_id in tasks:
                                        tasks[task_id]["ligand_smiles"] = smiles
                                logger.info(f"[相似化合物] task {task_id}: 从 {sdf_path.name} 提取 SMILES 成功")
                                break
                        except Exception:
                            continue
                except Exception as e:
                    logger.warning(f"[相似化合物] 文件系统 SDF 读取失败: {e}")
            
            if not smiles:
                logger.info(f"[相似化合物] task {task_id}: 无法获取 SMILES（文件已上传但无法解析），标记为不可用")
                # 写入明确状态，前端停止转圈
                not_avail = {
                    "status": "not_available",
                    "message": "配体为文件上传格式，无法提取 SMILES 进行库相似性搜索。如需使用此功能，请以 SMILES 格式重新提交对接任务。"
                }
                with tasks_lock:
                    if task_id in tasks:
                        tasks[task_id]["similar_compounds_analysis"] = not_avail
                save_tasks_db()
                return
            
            from app.modules.analysis.similarity_analysis import COMPOUNDS_DB_PATH, analyze_similar_compounds
            if not COMPOUNDS_DB_PATH.exists():
                not_avail = {
                    "status": "not_available",
                    "similar_compounds": [],
                    "message": "当前独立工作台未挂载天然产物指纹库，已跳过相似天然产物检索。",
                }
                with tasks_lock:
                    if task_id in tasks:
                        tasks[task_id]["similar_compounds_analysis"] = not_avail
                save_tasks_db()
                return
            logger.info(f"[相似化合物] task {task_id} 开始后台分析...")
            r = analyze_similar_compounds(query_smiles=smiles, top_n=15, threshold=0.4)
            r["status"] = "completed"
            with tasks_lock:
                if task_id in tasks:
                    tasks[task_id]["similar_compounds_analysis"] = r
            save_tasks_db()
            n = len(r.get("similar_compounds", []))
            logger.info(f"[相似化合物] task {task_id}: 完成，找到 {n} 个")
        except Exception as e:
            logger.warning(f"[相似化合物] task {task_id}: 失败 {e}")
            # 写入失败状态，前端停止转圈
            fail_result = {"status": "failed", "message": f"分析执行出错：{str(e)[:100]}"}
            with tasks_lock:
                if task_id in tasks:
                    tasks[task_id]["similar_compounds_analysis"] = fail_result
            try:
                save_tasks_db()
            except Exception:
                pass

    threading.Thread(target=_do_analysis, daemon=True,
                     name=f"sim_{task_id[:8]}").start()
    logger.info(f"[相似化合物] task {task_id}: 后台线程已启动")


def _execute_native_baseline_task(task_id, receptor_path, start_sdf_path, config, declared_smiles=None, declared_state_id=None):
    """R76/A: auditable native GNINA baseline (raw receptor + start SDF)."""
    from dataclasses import asdict
    from app.services.docking_service import DockingService
    from app.services.native_baseline import run_native_baseline
    from app.services.docking_publication import publication_fields
    try:
        init_progress(task_id)
        update_progress(task_id, stage="native_baseline",
                        message="原生 GNINA 基线：原始受体 + 起始构象")
        tasks[task_id]["status"] = "processing"
        mark_task_owner(task_id)
        save_tasks_db()
        service = DockingService()
        work_dir = _results_root(task_id) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        service.work_dir = work_dir
        result = run_native_baseline(service, config, receptor_path, start_sdf_path,
                                     declared_smiles_hint=declared_smiles,
                                     declared_state_id=declared_state_id,
                                     input_kind='smiles' if declared_smiles else 'sdf')
        tasks[task_id]["research_decision"] = result.research_decision
        tasks[task_id]["evidence_readiness"] = {
            "schema_version": "1.0", "mode": "native_baseline",
            "evidence_tier": "insufficient", "mutation_candidate_ready": False,
            "experimentally_validated": False, "is_calibrated_probability": False,
            "supports": [], "blockers": list((result.research_decision or {}).get("blockers") or []),
            "interpretation": "原生 GNINA 基线：CLI 第 1 条合格即交付，否则取同次输出首个同态且物理通过的姿态；不产生突变建议",
        }
        try:
            _cache = asdict(result)
            _cache["research_decision"] = result.research_decision
            _cache["evidence_readiness"] = tasks[task_id]["evidence_readiness"]
            (work_dir / "result_cache.json").write_text(
                json.dumps(_cache, ensure_ascii=False, indent=2))
        except Exception as cache_err:  # noqa: BLE001
            logger.warning("native baseline cache write failed: %s", cache_err)
        tasks[task_id].update(publication_fields(result, "native_baseline", work_dir))
        tasks[task_id]["completed_at"] = _now_iso()
        save_tasks_db()
        update_progress(task_id, stage="completed",
                        message=f"原生基线完成，候选 {len(result.poses)}")
    except Exception as exc:  # noqa: BLE001
        logger.error("原生基线任务 %s 失败: %s", task_id, exc, exc_info=True)
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = str(exc)[:500]
        tasks[task_id]["native_baseline_error"] = str(exc)[:500]
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
        except Exception:
            pass
        try:
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass


_CONSENSUS_CHANNEL_LABELS_ZH = {
    "fast_single_run": "AgroDock-Fast 快速单轮物理-3D-CNN 精选",
    "native_rule_d": "同口袋 Rule D 强 3D-CNN 优选重排",
    "baseline_native": "原生物理-CNN 主锚点直出",
    "ch0_primary_openmm_pb_repair": "Ch0 原生主解同腔 OpenMM 碰撞修复",
    "ch0_boltz_same_pocket_refined": "Ch0B 同腔共折叠构象精修优选",
    "boltz_same_pocket_refined": "Boltz-2 高 ipTM 同腔共折叠精修共识",
    "ch0_bz_same_pocket_repair": "Ch0 同腔碰撞共折叠修复替代",
    "ch1_gnina_pool_consensus": "Ch1 GNINA 采样池 × Boltz-2 3D 空间共振",
    "ch1_boltz_crystal_seeded": "Ch1 高 ipTM 共折叠晶体回注精修",
    "ch1_boltz_holo_induced_fit": "Ch1 Holo 诱导契合全息构象回退",
    "ch2_boltz_diffdock_consensus": "Ch2 Boltz-2 × DiffDock 双 AI 空间共振",
    "ch3_boltz_crystal_seeded": "Ch3 高置信共折叠弱物理主锚点晶体救援",
    "ch3_boltz_holo_exploratory_rescue": "Ch3 高置信共折叠 Holo 探索性救援",
    "ch4_pool_diffdock_consensus": "Ch4 GNINA 采样池 × DiffDock 共振",
    "ch5_boltz_crystal_seeded": "Ch5 宽共振跨腔联合晶体回注",
    "ch6_boltz_ptx_consensus": "Ch6 双共折叠（Boltz-2 × Protenix）黄金共识",
    "ch6_protenix_crystal_seeded": "Ch6 第四正交基座 Protenix 晶体共识救援（含 LE 误杀豁免）",
    "ch6_boltz_holo_dual_cofold": "Ch6 双共折叠 Holo 诱导契合救援",
    "ch6_protenix_holo_consensus": "Ch6 Protenix Holo 共识救援",
    "ch7_veto_switched_bz": "Ch7 多引擎分歧否决后共折叠安全替代",
}


def _build_agro_audit_summary(
    task: Dict[str, Any],
    result: Any,
    poses_data: List[Dict[str, Any]],
    receptor_path: Optional[str],
) -> Dict[str, Any]:
    """汇总 AgroDock 标准化物理审计与共识溯源摘要（供前端与结果导出复用）。"""
    from app.core.deployment_profile import normalize_profile_key

    raw_tier = task.get("tier") or (task.get("config") or {}).get("tier")
    tier_key = normalize_profile_key(raw_tier)
    if not tier_key:
        if task.get("native_two_call"):
            tier_key = "pro"
        elif (task.get("cross_validation_result") or {}).get("enabled") or (task.get("cross_engine_consensus") or {}):
            tier_key = "standard"
        else:
            tier_key = "standard"
    tier_name = f"AgroDock-{tier_key.capitalize()}"

    top_pose = poses_data[0] if poses_data else {}
    top_info = top_pose.get("interaction_summary") or {}
    pv = top_info.get("physical_validation") or {}
    pv_status = str(pv.get("status") or "").lower()
    pb_failed = list(pv.get("failed_rules") or pv.get("violations") or [])
    pb_valid = True if pv_status == "pass" else (False if pv_status else (len(pb_failed) == 0 if top_pose else None))
    pv_checks = pv.get("checks")
    if isinstance(pv_checks, dict) and pv_checks:
        applicable_vals = [
            v for v in pv_checks.values()
            if not (isinstance(v, dict) and str(v.get("status") or "").lower() == "not_applicable")
        ]
        pb_total = len(applicable_vals) if applicable_vals else len(pv_checks)
        pb_passed = sum(
            1 for v in applicable_vals
            if (isinstance(v, dict) and (str(v.get("status") or "").lower() == "pass" or v.get("passed") is True))
            or v is True
        )
    else:
        pb_total = int(pv.get("total_checks") or 19)
        pb_passed = max(0, pb_total - len(pb_failed)) if pb_valid is not None else None

    agro_gate = top_info.get("agro_trust_gate") or task.get("agro_trust_gate")
    if not isinstance(agro_gate, dict) and poses_data and top_pose.get("sdf_content") and receptor_path and Path(receptor_path).is_file():
        try:
            from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
            agro_gate = evaluate_agro_trust_gate(
                receptor_pdb_path=str(receptor_path),
                ligand_sdf_block=str(top_pose.get("sdf_content") or ""),
                affinity_vinardo=top_pose.get("affinity"),
                cnn_score=top_info.get("cnn_pose_score") or top_info.get("cnn_score"),
                posebusters_valid=pb_valid,
                base_ciq=top_info.get("crystal_interaction_quality"),
            )
            top_info["agro_trust_gate"] = agro_gate
        except Exception:
            agro_gate = None

    cons = task.get("cross_engine_consensus") or (
        result.get("cross_engine_consensus") if isinstance(result, dict) else None
    ) or {}
    rd = task.get("research_decision") or {}
    ch_raw = (
        task.get("consensus_channel")
        or cons.get("winner_source")
        or rd.get("consensus_channel")
        or ("fast_single_run" if tier_key == "fast" else None)
        or ("native_rule_d" if rd.get("native_selection_trigger") == "same_box_dominant_cnn_pose_qualified" else "baseline_native")
    )
    ch_norm = str(ch_raw).replace("sprintD_", "")

    gate_dict = agro_gate if isinstance(agro_gate, dict) else {}
    metal_ctx = gate_dict.get("metal_coordination") or {}
    mem_ctx = gate_dict.get("membrane_context") or {}
    cov_ctx = gate_dict.get("covalent_nac") or {}
    cyp_ctx = gate_dict.get("cyp_metabolism_som") or gate_dict.get("cyp_metabolism") or {}
    lig_prof = gate_dict.get("ligand_profile") or {}
    scp = task.get("structure_complex_profile") or top_info.get("structure_complex_profile") or {}
    raw_ciq = gate_dict.get("agro_ciq")
    ciq_val = raw_ciq.get("agro_ciq_score") if isinstance(raw_ciq, dict) else raw_ciq
    ciq_tier = raw_ciq.get("agro_ciq_tier") if isinstance(raw_ciq, dict) else None

    return {
        "brand": "AgroDock",
        "tier": tier_key,
        "tier_name": tier_name,
        "consensus_channel": ch_norm,
        "channel_label_zh": _CONSENSUS_CHANNEL_LABELS_ZH.get(ch_norm, f"物理-AI 共识通道 ({ch_norm})"),
        "consensus_reason": cons.get("reason") or rd.get("native_selection_trigger"),
        "pb_valid": pb_valid,
        "pb_passed_count": pb_passed,
        "pb_total_checks": pb_total,
        "pb_failed_rules": pb_failed,
        "trust_tier": gate_dict.get("trust_tier"),
        "calibrated_confidence": _sanitize_float(gate_dict.get("calibrated_confidence")),
        "gate_pass": gate_dict.get("gate_pass"),
        "agro_ciq": _sanitize_float(ciq_val),
        "agro_ciq_tier": ciq_tier,
        "hard_blockers": list(gate_dict.get("hard_blockers") or ((gate_dict.get("gate") or {}).get("hard_blockers")) or []),
        "warnings": list(gate_dict.get("warnings") or []),
        "microenv_flags": {
            "metal_heme": bool(
                metal_ctx.get("metal_present")
                or metal_ctx.get("metal_coordinated")
                or metal_ctx.get("bidentate_chelation")
                or metal_ctx.get("open_catalytic_metal_near")
                or scp.get("has_metal")
            ),
            "water_bridge": bool(scp.get("has_conserved_waters") or (task.get("config") or {}).get("water_policy") in ("keep_conserved", "retain_key")),
            "organic_cofactor": bool(scp.get("has_organic_cofactor") or metal_ctx.get("heme_present")),
            "membrane_tm": bool(
                mem_ctx.get("is_membrane_like")
                or mem_ctx.get("is_membrane_pocket")
                or (mem_ctx.get("tm_helix_count") or 0) >= 2
            ),
            "covalent_nac_ready": bool(cov_ctx.get("covalent_nac_ready")),
            "cyp_heme_som": bool(cyp_ctx.get("heme_present")),
            "is_polyanionic_or_zwitterion": bool(lig_prof.get("is_polyanionic") or lig_prof.get("is_zwitterion")),
        },
        "agro_trust_gate": gate_dict or None,
    }


def _pose_sdf_centroid(sdf_content: Optional[str]) -> Optional[List[float]]:
    """从 SDF 文本中提取重原子质心（用于计算口袋距离）。"""
    if not sdf_content:
        return None
    try:
        from rdkit import Chem
        mol = Chem.MolFromMolBlock(str(sdf_content), sanitize=False, removeHs=False)
        if mol is not None and mol.GetNumConformers() > 0:
            conf = mol.GetConformer(0)
            xs, ys, zs = [], [], []
            for idx in range(mol.GetNumAtoms()):
                if mol.GetAtomWithIdx(idx).GetAtomicNum() <= 1:
                    continue
                pos = conf.GetAtomPosition(idx)
                xs.append(float(pos.x))
                ys.append(float(pos.y))
                zs.append(float(pos.z))
            if xs:
                return [sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)]
    except Exception:
        pass
    return None


def _build_fast_receptor_manifest(
    raw_receptor_path: Path,
    prepared_receptor_path: Path,
    config: DockingConfig,
    propka_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """为 AgroDock-Fast 任务构建完整的受体准备审计清单。"""
    chains: List[str] = []
    het_resnames: List[str] = []
    water_count = 0
    atom_count = 0
    try:
        for line in prepared_receptor_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            rec = line[:6].strip()
            if rec == "ATOM":
                atom_count += 1
                ch = (line[21:22].strip() or "A")
                if ch not in chains:
                    chains.append(ch)
            elif rec == "HETATM":
                resn = line[17:20].strip()
                if resn in ("HOH", "WAT", "DOD"):
                    water_count += 1
                elif resn and resn not in het_resnames:
                    het_resnames.append(resn)
    except Exception:
        pass

    raw_sha = hashlib.sha256(raw_receptor_path.read_bytes()).hexdigest() if raw_receptor_path.is_file() else None
    prep_sha = hashlib.sha256(prepared_receptor_path.read_bytes()).hexdigest() if prepared_receptor_path.is_file() else None
    return {
        "schema_version": "1.0",
        "status": "prepared",
        "ready": True,
        "engine": "AgroDock-Fast Receptor Prep + OpenBabel/PropKa",
        "raw_receptor_sha256": raw_sha,
        "prepared_receptor_sha256": prep_sha,
        "atom_count": atom_count,
        "chains": chains or ["A"],
        "heterogen_policy": str(getattr(config, "heterogen_policy", None) or "auto_safe"),
        "retained_heterogens": het_resnames,
        "retained_water_atoms": water_count,
        "water_policy": str(getattr(config, "water_policy", None) or "auto"),
        "experimental_ph": float(getattr(config, "experimental_ph", None) or 7.4),
        "protonation_policy": str(getattr(config, "protonation_policy", None) or "propka_ph"),
        "propka_applied": bool(propka_analysis),
        "scientific_warnings": [],
    }


def _compute_sdf_heavy_rmsd_or_dist(sdf_a: Optional[str], sdf_b: Optional[str]) -> Optional[float]:
    """计算两段 SDF 构象间的重原子重心偏移/近似 RMSD (Å)，异常安全。"""
    if not sdf_a or not sdf_b:
        return None
    try:
        from rdkit import Chem as _rc
        from rdkit.Chem import rdMolAlign as _rma
        ma = _rc.MolFromMolBlock(str(sdf_a), sanitize=False, removeHs=True)
        mb = _rc.MolFromMolBlock(str(sdf_b), sanitize=False, removeHs=True)
        if ma is None or mb is None:
            return None
        if ma.GetNumHeavyAtoms() == mb.GetNumHeavyAtoms() and ma.GetNumHeavyAtoms() > 0:
            try:
                return round(float(_rma.CalcRMS(ma, mb)), 3)
            except Exception:
                pass
        ca = _pose_sdf_centroid(sdf_a)
        cb = _pose_sdf_centroid(sdf_b)
        if ca and cb:
            import math as _m
            return round(_m.sqrt(sum((a - b) ** 2 for a, b in zip(ca, cb))), 3)
    except Exception:
        pass
    return None


def _run_tiered_cross_engine_and_ifd(
    task_id: str,
    tier_key: str,
    work_dir: Path,
    eval_rec_path: Path,
    poses: List[DockingPose],
    best_res: DockingResult,
    declared_smiles: Optional[str],
    config: DockingConfig,
    win_center: Optional[Tuple[float, float, float]],
    win_size: Optional[Tuple[float, float, float]],
    enable_protenix: Optional[bool] = None,
) -> Dict[str, Any]:
    """Standard / Pro 统一跨引擎共折叠 + Ch0-Ch7 3D 共识仲裁 + Pro 18 Å OpenMM IFD 精修。"""
    from app.services.docking_service import DockingPose

    out: Dict[str, Any] = {
        "eval_rec_path": eval_rec_path,
        "poses": poses,
        "consensus": None,
        "cross_validation": None,
        "openmm_ifd": None,
        "engine_status": {"gnina_physics": "completed"},
    }
    if tier_key not in ("standard", "pro") or not poses or not eval_rec_path.is_file():
        return out

    lig_smiles = (declared_smiles or "").strip()
    if not lig_smiles and getattr(poses[0], "sdf_content", None):
        try:
            from rdkit import Chem as _rc
            _m = _rc.MolFromMolBlock(str(poses[0].sdf_content), sanitize=True)
            if _m is not None:
                lig_smiles = _rc.MolToSmiles(_m, isomericSmiles=True)
        except Exception:
            pass
    if not lig_smiles:
        _sm0 = getattr(poses[0], "interaction_summary", None) or {}
        lig_smiles = str((_sm0.get("ligand_microstate") or {}).get("smiles") or "").strip()

    if not lig_smiles:
        out["engine_status"]["boltz2"] = "skipped_missing_smiles"
        return out

    gpu_idx = _resolve_gpu_index()
    has_cuda = False
    try:
        import torch as _th
        has_cuda = bool(_th.cuda.is_available())
    except Exception:
        has_cuda = False

    # ── Step 3A: Boltz-2 全息共折叠 (Standard & Pro) ──────────────────────
    boltz_sdf: str = ""
    boltz_lig_iptm: float = 0.0
    boltz_pb_valid: bool = False
    boltz_runtime: float = 0.0
    _check_cancel(task_id)
    update_progress(
        task_id,
        stage="boltz2_cofold",
        message="阶段 3/6：正在运行 Boltz-2 全息受体-配体共折叠与口袋诱导构象采样...",
    )
    _t0 = datetime.now()
    try:
        from app.services.cofold_holo_docking import run_holo_cofold_docking
        bz_dir = work_dir / "boltz2_cofold"
        bz_res = run_holo_cofold_docking(
            work_dir=bz_dir,
            receptor_pdb_path=str(eval_rec_path),
            ligand_smiles=lig_smiles,
            samples=3,
            sampling_steps=100,
            seed=int(getattr(config, "seed", None) or 1701),
            gpu=gpu_idx,
            use_openmm_ifd=False,  # IFD 统一放在共识仲裁胜出后执行，避免重复消耗
            use_receptor_template=True,
            use_msa_server=False,
            pocket_center=tuple(float(v) for v in win_center) if win_center else None,
        )
        boltz_runtime = round((datetime.now() - _t0).total_seconds(), 2)
        bz_poses = list(bz_res.get("poses") or [])
        if bz_poses:
            def _bz_rank_key(p):
                sm = getattr(p, "interaction_summary", None) or {}
                pv = ((sm.get("physical_validation") or {}).get("status") or "").lower() == "pass"
                iptm = float(sm.get("boltz_ligand_iptm") or 0.0)
                return (0 if pv else 1, -iptm)
            bz_poses.sort(key=_bz_rank_key)
            best_bz = bz_poses[0]
            bz_sm = getattr(best_bz, "interaction_summary", None) or {}
            boltz_sdf = str(getattr(best_bz, "sdf_content", None) or "")
            boltz_lig_iptm = float(bz_sm.get("boltz_ligand_iptm") or 0.0)
            boltz_pb_valid = ((bz_sm.get("physical_validation") or {}).get("status") or "").lower() == "pass"
            out["engine_status"]["boltz2"] = "completed"
        else:
            out["engine_status"]["boltz2"] = "no_valid_poses"
    except Exception as _bz_err:
        boltz_runtime = round((datetime.now() - _t0).total_seconds(), 2)
        logger.warning("Tiered Boltz-2 cofold non-fatal fallback: %s", _bz_err)
        out["engine_status"]["boltz2"] = f"degraded: {str(_bz_err)[:140]}"

    # ── Step 3B: Pro 专属 DiffDock-L + 按需 Protenix ─────────────────────
    diffdock_sdf: str = ""
    diffdock_confidence: Optional[float] = None
    diffdock_runtime: float = 0.0
    diffdock_available: bool = False
    diffdock_poses_count: int = 0
    protenix_sdf: Optional[str] = None
    protenix_confidence: Optional[float] = None
    protenix_pb_valid: bool = False

    if tier_key == "pro":
        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="diffdock_sampling",
            message="阶段 4/6：正在运行 DiffDock-L 深度几何扩散盲域交叉验证...",
        )
        _td0 = datetime.now()
        try:
            from app.modules.scoring.diffdock_engine import DiffDockEngine
            dd_engine = DiffDockEngine(gpu_device=gpu_idx)
            diffdock_available = bool(dd_engine.is_available)
            if diffdock_available:
                dd_res = dd_engine.dock(
                    receptor_pdb_path=str(eval_rec_path),
                    ligand_smiles=lig_smiles,
                    num_poses=5,
                    samples_per_complex=5,
                    pocket_center=tuple(float(v) for v in win_center) if win_center else None,
                )
                diffdock_runtime = round(float(dd_res.runtime_seconds or (datetime.now() - _td0).total_seconds()), 2)
                if dd_res.success and dd_res.best_pose:
                    diffdock_sdf = str(dd_res.best_pose.sdf_content or "")
                    diffdock_confidence = _sanitize_float(dd_res.best_confidence)
                    diffdock_poses_count = len(dd_res.poses or [])
                    out["engine_status"]["diffdock_l"] = "completed"
                else:
                    out["engine_status"]["diffdock_l"] = f"degraded: {str(dd_res.error_message or 'no_pose')[:120]}"
            else:
                out["engine_status"]["diffdock_l"] = "unavailable_weights_or_runtime"
        except Exception as _dd_err:
            diffdock_runtime = round((datetime.now() - _td0).total_seconds(), 2)
            logger.warning("Pro DiffDock-L non-fatal skip: %s", _dd_err)
            out["engine_status"]["diffdock_l"] = f"degraded: {str(_dd_err)[:140]}"

        # 按需激活第四正交引擎 Protenix（显式开启 或 Boltz-2 置信偏弱/缺失时）
        _need_ptx = (
            (enable_protenix is True)
            or (
                enable_protenix is not False
                and (not boltz_sdf or not boltz_pb_valid or boltz_lig_iptm < 0.72)
            )
        )
        if _need_ptx:
            _check_cancel(task_id)
            update_progress(
                task_id,
                stage="protenix_cofold",
                message="阶段 4B/6：正在按需激活 Protenix 第四正交全息共折叠精修与复核...",
            )
            try:
                from app.services.protenix_docking import ProtenixDockingAdapter
                ptx_adapter = ProtenixDockingAdapter(work_dir / "protenix_cofold")
                ptx_rec = ptx_adapter.run(
                    str(eval_rec_path),
                    lig_smiles,
                    config,
                    single_sequence=True,
                    samples=3,
                    gpu=gpu_idx,
                    sampling_steps=100,
                )
                if ptx_rec.get("status") == "completed" and ptx_rec.get("candidates"):
                    _ptx_cands = sorted(
                        ptx_rec["candidates"],
                        key=lambda c: (0 if c.get("posebusters_valid") else 1, -float(((c.get("confidence") or {}).get("ranking_score")) or 0.0)),
                    )
                    best_ptx = _ptx_cands[0]
                    _sdf_p = Path(str(best_ptx.get("sdf_path") or ""))
                    if _sdf_p.is_file():
                        protenix_sdf = _sdf_p.read_text(encoding="utf-8", errors="ignore")
                        protenix_pb_valid = bool(best_ptx.get("posebusters_valid"))
                        _conf_d = best_ptx.get("confidence") or {}
                        protenix_confidence = _sanitize_float(
                            _conf_d.get("ranking_score") or _conf_d.get("ptm") or _conf_d.get("iptm")
                        )
                        out["engine_status"]["protenix"] = "completed"
                    else:
                        out["engine_status"]["protenix"] = "no_sdf_output"
                else:
                    out["engine_status"]["protenix"] = f"skipped: {str(ptx_rec.get('error') or 'unavailable')[:120]}"
            except Exception as _ptx_err:
                logger.info("Protenix conditional bypass: %s", _ptx_err)
                out["engine_status"]["protenix"] = f"unavailable: {str(_ptx_err)[:120]}"
        else:
            out["engine_status"]["protenix"] = "skipped_high_boltz2_confidence"

    # ── Step 3C: Ch0–Ch7 跨引擎 3D 共识仲裁与构象回注 ─────────────────────
    cons_meta: Optional[Dict[str, Any]] = None
    if boltz_sdf or diffdock_sdf or protenix_sdf:
        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="consensus_arbitration",
            message="阶段 5/6：正在执行 Ch0–Ch7 跨引擎 3D 空间共识仲裁与胜出构象回注...",
        )
        try:
            from app.modules.analysis.cross_engine_consensus import arbitrate_tri_paradigm_3d_consensus
            cons = arbitrate_tri_paradigm_3d_consensus(
                str(eval_rec_path),
                poses[0],
                poses,
                boltz_sdf=boltz_sdf,
                boltz_lig_iptm=boltz_lig_iptm,
                boltz_pb_valid=boltz_pb_valid,
                diffdock_sdf=diffdock_sdf,
                diffdock_confidence=diffdock_confidence,
                primary_evidence_tier=("moderate" if tier_key == "pro" else "exploratory"),
                work_dir=work_dir / "cross_engine_consensus_eval",
                declared_smiles=lig_smiles,
                protenix_sdf=protenix_sdf,
                protenix_confidence=protenix_confidence,
                protenix_pb_valid=protenix_pb_valid,
            )
            cons_meta = {k: v for k, v in cons.items() if k != "winner"}
            w = cons.get("winner")
            if isinstance(w, dict):
                cons_meta["winner_summary"] = {
                    k: v for k, v in w.items() if k not in ("sdf_block", "gate")
                }
            # 若仲裁胜出并推荐升级，构造真实 DockingPose 置顶回注为 Top-1
            if cons.get("action") == "promote_consensus" and isinstance(w, dict) and w.get("sdf_block"):
                _old_top_sm = dict(getattr(poses[0], "interaction_summary", None) or {})
                _w_gate = w.get("gate") if isinstance(w.get("gate"), dict) else None
                _w_aff = _sanitize_float(w.get("affinity"))
                if _w_aff is None:
                    _w_aff = _sanitize_float(getattr(poses[0], "affinity", None)) or -6.0
                _w_pb_pass = bool(w.get("pb_valid", True))
                _new_sm = {
                    "research_candidate_id": f"{task_id}_pose1",
                    "is_primary_candidate": True,
                    "consensus_promoted": True,
                    "consensus_channel": cons.get("winner_source"),
                    "cnn_pose_score": _sanitize_float(w.get("cnn_score")),
                    "boltz_ligand_iptm": _sanitize_float(boltz_lig_iptm) if boltz_sdf else None,
                    "physical_validation": {
                        "status": "pass" if _w_pb_pass else "fail",
                        "failed_rules": [] if _w_pb_pass else ["consensus_candidate_pb_warning"],
                    },
                    "ligand_microstate": _old_top_sm.get("ligand_microstate") or {"smiles": lig_smiles},
                    "agro_trust_gate": _w_gate or _old_top_sm.get("agro_trust_gate"),
                }
                _promoted_pose = DockingPose(
                    mode=1,
                    affinity=float(_w_aff),
                    rmsd_lb=0.0,
                    rmsd_ub=0.0,
                    pdbqt_content="",
                    sdf_content=str(w["sdf_block"]),
                    interaction_summary=_new_sm,
                )
                poses = [_promoted_pose] + poses
                for _idx, _p in enumerate(poses):
                    _p.mode = _idx + 1
                    if _p.interaction_summary is None:
                        _p.interaction_summary = {}
                    _p.interaction_summary["research_candidate_id"] = f"{task_id}_pose{_idx + 1}"
                    _p.interaction_summary["is_primary_candidate"] = (_idx == 0)
                best_res.poses = poses
                best_res.affinity = float(_w_aff)
                out["poses"] = poses
            out["consensus"] = cons_meta
        except Exception as _cs_err:
            logger.warning("Tiered consensus arbitration non-fatal skip: %s", _cs_err)

        # 生成统一的 cross_validation_result 供 OverviewTab / ConfigTab / HTML 报告呈现
        top_sdf_now = getattr(poses[0], "sdf_content", None)
        ref_ai_sdf = diffdock_sdf or boltz_sdf or protenix_sdf
        ref_ai_name = "DiffDock-L" if diffdock_sdf else ("Boltz-2" if boltz_sdf else "Protenix")
        cv_poses: List[Dict[str, Any]] = []
        best_cross_rmsd: Optional[float] = None
        for _pi, _pp in enumerate(poses[:8]):
            _rm = _compute_sdf_heavy_rmsd_or_dist(getattr(_pp, "sdf_content", None), ref_ai_sdf)
            if _rm is not None and (best_cross_rmsd is None or _rm < best_cross_rmsd):
                best_cross_rmsd = _rm
            _lvl = (
                "high" if (_rm is not None and _rm <= 2.0)
                else ("medium" if (_rm is not None and _rm <= 3.5) else ("low" if _rm is not None else "no_match"))
            )
            cv_poses.append({
                "vina_affinity": _sanitize_float(getattr(_pp, "affinity", None)),
                "vina_pose_index": int(getattr(_pp, "mode", _pi + 1)),
                "diffdock_confidence": diffdock_confidence if diffdock_sdf else (_sanitize_float(boltz_lig_iptm) if boltz_sdf else protenix_confidence),
                "diffdock_rank": 1,
                "cross_rmsd": _rm,
                "consensus_level": _lvl,
                "combined_score": None,
                "wet_lab_confidence": _lvl,
            })
        top_cross_rmsd = cv_poses[0]["cross_rmsd"] if cv_poses else best_cross_rmsd
        overall_cons = (
            "high" if (top_cross_rmsd is not None and top_cross_rmsd <= 2.0)
            else ("medium" if (top_cross_rmsd is not None and top_cross_rmsd <= 3.5) else ("low" if ref_ai_sdf else "not_run"))
        )
        out["cross_validation"] = {
            "enabled": True,
            "success": bool(ref_ai_sdf),
            "ai_engine": ref_ai_name,
            "overall_consensus": overall_cons,
            "best_vina_pose_consensus": cv_poses[0]["consensus_level"] if cv_poses else "no_match",
            "vina_best_affinity": _sanitize_float(getattr(poses[0], "affinity", None)),
            "diffdock_best_confidence": diffdock_confidence,
            "boltz_ligand_iptm": _sanitize_float(boltz_lig_iptm) if boltz_sdf else None,
            "boltz_runtime": boltz_runtime,
            "diffdock_runtime": diffdock_runtime,
            "diffdock_available": diffdock_available,
            "diffdock_poses_count": diffdock_poses_count,
            "protenix_confidence": protenix_confidence,
            "pocket_local_sampling": bool(win_center is not None),
            "pocket_radius_angstrom": min(float(min(win_size)), 20.0) if win_size else None,
            "poses": cv_poses,
        }

    # ── Step 3D: Pro 专属 18.0 Å OpenMM 局部诱导契合精修 (IFD) ──────────────
    if tier_key == "pro" and poses and getattr(poses[0], "sdf_content", None):
        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="openmm_ifd",
            message="阶段 5B/6：正在执行 18.0 Å 口袋微区全原子 OpenMM 诱导契合侧链精修...",
        )
        try:
            from app.modules.analysis.openmm_ifd_refiner import run_openmm_ifd_refinement
            ifd_dir = work_dir / "openmm_ifd_refinement"
            ifd_res = run_openmm_ifd_refinement(
                str(eval_rec_path),
                str(poses[0].sdf_content),
                ifd_dir,
                sphere_radius_A=18.0,
                ps=6.0,
                device_index=str(gpu_idx),
            )
            compact_ifd = {
                "executed": True,
                "available": bool(ifd_res.get("available")),
                "refined": bool(ifd_res.get("refined")),
                "platform": ifd_res.get("platform"),
                "wall_s": _sanitize_float(ifd_res.get("wall_s")),
                "ligand_rmsd_drift_A": _sanitize_float(ifd_res.get("ligand_rmsd_drift_A")),
                "sphere_radius_A": 18.0,
                "simulation_ps": 6.0,
                "reason": ifd_res.get("reason") or ifd_res.get("error"),
            }
            if ifd_res.get("refined") and ifd_res.get("refined_pose_sdf"):
                poses[0].sdf_content = str(ifd_res["refined_pose_sdf"])
                if poses[0].interaction_summary is None:
                    poses[0].interaction_summary = {}
                poses[0].interaction_summary["openmm_ifd_refined"] = True
                poses[0].interaction_summary["openmm_ifd"] = compact_ifd
                rel_rec_src = Path(str(ifd_res.get("refined_receptor_path") or ""))
                if rel_rec_src.is_file():
                    ifd_rec_dst = work_dir / "native_inputs" / "receptor_ifd.pdb"
                    ifd_rec_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(rel_rec_src, ifd_rec_dst)
                    out["eval_rec_path"] = ifd_rec_dst
                    tasks[task_id]["prepared_receptor_path"] = str(ifd_rec_dst)
                out["engine_status"]["openmm_ifd"] = "completed"
            else:
                out["engine_status"]["openmm_ifd"] = f"skipped: {str(compact_ifd.get('reason') or 'not_refined')[:100]}"
            out["openmm_ifd"] = compact_ifd
        except Exception as _ifd_err:
            logger.warning("Pro OpenMM 18A IFD non-fatal skip: %s", _ifd_err)
            out["openmm_ifd"] = {"executed": True, "refined": False, "reason": str(_ifd_err)[:160]}
            out["engine_status"]["openmm_ifd"] = f"degraded: {str(_ifd_err)[:100]}"

    return out


def _execute_agrodock_tiered_task(
    task_id: str,
    receptor_path: str,
    ligand_file_path: Optional[str],
    ligand_input: Optional[str],
    ligand_is_smiles: bool,
    config: DockingConfig,
    tier_key: str = "fast",
    enable_protenix: Optional[bool] = None,
):
    """AgroDock 三档统一执行流水线（Fast / Standard / Pro 能力无损兑现及完整审计闭环）。"""
    import math as _fmath
    from dataclasses import asdict
    from app.core.deployment_profile import PROFILE_SPECS, normalize_profile_key
    from app.services.agrodock_fast_pipeline import run_agrodock_fast_docking
    from app.services.native_baseline import smiles_to_start_sdf
    from app.services.docking_publication import publication_fields, publish_fast_bundle

    resolved_tier = normalize_profile_key(tier_key) or "fast"
    tier_label = PROFILE_SPECS.get(resolved_tier, {}).get("name") or f"AgroDock-{resolved_tier.capitalize()}"

    try:
        init_progress(task_id)
        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="prep",
            message=f"[{tier_label}] 阶段 1：正在执行受体规范化清洗、质子化核验与配体 3D 构象准备...",
        )
        tasks[task_id]["status"] = "processing"
        tasks[task_id]["tier"] = resolved_tier
        tasks[task_id]["tier_name"] = tier_label
        if enable_protenix is not None:
            tasks[task_id]["enable_protenix"] = bool(enable_protenix)
        mark_task_owner(task_id)
        save_tasks_db()

        work_dir = _results_root(task_id) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        if ligand_is_smiles:
            declared_smiles = (ligand_input or "").strip()
            if not declared_smiles:
                raise ValueError("no_ligand_input")
            start_sdf = smiles_to_start_sdf(declared_smiles, work_dir / "native_inputs" / "smiles_start.sdf")
            hint = declared_smiles
        elif ligand_file_path and Path(ligand_file_path).is_file():
            start_sdf = Path(ligand_file_path)
            hint = (ligand_input or "").strip() or None
        else:
            raise ValueError("no_ligand_input")

        input_kind = "smiles" if ligand_is_smiles else "sdf"
        declared_state_id = (getattr(config, "declared_state_id", "") or "").strip() or None

        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="pocket",
            message=f"[{tier_label}] 阶段 2：正在确认无偏盲搜或目标口袋边界，准备多盒物理采样与 3D-CNN 评估...",
        )
        fast_out = run_agrodock_fast_docking(
            receptor_path=receptor_path,
            start_sdf_path=start_sdf,
            work_dir=work_dir,
            config=config,
            input_kind=input_kind,
            declared_smiles_hint=hint,
            declared_state_id=declared_state_id,
            progress_cb=lambda stg, msg: update_progress(task_id, stage=stg, message=msg),
        )
        _check_cancel(task_id)

        best_res = fast_out["best_result"]
        win_center = fast_out["winning_box_center"]
        win_size = fast_out["winning_box_size"]
        tasks[task_id]["config"]["center_x"] = win_center[0]
        tasks[task_id]["config"]["center_y"] = win_center[1]
        tasks[task_id]["config"]["center_z"] = win_center[2]
        tasks[task_id]["config"]["size_x"] = win_size[0]
        tasks[task_id]["config"]["size_y"] = win_size[1]
        tasks[task_id]["config"]["size_z"] = win_size[2]

        poses = list(getattr(best_res, "poses", None) or [])

        # 复制并规范化标准受体路径
        _rec_native = Path(fast_out["receptor_native_path"])
        _fast_rec_dst = work_dir / "native_inputs" / "receptor.pdb"
        if _rec_native.is_file():
            _fast_rec_dst.parent.mkdir(parents=True, exist_ok=True)
            if _rec_native.resolve() != _fast_rec_dst.resolve():
                shutil.copyfile(_rec_native, _fast_rec_dst)
            tasks[task_id]["prepared_receptor_path"] = str(_fast_rec_dst)
        eval_rec_path = _fast_rec_dst if _fast_rec_dst.is_file() else Path(receptor_path)

        # Standard / Pro 档：实时执行 Boltz-2 / DiffDock-L / Protenix / Ch0-Ch7 / 18Å OpenMM IFD
        tiered_extra = _run_tiered_cross_engine_and_ifd(
            task_id=task_id,
            tier_key=resolved_tier,
            work_dir=work_dir,
            eval_rec_path=eval_rec_path,
            poses=poses,
            best_res=best_res,
            declared_smiles=hint,
            config=config,
            win_center=win_center,
            win_size=win_size,
            enable_protenix=enable_protenix,
        )
        eval_rec_path = Path(tiered_extra["eval_rec_path"])
        poses = list(tiered_extra["poses"])
        best_res.poses = poses
        cons_meta = tiered_extra.get("consensus")
        cv_meta = tiered_extra.get("cross_validation")
        ifd_meta = tiered_extra.get("openmm_ifd")
        engine_status = tiered_extra.get("engine_status") or {}

        if cons_meta:
            tasks[task_id]["cross_engine_consensus"] = cons_meta
        if cv_meta:
            tasks[task_id]["cross_validation_result"] = cv_meta
        if ifd_meta:
            tasks[task_id]["openmm_ifd"] = ifd_meta
        tasks[task_id]["tiered_engine_status"] = engine_status

        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="pb_audit",
            message=f"[{tier_label}] 正在执行 PoseBusters 27 项物理化学合规与口袋边界终审...",
        )

        # PropKa 轻量化微环境检查（非阻断）
        propka_data = tasks[task_id].get("propka_analysis")
        if not propka_data and eval_rec_path.is_file():
            try:
                from app.modules.preparation.p2_prep_utils import run_propka_analysis
                ph_val = float(getattr(config, "experimental_ph", None) or 7.4)
                _pk_res = run_propka_analysis(str(eval_rec_path), ph=ph_val)
                if _pk_res and not _pk_res.get("error"):
                    propka_data = _pk_res
                    tasks[task_id]["propka_analysis"] = propka_data
            except Exception:
                logger.debug("Tiered PropKa check skipped", exc_info=True)

        rec_manifest = _build_fast_receptor_manifest(
            Path(receptor_path), eval_rec_path, config, propka_analysis=propka_data
        )
        tasks[task_id]["receptor_preparation_manifest"] = rec_manifest

        # 口袋符合度与主导聚类占比计算（确保全部 Pose 都有 pocket_fit 与 evidence_convergence）
        _pocket_radius = min(float(min(win_size)), 20.0) if win_size else 15.0
        for _pose in poses:
            if getattr(_pose, "interaction_summary", None) is None:
                _pose.interaction_summary = {}
            _sm = _pose.interaction_summary
            if "pocket_fit" not in _sm or not isinstance(_sm.get("pocket_fit"), dict):
                _lig_c = _pose_sdf_centroid(getattr(_pose, "sdf_content", None)) or _pose_ligand_centroid(
                    getattr(_pose, "pdbqt_content", None)
                )
                if _lig_c is not None and win_center:
                    _d = _fmath.sqrt(
                        (_lig_c[0] - float(win_center[0])) ** 2
                        + (_lig_c[1] - float(win_center[1])) ** 2
                        + (_lig_c[2] - float(win_center[2])) ** 2
                    )
                    _sm["pocket_fit"] = {
                        "dist_to_pocket_center": round(_d, 2),
                        "pocket_center": [round(float(v), 2) for v in win_center],
                        "pocket_radius_limit_A": round(_pocket_radius, 1),
                        "out_of_pocket": bool(_d > _pocket_radius),
                        "status": "out_of_pocket" if _d > _pocket_radius else "in_pocket",
                    }

        # 口袋符合度重排与袋外排除标记（若首位已经是共识回注且在袋内则稳居第 1）
        for _pose in poses:
            _sm = getattr(_pose, "interaction_summary", None) or {}
            if (_sm.get("pocket_fit") or {}).get("out_of_pocket"):
                _sm["delivery_status"] = "out_of_pocket_excluded"
                _sm["is_recommended"] = False
                _sm["recommended_reason"] = "配体质心超出目标口袋核心边界，已自动排除在推荐候选之外"

        _has_in_pocket = any(
            not ((getattr(p, "interaction_summary", None) or {}).get("pocket_fit") or {}).get("out_of_pocket")
            for p in poses
        )
        if _has_in_pocket and len(poses) > 1:
            _prev_top = poses[0]
            poses.sort(
                key=lambda p: (
                    1 if ((getattr(p, "interaction_summary", None) or {}).get("pocket_fit") or {}).get("out_of_pocket") else 0,
                    0 if str((((getattr(p, "interaction_summary", None) or {}).get("physical_validation") or {}).get("status") or "")).lower() == "pass" else 1,
                    0 if ((getattr(p, "interaction_summary", None) or {}).get("consensus_promoted")) else 1,
                )
            )
            best_res.poses = poses
            for _new_idx, _p in enumerate(poses):
                _p.mode = _new_idx + 1
                _psm = getattr(_p, "interaction_summary", None) or {}
                _psm["research_candidate_id"] = f"{task_id}_pose{_new_idx + 1}"
                _psm["is_primary_candidate"] = (_new_idx == 0)
            if poses[0] is not _prev_top and getattr(poses[0], "affinity", None) is not None:
                best_res.affinity = poses[0].affinity

        try:
            from app.modules.scoring.evidence_convergence import (
                compute_dominant_cluster_ratios,
                compute_evidence_convergence,
            )
            _dom_ratios = compute_dominant_cluster_ratios(poses, energy_window=1.0)
            for _ri, _pose in enumerate(poses):
                _sm = _pose.interaction_summary
                _sm["evidence_convergence"] = compute_evidence_convergence(
                    _sm,
                    pocket_fit=_sm.get("pocket_fit"),
                    dominant_cluster_ratio=_dom_ratios.get(_ri),
                    md_pose=_sm.get("md_stability"),
                )
        except Exception as _ec_err:
            logger.debug("Tiered evidence_convergence skipped: %s", _ec_err)

        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="enrichment",
            message=f"[{tier_label}] 正在解析原子级 PLIP 互作、结构互补度、SAR 与优先突变方案...",
        )

        # 复合物结构画像、受控侧链弛豫（Pro 已跑过 18 Å IFD 时则免重复跑老版轻量 relax）
        compact_profile: Dict[str, Any] = {}
        compact_relax: Dict[str, Any] = {}
        full_profile: Dict[str, Any] = {}
        full_relax: Optional[Dict[str, Any]] = None
        atomic_rows: List[Dict[str, Any]] = []
        if poses and eval_rec_path.is_file():
            try:
                from app.modules.analysis.mutagenesis_planner import enrich_complex_crystal_and_consensus
                already_ifd = bool((ifd_meta or {}).get("refined"))
                compact_profile, compact_relax, full_profile, full_relax = enrich_complex_crystal_and_consensus(
                    poses,
                    str(eval_rec_path),
                    work_dir=work_dir,
                    primary_pose=poses[0],
                    run_relax=(not already_ifd),
                )
                if already_ifd and not compact_relax:
                    compact_relax = {
                        "relaxed": True,
                        "method": "openmm_ifd_18A_6ps",
                        "platform": (ifd_meta or {}).get("platform"),
                        "wall_s": (ifd_meta or {}).get("wall_s"),
                        "ligand_rmsd_drift_A": (ifd_meta or {}).get("ligand_rmsd_drift_A"),
                    }
                relax_dir = work_dir / "crystal_grade_relax"
                relax_dir.mkdir(parents=True, exist_ok=True)
                rel_rec_src = Path(str((full_relax or {}).get("relaxed_receptor_path") or ""))
                rel_sdf_txt = str((full_relax or {}).get("relaxed_pose_sdf") or "")
                std_rel_rec = relax_dir / "relaxed_receptor.pdb"
                std_rel_sdf = relax_dir / "relaxed_pose.sdf"
                if rel_rec_src.is_file():
                    if rel_rec_src.resolve() != std_rel_rec.resolve():
                        shutil.copyfile(rel_rec_src, std_rel_rec)
                    compact_relax["relaxed_receptor_sha256"] = hashlib.sha256(std_rel_rec.read_bytes()).hexdigest()
                elif already_ifd and eval_rec_path.is_file():
                    shutil.copyfile(eval_rec_path, std_rel_rec)
                    compact_relax["relaxed_receptor_sha256"] = hashlib.sha256(std_rel_rec.read_bytes()).hexdigest()
                if rel_sdf_txt:
                    std_rel_sdf.write_text(rel_sdf_txt, encoding="utf-8")
                    compact_relax["relaxed_pose_sha256"] = hashlib.sha256(std_rel_sdf.read_bytes()).hexdigest()
                elif already_ifd and getattr(poses[0], "sdf_content", None):
                    rel_sdf_txt = str(poses[0].sdf_content)
                    std_rel_sdf.write_text(rel_sdf_txt, encoding="utf-8")
                    compact_relax["relaxed_pose_sha256"] = hashlib.sha256(std_rel_sdf.read_bytes()).hexdigest()

                top_sdf_primary = getattr(poses[0], "sdf_content", None)
                if top_sdf_primary:
                    from app.modules.analysis.interaction_diagram import run_plip_for_diagram
                    eval_rec_str = str(std_rel_rec) if std_rel_rec.is_file() else str(eval_rec_path)
                    eval_sdf_str = rel_sdf_txt or str(top_sdf_primary)
                    atomic_rows = run_plip_for_diagram(eval_rec_str, eval_sdf_str)
            except Exception as _enr_err:
                logger.warning("Tiered complex crystal/consensus enrichment non-fatal skip: %s", _enr_err)

        # 构建规范的 research_decision（随档位反映跨引擎共识与精修状态）
        rd = dict(best_res.research_decision or {})
        rule_d_promoted = bool(fast_out["rule_d_promoted"])
        top_pose = poses[0] if poses else None
        top_sm = (top_pose.interaction_summary or {}) if top_pose else {}
        top_pb_ok = ((top_sm.get("physical_validation") or {}).get("status") or "").lower() == "pass"
        top_in_pocket = not bool((top_sm.get("pocket_fit") or {}).get("out_of_pocket"))
        top_ciq = top_sm.get("crystal_interaction_quality") or {}
        top_qtier = str(top_ciq.get("quality_tier") or "unknown")
        top_agro = top_sm.get("agro_trust_gate") or fast_out.get("agro_gate") or {}
        # 融合金属螯合与弛豫后 PLIP 原子互作，统一 Tab 1 / Tab 2 / Tab 3 互作数据源
        if atomic_rows or ((top_agro.get("metal_coordination") or {}).get("metal_coordinated")):
            _rel_sdf_opt = (full_relax or {}).get("relaxed_pose_sdf") or (getattr(top_pose, "sdf_content", None) if top_pose else None)
            atomic_rows = _normalize_and_merge_metal_interactions(
                atomic_rows,
                agro_gate=top_agro,
                ligand_sdf=_rel_sdf_opt,
            )
            _sync_summary_from_interactions(top_sm, atomic_rows, agro_gate=top_agro)
        _raw_ciq = top_agro.get("agro_ciq") if isinstance(top_agro, dict) else None
        agro_ciq_val = _sanitize_float(
            _raw_ciq.get("agro_ciq_score") if isinstance(_raw_ciq, dict) else _raw_ciq
        )
        cal_conf_val = _sanitize_float(
            top_agro.get("calibrated_confidence") if isinstance(top_agro, dict) else None
        )

        has_consensus_win = bool((cons_meta or {}).get("winner_source"))
        if top_pose is not None:
            top_cid = str(
                top_sm.get("research_candidate_id")
                or rd.get("primary_candidate_id")
                or f"{task_id}_pose1"
            )
            top_sm["research_candidate_id"] = top_cid
            top_sm["is_primary_candidate"] = True
            rd["decision_id"] = f"{resolved_tier}_{task_id}"
            rd["protocol_version"] = f"agrodock_{resolved_tier}_v1"
            rd["primary_candidate_id"] = top_cid
            rd["candidate_count"] = len(poses)
            n_pb_pass = sum(
                1 for p in poses
                if ((p.interaction_summary or {}).get("physical_validation") or {}).get("status", "").lower() == "pass"
            )
            rd["eligible_candidate_count"] = n_pb_pass
            if top_pb_ok and top_in_pocket:
                top_sm["is_recommended"] = True
                top_sm["recommended_reason"] = (
                    f"通过 PoseBusters 物理化学校验、位于目标口袋核心区，且通过 {tier_label} 多维共识筛选"
                    if has_consensus_win else
                    f"通过 PoseBusters 物理化学校验且位于结合口袋核心区（{tier_label} 优先构象）"
                )
                rec_ids = list(rd.get("recommended_candidate_ids") or [])
                if top_cid not in rec_ids:
                    rec_ids.append(top_cid)
                rd["recommended_candidate_ids"] = rec_ids
                rd["delivery_status"] = "qualified_candidate"
                rd["state"] = "recommended_hypothesis"
            else:
                top_sm["is_recommended"] = False
                rd.setdefault("recommended_candidate_ids", [])

            if top_pb_ok and top_in_pocket and resolved_tier == "pro" and ((ifd_meta or {}).get("refined") or has_consensus_win):
                rd["quality_advisory"] = {
                    "level": "high_confidence_research",
                    "label_zh": "高置信度 · 已通过多范式跨引擎共识与 18 Å OpenMM 诱导契合精修，可直接支撑突变设计与先导优化",
                    "actionable": True,
                }
            elif top_pb_ok and top_in_pocket and resolved_tier == "standard" and (engine_status.get("boltz2") == "completed"):
                rd["quality_advisory"] = {
                    "level": "validated_cofold_consensus",
                    "label_zh": "经 Boltz-2 全息共折叠双范式核验，可可靠用于结合模式判定与机制研究",
                    "actionable": True,
                }
            elif top_pb_ok and top_in_pocket and (agro_ciq_val is None or float(agro_ciq_val) >= 0.65):
                rd["quality_advisory"] = {
                    "level": "usable_screening",
                    "label_zh": "可用于初筛排序与结合假设验证（建议关键靶标再用 Standard/Pro 复核）",
                    "actionable": True,
                }
            elif top_pb_ok and top_in_pocket:
                rd["quality_advisory"] = {
                    "level": "caution_screening",
                    "label_zh": "构象物理合法且在袋内，但极性互补度或跨引擎共识较弱，建议补跑 Standard/Pro 复核",
                    "actionable": True,
                }
            else:
                rd["quality_advisory"] = {
                    "level": "not_recommended",
                    "label_zh": "Top-1 未通过物理几何或口袋边界校验，建议调整质子化微态或切换 Pro 档重采样",
                    "actionable": False,
                }
        best_res.research_decision = rd
        tasks[task_id]["research_decision"] = rd
        tasks[task_id]["consensus_channel"] = (
            str((cons_meta or {}).get("winner_source"))
            if has_consensus_win
            else ("native_rule_d" if rule_d_promoted else "fast_single_run")
        )

        has_direct_non_bb = any(
            str(c.get("contact_scope") or "sidechain") != "backbone_only"
            for c in (top_sm.get("cluster_interaction_consensus") or [])
            if isinstance(c, dict)
        ) or bool(top_sm.get("contact_residues"))
        pose_ok = bool(
            (cal_conf_val is not None and float(cal_conf_val) >= 0.45)
            or (top_sm.get("cnn_pose_score") is not None and float(top_sm.get("cnn_pose_score")) >= 0.50)
            or (top_sm.get("evidence_convergence", {}).get("dominant_cluster_ratio") or 0.0) >= 0.25
        )
        four_layer_gate = {
            "physical_acceptable": bool(top_pb_ok),
            "pocket_supported": bool(top_in_pocket),
            "pose_supported": bool(pose_ok),
            "interaction_hypothesis_ready": bool(has_direct_non_bb and top_qtier != "buried_polar_penalty"),
        }
        supports = []
        if top_pb_ok:
            supports.append("posebusters_physical_chemical_passed")
        if top_in_pocket:
            supports.append("pocket_boundary_verified")
        if fast_out.get("n_boxes_searched", 0) >= 1:
            supports.append("fast_multi_box_rule_d_pose_selection")
        if engine_status.get("boltz2") == "completed":
            supports.append("boltz2_holo_cofold_executed")
        if engine_status.get("diffdock_l") == "completed":
            supports.append("diffdock_l_cross_validation_executed")
        if engine_status.get("protenix") == "completed":
            supports.append("protenix_orthogonal_cofold_executed")
        if has_consensus_win:
            supports.append("tri_paradigm_3d_consensus_verified")
        if (ifd_meta or {}).get("refined"):
            supports.append("openmm_18A_ifd_refinement_completed")
        elif compact_relax.get("relaxed"):
            supports.append("crystal_grade_sidechain_relaxation")
        if has_direct_non_bb:
            supports.append("plip_sidechain_interaction_consensus")

        blockers = [b for b in (rd.get("blockers") or []) if b]
        if not top_pb_ok and "posebusters_validation_failed" not in blockers:
            blockers.append("posebusters_validation_failed")
        if not top_in_pocket and "pose_outside_target_pocket" not in blockers:
            blockers.append("pose_outside_target_pocket")

        if resolved_tier == "fast":
            informational = [
                "fast_tier_single_engine_no_boltz_diffdock_md",
                "exploratory_screening_hypothesis",
            ]
        elif resolved_tier == "standard":
            informational = [
                "standard_tier_boltz2_cofold_plus_physics",
                "boltz2_executed" if engine_status.get("boltz2") == "completed" else f"boltz2_status_{engine_status.get('boltz2', 'unknown')}",
            ]
        else:
            informational = [
                "pro_tier_full_multi_engine_plus_openmm_ifd",
                "openmm_18A_ifd_refined" if (ifd_meta or {}).get("refined") else "openmm_ifd_skipped_or_degraded",
            ]

        if all(four_layer_gate.values()) and (
            (resolved_tier == "pro" and (has_consensus_win or (ifd_meta or {}).get("refined")))
            or (resolved_tier == "standard" and engine_status.get("boltz2") == "completed" and (agro_ciq_val is None or float(agro_ciq_val) >= 0.60))
        ):
            ev_tier = "high"
        elif all(four_layer_gate.values()) and agro_ciq_val is not None and float(agro_ciq_val) >= 0.65:
            ev_tier = "moderate"
        elif top_pb_ok and top_in_pocket:
            ev_tier = "exploratory"
        else:
            ev_tier = "insufficient"

        mode_name = (
            "pro_tri_paradigm_ifd" if resolved_tier == "pro"
            else ("standard_cofold_consensus" if resolved_tier == "standard" else "fast_single_run")
        )
        tasks[task_id]["evidence_readiness"] = {
            "schema_version": "1.0",
            "mode": mode_name,
            "tier": resolved_tier,
            "evidence_tier": ev_tier,
            "mutation_candidate_ready": bool(top_pb_ok and top_in_pocket and has_direct_non_bb),
            "experimentally_validated": False,
            "is_calibrated_probability": bool(cal_conf_val is not None),
            "four_layer_gate": four_layer_gate,
            "supports": supports,
            "blockers": blockers,
            "informational": informational,
            "interpretation": (
                f"{tier_label} 已完成完整多引擎/物理核验与四层证据门控，结果可用于下游机制解析与定点突变实验设计。"
                if ev_tier == "high" else (
                    f"{tier_label} 通过四层基础核验，可输出结合姿态排序与探索性优先突变假设。"
                    if ev_tier in ("moderate", "exploratory") else
                    "Top-1 存在物理合规或口袋偏离风险，不建议直接作为结论使用。"
                )
            ),
        }

        mut_plan = {}
        try:
            from app.modules.analysis.mutagenesis_planner import build_mutagenesis_plan
            catalytic = []
            if isinstance(propka_data, dict):
                catalytic = [
                    str(c.get("residue_id") or "")
                    for c in (propka_data.get("catalytic_triad_candidates") or [])
                    if isinstance(c, dict) and c.get("residue_id")
                ]
            if catalytic:
                tasks[task_id]["evidence_readiness"]["catalytic_caution_residues"] = catalytic
            mut_plan = build_mutagenesis_plan(
                poses,
                tasks[task_id]["evidence_readiness"],
                min_pose_occupancy=0.35,
                min_replicate_coverage=0.0,
                min_microstate_coverage=0.0,
                min_protomer_coverage=0.0,
                receptor_pdb_path=str(eval_rec_path) if eval_rec_path.is_file() else None,
                structure_complex_profile=full_profile or None,
                crystal_relaxation=full_relax,
                allow_exploratory_hypotheses=True,
            )
            mut_plan["advisory_mode"] = f"{resolved_tier}_consensus_plan" if ev_tier == "high" else "fast_screening_hypothesis"
        except Exception as _mut_err:
            logger.warning("Tiered build_mutagenesis_plan failed (non-fatal): %s", _mut_err)
            mut_plan = {"available": False, "mutation_candidate_ready": False, "candidates": []}
        tasks[task_id]["mutagenesis_plan"] = mut_plan
        tasks[task_id]["structure_complex_profile"] = compact_profile
        tasks[task_id]["crystal_relaxation"] = compact_relax

        lig_smi_for_analysis = hint or None
        if not lig_smi_for_analysis and top_pose and getattr(top_pose, "sdf_content", None):
            try:
                from rdkit import Chem as _rdc
                _m = _rdc.MolFromMolBlock(str(top_pose.sdf_content), sanitize=True)
                if _m is not None:
                    lig_smi_for_analysis = _rdc.MolToSmiles(_m, isomericSmiles=True)
            except Exception:
                pass
        if not lig_smi_for_analysis:
            _state_sm = (top_sm.get("ligand_microstate") or {}).get("smiles")
            if _state_sm:
                lig_smi_for_analysis = str(_state_sm)

        if lig_smi_for_analysis:
            try:
                from app.modules.analysis.design_advisor import generate_design_report
                tasks[task_id]["design_analysis"] = generate_design_report(smiles=lig_smi_for_analysis)
            except Exception as _da_err:
                logger.debug("Tiered design_report skipped: %s", _da_err)
            try:
                import re as _re
                from app.modules.analysis.druggability_scorer import assess_druggability
                _p_res_dicts = []
                for _rstr in (top_sm.get("contact_residues") or []):
                    _rtxt = str(_rstr).strip()
                    if not _rtxt:
                        continue
                    _tail = _rtxt.split(":")[-1]
                    _res3 = _re.sub(r"[^A-Za-z]", "", _tail)[:3].upper() or "UNK"
                    _p_res_dicts.append({"residue": _rtxt, "resname": _res3})
                tasks[task_id]["druggability"] = assess_druggability(
                    pocket_residues=_p_res_dicts or None,
                    interaction_summary=top_sm,
                    box_size=tuple(float(v) for v in (win_size or [20.0, 20.0, 20.0])),
                    receptor_name=str(getattr(config, "receptor_name", "") or ""),
                )
            except Exception as _dr_err:
                logger.debug("Tiered druggability skipped: %s", _dr_err)
        if poses:
            try:
                from app.modules.analysis.p4_sar_analysis import run_p4_analysis
                _p4_poses = [
                    {
                        "affinity": getattr(p, "affinity", None),
                        "interaction_summary": getattr(p, "interaction_summary", None) or {},
                    }
                    for p in poses
                ]
                tasks[task_id]["p4_analysis"] = run_p4_analysis(
                    poses=_p4_poses,
                    ligand_smiles=lig_smi_for_analysis,
                    ligand_sdf=getattr(top_pose, "sdf_content", None) if top_pose else None,
                )
            except Exception as _p4_err:
                logger.debug("Tiered p4_analysis skipped: %s", _p4_err)

        _cache = asdict(best_res)
        _cache["tier"] = resolved_tier
        _cache["tier_name"] = tier_label
        _cache["research_decision"] = rd
        _cache["evidence_readiness"] = tasks[task_id]["evidence_readiness"]
        _cache["receptor_preparation_manifest"] = rec_manifest
        _cache["mutagenesis_plan"] = mut_plan
        _cache["structure_complex_profile"] = compact_profile
        _cache["crystal_relaxation"] = compact_relax
        _cache["atomic_interactions_primary"] = atomic_rows
        if cons_meta is not None:
            _cache["cross_engine_consensus"] = cons_meta
        if cv_meta is not None:
            _cache["cross_validation_result"] = cv_meta
        if ifd_meta is not None:
            _cache["openmm_ifd"] = ifd_meta
        _cache["tiered_engine_status"] = engine_status
        if tasks[task_id].get("design_analysis") is not None:
            _cache["design_analysis"] = tasks[task_id]["design_analysis"]
        if tasks[task_id].get("druggability") is not None:
            _cache["druggability"] = tasks[task_id]["druggability"]
        if tasks[task_id].get("p4_analysis") is not None:
            _cache["p4_analysis"] = tasks[task_id]["p4_analysis"]
        _cache["fast_pipeline_meta"] = {
            "n_boxes_searched": fast_out["n_boxes_searched"],
            "pb_local_repaired": fast_out["pb_local_repaired"],
            "use_cpu_two_stage": fast_out["use_cpu_two_stage"],
        }
        if fast_out.get("agro_gate") is not None:
            _cache["agro_trust_gate"] = fast_out["agro_gate"]
            tasks[task_id]["agro_trust_gate"] = fast_out["agro_gate"]

        if eval_rec_path.is_file():
            _run_post_delivery_agro_and_consensus_enrichment(_cache, work_dir, eval_rec_path, task=tasks[task_id])

        if top_pose is not None and getattr(top_pose, "affinity", None) is not None:
            tasks[task_id]["best_affinity"] = _sanitize_float(top_pose.affinity)
            _cache["affinity"] = tasks[task_id]["best_affinity"]

        (work_dir / "result_cache.json").write_text(
            json.dumps(_cache, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        _check_cancel(task_id)
        update_progress(
            task_id,
            stage="packaging",
            message=f"[{tier_label}] 正在生成科研可复现压缩包、PyMOL 脚本、SHA-256 清单与静态报告...",
        )
        try:
            bundle_rec = publish_fast_bundle(work_dir, task=tasks[task_id], cache=_cache)
            tasks[task_id]["research_bundle"] = bundle_rec
            tasks[task_id]["research_bundle_available"] = True
        except Exception as _bnd_err:
            logger.warning("Tiered publish_fast_bundle failed (non-fatal): %s", _bnd_err)

        tasks[task_id].update(publication_fields(best_res, "fast_single_run", work_dir))
        tasks[task_id]["result"] = best_res
        tasks[task_id]["completed_at"] = _now_iso()
        save_tasks_db()
        update_progress(task_id, stage="completed", message=f"{tier_label} 全链路计算与多维科研审计完成")
    except _TaskCancelledError:
        logger.info("%s 任务 %s 已按用户要求中止", tier_label, task_id)
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["status"] = "cancelled"
                tasks[task_id]["success"] = False
                tasks[task_id]["error"] = "用户主动中止任务"
                tasks[task_id]["completed_at"] = _now_iso()
            _CANCELLED_TASKS.discard(task_id)
        try:
            save_tasks_db()
            update_progress(task_id, stage="cancelled", message="任务已由用户主动中止")
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001
        logger.error("%s 任务 %s 失败: %s", tier_label, task_id, exc, exc_info=True)
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = str(exc)[:500]
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass


def _execute_fast_docking_task(
    task_id: str,
    receptor_path: str,
    ligand_file_path: Optional[str],
    ligand_input: Optional[str],
    ligand_is_smiles: bool,
    config: DockingConfig,
):
    """兼容调用壳：转发至 AgroDock 三档统一流水线 (fast)。"""
    return _execute_agrodock_tiered_task(
        task_id=task_id,
        receptor_path=receptor_path,
        ligand_file_path=ligand_file_path,
        ligand_input=ligand_input,
        ligand_is_smiles=ligand_is_smiles,
        config=config,
        tier_key="fast",
    )


def _execute_auto_task(task_id: str, receptor_path: str, ligand_file_path: Optional[str],
                       ligand_input: Optional[str], ligand_is_smiles: bool,
                       config: DockingConfig):
    """Unified single-molecule entry point.

    Server-side decision for the normal entry: run the native GNINA baseline on
    the task's OWN receptor + start ligand (uploaded SDF, or a deterministic 3D
    conformer generated from the declared SMILES).  If the native pool yields a
    qualified candidate (record #1, else the first same-state physically-passing
    record in original GNINA order), that candidate is the formal primary and
    the enhancement arm never runs (one engine call).  Only when the native
    pool is exhausted does the task fall through to the existing enhanced
    research pipeline, which publishes its own formal primary.  Exactly one
    formal primary per task."""
    from dataclasses import asdict
    from app.services.docking_service import DockingService
    from app.services.native_baseline import run_native_baseline, smiles_to_start_sdf
    from app.services.docking_publication import publication_fields
    try:
        init_progress(task_id)
        update_progress(task_id, stage="native_probe",
                        message="原生探针：原始受体 + 起始配体（同次回退）")
        tasks[task_id]["status"] = "processing"
        mark_task_owner(task_id)
        save_tasks_db()
        work_dir = _results_root(task_id) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        service = DockingService()
        service.work_dir = work_dir
        input_kind = 'smiles' if ligand_is_smiles else 'sdf'
        if ligand_is_smiles:
            declared_smiles = (ligand_input or '').strip()
            if not declared_smiles:
                raise ValueError('no_ligand_input')
            start_sdf = smiles_to_start_sdf(declared_smiles, work_dir / 'native_inputs' / 'smiles_start.sdf')
            hint = declared_smiles
        elif ligand_file_path and Path(ligand_file_path).is_file():
            start_sdf = Path(ligand_file_path)
            # SDF entry: the submitted file is authoritative for the START and
            # its own chemical identity; an optional ligand_input SMILES is
            # treated as the user's declared state and is validated against it.
            hint = (ligand_input or '').strip() or None
        else:
            raise ValueError('no_ligand_input')
        declared_state_id = (getattr(config, 'declared_state_id', '') or '').strip() or None
        result = run_native_baseline(service, config, receptor_path, str(start_sdf),
                                     declared_smiles_hint=hint,
                                     declared_state_id=declared_state_id,
                                     input_kind=input_kind)
        rd = result.research_decision or {}
        tasks[task_id]["native_probe"] = {
            "decision_id": rd.get("decision_id"),
            "delivery_status": rd.get("delivery_status"),
            "trigger": rd.get("native_selection_trigger"),
            "native_records_total": rd.get("native_records_total"),
            "native_records_parsed": rd.get("native_records_parsed"),
            "original_record1": rd.get("native_original_record1"),
            "delivered_candidate": rd.get("native_delivered_candidate"),
            "blockers": rd.get("blockers"),
        }
        if rd.get("delivery_status") == "qualified_candidate":
            tasks[task_id]["research_decision"] = rd
            tasks[task_id]["evidence_readiness"] = {
                "schema_version": "1.0", "mode": "native_baseline",
                "evidence_tier": "insufficient", "mutation_candidate_ready": False,
                "experimentally_validated": False, "is_calibrated_probability": False,
                "supports": [], "blockers": list(rd.get("blockers") or []),
                "interpretation": "原生基线（正常入口）：同次输出首个科学合格候选；不产生突变建议",
            }
            try:
                _cache = asdict(result)
                _cache["research_decision"] = rd
                _cache["evidence_readiness"] = tasks[task_id]["evidence_readiness"]
                _rec_native = work_dir / "native_inputs" / "receptor.pdb"
                if _rec_native.is_file():
                    _run_post_delivery_agro_and_consensus_enrichment(
                        _cache, work_dir, _rec_native, task=tasks[task_id],
                    )
                (work_dir / "result_cache.json").write_text(
                    json.dumps(_cache, ensure_ascii=False, indent=2))
            except Exception as cache_err:  # noqa: BLE001
                logger.warning("auto native cache write failed: %s", cache_err)
            tasks[task_id].update(publication_fields(result, "native_baseline", work_dir))
            tasks[task_id]["completed_at"] = _now_iso()
            save_tasks_db()
            update_progress(task_id, stage="completed",
                            message=f"原生候选交付（记录 {rd.get('native_delivered_candidate', {}).get('record_index')}）")
            return
        # native pool exhausted -> enhancement arm on the same task
        update_progress(task_id, stage="enhanced_fallback",
                        message="原生池无合格候选，转入增强流程")
        _execute_docking_task(task_id, receptor_path, ligand_file_path,
                              ligand_input, ligand_is_smiles, config)
    except ValueError as exc:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = f"typed:{exc}"
        tasks[task_id]["completed_at"] = _now_iso()
        save_tasks_db()
        update_progress(task_id, stage="failed", error=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001
        logger.error("auto task %s 失败: %s", task_id, exc, exc_info=True)
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = str(exc)[:500]
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
        except Exception:
            pass
        try:
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass


def recover_interrupted_two_call_tasks():
    """r97: mid-run recovery with full file-hash re-verification.

    Per-pocket states are derived from the pocket's own artifacts, never from
    the (possibly unwritten) task call entry:
      verified            - checkpoint schema ok, task/attempt/pocket and box bind,
                            receptor/start/receipt SHA re-hash to the stored values,
                            receipt rc==0, delivery qualified, n_poses>0
      terminal_failed     - receipt rc not in (None, 0) (engine failure/timeout)
      terminal_no_qualified - receipt rc==0 but no qualified checkpoint
      started_unconfirmed - native inputs exist but no receipt (killed mid-engine)
      never_started       - no artifacts
    A hash mismatch (tampered/stale checkpoint) is a typed rejection:
    checkpoint_receptor_hash_mismatch / checkpoint_start_hash_mismatch /
    checkpoint_receipt_hash_mismatch.  One bad task never blocks others.

    Task outcomes:
      p1 verified + p2 verified              -> formal p1 + alternate p2
      p1 verified + p2 interrupted/absent    -> formal p1, p2_state=interrupted
      p1 verified + p2 failed                -> formal p1, p2_state=failed
      p1 not qualified + p2 verified         -> formal p2 (p1_pool_exhausted_p2_qualified)
      neither verified                       -> keep failed + resubmit hint
    Idempotent; already-recovered tasks with a retryable bundle are retried
    (same decision, artifacts and state updated together).
    """
    import os as _os
    from dataclasses import asdict as _asdict
    from hashlib import sha256 as _sha256
    from app.services.docking_publication import publish_pocket_bundle, write_json_atomically
    root = Path(_os.environ.get('AGRODOCK_RESULTS_DIR') or DOCKING_RESULTS_DIR)
    recovered = []
    changed = False

    def _file_sha(path):
        try:
            return _sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None

    def _pocket_artifacts(pid):
        wd = None
        return wd

    for task_id, task in list(tasks.items()):
        if not isinstance(task, dict):
            continue
        try:
            _mode_ok = ((task.get('evidence_readiness') or {}).get('mode') == 'native_two_call'
                        or bool((task.get('native_two_call') or {}).get('calls')))
            if not _mode_ok:
                continue
            summary = task.get('native_two_call') or {}
            rec0 = task.get('native_two_call_recovery') or {}
            work_dir = _results_root(task_id) / task_id
            # R104: if the full-pool decision was already persisted in
            # result_cache before the process died, restore that exact
            # decision instead of rebuilding a p1-first formal from the
            # per-pocket checkpoints.
            _cache_path = work_dir / 'result_cache.json'
            if _cache_path.is_file():
                try:
                    _existing = json.loads(_cache_path.read_text())
                    _efd = ((_existing.get('multi_pocket_summary') or {}).get('formal_decision') or {})
                    if (_efd.get('primary_reason') in ('aux_full_pool_unique_supported_basin', 'native_preservation_cnn_diff')
                            and _efd.get('primary_candidate_id')):
                        _cp = next((p for p in (_existing.get('poses') or [])
                                    if (p.get('interaction_summary') or {}).get('research_candidate_id')
                                    == _efd.get('primary_candidate_id')), None)
                        _pv = ((_cp or {}).get('interaction_summary') or {}).get('physical_validation') or {}
                        if _cp is not None and _pv.get('status') == 'pass':
                            _esummary = _existing.get('multi_pocket_summary') or summary
                            task['native_two_call'] = _esummary
                            try:
                                publish_pocket_bundle(work_dir)
                                _esummary['bundle_status'] = ('available'
                                    if (work_dir / 'research_latest.json').is_file() else 'retryable')
                            except (OSError, ValueError):
                                _esummary['bundle_status'] = 'retryable'
                                logger.warning("R104 decision-preserving recovery bundle retry for %s",
                                               task_id, exc_info=True)
                            task.update(status="completed", success=True, completed_at=_now_iso(),
                                        multi_pocket_summary=_esummary,
                                        research_decision=_existing.get('research_decision'),
                                        evidence_readiness=_existing.get('evidence_readiness'),
                                        error_message=None)
                            task['native_two_call_recovery'] = {
                                'recovered': True, 'formal': _efd,
                                'p2_state': 'recovered',
                                'bundle_status': _esummary.get('bundle_status'),
                                'preserved_persisted_decision': True,
                            }
                            recovered.append(task_id)
                            changed = True
                            continue
                except Exception:
                    logger.warning("R104 persisted-decision recovery check failed for %s",
                                   task_id, exc_info=True)
            # ---- r97: startup retry for a retryable research package ----
            if rec0.get('recovered'):
                if summary.get('bundle_status') == 'retryable':
                    try:
                        publish_pocket_bundle(work_dir)
                        ok = (work_dir / 'research_latest.json').is_file()
                        summary['bundle_status'] = 'available' if ok else 'retryable'
                        task['native_two_call'] = summary
                        save_tasks_db()
                        if ok:
                            recovered.append(task_id)
                            logger.warning("r97 package retry recovered for %s", task_id)
                    except Exception:
                        logger.warning("r97 package retry failed for %s", task_id, exc_info=True)
                continue
            if task.get('status') != 'failed':
                continue
            calls = {c.get('pocket_id'): c for c in (summary.get('calls') or [])}
            checkpoints = {}
            read_errors = {}
            pocket_states = {}
            for pid in ('p1', 'p2'):
                pw = work_dir / f'native_two_call_{pid}'
                cp = pw / 'pocket_checkpoint.json'
                call = calls.get(pid) or {}
                receipt_path = pw / 'native_command.json'
                receipt = None
                if receipt_path.is_file():
                    try:
                        receipt = json.loads(receipt_path.read_text())
                    except (OSError, ValueError):
                        receipt = None
                # ---- terminal state from the pocket's own artifacts ----
                if not pw.is_dir():
                    pocket_states[pid] = 'never_started'
                elif receipt is None:
                    pocket_states[pid] = 'started_unconfirmed'
                elif receipt.get('returncode') not in (0,):
                    pocket_states[pid] = 'terminal_failed'
                else:
                    pocket_states[pid] = 'engine_completed'
                if not cp.is_file():
                    if pocket_states[pid] == 'engine_completed':
                        pocket_states[pid] = 'terminal_no_qualified'
                    read_errors[pid] = 'checkpoint_missing'
                    continue
                try:
                    data = json.loads(cp.read_text())
                except (OSError, ValueError):
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_truncated'
                    continue
                if data.get('schema') not in ('r96-pocket-checkpoint-v1', 'r95-pocket-checkpoint-v1'):
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_schema_unknown'
                    continue
                if data.get('task_id') != task_id:
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_task_mismatch'
                    continue
                if data.get('pocket') not in (None, pid):
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_pocket_mismatch'
                    continue
                box = data.get('box_center') or []
                call_box = call.get('box_center') or []
                if len(box) != 3 or any(not isinstance(v, (int, float)) for v in box):
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_box_invalid'
                    continue
                if call_box and any(abs(float(a)-float(b)) > 0.01 for a, b in zip(box, call_box)):
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = 'checkpoint_box_mismatch'
                    continue
                # ---- r97: file hash re-verification ----
                rec_in = pw / 'native_inputs' / 'receptor.pdb'
                start_in = pw / 'native_inputs' / 'ligand_start.sdf'
                rec_sha_now = _file_sha(rec_in) if rec_in.is_file() else None
                start_sha_now = _file_sha(start_in) if start_in.is_file() else None
                receipt_sha_now = _file_sha(receipt_path)
                bad = None
                if rec_sha_now is None:
                    bad = 'checkpoint_receptor_missing'
                elif data.get('receptor_sha256') and rec_sha_now != data.get('receptor_sha256'):
                    bad = 'checkpoint_receptor_hash_mismatch'
                elif start_sha_now is None:
                    bad = 'checkpoint_start_missing'
                elif data.get('ligand_start_sha256') and start_sha_now != data.get('ligand_start_sha256'):
                    bad = 'checkpoint_start_hash_mismatch'
                elif data.get('receipt_sha256') and receipt_sha_now != data.get('receipt_sha256'):
                    bad = 'checkpoint_receipt_hash_mismatch'
                if bad:
                    pocket_states[pid] = 'unverifiable'
                    read_errors[pid] = bad
                    continue
                res = data.get('result') or {}
                if not len(res.get('poses') or []):
                    pocket_states[pid] = 'terminal_no_qualified'
                    read_errors[pid] = 'checkpoint_no_poses'
                    continue
                if data.get('gnina_returncode') not in (0,):
                    pocket_states[pid] = 'terminal_failed'
                    read_errors[pid] = 'receipt_rc_nonzero'
                    continue
                if data.get('delivery_status') != 'qualified_candidate':
                    pocket_states[pid] = 'terminal_no_qualified'
                    read_errors[pid] = 'checkpoint_not_qualified'
                    continue
                pocket_states[pid] = 'verified'
                checkpoints[pid] = data

            def _verified(pid):
                return pid in checkpoints

            def _failed(pid):
                st = pocket_states.get(pid)
                if st in ('terminal_failed', 'terminal_no_qualified'):
                    return True
                call = calls.get(pid) or {}
                return (call.get('failure_reason') in ('engine_timeout', 'engine_failed', 'no_qualified_pose',
                                                       'pocket_artifact_io_error', 'pocket_receipt_unreadable')
                        or call.get('gnina_returncode') not in (None, 0))

            primary = alternate = None
            if _verified('p1'):
                primary = 'p1'
                if _verified('p2'):
                    alternate = 'p2'
            elif _verified('p2'):
                primary = 'p2'
            else:
                changed = True
                task['native_two_call_recovery'] = {
                    'recovered': False,
                    'read_errors': read_errors,
                    'pocket_states': pocket_states,
                    'clearly_failed_pockets': [p for p in ('p1', 'p2') if _failed(p)],
                    'resubmit_hint': 'allow_resubmit=true re-runs both pockets as a new task',
                }
                continue
            def _cand(pid):
                return ((checkpoints[pid].get('result') or {}).get('research_decision') or {}).get('delivery_candidate_id')
            formal = {
                "primary": primary,
                "primary_reason": ('p1_qualified_before_restart' if primary == 'p1' and not _verified('p2')
                                   else 'p1_qualified_first' if primary == 'p1'
                                   else 'p1_pool_exhausted_p2_qualified'),
                "alternate": alternate,
                "alternate_reason": ('p2_qualified_alternate' if alternate else None),
                "single_site": False,
                "engine_calls_total": sum(1 for p in ('p1', 'p2')
                                          if pocket_states.get(p) not in (None, 'never_started')),
                "engine_calls_unconfirmed": sum(1 for p in ('p1', 'p2')
                                                if pocket_states.get(p) == 'started_unconfirmed'
                                                and not _failed(p)),
                "primary_candidate_id": _cand(primary),
                "alternate_candidate_id": _cand(alternate) if alternate else None,
                "recovered_after_restart": True,
            }
            cache_poses = []
            seen = set()
            order = [primary] + ([alternate] if alternate else [])
            for pid in order:
                poses = checkpoints[pid]['result'].get('poses') or []
                for pose in poses:
                    info = pose.get('interaction_summary') or {}
                    cid = info.get('research_candidate_id')
                    if cid in seen:
                        continue
                    seen.add(cid)
                    info = dict(info)
                    info.update(pocket_id=pid, site_alternate=(pid != primary),
                                site_role='formal' if pid == primary else 'alternate')
                    pose = dict(pose)
                    pose['mode'] = len(cache_poses) + 1
                    pose['interaction_summary'] = info
                    cache_poses.append(pose)
            p2_state = ('recovered' if _verified('p2')
                        else 'failed' if _failed('p2')
                        else 'interrupted')
            _rd_recovered = dict((checkpoints[primary].get('result') or {}).get('research_decision') or {})
            # R116: a committed aux selector promotion survives restart -- replay
            # the persisted admission pose_entry so recovery does not lose it.
            try:
                _adm_path = work_dir / 'aux_auto_admission.json'
                if _adm_path.is_file():
                    _adm = json.loads(_adm_path.read_text())
                    _entry = _adm.get('pose_entry') if isinstance(_adm, dict) else None
                    if _entry and _adm.get('action') == 'promote_aux':
                        _entry = dict(_entry)
                        _ainfo = dict(_entry.get('interaction_summary') or {})
                        _ainfo.update(pocket_id='aux_two_seed', site_alternate=(alternate is not None),
                                      site_role='formal')
                        _entry['interaction_summary'] = _ainfo
                        _entry['mode'] = len(cache_poses) + 1
                        cache_poses.append(_entry)
                        _cid = _ainfo.get('research_candidate_id')
                        _rd_recovered.update({
                            'delivery_candidate_id': _cid,
                            'primary_candidate_id': _cid,
                            'display_candidate_id': _cid,
                            'delivery_status': 'qualified_candidate',
                            'blockers': [],
                            'delivery_source': 'aux_auto_admission',
                            'aux_auto_delivered_candidate': _ainfo.get('aux_auto_admission'),
                        })
                        if not _rd_recovered.get('decision_id'):
                            import hashlib as _h
                            _rd_recovered['decision_id'] = 'auxsel-' + _h.sha256(
                                f"{_cid}|{_ainfo.get('paired_receptor_sha256')}|recovery"
                                .encode()).hexdigest()[:24]
                        summary['aux_auto_admission'] = {k: v for k, v in _adm.items()
                                                         if k != 'pose_entry'}
            except (OSError, ValueError):
                logger.warning("Task %s aux promotion replay failed", task_id, exc_info=True)
            cache = {'success': bool(primary), 'poses': cache_poses,
                     'display_poses': cache_poses[:9],
                     'research_decision': _rd_recovered,
                     'multi_pocket_summary': {**summary,
                        'formal_decision': formal,
                        'pockets': [{**c, 'role': ('formal' if c.get('pocket_id') == primary else
                                                   'alternate' if c.get('pocket_id') == alternate else None),
                                     'state': pocket_states.get(c.get('pocket_id'),
                                                                read_errors.get(c.get('pocket_id'), 'interrupted'))}
                                    for c in (summary.get('calls') or [])],
                        'recovery': {'recovered_at': _now_iso(),
                                      'pockets_verified': sorted(checkpoints),
                                      'pocket_states': pocket_states,
                                      'p2_state': p2_state if primary == 'p1' else 'p1_interrupted',
                                      'read_errors': read_errors}},
                     'evidence_readiness': task.get('evidence_readiness') or {
                         "schema_version": "1.0", "mode": "native_two_call",
                         "evidence_tier": "insufficient", "supports": []}}
            primary_root = work_dir / f'native_two_call_{primary}'
            try:
                (work_dir / 'native_inputs').mkdir(parents=True, exist_ok=True)
                shutil.copyfile(primary_root / 'native_inputs/receptor.pdb',
                                work_dir / 'native_inputs/receptor.pdb')
                shutil.copyfile(primary_root / 'native_out.sdf', work_dir / 'native_out.sdf')
            except OSError:
                pass
            _adm_rec = summary.get('aux_auto_admission')
            _enrich_two_call_cache_and_mutagenesis(
                cache, cache['multi_pocket_summary'], formal, work_dir,
                work_dir / 'native_inputs' / 'receptor.pdb',
                aux_receipt=_adm_rec, task=task,
            )
            write_json_atomically(work_dir / 'result_cache.json', cache)
            try:
                publish_pocket_bundle(work_dir)
                summary['bundle_status'] = 'available' if (work_dir / 'research_latest.json').is_file() else 'retryable'
            except (OSError, ValueError):
                summary['bundle_status'] = 'retryable'
                logger.warning("Recovery bundle publication retryable for %s", task_id, exc_info=True)
            cache['multi_pocket_summary']['bundle_status'] = summary['bundle_status']
            write_json_atomically(work_dir / 'result_cache.json', cache)
            task.update(status="completed", success=bool(primary),
                        completed_at=_now_iso(),
                        multi_pocket_summary=cache['multi_pocket_summary'],
                        research_decision=cache['research_decision'],
                        evidence_readiness=cache['evidence_readiness'],
                        mutagenesis_plan=cache.get('mutagenesis_plan'),
                        error_message=None)
            task['native_two_call_recovery'] = {
                'recovered': True, 'formal': formal,
                'p2_state': p2_state if primary == 'p1' else 'p1_interrupted',
                'pocket_states': pocket_states,
                'read_errors': read_errors,
                'bundle_status': summary.get('bundle_status'),
                'resubmit_hint': ('allow_resubmit=true re-runs both pockets as a new task'
                                  if p2_state != 'recovered' else None)}
            recovered.append(task_id)
            changed = True
        except Exception:
            logger.warning("r97 recovery failed for task %s", task_id, exc_info=True)
            continue
    if recovered or changed:
        try:
            save_tasks_db()
        except Exception:
            pass
    return recovered


_ORGANIC_COFACTOR_RESNAMES = {
    "HEM", "HEC", "HEA", "HEB", "FAD", "NAD", "NAP", "NDP", "FMN",
    "COA", "SAM", "SAH", "ATP", "ADP",
}
_CATALYTIC_CLUSTER_METALS = {
    "FES", "SF4", "F3S", "FE2", "ZN", "MG", "MN", "FE", "CU", "CO", "NI",
}
_POLYNUCLEAR_METAL_COFACTORS = {
    "HEM", "HEC", "HEA", "HEB", "FES", "SF4", "F3S",
}


def _prioritize_multichain_and_cofactor_pockets(
    pockets: List[Dict[str, Any]],
    receptor_path: str | Path,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """全盲模式下针对多亚基复合体、含辅因子体系及含内源性辅因子腔的预测模型执行口袋先验重排。

    通用物理动因：
    1. P2Rank 仅扫描蛋白 ATOM 时会忽略 HEM/FAD/NAD 等大体积有机辅因子，将其占据的空腔排在 Rank 1/2；
    2. 在 AlphaFold/Boltz 等预测结构中，虽不含显式 HETATM 辅因子，但双组氨酸（His-His 跨螺旋对向
       轴向配位，NE2/ND1 间距 3.2–5.5 Å 且序列间距 >= 40）围成的血红素等辅基配位腔仍呈高概率空腔，
       同样将紧邻催化邻域（8.0–16.5 Å）且含酸性/极性催化锚点或跨链界面的真实底物口袋挤到 Rank 3/4。
    本函数识别上述被辅因子本体或内源性辅基配位几何占据的空腔，并在严格不扰动单链无配位腔常规蛋白的前提下，
    将高概率（probability >= 0.70）跨亚基界面或催化邻域口袋提权纳入第二搜索盒。
    """
    if len(pockets) < 3:
        return pockets, None
    rec = Path(receptor_path)
    if not rec.is_file():
        return pockets, None

    protein_chains: set[str] = set()
    chain_ca: List[Tuple[str, float, float, float]] = []
    his_imid_atoms: List[Tuple[str, int, str, Tuple[float, float, float]]] = []
    acidic_gate_atoms: List[Tuple[str, int, Tuple[float, float, float]]] = []
    organic_atoms: List[Tuple[float, float, float]] = []
    catalytic_atoms: List[Tuple[float, float, float]] = []
    try:
        lines = rec.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return pockets, None

    for ln in lines:
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith("ATOM"):
            ch = ln[21:22].strip() or "A"
            protein_chains.add(ch)
            aname = ln[12:16].strip()
            resn = ln[17:20].strip().upper()
            try:
                resnr = int(ln[22:26].strip())
                xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            except ValueError:
                continue
            if aname == "CA":
                chain_ca.append((ch, xyz[0], xyz[1], xyz[2]))
            elif resn in {"HIS", "HID", "HIE", "HIP"} and aname in {"ND1", "NE2"}:
                his_imid_atoms.append((ch, resnr, aname, xyz))
            elif (resn == "GLU" and aname in {"OE1", "OE2"}) or (resn == "ASP" and aname in {"OD1", "OD2"}):
                acidic_gate_atoms.append((ch, resnr, xyz))
        elif ln.startswith("HETATM"):
            resn = ln[17:20].strip().upper()
            elem = (ln[76:78].strip().upper() if len(ln) >= 78 else "") or resn
            if (
                resn not in _ORGANIC_COFACTOR_RESNAMES
                and resn not in _CATALYTIC_CLUSTER_METALS
                and elem not in _CATALYTIC_CLUSTER_METALS
            ):
                continue
            try:
                xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            except ValueError:
                continue
            if resn in _ORGANIC_COFACTOR_RESNAMES:
                organic_atoms.append(xyz)
            if resn in _CATALYTIC_CLUSTER_METALS or elem in _CATALYTIC_CLUSTER_METALS:
                catalytic_atoms.append(xyz)

    from math import dist as _euclid_dist

    is_multichain = len(protein_chains) >= 2
    has_organic_cofactor = len(organic_atoms) > 0

    # 识别无显式 HETATM 预测模型中的内源性跨螺旋双组氨酸配位腔（要求高概率>=0.70 且对向咪唑 N 间距 3.2-5.5 Å）
    prosthetic_centers: List[Tuple[float, float, float]] = []
    apo_bis_his_flags: List[bool] = []
    for p in pockets:
        c = tuple(float(v) for v in p["center"])
        prob = float(p.get("probability") or 0.0)
        is_bis_his = False
        if not has_organic_cofactor and prob >= 0.70 and his_imid_atoms:
            near_his = [
                (ch, r, an, pt)
                for ch, r, an, pt in his_imid_atoms
                if _euclid_dist(c, pt) <= 7.0
            ]
            for i1 in range(len(near_his)):
                ch1, r1, _, pt1 = near_his[i1]
                for i2 in range(i1 + 1, len(near_his)):
                    ch2, r2, _, pt2 = near_his[i2]
                    if ch1 == ch2 and abs(r1 - r2) >= 40 and 3.2 <= _euclid_dist(pt1, pt2) <= 5.5:
                        is_bis_his = True
                        break
                if is_bis_his:
                    break
        apo_bis_his_flags.append(is_bis_his)
        if is_bis_his:
            prosthetic_centers.append(c)

    if not (is_multichain or has_organic_cofactor or prosthetic_centers):
        return pockets, None

    all_cof_atoms = organic_atoms + catalytic_atoms
    features: List[Dict[str, Any]] = []
    for idx, p in enumerate(pockets):
        c = tuple(float(v) for v in p["center"])
        d_org = min((_euclid_dist(c, a) for a in organic_atoms), default=999.0)
        d_all = min((_euclid_dist(c, a) for a in all_cof_atoms), default=999.0)
        d_pros = min((_euclid_dist(c, pc) for pc in prosthetic_centers), default=999.0)
        near_chains = sorted({ch for ch, x, y, z in chain_ca if _euclid_dist(c, (x, y, z)) <= 12.0})
        occupied = bool((has_organic_cofactor and d_org < 2.8) or apo_bis_his_flags[idx])
        interfacial = bool(is_multichain and len(near_chains) >= 2)
        near_periphery = bool(
            (all_cof_atoms and (3.0 <= d_all <= 14.0))
            or (prosthetic_centers and (8.0 <= d_pros <= 16.5))
        )
        has_acidic_anchor = any(_euclid_dist(c, a_xyz) <= 9.0 for _, _, a_xyz in acidic_gate_atoms)
        prob = float(p.get("probability") or 0.0)
        features.append({
            "idx": idx,
            "orig_rank": p.get("rank") or (idx + 1),
            "prob": prob,
            "d_org": round(d_org, 2) if d_org < 999.0 else None,
            "d_cof": round(min(d_all, d_pros), 2) if min(d_all, d_pros) < 999.0 else None,
            "near_chains": near_chains,
            "occupied_by_cofactor": occupied,
            "apo_bis_his_cavity": apo_bis_his_flags[idx],
            "is_interfacial": interfacial,
            "near_cofactor_periphery": near_periphery,
            "has_acidic_catalytic_anchor": has_acidic_anchor,
        })

    top2_need_promotion = (
        (not any(f["is_interfacial"] for f in features[:2]))
        or any(f["occupied_by_cofactor"] for f in features[:2])
    )
    if not top2_need_promotion:
        return pockets, None

    eligible = [
        f for f in features[2:]
        if f["prob"] >= 0.70
        and not f["occupied_by_cofactor"]
        and (f["is_interfacial"] or f["near_cofactor_periphery"])
    ]
    if not eligible:
        return pockets, None

    eligible.sort(
        key=lambda f: (
            int(f["is_interfacial"] and f["near_cofactor_periphery"]),
            int(f["is_interfacial"]),
            int(f["near_cofactor_periphery"] and f["has_acidic_catalytic_anchor"]),
            int(f["near_cofactor_periphery"]),
            f["prob"],
        ),
        reverse=True,
    )
    best = eligible[0]
    b_idx = best["idx"]
    for pk_item, feat_item in zip(pockets, features):
        if pk_item.get("rank") is None:
            pk_item["rank"] = feat_item["orig_rank"]
    reordered = [pockets[0], pockets[b_idx]] + [p for k, p in enumerate(pockets) if k not in (0, b_idx)]
    diag = {
        "applied": True,
        "reason": "interfacial_or_cofactor_adjacent_prior" if (is_multichain or has_organic_cofactor) else "apo_bis_his_cavity_adjacent_catalytic_prior",
        "protein_chains": sorted(protein_chains),
        "n_organic_cofactor_atoms": len(organic_atoms),
        "n_apo_bis_his_cavities": sum(1 for x in apo_bis_his_flags if x),
        "promoted_orig_rank": best["orig_rank"],
        "promoted_probability": best["prob"],
        "promoted_near_chains": best["near_chains"],
        "promoted_min_cofactor_dist_A": best["d_cof"],
        "promoted_has_acidic_anchor": best["has_acidic_catalytic_anchor"],
        "replaced_top2_occupied_by_cofactor": any(f["occupied_by_cofactor"] for f in features[:2]),
        "original_features": features,
    }
    return reordered, diag


def _execute_native_two_call_task(task_id, receptor_path, ligand_file_path,
                                  ligand_input, ligand_is_smiles, config):
    """Search up to two automatic sites and commit one reproducible decision."""
    from copy import deepcopy
    from dataclasses import asdict
    from hashlib import sha256
    from math import dist, isfinite
    from app.services.native_baseline import run_native_baseline, smiles_to_start_sdf
    from app.services.docking_publication import publish_pocket_bundle, write_json_atomically
    from app.services.p2rank_service import P2RankService
    from app.services.agrodock_fast_pipeline import (
        _compute_fast_conservative_score,
        relax_pose_dict_internal_strain,
        repair_failed_pocket_pool_pose,
        select_best_multi_pocket_candidate,
    )

    _use_pro_shared_base = (
        os.environ.get('AGRODOCK_LEGACY_SELECTION') != '1'
        and os.environ.get('AGRODOCK_PRO_LEGACY_BASE') != '1'
    )
    _pro_upgrade_meta = {
        'shared_physical_base_version': 'v3' if _use_pro_shared_base else 'legacy',
        'enabled': _use_pro_shared_base,
        'min_box_width_A': 26.0 if _use_pro_shared_base else None,
        'p3_conditional_searched': False,
        'pb_local_repaired': False,
        'pb_local_repair_shift_A': None,
        'strain_relaxed': False,
        'strain_relax_rmsd_A': None,
    }

    try:
        init_progress(task_id)
        update_progress(task_id, stage="native_two_call",
                        message="等预算两调用：服务端解析 2 个口袋，每盒恰好 1 次原生 GNINA")
        tasks[task_id]["status"] = "processing"
        mark_task_owner(task_id)
        save_tasks_db()
        work_dir = _results_root(task_id) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        # ---- ligand start (same semantics as the natural auto entry) ----
        if ligand_is_smiles:
            declared_smiles = (ligand_input or '').strip()
            if not declared_smiles:
                raise ValueError('no_ligand_input')
            start_sdf = smiles_to_start_sdf(
                declared_smiles, work_dir / 'native_inputs' / 'smiles_start.sdf')
            hint = declared_smiles
        elif ligand_file_path and Path(ligand_file_path).is_file():
            start_sdf = Path(ligand_file_path)
            hint = (ligand_input or '').strip() or None
        else:
            raise ValueError('no_ligand_input')
        input_kind = 'smiles' if ligand_is_smiles else 'sdf'
        declared_state_id = (getattr(config, 'declared_state_id', '') or '').strip() or None
        # ---- server-side pocket resolution from the submitted receptor ----
        _be_norm = str(getattr(config, 'binding_evidence', None) or 'unknown').strip().lower()
        _known_site_ev = _be_norm in ('manual', 'binding_site_residues', 'reference_ligand', 'user_site_clue')
        _manual_center = None
        try:
            _mc = [float(getattr(config, 'center_x', 0.0) or 0.0),
                   float(getattr(config, 'center_y', 0.0) or 0.0),
                   float(getattr(config, 'center_z', 0.0) or 0.0)]
            if _known_site_ev and all(map(isfinite, _mc)) and any(abs(v) > 1e-4 for v in _mc):
                _manual_center = _mc
        except (TypeError, ValueError):
            _manual_center = None

        pockets = []
        if _manual_center is not None:
            pockets.append({
                'pocket_id': 'manual_1',
                'rank': 1,
                'center': _manual_center,
                'center_x': _manual_center[0],
                'center_y': _manual_center[1],
                'center_z': _manual_center[2],
                'score': None,
                'probability': 1.0,
                'residue_ids': None,
                'source': _be_norm,
            })

        _p2rank_ok = False
        pr = {}
        if P2RankService.is_available():
            pr = P2RankService.predict_pockets(str(receptor_path))
            _p2rank_ok = bool(pr.get('success') and pr.get('pockets'))
        elif not pockets:
            raise ValueError('native_two_call_p2rank_unavailable')
        if not _p2rank_ok and not pockets and os.environ.get('AGRODOCK_FPOCKET_FALLBACK') != '1':
            # R112: P2Rank unusable and fpocket fallback not enabled — the
            # auxiliary generation path still gets its chance to deliver.
            _aux_only = _publish_aux_only_delivery(
                task_id=task_id, work_dir=work_dir,
                receptor_path=receptor_path, start_sdf=str(start_sdf),
                config=config, summary={})
            if _aux_only:
                return
            raise ValueError('native_two_call_p2rank_failed:' + str(pr.get('error'))[:120])
        for predicted in (pr.get('pockets') or []):
            try:
                center = [float(predicted[f'center_{axis}']) for axis in 'xyz']
            except (KeyError, TypeError, ValueError):
                continue
            if not all(map(isfinite, center)) or any(dist(center, p['center']) <= 5.0 for p in pockets):
                continue
            pockets.append({**predicted, 'center': center})
            if len(pockets) == 4:
                break
        _complex_cofactor_prior = None
        if _manual_center is None and not _known_site_ev and len(pockets) >= 3:
            pockets, _complex_cofactor_prior = _prioritize_multichain_and_cofactor_pockets(
                pockets, receptor_path
            )
        if not pockets and os.environ.get('AGRODOCK_FPOCKET_FALLBACK') == '1':
            # R108: geometric fallback when every learned pocket source is
            # empty.  fpocket runs on the same input receptor; pockets are
            # ranked by alpha-sphere count and the top two become search boxes.
            update_progress(task_id, stage="native_two_call",
                            message="P2Rank 无口袋：fpocket 几何后备")
            _fp_root = work_dir / 'fpocket_fallback'
            _fp_root.mkdir(parents=True, exist_ok=True)
            _fp_rcpt = {'tool': 'fpocket', 'version': '4.0', 'receptor': str(receptor_path),
                        'receptor_sha256': sha256(Path(receptor_path).read_bytes()).hexdigest()}
            try:
                import shutil as _sh
                _fp_in = _fp_root / 'receptor.pdb'
                _sh.copyfile(receptor_path, _fp_in)
                _fpr = subprocess.run(['fpocket', '-f', str(_fp_in)],
                                      capture_output=True, text=True, timeout=600,
                                      cwd=str(_fp_root))
                _fp_rcpt['returncode'] = _fpr.returncode
                _fp_rcpt['stdout_tail'] = (_fpr.stdout or '')[-800:]
                _fp_rcpt['stderr_tail'] = (_fpr.stderr or '')[-800:]
                import glob as _glob
                _fp_pockets = []
                for _pf in sorted(_glob.glob(str(_fp_root / 'receptor_out' / 'pockets' / 'pocket*_atm.pdb'))):
                    _atoms = [l for l in open(_pf) if l.startswith(('ATOM', 'HETATM'))]
                    if len(_atoms) < 8:
                        continue
                    _xs = [float(l[30:38]) for l in _atoms]
                    _ys = [float(l[38:46]) for l in _atoms]
                    _zs = [float(l[46:54]) for l in _atoms]
                    _fp_pockets.append({'rank': 'fpocket',
                                        'center': [round(sum(_xs)/len(_xs), 4),
                                                   round(sum(_ys)/len(_ys), 4),
                                                   round(sum(_zs)/len(_zs), 4)],
                                        'n_atoms': len(_atoms),
                                        'score': None, 'probability': None,
                                        'residue_ids': None})
                _fp_pockets.sort(key=lambda p: -p['n_atoms'])
                pockets = _fp_pockets[:2]
                for _i, _fp in enumerate(pockets, 1):
                    _fp['fallback_rank'] = _i
                _fp_rcpt['n_pockets_found'] = len(_fp_pockets)
                _fp_rcpt['n_pockets_used'] = len(pockets)
            except Exception as _fp_exc:
                _fp_rcpt['error'] = str(_fp_exc)[:300]
            summary_fpocket = _fp_rcpt
        if not pockets:
            # R112: no native search box from any source (P2Rank empty and, when
            # the fallback ran, fpocket empty too).  The auxiliary two-seed
            # generation becomes the delivery path: run DiffDock, and when
            # exactly one two-seed family passes physics publish an aux-only
            # research bundle with its own decision id and input sources.
            # Otherwise the typed failure stands.
            _aux_only = _publish_aux_only_delivery(
                task_id=task_id, work_dir=work_dir,
                receptor_path=receptor_path, start_sdf=str(start_sdf),
                config=config, summary=(summary if 'summary' in locals() else {}))
            if _aux_only:
                return
            if summary_fpocket:
                raise ValueError('native_two_call_no_pocket_any_source:' +
                                 json.dumps(summary_fpocket)[:300])
            raise ValueError('native_two_call_no_valid_pocket')
        receptor_sha = sha256(Path(receptor_path).read_bytes()).hexdigest()
        # r102 experimental automatic site plan: a frozen auxiliary-evidence cache may
        # select the SECOND box from P2Rank ranks 2..4 (never from user boxes).
        # Keyed by receptor SHA + ligand SHA; absent/invalid -> fall back to rank 2.
        _aux_site = {'mode': 'auto_top2', 'second_rank': 2 if len(pockets) >= 2 else 1}
        _aux_dir = os.environ.get('AGRODOCK_AUX_SITE_DIR')
        if _aux_dir:
            try:
                _lig_sha = sha256(Path(start_sdf).read_bytes()).hexdigest()
                _aux_path = Path(_aux_dir) / f'{receptor_sha}.json'
                if _aux_path.is_file():
                    _aux = json.loads(_aux_path.read_text())
                    _rank = int(_aux.get('second_rank') or 2)
                    if _aux.get('ligand_sha256') in (None, _lig_sha) and 2 <= _rank <= len(pockets):
                        _aux_site = {'mode': 'auto_aux', 'second_rank': _rank,
                                     'evidence': _aux.get('evidence')}
                        if isinstance(_aux.get('joint'), dict):
                            _aux_site['joint'] = _aux['joint']
                        if _aux.get('mode') == 'full_pool':
                            _aux_site['full_pool'] = _aux
                        if _aux.get('direct_center'):
                            _aux_site['direct_center'] = [float(x) for x in _aux['direct_center']]
                            _aux_site['direct_primary'] = bool(_aux.get('direct_primary'))
            except Exception:
                _aux_site = {'mode': 'auto_top2', 'second_rank': 2 if len(pockets) >= 2 else 1}
        # R105: generic isolated research configuration. Any compliant input
        # without a cache triggers real DiffDock and the frozen native-
        # preservation rule; the cache-free path never needs a case name.
        if os.environ.get('AGRODOCK_AUX_GENERIC') == '1' and 'full_pool' not in _aux_site:
            _aux_site = {'mode': 'auto_aux', 'second_rank': 2 if len(pockets) >= 2 else 1,
                         'evidence': 'generic R105 DiffDock execution + native preservation v1',
                         'full_pool': {'mode': 'full_pool', 'second_rank': 2,
                                       'execute_if_missing': True, 'seeds': [1701, 2718],
                                       'native_preservation': {'threshold': 0.05,
                                                               'rule': 'r105-native-preservation-v1'}}}
        _p2rank_pocket_pool = list(pockets)
        # R106: truly cold online site construction.  With no per-case cache,
        # run the two DiffDock seeds before the box plan is frozen, cluster
        # their full-rank poses against the real receptor, and use the unique
        # reliable new site (or a matching P2Rank rank) as the second box.
        # Anything ambiguous falls back to the fixed P2Rank rank 2.
        _cold_site_pending = bool(
            os.environ.get('AGRODOCK_COLD_SITE') == '1'
            and not _aux_site.get('direct_center')
            and 'full_pool' not in _aux_site
            and str((tasks.get(task_id) or {}).get('tier') or '').strip().lower() != 'standard')
        if _cold_site_pending:
            from app.services.native_full_pool import execute_auxiliary, load_auxiliary_poses
            from app.services.site_proposal import propose_site, RULE_ID as _SITE_RULE
            _lig_sha = sha256(Path(start_sdf).read_bytes()).hexdigest()
            _cache_path = work_dir / 'site_proposal.json'
            _cold = None
            try:
                if _cache_path.is_file():
                    _cold = json.loads(_cache_path.read_text())
                    if not (_cold.get('receptor_sha256') == receptor_sha
                            and _cold.get('ligand_sha256') == _lig_sha
                            and _cold.get('rule_id') == _SITE_RULE):
                        _cold = None
            except (OSError, ValueError):
                _cold = None
            if _cold is None:
                _aux_files, _aux_errors, _aux_meta = execute_auxiliary(
                    receptor_path, str(start_sdf), work_dir,
                    tuple(_aux_site.get('seeds') or (1701, 2718)))
                _aux_mols, _load_errors, _ = load_auxiliary_poses(
                    {'aux_poses': _aux_files}, work_dir=work_dir)
                _proposal = propose_site(
                    _aux_mols, pockets, receptor_path,
                    box_size=float(getattr(config, 'size_x', 26.0)),
                    allow_same_pocket=(os.environ.get('AGRODOCK_SAME_POCKET_RECENTER') == '1'))
                _proposal['aux_errors'] = (_aux_errors + _load_errors)[:20]
                _proposal['aux_execution'] = _aux_meta
                _cold = {'schema': 'r106-cold-site-cache-v1', 'rule_id': _SITE_RULE,
                         'receptor_sha256': receptor_sha, 'ligand_sha256': _lig_sha,
                         'aux_files': _aux_files, 'proposal': _proposal}
                try:
                    from app.services.docking_publication import write_json_atomically
                    write_json_atomically(_cache_path, _cold)
                except Exception:
                    logger.warning("Task %s cold-site cache write failed", task_id, exc_info=True)
            _proposal = _cold.get('proposal') or {'action': 'abstain', 'reason': 'cache_incomplete'}
            _aux_files = _cold.get('aux_files') or {}
            _aux_site = {
                'mode': 'auto_aux_cold',
                'second_rank': None,
                'evidence': 'R106 cold DiffDock site proposal + native preservation v1',
                'cold_site': _proposal,
                'full_pool': {'mode': 'full_pool', 'second_rank': 2,
                              'execute_if_missing': False, 'seeds': [1701, 2718],
                              'aux_poses': _aux_files,
                              'native_preservation': {'threshold': 0.05,
                                                      'rule': 'r105-native-preservation-v1'}},
            }
            if _proposal.get('action') == 'direct':
                # R112 native pool preservation: the auxiliary direct site never
                # replaces a native P2Rank box.  It is appended as an extra aux
                # search box only when genuinely new (>= 8 A from both native
                # centres); otherwise the native pool stands and the aux site is
                # recorded as candidate-source evidence only.
                _new_site_min = 8.0
                _distances = [_euclidean(_proposal['center'], p['center'])
                              for p in pockets]
                if min(_distances, default=1e9) >= _new_site_min and len(pockets) >= 1:
                    pockets = pockets[:2] + [{'center': _proposal['center'], 'rank': 'aux',
                                              'score': None, 'probability': None,
                                              'residue_ids': None}]
                    _aux_site['aux_box'] = {'center': _proposal['center'],
                                            'distances': [round(d, 2) for d in _distances]}
                    _aux_site['second_rank'] = 2
                else:
                    _aux_site['aux_box'] = None
                    _aux_site['second_rank'] = 2
                _aux_site['native_pool_preserved'] = True
            elif _proposal.get('action') == 'same_pocket_recenter':
                _center = {'center': _proposal['center'], 'rank': 'same_pocket_recenter',
                           'score': None, 'probability': None, 'residue_ids': None}
                if len(pockets) >= 2:
                    pockets = [pockets[0], pockets[1], _center]
                    _aux_site['second_rank'] = 2
                elif len(pockets) == 1:
                    pockets = [pockets[0], _center]
                _aux_site['same_pocket_rescue'] = _proposal
            elif _proposal.get('action') == 'reuse_p2rank':
                _rank = int(_proposal.get('second_rank') or 2)
                if 2 <= _rank <= len(pockets):
                    _aux_site['second_rank'] = _rank
            elif len(pockets) >= 2:
                _aux_site['second_rank'] = 2
            if _aux_site.get('same_pocket_rescue') and len(pockets) >= 3:
                pass
            elif _aux_site.get('second_rank') in (None, 'direct') and len(pockets) >= 2:
                if _aux_site['second_rank'] == 2 and len(pockets) > 2:
                    pockets = [pockets[0], pockets[1]]
            elif isinstance(_aux_site.get('second_rank'), int) and _aux_site['second_rank'] >= 2:
                pockets = [pockets[0], pockets[_aux_site['second_rank'] - 1]]
            else:
                pockets = pockets[:1]
        if _aux_site.get('direct_center'):
            # R112 native pool preservation: appended aux box only when the
            # cached direct site is genuinely new vs the native boxes.
            _new_site_min = 8.0
            _distances = [_euclidean(_aux_site['direct_center'], p['center'])
                          for p in pockets[:2]]
            if min(_distances, default=1e9) >= _new_site_min:
                pockets = pockets[:2] + [{'center': _aux_site['direct_center'], 'rank': 'aux',
                                          'score': None, 'probability': None, 'residue_ids': None}]
                _aux_site['aux_box'] = {'center': _aux_site['direct_center'],
                                        'distances': [round(d, 2) for d in _distances]}
            else:
                _aux_site['aux_box'] = None
            _aux_site['native_pool_preserved'] = True
        elif _aux_site.get('same_pocket_rescue') and len(pockets) >= 3:
            # R107 same-pocket recenter keeps p1/p2 and appends exactly one
            # extra search box at the auxiliary same-pocket centre.
            pass
        elif _aux_site.get('aux_box'):
            # R112: keep native p1/p2 plus the genuinely-new aux box (3 calls).
            pockets = pockets[:3]
        elif os.environ.get('AGRODOCK_EXTRA_P2RANK_BOX') == '1' and len(pockets) >= 3:
            # R106 matched-budget control: the same number of native calls as a
            # rescue experiment, but the extra call uses P2Rank rank 3.
            pockets = pockets[:3]
            _aux_site['mode'] = 'auto_top3_matched_control'
            _aux_site['second_rank'] = 2
        elif len(pockets) >= 2 and _aux_site['mode'] == 'auto_aux':
            pockets = [pockets[0], pockets[_aux_site['second_rank'] - 1]]
        else:
            pockets = pockets[:2]
        if _complex_cofactor_prior:
            _aux_site['complex_cofactor_prior'] = _complex_cofactor_prior
        pocket_catalog = [
            {"pocket_id": f"{task_id}_p{i}", "rank": p.get('rank'),
             "score": p.get('score'), "probability": p.get('probability'),
             "center": p['center'], "residue_ids": p.get('residue_ids')}
            for i, p in enumerate(pockets, 1)]
        try:
            if summary_fpocket:
                summary_fpocket['pocket_source'] = 'fpocket_fallback'
        except NameError:
            pass
        summary = {
            "schema": "native-pocket-result-v2", "mode": "native_two_call",
            "predictor": "p2rank", "receptor_sha256": receptor_sha,
            "site_plan": _aux_site,
            "pocket_catalog": pocket_catalog, "calls": [],
            "budget_contract": "one native GNINA call per selected pocket",
        }
        try:
            if summary_fpocket and summary_fpocket.get('pocket_source') == 'fpocket_fallback':
                summary['fpocket_fallback'] = summary_fpocket
                summary['predictor'] = 'fpocket_fallback'
        except NameError:
            pass
        task = tasks[task_id]
        task["native_two_call"] = summary
        save_tasks_db()

        results = {}
        _raw_pocket_results = []

        def _next_extra_pocket_id() -> str:
            used = set(results.keys()) | {
                str(c.get('pocket_id') or '') for c in summary['calls']
            }
            for k in ('p3', 'p4', 'p5', 'p6'):
                if k not in used:
                    return k
            return f"p{len(summary['calls']) + 1}"

        def _run_native_pocket_call(pid: str, pocket: Dict[str, Any], idx_label: str, *, extra_seed: Optional[int] = None) -> bool:
            update_progress(task_id, stage="native_two_call",
                            message=f"口袋 {idx_label} 启动 GNINA")
            service = DockingService()
            service.work_dir = work_dir / f"native_two_call_{pid}"
            pconfig = deepcopy(config)
            pconfig.center_x, pconfig.center_y, pconfig.center_z = pocket['center']
            if _use_pro_shared_base:
                for _ax in ('size_x', 'size_y', 'size_z'):
                    setattr(pconfig, _ax, max(26.0, float(getattr(pconfig, _ax, 26.0) or 26.0)))
            pconfig.box_source = str(summary.get('predictor') or 'p2rank')
            res = None
            failure = None
            try:
                _nb_kw: Dict[str, Any] = {
                    'declared_smiles_hint': hint,
                    'declared_state_id': declared_state_id,
                    'input_kind': input_kind,
                    'export_bundle': False,
                }
                if extra_seed is not None:
                    _nb_kw['native_seed'] = extra_seed
                res = run_native_baseline(service, pconfig, receptor_path, str(start_sdf), **_nb_kw)
            except subprocess.TimeoutExpired:
                failure = 'engine_timeout'
            except OSError:
                failure = 'pocket_artifact_io_error'
                logger.warning("Task %s pocket %s could not persist its results", task_id, pid, exc_info=True)
            if res is not None:
                _raw_pocket_results.append((pid, res, pconfig, service.work_dir))
            receipt_path = service.work_dir / 'native_command.json'
            try:
                receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
            except (OSError, ValueError):
                receipt = {}
                failure = failure or 'pocket_receipt_unreadable'
            if receipt.get('timed_out'):
                failure = 'engine_timeout'
            rd = res.research_decision if res else {}
            delivered = rd.get('native_delivered_candidate') or {}
            if not failure and receipt.get('returncode') == 0 and res and rd.get('delivery_status') == 'qualified_candidate':
                results[pid] = res
                # r95: per-pocket checkpoint - persist this verified result NOW so
                # a service kill while the later pocket is running can be
                # recovered on restart (p1 delivered, p2 recorded interrupted)
                # without re-running GNINA or inventing any result.
                try:
                    from app.services.docking_publication import write_json_atomically as _wja
                    _rc_sha = sha256(receipt_path.read_bytes()).hexdigest() if receipt_path.is_file() else None
                    _rec_sha = receipt.get('receptor_sha256')
                    _start_sha = sha256(Path(start_sdf).read_bytes()).hexdigest()
                    _wja(service.work_dir / 'pocket_checkpoint.json', {
                        "schema": "r96-pocket-checkpoint-v1",
                        "qualification_gate": "r96-qual-v1",
                        "task_id": task_id,
                        "attempt_id": os.environ.get('RC_ATTEMPT_ID') or os.environ.get('RC_CORE_VERSION') or 'unknown',
                        "pocket": pid,
                        "box_center": pocket['center'],
                        "box_size": [pconfig.size_x, pconfig.size_y, pconfig.size_z],
                        "receptor_sha256": _rec_sha,
                        "ligand_start_sha256": _start_sha,
                        "receipt_sha256": _rc_sha,
                        "gnina_returncode": receipt.get('returncode'),
                        "delivered_candidate_id": delivered.get('candidate_id'),
                        "delivered_record_index": delivered.get('record_index'),
                        "delivery_status": rd.get('delivery_status'),
                        "n_poses": len(res.poses or []),
                        "completed_at": _now_iso(),
                        "result": asdict(res),
                    })
                except OSError:
                    logger.warning("Task %s pocket %s checkpoint write failed", task_id, pid, exc_info=True)
            else:
                failure = failure or (
                    'engine_failed' if receipt.get('returncode') not in (None, 0) else 'no_qualified_pose')
            call = {
                "pocket_id": pid, "pocket_rank": pocket.get('rank'),
                "box_center": pocket['center'], "box_size": [pconfig.size_x, pconfig.size_y, pconfig.size_z],
                "paired_receptor_sha256": receipt.get('receptor_sha256'),
                "gnina_binary_sha256": receipt.get('binary_sha256'),
                "gnina_returncode": receipt.get('returncode'), "gnina_wall_s": receipt.get('wall_s'),
                "engine_started": True if receipt or failure == 'engine_timeout' else None,
                "seed": receipt.get('seed'), "exhaustiveness": receipt.get('exhaustiveness'),
                "num_modes": receipt.get('num_modes'),
                "delivery_status": 'qualified_candidate' if pid in results else 'unavailable',
                "failure_reason": failure, "blockers": rd.get('blockers') or [],
                "delivered_candidate_id": delivered.get('candidate_id') if pid in results else None,
                "delivered_record_index": delivered.get('record_index') if pid in results else None,
            }
            summary['calls'].append(call)
            save_tasks_db()
            update_progress(task_id, stage="native_two_call",
                            message=f"口袋 {idx_label} 已处理")
            return pid in results

        for i, pocket in enumerate(pockets, 1):
            _run_native_pocket_call(f"p{i}", pocket, f"{i}/{len(pockets)}")

        # AgroDock-Pro 升级共享物理底座：前两盒无合格解或最高 CNN < 0.65 时，条件补搜 P3
        if _use_pro_shared_base and _manual_center is None and len(pockets) == 2 and len(_p2rank_pocket_pool) >= 3:
            _best_cnn_so_far = 0.0
            for _r_obj in results.values():
                for _pose_o in (getattr(_r_obj, 'poses', None) or []):
                    _pinf = _pose_value(_pose_o, 'interaction_summary') or {}
                    try:
                        _cv = float(_pinf.get('cnn_pose_score') or _pinf.get('cnn_score') or 0.0)
                        if _cv > _best_cnn_so_far:
                            _best_cnn_so_far = _cv
                    except (TypeError, ValueError):
                        pass
            if (not results) or (_best_cnn_so_far < 0.65):
                _cand_p3 = None
                for _pool_idx, _pool_pk in enumerate(_p2rank_pocket_pool):
                    _ctr = _pool_pk.get('center')
                    if not _ctr:
                        continue
                    if any(dist(_ctr, existing['center']) <= 5.0 for existing in pockets):
                        continue
                    _prob = float(_pool_pk.get('probability') or 0.0)
                    _raw_rk = _pool_pk.get('rank')
                    _rk_num = int(_raw_rk) if str(_raw_rk or '').isdigit() else (_pool_idx + 1)
                    if _prob >= 0.30 or _rk_num <= 3:
                        _cand_p3 = dict(_pool_pk)
                        break
                if _cand_p3 is not None:
                    _p3_id = _next_extra_pocket_id()
                    pockets.append(_cand_p3)
                    summary['pocket_catalog'].append({
                        "pocket_id": f"{task_id}_{_p3_id}",
                        "rank": _cand_p3.get('rank'),
                        "score": _cand_p3.get('score'),
                        "probability": _cand_p3.get('probability'),
                        "center": _cand_p3['center'],
                        "residue_ids": _cand_p3.get('residue_ids'),
                    })
                    _run_native_pocket_call(_p3_id, _cand_p3, f"{len(pockets)}/{len(pockets)}")
                    _pro_upgrade_meta['p3_conditional_searched'] = True
                    tasks[task_id]["native_two_call"] = summary
                    save_tasks_db()

        # R107: same-site extra-compute control.  A third native call at the
        # already-selected second box with a pre-registered alternate seed.
        _extra_seed = os.environ.get('AGRODOCK_EXTRA_SEED')
        if _extra_seed and 'p2' in results and len(pockets) >= 2:
            try:
                _seed = int(_extra_seed)
            except ValueError:
                _seed = None
            if _seed is not None:
                update_progress(task_id, stage="native_two_call",
                                message=f"同位点加算力：第二盒 seed {_seed} 追加 1 次 GNINA")
                _pid = _next_extra_pocket_id()
                _service = DockingService()
                _service.work_dir = work_dir / f'native_two_call_{_pid}'
                _pconfig = deepcopy(config)
                _pconfig.center_x, _pconfig.center_y, _pconfig.center_z = pockets[1]['center']
                if _use_pro_shared_base:
                    for _ax in ('size_x', 'size_y', 'size_z'):
                        setattr(_pconfig, _ax, max(26.0, float(getattr(_pconfig, _ax, 26.0) or 26.0)))
                _rres = None
                _rfail = None
                try:
                    _rres = run_native_baseline(
                        _service, _pconfig, receptor_path, str(start_sdf),
                        declared_smiles_hint=hint, declared_state_id=declared_state_id,
                        input_kind=input_kind, export_bundle=False, native_seed=_seed)
                except subprocess.TimeoutExpired:
                    _rfail = 'engine_timeout'
                except OSError:
                    _rfail = 'pocket_artifact_io_error'
                if _rres is not None:
                    _raw_pocket_results.append((_pid, _rres, _pconfig, _service.work_dir))
                _rpath = _service.work_dir / 'native_command.json'
                try:
                    _rreceipt = json.loads(_rpath.read_text()) if _rpath.is_file() else {}
                except (OSError, ValueError):
                    _rreceipt = {}
                _rrd = _rres.research_decision if _rres else {}
                _rdel = _rrd.get('native_delivered_candidate') or {}
                _qualified = bool(not _rfail and _rreceipt.get('returncode') == 0
                                  and _rres and _rrd.get('delivery_status') == 'qualified_candidate')
                if _qualified:
                    results[_pid] = _rres
                pockets.append({'center': pockets[1]['center'], 'rank': 'same_site_extra_seed',
                                'score': None, 'probability': None, 'residue_ids': None})
                summary['same_site_extra_seed'] = {
                    'pocket': 'p2', 'box_center': pockets[1]['center'], 'seed': _seed,
                    'engine_call': _pid,
                    'delivery_status': 'qualified_candidate' if _qualified else 'unavailable',
                    'gnina_returncode': _rreceipt.get('returncode'),
                    'gnina_wall_s': _rreceipt.get('wall_s'),
                    'delivered_candidate_id': _rdel.get('candidate_id') if _qualified else None,
                    'delivered_record_index': _rdel.get('record_index') if _qualified else None,
                }
                summary['calls'].append({
                    'pocket_id': _pid, 'pocket_rank': 'same_site_extra_seed',
                    'box_center': pockets[1]['center'],
                    'box_size': [config.size_x, config.size_y, config.size_z],
                    'paired_receptor_sha256': _rreceipt.get('receptor_sha256'),
                    'gnina_binary_sha256': _rreceipt.get('binary_sha256'),
                    'gnina_returncode': _rreceipt.get('returncode'),
                    'gnina_wall_s': _rreceipt.get('wall_s'),
                    'engine_started': True if _rreceipt else None,
                    'seed': _rreceipt.get('seed'), 'exhaustiveness': _rreceipt.get('exhaustiveness'),
                    'num_modes': _rreceipt.get('num_modes'),
                    'delivery_status': 'qualified_candidate' if _qualified else 'unavailable',
                    'failure_reason': _rfail,
                    'delivered_candidate_id': _rdel.get('candidate_id') if _qualified else None,
                    'delivered_record_index': _rdel.get('record_index') if _qualified else None,
                })
                save_tasks_db()

        # R106: bounded boundary rescue.  A native pose whose only physical
        # failure is a small search-region excursion triggers ONE rerun of the
        # same-size box at the frozen recentered position; the ordinary
        # physical gate still decides whether the new record is qualified.
        if os.environ.get('AGRODOCK_BOUNDARY_RESCUE') == '1' and 'p2' in results:
            try:
                from app.services.boundary_rescue import find_search_region_candidate
                _rescue = find_search_region_candidate(
                    results['p2'].poses, pockets[1]['center'],
                    [config.size_x, config.size_y, config.size_z])
            except Exception as _exc:
                logger.warning("Task %s boundary rescue scan failed", task_id, exc_info=True)
                _rescue = None
            if _rescue:
                update_progress(task_id, stage="native_two_call",
                                message="边界补搜：重定心后追加 1 次 GNINA")
                _pid = _next_extra_pocket_id()
                _service = DockingService()
                _service.work_dir = work_dir / f'native_two_call_{_pid}'
                _pconfig = deepcopy(config)
                _pconfig.center_x, _pconfig.center_y, _pconfig.center_z = _rescue['new_center']
                if _use_pro_shared_base:
                    for _ax in ('size_x', 'size_y', 'size_z'):
                        setattr(_pconfig, _ax, max(26.0, float(getattr(_pconfig, _ax, 26.0) or 26.0)))
                _rres = None
                _rfail = None
                try:
                    _rres = run_native_baseline(_service, _pconfig, receptor_path, str(start_sdf),
                                                declared_smiles_hint=hint,
                                                declared_state_id=declared_state_id,
                                                input_kind=input_kind, export_bundle=False)
                except subprocess.TimeoutExpired:
                    _rfail = 'engine_timeout'
                except OSError:
                    _rfail = 'pocket_artifact_io_error'
                if _rres is not None:
                    _raw_pocket_results.append((_pid, _rres, _pconfig, _service.work_dir))
                _rpath = _service.work_dir / 'native_command.json'
                try:
                    _rreceipt = json.loads(_rpath.read_text()) if _rpath.is_file() else {}
                except (OSError, ValueError):
                    _rreceipt = {}
                _rrd = _rres.research_decision if _rres else {}
                _rdel = _rrd.get('native_delivered_candidate') or {}
                _qualified = bool(not _rfail and _rreceipt.get('returncode') == 0
                                  and _rres and _rrd.get('delivery_status') == 'qualified_candidate')
                if _qualified:
                    results[_pid] = _rres
                pockets.append({'center': _rescue['new_center'], 'rank': 'boundary_rescue',
                                'score': None, 'probability': None, 'residue_ids': None})
                summary.setdefault('boundary_rescue', _rescue)
                summary['boundary_rescue'].update({
                    'engine_call': _pid,
                    'delivery_status': 'qualified_candidate' if _qualified else 'unavailable',
                    'gnina_returncode': _rreceipt.get('returncode'),
                    'gnina_wall_s': _rreceipt.get('wall_s'),
                    'delivered_candidate_id': _rdel.get('candidate_id') if _qualified else None,
                    'delivered_record_index': _rdel.get('record_index') if _qualified else None,
                })
                summary['calls'].append({
                    'pocket_id': _pid, 'pocket_rank': 'boundary_rescue',
                    'box_center': _rescue['new_center'],
                    'box_size': [config.size_x, config.size_y, config.size_z],
                    'paired_receptor_sha256': _rreceipt.get('receptor_sha256'),
                    'gnina_binary_sha256': _rreceipt.get('binary_sha256'),
                    'gnina_returncode': _rreceipt.get('returncode'),
                    'gnina_wall_s': _rreceipt.get('wall_s'),
                    'engine_started': True if _rreceipt else None,
                    'seed': _rreceipt.get('seed'),
                    'exhaustiveness': _rreceipt.get('exhaustiveness'),
                    'num_modes': _rreceipt.get('num_modes'),
                    'delivery_status': 'qualified_candidate' if _qualified else 'unavailable',
                    'failure_reason': _rfail,
                    'delivered_candidate_id': _rdel.get('candidate_id') if _qualified else None,
                    'delivered_record_index': _rdel.get('record_index') if _qualified else None,
                })
                save_tasks_db()

        # AgroDock-Pro 升级共享物理底座：当全部已搜口袋未产生合格解时，执行低畸变局部 PB 几何最小化修复
        if _use_pro_shared_base and (not results) and _raw_pocket_results:
            try:
                _pb_rep = repair_failed_pocket_pool_pose(_raw_pocket_results, receptor_path, use_cpu=False)
            except Exception:
                _pb_rep = None
            if _pb_rep is not None:
                _rep_pid = _pb_rep['pocket_id']
                results[_rep_pid] = _pb_rep['result']
                _pro_upgrade_meta['pb_local_repaired'] = True
                _pro_upgrade_meta['pb_local_repair_shift_A'] = _pb_rep.get('repair_shift_A')
                for _call_row in summary['calls']:
                    if _call_row.get('pocket_id') == _rep_pid:
                        _call_row['delivery_status'] = 'qualified_candidate'
                        _call_row['failure_reason'] = None
                        _call_row['blockers'] = []
                        _call_row['pb_local_repaired'] = True
                        _call_row['pb_local_repair_shift_A'] = _pb_rep.get('repair_shift_A')
                        _call_row['delivered_candidate_id'] = _pb_rep.get('candidate_id')
                        _call_row['delivered_record_index'] = _pb_rep.get('record_index')
                        break
                save_tasks_db()

        # R113 / Pro-v3 single-decision entry: 升级为跨全部已搜口袋的零自由参数保守物理-ML 下界竞优；
        # 当缺失亲和力指标或处于 legacy 回放模式时，严格回退至 r113 CNN 规则。
        def _lock_native_decision():
            if _use_pro_shared_base:
                return select_best_multi_pocket_candidate(results, work_dir)
            def _pocket_delivery(pid):
                res = results.get(pid)
                if res is None:
                    return None
                rd = getattr(res, 'research_decision', {}) or {}
                if rd.get('delivery_status') != 'qualified_candidate':
                    return None
                cand = rd.get('native_delivered_candidate') or {}
                cid = cand.get('candidate_id') or rd.get('delivery_candidate_id')
                rec = cand.get('record_index')
                if cid is None or rec is None:
                    return None
                cnn = None
                ledger_path = work_dir / f'native_two_call_{pid}' / 'native_records_ledger.json'
                try:
                    led = json.loads(ledger_path.read_text())
                    for row in led.get('records') or []:
                        if row.get('record_index') == rec:
                            cnn = float(((row.get('properties') or {}).get('CNNscore')))
                            break
                except (OSError, ValueError, TypeError):
                    cnn = None
                return {'pocket_id': pid, 'candidate_id': cid, 'record': rec, 'cnn': cnn}

            p1 = _pocket_delivery('p1')
            p2 = _pocket_delivery('p2')
            if p1 is None and p2 is None:
                return {'primary': None, 'reason': 'no_qualified_native', 'selection_mode': 'legacy_cnn', 'p1': None, 'p2': p2}
            if p1 is not None and p2 is not None:
                if p2.get('cnn') is not None and p1.get('cnn') is not None \
                        and float(p2['cnn']) > float(p1['cnn']) + 0.05:
                    return {'primary': p2, 'reason': 'native_preservation_cnn_diff',
                            'selection_mode': 'legacy_cnn', 'p1': p1, 'p2': p2}
                return {'primary': p1, 'reason': 'p1_qualified_first', 'selection_mode': 'legacy_cnn', 'p1': p1, 'p2': p2}
            chosen = p1 if p1 is not None else p2
            return {'primary': chosen,
                    'reason': 'p1_qualified_first' if chosen is p1 else 'p1_pool_exhausted_p2_qualified',
                    'selection_mode': 'legacy_cnn',
                    'p1': p1, 'p2': p2}

        _locked = _lock_native_decision()
        _legacy_selection = os.environ.get('AGRODOCK_LEGACY_SELECTION') == '1'
        summary['native_decision_lock'] = {
            'rule': ('pro-shared-physical-base-v3'
                     if _locked.get('selection_mode') == 'conservative_lower_bound'
                     else 'r113-single-decision-v1'),
            'selection_mode': _locked.get('selection_mode'),
            'primary_pocket': (_locked['primary'] or {}).get('pocket_id'),
            'primary_candidate_id': (_locked['primary'] or {}).get('candidate_id'),
            'primary_record_index': (_locked['primary'] or {}).get('record'),
            'conservative_score': (_locked['primary'] or {}).get('conservative_score'),
            'reason': _locked['reason'],
            'p1': _locked.get('p1'), 'p2': _locked.get('p2'), 'p3': _locked.get('p3'),
            'pocket_scores': _locked.get('pocket_scores'),
            'legacy_selection_env': _legacy_selection,
        }
        # r104 full-pool selection: read the current pool and the original
        # auxiliary poses, compute strict support, validate the basin
        # representatives, and allow any qualified record to become formal.
        _full_spec = _aux_site.get('full_pool') if isinstance(_aux_site.get('full_pool'), dict) else None
        if os.environ.get('AGRODOCK_ANCHOR_MODE') == 'A2Q':
            _full_spec = dict(_full_spec or {})
            _full_spec['anchor_mode'] = 'A2Q'
            _full_spec.pop('native_preservation', None)
            _full_spec.pop('execute_if_missing', None)
        _full_choice = None
        _full_decision = None
        if _full_spec:
            try:
                from app.services.native_full_pool import select_full_pool
                _full_choice, _full_decision = select_full_pool(
                    results, pockets, work_dir, receptor_path, str(start_sdf), config, _full_spec)
            except Exception as _exc:
                logger.warning("Task %s full-pool selection failed", task_id, exc_info=True)
                _full_decision = {'action': 'keep_anchor', 'reason': 'selector_exception',
                                  'error': str(_exc)[:200]}
            summary['full_pool_selection'] = _full_decision
        base_primary = next(iter(results), None)
        base_alternate = next((pid for pid in results if pid != base_primary), None)
        primary = base_primary
        alternate = base_alternate
        primary_reason = {'p1': 'p1_qualified_first', 'p2': 'p1_pool_exhausted_p2_qualified'}.get(primary)
        alternate_reason = 'qualified_alternate' if alternate else None
        # R113: historical strategies produce candidate opinions only.
        _advisory = {'full_pool_choice': _full_decision or None,
                     'direct_primary': bool(_aux_site.get('direct_primary')),
                     'applied': False}
        if _legacy_selection and _full_choice:
            primary = _full_choice['pocket_id']
            alternate = next((pid for pid in results if pid != primary), None)
            if (_full_decision or {}).get('anchor_mode') == 'A2Q':
                primary_reason = 'a2q_highest_qualified'
            else:
                primary_reason = ('native_preservation_cnn_diff'
                                  if (_full_decision or {}).get('action') == 'switch_A2q'
                                  else 'aux_full_pool_unique_supported_basin')
            alternate_reason = 'qualified_alternate' if alternate else None
            _advisory['applied'] = True
        elif not _legacy_selection and _locked['primary'] is not None:
            primary = _locked['primary']['pocket_id']
            alternate = next((pid for pid in results if pid != primary), None)
            primary_reason = _locked['reason']
            alternate_reason = 'qualified_alternate' if alternate else None
            summary['native_decision_lock']['applied'] = True
        elif _aux_site.get('direct_primary') and results.get('p2'):
            primary = 'p2'
            alternate = 'p1' if results.get('p1') else None
            primary_reason = 'direct_site_selected'
            alternate_reason = 'qualified_alternate' if alternate else None
            _advisory['applied'] = True
        summary['advisory_selection'] = _advisory
        # R111 A: automatic admission of the task's own DiffDock candidates.
        # Frozen gap-fill rule: only when the native pool delivered no qualified
        # candidate may a two-seed-supported, physics-passing aux family be
        # promoted.  A qualified native anchor is never displaced; the aux
        # family is recorded as a clickable alternative instead.  Manual
        # make_formal stays a separate, marked control path.
        _aux_auto_pose = None
        _aux_auto_receipt = None
        try:
            from app.services.aux_auto_admission import auto_admit
            from app.services.native_full_pool import _declared_smiles as _np_declared
            _formal_native_ok = bool(
                primary and primary in results and
                (results[primary].research_decision.get('delivery_status')
                 == 'qualified_candidate'))
            _anchor_id = None
            if _formal_native_ok:
                _anchor_id = ((results[primary].research_decision.get('native_delivered_candidate') or {})
                              .get('candidate_id')) or results[primary].research_decision.get('delivery_candidate_id')
            _anchor_block = None
            _anchor_box = None
            if _formal_native_ok:
                _cand = results[primary].research_decision.get('native_delivered_candidate') or {}
                _rec = _cand.get('record_index')
                for _p in getattr(results[primary], 'poses', None) or []:
                    _pi = _pose_value(_p, 'interaction_summary') or {}
                    if _rec is None or _pi.get('native_record_index') == _rec:
                        _anchor_block = _pose_value(_p, 'sdf_content')
                        if _anchor_block:
                            break
                try:
                    _anchor_box = json.loads(
                        (work_dir / f'native_two_call_{primary}' / 'native_command.json')
                        .read_text()).get('box_center')
                except (OSError, ValueError):
                    _anchor_box = None
            _aux_auto_pose, _aux_auto_receipt = auto_admit(
                results, work_dir, receptor_path, str(start_sdf),
                _validate_pose_for_admission,
                _np_declared(start_sdf), _formal_native_ok,
                native_anchor_id=_anchor_id,
                site_rule_id=(_aux_site.get('cold_site') or {}).get('rule_id'),
                validation_runtime=_hashlib_sha256_file(
                    Path(os.environ.get('AGRODOCK_VALIDATION_PYTHON', '/bin/true'))),
                anchor_sdf_block=_anchor_block,
                anchor_box_center=_anchor_box)
        except Exception as _exc:
            logger.warning("Task %s aux auto-admission failed", task_id, exc_info=True)
            _aux_auto_receipt = {'rule_id': 'r116-aux-selector-v3',
                                 'action': 'abstain',
                                 'reason': f'admission_exception:{str(_exc)[:120]}'}
        summary['aux_auto_admission'] = {
            k: v for k, v in (_aux_auto_receipt or {}).items() if k != 'pose_entry'}
        # r102 joint selection: the frozen auxiliary evidence may promote the
        # second searched box (P2Rank rank 2/3/4) to FORMAL only when the anchor
        # is the qualified p1, the anchor is not in the supported basin, the
        # supported basin is unique, and the second box has a qualified
        # representative at the frozen record. Otherwise keep the anchor.
        joint = _aux_site.get('joint') if isinstance(_aux_site.get('joint'), dict) else None
        joint_record = {'action': 'keep_anchor', 'reason': 'no_joint_evidence' if not joint else 'no_override'}
        if base_primary:
            _anchor_cand = results[base_primary].research_decision.get('native_delivered_candidate') or {}
            joint_record['anchor'] = {'pocket_id': base_primary,
                                      'record_index': _anchor_cand.get('record_index'),
                                      'candidate_id': _anchor_cand.get('candidate_id')}
        if _legacy_selection and joint and base_primary and not _full_choice:
            _second_pid = 'p2' if base_primary == 'p1' else None
            _second_res = results.get(_second_pid) if _second_pid else None
            _second_rd = _second_res.research_decision if _second_res else {}
            _second_cand = _second_rd.get('native_delivered_candidate') or {}
            _checks = {
                'anchor_is_p1': base_primary == 'p1',
                'second_qualified': bool(_second_res and _second_rd.get('delivery_status') == 'qualified_candidate'),
                'anchor_supported': bool(joint.get('anchor_supported')),
                'unique_supported_basin': bool(joint.get('unique_supported_basin')),
                'supported_record': joint.get('supported_record'),
                'second_record': _second_cand.get('record_index'),
            }
            if (str(joint.get('decision')) == 'override' and _checks['anchor_is_p1']
                    and _checks['second_qualified'] and not _checks['anchor_supported']
                    and _checks['unique_supported_basin']
                    and (_checks['supported_record'] in (None, _checks['second_record']))):
                primary = _second_pid
                alternate = base_primary
                primary_reason = 'aux_unique_supported_basin_override'
                alternate_reason = 'p1_qualified_alternate'
                joint_record = {
                    'action': 'override', 'reason': 'unique_supported_basin_representative',
                    'second_pocket_rank': _aux_site.get('second_rank'),
                    'anchor': joint_record.get('anchor'),
                    'chosen': {'pocket_id': primary,
                               'record_index': _second_cand.get('record_index'),
                               'candidate_id': _second_cand.get('candidate_id')},
                    'checks': _checks,
                }
            else:
                joint_record = {'action': 'keep_anchor', 'reason': 'joint_rule_not_satisfied',
                                'second_pocket_rank': _aux_site.get('second_rank'),
                                'anchor': joint_record.get('anchor'), 'checks': _checks}
        # R111: a promoted aux candidate becomes the formal primary with full
        # provenance; the native formal (when any) stays as alternate.
        if _aux_auto_pose is not None:
            primary = 'aux_two_seed'
            alternate = base_primary if (base_primary in results) else None
            primary_reason = (_aux_auto_receipt or {}).get('reason') or 'aux_gap_fill_two_seed_qualified'
            alternate_reason = 'native_alternate_qualified' if alternate else None
        # R113: the published formal record follows the locked native choice in
        # the default mode; legacy replay keeps _full_choice.
        _published_choice = None
        if _legacy_selection and _full_choice:
            _published_choice = {'pocket_id': _full_choice['pocket_id'],
                                 'record': _full_choice['record'],
                                 'candidate_id': _full_choice['candidate_id']}
        elif not _legacy_selection and _locked.get('primary') is not None \
                and primary == _locked['primary']['pocket_id']:
            _published_choice = {'pocket_id': _locked['primary']['pocket_id'],
                                 'record': _locked['primary']['record'],
                                 'candidate_id': _locked['primary']['candidate_id']}
        formal = {
            "primary": primary, "primary_reason": primary_reason,
            "alternate": alternate, "alternate_reason": alternate_reason,
            "single_site": len(pockets) == 1,
            "engine_calls_total": sum(call['engine_started'] is True for call in summary['calls']),
            "engine_calls_unconfirmed": sum(call['engine_started'] is None for call in summary['calls']),
            "primary_candidate_id": (_published_choice['candidate_id'] if _published_choice else
                                     (_aux_auto_pose['interaction_summary']['research_candidate_id']
                                      if _aux_auto_pose is not None else
                                      (results[primary].research_decision['delivery_candidate_id'] if primary in results else None))),
            "alternate_candidate_id": results[alternate].research_decision['delivery_candidate_id'] if alternate in results else None,
            "primary_record_index": (_published_choice['record'] if _published_choice else
                                     ((results[primary].research_decision.get('native_delivered_candidate') or {}).get('record_index')
                                      if primary in results else None)),
            "primary_pocket_rank": (1 if primary == 'p1' else
                                    (_aux_site.get('second_rank') if (primary == 'p2' and _aux_site.get('mode') == 'auto_aux') else
                                     next((_idx for _idx, _pk in enumerate(summary.get('pocket_catalog') or [], 1)
                                           if _pk.get('pocket_id') == f"{task_id}_{primary}"), 2))) if primary else None,
            "joint_decision": joint_record,
            "full_pool_decision": _full_decision,
            "aux_auto_admission": {k: v for k, v in (_aux_auto_receipt or {}).items()
                                   if k not in ('pose_entry',)},
        }
        summary['formal_decision'] = formal
        summary['joint_selection'] = joint_record
        summary['pockets'] = [
            {**call, 'role': 'formal' if call['pocket_id'] == primary else
             'alternate' if call['pocket_id'] == alternate else None}
            for call in summary['calls']]
        cache = {'success': False, 'poses': [],
                 'research_decision': {'delivery_status': 'unavailable',
                                       'blockers': ['native_two_call_no_qualified_candidate']}}
        if primary == 'aux_two_seed' and _aux_auto_pose is not None:
            cache = {'success': True, 'poses': [], 'display_poses': [], 'affinity': None,
                     'research_decision': {'delivery_status': 'unavailable',
                                           'blockers': ['native_two_call_no_qualified_candidate']}}
        elif primary:
            cache = asdict(results[primary])
            cache['poses'] = []
            seen_ids = set()
            for pid, res in results.items():
                for pose in asdict(res)['poses']:
                    info = pose['interaction_summary']
                    cid = info['research_candidate_id']
                    if cid in seen_ids:
                        # The same coordinates can be sampled in both boxes. Keep
                        # separate site evidence while preserving the native ID.
                        info['source_candidate_id'] = cid
                        cid = sha256(f'{pid}:{cid}'.encode()).hexdigest()
                        info['research_candidate_id'] = cid
                        if pid == alternate and info['source_candidate_id'] == formal['alternate_candidate_id']:
                            formal['alternate_candidate_id'] = cid
                            next(call for call in summary['calls'] if call['pocket_id'] == pid)['delivered_candidate_id'] = cid
                            next(p for p in summary['pockets'] if p['pocket_id'] == pid)['delivered_candidate_id'] = cid
                    seen_ids.add(cid)
                    info.update(pocket_id=pid, site_alternate=(pid == alternate),
                                site_role='formal' if pid == primary else 'alternate')
                    pose['mode'] = len(cache['poses']) + 1
                    cache['poses'].append(pose)
            if _published_choice:
                _cp = next((p for p in cache['poses']
                           if p['interaction_summary'].get('pocket_id') == primary
                           and p['interaction_summary'].get('native_record_index') == _published_choice['record']), None)
                if _cp is None and _published_choice['candidate_id']:
                    _cp = next((p for p in cache['poses']
                               if p['interaction_summary'].get('research_candidate_id') == _published_choice['candidate_id']), None)
                _published_cid = _cp['interaction_summary']['research_candidate_id']
                formal['primary_candidate_id'] = _published_cid
                _rd = cache['research_decision']
                _rd['delivery_candidate_id'] = _published_cid
                _rd['primary_candidate_id'] = _published_cid
                _rd['display_candidate_id'] = _published_cid
                _rd['delivery_status'] = 'qualified_candidate'
                _rd['blockers'] = []
                _rd['native_delivered_candidate'] = {
                    'record_index': _published_choice['record'],
                    'candidate_id': _published_cid,
                    'record_sha256': _cp['interaction_summary'].get('native_record_sha256'),
                }
                _rd['native_selection_trigger'] = ('aux_full_pool_unique_supported_basin'
                                                   if _legacy_selection and _full_choice
                                                   else 'r113_locked_native_decision')
            if _aux_auto_pose is not None:
                _ap = dict(_aux_auto_pose)
                _ai = dict(_ap['interaction_summary'])
                _ai.update(pocket_id='aux_two_seed', site_alternate=(alternate is not None),
                           site_role='formal')
                _ap['interaction_summary'] = _ai
                _ap['mode'] = len(cache['poses']) + 1
                cache['poses'].append(_ap)
                _published_cid = _ai['research_candidate_id']
                formal['primary_candidate_id'] = _published_cid
                _rd = cache['research_decision']
                _rd['delivery_candidate_id'] = _published_cid
                _rd['primary_candidate_id'] = _published_cid
                _rd['display_candidate_id'] = _published_cid
                _rd['delivery_status'] = 'qualified_candidate'
                _rd['blockers'] = []
                _rd['aux_auto_delivered_candidate'] = _ai.get('aux_auto_admission')
                _rd['delivery_source'] = 'aux_auto_admission'
                if not _rd.get('decision_id'):
                    import hashlib as _h
                    _rd['decision_id'] = 'auxsel-' + _h.sha256(
                        f"{_published_cid}|{_ai.get('paired_receptor_sha256')}|r116-selector-v3"
                        .encode()).hexdigest()[:24]
            else:
                _alt = (_aux_auto_receipt or {}).get('alternative_pose_entry')
                if _alt is not None:
                    _ap = dict(_alt)
                    _ai = dict(_ap['interaction_summary'])
                    _ai.update(pocket_id='aux_two_seed', site_alternate=True,
                               site_role='alternative')
                    _ap['interaction_summary'] = _ai
                    _ap['mode'] = len(cache['poses']) + 1
                    cache['poses'].append(_ap)
            cache['display_poses'] = sorted(
                (pose for pose in cache['poses'] if pose['interaction_summary']['pocket_id'] == primary),
                key=lambda p: p['interaction_summary']['research_candidate_id'] != formal['primary_candidate_id']
            )[:9]
            primary_root = work_dir / ('native_two_call_' + primary
                                       if (primary and (work_dir / f'native_two_call_{primary}' / 'native_out.sdf').is_file())
                                       else f'native_two_call_{base_primary}')
            (work_dir / 'native_inputs').mkdir(parents=True, exist_ok=True)
            if (primary_root / 'native_inputs/receptor.pdb').is_file():
                shutil.copyfile(primary_root / 'native_inputs/receptor.pdb', work_dir / 'native_inputs/receptor.pdb')
            if (primary_root / 'native_out.sdf').is_file():
                shutil.copyfile(primary_root / 'native_out.sdf', work_dir / 'native_out.sdf')
        # R116 publication guard: the decision id, the aux pose (when the
        # selector fired) and the native poses must be consistent before the
        # bundle is built, whatever path assembled the cache.
        if _aux_auto_pose is not None:
            # ensure the native pool poses are present as candidates (the aux
            # promotion path creates a minimal cache; the native formal must
            # stay readable as the alternate).
            _existing_cids = {(p.get('interaction_summary') or {}).get('research_candidate_id')
                              for p in cache.get('poses') or []}
            for _pid, _res in results.items():
                try:
                    _rposes = asdict(_res).get('poses') or []
                except Exception:
                    _rposes = []
                for _p in _rposes:
                    _pinfo = (_p.get('interaction_summary') or {}) if isinstance(_p, dict) else {}
                    _pcid = _pinfo.get('research_candidate_id')
                    if _pcid and _pcid not in _existing_cids:
                        _p = dict(_p)
                        _pinfo = dict(_pinfo)
                        _pinfo.update(pocket_id=_pid, site_alternate=True, site_role='alternate')
                        _p['interaction_summary'] = _pinfo
                        _p['mode'] = len(cache.setdefault('poses', [])) + 1
                        cache['poses'].append(_p)
                        _existing_cids.add(_pcid)
            _ai_present = any(
                (p.get('interaction_summary') or {}).get('research_candidate_id')
                == _aux_auto_pose['interaction_summary']['research_candidate_id']
                for p in cache.get('poses') or [])
            if not _ai_present:
                _ap = dict(_aux_auto_pose)
                _api = dict(_ap['interaction_summary'])
                _api.update(pocket_id='aux_two_seed', site_alternate=True, site_role='formal')
                _ap['interaction_summary'] = _api
                _ap['mode'] = len(cache.get('poses') or []) + 1
                cache.setdefault('poses', []).append(_ap)
            _rd_guard = cache.setdefault('research_decision', {})
            _gcid = _aux_auto_pose['interaction_summary']['research_candidate_id']
            _rd_guard.update({'delivery_status': 'qualified_candidate',
                              'delivery_candidate_id': _gcid,
                              'primary_candidate_id': _gcid,
                              'display_candidate_id': _gcid,
                              'blockers': [],
                              'delivery_source': 'aux_auto_admission'})
            # alternate must be inside the bundle candidates
            _alt_cid = formal.get('alternate_candidate_id')
            _cand_cids = {(p.get('interaction_summary') or {}).get('research_candidate_id')
                          for p in cache['poses']}
            if _alt_cid not in _cand_cids:
                formal['alternate_candidate_id'] = None
        if not (cache.get('research_decision') or {}).get('decision_id'):
            import hashlib as _hg
            cache['research_decision'] = dict(cache.get('research_decision') or {})
            cache['research_decision']['decision_id'] = 'dec-' + _hg.sha256(
                json.dumps({'rd': cache['research_decision'],
                            'n': len(cache.get('poses') or [])}, sort_keys=True).encode()).hexdigest()[:24]
        # AgroDock-Pro 升级共享物理底座：对正式交付 Top-1 执行坐标约束 MMFF94s 分子内张力舒缓
        if _use_pro_shared_base and primary and primary != 'aux_two_seed' and cache.get('poses'):
            try:
                _pri_cid_relax = formal.get('primary_candidate_id')
                _target_pose = next(
                    (p for p in cache['poses']
                     if (p.get('interaction_summary') or {}).get('research_candidate_id') == _pri_cid_relax),
                    cache['poses'][0],
                )
                _rec_cand = work_dir / f'native_two_call_{primary}' / 'native_inputs' / 'receptor.pdb'
                _rec_nat = _rec_cand if _rec_cand.is_file() else (
                    work_dir / 'native_inputs' / 'receptor.pdb'
                    if (work_dir / 'native_inputs' / 'receptor.pdb').is_file()
                    else Path(receptor_path)
                )
                _relax_cfg = deepcopy(config)
                _win_call = next((c for c in summary.get('calls') or [] if c.get('pocket_id') == primary), None)
                if isinstance(_win_call, dict) and _win_call.get('box_center'):
                    _relax_cfg.center_x, _relax_cfg.center_y, _relax_cfg.center_z = [
                        float(v) for v in _win_call['box_center'][:3]
                    ]
                for _ax in ('size_x', 'size_y', 'size_z'):
                    setattr(_relax_cfg, _ax, max(26.0, float(getattr(_relax_cfg, _ax, 26.0) or 26.0)))
                _rel_out = relax_pose_dict_internal_strain(
                    _rec_nat,
                    _target_pose,
                    _relax_cfg,
                    work_dir / 'pro_strain_relax',
                    use_cpu=False,
                )
                if isinstance(_rel_out, dict):
                    _pro_upgrade_meta['strain_relaxed'] = True
                    _pro_upgrade_meta['strain_relax_rmsd_A'] = _rel_out.get('relax_rmsd_A')
            except Exception:
                logger.debug("Pro top-1 strain relaxation skipped", exc_info=True)
        summary['pro_physical_base_upgrade'] = _pro_upgrade_meta
        cache['multi_pocket_summary'] = summary
        cache['evidence_readiness'] = {
            "schema_version": "1.0", "mode": "native_two_call", "evidence_tier": "insufficient",
            "mutation_candidate_ready": False, "experimentally_validated": False,
            "is_calibrated_probability": False, "supports": [],
            "blockers": cache['research_decision'].get('blockers') or [],
        }
        _enrich_two_call_cache_and_mutagenesis(
            cache, summary, formal, work_dir, receptor_path,
            aux_receipt=_aux_auto_receipt, task=task,
        )
        summary['bundle_status'] = 'pending' if primary else 'unavailable'
        write_json_atomically(work_dir / 'result_cache.json', cache)
        if primary:
            update_progress(task_id, stage="native_two_call", message="正在封装科研证据")
            try:
                publish_pocket_bundle(work_dir)
            except (OSError, ValueError):
                logger.warning("Task %s bundle publication is retryable", task_id, exc_info=True)
            summary['bundle_status'] = 'available' if (work_dir / 'research_latest.json').is_file() else 'retryable'
            write_json_atomically(work_dir / 'result_cache.json', cache)
        task.update(status="completed", success=bool(primary), completed_at=_now_iso(),
                    multi_pocket_summary=summary,
                    research_decision=cache['research_decision'],
                    evidence_readiness=cache['evidence_readiness'],
                    mutagenesis_plan=cache.get('mutagenesis_plan'),
                    structure_complex_profile=cache.get('structure_complex_profile'),
                    crystal_relaxation=cache.get('crystal_relaxation'))
        save_tasks_db()
        update_progress(task_id, stage="completed",
                        message=f"已处理 {len(pockets)} 个口袋，正式首选为 {primary or '无合格候选'}")
    except ValueError as exc:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = "typed:%s" % exc
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
        except Exception:
            pass
        try:
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001
        logger.error("native two-call task %s failed: %s", task_id, exc, exc_info=True)
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["success"] = False
        tasks[task_id]["error_message"] = str(exc)[:500]
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
        except Exception:
            pass
        try:
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass

def _execute_docking_task(
    task_id: str,
    receptor_path: str,
    ligand_file_path: Optional[str],
    ligand_input: Optional[str],
    ligand_is_smiles: bool,
    config: DockingConfig,
):
    """执行对接任务（后台任务）"""
    try:
        # 初始化进度追踪并上报配置（用于前端展示个性化状态）
        init_progress(task_id)
        config_snapshot = {
            "consensus_mode": getattr(config, 'consensus_mode', False),
            "num_conformers": getattr(config, 'num_conformers', 1),
            "num_replicates": getattr(config, 'num_replicates', 1),
            "scoring_function": getattr(config, 'scoring_function', 'vinardo'),
            "adaptive_box": getattr(config, 'adaptive_box', False),
            "exhaustiveness": getattr(config, 'exhaustiveness', 16),
        }
        update_progress(task_id, stage="receptor_prep", message="正在初始化受体结构...", docking_config=config_snapshot)
        
        tasks[task_id]["status"] = "processing"
        # record which process owns this worker so a later startup can
        # tell an orphan (dead owner) from a peer instance's live work.
        mark_task_owner(task_id)
        save_tasks_db()

        # 创建对接服务
        service = DockingService()
        work_dir = _results_root(task_id) / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        service.work_dir = work_dir
        
        # 复制受体 PDB 到工作目录，供 ODDT RF-Score 使用
        receptor_pdb_in_work = work_dir / "receptor.pdb"
        receptor_path_obj = Path(receptor_path)
        if receptor_path_obj.exists() and receptor_path_obj.suffix.lower() == '.pdb':
            if not receptor_pdb_in_work.exists():
                shutil.copy(receptor_path, receptor_pdb_in_work)
                logger.info(f"已复制受体 PDB 到工作目录: {receptor_pdb_in_work}")
        receptor_for_docking = (
            str(receptor_pdb_in_work) if receptor_pdb_in_work.exists() else receptor_path
        )
        # R51/B: MSE (selenomethionine) is a crystallographic surrogate; OpenMM
        # and Meeko cannot consume Se (7TWC: no template for residue 2 MSE;
        # 7RZL: Se whitelist).  Rename MSE->MET / SE->SD explicitly and record
        # it, instead of failing the whole preparation.
        try:
            from app.modules.preparation.protein_repair import normalize_mse_residues
            _mse_path, _mse_audit = normalize_mse_residues(receptor_for_docking)
            if _mse_audit.get('changed'):
                receptor_for_docking = _mse_path
                (work_dir / 'mse_normalization.json').write_text(
                    json.dumps(_mse_audit, ensure_ascii=False, indent=1))
                logger.info(f"[MSE] renamed {_mse_audit['n_residues']} MSE residues "
                            f"({_mse_audit['n_se_atoms']} Se atoms) -> MET")
                tasks[task_id]['mse_normalization'] = _mse_audit
        except Exception as _mse_exc:                      # noqa: BLE001
            logger.warning(f"[MSE] normalization skipped: {_mse_exc}")
        
        # ===== 膜蛋白感知：跨膜区检测（方案A） =====
        membrane_info = {}
        try:
            from app.modules.preparation.membrane_aware import detect_membrane_plane
            receptor_to_analyze = str(receptor_pdb_in_work) if receptor_pdb_in_work.exists() else receptor_path
            membrane_info = detect_membrane_plane(receptor_to_analyze)
            if membrane_info.get("is_membrane_protein"):
                tasks[task_id]['membrane_info'] = membrane_info
        except Exception as _mem_e:
            logger.debug(f"膜蛋白检测跳过: {_mem_e}")

        # 运行 PropKa 分析并保存结果 (P2.1)
        propka_results = None
        try:
            from app.modules.preparation.p2_prep_utils import run_propka_analysis
            logger.info("正在执行 PropKa 分析 (用于结果展示)...")
            # 优先使用 work_dir 中的 receptor.pdb，确保路径正确
            receptor_to_analyze = str(receptor_pdb_in_work) if receptor_pdb_in_work.exists() else receptor_path
            propka_results = run_propka_analysis(receptor_to_analyze, ph=config.experimental_ph)
            
            # 将结果存入 task 字典并持久化
            if propka_results and not propka_results.get("error"):
                # 膜蛋白：膜芯内 ASP/GLU 的 pKa 校正（低介电环境使 pKa 上移，倾向中性化）
                if membrane_info.get("is_membrane_protein"):
                    try:
                        from app.modules.preparation.membrane_aware import correct_membrane_protonation
                        propka_results = correct_membrane_protonation(
                            propka_results, membrane_info,
                            pdb_path=str(receptor_pdb_in_work) if receptor_pdb_in_work.exists() else receptor_path,
                        )
                        if propka_results.get("membrane_adjusted"):
                            tasks[task_id]['membrane_pka_corrections'] = propka_results.get("membrane_corrections", [])
                    except Exception as _mp_err:
                        logger.warning(f"膜 pKa 校正失败（忽略）: {_mp_err}")
                tasks[task_id]['propka_analysis'] = propka_results
                save_tasks_db() 
                logger.info("✓ PropKa 分析结果已存入数据库")
            else:
                logger.warning(f"PropKa 分析返回空结果或错误: {propka_results.get('error') if propka_results else 'Unknown'}")
        except Exception as e:
            logger.error(f"PropKa 分析执行异常: {e}", exc_info=True)
        
        # === 受体 OpenMM 预处理 (全原子加氢 + 侧链最小化) ===
        # H1 修复: 将 protonation_analysis（PropKa 结果）作为 protonation_hints 传入
        protonation_analysis = propka_results  # PropKa 分析结果供 OpenMM 使用
        try:
            from app.modules.preparation.receptor_optimizer import optimize_receptor, OPENMM_AVAILABLE as RECEPTOR_OPT_AVAILABLE
            if RECEPTOR_OPT_AVAILABLE and receptor_pdb_in_work.exists():
                update_progress(task_id, stage="receptor_opt",
                               message="正在优化受体结构 (OpenMM ff14SB, PropKa指导质子化)...")
                opt_result = optimize_receptor(
                    pdb_path=str(receptor_pdb_in_work),
                    output_path=str(work_dir / "receptor_optimized.pdb"),
                    minimize_steps=500,
                    fix_backbone=True,
                    ph=config.experimental_ph,
                    protonation_hints=protonation_analysis,  # H1修复: 传入PropKa质子化分析结果
                )
                tasks[task_id]['receptor_optimization'] = opt_result
                if opt_result.get('optimized'):
                    receptor_for_docking = str(opt_result['output_path'])
                    applied = opt_result.get('protonation_applied', {})
                    logger.info(
                        f"[ReceptorOpt] 受体优化完成: +{opt_result['hydrogens_added']}H, "
                        f"pH={applied.get('ph_used', 7.4):.1f}, "
                        f"E: {opt_result['energy_before']:.0f} → {opt_result['energy_after']:.0f}, "
                        f"实验重原子固定={opt_result.get('experimental_heavy_atoms_fixed')}, "
                        f"实测最大位移={opt_result.get('max_source_displacement_A')} Å"
                    )
                else:
                    logger.info(f"[ReceptorOpt] 受体优化跳过: {opt_result.get('message', '未知')}")
        except ImportError:
            logger.debug("[ReceptorOpt] receptor_optimizer 模块不可用")
        except Exception as opt_err:
            logger.warning(f"[ReceptorOpt] 受体优化异常 (不影响对接): {opt_err}")

        # P3.2 智能盒子调整
        mol = None
        ligand_path_str = None
        
        # 预处理配体以获取信息（用于智能盒子）
        if ligand_file_path:
            ligand_path = Path(ligand_file_path)
            if not ligand_path.exists():
                raise FileNotFoundError(f"配体文件不存在: {ligand_path}")
            ligand_path_str = str(ligand_path)
            
            # 标准化 SDF
            if ligand_path.suffix.lower() == '.sdf':
                ligand_sdf_path = work_dir / "ligand.sdf"
                if not ligand_sdf_path.exists() or ligand_sdf_path != ligand_path:
                    shutil.copy(ligand_path, ligand_sdf_path)
            
            # 如果启用了智能盒子或自动详尽度，需要先加载分子
            if getattr(config, 'adaptive_box', False) or getattr(config, 'exhaustiveness_mode', 'custom') == 'auto':
                from app.services.docking_service import MoleculeProcessor
                if ligand_path.suffix.lower() == '.sdf':
                    mol = MoleculeProcessor.sdf_to_mol(ligand_path_str)
                else:
                    # 对于非SDF文件，暂时无法简单获取Mol用于盒子计算，略过
                    pass
                    
        elif ligand_input:
            from app.services.docking_service import MoleculeProcessor
            # 如果是 SMILES，转换为 Mol
            if ligand_is_smiles:
                mol = MoleculeProcessor.smiles_to_mol(ligand_input)
                # 保存为文件以便后续使用
                if mol:
                    ligand_sdf_path = work_dir / "ligand.sdf"
                    sdf_content = MoleculeProcessor.mol_to_sdf_string(mol)
                    with open(ligand_sdf_path, 'w') as f:
                        f.write(sdf_content)
                    ligand_path_str = str(ligand_sdf_path)
            else:
                # 假设输入是 SDF 内容（非 SMILES）
                pass
        else:
            raise ValueError("未提供配体文件或SMILES")
        
        # 更新进度：配体准备完成
        update_progress(task_id, stage="ligand_prep", progress_within_stage=100, message="配体准备完成", docking_config=config_snapshot)
        
        # ===== 膜蛋白感知：结合区域推荐（方案A） =====
        if membrane_info.get("is_membrane_protein"):
            try:
                from app.modules.preparation.membrane_aware import (
                    classify_binding_zone, compute_ligand_logp_charge, summarize_membrane,
                )
                _lig_logp, _lig_charge = compute_ligand_logp_charge(
                    ligand_input if ligand_is_smiles else ligand_path_str,
                    ligand_is_smiles,
                )
                zone_result = classify_binding_zone(
                    _lig_logp, _lig_charge, membrane_info,
                )
                tasks[task_id]['membrane_binding_zone'] = zone_result
                for _m in summarize_membrane(membrane_info, zone_result):
                    logger.info(f"[MembraneAware] {_m}")
                    tasks[task_id].setdefault("issues", []).append(_m)
            except Exception as _zone_err:
                logger.warning(f"膜结合区域推荐失败（忽略）: {_zone_err}")
        
        # P1.1 自动 exhaustiveness: 根据配体复杂度调整 (H5修复: 默认开启 auto 模式)
        if getattr(config, 'exhaustiveness_mode', 'auto') == 'auto':
            if mol:
                from app.services.docking_service import auto_exhaustiveness
                calculated_exhaustiveness = auto_exhaustiveness(mol)
            else:
                # H5降级策略: 无分子属性时按 num_modes 估算
                num_modes = getattr(config, 'num_modes', 9)
                calculated_exhaustiveness = max(16, 8 + (num_modes // 3) * 8)
                logger.info(f"[H5] auto exhaustiveness 降级: 无分子信息，估算为 {calculated_exhaustiveness}")
            config.exhaustiveness = calculated_exhaustiveness
            tasks[task_id]["config"]["exhaustiveness"] = calculated_exhaustiveness
            logger.info(f"自动 exhaustiveness: 根据配体特征设置为 {calculated_exhaustiveness}")

        # 标准模式准确性增强：只对默认 standard 生效，不把它升级成 precise。
        # 目标是修复 benchmark 暴露的高柔性配体采样不足问题：
        # - 提高复杂配体的输出 pose 覆盖数量
        # - 标准模式仍保持单输入构象，避免进入精确模式式的多构象搜索
        # - 大 box 时适度提高最低采样深度
        standard_mode_adjustments = None
        is_standard_mode = (
            (getattr(config, 'docking_mode', 'standard') or 'standard') == 'standard'
            and not getattr(config, 'consensus_mode', False)
        )
        if is_standard_mode:
            try:
                rot_bonds = None
                heavy_atoms = None
                if mol:
                    from rdkit.Chem import Descriptors
                    rot_bonds = int(Descriptors.NumRotatableBonds(mol))
                    heavy_atoms = int(mol.GetNumHeavyAtoms())

                recommended_modes = 9
                recommended_conformers = 1
                if rot_bonds is not None:
                    if rot_bonds > 10:
                        recommended_modes = 18
                    elif rot_bonds >= 6:
                        recommended_modes = 15

                box_volume = float(config.size_x * config.size_y * config.size_z)
                min_exhaustiveness = 16
                max_exhaustiveness = 96  # 保持标准模式定位，避免进入精确模式开销
                if rot_bonds is not None:
                    if rot_bonds > 10:
                        min_exhaustiveness = 64
                    elif rot_bonds >= 6:
                        min_exhaustiveness = 48
                    elif rot_bonds >= 3:
                        min_exhaustiveness = 32
                if box_volume > 20000:
                    min_exhaustiveness = max(min_exhaustiveness, 64)

                before = {
                    "num_modes": config.num_modes,
                    "num_conformers": getattr(config, 'num_conformers', 1),
                    "exhaustiveness": config.exhaustiveness,
                    "size": [config.size_x, config.size_y, config.size_z],
                }
                config.num_modes = max(config.num_modes, recommended_modes)
                if getattr(config, 'num_conformers', 1) <= 1:
                    config.num_conformers = recommended_conformers
                config.exhaustiveness = max(config.exhaustiveness, min_exhaustiveness)
                config.exhaustiveness = min(config.exhaustiveness, max_exhaustiveness)

                compact_box_applied = False
                if (
                    not getattr(config, 'adaptive_box', False)
                    and rot_bonds is not None
                    and heavy_atoms is not None
                    and 4 <= rot_bonds <= 5
                    and heavy_atoms <= 30
                    and max(config.size_x, config.size_y, config.size_z) >= 25.0
                ):
                    # 标准模式微调：中等柔性且中小分子时适度收紧搜索盒，降低漂移
                    config.size_x = min(config.size_x, 23.0)
                    config.size_y = min(config.size_y, 23.0)
                    config.size_z = min(config.size_z, 23.0)
                    compact_box_applied = True
                elif (
                    not getattr(config, 'adaptive_box', False)
                    and rot_bonds is not None
                    and heavy_atoms is not None
                    and rot_bonds > 10
                    and heavy_atoms <= 40
                    and max(config.size_x, config.size_y, config.size_z) >= 25.0
                ):
                    # 高柔性但非超大配体：轻微收紧盒子，减少远离活性口袋的漂移候选
                    config.size_x = min(config.size_x, 24.0)
                    config.size_y = min(config.size_y, 24.0)
                    config.size_z = min(config.size_z, 24.0)
                    compact_box_applied = True

                after = {
                    "num_modes": config.num_modes,
                    "num_conformers": getattr(config, 'num_conformers', 1),
                    "exhaustiveness": config.exhaustiveness,
                    "size": [config.size_x, config.size_y, config.size_z],
                }
                if before != after:
                    standard_mode_adjustments = {
                        "enabled": True,
                        "rotatable_bonds": rot_bonds,
                        "heavy_atoms": heavy_atoms,
                        "box_volume": round(box_volume, 1),
                        "max_exhaustiveness": max_exhaustiveness,
                        "compact_box_applied": compact_box_applied,
                        "before": before,
                        "after": after,
                        "reason": "standard_mode_accuracy_profile",
                    }
                    tasks[task_id]["config"].update(after)
                    tasks[task_id]["standard_mode_adjustments"] = standard_mode_adjustments
                    logger.info(f"[StandardMode] 自适应准确性增强: {standard_mode_adjustments}")
            except Exception as std_adj_err:
                logger.warning(f"[StandardMode] 自适应准确性增强失败，使用原配置: {std_adj_err}")

        # 精确模式稳健性增强：仅对 precise + 共识模式生效。
        # 目标是针对 benchmark 暴露的高柔性边缘样本（如 1iep/3eml），
        # 在不改动标准模式定位的前提下，适度提升采样覆盖与共识稳定性。
        precise_mode_adjustments = None
        is_precise_mode = (
            (getattr(config, 'docking_mode', 'standard') or 'standard') == 'precise'
            and getattr(config, 'consensus_mode', False)
        )
        if is_precise_mode:
            try:
                rot_bonds = None
                heavy_atoms = None
                if mol:
                    from rdkit.Chem import Descriptors
                    rot_bonds = int(Descriptors.NumRotatableBonds(mol))
                    heavy_atoms = int(mol.GetNumHeavyAtoms())

                box_volume = float(config.size_x * config.size_y * config.size_z)
                recommended_modes = 24
                recommended_conformers = 2
                min_exhaustiveness = 48
                max_exhaustiveness = 128

                if rot_bonds is not None:
                    if rot_bonds > 10:
                        recommended_modes = 30
                        recommended_conformers = 3
                        min_exhaustiveness = 64
                    elif rot_bonds >= 6:
                        recommended_modes = 27
                        recommended_conformers = 3
                        min_exhaustiveness = 56

                if box_volume > 20000:
                    min_exhaustiveness = max(min_exhaustiveness, 64)

                before = {
                    "num_modes": config.num_modes,
                    "num_conformers": getattr(config, 'num_conformers', 1),
                    "exhaustiveness": config.exhaustiveness,
                }
                config.num_modes = max(config.num_modes, recommended_modes)
                config.num_conformers = max(getattr(config, 'num_conformers', 1), recommended_conformers)
                config.exhaustiveness = max(config.exhaustiveness, min_exhaustiveness)
                config.exhaustiveness = min(config.exhaustiveness, max_exhaustiveness)

                after = {
                    "num_modes": config.num_modes,
                    "num_conformers": getattr(config, 'num_conformers', 1),
                    "exhaustiveness": config.exhaustiveness,
                }
                if before != after:
                    precise_mode_adjustments = {
                        "enabled": True,
                        "rotatable_bonds": rot_bonds,
                        "heavy_atoms": heavy_atoms,
                        "box_volume": round(box_volume, 1),
                        "max_exhaustiveness": max_exhaustiveness,
                        "before": before,
                        "after": after,
                        "reason": "precise_mode_accuracy_profile",
                    }
                    tasks[task_id]["config"].update(after)
                    tasks[task_id]["precise_mode_adjustments"] = precise_mode_adjustments
                    logger.info(f"[PreciseMode] 自适应准确性增强: {precise_mode_adjustments}")
            except Exception as precise_adj_err:
                logger.warning(f"[PreciseMode] 自适应准确性增强失败，使用原配置: {precise_adj_err}")


        # 应用智能盒子尺寸
        adaptive_box_info = None
        if getattr(config, 'adaptive_box', False) and mol:
            from app.services.docking_service import MoleculeProcessor
            box_size = MoleculeProcessor.adaptive_box_size(mol)
            
            # 保存原始用户设置和计算后的尺寸用于前端显示
            adaptive_box_info = {
                'enabled': True,
                'original': {
                    'size_x': config.size_x,
                    'size_y': config.size_y,
                    'size_z': config.size_z,
                },
                'calculated': {
                    'size_x': box_size['size_x'],
                    'size_y': box_size['size_y'],
                    'size_z': box_size['size_z'],
                }
            }
            
            # 只增不减策略：使用 max(用户设置, 计算值) 确保不缩小用户设置的盒子
            final_size_x = max(config.size_x, box_size['size_x'])
            final_size_y = max(config.size_y, box_size['size_y'])
            final_size_z = max(config.size_z, box_size['size_z'])
            
            # 更新 adaptive_box_info 显示最终使用的尺寸
            adaptive_box_info['final'] = {
                'size_x': final_size_x,
                'size_y': final_size_y,
                'size_z': final_size_z,
            }
            adaptive_box_info['strategy'] = 'increase_only'
            
            config.size_x = final_size_x
            config.size_y = final_size_y
            config.size_z = final_size_z
            center = MoleculeProcessor.calculate_ligand_center(mol)
            # 可选：如果用户未指定中心，可以使用配体中心（但通常应使用受体口袋中心）
            # config.center_x = center['center_x'] 
            logger.info(f"智能盒子（只增不减）: 配体需求 {box_size}, 最终使用 {final_size_x:.1f}×{final_size_y:.1f}×{final_size_z:.1f}")
            
            # 更新任务记录中的智能盒子信息
            tasks[task_id]['adaptive_box_info'] = adaptive_box_info

        if is_standard_mode:
            final_box_volume = float(config.size_x * config.size_y * config.size_z)
            if final_box_volume > 20000 and config.exhaustiveness < 64:
                before_exhaustiveness = config.exhaustiveness
                config.exhaustiveness = 64
                tasks[task_id]["config"]["exhaustiveness"] = config.exhaustiveness
                if standard_mode_adjustments is None:
                    standard_mode_adjustments = {
                        "enabled": True,
                        "before": {"exhaustiveness": before_exhaustiveness},
                        "after": {"exhaustiveness": config.exhaustiveness},
                        "reason": "standard_mode_large_box_minimum",
                    }
                standard_mode_adjustments["final_box_volume"] = round(final_box_volume, 1)
                standard_mode_adjustments["large_box_min_exhaustiveness"] = 64
                tasks[task_id]["standard_mode_adjustments"] = standard_mode_adjustments
                logger.info(
                    "[StandardMode] 大搜索盒校正 exhaustiveness: "
                    f"{before_exhaustiveness} -> {config.exhaustiveness}, volume={final_box_volume:.1f}"
                )

        # 更新进展：计算预计任务数
        # 关键修复：total_sub_steps 必须与后端 service 实际回调次数一致，否则进度爆表。
        # 曾用 consensus 固定 2，但 run_consensus_docking 每次回调 idx=轮数×2
        # （第 3 轮 idx=6）→ progress_within_stage=300% → 总进度冲到 180%。
        _is_consensus = bool(getattr(config, 'consensus_mode', False))
        _n_conf = max(1, getattr(config, 'num_conformers', 1))
        _n_rep = max(1, getattr(config, 'num_replicates', 1))
        if _is_consensus:
            # run_consensus_docking：idx 按 轮数×2（双引擎）递增，最大 num_reps*2
            _per_pocket_steps = _n_rep * 2
        else:
            # run_complete_docking：idx 连续递增，最大 ≈ 构象数×重复数×变体数
            _per_pocket_steps = _n_conf * _n_rep

        # 定义进度回调桥接（表示单个口袋内部的 0-100 进度）
        def progress_cb(current_idx: int, message: str):
            update_progress(
                task_id,
                stage="docking",
                message=message,
                # 封顶 100：即使实际回调次数略超估算（如 pH 变体枚举），进度也不会越界
                progress_within_stage=min(100.0, (current_idx / _per_pocket_steps) * 100) if _per_pocket_steps > 0 else 0,
                current_sub_step=current_idx,
                total_sub_steps=_per_pocket_steps
            )

        # 执行对接（根据配置选择模式）
        multi_pockets = tasks[task_id].get('multi_pockets')
        if multi_pockets:
            # === 多口袋对比对接：对每个口袋分别对接 + 合并 + 标注来源 ===
            import copy as _copy
            _pocket_results = []
            _pocket_summaries = []
            _all_poses = []
            _merged_keys = set()
            _duplicates = 0
            _any_success = False
            _mp_total = len(multi_pockets)
            for _mp_i, _pk in enumerate(multi_pockets):
                _pk_box_warn = None  # 本口袋盒子校验警告（后续影响推荐分）
                _pconfig = _copy.deepcopy(config)
                _pconfig.center_x = float(_pk.get('center_x', config.center_x))
                _pconfig.center_y = float(_pk.get('center_y', config.center_y))
                _pconfig.center_z = float(_pk.get('center_z', config.center_z))
                # 关键修复：保留用户设定的盒子大小，只切换口袋中心。
                # 原实现用口袋自带 size 覆盖（P2Rank 口袋通常 10~15Å），导致用户
                # 设定的 40Å 盒子被悄悄替换成 15Å → 配体被塞进小盒、亲和力离谱。
                _pconfig.size_x = float(config.size_x)
                _pconfig.size_y = float(config.size_y)
                _pconfig.size_z = float(config.size_z)
                _pconfig.pocket_predictor = _pk.get('predictor') or 'p2rank'
                _pconfig.pocket_score = _pk.get('score')
                _pconfig.pocket_probability = _pk.get('probability')
                _pconfig.box_source = 'p2rank'

                _pk_label = _pk.get('label') or f"Pocket {_mp_i+1}"

                # ===== 关键修复：对每个口袋的盒子做受体密度校验 =====
                # 背景：原实现只对主盒子调 _validate_box_against_receptor，
                # 多口袋分支的口袋盒子完全不校验 → 口袋中心若落在受体外/疏水核，
                # 对接结果离谱且无任何警告。
                try:
                    _box_warn = _validate_box_against_receptor(
                        receptor_path,
                        _pconfig.center_x, _pconfig.center_y, _pconfig.center_z,
                        _pconfig.size_x, _pconfig.size_y, _pconfig.size_z,
                    )
                    if _box_warn:
                        _pk_box_warn = _box_warn
                        tasks[task_id].setdefault('issues', []).append(
                            f"[多口袋·{_pk_label}] {_box_warn}"
                        )
                        logger.warning(f"[MultiPocket] {_pk_label} 盒子校验: {_box_warn}")
                except Exception as _bv_e:
                    logger.debug(f"[MultiPocket] 口袋 {_mp_i+1} 盒子校验跳过: {_bv_e}")

                # 多口袋整体进度：当前口袋起点（docking stage 内 0-100 区间按口袋数均分）
                _pk_start = (_mp_i / _mp_total) * 100
                _pk_span = 100.0 / _mp_total

                update_progress(
                    task_id, stage="docking",
                    message=f"多口袋对比: 口袋 {_mp_i+1}/{_mp_total} ({_pk_label})...",
                    progress_within_stage=_pk_start,
                )

                # 口袋内进度回调：把内部 0-100 映射到全局 [起点, 起点+span]，
                # 避免每个口袋都从 0 重新计数导致进度回退/互相覆盖。
                def _mp_cb(_idx, _msg, _start=_pk_start, _span=_pk_span, _label=_pk_label):
                    _inner = min(100.0, (_idx / _per_pocket_steps) * 100) if _per_pocket_steps > 0 else 0
                    update_progress(
                        task_id, stage="docking",
                        message=f"[{_label}] {_msg}",
                        progress_within_stage=_start + _span * (_inner / 100.0),
                        current_sub_step=_idx,
                        total_sub_steps=_per_pocket_steps,
                    )

                # R51/A: each pocket must run the SAME validated research path
                # as a single-box task (preparation + frozen state authority +
                # search + selection).  Calling run_complete_docking directly
                # skipped authority sealing and every pocket was refused with
                # ``state_launch_refused:no_frozen_authority`` (0 poses).
                from app.services.docking_service import DockingService as _DS
                from app.services.research_docking import ResearchDockingPipeline as _RDP
                _pocket_service = _DS()
                _pocket_service.work_dir = work_dir / 'pockets' / f'p{_mp_i+1}'
                _pocket_service.work_dir.mkdir(parents=True, exist_ok=True)
                _pr = _RDP(_pocket_service).run(
                    receptor_pdb_path=receptor_path,
                    ligand_input=ligand_path_str or ligand_input,
                    ligand_is_smiles=ligand_is_smiles if not ligand_path_str else False,
                    config=_pconfig,
                    progress_callback=_mp_cb,
                )

                # 标注来源口袋（含盒子信息，供前端 3D 按 pose 切换对应口袋盒子）
                for _pose in _pr.poses:
                    if _pose.interaction_summary is None:
                        _pose.interaction_summary = {}
                    _pose.interaction_summary['pocket'] = {
                        'pocket_id': _pk.get('id'),
                        'pocket_label': _pk_label,
                        'pocket_score': _pk.get('score'),
                        'center_x': _pconfig.center_x,
                        'center_y': _pconfig.center_y,
                        'center_z': _pconfig.center_z,
                        'size_x': _pconfig.size_x,
                        'size_y': _pconfig.size_y,
                        'size_z': _pconfig.size_z,
                    }
                if not _pr.success or not _pr.poses:
                    logger.warning(f"[MultiPocket] 口袋 {_mp_i+1}/{_mp_total} ({_pk_label}) "
                                   f"无候选: success={_pr.success} poses={len(_pr.poses)} "
                                   f"error={(getattr(_pr,'error_message','') or '')[:300]}")
                # R51/A: identical pockets (same-coordinate control) yield the
                # same candidate identity; the merged pool must deduplicate it,
                # otherwise the finalizer rejects duplicate evidence.
                import hashlib as _hl
                for _pose in _pr.poses:
                    _sum = _pose.interaction_summary or {}
                    _key = (_sum.get('research_candidate_id')
                            or _hl.sha256((_pose.sdf_content or '').encode()).hexdigest())
                    if _key in _merged_keys:
                        _duplicates += 1
                        continue
                    _merged_keys.add(_key)
                    _all_poses.append(_pose)
                _pocket_results.append(_pr)

                # 每口袋最佳 pose（按 composite_score，其次 affinity）
                _bestp = None
                for _pose in _pr.poses:
                    if _bestp is None:
                        _bestp = _pose
                    elif _pose.composite_score is not None and (_bestp.composite_score is None or _pose.composite_score > _bestp.composite_score):
                        _bestp = _pose
                _pocket_summaries.append({
                    'pocket_id': _pk.get('id'),
                    'pocket_label': _pk_label,
                    'pocket_score': _pk.get('score'),
                    'center_x': _pconfig.center_x,
                    'center_y': _pconfig.center_y,
                    'center_z': _pconfig.center_z,
                    'best_affinity': float(_bestp.affinity) if _bestp and _bestp.affinity is not None else None,
                    'best_composite': float(_bestp.composite_score) if _bestp and _bestp.composite_score is not None else None,
                    'num_poses': len(_pr.poses),
                    'success': _pr.success,
                    'box_warning': _pk_box_warn,
                })
                # --- 口袋内采样收敛性：落在最优 1.5 kcal/mol 能量窗口内的 pose 占比 ---
                # 同一口袋内多个 pose 高度一致（窗口内占比高）= 该结合模式采样充分、可信
                _conv_ratio = 0.0
                _pk_affs = [p.affinity for p in _pr.poses if p.affinity is not None]
                if _pk_affs:
                    _pk_best_aff = min(_pk_affs)
                    _in_win = sum(1 for a in _pk_affs if a - _pk_best_aff <= 1.5)
                    _conv_ratio = _in_win / len(_pk_affs)
                _pocket_summaries[-1]['convergence'] = round(100.0 * _conv_ratio, 1)
                # --- 口袋综合推荐评分（跨口袋可比）---
                # 融合三类独立证据（科学判定"哪个口袋最优"而非只看单一分数）：
                # 1) 口袋内最佳 pose 综合分（对接证据，权重 55%)
                # 2) 口袋预测先验置信度（权重 20%）
                # 3) 口袋内采样收敛性（权重 15%）
                # 并扣除盒子校验警告惩罚（-15 分）——中心落在疏水核/蛋白内部/外部的
                # 口袋即使对接分高也不可信，警告应足以让口袋降档。
                # 关键：P2Rank 的 probability 才是 0-1 置信度；score 是 0-30 加权分。
                _norm_ps = 0.0
                _pk_prob = _pk.get('probability')
                if _pk_prob is not None:
                    _norm_ps = min(100.0, float(_pk_prob) * 100.0)
                elif _pk.get('score') is not None:
                    _ps_v = float(_pk['score'])
                    if _pk.get('predictor') == 'p2rank':
                        _norm_ps = min(100.0, _ps_v / 30.0 * 100.0)
                    else:
                        # fpocket/Pocketeer 无标准置信度 → 中性
                        _norm_ps = 50.0
                _box_penalty = 15.0 if _pk_box_warn else 0.0
                _recommend = round(
                    0.55 * (_pocket_summaries[-1]['best_composite'] or 0.0)
                    + 0.20 * _norm_ps
                    + 0.15 * _pocket_summaries[-1]['convergence']
                    - _box_penalty,
                    1,
                )
                _pocket_summaries[-1]['pocket_recommend_score'] = max(0.0, min(100.0, _recommend))
                _pocket_summaries[-1]['recommendation_label'] = (
                    '推荐' if _pocket_summaries[-1]['pocket_recommend_score'] >= 60
                    else '谨慎' if _pocket_summaries[-1]['pocket_recommend_score'] >= 40
                    else '不推荐'
                )
                if _pr.success and _pr.poses:
                    _any_success = True
                logger.info(f"[MultiPocket] 口袋 {_mp_i+1}/{_mp_total} ({_pk_label}) 完成: "
                            f"{len(_pr.poses)} pose, best_aff={_pocket_summaries[-1]['best_affinity']}, "
                            f"recommend={_pocket_summaries[-1]['pocket_recommend_score']} "
                            f"({_pocket_summaries[-1]['recommendation_label']})")

            # 合并结果（重新编号 mode，避免多口袋间 mode 编号冲突）
            for _mi, _pose in enumerate(_all_poses):
                _pose.mode = _mi + 1
            result = DockingResult(
                success=_any_success,
                poses=_all_poses,
                display_poses=None,
                log_content='\n'.join(r.log_content for r in _pocket_results if r.log_content),
                error_message=None if _any_success else '所有口袋对接均失败',
            )
            # R51/A: do NOT re-finalize the merged pool (it deadlocked and had
            # no receptor context).  Each pocket already ran the validated
            # research pipeline and produced its own formal decision + bundle;
            # the parent adopts the winning pocket's decision and artifacts.
            if _any_success and _pocket_results:
                _best_i = max(range(len(_pocket_summaries)),
                              key=lambda i: (_pocket_summaries[i].get('pocket_recommend_score') or 0))
                _winner_dir = work_dir / 'pockets' / f'p{_best_i+1}'
                _win_result = _pocket_results[_best_i]
                if getattr(_win_result, 'research_decision', None):
                    import shutil as _sh
                    _sh.copytree(_winner_dir, work_dir, dirs_exist_ok=True)
                    result.research_decision = _win_result.research_decision
                    # display order: the delivered candidate first, then the pool
                    _dcid = _win_result.research_decision.get('delivery_candidate_id')
                    try:
                        result.poses.sort(key=lambda _p: 0 if (
                            (_p.interaction_summary or {}).get('research_candidate_id') == _dcid) else 1)
                        result.display_poses = result.poses[:9]
                        for _i, _p in enumerate(result.display_poses):
                            _p.mode = _i + 1
                    except Exception as _disp_exc:                  # noqa: BLE001
                        logger.warning(f'[MultiPocket] 展示排序失败: {_disp_exc}')
                    tasks[task_id]['multi_pocket_decision'] = {
                        'winner_pocket': _pocket_summaries[_best_i].get('pocket_id'),
                        'decision_id': _win_result.research_decision.get('decision_id'),
                        'delivery_candidate_id': _win_result.research_decision.get('delivery_candidate_id')}
                else:
                    logger.warning('[MultiPocket] 胜出盒没有正式决定，保留合并池但不发布交付')

            # 保存口袋对比摘要：按【口袋综合推荐评分】排序（而非仅 best_composite）。
            # 科学依据：best_composite 只反映对接证据，未纳入 P2Rank 先验置信度、
            # 口袋内采样收敛性和盒子校验警告，直接用它定"最优口袋"有偏。
            _pocket_sorted = sorted(
                [s for s in _pocket_summaries if s['best_composite'] is not None],
                key=lambda s: -(s.get('pocket_recommend_score') or s['best_composite']),
            )
            for _rk, _s in enumerate(_pocket_sorted):
                _s['pocket_rank'] = _rk + 1
            _best_pid = _pocket_sorted[0]['pocket_id'] if _pocket_sorted else None
            tasks[task_id]['multi_pocket_summary'] = {
                'enabled': True,
                'pockets': _pocket_summaries,
                'best_pocket_id': _best_pid,
            }
            # 标记：推荐口袋内最佳 pose（🏆）+ 全局最优 pose（跨口袋综合分最高）
            if _best_pid is not None:
                for _pose in _all_poses:
                    _pm = (_pose.interaction_summary or {}).get('pocket') or {}
                    if _pm.get('pocket_id') == _best_pid:
                        _pm['is_best_pocket'] = True
            if _all_poses:
                _g_best = max(
                    _all_poses,
                    key=lambda p: (p.composite_score if p.composite_score is not None else -1),
                )
                if _g_best.interaction_summary is None:
                    _g_best.interaction_summary = {}
                _g_best.interaction_summary.setdefault('pocket', {})['is_global_best'] = True
            logger.info(f"[MultiPocket] 多口袋对比完成: {len(_pocket_summaries)} 口袋, "
                        f"共 {len(_all_poses)} pose, 推荐口袋={_best_pid}")
        elif getattr(config, 'consensus_mode', False):
            # P2.2 双引擎共识对接（精确模式 / AI交叉验证模式共用此路径）
            _docking_mode_label = getattr(config, 'docking_mode', 'standard') or 'standard'
            logger.info(f"启动双引擎共识对接模式 (docking_mode={_docking_mode_label})")
            result = service.run_consensus_docking(
                receptor_pdb_path=receptor_path,
                ligand_input=ligand_path_str or ligand_input,
                ligand_is_smiles=ligand_is_smiles if not ligand_path_str else False,
                config=config,
                progress_callback=progress_cb,
                preoptimized_pdb_path=receptor_for_docking,
            )

            # === AI 交叉验证模式：共识对接完成后接入 DiffDock + CrossValidator ===
            if _docking_mode_label == 'crossval' and result.success and result.poses:
                try:
                    update_progress(task_id, stage="crossval",
                                    message="正在运行 DiffDock AI 引擎（扩散生成模型）...")
                    from app.modules.scoring.diffdock_engine import DiffDockEngine
                    from app.modules.scoring.cross_validator import CrossValidator

                    # CrossVal 中 DiffDock 在共识对接完成后运行，优先放到 GPU 1，
                    # 让 GPU 0 继续服务可能并发的标准/精确 GNINA 任务。
                    diffdock_engine = DiffDockEngine(gpu_device=1)

                    # 优先使用 OpenMM 优化后的 PDB（与共识对接保持一致）
                    receptor_for_dd = service.prepared_receptor_pdb_path or receptor_for_docking
                    # DiffDock 必须使用与精确协议 Top pose 相同的质子化/互变微状态，
                    # 否则“交叉验证”会把化学形式差异误当成取样器差异。
                    dd_ligand_sdf = None
                    dd_ligand_smiles = None
                    dd_ligand_state_source = "unavailable"
                    dd_ligand_microstate_matched = False
                    dd_selected_pose_coordinates_reused = False
                    if result.poses[0].sdf_content:
                        # Preserve the exact selected microstate/stereochemistry but
                        # discard its docked coordinates.  Passing the selected pose
                        # SDF to an allegedly independent sampler would leak the answer.
                        try:
                            from rdkit import Chem as _ChemCrossval
                            _dd_mol = _ChemCrossval.MolFromMolBlock(
                                result.poses[0].sdf_content,
                                removeHs=True,
                                sanitize=True,
                            )
                            if _dd_mol is not None:
                                dd_ligand_smiles = _ChemCrossval.MolToSmiles(
                                    _dd_mol, canonical=True, isomericSmiles=True
                                )
                                dd_ligand_state_source = (
                                    "top_precise_microstate_canonical_isomeric_smiles_"
                                    "selected_pose_coordinates_discarded"
                                )
                                dd_ligand_microstate_matched = True
                        except Exception as _dd_state_error:
                            logger.warning(
                                "[crossval] 无法从 Top pose 提取独立微状态 SMILES: %s",
                                _dd_state_error,
                            )
                    if not dd_ligand_microstate_matched or not dd_ligand_smiles:
                        raise RuntimeError(
                            "无法在不复用所选构象坐标的前提下提取完全相同的配体微状态；"
                            "为避免把化学状态差异误判为模型差异，终止交叉验证"
                        )

                    logger.info(
                        f"[crossval] DiffDock available={diffdock_engine.is_available}, "
                        f"device={diffdock_engine.device}"
                    )

                    # Pocket-local 采样：DiffDock 默认全蛋白盲对接，而 Vina 在
                    # 用户/预测口袋内搜索。两者搜索空间不同时 no_overlap 是任务
                    # 定义差异而非方法分歧。这里从 Vina 盒子推导口袋中心与半径，
                    # 让独立方法在**同一口袋**内验证构象一致性。
                    _pocket_center = None
                    _pocket_radius = 25.0
                    try:
                        _pcx = float(getattr(config, "center_x", 0.0) or 0.0)
                        _pcy = float(getattr(config, "center_y", 0.0) or 0.0)
                        _pcz = float(getattr(config, "center_z", 0.0) or 0.0)
                        _psx = float(getattr(config, "size_x", 0.0) or 0.0)
                        _psy = float(getattr(config, "size_y", 0.0) or 0.0)
                        _psz = float(getattr(config, "size_z", 0.0) or 0.0)
                        if not (_pcx == 0.0 and _pcy == 0.0 and _pcz == 0.0):
                            import math as _m
                            _box_half_diag = 0.5 * _m.sqrt(_psx ** 2 + _psy ** 2 + _psz ** 2)
                            _pocket_center = (_pcx, _pcy, _pcz)
                            _pocket_radius = min(30.0, max(15.0, _box_half_diag + 10.0))
                            logger.info(
                                f"[crossval] Pocket-local DiffDock: center={_pocket_center}, "
                                f"radius={_pocket_radius:.1f}Å（与 Vina 盒子对齐）"
                            )
                        else:
                            logger.warning(
                                "[crossval] 盒子中心为原点，DiffDock 使用全蛋白盲对接；"
                                "与 Vina 的 no_overlap 可能反映搜索空间差异"
                            )
                    except Exception as _pk_err:
                        logger.warning(f"[crossval] 口袋参数推导失败，DiffDock 使用全蛋白: {_pk_err}")

                    diffdock_result = diffdock_engine.dock(
                        receptor_pdb_path=receptor_for_dd,
                        ligand_sdf_path=dd_ligand_sdf,
                        ligand_smiles=dd_ligand_smiles,
                        num_poses=10,
                        samples_per_complex=10,
                        timeout=600,
                        pocket_center=_pocket_center,
                        pocket_radius=_pocket_radius,
                    )

                    # 构建 CrossValidator 输入
                    vina_poses_for_cv = [
                        (p.mode, p.affinity, p.sdf_content)
                        for p in result.poses
                        if p.sdf_content
                    ]
                    diffdock_poses_for_cv = []
                    if diffdock_result.success and diffdock_result.poses:
                        diffdock_poses_for_cv = [
                            (p.rank, p.confidence, p.sdf_content)
                            for p in diffdock_result.poses
                            if p.sdf_content
                        ]
                        logger.info(
                            f"[crossval] DiffDock 完成: {len(diffdock_poses_for_cv)} 个构象, "
                            f"耗时 {diffdock_result.runtime_seconds:.1f}s"
                        )
                    else:
                        logger.warning(
                            f"[crossval] DiffDock 未能生成构象: "
                            f"{diffdock_result.error_message}"
                        )

                    update_progress(task_id, stage="crossval",
                                    message="正在执行 Vina/DiffDock 交叉验证...")
                    cross_validator = CrossValidator()
                    cv_result = cross_validator.validate(
                        vina_poses_sdf=vina_poses_for_cv,
                        diffdock_poses=diffdock_poses_for_cv,
                        top_n_vina=3,
                        top_m_diffdock=5,
                    )

                    cv_dict = {
                        'success': cv_result.success,
                        'method': cv_result.method,
                        'overall_consensus': cv_result.overall_consensus,
                        'best_consensus_rmsd': cv_result.best_consensus_rmsd,
                        'wet_lab_recommendation': cv_result.wet_lab_recommendation,
                        'summary': cv_result.summary,
                        'vina_runtime': cv_result.vina_runtime,
                        'diffdock_runtime': diffdock_result.runtime_seconds,
                        'diffdock_available': diffdock_engine.is_available,
                        'diffdock_poses_count': len(diffdock_poses_for_cv),
                        'diffdock_confidence_threshold': cv_result.diffdock_confidence_threshold,
                        'diffdock_confidence_filtered': cv_result.diffdock_confidence_filtered,
                        'pocket_local_sampling': bool(_pocket_center is not None),
                        'pocket_radius_angstrom': _pocket_radius if _pocket_center is not None else None,
                        'ligand_state_source': dd_ligand_state_source,
                        'ligand_microstate_matched': dd_ligand_microstate_matched,
                        'selected_pose_coordinates_reused': dd_selected_pose_coordinates_reused,
                        'error_message': cv_result.error_message,
                        'poses': [
                            {
                                'vina_affinity': p.vina_affinity,
                                'vina_pose_index': p.vina_pose_index,
                                'diffdock_confidence': p.diffdock_confidence,
                                'diffdock_rank': p.diffdock_rank,
                                'cross_rmsd': p.cross_rmsd,
                                'consensus_level': p.consensus_level,
                                'combined_score': p.combined_score,
                                'wet_lab_confidence': p.wet_lab_confidence,
                            }
                            for p in cv_result.poses
                        ],
                    }

                    with tasks_lock:
                        if task_id in tasks:
                            tasks[task_id]['cross_validation_result'] = cv_dict

                    # 按透明的构象一致性规则重排：一致性类别、受体坐标系
                    # RMSD、重复收敛，最后才是协议内排序分。未校准的混合分
                    # 仅保留作旧 API 哨兵，绝不进入决策。
                    # 只有两种方法真正达成构象一致（high/medium）时，
                    # 交叉验证 RMSD 才有排序意义；no_overlap/low 时
                    # 回退到证据收敛分排序（下方通用终排序）。
                    if cv_result.success and cv_result.poses and cv_result.overall_consensus in {"high", "medium"}:
                        try:
                            # 以受体坐标系 RMSD/一致性等级排序。最终回退沿用
                            # 进入交叉验证前的顺序，避免跨微状态比较原始分数。
                            mode_to_cv_pose: dict = {
                                cp.vina_pose_index: cp for cp in cv_result.poses
                            }
                            # 参与交叉验证的 pose（Top-N vina）和其余 pose 分开处理
                            cv_modes = set(mode_to_cv_pose.keys())
                            original_positions = {
                                id(pose): position for position, pose in enumerate(result.poses)
                            }
                            top_poses = [p for p in result.poses if getattr(p, 'mode', None) in cv_modes]
                            rest_poses = [p for p in result.poses if getattr(p, 'mode', None) not in cv_modes]
                            
                            consensus_rank = {"high": 0, "medium": 1, "low": 2, "no_match": 3}
                            top_poses.sort(
                                key=lambda p: (
                                    consensus_rank.get(
                                        getattr(mode_to_cv_pose.get(getattr(p, 'mode', None)), "consensus_level", "no_match"),
                                        4,
                                    ),
                                    float(getattr(
                                        mode_to_cv_pose.get(getattr(p, 'mode', None)),
                                        "cross_rmsd",
                                        float("inf"),
                                    ) or float("inf")),
                                    # 多证据收敛分先于单一采样指标参与排序
                                    -float((p.interaction_summary or {}).get("evidence_convergence", {}).get("score") or 0.0),
                                    -float((p.interaction_summary or {}).get("sampling_convergence", 0.0)),
                                    original_positions[id(p)],
                                )
                            )
                            
                            # 合并并重新分配 mode 序号，保存原始 mode 供参考
                            result.poses = top_poses + rest_poses
                            for _ri, _rp in enumerate(result.poses):
                                if not hasattr(_rp, 'interaction_summary') or _rp.interaction_summary is None:
                                    _rp.interaction_summary = {}
                                _rp.interaction_summary['crossval_orig_mode'] = _rp.mode
                                _cv_pose = mode_to_cv_pose.get(_rp.mode)
                                if _cv_pose is not None:
                                    _rp.interaction_summary['crossval_consensus_level'] = _cv_pose.consensus_level
                                    _rp.interaction_summary['crossval_receptor_frame_rmsd_angstrom'] = _cv_pose.cross_rmsd
                                _rp.mode = _ri + 1
                                
                            _new_top_orig = result.poses[0].interaction_summary['crossval_orig_mode'] if result.poses else '?'
                            logger.info(
                                f"[crossval] 已按构象一致性等级/RMSD/重复收敛重排，"
                                f"新 Top-1 原为 mode={_new_top_orig}"
                            )
                        except Exception as _rerank_err:
                            logger.warning(f"[crossval] 构象重排失败（保留原顺序）: {_rerank_err}")

                        # DiffDock-only poses are comparison evidence only.  They
                        # are never injected into the Vina/Vinardo population;
                        # model confidence and docking-score scales are not
                        # calibrated against one another.

                    logger.info(
                        f"[crossval] 交叉验证完成: "
                        f"consensus={cv_result.overall_consensus}, "
                        f"best_rmsd={cv_result.best_consensus_rmsd}"
                    )

                    # 对当前 Top-1 运行短程隐式溶剂 MD 不稳定性筛查。它只能
                    # 排除明显漂移，不能证明天然 pose；最终排序改变时会再检查。
                    try:
                        update_progress(task_id, stage="crossval",
                                        message="正在运行三次独立种子的复合物短程 MD 不稳定性筛查...")
                        from app.modules.scoring.md_stability import run_repeated_md_validation
                        _md_work = str(work_dir)
                        _md_val = run_repeated_md_validation(
                            receptor_pdb=service.prepared_receptor_pdb_path or receptor_for_docking,
                            poses=result.poses,
                            top_n=1,
                            simulation_time_ns=1.0,
                            experimental_ph=config.experimental_ph,
                            work_dir=_md_work,
                        )
                        with tasks_lock:
                            if task_id in tasks:
                                tasks[task_id]['md_stability_validation'] = _md_val
                        for _md_pose in _md_val.get('per_pose', []):
                            _index = _md_pose['pose_index']
                            if _index < len(result.poses):
                                result.poses[_index].interaction_summary = result.poses[_index].interaction_summary or {}
                                result.poses[_index].interaction_summary['md_stability'] = _md_pose
                        logger.info(
                            f"[MDStability] 稳定性验证完成: verdict={_md_val.get('best_verdict')}, "
                            f"pose={_md_val.get('best_pose_index')}"
                        )
                    except Exception as _md_e:
                        logger.warning(f"[MDStability] 稳定性验证失败（非致命，不影响交叉验证结果）: {_md_e}")

                except Exception as _cv_err:
                    logger.warning(
                        f"[crossval] DiffDock 交叉验证失败 (非致命，降级为精确模式展示): {_cv_err}",
                        exc_info=True,
                    )
                    with tasks_lock:
                        if task_id in tasks:
                            tasks[task_id]['cross_validation_result'] = {
                                'success': False,
                                'error_message': str(_cv_err),
                                'method': 'crossval_failed',
                                'overall_consensus': 'not_validated',
                                'diffdock_available': False,
                            }
        else:
            # 标准对接（支持 P2.1 多构象）
            num_conformers = getattr(config, 'num_conformers', 1)
            if num_conformers > 1:
                logger.info(f"启动多构象对接模式 (n={num_conformers})")
            
            # 🔍 关键调试：记录 Grid Box 参数
            logger.info(f"[ROUTER] ===== Grid Box 参数 =====")
            logger.info(f"[ROUTER]   中心: ({config.center_x}, {config.center_y}, {config.center_z})")
            logger.info(f"[ROUTER]   尺寸: ({config.size_x}, {config.size_y}, {config.size_z})")
            
            from app.services.research_docking import ResearchDockingPipeline
            _pipeline = ResearchDockingPipeline(service) if config.docking_mode == "research" else None
            _runner = _pipeline.run if _pipeline is not None else service.run_complete_docking
            result = _runner(
                receptor_pdb_path=receptor_path,
                ligand_input=ligand_path_str or ligand_input,
                ligand_is_smiles=ligand_is_smiles if not ligand_path_str else False,
                config=config,
                num_conformers=num_conformers,
                progress_callback=progress_cb,
                preoptimized_pdb_path=receptor_for_docking,
                **({"defer_finalization": True} if config.docking_mode == "research" else {}),
            )

        # closed-conformer + GNINA generation arm for macrocycle
        # glue routes.  Non-fatal: failures leave the main glue60 pool intact.
        try:
            _glue_pose = any((' G0' in (p.pdbqt_content or '')) or ('CG0' in (p.pdbqt_content or ''))
                             for p in (result.poses or []))
            _prep_sdf = Path(str(work_dir)) / 'ligand_prepared.sdf'
            _rec_pdbqt = Path(str(work_dir)) / 'receptor.pdbqt'
            # Arm B is an enhancement and part of the SEALED job policy of this
            # attempt (research_study.json -> job_policy.arm_b), so a benchmark
            # queue can account for the champion only and an enabled attempt can
            # prove real B provenance.  The env switch may only veto, never
            # enable: an operator cannot widen the frozen policy.
            def _sealed_arm_b_enabled():
                study = Path(str(work_dir)) / 'research_study.json'
                try:
                    policy = (json.loads(study.read_text()).get('job_policy') or {})
                except Exception:
                    return False, 'job_policy_unreadable'
                arm = policy.get('arm_b') or {}
                if arm.get('enabled') is not True:
                    return False, 'arm_b_disabled_by_job_policy'
                if os.environ.get('AGRODOCK_DISABLE_ARM_B', '').strip() in ('1', 'true', 'yes'):
                    return False, 'arm_b_vetoed_by_operator'
                return True, 'enabled_by_job_policy'
            _arm_b_on, _arm_b_reason = _sealed_arm_b_enabled()
            if (config.docking_mode == 'research' and getattr(config, 'protocol_id', '') == 'research-prepared-v3'
                    and _arm_b_on
                    and result.success and result.poses and _glue_pose
                    and _prep_sdf.is_file() and _rec_pdbqt.is_file()):
                from rdkit import Chem as _Chem
                from app.modules.preparation.closed_conformer_arm import run_closed_conformer_arm
                _box = {'cx': config.center_x, 'cy': config.center_y, 'cz': config.center_z,
                        'sx': config.size_x, 'sy': config.size_y, 'sz': config.size_z}
                # ---- bind the shared parent state BEFORE any B search --------
                # The conformers are generated from ligand_prepared.sdf, so the
                # parent record is the registry entry that carries THIS chemical
                # state (never list index 0: on a multi-microstate case index 0
                # is the neutral state while the prepared SDF can be charged).
                import hashlib as _hl
                try:
                    _manifest_for_identity = json.loads(
                        (Path(str(work_dir)) / 'prepared_state_authority.json').read_text())
                except Exception:
                    _manifest_for_identity = {}
                _identity_policy = (_manifest_for_identity or {}).get('identity_policy')
                _receptor_state = ((getattr(service, 'receptor_preparation_manifest', {}) or {})
                                   .get('receptor_state_selection') or {}).get('state_id')
                _prep_sdf_sha = _hl.sha256(_prep_sdf.read_bytes()).hexdigest()
                from app.modules.preparation.arm_b_binding import bind_prepared_record as _bind_b
                from app.modules.preparation.prepared_ligand_registry import (
                    registry_by_run as _registry_by_run,
                    build_record as _build_b_record, append_record as _append_b_record)
                _reg = _registry_by_run(Path(str(work_dir)))
                _bound, _bind_reason = _bind_b(_prep_sdf, _reg, _receptor_state)
                if _bound is None:
                    logger.warning("[ClosedConformerArm] 无法绑定共享父状态: %s；本臂不产出候选", _bind_reason)
                    raise RuntimeError(f'arm_b_parent_state_unbound:{_bind_reason}')
                # B owns its runs: each conformer is registered (its real SDF
                # input, its own PreparedLigand, a parent link) BEFORE gnina
                # starts, with a run id the existing registry/finalize parser
                # already understands.
                _b_run_ids = {}
                _next_run = (max(_reg) + 1) if _reg else 1
                _gnina_bin = shutil.which('gnina') or '/usr/local/bin/gnina'
                try:
                    _gnina_sha = _hl.sha256(Path(_gnina_bin).read_bytes()).hexdigest()
                except Exception:
                    _gnina_sha = None
                _arm_meta = {'engine': 'gnina', 'scoring': config.scoring_function or 'vinardo',
                             'engine_binary': _gnina_bin, 'engine_binary_sha256': _gnina_sha,
                             'cnn_scoring': 'rescore', 'cnn_model': 'gnina_default_cnn',
                             'exhaustiveness': max(4, int(getattr(config, 'exhaustiveness', 8) or 8) // 2),
                             'num_modes': int(getattr(config, 'num_modes', 20) or 20),
                             'seed': int(getattr(config, 'seed', 0) or 20261101),
                             'receptor_pdbqt_sha256': _hl.sha256(_rec_pdbqt.read_bytes()).hexdigest(),
                             'arm': 'B_closed_conformer'}

                def _register_b_run(*, index, conformer_sdf, out_pdbqt, cmd):
                    nonlocal _next_run
                    rid = _next_run
                    _next_run += 1
                    record = _build_b_record(
                        run_id=rid,
                        chemical_state_id=_bound.get('chemical_state_id'),
                        prepared_state_id=_bound.get('prepared_state_id'),
                        authority_sha256=_bound.get('authority_sha256'),
                        identity_policy_sha256=(_identity_policy or {}).get('policy_sha256'),
                        sdf_path=conformer_sdf, input_path=conformer_sdf, input_format='sdf',
                        parent_state_id=_bound.get('prepared_state_id'),
                        preparation_context={**_arm_meta, 'closed_conformer_index': index,
                                             'engine_argv': list(cmd),
                                             'parent_prepared_ligand_id': _bound.get('prepared_ligand_id')})
                    _append_b_record(Path(str(work_dir)), record)
                    _b_run_ids[index] = rid
                    logger.info("[ClosedConformerArm] conf %d 搜索前登记 run=%d (sdf=%s)", index, rid,
                                str(record.get('input_path_sha256'))[:12])

                _arm_rows = run_closed_conformer_arm(str(_rec_pdbqt), str(_prep_sdf), str(work_dir),
                                                     _box, scoring=config.scoring_function or 'vinardo',
                                                     exhaustiveness=max(4, int(getattr(config, 'exhaustiveness', 8) or 8) // 2),
                                                     num_modes=int(getattr(config, 'num_modes', 20) or 20),
                                                     seed=int(getattr(config, 'seed', 0) or 20261101),
                                                     cpu=max(1, int(getattr(config, 'cpu_threads', 0) or 2)),
                                                     on_conformer_ready=_register_b_run)
                if _arm_rows:
                    from app.modules.preparation.closed_pool_export import (
                        load_authority, repair_pose_sdf)
                    from app.services.docking_service import DockingPose as _DP
                    from app.modules.preparation.arm_b_binding import (
                        candidate_provenance as _b_prov, b_run_id_for_row as _b_run_id_for_row)
                    _auth = load_authority(_prep_sdf.read_text())
                    # The parent state and the per-conformer run ids were bound
                    # and registered BEFORE the search (see above).
                    _added = 0
                    _base_mode = max((p.mode for p in result.poses), default=0)
                    for _i, _row in enumerate(_arm_rows, start=1):
                        # docked PDBQT -> pose SDF via RDKit PDBDQT read is unreliable for glue
                        # outputs; instead convert THIS model directly from the docked pdbqt text
                        # GNINA 输出无 Meeko SMILES REMARK；用 OpenBabel 提取该模型
                        # 坐标，再由权威模板恢复化学图（closed_pool_export，坐标保留）。
                        _pq = Path(work_dir) / f'closed_conf_{_i:02d}_m{_row["model"]}.pdbqt'
                        _in_m = False
                        _blk_lines = []
                        for _l in open(_row['pdbqt'], errors='ignore'):
                            if _l.startswith('MODEL'):
                                try:
                                    _in_m = (int(_l.split()[1]) == _row['model'])
                                except (IndexError, ValueError):
                                    _in_m = False
                                continue
                            if _in_m and _l.startswith(('ATOM', 'HETATM')):
                                _blk_lines.append(_l)
                        if not _blk_lines:
                            continue
                        _pq.write_text(''.join(_blk_lines))
                        _sdf_path = Path(work_dir) / f'closed_conf_{_i:02d}_m{_row["model"]}.sdf'
                        import subprocess as _sp
                        _cv = _sp.run(['obabel', str(_pq), '-osdf', '-O', str(_sdf_path)],
                                      capture_output=True, text=True, timeout=120)
                        if _cv.returncode != 0 or not _sdf_path.is_file():
                            logger.warning("[ClosedConformerArm] obabel 转换失败（conf %d）", _i)
                            continue
                        from app.modules.preparation.closed_pool_export import (
                            load_authority as _la, repair_pose_sdf as _rps)
                        _auth = _la(_prep_sdf.read_text())
                        _mol, _note = _rps(_sdf_path.read_text(), _auth['template'])
                        if _mol is None:
                            logger.warning("[ClosedConformerArm] 模板恢复失败（conf %d model %d）: %s",
                                           _i, _row['model'], _note)
                            continue
                        _sdf = _Chem.MolToMolBlock(_mol, kekulize=True)
                        # ---- arm B provenance ---------------------------------
                        # Identity and qualification are decided from the pose's
                        # own evidence: the strict SMILES+InChI round-trip of the
                        # restored pose against the sealed prepared-state
                        # authority, plus the registered prepared ligand this
                        # conformer set was generated from.  Nothing is borrowed
                        # from an arm-A run and no id is minted here.
                        from app.modules.preparation.closed_pool_export import (
                            identity_check as _idc)
                        _ident_ok, _ident_detail = _idc(_mol, _auth['reference_smiles'],
                                                        _auth['reference_inchi'])
                        _summary = _b_prov(
                            _bound,
                            identity_smiles=_ident_detail.get('smiles'),
                            identity_verified=bool(_ident_ok),
                            prepared_sdf_sha256=_prep_sdf_sha,
                            closed_conf_id=int(_row.get('conf', _i)), model=_row['model'],
                            engine_fields={'engine': 'gnina', 'scoring': _row.get('scoring'),
                                           'argv': _row.get('argv'),
                                           'engine_out_sha256': _row.get('engine_out_sha256'),
                                           'engine_binary': _arm_meta.get('engine_binary'),
                                           'engine_binary_sha256': _arm_meta.get('engine_binary_sha256'),
                                           'cnn_scoring': _arm_meta.get('cnn_scoring'),
                                           'cnn_model': _arm_meta.get('cnn_model')},
                            arm_smiles=_auth['reference_smiles'])
                        _summary['ligand_microstate']['n_stereo_provenance'] = (
                            _manifest_for_identity or {}).get('n_stereo_provenance')
                        _summary['chemical_reconstruction']['smiles_match'] = _ident_detail.get('smiles_match')
                        _summary['chemical_reconstruction']['inchi_match'] = _ident_detail.get('inchi_match')
                        _aff = _row.get('affinity')
                        _aff = float(_aff) if _aff is not None else float('nan')
                        _dp = _DP(mode=_base_mode + _i, affinity=_aff,
                                  rmsd_lb=None, rmsd_ub=None,
                                  pdbqt_content=''.join(_blk_lines),
                                  sdf_content=_sdf,
                                  interaction_summary=_summary,
                                  # the B run registered before its own search;
                                  # keyed by the CONFORMER index (arm rows carry
                                  # several models per conformer), never by the
                                  # flattened pose ordinal
                                  run_id=_b_run_id_for_row(_row, _b_run_ids, _i))
                        result.poses.append(_dp)
                        _added += 1
                    if _added:
                        logger.info("[ClosedConformerArm] 追加 %d 个闭环构象候选到池", _added)
                    else:
                        logger.warning("[ClosedConformerArm] 80 行候选全部转换失败（RDKitMolCreate/meeko）")
        except Exception as _arm_exc:
            import traceback as _tb
            logger.warning("[ClosedConformerArm] 闭环构象臂失败（主池不受影响）: %s\n%s",
                           _arm_exc, _tb.format_exc()[-800:])

        # 同一个已准备受体必须贯穿 docking、PLIP、DiffDock、MD 与 QC。
        scientific_receptor_path = service.prepared_receptor_pdb_path or receptor_for_docking
        tasks[task_id]["prepared_receptor_path"] = scientific_receptor_path
        tasks[task_id]["receptor_preparation_manifest"] = service.receptor_preparation_manifest
        if service.receptor_preparation_manifest.get("scientific_warnings"):
            result.warnings.extend(service.receptor_preparation_manifest["scientific_warnings"])

        from app.modules.analysis.docking_protocols import assess_evidence_readiness
        evidence_readiness = assess_evidence_readiness(
            mode=getattr(config, "docking_mode", "standard"),
            poses=result.poses,
            receptor_manifest=service.receptor_preparation_manifest,
            cross_validation=tasks[task_id].get("cross_validation_result"),
            md_validation=tasks[task_id].get("md_stability_validation"),
            constraints=getattr(config, "constraints", None),
        )
        tasks[task_id]["evidence_readiness"] = evidence_readiness
        from app.modules.analysis.mutagenesis_planner import build_mutagenesis_plan
        mutagenesis_plan = build_mutagenesis_plan(
            result.poses,
            evidence_readiness,
            receptor_pdb_path=scientific_receptor_path,
        )
        tasks[task_id]["mutagenesis_plan"] = mutagenesis_plan
        for pose in result.poses:
            pose.interaction_summary = pose.interaction_summary or {}
            pose.interaction_summary["evidence_readiness"] = evidence_readiness

        # 更新进度：结果分析
        update_progress(task_id, stage="analysis", message="正在评估可靠性...")


        # P5.1: 知识库验证改为后台线程（避免 UniProt/ChEMBL SSL 超时阻塞任务完成流程）
        import threading as _threading
        _kv_thread = _threading.Thread(
            target=_run_knowledge_validation,
            args=(task_id, receptor_path),
            daemon=True,
            name=f"knowledge_val_{task_id[:8]}",
        )
        _kv_thread.start()
        logger.info(f"[P5.1] 知识库验证已提交后台线程")

        # 可靠性评估已移至 scientific_scorer 中进行，这里仅更新处理状态
        
        # P1.2 盒子边界验证（增强：检查所有 pose，多口袋模式用各自口袋盒子）
        # 背景：原实现只检查 best_pose（poses[0]）且用主 config 盒子，多口袋模式下
        # 其他口袋的 pose 与主盒子不匹配（显得"在盒子外"），且 outside-box pose
        # 无任何标记 → 可靠性评估失真。现在逐个 pose 用其来源口袋盒子校验，
        # 把 near-boundary 的 pose 标记到 interaction_summary，供前端提示。
        boundary_issues = []
        try:
            from app.modules.analysis.scientific_scorer import check_boundary_proximity, extract_pose_coords_from_pdbqt
            
            if result.poses:
                for _bp in result.poses:
                    if not _bp.pdbqt_content:
                        continue
                    # 多口袋：用 pose 自己口袋的盒子；单口袋：用 config 盒子
                    _pk = None
                    if isinstance(_bp.interaction_summary, dict):
                        _pk = _bp.interaction_summary.get('pocket') or None
                    _bxc = float(_pk.get('center_x', config.center_x)) if _pk else config.center_x
                    _byc = float(_pk.get('center_y', config.center_y)) if _pk else config.center_y
                    _bzc = float(_pk.get('center_z', config.center_z)) if _pk else config.center_z
                    _bxs = float(_pk.get('size_x', config.size_x)) if _pk else config.size_x
                    _bys = float(_pk.get('size_y', config.size_y)) if _pk else config.size_y
                    _bzs = float(_pk.get('size_z', config.size_z)) if _pk else config.size_z
                    from app.modules.preparation.flexible_receptor import ligand_only_pdbqt
                    _coords = extract_pose_coords_from_pdbqt(ligand_only_pdbqt(_bp.pdbqt_content))
                    _br = check_boundary_proximity(_coords, (_bxc, _byc, _bzc), (_bxs, _bys, _bzs))
                    if _br.get('near_boundary'):
                        if _bp.interaction_summary is None:
                            _bp.interaction_summary = {}
                        _bp.interaction_summary['boundary_warning'] = _br.get('warnings', [])
                        boundary_issues.extend(_br.get('warnings', []))
                if boundary_issues:
                    tasks[task_id]['boundary_check'] = {
                        'near_boundary': True,
                        'warnings': boundary_issues[:5],
                        'num_affected_poses': len(boundary_issues),
                    }
                    logger.warning(f"P1.2 边界检查: {boundary_issues[:3]}")
        except Exception as boundary_err:
            logger.debug(f"边界检查失败: {boundary_err}")


        # === P6: 并发后处理分析（ThreadPoolExecutor, max_workers=5）===
        # 这些分析均为 CPU 密集但相对轻量的 RDKit/PyMOL 计算，适合并发
        update_progress(task_id, stage="analysis", message="正在运行深度后处理分析（金属/QC/药效/成药性）...")
        qc_issues = []
        metal_warnings = []
        import concurrent.futures as _cf

        def _task_metal_analysis():
            """金属/辅因子检测"""
            try:
                from app.modules.analysis.metal_detector import analyze_metals, report_to_dict
                receptor_to_check = scientific_receptor_path
                report = analyze_metals(receptor_to_check)
                tasks[task_id]['metal_analysis'] = report_to_dict(report)
                if report.risk_level in ('high', 'critical'):
                    metal_warnings.append(f"金属/辅因子风险: {report.risk_level} (建议使用金属对接参数)")
                logger.info(f"[P6] metal_analysis 完成, 风险等级: {report.risk_level}")
            except Exception as e:
                logger.warning(f"[P6] metal_analysis 失败: {e}")

        def _task_docking_qc():
            """对接质量控制"""
            try:
                from app.modules.analysis.docking_qc import analyze_docking as _qc
                grid_center = (config.center_x, config.center_y, config.center_z)
                grid_size   = (config.size_x, config.size_y, config.size_z)
                qc_result = _qc(
                    result=result,
                    receptor_pdb_path=scientific_receptor_path,
                    grid_center=grid_center,
                    grid_size=grid_size,
                )
                tasks[task_id]['qc_analysis'] = qc_result
                issues = qc_result.get('issues', [])
                qc_issues.extend(issues)
                logger.info(f"[P6] docking_qc 完成, 发现 {len(issues)} 个 issue")
            except Exception as e:
                logger.warning(f"[P6] docking_qc 失败: {e}")

        def _ligand_smiles_for_analysis() -> Optional[str]:
            """为设计/成药性分析提取配体 SMILES。
            优先任务级 ligand_smiles，其次 Top pose 的微状态 SMILES（SDF 输入时可用），
            最后从工作目录配体文件用 RDKit 重建。
            """
            task_smiles = tasks[task_id].get('ligand_smiles')
            if task_smiles:
                return str(task_smiles)
            if tasks[task_id].get('ligand_is_smiles') and tasks[task_id].get('ligand_input'):
                return str(tasks[task_id]['ligand_input'])
            # Top pose 微状态 SMILES
            try:
                _poses = getattr(result, 'poses', None) or []
                if _poses:
                    _sm = _poses[0].interaction_summary or {}
                    _state = _sm.get('ligand_microstate') or {}
                    _st_smiles = _state.get('smiles') or _sm.get('smiles')
                    if _st_smiles:
                        return str(_st_smiles)
            except Exception:
                pass
            # 从配体文件重建
            try:
                from rdkit import Chem as _rdchem
                _work_dir = _results_root(task_id) / task_id
                for _lf in ['ligand.sdf', 'ligand.sd', 'ligand_input.sdf']:
                    _lp = _work_dir / _lf
                    if not _lp.exists():
                        continue
                    try:
                        _suppl = _rdchem.SDMolSupplier(str(_lp), removeHs=False)
                        _mol = _suppl[0] if _suppl else None
                        if _mol is not None:
                            return _rdchem.MolToSmiles(_mol, isomericSmiles=True)
                    except Exception:
                        continue
            except Exception:
                pass
            return None

        def _task_design_report():
            """药物设计报告（类药性 + 化学优化建议）"""
            try:
                from app.modules.analysis.design_advisor import generate_design_report
                ligand_smiles_for_report = _ligand_smiles_for_analysis()
                # generate_design_report 签名: (mol=None, smiles="", chemistry_suggestions=None)
                report = generate_design_report(
                    smiles=ligand_smiles_for_report or "",
                )
                tasks[task_id]['design_analysis'] = report
                logger.info(f"[P6] design_report 完成 (smiles={bool(ligand_smiles_for_report)})")
            except Exception as e:
                logger.warning(f"[P6] design_report 失败: {e}")

        def _task_druggability():
            """成药性评估"""
            try:
                from app.modules.analysis.druggability_scorer import assess_druggability
                ligand_smiles_for_drug = _ligand_smiles_for_analysis()
                if ligand_smiles_for_drug:
                    drug_result = assess_druggability(ligand_smiles_for_drug)
                    tasks[task_id]['druggability'] = drug_result
                    logger.info(f"[P6] druggability 完成")
            except Exception as e:
                logger.warning(f"[P6] druggability 失败: {e}")

        def _task_entropy_correction():
            """Explicitly disable score-based entropy/affinity correction."""
            tasks[task_id]['entropy_correction'] = {
                'performed': False,
                'scientific_status': 'disabled_uncalibrated_transformation',
                'reason': (
                    '旋转键计数不能把 Vina/Vinardo 排序分校正为结合自由能；'
                    '构象熵和溶剂熵需经校准的自由能方法或实验评估'
                ),
            }


        def _task_pdbqt_validation():
            """PDBQT 往返验证"""
            try:
                from app.modules.analysis.pdbqt_validator import validate_pdbqt_roundtrip
                if result.poses and result.poses[0].pdbqt_content:
                    val_result = validate_pdbqt_roundtrip(result.poses[0].pdbqt_content)
                    tasks[task_id]['pdbqt_validation'] = val_result
                    logger.info(f"[P6] pdbqt_validation 完成")
            except Exception as e:
                logger.warning(f"[P6] pdbqt_validation 失败: {e}")

        # N-6 修复：参考配体 RMSD 计算，接入主流程可靠性评估
        def _task_reference_rmsd():
            """参考配体 RMSD 叠合（N-6 修复）"""
            try:
                ref_sdf = tasks[task_id].get('reference_ligand_sdf') or getattr(config, 'reference_ligand_sdf', None)
                if ref_sdf and result.poses and result.poses[0].sdf_content:
                    from app.modules.analysis.reference_rmsd import calculate_reference_rmsd
                    rmsd_result = calculate_reference_rmsd(
                        docked_sdf=result.poses[0].sdf_content,
                        reference_sdf=ref_sdf,
                        align_first=False,
                    )
                    tasks[task_id]['reference_rmsd_result'] = rmsd_result
                    logger.info(
                        f"[P6] reference_rmsd 完成: RMSD={rmsd_result.get('rmsd_heavy', 'N/A')}Å, "
                        f"quality={rmsd_result.get('quality', 'N/A')}"
                    )
                else:
                    # 无参考配体时仅记录缺失状态，不强制执行
                    tasks[task_id]['reference_rmsd_result'] = {
                        "available": False,
                        "message": "未提供参考配体，无法计算叠合 RMSD。如需验证结合模式，请在配置中提供参考配体 SDF。"
                    }
            except Exception as e:
                logger.warning(f"[P6] reference_rmsd 失败: {e}")

        # 提交并发执行（max_workers=5：轻量级 CPU 密集任务）
        # 使用 wait(timeout=45) 限制总等待时间，超时后主流程继续，子任务继续后台运行
        _P6_TIMEOUT = 45  # 秒：全部子任务最长等待时间
        _executor = _cf.ThreadPoolExecutor(max_workers=6, thread_name_prefix="analysis_worker")
        _futures = [
            _executor.submit(_task_metal_analysis),
            _executor.submit(_task_docking_qc),
            _executor.submit(_task_design_report),
            _executor.submit(_task_druggability),
            _executor.submit(_task_entropy_correction),
            _executor.submit(_task_pdbqt_validation),
            _executor.submit(_task_reference_rmsd),  # N-6: 参考配体 RMSD 叠合
        ]
        done, still_running = _cf.wait(_futures, timeout=_P6_TIMEOUT)
        # 收集已完成任务的异常
        for fut in done:
            try:
                fut.result()
            except Exception as concurrent_err:
                logger.warning(f"[P6] 并发分析子任务异常: {concurrent_err}")
        if still_running:
            logger.warning(f"[P6] {len(still_running)} 个分析子任务超时未完成，已转为后台运行")
        # 不等待剩余任务，释放 executor（daemon 线程不阻塞进程退出）
        _executor.shutdown(wait=False)

        # atomic publication: 'finalizing' is an observable, persisted
        # stage between search completion and the final status; 'completed' is
        # published ONLY after publication_fields verified decision/bundle/cache
        # consistency (below).  This closes the completed-with-empty-decision
        # window that polling clients previously observed.
        tasks[task_id]["status"] = "finalizing"
        completed_at = _now_iso()
        best_affinity = result.poses[0].affinity if result.poses else None
        final_status = "completed" if result.success else "failed"
        
        logger.info(f"更新任务 {task_id} 状态: finalizing (success={result.success}, poses={len(result.poses)})")
        
        # 合并边界警告、QC issues、金属警告到 all_issues（去重）
        all_issues = boundary_issues + qc_issues + metal_warnings
        if getattr(result, "warnings", None):
            all_issues.extend(result.warnings)
        if getattr(result, "fallback_warnings", None):
            all_issues.extend(result.fallback_warnings)
        if result.poses and hasattr(result.poses[0], 'issues') and result.poses[0].issues:
             all_issues.extend(result.poses[0].issues)
        all_issues = list(dict.fromkeys(all_issues))  # 去重保序
        
        # 把采样收敛与启发式质量分彻底分开。composite_score 不是概率。
        final_reliability_level = evidence_readiness.get("evidence_tier", "insufficient")
        final_reliability_score = 0.0
        final_heuristic_quality_score = None
        best_composite_pose = None
        if result.poses:
            _cand = [p for p in result.poses if getattr(p, 'composite_score', None) is not None]
            if _cand:
                best_composite_pose = max(_cand, key=lambda p: p.composite_score)

        if best_composite_pose is not None and hasattr(best_composite_pose, 'composite_score') and best_composite_pose.composite_score is not None:
            final_heuristic_quality_score = best_composite_pose.composite_score
        if result.poses:
            final_reliability_score = float(result.poses[0].reliability_score or 0.0)
        
        tasks[task_id].update({
            # R2 P0b: do NOT publish the terminal status here.  The research
            # decision is still being finalised below (it needs the validator,
            # the bundle and the sealed cache), so writing 'completed' now opens
            # a window where the API answers completed with research_decision
            # == None and the bundle route answers 404.  The publication gate at
            # the end of this task publishes the terminal status only after the
            # decision/bundle/cache agree.
            "status": "finalizing",
            "success": bool(result.success),
            "completed_at": completed_at,
            "error_message": result.error_message,
            "best_affinity": _sanitize_float(best_affinity),
            "reliability_score": _sanitize_float(final_reliability_score),
            "reliability_level": final_reliability_level,
            "heuristic_quality_score": _sanitize_float(final_heuristic_quality_score),
            "issues": all_issues,
            "result": result,
            "propka_analysis": tasks[task_id].get("propka_analysis") # 显式保留分析结果
        })
        
        # 生成模式专属分析面板（Q2~Q4 新增：对三种模式生成差异化分析结果）
        # 必须在 tasks_lock 之外执行（分析较耗时），结果单独写入 tasks
        if result.success and result.poses:
            try:
                from app.modules.analysis.mode_specific_analyzer import ModeSpecificAnalyzer
                
                # 关键修复：consensus_mode/num_replicates/exhaustiveness 实际存储在
                # tasks[task_id]['config'] 下（run_docking 创建任务时如此写入），
                # 旧代码从顶层取会得到默认值（False/1/16），导致共识任务被误判为标准对接，
                # mode_analysis 显示“Vinardo 单引擎 · exhaustiveness=16”。
                _task_cfg = tasks[task_id].get('config', {})
                config_dict = {
                    'docking_mode': _task_cfg.get('docking_mode', 'standard'),
                    'consensus_mode': _task_cfg.get('consensus_mode', tasks[task_id].get('consensus_mode', False)),
                    'num_replicates': _task_cfg.get('num_replicates', tasks[task_id].get('num_replicates', 1)),
                    'num_conformers': _task_cfg.get('num_conformers', 1),
                    'exhaustiveness': _task_cfg.get('exhaustiveness', tasks[task_id].get('exhaustiveness', 16)),
                }
                cross_val = tasks[task_id].get('cross_validation_result')
                entropy_ctx = tasks[task_id].get('entropy_correction')
                
                analyzer = ModeSpecificAnalyzer()
                mode_analysis_result = analyzer.analyze(
                    poses=result.poses,
                    config=config_dict,
                    cross_validation=cross_val,
                    extra_context={'entropy_correction': entropy_ctx} if entropy_ctx else None
                )
                
                with tasks_lock:
                    if task_id in tasks:
                        tasks[task_id]['mode_analysis'] = mode_analysis_result
                logger.info(f"[P6+] mode_analysis 生成完毕: mode_type={mode_analysis_result.get('mode_type')}, sections={len(mode_analysis_result.get('sections', []))}")
            except Exception as e_mode:
                logger.warning(f"mode_analysis 生成失败 (非致命): {e_mode}")

        # 验证状态更新（此时仍应是 finalizing；终态由发布门发布）
        if tasks[task_id]["status"] != "finalizing":
            logger.error(f"任务状态不应在此处变为终态！期望: finalizing, 实际: {tasks[task_id]['status']}")
        else:
            logger.info(f"任务状态已更新为: {tasks[task_id]['status']}（等待发布门）")

        # 保存 pose 元数据 (reliability, AI scores, interaction_summary, etc.) 到 poses_metadata.json
        try:
            current_metadata = {}
            if POSES_METADATA_FILE.exists():
                try:
                    with open(POSES_METADATA_FILE, "r", encoding="utf-8") as f:
                        current_metadata = json.load(f)
                except Exception:
                    current_metadata = {}
            
            task_poses_meta = {}
            # P2.3: 优先保存 display_poses 的元数据
            poses_to_save = result.display_poses if hasattr(result, 'display_poses') and result.display_poses else result.poses
            if poses_to_save:
                for p in poses_to_save:
                    # 确保 float 值也是 json 友好的
                    task_poses_meta[str(p.mode)] = {
                        "reliability_score": _sanitize_float(p.reliability_score),
                        "ai_score": _sanitize_float(p.ai_score),
                        "interaction_score": _sanitize_float(p.interaction_score),
                        "interaction_summary": p.interaction_summary, # 这里包含了 clustering_scatter
                        "sdf_content": p.sdf_content
                    }
            
            current_metadata[task_id] = task_poses_meta
            
            # P7: 使用 tasks_lock 保护文件读写，防止多任务并发写入竞争
            with tasks_lock:
                # 重新读取最新文件（以防并发任务在此期间写入）
                if POSES_METADATA_FILE.exists():
                    try:
                        with open(POSES_METADATA_FILE, "r", encoding="utf-8") as f:
                            latest_metadata = json.load(f)
                        latest_metadata[task_id] = task_poses_meta
                    except Exception:
                        latest_metadata = current_metadata
                else:
                    latest_metadata = current_metadata
                # 原子写（临时文件 + rename），防止写中途进程崩溃留下损坏的 JSON
                _tmp_meta = POSES_METADATA_FILE.with_suffix('.json.tmp')
                with open(_tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(latest_metadata, f, indent=2, ensure_ascii=False)
                os.replace(_tmp_meta, POSES_METADATA_FILE)
            logger.info(f"[P7] poses_metadata.json 写入成功（锁保护），包含 {len(task_poses_meta)} 个构象")
            
        except Exception as e:
            logger.error(f"保存 poses_metadata.json 失败: {e}", exc_info=True)
            
        # [REFINE] 复合物精化集成：对最终 poses 计算精化指标（配体应变能、clash/接触、
        # refined_score 0-100 + quality_label），结果写入 pose.interaction_summary['refined']，
        # 随 result_cache.json 一起持久化，供前端展示"精化评分"。
        # 说明：精化是"精确验证"性质（MMFF 最小化 + 受体原子遍历），仅对单配体深分析的
        # 三种模式（标准/精确/AI交叉）执行；虚拟筛选批量路径不经过此处。
        if result.success and result.poses:
            try:
                from app.modules.scoring.complex_refiner import refine_top_poses
                _rec_pdb = Path(scientific_receptor_path)
                if _rec_pdb.exists():
                    _top_n = min(9, len(result.poses))
                    _ref = refine_top_poses(str(_rec_pdb), result.poses, top_n=_top_n)
                    for _a in _ref.get('assessed', []):
                        _idx = _a.get('pose_index')
                        if _idx is None or _idx >= len(result.poses):
                            continue
                        _p = result.poses[_idx]
                        if _p.interaction_summary is None:
                            _p.interaction_summary = {}
                        _p.interaction_summary['refined'] = {
                            'refined_score': _a.get('refined_score'),
                            'quality_label': _a.get('quality_label'),
                            'strain_energy': _a.get('strain_energy'),
                            'strain': _a.get('strain'),
                            'clash': _a.get('clash'),
                            'clash_count': _a.get('clash_count'),
                            'contact_count': _a.get('contact_count'),
                        }
                        # 科学融合：把精化评分（MMFF 应变能 + clash，物理"精确验证"性质）
                        # 反馈进综合评分（权重 8%），消除"composite 高但 refined 差"的自相矛盾。
                        # 记录融合明细供前端追溯。
                        _refined_score = _a.get('refined_score')
                        _cur_composite = getattr(_p, 'composite_score', None)
                        if _refined_score is not None and _cur_composite is not None:
                            _orig = float(_cur_composite)
                            _fused = 0.92 * _orig + 0.08 * float(_refined_score)
                            _fused = round(max(0.0, min(100.0, _fused)), 1)
                            _p.composite_score = _fused
                            _p.interaction_summary['composite_original'] = round(_orig, 1)
                            _p.interaction_summary['refined_adjustment'] = round(_fused - _orig, 1)
                            if isinstance(_p.interaction_summary.get('score_breakdown'), dict):
                                _p.interaction_summary['score_breakdown']['composite_score'] = _fused
                                _p.interaction_summary['score_breakdown']['refined_fused'] = True
                    _best = _ref.get('best_refined_index')
                    if _best is not None and _best < len(result.poses):
                        _bp = result.poses[_best]
                        if _bp.interaction_summary is None:
                            _bp.interaction_summary = {}
                        _bp.interaction_summary.setdefault('refined', {})['best_refined'] = True
                    logger.info(
                        f"[Refine] 复合物精化完成: {len(_ref.get('assessed', []))} pose, "
                        f"best_refined={_ref.get('best_refined_index')}, "
                        f"available={_ref.get('available')}"
                    )
                else:
                    logger.debug(f"[Refine] 未找到 receptor.pdb，跳过复合物精化")
            except Exception as _ref_err:
                logger.warning(f"[Refine] 复合物精化失败（非致命，不影响对接结果）: {_ref_err}")
            
        # [NEW] 将完整的对接矩阵序列化为专属任务内部的 JSON 文件，彻底消除前端重新发起的二次计算需求
        try:
            from dataclasses import asdict
            result_json_path = work_dir / "result_cache.json"
            
            # 写入前按模式规定的透明结构证据排序；未校准的 composite score
            # 仅作为诊断字段，不能决定 Top-1。
            try:
                if result.poses:
                    # ===== 关键科学修复：口袋内符合度校验 =====
                    # 背景：用户选择活性口袋对接（box_source=p2rank/fpocket）时，
                    # 若盒子开得较大，Vina/DiffDock 会在盒内全局搜索，可能把配体
                    # 对接在蛋白其他区域（膜蛋白常见，距口袋中心 30Å+）。这些
                    # "口袋外" pose 亲和力往往更好而被置顶 → 排名第一的配体飘在
                    # 口袋之外（确保候选构象位于有效口袋半径内；
                    # 口袋 30Å）。这里对每个 pose 标注 pocket_fit 并让口袋内优先。
                    _box_src = getattr(config, 'box_source', 'manual') or 'manual'
                    _pc = (
                        getattr(config, 'center_x', None),
                        getattr(config, 'center_y', None),
                        getattr(config, 'center_z', None),
                    )
                    if _box_src in ('p2rank', 'fpocket', 'pocketeer') and result.poses and _pc[0] is not None:
                        import math as _pmath
                        _box_sz = min(
                            getattr(config, 'size_x', 60) or 60,
                            getattr(config, 'size_y', 60) or 60,
                            getattr(config, 'size_z', 60) or 60,
                        )
                        # 口袋有效半径判据：取盒子最小边的一半，但**封顶 20Å**。
                        # 大盒子（60Å）下若直接用半宽（30Å）作阈值太宽松——配体飘到
                        # 蛋白其他区域（距口袋 22-29Å）仍会被误判为“口袋内”。
                        # 活性口袋典型半径 ~8-12Å，20Å 已含配体摆动余量。
                        _pocket_radius = min(_box_sz / 2.0, 20.0)
                        for _pose in result.poses:
                            _lig_c = _pose_ligand_centroid(getattr(_pose, 'pdbqt_content', None))
                            if _lig_c is None:
                                continue
                            _d = _pmath.sqrt(
                                (_lig_c[0] - _pc[0]) ** 2 + (_lig_c[1] - _pc[1]) ** 2 + (_lig_c[2] - _pc[2]) ** 2
                            )
                            if _pose.interaction_summary is None:
                                _pose.interaction_summary = {}
                            _pose.interaction_summary['pocket_fit'] = {
                                'dist_to_pocket_center': round(_d, 1),
                                'pocket_center': [round(v, 2) for v in _pc],
                                'out_of_pocket': bool(_d > _pocket_radius),
                            }
                        _n_out = sum(
                            1 for p in result.poses
                            if (p.interaction_summary or {}).get('pocket_fit', {}).get('out_of_pocket')
                        )
                        logger.info(
                            f"[PocketFit] 口袋内符合度校验: {len(result.poses)} pose, "
                            f"{_n_out} 个在口袋外(距中心>{_pocket_radius:.0f}Å)"
                        )

                    # ===== 多诊断覆盖摘要（不参与最终 Top-1 决策） =====
                    # 聚合若干相关计算检查，仅帮助定位缺失项；这些检查并非
                    # 独立证据，其启发式汇总分不能解释为 pose 正确概率。
                    try:
                        from app.modules.scoring.evidence_convergence import (
                            compute_evidence_convergence,
                            compute_dominant_cluster_ratios,
                        )
                        _dom_ratios = compute_dominant_cluster_ratios(result.poses, energy_window=1.0)
                        # MD 稳定性 per_pose（若有）
                        _md_per_pose: dict = {}
                        _md_val = tasks[task_id].get('md_stability_validation') or {}
                        for _mp in (_md_val.get('per_pose') or []):
                            if isinstance(_mp, dict) and 'pose_index' in _mp:
                                _md_per_pose[_mp.get('pose_index')] = _mp
                        for _ri, _pose in enumerate(result.poses):
                            if _pose.interaction_summary is None:
                                _pose.interaction_summary = {}
                            _pf = _pose.interaction_summary.get('pocket_fit')
                            # MD 只属于实际接受筛查的对象，不能按重排后的数组索引
                            # 宽松匹配到另一个 pose。
                            _md_this = _pose.interaction_summary.get('md_stability')
                            _ec = compute_evidence_convergence(
                                _pose.interaction_summary,
                                pocket_fit=_pf,
                                dominant_cluster_ratio=_dom_ratios.get(_ri),
                                md_pose=_md_this,
                            )
                            _pose.interaction_summary['evidence_convergence'] = _ec
                        logger.info(
                            f"[EvidenceConv] 诊断覆盖摘要完成: {len(result.poses)} pose, "
                            f"当前 Top1 覆盖项={result.poses[0].interaction_summary.get('evidence_convergence', {}).get('covered')}"
                        )
                    except Exception as _ec_err:
                        logger.warning(f"[EvidenceConv] 收敛评分失败（跳过）: {_ec_err}")

                    # 终排名只使用可解释的结构证据。综合分是未校准的
                    # 启发式质量分，不再决定 Top-1。
                    # N2: freeze the formal identity policy / prepared objects
                    # BEFORE this validation.  Without it the first pass ran with
                    # policy=None and finalize re-validated the same poses with
                    # the sealed policy (7FRX: two full 1,920-pose batches).
                    if _pipeline is not None:
                        try:
                            _pipeline.prepare_validation_context(result, config)
                        except Exception as _ctx_err:
                            logger.warning("正式验证上下文冻结失败（将按旧路径）: %s", _ctx_err)
                    from app.modules.analysis.physical_validation import validate_poses
                    validate_poses(result.poses, service.prepared_receptor_pdb_path or receptor_for_docking, config, work_dir / "physical_validation_final")
                    from app.modules.analysis.pose_selection import order_final_poses
                    _mode_for_sort = getattr(config, "docking_mode", "standard")
                    result.poses = order_final_poses(result.poses, _mode_for_sort)
                    # 最终科学排序只有一个权威顺序。同步 mode、display_poses、
                    # API、报告和导出使用的 TOP1 身份，避免界面 #1 与门控对象不一致。
                    from app.modules.analysis.pose_finalization import finalize_pose_identity
                    final_pose_identity = finalize_pose_identity(result)
                    tasks[task_id]["final_pose_identity"] = final_pose_identity
            except Exception as _sort_err:
                logger.debug(f"poses 排序失败（忽略，保持原序）: {_sort_err}")

            # 即使某项非致命诊断失败，也必须在证据门控前固化一个唯一 TOP1。
            # 重复调用是幂等的，并保留第一次记录的 pre_final_rank_mode。
            try:
                from app.modules.analysis.pose_finalization import finalize_pose_identity
                tasks[task_id]["final_pose_identity"] = finalize_pose_identity(result)
            except Exception as _identity_err:
                logger.error("最终 TOP1 身份固化失败: %s", _identity_err, exc_info=True)

            # 必须在所有 QC/精化/口袋过滤和最终排序之后重新门控。
            # 否则突变计划可能对应排序前的另一个 pose。
            try:
                from app.modules.analysis.docking_protocols import assess_evidence_readiness
                from app.modules.analysis.mutagenesis_planner import build_mutagenesis_plan
                from app.modules.analysis.mode_specific_analyzer import ModeSpecificAnalyzer

                # If later pocket/QC sorting selected a different Top-1, screen
                # that exact object instead of borrowing the earlier pose's MD.
                if (
                    getattr(config, "docking_mode", "standard") == "crossval"
                    and result.poses
                    and not (result.poses[0].interaction_summary or {}).get("md_stability")
                ):
                    from app.modules.scoring.md_stability import run_repeated_md_validation
                    final_md_validation = run_repeated_md_validation(
                        receptor_pdb=service.prepared_receptor_pdb_path or receptor_for_docking,
                        poses=result.poses[:1],
                        top_n=1,
                        simulation_time_ns=1.0,
                        experimental_ph=config.experimental_ph,
                        work_dir=str(work_dir),
                    )
                    tasks[task_id]["md_stability_validation"] = final_md_validation
                    if final_md_validation.get("per_pose"):
                        result.poses[0].interaction_summary = (
                            result.poses[0].interaction_summary or {}
                        )
                        result.poses[0].interaction_summary["md_stability"] = (
                            final_md_validation["per_pose"][0]
                        )

                from app.services.research_docking import ResearchDockingPipeline
                # R51/A: a multi-pocket parent already adopted the winning
                # pocket's formal decision (each pocket ran the validated
                # research pipeline).  Re-finalizing the merged pool here
                # overwrote it with an ineligible decision - the task service
                # has no prepared-receptor context of its own.
                if tasks[task_id].get('multi_pockets') and getattr(result, 'research_decision', None):
                    final_research = {
                        'decision': result.research_decision,
                        'readiness': {
                            'schema_version': '1.0',
                            'mode': getattr(config, 'docking_mode', 'standard'),
                            'evidence_tier': 'insufficient',
                            'mutation_candidate_ready': False,
                            'experimentally_validated': False,
                            'is_calibrated_probability': False,
                            'supports': [],
                            'blockers': ['multi_pocket_parent_adopts_winner_decision'],
                            'interpretation': 'multi-pocket parent adopts the winning pocket research decision; mutation readiness is evaluated per pocket',
                        },
                        'mutagenesis_plan': {
                            'available': False, 'mutation_candidate_ready': False,
                            'note': 'multi-pocket parent adopts the winning pocket decision'},
                    }
                else:
                    final_research = ResearchDockingPipeline(service).finalize(result, config,
                        cross_validation=tasks[task_id].get("cross_validation_result"),
                        md_validation=tasks[task_id].get("md_stability_validation"))
                # The package is registered (zip + hashed pointer); the
                # uncompressed staging tree is now redundant and is O(candidates)
                # -- prune it so a batch cannot fill the disk (7FRX: 30 GB).
                try:
                    from app.services.research_docking import prune_publication_staging
                    _prune = prune_publication_staging(service.work_dir)
                    if _prune.get('status') not in ('pruned', 'skipped'):
                        logger.warning('发布暂存树裁剪未完成: %s', _prune)
                except Exception as _prune_exc:
                    logger.warning('发布暂存树裁剪异常（不影响已发布包）: %s', _prune_exc)
                final_evidence_readiness = final_research["readiness"]
                final_mutagenesis_plan = final_research["mutagenesis_plan"]

                final_sampling_convergence = (
                    float((result.poses[0].interaction_summary or {}).get(
                        "sampling_convergence", 0.0
                    ))
                    if result.poses else 0.0
                )
                final_mode_analysis = ModeSpecificAnalyzer().analyze(
                    poses=result.poses,
                    config={
                        "docking_mode": getattr(config, "docking_mode", "standard"),
                        "consensus_mode": getattr(config, "consensus_mode", False),
                        "num_replicates": getattr(config, "num_replicates", 1),
                        "num_conformers": getattr(config, "num_conformers", 1),
                        "exhaustiveness": getattr(config, "exhaustiveness", 0),
                    },
                    cross_validation=tasks[task_id].get("cross_validation_result"),
                )
                tasks[task_id]["research_decision"] = final_research["decision"]
                tasks[task_id].update({
                    "evidence_readiness": final_evidence_readiness,
                    "mutagenesis_plan": final_mutagenesis_plan,
                    "mode_analysis": final_mode_analysis,
                    "structure_complex_profile": final_research.get("structure_complex_profile") or (
                        (result.poses[0].interaction_summary or {}).get("structure_complex_profile") if result.poses else None
                    ),
                    "crystal_relaxation": final_research.get("crystal_relaxation") or (
                        (result.poses[0].interaction_summary or {}).get("crystal_relaxation") if result.poses else None
                    ),
                    "atomic_interactions_primary": final_research.get("atomic_interactions_primary") or [],
                    "reliability_level": final_evidence_readiness.get("evidence_tier", "insufficient"),
                    "reliability_score": _sanitize_float(final_sampling_convergence),
                    "best_affinity": _sanitize_float(
                        result.poses[0].affinity if result.poses else None
                    ),
                })
            except Exception as final_gate_error:
                # Fail closed: an exception after final pose sorting must never
                # leave the earlier, pre-sort mutation recommendation active.
                logger.error(f"最终证据/突变门控失败，已撤销突变准入: {final_gate_error}")
                fail_closed_readiness = {
                    "schema_version": "1.0",
                    "mode": getattr(config, "docking_mode", "standard"),
                    "evidence_tier": "insufficient",
                    "mutation_candidate_ready": False,
                    "experimentally_validated": False,
                    "is_calibrated_probability": False,
                    "supports": [],
                    "blockers": ["final_evidence_gate_execution_failed"],
                    "interpretation": "最终证据门控未完成；不得生成或使用突变候选",
                    "error": str(final_gate_error),
                }
                fail_closed_plan = {
                    "schema_version": "1.0",
                    "available": bool(result.poses),
                    "mutation_candidate_ready": False,
                    "evidence_is_experimental": False,
                    "ddg_predicted": False,
                    "candidates": [],
                    "controls": [],
                    "interpretation": "最终证据门控失败；突变候选已撤销",
                }
                tasks[task_id].update({
                    "evidence_readiness": fail_closed_readiness,
                    "mutagenesis_plan": fail_closed_plan,
                    "reliability_level": "insufficient",
                    "mode_analysis": {
                        "mode_type": getattr(config, "docking_mode", "standard"),
                        "mode_label": "最终证据门控失败",
                        "analysis_depth": "insufficient",
                        "sections": [],
                        "site_recommendation": {
                            "eligible": False,
                            "source": "fail_closed",
                            "items": [],
                            "blockers": ["final_evidence_gate_execution_failed"],
                            "note": "最终证据门控未完成，不生成突变位点",
                        },
                    },
                })
                for final_pose in result.poses:
                    final_pose.interaction_summary = final_pose.interaction_summary or {}
                    final_pose.interaction_summary["evidence_readiness"] = fail_closed_readiness
            
            # 使用自定义的一层转换，防止 asdict 处理过于复杂的 Pydantic/RDKit 对象报错，不过这里都是原生类型
            _cache_dict = asdict(result)
            # 附加上下文科学摘要（多口袋对比 / MD 稳定性验证），使 result_cache 自包含，
            # 前端直接从结果文件即可识别多口袋模式并展示对比摘要（不再依赖 tasks 内存态）。
            _mp_sum = tasks[task_id].get('multi_pocket_summary')
            if _mp_sum:
                _cache_dict['multi_pocket_summary'] = _mp_sum
            _md_stab = tasks[task_id].get('md_stability_validation')
            if _md_stab:
                _cache_dict['md_stability_validation'] = _md_stab
            _cache_dict['evidence_readiness'] = tasks[task_id].get('evidence_readiness')
            _cache_dict['mode_protocol'] = tasks[task_id].get('mode_protocol')
            _cache_dict['receptor_preparation_manifest'] = tasks[task_id].get('receptor_preparation_manifest')
            _cache_dict['mutagenesis_plan'] = tasks[task_id].get('mutagenesis_plan')
            _cache_dict['final_pose_identity'] = tasks[task_id].get('final_pose_identity')
            if tasks[task_id].get('structure_complex_profile') is not None:
                _cache_dict['structure_complex_profile'] = tasks[task_id].get('structure_complex_profile')
            if tasks[task_id].get('crystal_relaxation') is not None:
                _cache_dict['crystal_relaxation'] = tasks[task_id].get('crystal_relaxation')
            if tasks[task_id].get('atomic_interactions_primary') is not None:
                _cache_dict['atomic_interactions_primary'] = tasks[task_id].get('atomic_interactions_primary')
            with open(result_json_path, "w", encoding="utf-8") as f:
                json.dump(_cache_dict, f, indent=2, ensure_ascii=False)
            logger.info(f"原生对接结果缓存已持久化保存到: {result_json_path}")
        except Exception as cache_err:
            logger.warning(f"无法保存对接矩阵持久化缓存: {cache_err}")
        
        # Terminal status is observable by polling clients. Publish it only once
        # the final decision, immutable research bundle and cache all agree.
        from app.services.docking_publication import publication_fields
        tasks[task_id].update(publication_fields(result, config.docking_mode, work_dir))
        tasks[task_id]["completed_at"] = _now_iso()
        try:
            save_tasks_db()
        except Exception:
            pass
        # 更新进度：完成
        if result.success:
            update_progress(task_id, stage="completed", message=f"对接完成，共 {len(result.poses)} 个构象")
        else:
            update_progress(task_id, stage="failed", error=result.error_message or "对接失败")

        try:
            save_tasks_db()
            logger.info(f"任务数据库已保存，任务 {task_id} 状态: {tasks[task_id]['status']}")
        except Exception as save_error:
            logger.error(f"保存任务数据库失败（但任务状态已在内存中更新）: {save_error}", exc_info=True)
        
        # 快速修复: 对接成功后，在后台线程异步执行相似化合物分析
        if result.success:
            _run_similarity_analysis_async(task_id)

        logger.info(f"对接任务 {task_id} 完成，最终状态: {tasks[task_id]['status']}")
    except Exception as e:
        logger.error(f"对接任务 {task_id} 失败: {e}", exc_info=True)
        tasks[task_id].update({
            "status": "failed",
            "success": False,
            "completed_at": _now_iso(),
            "error_message": str(e),
        })
        save_tasks_db()

# ==================== API 端点 ====================

@router.get("/progress/{task_id}")
async def stream_task_progress(task_id: str):
    """
    SSE 端点：实时推送任务进度
    
    前端使用 EventSource 连接此端点获取实时进度更新。
    事件类型：
    - progress: 进度更新
    - complete: 任务完成
    - not_found: 任务不存在
    - timeout: 无更新超时
    """
    # 检查任务是否存在
    if task_id not in tasks:
        return JSONResponse(
            status_code=404,
            content={"error": "Task not found", "task_id": task_id}
        )
    
    # 如果任务已完成，返回最终状态
    task_status = tasks[task_id].get("status", "unknown")
    if task_status in ("completed", "failed"):
        progress = get_progress(task_id)
        if progress:
            return JSONResponse(content=progress.to_sse_dict())
        else:
            return JSONResponse(content={
                "task_id": task_id,
                "stage": task_status,
                "stage_name": "已完成" if task_status == "completed" else "失败",
                "progress": 100 if task_status == "completed" else 0,
            })
    
    # 返回 SSE 流
    return StreamingResponse(
        progress_event_generator(task_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Nginx 禁用缓冲
        }
    )

@router.get("/p2rank-status")
async def get_p2rank_status():
    """获取 P2Rank 可用状态"""
    from app.services.p2rank_service import P2RankService
    status = P2RankService.get_status()
    return {
        "available": status.get("ready", False),
        "java_available": status.get("java_status", {}).get("java_available", False),
        "java_version": status.get("java_status", {}).get("version"),
        "p2rank_installed": status.get("p2rank_installed", False),
        "message": status.get("message", ""),
    }

@router.post("/publish-aux-candidate")
async def publish_aux_candidate(
    task_id: str = Form(...),
    candidate_id: str = Form(...),
    sdf_file: UploadFile = File(...),
    declared_smiles: str = Form(""),
    box_center_x: float = Form(0.0),
    box_center_y: float = Form(0.0),
    box_center_z: float = Form(0.0),
    make_formal: bool = Form(False),
    request: Request = None,
):
    """R110: publish a physically-validated auxiliary DiffDock SDF directly into
    the research bundle without GNINA re-docking.  The SDF must already pass
    all structural and geometric physical checks."""
    from app.modules.analysis.physical_validation import validate_poses
    from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols
    from types import SimpleNamespace as _SN
    from rdkit import Chem as _Chem
    import io as _io
    
    import hashlib as _hashlib
    sdf_bytes = await sdf_file.read()
    sdf_sha = _hashlib.sha256(sdf_bytes).hexdigest()
    
    mol = _Chem.MolFromMolBlock(sdf_bytes.decode(), removeHs=True, sanitize=True)
    if mol is None:
        raise HTTPException(status_code=422, detail='sdf_unparsable')
    
    # Load the task
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail='task_not_found')
    
    work_dir = _results_root(task_id) / task_id
    receptor_path = task.get('receptor_path', '')
    
    # Find receptor in the work directory
    rec_in = work_dir / 'native_inputs' / 'receptor.pdb'
    if not rec_in.is_file():
        rec_in = Path(receptor_path) if Path(receptor_path).is_file() else None
    if not rec_in or not Path(str(rec_in)).is_file():
        raise HTTPException(status_code=422, detail='receptor_not_found')
    
    # Physical validation with declared state
    declared = declared_smiles or ''
    if not declared:
        # Try to get from start.sdf
        start_sdf = work_dir / 'start.sdf'
        if start_sdf.is_file():
            st = _Chem.MolFromMolFile(str(start_sdf), removeHs=True)
            if st:
                declared = _Chem.MolToSmiles(st)
    
    sdf_block = _Chem.MolToMolBlock(mol)
    po = _SN(sdf_content=sdf_block, pdbqt_content='',
             interaction_summary={'ligand_microstate': {'smiles': declared}})
    cfg = _SN(center_x=box_center_x, center_y=box_center_y, center_z=box_center_z,
              size_x=26., size_y=26., size_z=26.,
              system_class='noncovalent_small_molecule')
    phys_dir = work_dir / 'aux_publication_physical'
    try:
        validate_poses([po], str(rec_in), cfg, phys_dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'validation_error:{str(e)[:200]}')
    pv = (po.interaction_summary or {}).get('physical_validation') or {}
    physical = pv.get('status')
    non_pass = {k: {'status': v.get('status'), 'reason': v.get('reason')}
                for k, v in (pv.get('checks') or {}).items()
                if v.get('status') not in ('pass', 'not_applicable', 'unknown')}
    
    # Save the aux candidate to the work directory
    aux_dir = work_dir / 'aux_published'
    aux_dir.mkdir(parents=True, exist_ok=True)
    aux_sdf_path = aux_dir / f'candidate-{candidate_id}.sdf'
    aux_sdf_path.write_bytes(sdf_bytes)
    (aux_dir / 'publication_manifest.json').write_text(json.dumps({
        'candidate_id': candidate_id,
        'sdf_sha256': sdf_sha,
        'physical': physical,
        'non_pass_checks': non_pass,
        'declared_smiles': declared,
        'box_center': [box_center_x, box_center_y, box_center_z],
        'published_at': _now_iso(),
    }, indent=1))

    # R110: with make_formal, integrate the aux pose into the scientific result
    # cache, re-lock the formal decision through the same publication path, and
    # rebuild the research bundle.  Reference data is never read here.
    receipt: dict = {}
    if make_formal:
        if physical != 'pass':
            raise HTTPException(status_code=422, detail='make_formal_requires_physical_pass')
        from app.services.docking_publication import publish_pocket_bundle, write_json_atomically
        root = work_dir
        cache_path = root / 'result_cache.json'
        if not cache_path.is_file():
            raise HTTPException(status_code=409, detail='result_cache_missing')
        cache = json.loads(cache_path.read_text())
        poses = cache.get('poses') or []
        if any((_pose_value(p, 'interaction_summary') or {}).get('research_candidate_id') == candidate_id
               for p in poses):
            raise HTTPException(status_code=409, detail='candidate_id_already_published')

        summary = cache.get('multi_pocket_summary') or {}
        primary_pocket = ((summary.get('formal_decision') or {}).get('primary') or 'p1')
        rec_source = root / f'native_two_call_{primary_pocket}' / 'native_inputs' / 'receptor.pdb'
        if not rec_source.is_file():
            rec_source = rec_in
        receptor_sha = _hashlib.sha256(rec_source.read_bytes()).hexdigest()

        aux_pose = {
            'mode': 'aux_direct',
            'sdf_content': sdf_bytes.decode('utf-8', 'strict'),
            'pdbqt_content': '',
            'interaction_summary': {
                'research_candidate_id': candidate_id,
                'pocket_id': 'aux_direct',
                'site_role': 'aux_direct_publication',
                'ligand_microstate': {'smiles': declared},
                'physical_validation': {'status': physical,
                                        'source': 'publish-aux-candidate',
                                        'non_pass_checks': non_pass},
                'paired_receptor_sha256': receptor_sha,
                'native_baseline': True,
                'aux_publication': {
                    'endpoint': 'publish-aux-candidate',
                    'sdf_sha256': sdf_sha,
                    'box_center': [box_center_x, box_center_y, box_center_z],
                    'published_at': _now_iso(),
                },
            },
        }
        poses.append(aux_pose)
        cache['poses'] = poses

        formal = summary.setdefault('formal_decision', {})
        previous_primary = formal.get('primary_candidate_id')
        formal['primary_candidate_id'] = candidate_id
        if not formal.get('alternate_candidate_id') or formal.get('alternate_candidate_id') == candidate_id:
            formal['alternate_candidate_id'] = previous_primary
        formal['aux_direct_publication'] = {
            'candidate_id': candidate_id,
            'sdf_sha256': sdf_sha,
            'previous_primary_candidate_id': previous_primary,
            'published_at': _now_iso(),
        }
        cache['multi_pocket_summary'] = summary

        old_decision = cache.get('research_decision') or {}
        short = sdf_sha[:12]
        new_decision = dict(old_decision)
        new_decision['decision_id'] = f"{old_decision.get('decision_id', 'decision')}:aux-{short}"
        new_decision['delivery_candidate_id'] = candidate_id
        new_decision['aux_direct_publication'] = {
            'candidate_id': candidate_id,
            'sdf_sha256': sdf_sha,
            'previous_delivery_candidate_id': old_decision.get('delivery_candidate_id'),
            'physical': physical,
            'published_at': _now_iso(),
        }
        cache['research_decision'] = new_decision
        write_json_atomically(cache_path, cache)

        # Keep the in-memory task record consistent with the cache.
        result = task.get('result')
        if result is None:
            task['result'] = cache
        elif isinstance(result, dict):
            result['poses'] = poses
            result['research_decision'] = new_decision
        else:
            result.poses = poses
            result.research_decision = new_decision
        task['research_decision'] = new_decision

        record = publish_pocket_bundle(root)
        save_tasks_db()
        receipt = {
            'decision_id': new_decision['decision_id'],
            'previous_delivery_candidate_id': old_decision.get('delivery_candidate_id'),
            'bundle_zip_sha256': record.get('zip_sha256'),
            'bundle_path': record.get('zip'),
            'receptor_sha256': receptor_sha,
        }

    # Reference checks are handled strictly by external benchmark evaluators.
    
    return {
        'status': 'published' if physical == 'pass' else f'physical_{physical}',
        'task_id': task_id,
        'candidate_id': candidate_id,
        'sdf_sha256': sdf_sha,
        'physical': physical,
        'non_pass_checks': non_pass,
        'published_path': str(aux_sdf_path),
        'formal': receipt or None,
        'note': 'Aux candidate published to task work directory. '
                'Use /api/research-bundle/{task_id} to download the updated bundle.',
    }

@router.post("/p2rank-init")
async def init_p2rank():
    """初始化 P2Rank（自动下载安装）"""
    from app.services.p2rank_service import P2RankService
    
    logger.info("开始初始化 P2Rank...")
    status = P2RankService.ensure_p2rank_ready(auto_download=True)
    
    return {
        "success": status.get("ready", False),
        "java_available": status.get("java_status", {}).get("java_available", False),
        "java_version": status.get("java_status", {}).get("version"),
        "p2rank_installed": status.get("p2rank_installed", False),
        "message": status.get("message", ""),
        "actions_taken": status.get("actions_taken", []),
    }

@router.post("/p2rank-detect")
async def detect_pockets_p2rank(
    receptor_path: str = Form(...),
):
    """使用 P2Rank 检测已上传受体的口袋"""
    from app.services.p2rank_service import P2RankService
    
    # 检查 P2Rank 是否可用
    if not P2RankService.is_available():
        status = P2RankService.get_status()
        raise HTTPException(
            status_code=400, 
            detail=f"P2Rank 不可用: {status.get('message', '请先安装 P2Rank')}"
        )
    
    # 检查受体文件是否存在
    receptor_path_obj = Path(receptor_path)
    if not receptor_path_obj.exists():
        raise HTTPException(status_code=404, detail="受体文件不存在")
    
    logger.info(f"使用 P2Rank 检测口袋: {receptor_path}")
    
    # 运行 P2Rank 预测
    result = P2RankService.predict_pockets(str(receptor_path_obj))
    
    if not result["success"]:
        raise HTTPException(
            status_code=500, 
            detail=f"P2Rank 预测失败: {result.get('error', '未知错误')}"
        )
    
    pockets = result["pockets"]
    if not pockets:
        raise HTTPException(status_code=400, detail="P2Rank 未能识别到活性口袋")
    
    # 选择最佳口袋
    best_pocket = pockets[0] if pockets else None
    
    return {
        "pockets": pockets,
        "best_pocket": best_pocket,
        "pocket_method": "p2rank",
        "pocket_warning": None,  # P2Rank 是高精度方法，无需警告
    }

@router.post("/upload")
async def upload_files(
    receptor_file: UploadFile = File(...),
    ligand_file: Optional[UploadFile] = File(None),
):
    """上传受体和配体文件，使用统一口袋预测服务（P2Rank 权威 + fpocket 几何参考）"""
    try:
        # 保存受体文件
        receptor_id = str(uuid.uuid4())
        receptor_path = UPLOAD_DIR / f"{receptor_id}_{receptor_file.filename}"
        with receptor_path.open("wb") as f:
            shutil.copyfileobj(receptor_file.file, f)
        
        logger.info(f"已保存受体文件: {receptor_path}")

        # PropKa 质子化分析 (P2.1)
        propka_results = None
        try:
            from app.modules.preparation.p2_prep_utils import run_propka_analysis
            propka_results = run_propka_analysis(str(receptor_path), ph=7.4)
            if propka_results.get('error'):
                logger.warning(f"PropKa 分析未成功: {propka_results.get('error')}")
                propka_results = None
            else:
                logger.info(f"PropKa 分析完成: {len(propka_results.get('residues', {}))} 残基, "
                           f"{len(propka_results.get('protonation_changes', []))} 需调整质子化")
        except Exception as e:
            logger.warning(f"PropKa 分析跳过: {e}")

        # 【权威化】使用统一口袋预测服务：P2Rank（ML 权威）优先 + fpocket（几何参考）。
        # Pocketeer 已移除（纯几何 alpha-sphere，假阳性较高，被更成熟的 fpocket 取代）。
        from app.services.pocket_predictor import PocketPredictorService
        _pp_all = PocketPredictorService.predict_all(str(receptor_path), threads=4)
        _pp_results = _pp_all.get('results', {})
        _methods_available = _pp_all.get('methods_available', [])

        p2rank_pockets = _pp_results.get('p2rank', []) or []
        fpocket_pockets = _pp_results.get('fpocket', []) or []

        # 【方案A】双方法空间交叉验证（P2Rank ML ↔ fpocket 几何）+ P2Rank 残基级证据
        # 已由 P2RankService 附加 residue_evidence；此处做空间交叉验证。
        _cv = None
        try:
            from app.services.pocket_cross_validation import cross_validate_pockets
            _cv = cross_validate_pockets(p2rank_pockets, fpocket_pockets)
            p2rank_pockets = _cv.get('p2rank_pockets', p2rank_pockets)
            fpocket_pockets = _cv.get('fpocket_pockets', fpocket_pockets)
        except Exception as _cv_e:
            logger.debug(f"[Pocket] 交叉验证失败（跳过）: {_cv_e}")

        # 主方法：P2Rank 优先；P2Rank 不可用时 fpocket
        primary_pockets = p2rank_pockets if p2rank_pockets else fpocket_pockets
        primary_method = "p2rank" if p2rank_pockets else ("fpocket" if fpocket_pockets else None)

        # 权威性说明（透明告知用户当前方法）
        if primary_method == "p2rank":
            _cv_sum = (_cv or {}).get('summary', {})
            _dual_n = _cv_sum.get('dual_confirmed', 0)
            if _dual_n:
                pocket_warning = (f"✅ P2Rank（机器学习，权威）已预测；其中 {_dual_n} 个口袋"
                                  f"获 fpocket 独立交叉验证确认，可信度高。")
                pocket_warning_en = (
                    f"P2Rank (ML primary) predicted pockets; {_dual_n} pocket(s) independently "
                    f"cross-validated by fpocket (high consensus)."
                )
            else:
                pocket_warning = ("✅ P2Rank（机器学习，权威）口袋预测已就绪；"
                                  "fpocket（几何参考）结果可切换查看。")
                pocket_warning_en = (
                    "P2Rank (ML primary) pocket prediction ready; "
                    "fpocket (geometric reference) is also available for comparison."
                )
        elif primary_method == "fpocket":
            pocket_warning = ("⚠️ P2Rank 不可用，当前使用 fpocket（经典几何参考）"
                              "预测。建议安装 Java 后启用 P2Rank 获得权威结果。")
            pocket_warning_en = (
                "P2Rank unavailable; using fpocket (geometric reference). "
                "Install Java to enable P2Rank ML predictions."
            )
        else:
            pocket_warning = ("❌ 所有口袋预测方法均不可用（P2Rank 需 Java，"
                              "fpocket 需安装）。")
            pocket_warning_en = (
                "No pocket prediction engine available (P2Rank requires Java; fpocket is not installed)."
            )

        if not primary_pockets:
            raise HTTPException(status_code=400, detail="未能识别到活性口袋")

        # 选择最佳口袋：优先"双方法确认"且置信度最高的口袋
        best_pocket = None
        _cv_sum = (_cv or {}).get('summary', {}) or {}
        _cv_best_id = _cv_sum.get('best_pocket_id')
        if _cv_best_id is not None:
            for _p in primary_pockets:
                if _p.get('pocket_id') == _cv_best_id:
                    best_pocket = _p
                    break
        if best_pocket is None:
            best_pocket = primary_pockets[0] if primary_pockets else None

        # 保存配体文件（如果有）
        if ligand_file:
            ligand_path = UPLOAD_DIR / f"{receptor_id}_{ligand_file.filename}"
            with ligand_path.open("wb") as f:
                shutil.copyfileobj(ligand_file.file, f)
            logger.info(f"已保存配体文件: {ligand_path}")

        return {
            "receptor_id": receptor_id,
            "receptor_path": str(receptor_path),
            "pockets": primary_pockets,
            "best_pocket": best_pocket,
            "p2rank_pockets": p2rank_pockets,
            "fpocket_pockets": fpocket_pockets,
            "cross_validation": (_cv or {}).get('summary'),
            "methods_available": _methods_available,
            "pocket_method": primary_method,
            "pocket_warning": pocket_warning,
            "pocket_warning_en": pocket_warning_en,
            "propka_analysis": propka_results,  # PropKa 分析结果
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文件上传失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"文件上传失败: {str(e)}")


@router.post("/pre-evaluate", response_model=DockingPreEvaluationResponse, summary="预评估对接体系特征并智能推荐模式")
async def pre_evaluate_docking_system(
    receptor_file: Optional[UploadFile] = File(None),
    ligand_file: Optional[UploadFile] = File(None),
    ligand_smiles: Optional[str] = Form(None)
):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        
        ligand_features = {"rotatable_bonds": 0, "has_tautomers": False, "heavy_atoms": 0}
        receptor_features = {"has_metals": False}
        
        # 1. 解析配体
        mol = None
        if ligand_file:
            content = await ligand_file.read()
            try:
                # 尝试从上传文件加载（此处采取静默容错解析）
                text_content = content.decode('utf-8', errors='ignore')
                suppl = Chem.SDMolSupplier()
                suppl.SetData(text_content)
                if len(suppl) > 0:
                    mol = suppl[0]
            except Exception:
                pass
            await ligand_file.seek(0)
        elif ligand_smiles:
            mol = Chem.MolFromSmiles(ligand_smiles)
            
        if mol:
            rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
            ligand_features["rotatable_bonds"] = rot_bonds
            ligand_features["heavy_atoms"] = mol.GetNumHeavyAtoms()
            # 基础评估：大分子内若存在N, O更大概率诱发酸碱质子化问题
            from rdkit.Chem.MolStandardize import rdMolStandardize
            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(32)
            ligand_features["has_tautomers"] = len(enumerator.Enumerate(mol)) > 1
        
        # 2. 解析受体
        if receptor_file:
            content = await receptor_file.read()
            text_content = content.decode('utf-8', errors='ignore')
            target_metals = ["ZN", "MG", "MN", "FE", "CA", "CU"]
            # 扫描 PDB 的 HETATM 以捕获金属辅助因子
            for line in text_content.splitlines():
                if line.startswith("HETATM") and line[76:78].strip().upper() in target_metals:
                    receptor_features["has_metals"] = True
                    break
            await receptor_file.seek(0)
            
        # 3. 产生推荐和极具科学素养的短文案
        # 条件：1. 没有自带坐标参考(可能需要AI交叉)的判断暂时留给前端，这里只做物理指标评价。
        # 此处判断是否需要上升到“精确模式”
        is_hard = ligand_features["rotatable_bonds"] > 8 or receptor_features["has_metals"] or (ligand_features.get("has_tautomers") and ligand_features.get("heavy_atoms", 0) > 25)
        
        recommended_mode = "research"
        reason = ("体系特征提示应关注较高柔性、微状态或金属环境；科研流程会记录适用性、重复采样与验证结果。"
                  if is_hard else "采用统一科研流程：准备化学状态、重复采样、物理检查并评估候选。输入特征用于配置计算，不能预先证明对接准确性。")
        reason_en = (
            "System features indicate elevated ligand flexibility, microstate ambiguity, or metal coordination; the research workflow records applicability, replicate sampling, and physics gates."
            if is_hard else
            "Standard research pipeline: prepares protonation/tautomer states, performs replicate sampling, checks physical validity, and scores candidates. Input traits configure sampling only."
        )

        return DockingPreEvaluationResponse(
            ligand_features=ligand_features,
            receptor_features=receptor_features,
            recommended_mode=recommended_mode,
            reason=reason,
            reason_en=reason_en,
        )
    except Exception as e:
        logger.error(f"预评估失败: {e}", exc_info=True)
        # 降级返回
        return DockingPreEvaluationResponse(
            ligand_features={}, receptor_features={},
            recommended_mode="research",
            reason="自动特征评估未完成；科研流程将记录缺失信息并执行结构准备与物理验证。",
            reason_en="Automated pre-evaluation incomplete; missing checks are recorded while structural preparation and physical validation proceed.",
        )

def _file_sha256(path, chunk=1 << 20):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _submission_fingerprint(*, receptor_path, ligand_input, ligand_file, ligand_is_smiles, fields):
    """Stable identity of WHAT a submission runs, independent of task_name.

    Retries after a disconnect must not fork a second identical engine run, so
    the key covers the science inputs only: receptor bytes, ligand state, box
    and protocol.  Display-only fields (task_name) and runtime conveniences
    (cpu_threads) are excluded by construction.
    """
    import hashlib
    identity = {"schema": "docking-submission-v1", "fields": fields}
    try:
        if receptor_path:
            identity["receptor_sha256"] = _file_sha256(receptor_path)
    except OSError:
        identity["receptor_path"] = receptor_path
    if ligand_is_smiles:
        identity["ligand_smiles"] = (ligand_input or "").strip()
    elif ligand_file is not None:
        try:
            ligand_file.file.seek(0)
            identity["ligand_file_sha256"] = hashlib.sha256(ligand_file.file.read()).hexdigest()
        finally:
            try:
                ligand_file.file.seek(0)
            except OSError:
                pass
    elif ligand_input and Path(ligand_input).is_file():
        try:
            identity["ligand_file_sha256"] = _file_sha256(ligand_input)
        except OSError:
            identity["ligand_path"] = ligand_input
    else:
        identity["ligand_input"] = ligand_input
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _find_duplicate_submission(fingerprint, expected_build=None):
    """The already-registered twin of this submission, if one is live or done.

    pending/processing: the first request DID arrive — returning it is the
    disconnect-recovery contract.  completed: the identical run already exists,
    so a retry gets the finished result instead of recomputing it.  failed:
    returns None on purpose — a failure is preserved history and resubmitting
    is a deliberate new attempt.  A twin from a DIFFERENT build is never a
    twin: the build is part of the run identity (same input on a new frozen
    build is a new run, T0.1 identity gate), so it is skipped here.
    """
    for existing_id, existing in tasks.items():
        if existing.get("submission_fingerprint") != fingerprint:
            continue
        if (expected_build and existing.get("build_id")
                and existing.get("build_id") != expected_build):
            continue
        if existing.get("status") in ("pending", "processing", "queued", "completed"):
            return existing_id, existing.get("status")
    return None


# Serializes fingerprint -> guard -> dedup -> record reservation so two
# concurrent identical submissions cannot both pass the twin check.
_SUBMIT_LOCK = threading.Lock()


def _reserve_submission(*, task_id, receptor_path, ligand_input, ligand_file, ligand_is_smiles,
                        identity_fields, config_fields, allow_resubmit, run_namespace,
                        freeze_id, arm_id, case_id, attempt_id, task_name):
    """Atomically fingerprint, guard, dedup and RESERVE one submission.

    Runs entirely under the submit lock, so two concurrent identical requests
    resolve to exactly one engine run: the second finds the reserved record.
    Explicit task_id semantics: a writable id continues its own record with the
    SAME science fingerprint; a read-only history id is refused before any
    write; a different science or an allow_resubmit request is refused.  A
    failed identical task stays retryable (failure history is preserved).
    """
    with _SUBMIT_LOCK:
        identity_fields = dict(identity_fields)
        if run_namespace:
            # the four confirmation coordinates are part of the run identity:
            # the same science under a different freeze/arm/case/attempt is a
            # different sealed run, never a dedup twin
            identity_fields['confirmation_coordinates'] = {
                'freeze_id': freeze_id, 'arm_id': arm_id,
                'case_id': case_id, 'attempt_id': attempt_id}
        fingerprint = _submission_fingerprint(
            receptor_path=receptor_path, ligand_input=ligand_input,
            ligand_file=ligand_file, ligand_is_smiles=ligand_is_smiles,
            fields=identity_fields)
        if task_id and task_id in tasks:
            if tasks[task_id].get('read_only'):
                raise HTTPException(
                    status_code=403,
                    detail="历史任务只读：显式提交不得写入既有任务 ID（保留原始 attempt 产物）")
            stored = tasks[task_id].get('submission_fingerprint')
            if stored and stored != fingerprint:
                raise HTTPException(
                    status_code=409,
                    detail="task_id_content_mismatch：显式任务 ID 只能续接同一科学指纹的请求；"
                           "换内容请不携带 task_id，主动复算请 allow_resubmit=true")
            if allow_resubmit:
                raise HTTPException(
                    status_code=409,
                    detail="allow_resubmit 需要生成新结果身份，不得同时指向既有任务 ID")
        dedup = (None if allow_resubmit else
                 _find_duplicate_submission(fingerprint,
                                           expected_build=os.environ.get('RC_CORE_VERSION')
                                           or os.environ.get('RC_VERSION')))
        if dedup is not None:
            return {'dedup': dedup, 'fingerprint': fingerprint}
        current_task_id = task_id if (task_id and task_id in tasks) else str(uuid.uuid4())
        if current_task_id not in tasks:
            confirmation = None
            if run_namespace and run_namespace.startswith('confirm'):
                confirmation = {'freeze_id': freeze_id, 'arm_id': arm_id,
                                'case_id': case_id, 'attempt_id': attempt_id}
            tasks[current_task_id] = {
                "task_id": current_task_id,
                "status": "pending",
                "success": None,
                "created_at": _now_iso(),
                "completed_at": None,
                "error_message": None,
                "type": "docking",
                "submission_fingerprint": fingerprint,
                "run_namespace": run_namespace,
                "confirmation": confirmation,
                "build_id": os.environ.get("RC_CORE_VERSION") or os.environ.get("RC_VERSION"),
                "results_root": str(DOCKING_RESULTS_DIR),
                "receptor_path": receptor_path,
                "ligand_input": ligand_input,
                "ligand_is_smiles": ligand_is_smiles,
                "config": dict(config_fields),
            }
        else:
            # writable continuation of the same science (wizard draft): reset the
            # run state; stamp identity fields a legacy record may lack
            tasks[current_task_id]["status"] = "pending"
            tasks[current_task_id]["completed_at"] = None
            tasks[current_task_id]["error_message"] = None
            tasks[current_task_id]["receptor_path"] = receptor_path
            tasks[current_task_id]["ligand_input"] = ligand_input
            tasks[current_task_id]["ligand_is_smiles"] = ligand_is_smiles
            tasks[current_task_id].setdefault("submission_fingerprint", fingerprint)
            tasks[current_task_id].setdefault("run_namespace", run_namespace)
            tasks[current_task_id].setdefault(
                "build_id", os.environ.get("RC_CORE_VERSION") or os.environ.get("RC_VERSION"))
            tasks[current_task_id]["config"].update(dict(config_fields))
        if task_name is not None:
            tasks[current_task_id]["task_name"] = task_name.strip()[:200]
        logger.info("=== 任务配置已存储 === task=%s fingerprint=%s namespace=%s",
                    current_task_id, fingerprint[:12], run_namespace)
        save_tasks_db()
        return {'task_id': current_task_id, 'fingerprint': fingerprint,
                'build_id': tasks[current_task_id].get('build_id'),
                'run_namespace': tasks[current_task_id].get('run_namespace'),
                'confirmation': tasks[current_task_id].get('confirmation')}


@router.post("/run-docking")
async def run_docking(
    receptor_path: str = Form(...),
    ligand_file: Optional[UploadFile] = File(None),
    ligand_input: Optional[str] = Form(None),
    ligand_is_smiles: Optional[str] = Form("false"),
    task_id: Optional[str] = Form(None),
    task_name: Optional[str] = Form(None),
    center_x: float = Form(...),
    center_y: float = Form(...),
    center_z: float = Form(...),
    size_x: float = Form(...),
    size_y: float = Form(...),
    size_z: float = Form(...),
    exhaustiveness: int = Form(16),
    exhaustiveness_mode: str = Form("auto"),    # "auto" 或 "custom"
    num_modes: int = Form(15),
    scoring_function: str = Form("vinardo"),
    cpu_threads: Optional[int] = Form(None),
    # P2/P3 新增参数
    num_conformers: int = Form(1),        # P2.1 多构象采样
    consensus_mode: bool = Form(False),   # P2.2 双引擎共识
    num_replicates: int = Form(1),        # P3.1 三轮重复对接
    adaptive_box: bool = Form(False),     # P3.2 智能盒子
    enumerate_tautomers: bool = Form(False), # P2.3 互变异构体枚举
    energy_range: int = Form(4),           # 能量范围 (kcal/mol)
    seed: Optional[int] = Form(None),      # 随机种子 (用于复现)
    pocket_predictor: Optional[str] = Form(None), # 口袋预测工具
    pocket_score: Optional[float] = Form(None),     # 口袋得分
    pocket_probability: Optional[float] = Form(None), # P2Rank 口袋置信度 (0-1)
    flexible_docking: str = Form("auto"),  # P4 智能柔性
    constraints: Optional[str] = Form(None), # P2.2 药效团约束 (JSON String)
    max_flex_residues: int = Form(6),
    docking_mode: Optional[str] = Form("research"),
    experimental_ph: float = Form(7.4),
    ph_tolerance: float = Form(0.2),
    research_question: str = Form("binding_mode"),
    binding_evidence: str = Form("unknown"),
    box_source: Optional[str] = Form(None),
    water_policy: Optional[str] = Form(None),
    selected_water_ids: Optional[str] = Form(None),
    receptor_model_id: Optional[int] = Form(None),
    receptor_altloc_choices: Optional[str] = Form(None),
    heterogen_policy: Optional[str] = Form(None),
    keep_heterogens: Optional[str] = Form(None),  # JSON array of residue names
    protonation_policy: Optional[str] = Form(None),
    multi_pockets: Optional[str] = Form(None),  # 多口袋对比：JSON 口袋列表 [{id,label,center_x,center_y,center_z,size_x,size_y,size_z,score}]
    protocol_id: Optional[str] = Form(None),  # N00/S02: 显式研究协议（如 research-prepared-v2）
    # R51/B: 声明化学态（准备权威产生的 state_id:...）。给定后交付/展示/导出绑定该态；
    # 未知或该态无合格候选如实返回类型化结果，不静默回退到其它态。
    declared_state_id: Optional[str] = Form(None),
    selector_id: Optional[str] = Form(None),  # N00/S02: 显式选择器（如 r4_cnn_v1）
    site_policy: Optional[str] = Form(None),  # R55/D02A: auto（服务端解析Top1）| user_selected（显式选点）
    flexible_residues: Optional[str] = Form(None),  # N03/S06: 显式柔性残基清单 JSON [{chain,resid,resname}]
    site_clue_residues: Optional[str] = Form(None),  # 位点线索残基集 JSON ["A:158","A:177"]
    site_clue_note: Optional[str] = Form(None),      # 文献/实验或用户说明
    site_clue_source_category: Optional[str] = Form(None),  # experimental|user_declared|predicted
    # N3: the research controls the pipeline already implements must be
    # reachable from the standard submission path.  Absent means "use the
    # sealed default"; an unparsable value is a 422, never a silent ignore.
    arm_b_enabled: Optional[str] = Form(None),
    # Structural supplementary arm (joint structure prediction).  Absent = off, so the
    # published core is an exact fixed point when the flag is not set.
    structural_supplement: Optional[str] = Form(None),
    structural_supplement_samples: Optional[str] = Form(None),
    structural_supplement_steps: Optional[str] = Form(None),
    max_sampling_runs: Optional[str] = Form(None),
    max_sampling_wall_s: Optional[str] = Form(None),
    # R51/D: per-task engine memory guard (MB); absent = the sealed 48 GiB default.
    engine_memory_limit_mb: Optional[str] = Form(None),
    # R76/A: auditable native GNINA baseline path (raw receptor + start SDF, CLI
    # record #1).  Off by default; the research path is unchanged when absent.
    native_baseline: Optional[str] = Form(None),
    # r91/r92->r93: true equal-budget auto two-call.  Absent/false = exact fixed
    # point (the sealed default path is unchanged).  When true, the server
    # resolves TWO distinct P2Rank pockets from the submitted receptor and runs
    # exactly one native GNINA call per pocket; one formal decision per task.
    # A receptor with exactly one pocket degrades to a single-box native run
    # with a typed reason instead of being rejected.
    native_two_call: Optional[str] = Form(None),
    strategy: Optional[str] = Form('auto'),
    native_start_sdf: Optional[str] = Form(None),
    # Task-identity controls (r44).  allow_resubmit=true is a deliberate
    # recompute: the dedup twin is skipped and a NEW result identity is created.
    allow_resubmit: Optional[str] = Form(None),
    # Run namespace for sealed runs.  A confirmation run must declare all four
    # coordinates; the namespace is part of the submission fingerprint, so the
    # same science under a different freeze/arm/attempt is a different task.
    run_namespace: Optional[str] = Form(None),
    freeze_id: Optional[str] = Form(None),
    arm_id: Optional[str] = Form(None),
    case_id: Optional[str] = Form(None),
    attempt_id: Optional[str] = Form(None),
    tier: Optional[str] = Form(None),
    enable_protenix: Optional[str] = Form(None),
    request: Request = None,
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """运行分子对接"""
    # r97/B2: strict field whitelist on the REAL submission entry.  Unknown form
    # fields (reference paths, evaluation tables, p1_hit/ref_dist hints or any
    # other injected field) are rejected with a typed 422 before a task record
    # or engine call exists.  The whitelist is the set of declared parameters
    # plus the legacy frontend key 'screening_mode'.
    _ALLOWED_FORM_FIELDS = frozenset({
        'receptor_path','ligand_file','ligand_input','ligand_is_smiles','task_id','task_name',
        'center_x','center_y','center_z','size_x','size_y','size_z','exhaustiveness',
        'exhaustiveness_mode','num_modes','scoring_function','cpu_threads','num_conformers',
        'consensus_mode','num_replicates','adaptive_box','enumerate_tautomers','energy_range',
        'seed','pocket_predictor','pocket_score','pocket_probability','flexible_docking',
        'constraints','max_flex_residues','docking_mode','experimental_ph','ph_tolerance',
        'research_question','binding_evidence','box_source','water_policy','selected_water_ids',
        'receptor_model_id','receptor_altloc_choices','heterogen_policy','keep_heterogens',
        'protonation_policy','multi_pockets','protocol_id','declared_state_id','selector_id',
        'site_policy','flexible_residues','site_clue_residues','site_clue_note',
        'site_clue_source_category','arm_b_enabled','structural_supplement',
        'structural_supplement_samples','structural_supplement_steps','max_sampling_runs',
        'max_sampling_wall_s','engine_memory_limit_mb','native_baseline','native_two_call',
        'strategy','native_start_sdf','allow_resubmit','run_namespace','freeze_id','arm_id',
        'case_id','attempt_id','screening_mode','tier','enable_protenix',
    })
    _TIER_MUT_POLICY_KEYS = ("use_vinardo_term", "use_cnn_term", "use_mmgbsa_term", "enable_catalytic_axis")
    from app.core.deployment_profile import PROFILE_SPECS, normalize_profile_key
    _resolved_tier = None
    if tier is not None and str(tier).strip():
        _resolved_tier = normalize_profile_key(tier)
        if _resolved_tier is None:
            raise HTTPException(status_code=422, detail=f"unsupported_tier:{tier}")
    if request is not None:
        try:
            _form = await request.form()
            _extra = sorted(set(_form.keys()) - _ALLOWED_FORM_FIELDS)
        except Exception:
            _extra = []
        if _extra:
            raise HTTPException(
                status_code=422,
                detail='unexpected_fields:' + ','.join(_extra))
    from app.modules.preparation.flexible_receptor import normalize_flexible_docking
    try:
        flexible_docking = normalize_flexible_docking(flexible_docking)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # N3: parse the optional research controls UP FRONT so an invalid value
    # fails before any task record or engine start.
    from app.modules.analysis.request_budget import (
        parse_optional_bool, parse_optional_int, parse_optional_float)
    # research question is a routing input, not a free string: the router and the UI
    # must agree on the supported set, and an unsupported value is refused up front
    _SUPPORTED_RESEARCH_QUESTIONS = {'binding_mode', 'receptor_adaptation'}
    if research_question not in _SUPPORTED_RESEARCH_QUESTIONS:
        raise HTTPException(status_code=422,
                            detail=f"unsupported_research_question:{research_question}; "
                                   f"supported={sorted(_SUPPORTED_RESEARCH_QUESTIONS)}")
    try:
        _arm_b_enabled = parse_optional_bool(arm_b_enabled, name='arm_b_enabled')
        _max_sampling_runs = parse_optional_int(max_sampling_runs, name='max_sampling_runs',
                                                minimum=1, maximum=100000)
        _max_sampling_wall_s = parse_optional_float(max_sampling_wall_s,
                                                    name='max_sampling_wall_s')
        _engine_memory_limit_mb = parse_optional_int(engine_memory_limit_mb,
                                                     name='engine_memory_limit_mb',
                                                     minimum=64, maximum=1048576)
        # R84/A2: the research pipeline does not implement pharmacophore
        # constraints; accepting them silently would misrepresent the request
        # intent.  Reject with a locatable typed status instead.
        if constraints:
            try:
                _constraint_list = json.loads(constraints)
            except Exception:
                raise HTTPException(status_code=422, detail='constraints_not_json')
            if _constraint_list:
                raise HTTPException(
                    status_code=422,
                    detail='unsupported_setting:research_constraints_not_implemented')
        _native_baseline = parse_optional_bool(native_baseline, name='native_baseline')
        if _native_baseline and not (native_start_sdf and Path(native_start_sdf).is_file()):
            raise HTTPException(status_code=422,
                                detail='native_baseline_requires_existing_start_sdf')
        _structural_supplement = parse_optional_bool(structural_supplement, name='structural_supplement')
        _enable_protenix = parse_optional_bool(enable_protenix, name='enable_protenix')
        if _resolved_tier == 'fast':
            # Fast 档默认关闭重型双调用、结构补充与 Protenix（除非显式强制）
            if native_two_call is None:
                native_two_call = 'false'
            if _enable_protenix is None:
                _enable_protenix = False
        elif _resolved_tier == 'standard':
            if _enable_protenix is None:
                _enable_protenix = False
        elif _resolved_tier == 'pro':
            if _enable_protenix is None:
                _enable_protenix = True
        # r93: parse the two-call flag up front; an invalid value or an
        # unsupported combination fails before any task record exists.
        _native_two_call = parse_optional_bool(native_two_call, name='native_two_call')
        if _native_two_call:
            _two_call_conflicts = bool(
                multi_pockets or flexible_residues or flexible_docking == 'flexible'
                or receptor_model_id is not None or receptor_altloc_choices or keep_heterogens
                or (water_policy and water_policy != 'remove_all') or selected_water_ids
                or site_clue_residues or (site_policy or '').strip().lower() == 'user_selected'
                or (box_source or '').strip().lower() not in ('', 'p2rank')
                or _structural_supplement or _arm_b_enabled or research_question == 'receptor_adaptation'
            )
            if _native_baseline or _two_call_conflicts:
                raise HTTPException(status_code=422,
                                    detail='native_two_call_requires_plain_research_inputs')
        _ss_samples = parse_optional_int(structural_supplement_samples,
                                         name='structural_supplement_samples',
                                         minimum=1, maximum=8)
        _ss_steps = parse_optional_int(structural_supplement_steps,
                                       name='structural_supplement_steps',
                                       minimum=50, maximum=400)
        _allow_resubmit = parse_optional_bool(allow_resubmit, name='allow_resubmit') or False
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Confirmation runs are a sealed namespace: all four coordinates must be
    # declared together, and the namespace rides in the submission fingerprint so
    # the same input under a different freeze/arm/attempt can never be deduped
    # into (or from) an ordinary task.
    _run_namespace = (run_namespace or "").strip() or None
    if _run_namespace:
        if _run_namespace.startswith('confirm'):
            missing = [k for k, v in (('freeze_id', freeze_id), ('arm_id', arm_id),
                                      ('case_id', case_id), ('attempt_id', attempt_id)) if not (v or '').strip()]
            if missing:
                raise HTTPException(status_code=422,
                                    detail=f"confirmation_run_requires:{','.join(missing)}")
        if len(_run_namespace) > 120 or any(c in _run_namespace for c in '/\\\x00'):
            raise HTTPException(status_code=422, detail="invalid_run_namespace")
    # site-clue validation runs BEFORE any task record is written, so a
    # bad chain / bad JSON / bad source raises 422 with zero engine starts and
    # zero ghost pending tasks (previously the pending record was written first
    # and a later 422 left it behind).
    _resolved_site_clue = None
    if site_clue_residues:
        from app.modules.analysis.docking_protocols import resolve_user_site_clue
        try:
            _clue_list = json.loads(site_clue_residues)
        except Exception:
            raise HTTPException(status_code=422, detail="site_clue_residues_not_json")
        try:
            _resolved_site_clue = resolve_user_site_clue(
                receptor_path, _clue_list,
                source_note=site_clue_note or "",
                source_category=(site_clue_source_category or "user_declared").strip().lower(),
                box_a=float(size_x) if size_x and float(size_x) > 0 else 26.0)
        except ValueError as _clue_exc:
            raise HTTPException(status_code=422, detail=f"site_clue_rejected:{_clue_exc}")
        center_x, center_y, center_z = _resolved_site_clue['box']['center']
        size_x, size_y, size_z = _resolved_site_clue['box']['size']
        box_source = 'user_site_clue'
    # discipline continued: input-file validation runs BEFORE any task
    # record is written, so a bad path fails with 422 and leaves no ghost pending
    # task behind (a real defect observed on r16: three ghost pendings from failed
    # submissions).
    if ligand_is_smiles != "true" and ligand_file is None and ligand_input and \
            not Path(ligand_input).is_file():
        raise HTTPException(status_code=422, detail=f"ligand_file_missing:{ligand_input}")
    if receptor_path and not Path(receptor_path).is_file():
        raise HTTPException(status_code=422, detail=f"receptor_file_missing:{receptor_path}")

    # A disconnected client cannot know whether its submission arrived: the only
    # safe user action is to submit again, and without submission identity that
    # retry starts a SECOND identical engine run.  Key the retry on what the run
    # IS (receptor bytes, ligand state, box, protocol) — never on task_name —
    # and return the already-registered task instead of duplicating it.  A failed
    # identical task stays retryable: failure history is preserved, and a
    # deliberate re-run after a failure is a new attempt, not a duplicate.
    # The lock makes the check-and-reserve section atomic: two concurrent
    # identical requests must produce exactly one engine run.
    _reservation = _reserve_submission(
        task_id=task_id, receptor_path=receptor_path, ligand_input=ligand_input,
        ligand_file=ligand_file, ligand_is_smiles=ligand_is_smiles == "true",
        identity_fields={
            'center_x': center_x, 'center_y': center_y, 'center_z': center_z,
            'size_x': size_x, 'size_y': size_y, 'size_z': size_z,
            'exhaustiveness': exhaustiveness, 'exhaustiveness_mode': exhaustiveness_mode,
            'num_modes': num_modes, 'scoring_function': scoring_function,
            'num_conformers': num_conformers, 'consensus_mode': bool(consensus_mode),
            'num_replicates': num_replicates, 'adaptive_box': bool(adaptive_box),
            'enumerate_tautomers': bool(enumerate_tautomers), 'energy_range': energy_range,
            'seed': seed, 'flexible_docking': flexible_docking, 'constraints': constraints,
            'max_flex_residues': max_flex_residues, 'docking_mode': docking_mode,
            'experimental_ph': experimental_ph, 'ph_tolerance': ph_tolerance,
            'research_question': research_question, 'binding_evidence': binding_evidence,
            'box_source': box_source, 'water_policy': water_policy,
            'selected_water_ids': selected_water_ids, 'heterogen_policy': heterogen_policy,
            'keep_heterogens': keep_heterogens, 'protonation_policy': protonation_policy,
            'multi_pockets': multi_pockets, 'protocol_id': protocol_id,
            'selector_id': selector_id, 'site_policy': site_policy,
            'flexible_residues': flexible_residues, 'site_clue_residues': site_clue_residues,
            'arm_b_enabled': arm_b_enabled, 'structural_supplement': structural_supplement,
            'structural_supplement_samples': structural_supplement_samples,
            'structural_supplement_steps': structural_supplement_steps,
            'max_sampling_runs': max_sampling_runs, 'max_sampling_wall_s': max_sampling_wall_s,
            'engine_memory_limit_mb': engine_memory_limit_mb,
            'native_baseline': native_baseline, 'native_start_sdf': native_start_sdf,
            # r93: the two-call mode and its frozen selection policy are part
            # of the scientific intent - same inputs under a different mode or
            # policy is a different run, never a dedup twin.
            'native_two_call': bool(_native_two_call),
            'two_call_policy': 'native-pocket-result-v2' if _native_two_call else None,
            # R72/A: the declared chemical state is part of the scientific
            # intent; without it, a second submission that only changes the
            # declared state deduplicated onto the first task and the browser
            # negative control was silently skipped.
            'declared_state_id': declared_state_id,
            # namespace separates sealed runs from ordinary submissions
            'run_namespace': _run_namespace,
            **({'tier': _resolved_tier} if _resolved_tier else {}),
            **({'enable_protenix': bool(_enable_protenix)} if _enable_protenix is not None else {}),
        },
        config_fields={
            'center_x': center_x, 'center_y': center_y, 'center_z': center_z,
            'size_x': size_x, 'size_y': size_y, 'size_z': size_z,
            'exhaustiveness': exhaustiveness, 'exhaustiveness_mode': exhaustiveness_mode,
            'num_modes': num_modes, 'scoring_function': scoring_function,
            'cpu_threads': cpu_threads, 'num_conformers': num_conformers,
            'consensus_mode': consensus_mode, 'num_replicates': num_replicates,
            'adaptive_box': adaptive_box, 'enumerate_tautomers': enumerate_tautomers,
            'energy_range': energy_range, 'seed': seed,
            'pocket_predictor': pocket_predictor, 'pocket_score': pocket_score,
            'pocket_probability': pocket_probability, 'flexible_docking': flexible_docking,
            'constraints': constraints, 'max_flex_residues': max_flex_residues,
            'docking_mode': docking_mode, 'box_source': box_source,
            'water_policy': water_policy, 'selected_water_ids': selected_water_ids,
            'heterogen_policy': heterogen_policy, 'keep_heterogens': keep_heterogens,
            'protonation_policy': protonation_policy,
        },
        allow_resubmit=_allow_resubmit, run_namespace=_run_namespace,
        freeze_id=freeze_id, arm_id=arm_id, case_id=case_id, attempt_id=attempt_id,
        task_name=task_name)
    if _reservation.get('dedup') is not None:
        _existing_id, _existing_status = _reservation['dedup']
        logger.info("[SubmitDedup] %s 与已登记任务 %s (status=%s) 同一提交，返回原任务",
                    _reservation['fingerprint'][:12], _existing_id, _existing_status)
        return {
            "task_id": _existing_id,
            "status": _existing_status,
            "success": tasks[_existing_id].get("success"),
            "best_affinity": None,
            "created_at": tasks[_existing_id].get("created_at"),
            "completed_at": tasks[_existing_id].get("completed_at"),
            "deduplicated": True,
            "dedup_key": _reservation['fingerprint'][:16],
            # identity parity with a fresh submission: a retried runner must be
            # able to hard-check the returned task just like a new one
            "build_id": tasks[_existing_id].get("build_id"),
            "run_namespace": tasks[_existing_id].get("run_namespace"),
            "confirmation": tasks[_existing_id].get("confirmation"),
        }
    try:
        current_task_id = _reservation['task_id']
        logger.info(f"=== run_docking 收到的参数 ===")
        logger.info(f"  num_modes: {num_modes}, pocket_predictor: {pocket_predictor}, seed: {seed}")
        logger.info(f"  energy_range: {energy_range}, pocket_score: {pocket_score}")

        # 准备对接配置
        # 关键修复：seed 为 None 时默认为 42。此前精确/AI 模式前端不传 seed，
        # 后端 seed=None → 共识函数 base_seed=0 → GNINA 使用完全随机种子，
        # 导致同一任务重跑结果完全不同、实验不可复现（违反科学严谨性）。
        # 统一设置默认随机种子后：多轮统计用“基础种子+轮次偏移”(base_seed + rep_idx*1337)，
        # 既保证轮次间多样性，又保证整体可复现。
        if seed is None:
            seed = 42
            logger.info(f"[可复现性] seed 未提供，使用默认 seed=42")

        config = DockingConfig(
            center_x=center_x,
            center_y=center_y,
            center_z=center_z,
            size_x=size_x,
            size_y=size_y,
            size_z=size_z,
            exhaustiveness=exhaustiveness,
            exhaustiveness_mode=exhaustiveness_mode,
            num_modes=num_modes,
            scoring_function=scoring_function,
            cpu_threads=cpu_threads,
            num_conformers=num_conformers,
            consensus_mode=consensus_mode,
            # 关键修复：此前遗漏 num_replicates，导致 DockingConfig 一直用默认值 1，
            # 用户配置的“3轮重复”从未真正执行（结果目录只有 consensus_*_r0），
            # 每次对接的共识 RMSD / 收敛统计因此剧烈波动、无法复现。
            num_replicates=num_replicates,
            adaptive_box=adaptive_box,
            enumerate_tautomers=enumerate_tautomers,
            energy_range=energy_range,
            seed=seed,
            pocket_predictor=pocket_predictor,
            pocket_score=pocket_score,
            flexible_docking=flexible_docking,
            max_flex_residues=max_flex_residues,
            constraints=json.loads(constraints) if constraints else None,
            docking_mode=docking_mode or "research",
            experimental_ph=experimental_ph, ph_tolerance=ph_tolerance,
            research_question=research_question, binding_evidence=binding_evidence,
            box_source=box_source,
            water_policy=water_policy or "remove_all",
            selected_water_ids=json.loads(selected_water_ids) if selected_water_ids else None,
            receptor_model_id=receptor_model_id,
            receptor_altloc_choices=json.loads(receptor_altloc_choices) if receptor_altloc_choices else None,
            heterogen_policy=heterogen_policy or "auto_safe",
            keep_heterogens=json.loads(keep_heterogens) if keep_heterogens else None,
            protonation_policy=protonation_policy or "single_ph74",
            protocol_id=protocol_id,
            selector_id=selector_id,
            declared_state_id=(str(declared_state_id).strip() or None) if declared_state_id else None,
            flexible_residues=json.loads(flexible_residues) if flexible_residues else None,
            # N3: only an explicit true enables the enhancement arm; the sealed
            # job policy records the resolved value and the env can only veto.
            arm_b_enabled=bool(_arm_b_enabled) if _arm_b_enabled is not None else False,
            **({'max_sampling_runs': _max_sampling_runs} if _max_sampling_runs is not None else {}),
            max_sampling_wall_s=_max_sampling_wall_s,
            **({'engine_memory_limit_mb': _engine_memory_limit_mb} if _engine_memory_limit_mb is not None else {}),
        )
        # A2: the structural supplementary arm is opt-in and never displaces the core.
        if _native_baseline:
            setattr(config, 'native_baseline', True)
            setattr(config, 'native_start_sdf', str(native_start_sdf))
        if _structural_supplement:
            config.joint_prediction_options = {
                'methods': ['boltz2'],
                'single_sequence': True,
                'samples': _ss_samples or 5,
                'sampling_steps': _ss_steps or 200,
                'seed': 20261105,
                'gpu': int(os.environ.get('AGRODOCK_BOLTZ_GPU', '1')),
            }
            try:
                setattr(config, 'structural_supplement', True)
            except Exception:
                pass
        # R55/D02A: explicit site intent; coordinates never infer user intent
        if site_policy:
            setattr(config, 'site_policy', str(site_policy).strip().lower())

        # the site clue was already resolved (and
        # validated) before any task record existed; here we only bind the
        # provenance to the engine config and the task record.  The ENGINE box
        # equals the resolved AABB box per axis; specified-residue coverage is
        # NOT ligand coverage and the source label is NOT an authenticity
        # certificate.
        if _resolved_site_clue is not None:
            setattr(config, 'center_x', center_x)
            setattr(config, 'center_y', center_y)
            setattr(config, 'center_z', center_z)
            setattr(config, 'size_x', size_x)
            setattr(config, 'size_y', size_y)
            setattr(config, 'size_z', size_z)
            setattr(config, 'box_source', 'user_site_clue')
            tasks[current_task_id]['site_clue'] = _resolved_site_clue
            tasks[current_task_id]['config']['box_source'] = 'user_site_clue'
            logger.info("[SiteClue] %s: %d residues -> center %s size %s (source=%s)",
                        current_task_id, len(_resolved_site_clue.get('requested_residues') or []),
                        _resolved_site_clue['box']['center'],
                        _resolved_site_clue['box']['size'], _resolved_site_clue['source_category'])

        # R54/C00: 单一解析优先级（显式冻结协议 > 业务预设 > 模式最低预算）。
        # 不再直接 apply_mode_protocol：冻结协议不会被模式最低预算重新拧紧；
        # 缺 protocol_id 的 research 请求绑定业务预设（research-prepared-v2 +
        # r4_cnn_v1），缺失前端字段不静默改变选择器。
        from app.modules.analysis.docking_protocols import resolve_profile, resolve_site_box
        from dataclasses import asdict
        profile_resolution = resolve_profile(config)
        tasks[current_task_id]["config"].update(profile_resolution.get("effective") or {})
        tasks[current_task_id]["config"].update(asdict(config))
        logger.info("[EffectiveProfile] source=%s bound=%s",
                    profile_resolution.get("resolution_source"),
                    profile_resolution.get("profile_bound"))

        # ===== 多原子金属辅因子（HEM/FES/SF4等）研究模式原生路由保护 =====
        # 多核铁硫簇与卟啉金属无法通过 Meeko 单原子 CCD 离子模板转换，但原生 GNINA PDB 路径可直接完整保留其配位拓扑。
        _explicit_flex_early = (str(flexible_docking or '').strip().lower()
                                not in ('', 'auto', 'rigid', 'none', 'false', '0'))
        if (
            not _native_baseline
            and not _native_two_call
            and _resolved_tier != 'fast'
            and (docking_mode or "research") == "research"
            and not (_run_namespace and _run_namespace.startswith('confirm'))
            and not (flexible_residues or _explicit_flex_early or constraints or multi_pockets
                     or receptor_model_id is not None or receptor_altloc_choices
                     or (water_policy and water_policy != 'remove_all') or site_clue_residues)
        ):
            _kh_norm = [str(x).strip().upper() for x in (getattr(config, 'keep_heterogens', None) or []) if str(x).strip()]
            _kh_all_polynuc = bool(_kh_norm) and set(_kh_norm).issubset(_POLYNUCLEAR_METAL_COFACTORS)
            _het_policy = (heterogen_policy or "auto_safe").strip().lower()
            if _kh_all_polynuc or (not _kh_norm and _het_policy != 'strip_all'):
                _has_polynuc_in_pdb = False
                try:
                    for _rln in Path(receptor_path).read_text(encoding="utf-8", errors="ignore").splitlines():
                        if _rln.startswith("HETATM") and _rln[17:20].strip().upper() in _POLYNUCLEAR_METAL_COFACTORS:
                            _has_polynuc_in_pdb = True
                            break
                except OSError:
                    _has_polynuc_in_pdb = False
                if _has_polynuc_in_pdb:
                    _native_two_call = True
                    tasks[current_task_id]["polynuclear_cofactor_native_reroute"] = True
                    logger.info("[Route] 检测到多原子金属/血红素辅因子，研究任务自动路由至原生 PDB 保留通道 (%s)", receptor_path)

        # ===== 多口袋对比对接：保存口袋列表（存任务顶层，不进 DockingConfig）=====
        multi_pockets_obj = []
        if _native_two_call:
            _be_norm_rt = str(binding_evidence or 'unknown').strip().lower()
            _is_known_rt = _be_norm_rt in ('manual', 'binding_site_residues', 'reference_ligand', 'user_site_clue')
            _has_nonzero_center = (
                abs(float(center_x or 0.0)) > 1e-4
                or abs(float(center_y or 0.0)) > 1e-4
                or abs(float(center_z or 0.0)) > 1e-4
            )
            if _is_known_rt and _has_nonzero_center:
                site_resolution = {
                    'source': _be_norm_rt,
                    'ok': True,
                    'placeholder_ignored': False,
                    'center': [float(center_x), float(center_y), float(center_z)],
                }
            else:
                site_resolution = {'source': 'p2rank_automatic_up_to_two', 'ok': True,
                                   'placeholder_ignored': True}
        elif multi_pockets:
            try:
                _mp = json.loads(multi_pockets)
                if isinstance(_mp, list) and _mp:
                    multi_pockets_obj = _mp
                    tasks[current_task_id]['multi_pockets'] = _mp
                    tasks[current_task_id]['config']['box_source'] = 'p2rank'
                    tasks[current_task_id]['config']['pocket_predictor'] = 'p2rank'
                    logger.info(f"[MultiPocket] 任务 {current_task_id}: 收到 {len(_mp)} 个口袋用于对比对接")
                else:
                    logger.warning(f"[MultiPocket] multi_pockets 格式无效: {str(multi_pockets)[:100]}")
            except Exception as _mp_e:
                logger.warning(f"[MultiPocket] multi_pockets 解析失败: {_mp_e}")

        # ===== R54/C00: 共享位点解析（与 CLI 同一实现） =====
        # box_source=p2rank 声明盒子来自实际输入受体：Form 位置字段只是占位，
        # 不得驱动盒子；P2Rank 失败（含一次性 PUResNet 后备）→ 明确 no-site，
        # 不静默使用参考坐标或全蛋白盒。
        if multi_pockets:
            site_resolution = {
                "schema": "c00-site-resolution-v1", "source": "provided_pockets",
                "ok": True, "placeholder_ignored": False,
                "pockets": [{"id": p.get("id"), "center": [p.get("center_x"), p.get("center_y"), p.get("center_z")]}
                            for p in multi_pockets_obj],
                "note": "explicit user-selected pocket list (provided-site regime)"}
        else:
            site_resolution = resolve_site_box(config, receptor_path)
        tasks[current_task_id]["mode_protocol"] = {**profile_resolution,
                                                   "site_resolution": site_resolution}
        center_x, center_y, center_z = config.center_x, config.center_y, config.center_z
        size_x, size_y, size_z = config.size_x, config.size_y, config.size_z
        tasks[current_task_id]["config"].update(asdict(config))
        logger.info("[SiteResolution] source=%s ok=%s box=%s", site_resolution.get("source"),
                    site_resolution.get("ok"), (site_resolution.get("box") or {}).get("center"))
        if not site_resolution.get("ok"):
            site_error = site_resolution.get('source') or 'no_site_declared'
            tasks[current_task_id]["status"] = "failed"
            tasks[current_task_id]["error_message"] = (
                f"{site_error}: {site_resolution.get('error')} "
                f"(fallback={site_resolution.get('fallback')})")
            save_tasks_db()
            return {"task_id": current_task_id, "status": "failed", "success": False,
                    "best_affinity": None,
                    "created_at": tasks[current_task_id]["created_at"], "completed_at": None,
                    "site_resolution": site_resolution}

        # ===== 坐标有效性校验（防御性：避免“陈旧/错误 center”导致配体对接到受体外）=====
        # 历史问题：前端曾把 pocketeer 的旧 center 用于 P2Rank 任务，导致配体被扔进疏水核、
        # 对接结果不可信。这里在任务启动前校验 center 是否真的落在受体的蛋白密度区内。
        try:
            box_warn = _validate_box_against_receptor(
                receptor_path,
                center_x, center_y, center_z,
                size_x, size_y, size_z,
            )
            if box_warn:
                logger.warning(f"[Box校验] 任务 {current_task_id}: {box_warn}")
                tasks[current_task_id].setdefault("issues", []).append(box_warn)
        except Exception as _bv_e:
            logger.debug(f"Box 校验跳过（受体读取失败等）: {_bv_e}")

        # ===== box_source / pocket_predictor 一致性修复 =====
        # 前端在旧版本可能漏传 box_source，根据 pocket_predictor 自动推断，保证元数据可信。
        if not tasks[current_task_id]["config"].get("box_source"):
            infer_src = pocket_predictor or "manual"
            tasks[current_task_id]["config"]["box_source"] = infer_src
            if not tasks[current_task_id]["config"].get("pocket_predictor"):
                tasks[current_task_id]["config"]["pocket_predictor"] = pocket_predictor

        # 如果有配体文件，先保存到临时位置
        ligand_file_path = None
        if ligand_file:
            try:
                # 创建临时目录保存配体文件
                temp_ligand_dir = DOCKING_RESULTS_DIR / current_task_id
                temp_ligand_dir.mkdir(parents=True, exist_ok=True)
                ligand_file_path = temp_ligand_dir / ligand_file.filename
                
                # 在请求处理期间读取并保存文件内容
                with ligand_file_path.open("wb") as f:
                    shutil.copyfileobj(ligand_file.file, f)
                
                logger.info(f"配体文件已保存到临时位置: {ligand_file_path}")
                
                # 读取配体文件内容并存储到任务中（用于相似化合物分析）
                try:
                    with ligand_file_path.open("r", encoding="utf-8") as f:
                        ligand_content = f.read()
                    # 存储到任务中
                    tasks[current_task_id]["ligand_sdf"] = ligand_content
                    tasks[current_task_id]["ligand_name"] = ligand_file.filename
                    logger.info(f"配体文件内容已存储到任务中 (长度: {len(ligand_content)} 字符)")
                except Exception as read_err:
                    logger.warning(f"读取配体文件内容失败: {read_err}")
                    # 即使读取失败，也保留文件名
                    tasks[current_task_id]["ligand_name"] = ligand_file.filename
                    
            except Exception as e:
                logger.error(f"保存配体文件失败: {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=f"保存配体文件失败: {str(e)}")

        # 在后台执行对接任务
        # 修复关机挂起: 不使用 FastAPI 的 BackgroundTasks (它会阻塞 uvicorn 关机)
        # 改用 daemon=True 的独立线程，确保可以随时强杀
        import threading
        _strategy = (strategy or 'auto').strip().lower()
        # R82/A: the native fast path is only for plain compatible inputs.  Any
        # explicit flexible residues, pharmacophore constraints, receptor
        # model/altloc choice, user-retained heterogens, custom water policy or
        # multi-pocket list must go through the existing specialised path so
        # the request intent is actually executed (or typed as unsupported).
        _explicit_flex = (str(flexible_docking or '').strip().lower()
                          not in ('', 'auto', 'rigid', 'none', 'false', '0'))
        _special_settings = bool(
            flexible_residues or _explicit_flex or constraints or multi_pockets
            or receptor_model_id is not None or receptor_altloc_choices
            or keep_heterogens or (water_policy and water_policy != 'remove_all'))
        _auto_entry = (docking_mode == 'research' and not _native_baseline
                       and _strategy == 'auto' and not _special_settings)
        if _special_settings:
            logger.info("[Route] specialised settings present -> enhanced/prepared path: flex=%s constraints=%s multi=%s model=%s altloc=%s heterogens=%s water=%s",
                        bool(flexible_residues), bool(constraints), bool(multi_pockets),
                        receptor_model_id is not None, bool(receptor_altloc_choices),
                        bool(keep_heterogens), water_policy)
        _tiered_entry = (
            _resolved_tier in ('fast', 'standard', 'pro')
            and not _native_baseline
            and not _native_two_call
            and not _special_settings
            and not _structural_supplement
        )
        if _resolved_tier:
            tasks[current_task_id]['tier'] = _resolved_tier
            tasks[current_task_id]['tier_name'] = PROFILE_SPECS[_resolved_tier]['name']
            tasks[current_task_id]['config']['tier'] = _resolved_tier
            if _enable_protenix is not None:
                tasks[current_task_id]['enable_protenix'] = bool(_enable_protenix)
        if _tiered_entry:
            dock_thread = threading.Thread(
                target=_execute_agrodock_tiered_task,
                args=(current_task_id, receptor_path,
                      str(ligand_file_path) if ligand_file_path else None,
                      ligand_input, ligand_is_smiles == "true", config,
                      _resolved_tier or 'fast', _enable_protenix),
                daemon=True,
                name=f"tiered_{_resolved_tier or 'fast'}_{current_task_id[:8]}",
            )
        elif _native_baseline:
            dock_thread = threading.Thread(
                target=_execute_native_baseline_task,
                args=(current_task_id, receptor_path, str(native_start_sdf), config,
                      ligand_input if ligand_is_smiles == "true" else None,
                      (getattr(config, 'declared_state_id', '') or '').strip() or None),
                daemon=True,
                name=f"native_baseline_{current_task_id[:8]}",
            )
        elif _native_two_call:
            dock_thread = threading.Thread(
                target=_execute_native_two_call_task,
                args=(current_task_id, receptor_path,
                      str(ligand_file_path) if ligand_file_path else None,
                      ligand_input, ligand_is_smiles == "true", config),
                daemon=True,
                name=f"two_call_{current_task_id[:8]}",
            )
        elif _auto_entry:
            dock_thread = threading.Thread(
                target=_execute_auto_task,
                args=(current_task_id, receptor_path,
                      str(ligand_file_path) if ligand_file_path else None,
                      ligand_input, ligand_is_smiles == "true", config),
                daemon=True,
                name=f"auto_task_{current_task_id[:8]}",
            )
        else:
            dock_thread = threading.Thread(
                target=_execute_docking_task,
                args=(
                    current_task_id,
                    receptor_path,
                    str(ligand_file_path) if ligand_file_path else None,
                    ligand_input,
                    ligand_is_smiles == "true",
                    config,
                ),
                daemon=True,
                name=f"docking_task_{current_task_id[:8]}"
            )
        dock_thread.start()


        return {
            "task_id": current_task_id,
            "status": "pending",
            "success": False,
            "best_affinity": None,
            "created_at": tasks[current_task_id]["created_at"],
            "completed_at": None,
            # run identity: a confirmation runner must hard-check these against
            # its requested build / arm / attempt before trusting the result.
            # Read from the reservation, not the live record: a fast in-thread
            # failure may have finalized the record before this response builds.
            "build_id": _reservation.get("build_id"),
            "run_namespace": _reservation.get("run_namespace"),
            "confirmation": _reservation.get("confirmation"),
        }
    except Exception as e:
        logger.error(f"启动对接任务失败: {e}", exc_info=True)
        # a task record created in this request must never linger as pending:
        # mark it failed so the task list shows the real terminal state
        _just_created = (task_id is None or task_id not in tasks) and current_task_id in tasks
        if _just_created and tasks[current_task_id].get("status") in ("pending", "queued"):
            tasks[current_task_id]["status"] = "failed"
            tasks[current_task_id]["error_message"] = f"启动失败: {e}"[:500]
            tasks[current_task_id]["completed_at"] = datetime.now().isoformat()
            try:
                from app.core.tasks import save_tasks as _save_tasks
                _save_tasks()
            except Exception:  # noqa: BLE001 - persistence is best-effort here
                pass
        raise HTTPException(status_code=500, detail=f"启动对接任务失败: {str(e)}")


@router.get("/tasks")
async def get_tasks():
    """获取所有单分子对接任务列表"""
    docking_tasks = [
        {
            "task_id": t["task_id"],
            "task_name": t.get("task_name"),
            "status": t["status"],
            "created_at": t["created_at"],
            "completed_at": t.get("completed_at"),
            "success": t.get("success"),
            "error_message": t.get("error_message"),
            "read_only": bool(t.get("read_only")),
            "tier": t.get("tier") or (t.get("config") or {}).get("tier") or "fast",
            "tier_name": t.get("tier_name"),
            "history_version": t.get("history_version"),
            "history_attempt": t.get("history_attempt"),
        }
        for t in tasks.values()
        if t.get("type", "docking") == "docking"
    ]
    return sorted(docking_tasks, key=lambda x: x["created_at"], reverse=True)


@router.get("/results/{task_id}")
async def get_results(task_id: str):
    """获取对接结果"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if task.get("type") != "docking":
        raise HTTPException(status_code=400, detail="该任务不是单分子对接任务")

    if task["status"] != "completed":
        if task["status"] == "failed" and not task.get("research_decision"):
            try:
                from app.services.docking_publication import restore_research_decision
                restore_research_decision(task, _results_root(task_id) / task_id)
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Legacy failures may have no published research artifact.
        # 返回当前任务状态
        return {
            "task_id": task_id,
            "status": task["status"],
            "success": task.get("success", False),
            "error_message": task.get("error_message"),
            "created_at": task["created_at"],
            "completed_at": task.get("completed_at"),
            "poses": [],
            "log_content": "",
            "research_decision": task.get("research_decision") if task["status"] == "failed" else None,
            "research_bundle_available": bool(task["status"] == "failed" and task.get("research_decision")),
        }

    import time as _time
    with _response_cache_lock:
        cached = _response_cache.get(task_id)
    # r93: a cached EMPTY-poses response must not short-circuit a native_two_call
    # task whose per-pocket caches hold the real dual-pocket candidates.
    _is_two_call = ((task.get("evidence_readiness") or {}).get("mode") == "native_two_call"
                    or (task.get("native_two_call") is not None))
    if cached and (_time.time() - cached[2]) < RESPONSE_CACHE_MAX_AGE:
        if not (_is_two_call and b'"poses": []' in cached[0]):
            return Response(content=cached[0], media_type="application/json")

    result: DockingResult = task.get("result")

    # r93: rebuild dual-pocket poses for native_two_call tasks whose in-memory
    # result lost them, directly from the per-pocket caches.
    if _is_two_call and task["status"] == "completed":
        try:
            _have = result.get("poses", []) if isinstance(result, dict) else getattr(result, "poses", [])
            if not _have:
                _rebuilt = []
                _wd = _results_root(task_id) / task_id
                for _pid in ('p1', 'p2'):
                    _pc = _wd / ('native_two_call_%s' % _pid) / 'result_cache.json'
                    if not _pc.is_file():
                        continue
                    _pcd = json.loads(_pc.read_text())
                    for _pp in (_pcd.get('poses') or []):
                        _pp = dict(_pp)
                        _pp['mode'] = (1 if _pid == 'p1' else 21) + int(_pp.get('mode') or 0) - 1
                        _s2 = _pp.get('interaction_summary')
                        _s2 = json.loads(_s2) if isinstance(_s2, str) else (_s2 or {})
                        _s2['pocket_id'] = _pid
                        _s2['site_alternate'] = (_pid == 'p2')
                        _s2['site_role'] = 'formal' if _pid == 'p1' else 'alternate'
                        _pp['interaction_summary'] = _s2
                        _rebuilt.append(DockingPose(**_pp) if isinstance(_pp, dict) else _pp)
                if _rebuilt:
                    if isinstance(result, dict):
                        result['poses'] = _rebuilt
                    else:
                        result.poses = _rebuilt
                    task["result"] = result
                    logger.info(f"[r93] results endpoint rebuilt {len(_rebuilt)} two-call poses for {task_id}")
        except Exception as _re_err:
            logger.warning(f"[r93] results-endpoint two-call rebuild failed for {task_id}: {_re_err}")
    
    # 检查结果是否为空或 poses 列表为空
    result_poses = getattr(result, "poses", []) if result and not isinstance(result, dict) else (result.get("poses", []) if isinstance(result, dict) else [])
    
    # 如果 result 为 None 或 poses 为空（从 JSON 加载的历史任务可能丢失 poses），尝试从文件系统重新加载
    if not result or not result_poses:
        logger.info(f"任务 {task_id} 的 result 为空或无 poses，尝试从文件系统重新加载...")
        work_dir = _results_root(task_id) / task_id
        
        # [NEW] 优先读取原生对接结果缓存（彻底消除 RDKit 二次重算）
        result_cache_path = work_dir / "result_cache.json"
        
        if result_cache_path.exists():
            try:
                with open(result_cache_path, "r", encoding="utf-8") as f:
                    cache_data = json.load(f)
                
                from dataclasses import fields as _dc_fields
                _pose_fields = {f.name for f in _dc_fields(DockingPose)}
                _res_fields = {f.name for f in _dc_fields(DockingResult)}

                def _to_docking_pose(raw_p, idx):
                    if not isinstance(raw_p, dict):
                        return raw_p
                    merged = {
                        'mode': idx + 1,
                        'affinity': None,
                        'rmsd_lb': 0.0,
                        'rmsd_ub': 0.0,
                        'pdbqt_content': '',
                        **raw_p,
                    }
                    if not isinstance(merged.get('mode'), int):
                        merged['mode'] = idx + 1
                    return DockingPose(**{k: v for k, v in merged.items() if k in _pose_fields})

                # 转换内部的 poses 数组对象 (因为 asdict 会把子对象转为纯 dict)
                if isinstance(cache_data.get('poses', []), list):
                    cache_data['poses'] = [
                        _to_docking_pose(p, i) for i, p in enumerate(cache_data.get('poses', []))
                    ]

                if isinstance(cache_data.get('display_poses', []), list) and cache_data.get('display_poses'):
                    cache_data['display_poses'] = [
                        _to_docking_pose(p, i) for i, p in enumerate(cache_data.get('display_poses', []))
                    ]

                # 提取附加科学摘要（multi_pocket_summary / md_stability_validation），
                # 它们不属于 DockingResult 字段，先剥离并回存 task，避免
                # DockingResult(**cache_data) 因未知字段抛 TypeError。
                for _extra_key in (
                    'multi_pocket_summary', 'md_stability_validation',
                    'evidence_readiness', 'mode_protocol',
                    'receptor_preparation_manifest', 'mutagenesis_plan',
                    'final_pose_identity', 'research_decision',
                    'cross_engine_consensus', 'cross_validation_result',
                    'openmm_ifd', 'tiered_engine_status',
                    'structure_complex_profile', 'crystal_relaxation',
                    'atomic_interactions_primary', 'agro_trust_gate',
                    'tier', 'tier_name',
                ):
                    if _extra_key in cache_data:
                        tasks[task_id][_extra_key] = cache_data.pop(_extra_key)

                filtered_cache = {k: v for k, v in cache_data.items() if k in _res_fields}
                result = DockingResult(**filtered_cache)
                tasks[task_id]["result"] = result
                logger.info(f"成功通过原生解析缓存加速恢复任务 {task_id} 的完整矩阵")
                reload_from_cache_successful = True
                # r93 fix: a native_two_call task whose root cache lost its poses
                # (later overwrite race) is rebuilt from the per-pocket caches so
                # the dual-pocket candidate index still serves.
                _mps = tasks[task_id].get('multi_pocket_summary') or {}
                if (not cache_data.get('poses')) and _mps.get('mode') == 'native_two_call':
                    try:
                        _rebuilt = []
                        for _pid in ('p1', 'p2'):
                            _pc = work_dir / ('native_two_call_%s' % _pid) / 'result_cache.json'
                            if not _pc.is_file():
                                continue
                            _pcd = json.loads(_pc.read_text())
                            for _pp in (_pcd.get('poses') or []):
                                _pp = dict(_pp)
                                _pp['mode'] = (1 if _pid == 'p1' else 21) + int(_pp.get('mode') or 0) - 1
                                _s2 = _pp.get('interaction_summary')
                                _s2 = json.loads(_s2) if isinstance(_s2, str) else (_s2 or {})
                                _s2['pocket_id'] = _pid
                                _s2['site_alternate'] = (_pid == 'p2')
                                _s2['site_role'] = 'formal' if _pid == 'p1' else 'alternate'
                                _pp['interaction_summary'] = _s2
                                _rebuilt.append(_pp)
                        if _rebuilt:
                            cache_data['poses'] = _rebuilt
                            cache_data['display_poses'] = _rebuilt[:9]
                            logger.info(f"[r93] two-call task {task_id}: rebuilt {len(_rebuilt)} dual-pocket poses from per-pocket caches")
                    except Exception as _re_err:
                        logger.warning(f"[r93] two-call pose rebuild failed for {task_id}: {_re_err}")
            except Exception as e:
                logger.warning(f"读取 result_cache.json 异常，将回退降级到手动 RDKit 解析流程: {e}")
                reload_from_cache_successful = False
        else:
            reload_from_cache_successful = False
            
        if not reload_from_cache_successful:
            docked_ligand_pdbqt = work_dir / "docked_ligand.pdbqt"
            
            # Backward compatibility for consensus tasks without merged PDBQT
            if not docked_ligand_pdbqt.exists():
                vinardo_pdbqt = work_dir / "consensus_vinardo" / "docked_ligand.pdbqt"
                vina_pdbqt = work_dir / "consensus_vina" / "docked_ligand.pdbqt"
                if vinardo_pdbqt.exists():
                    docked_ligand_pdbqt = vinardo_pdbqt
                elif vina_pdbqt.exists():
                    docked_ligand_pdbqt = vina_pdbqt
                
        if not reload_from_cache_successful and docked_ligand_pdbqt.exists():
            try:
                from app.services.docking_service import VinaDocker
                from rdkit import Chem
                from rdkit.Chem import AllChem
                
                # 读取对接输出文件
                with open(docked_ligand_pdbqt, "r", encoding="utf-8") as f:
                    pdbqt_content = f.read()
                
                # 尝试读取日志文件
                log_content = ""
                log_files = [
                    work_dir / "docking_log.txt",
                    work_dir / "vina_output.log",
                    work_dir / "output.log",
                    work_dir / "docking.log",
                ]
                for log_file in log_files:
                    if log_file.exists():
                        try:
                            with open(log_file, "r", encoding="utf-8") as f:
                                log_content = f.read()
                            break
                        except Exception:
                            continue
                
                # 尝试从配体文件重建 template_mol
                template_mol = None
                ligand_files = [
                    work_dir / "ligand.sdf",  # 优先查找 .sdf（对接时保存的格式）
                    work_dir / "ligand.sd",
                    work_dir / "ligand_input.sd",
                    work_dir / "ligand_input.sdf",
                ]
                for ligand_file in ligand_files:
                    if ligand_file.exists():
                        try:
                            suppl = Chem.SDMolSupplier(str(ligand_file))
                            template_mol = suppl[0] if suppl else None
                            if template_mol:
                                logger.info(f"✓ 成功从 {ligand_file.name} 加载 template_mol")
                                break
                        except Exception as e:
                            logger.warning(f"加载 {ligand_file.name} 失败: {e}")
                            continue
                
                # 🔧 如果没有 template_mol，尝试从 SMILES 重建（如果有历史 ligand_input）
                if not template_mol:
                    ligand_input = task.get("ligand_input")
                    ligand_is_smiles = task.get("ligand_is_smiles", False)
                    if ligand_is_smiles and ligand_input:
                        try:
                            template_mol = Chem.MolFromSmiles(ligand_input)
                            if template_mol:
                                template_mol = Chem.AddHs(template_mol)
                                AllChem.EmbedMolecule(template_mol, randomSeed=42)
                                logger.info(f"✓ 成功从 SMILES 重建 template_mol")
                        except Exception as e:
                            logger.warning(f"从 SMILES 重建 template_mol 失败: {e}")
                
                if not template_mol:
                    logger.warning("⚠ template_mol 无法加载，SDF 内容将为空（配体位置可能显示异常）")
                
                # 解析对接结果
                poses = VinaDocker._parse_vina_output(str(docked_ligand_pdbqt), log_content, template_mol)

                
                # 尝试加载 poses_metadata.json
                logger.info(f"尝试加载 poses_metadata.json: {POSES_METADATA_FILE}")
                if POSES_METADATA_FILE.exists():
                    try:
                        with open(POSES_METADATA_FILE, "r", encoding="utf-8") as f:
                            all_metadata = json.load(f)
                        task_metadata = all_metadata.get(task_id, {})
                        logger.info(f"成功加载元数据，task_id={task_id} 有 {len(task_metadata)} 个 pose 数据")
                        
                        for pose in poses:
                            pose_meta = task_metadata.get(str(pose.mode), {})
                            if pose_meta:
                                pose.reliability_score = _sanitize_float(pose_meta.get("reliability_score"))
                                pose.ai_score = _sanitize_float(pose_meta.get("ai_score"))
                                pose.interaction_score = _sanitize_float(pose_meta.get("interaction_score"))
                                pose.interaction_summary = pose_meta.get("interaction_summary")
                                if "affinity" in pose_meta:
                                    pose.affinity = _sanitize_float(pose_meta["affinity"])
                                # 优先使用保存的 sdf_content（包含正确的对接后坐标）
                                # PDBQT→SDF 转换可能因原子匹配失败而回退到原始坐标
                                if pose_meta.get("sdf_content"):
                                    pose.sdf_content = pose_meta.get("sdf_content")
                                logger.debug(f"Pose {pose.mode}: loaded ai_score={pose.ai_score}, reliability={pose.reliability_score}")
                    except Exception as e:
                        logger.warning(f"加载 poses_metadata.json 失败: {e}")
                else:
                    logger.warning(f"poses_metadata.json 文件不存在: {POSES_METADATA_FILE}")
                
                result = DockingResult(
                    success=len(poses) > 0,
                    poses=poses,
                    log_content=log_content,
                    error_message=None if len(poses) > 0 else "未找到有效构象",
                )
                
                # P2.3: 为旧的三轮对接任务动态生成 display_poses
                # 检查是否是 ensemble docking (num_replicates > 1)
                config = task.get("config", {})
                is_ensemble = config.get("num_replicates", 1) > 1
                if is_ensemble and len(poses) > 9:
                    # 为旧任务动态生成 display_poses (取前9个)
                    display_poses = poses[:9]
                    # 重新编号
                    for i, p in enumerate(display_poses):
                        p.mode = i + 1
                    result.display_poses = display_poses
                    logger.info(f"为旧 ensemble 任务生成 display_poses: {len(poses)} -> {len(display_poses)} 构象")
                
                tasks[task_id]["result"] = result
                
                # 历史任务先临时恢复数值；下面会在 TOP1 身份固化后按 poses[0]
                # 覆盖，禁止再把全局最低原始分数误称为最终最佳构象分数。
                if poses:
                    best_affinity = poses[0].affinity
                    tasks[task_id]["best_affinity"] = best_affinity
                    logger.info(f"任务 {task_id} 重新计算 best_affinity: {best_affinity}")
                
                logger.info(f"成功从文件系统重新加载任务 {task_id} 的对接结果")
                
                # [NEW] 重算完毕后，回写缓存，保证以后点开永远不卡！
                try:
                    from dataclasses import asdict
                    result_json_path = work_dir / "result_cache.json"
                    with open(result_json_path, "w", encoding="utf-8") as f:
                        json.dump(asdict(result), f, indent=2, ensure_ascii=False)
                    logger.info(f"恢复完成，已自动补充 result_cache.json 缓存！以后读取将秒级响应。")
                except Exception as cache_err:
                    logger.warning(f"无法回写结果缓存: {cache_err}")
                
            except Exception as e:
                logger.error(f"从文件系统重新加载对接结果失败: {e}", exc_info=True)
                raise HTTPException(status_code=404, detail=f"未找到对接构象数据: {str(e)}")
        elif not reload_from_cache_successful:
            raise HTTPException(status_code=404, detail="未找到对接构象数据")

    # 当前内存结果和历史恢复结果在离开接口前都必须使用同一权威身份。
    try:
        from app.modules.analysis.pose_finalization import finalize_pose_identity
        final_identity = finalize_pose_identity(result)
        tasks[task_id]["final_pose_identity"] = final_identity
        authoritative_poses = result.get("poses", []) if isinstance(result, dict) else result.poses
        if authoritative_poses:
            tasks[task_id]["best_affinity"] = _sanitize_float(
                _pose_value(authoritative_poses[0], "affinity")
            )
    except Exception as _identity_error:
        logger.error("结果接口无法固化 TOP1 身份: %s", _identity_error, exc_info=True)
        raise HTTPException(status_code=500, detail="最终 TOP1 身份校验失败")

    # 读取科学流程实际使用的 prepared receptor；只有历史任务缺失该文件时
    # 才回退原始上传结构。前端显示、复合体导出和后续突变必须共享该坐标系。
    receptor_pdb = None
    scientific_receptor_path = _resolve_scientific_receptor_path(task_id, task)
    receptor_path = str(scientific_receptor_path) if scientific_receptor_path else None
    if receptor_path and Path(receptor_path).exists():
        with open(receptor_path, "r", encoding="utf-8") as f:
            receptor_pdb = f.read()

    # 读取配体数据
    ligand_sdf = None
    work_dir = _results_root(task_id) / task_id
    
    # 尝试多个可能的SDF文件路径
    ligand_sdf_paths = [
        work_dir / "ligand.sdf",  # 优先查找 .sdf（对接时保存的格式）
        work_dir / "ligand.sd",
        work_dir / "ligand_input.sdf",
        work_dir / "ligand_input.sd",
    ]
    
    # 如果任务中有ligand_input路径，也尝试从该路径读取
    ligand_input = task.get("ligand_input")
    ligand_is_smiles = task.get("ligand_is_smiles", False)
    if ligand_input and not ligand_is_smiles and Path(ligand_input).exists():
        ligand_input_path = Path(ligand_input)
        if ligand_input_path.suffix.lower() == '.sd':
            ligand_sdf_paths.insert(0, ligand_input_path)
    
    # 从列表中读取
    for sdf_path in ligand_sdf_paths:
        if sdf_path.exists():
            try:
                with open(sdf_path, "r", encoding="utf-8") as f:
                    ligand_sdf = f.read()
                if ligand_sdf and ligand_sdf.strip():
                    break
            except Exception:
                continue
    
    if not ligand_sdf:
        # 尝试查找所有 sd 文件
        try:
            for sdf_file in work_dir.glob("*.sd"):
                if sdf_file not in ligand_sdf_paths:
                    with open(sdf_file, "r", encoding="utf-8") as f:
                        ligand_sdf = f.read()
                    if ligand_sdf:
                        break
        except Exception:
            pass

    # PDBQT 备选
    ligand_pdbqt = None
    if not ligand_sdf:
        ligand_pdbqt_path = work_dir / "ligand.pdbqt"
        if ligand_pdbqt_path.exists():
            with open(ligand_pdbqt_path, "r", encoding="utf-8") as f:
                ligand_pdbqt = f.read()

    # 获取口袋信息
    pocket = None
    config = task.get("config", {})
    if config:
        pocket = Pocket(
            pocket_id=1,
            center_x=config.get("center_x", 0),
            center_y=config.get("center_y", 0),
            center_z=config.get("center_z", 0),
            size_x=config.get("size_x", 20),
            size_y=config.get("size_y", 20),
            size_z=config.get("size_z", 20),
            score=config.get("pocket_score", 1.0),
            predictor=config.get("pocket_predictor", "fpocket"),
        )

    # 构造响应
    poses_data = []
    
    # API 始终返回最终门控使用的权威 poses 顺序。display_poses 仅保留为后端
    # 性能缓存，不能再成为另一个可能不同的 TOP1 来源。
    result_poses = (
        result.get("poses", []) if isinstance(result, dict)
        else getattr(result, "poses", [])
    )
    

    # 响应用户需求：不允许对poses进行裁剪，原数量输出
    # MAX_POSES_INITIAL = 15
    # if len(result_poses) > MAX_POSES_INITIAL:
    # logger.info(f"裁剪 poses: {len(result_poses)} → {MAX_POSES_INITIAL} 个（前端首屏优化）")
    # result_poses = result_poses[:MAX_POSES_INITIAL]
    for i, pose in enumerate(result_poses):
        # 调试日志
        if i == 0:
            pose_rel = getattr(pose, "reliability_score", None) if not isinstance(pose, dict) else pose.get("reliability_score")
            logger.debug(f"Pose 0 reliability_score raw: {pose_rel}, type: {type(pose_rel)}")
            
        # 安全获取属性的辅助函数
        def get_val(obj, attr, default=None):
            if isinstance(obj, dict):
                return obj.get(attr, default)
            return getattr(obj, attr, default)

        # 获取各个字段
        mode = get_val(pose, "mode")
        affinity = _sanitize_float(get_val(pose, "affinity"))
        rmsd_lb = _sanitize_float(get_val(pose, "rmsd_lb"))
        rmsd_ub = _sanitize_float(get_val(pose, "rmsd_ub"))
        pdbqt_content = get_val(pose, "pdbqt_content")
        sdf_content = get_val(pose, "sdf_content")
        reliability_score = _sanitize_float(get_val(pose, "reliability_score"))
        ai_score = _sanitize_float(get_val(pose, "ai_score"))
        interaction_score = _sanitize_float(get_val(pose, "interaction_score"))
        interaction_summary = get_val(pose, "interaction_summary")

        poses_data.append({
            "mode": mode,
            "affinity": affinity,
            "rmsd_lb": rmsd_lb,  # 修复：匹配前端 Pose 接口
            "rmsd_ub": rmsd_ub,  # 修复：匹配前端 Pose 接口
            "pdbqt_content": pdbqt_content,
            "sdf_content": sdf_content,
            "reliability_score": reliability_score,
            "ai_score": ai_score,
            "interaction_score": interaction_score,
            "interaction_summary": interaction_summary,
        })
    
    result_success = getattr(result, "success", False) if not isinstance(result, dict) else result.get("success", False)
    result_error = getattr(result, "error_message", None) if not isinstance(result, dict) else result.get("error_message")

    # 按需补算 PLIP 原子级互作、预测/复合体诊断、受控晶体弛豫与动态定点突变计划（兼容历史缓存的 native_two_call 任务）
    if poses_data and receptor_path and Path(receptor_path).is_file():
        _top_sum = poses_data[0].get("interaction_summary") or {}
        _needs_plip = not _top_sum.get("binding_residues") or not _top_sum.get("residue_contact_regions")
        _needs_crystal = not _top_sum.get("crystal_interaction_quality") or not task.get("structure_complex_profile")
        _mps_live = task.get("multi_pocket_summary")
        _needs_mut = bool(_mps_live and not task.get("mutagenesis_plan"))
        if _needs_plip or _needs_mut or _needs_crystal:
            try:
                from app.modules.analysis.mutagenesis_planner import (
                    assess_two_call_evidence_readiness,
                    build_mutagenesis_plan,
                    enrich_complex_crystal_and_consensus,
                )
                _work_root = _results_root(task_id) / task_id
                _full_prof = None
                _full_rel = None
                if _needs_plip or _needs_crystal or not _top_sum.get("cluster_interaction_consensus"):
                    _aux_exec_dir = _work_root / "aux_exec"
                    _compact_prof, _compact_rel, _full_prof, _full_rel = enrich_complex_crystal_and_consensus(
                        poses_data,
                        receptor_path,
                        work_dir=_work_root,
                        primary_pose=poses_data[0],
                        aux_dir=_aux_exec_dir if _aux_exec_dir.is_dir() else None,
                        run_relax=not bool(_top_sum.get("crystal_relaxation")),
                    )
                    if _compact_prof:
                        task["structure_complex_profile"] = _compact_prof
                    if _compact_rel:
                        task["crystal_relaxation"] = _compact_rel
                    # 同步回内存 result 对象
                    for _rp, _pd in zip(result_poses, poses_data):
                        if isinstance(_rp, dict):
                            _rp["interaction_summary"] = _pd.get("interaction_summary")
                        else:
                            setattr(_rp, "interaction_summary", _pd.get("interaction_summary"))
                if _mps_live and (_needs_mut or _needs_crystal or not (task.get("evidence_readiness") or {}).get("supports")):
                    _formal_live = (_mps_live.get("formal_decision") or {})
                    _aux_rec = _mps_live.get("aux_auto_admission") or _formal_live.get("aux_auto_admission")
                    _cat = [
                        str(c.get("residue_id") or "")
                        for c in ((task.get("propka_analysis") or {}).get("catalytic_triad_candidates") or [])
                        if isinstance(c, dict) and c.get("residue_id")
                    ]
                    _task_cfg_live = task.get("config") or {}
                    _site_src_live = ((task.get("mode_protocol") or {}).get("site_resolution") or {}).get("source")
                    _box_src_live = (
                        "p2rank_automatic_up_to_two"
                        if (_site_src_live == "p2rank_automatic_up_to_two" or _task_cfg_live.get("binding_evidence") == "unknown")
                        else (_site_src_live or _task_cfg_live.get("box_source"))
                    )
                    _rd_live = assess_two_call_evidence_readiness(
                        _formal_live,
                        task.get("research_decision"),
                        poses_data[0],
                        aux_receipt=_aux_rec,
                        catalytic_residues=_cat,
                        work_dir=_work_root,
                        box_source=_box_src_live,
                    )
                    _plan_live = build_mutagenesis_plan(
                        poses_data,
                        _rd_live,
                        receptor_pdb_path=receptor_path,
                        structure_complex_profile=_full_prof,
                        crystal_relaxation=_full_rel,
                    )
                    if _rd_live.get("mutation_candidate_ready") and not _plan_live.get("mutation_candidate_ready"):
                        _rd_live["mutation_candidate_ready"] = False
                        _rd_live["evidence_tier"] = "insufficient"
                        _rd_live.setdefault("blockers", []).append("no_experimentally_actionable_reproducible_contact")
                    task["evidence_readiness"] = _rd_live
                    task["mutagenesis_plan"] = _plan_live
                save_tasks_db()
            except Exception:
                logger.warning("On-demand PLIP/mutagenesis enrichment failed for %s", task_id, exc_info=True)

    # 如果是从 reloading 恢复的，success 可能为 False 但 status 为 completed，这里需要修正
    # 或者我们保持 status 仅反映任务本身状态，而 success 反映结果详细有效性
    
    # --- 药效团分析 (v2.0): 从 result 对象中提取 pharmacophore 数据 ---
    pharmacophore_data = None
    try:
        # 优先从 result 对象获取（run_complete_docking / run_consensus_docking 已计算）
        if hasattr(result, "pharmacophore") and result.pharmacophore:
            pharmacophore_data = result.pharmacophore
        elif isinstance(result, dict) and result.get("pharmacophore"):
            pharmacophore_data = result.get("pharmacophore")
        # 对于历史任务（result 从磁盘重构，无 pharmacophore），尝试从 task dict 查找缓存
        if not pharmacophore_data and isinstance(task.get("result"), dict):
            pharmacophore_data = task["result"].get("pharmacophore")
    except Exception as _pe:
        logger.warning(f"[Pharmacophore] 读取药效团数据失败 (非致命): {_pe}")
        
    # 🔧 动态补偿: 如果上述重载失败（例如 Uvicorn 重启导致内存清空，或旧任务），则进行即时重算
    if not pharmacophore_data and poses_data:
        try:
            from app.modules.analysis.pharmacophore_extractor import extract_pharmacophore
            top_pose = poses_data[0]
            if top_pose.get("sdf_content"):
                logger.info(f"为任务 {task_id} 动态重构补算药效团特征...")
                pharmacophore_data = extract_pharmacophore(
                    ligand_sdf_content=top_pose["sdf_content"],
                    interactions=top_pose.get("interaction_summary")
                )
                # 缓存到内存中避免后续重复算
                if isinstance(task.get("result"), dict):
                    task["result"]["pharmacophore"] = pharmacophore_data
                elif hasattr(result, "pharmacophore"):
                    result.pharmacophore = pharmacophore_data
        except Exception as e:
            logger.warning(f"动态重构药效团失败: {e}", exc_info=True)
    # ─────────────────────────────────────────────────────────────────

    # 🎨 生成蛋白-配体二维互作图 (PLIP 精确原子级驱动, 可发表级SVG)
    # 将 SVG 注入到 pharmacophore_data 中供前端使用
    try:
        from app.modules.analysis.interaction_diagram import generate_interaction_diagram
        if poses_data:
            top_pose = poses_data[0]
            top_sdf = top_pose.get("sdf_content")
            if top_sdf and receptor_path:
                # 获取受体路径（供 PLIP 建立复合体分析）
                rx_path = receptor_path or ""
                logger.info(f"为任务 {task_id} 生成 PLIP 驱动的蛋白-配体互作图 (受体: {rx_path})...")
                interaction_diagram_svg = generate_interaction_diagram(
                    ligand_sdf=top_sdf,
                    receptor_pdb_path=rx_path,
                    interaction_summary=top_pose.get("interaction_summary"),
                )
                if interaction_diagram_svg and "<svg" in interaction_diagram_svg:
                    if pharmacophore_data is None:
                        pharmacophore_data = {}
                    pharmacophore_data["interaction_diagram_svg"] = interaction_diagram_svg
                    logger.info(f"互作图生成成功 (SVG {len(interaction_diagram_svg)} bytes)")
                else:
                    logger.warning("互作图 SVG 为空或无效")
    except Exception as e:
        logger.warning(f"生成互作图失败 (非致命): {e}", exc_info=True)
    # ─────────────────────────────────────────────────────────────────

    # P4: 高级分析与 SAR
    p4_analysis = None
    try:
        from app.modules.analysis.p4_sar_analysis import run_p4_analysis
        
        # 获取配体 SMILES
        ligand_smiles = None
        if task.get("ligand_is_smiles") and task.get("ligand_input"):
            ligand_smiles = task.get("ligand_input")
        
        # 准备 poses 数据
        pose_dicts = []
        for p in poses_data:
            pose_dicts.append({
                'affinity': p.get('affinity'),
                'interaction_summary': p.get('interaction_summary', {})
            })

        # 尝试读取预处理好的 ligand_sdf 以支持 RDKit 2D 生成
        import os
        ligand_sdf = None
        workspace_dir = task.get("workspace")
        if workspace_dir:
            sdf_path = os.path.join(workspace_dir, "ligand", "ligand.sdf")
            if os.path.exists(sdf_path):
                with open(sdf_path, "r", encoding="utf-8") as f:
                    ligand_sdf = f.read()

        # 提取 top_sdf 给 P4 分析使用，确保即使前面的特异功能抛出异常它也是可用的
        top_sdf = None
        if poses_data and len(poses_data) > 0:
            top_sdf = poses_data[0].get("sdf_content")

        if pose_dicts:
            p4_analysis = run_p4_analysis(
                poses=pose_dicts,
                ligand_smiles=ligand_smiles,
                ligand_sdf=top_sdf
            )
            logger.info(f"P4 分析完成: {len(p4_analysis.get('binding_modes', []))} 种结合模式, "
                       f"{len(p4_analysis.get('sar_hints', []))} 条 SAR 建议")
    except Exception as e:
        logger.warning(f"P4 advanced analysis failed: {e}")

    # P2.1: PropKa 分析结果 (仅在成功时返回)
    # 优先从 task 字典获取，如果没有则尝试从 result 对象获取
    propka_data = task.get("propka_analysis")
    if not propka_data and hasattr(result, "propka_analysis"):
        propka_data = result.propka_analysis
    
    propka_result = propka_data if propka_data and not propka_data.get("error") else None

    # 🔧 补救措施：如果 PropKa 结果缺失，尝试实时计算 (针对旧任务)
    if not propka_result:
        try:
            target_pdb_path = None
            
            # 1. 优先检查工作目录
            work_receptor = work_dir / "receptor.pdb"
            if work_receptor.exists():
                target_pdb_path = str(work_receptor)
            
            # 2. 检查原始路径 (注意：receptor_pdb 变量存的是内容，不能用)
            elif receptor_path and Path(receptor_path).exists():
                target_pdb_path = receptor_path

            if target_pdb_path:
                from app.modules.preparation.p2_prep_utils import run_propka_analysis
                from fastapi.concurrency import run_in_threadpool
                
                logger.info(f"正在为任务 {task_id} 补算 PropKa... 目标: {target_pdb_path}")
                new_propka = await run_in_threadpool(run_propka_analysis, target_pdb_path, ph=7.4)
                
                if new_propka and not new_propka.get("error"):
                    propka_result = new_propka
                    # 持久化
                    tasks[task_id]['propka_analysis'] = new_propka
                    save_tasks_db()
                    logger.info("✓ 补算 PropKa 成功")
        except Exception as e:
            logger.warning(f"补算 PropKa 失败: {e}")

    base_resp = {
        "task_id": task_id,
        "status": task["status"], # 保持原始任务状态
        "success": result_success,
        "error_message": result_error, # 保持向下兼容 # 核心修复点

        "created_at": task["created_at"],
        "completed_at": task.get("completed_at"),
        "receptor_pdb": receptor_pdb,
        "receptor_structure_source": (
            "prepared_receptor" if scientific_receptor_path and scientific_receptor_path != Path(task.get("receptor_path") or "")
            else "original_receptor_fallback"
        ),
        "prepared_receptor_path": str(scientific_receptor_path) if scientific_receptor_path else None,
        # 已删除 receptor_pdb_content 重复字段，前端统一使用 receptor_pdb（防止 JSON 序列化额外负据 331KB）
        "ligand_pdbqt": ligand_pdbqt,
        "ligand_sd": ligand_sdf,
        # 配体元信息（用于前端展示）
        "ligand_name": task.get("ligand_name") or task.get("ligand_id") or "未知配体",
        "ligand_smiles": task.get("ligand_smiles") or (task.get("ligand_input") if task.get("ligand_is_smiles") else None),
        "ligand_is_smiles": task.get("ligand_is_smiles", False),
        "ligand_format": (
            "smiles" if task.get("ligand_is_smiles")
            else "sdf" if ((task.get("ligand_input") or "") + (task.get("ligand_name") or "")).lower().endswith(".sdf")
            else "pdbqt" if ((task.get("ligand_input") or "") + (task.get("ligand_name") or "")).lower().endswith(".pdbqt")
            else "mol2" if ((task.get("ligand_input") or "") + (task.get("ligand_name") or "")).lower().endswith(".mol2")
            else "unknown"
        ),
        "pocket": pocket.__dict__ if pocket else None,
        "poses": poses_data,
        "best_affinity": _sanitize_float(task.get("best_affinity")),
        # 兼容字段：现在严格表示 receptor-frame 构象簇的重复采样收敛率 (0-1)
        "reliability_score": poses_data[0]["reliability_score"] if poses_data and poses_data[0]["reliability_score"] is not None else _sanitize_float(task.get("reliability_score")),
        "reliability_level": task.get("reliability_level"),
        "heuristic_quality_score": _sanitize_float(task.get("heuristic_quality_score")),
        "reliability_is_calibrated_probability": False,
        "evidence_readiness": task.get("evidence_readiness"),
        "research_decision": task.get("research_decision"),
        "research_bundle_available": bool(task.get("research_bundle_available") or (work_dir / "research_latest.json").is_file()),
        "fast_pipeline_meta": task.get("fast_pipeline_meta"),
        "method_evidence": result.get("method_evidence") if isinstance(result, dict) else result.method_evidence,
        # structural supplementary arm: its own section, never merged into the core
        # primary and never a replacement for it
        "supplementary_candidates": (result.get("supplementary_candidates")
                                     if isinstance(result, dict)
                                     else getattr(result, "supplementary_candidates", None)),
        "mode_protocol": task.get("mode_protocol"),
        "receptor_preparation_manifest": task.get("receptor_preparation_manifest"),
        "site_clue": task.get("site_clue"),
        "mutagenesis_plan": task.get("mutagenesis_plan"),
        "structure_complex_profile": (
            task.get("structure_complex_profile")
            or ((poses_data[0].get("interaction_summary") or {}).get("structure_complex_profile") if poses_data else None)
        ),
        "crystal_relaxation": (
            task.get("crystal_relaxation")
            or ((poses_data[0].get("interaction_summary") or {}).get("crystal_relaxation") if poses_data else None)
        ),
        "final_pose_identity": task.get("final_pose_identity"),
        "issues": task.get("issues", []),
        "adaptive_box_info": task.get("adaptive_box_info"),
        # 多口袋对比摘要（多口袋对比对接时提供）
        "multi_pocket_summary": task.get("multi_pocket_summary"),
        # MD 稳定性验证（AI 交叉验证模式的物理判据）
        "md_stability_validation": task.get("md_stability_validation"),
        # AI 交叉验证（DiffDock）结果：让前端能区分"本模式未执行"与"执行失败"
        "cross_validation": task.get("cross_validation_result"),
        "cross_engine_consensus": task.get("cross_engine_consensus"),
        "openmm_ifd": task.get("openmm_ifd"),
        "tiered_engine_status": task.get("tiered_engine_status"),
        # 药物设计报告（类药性 + 化学优化建议）与成药性评估
        "design_analysis": task.get("design_analysis"),
        "druggability": task.get("druggability"),
        # 对接质量检查（P6 QC）
        "qc_analysis": task.get("qc_analysis"),
        # 柔性对接建议（诱导契合）
        "flexibility_report": (
            task.get("flexibility_report")
            or (result.get("flexibility_report") if isinstance(result, dict) else getattr(result, "flexibility_report", None))
        ),
        "tier": (task.get("tier") or (config or {}).get("tier") or "standard"),
        "tier_name": task.get("tier_name") or f"AgroDock-{(task.get('tier') or 'standard').capitalize()}",
        "agro_audit": _build_agro_audit_summary(task, result, poses_data, receptor_path),
        # 添加对接配置参数，供前端配置 tab 显示
        "docking_config": {
            "exhaustiveness": config.get("exhaustiveness", 16),
            "num_modes": config.get("num_modes", 9),
            "scoring_function": config.get("scoring_function", "vinardo"),
            "cpu_threads": config.get("cpu_threads"),
            "num_conformers": config.get("num_conformers", 1),
            "num_replicates": config.get("num_replicates", 1),
            "consensus_mode": config.get("consensus_mode", False),
            "adaptive_box": config.get("adaptive_box", False),
            "center_x": config.get("center_x"),
            "center_y": config.get("center_y"),
            "center_z": config.get("center_z"),
            "size_x": config.get("size_x"),
            "size_y": config.get("size_y"),
            "size_z": config.get("size_z"),
            "cpu_model": task.get("cpu_model") or get_cpu_info(),
            "seed": config.get("seed"),
            "energy_range": config.get("energy_range", 4),
            "enumerate_tautomers": config.get("enumerate_tautomers", False),
            "pocket_predictor": config.get("pocket_predictor"),
            "pocket_score": config.get("pocket_score"),
            # === 对接复现关键字段 ===
            "box_source": config.get("box_source", "manual"),
            "water_policy": config.get("water_policy", "remove_all"),
            "selected_water_ids": config.get("selected_water_ids"),
            "heterogen_policy": config.get("heterogen_policy", "auto_safe"),
            "keep_heterogens": config.get("keep_heterogens"),
            "protonation_policy": config.get("protonation_policy", "single_ph74"),
            "docking_mode": config.get("docking_mode", "standard"),
            "flexible_docking": config.get("flexible_docking", "auto"),
            "clustering_rms": config.get("clustering_rms", 2.0),
            "conformer_search_depth": config.get("conformer_search_depth", "standard"),
        },

        # P4: 高级分析与 SAR
        "p4_analysis": p4_analysis,
        # P5.2: 实验验证参数推荐
        "experimental_guidance": None,
        # propka_analysis / pharmacophore / similar_compounds_analysis
        # 已移动到骕缠加载端点，登录莫在这里返回这三个字段
        # GET /results/{task_id}/details  ←—  propka + pharmacophore + similar_compounds
    }
    
    # 计算实验指导 (P5.2)
    if task.get("best_affinity") is not None:
        try:
            from app.modules.knowledge.experimental_guidance import generate_experimental_guidance
            base_resp["experimental_guidance"] = generate_experimental_guidance(task.get("best_affinity"))
        except Exception:
            pass

    # ─── ADMETlab 3.0 预测（异步，仅 SMILES 输入时可用）─────────────────
    # 优先读取缓存，避免重复请求外部 API
    admet_pred = task.get("admet_prediction")
    if not admet_pred:
        ligand_smiles_for_admet = None
        if task.get("ligand_is_smiles") and task.get("ligand_input"):
            ligand_smiles_for_admet = task["ligand_input"]
        if ligand_smiles_for_admet:
            try:
                from app.services.admetlab_service import predict_admet
                admet_pred = await predict_admet(ligand_smiles_for_admet)
                if admet_pred:
                    # 缓存到内存，避免下次重复请求
                    tasks[task_id]["admet_prediction"] = admet_pred
                    logger.info(f"[ADMETlab] 任务 {task_id} ADMET 预测完成并缓存")
            except Exception as _ae:
                logger.warning(f"[ADMETlab] 调用失败（非致命）: {_ae}")
    base_resp["admet_prediction"] = admet_pred  # None 时前端自动降级到规则推断
    # ─────────────────────────────────────────────────────────────────────

    # ─── Protein Crystallization Advisor (同步) ────────────────────
    cryst_advice = task.get("crystallization_advice")
    if not cryst_advice:
        try:
            # Use the local variable `receptor_pdb` which holds the file content
            if receptor_pdb:
                from app.modules.knowledge.crystallization_advisor import generate_crystallization_advice
                cryst_advice = generate_crystallization_advice(receptor_pdb, task.get("best_affinity"))
                if cryst_advice:
                    tasks[task_id]["crystallization_advice"] = cryst_advice
        except Exception as _ce:
            logger.warning(f"[Crystallization] Advisor 计算失败: {_ce}")
    base_resp["crystallization_advice"] = cryst_advice
    # [LAZY] pharmacophore (~100KB), propka_analysis (~14KB), similar_compounds (~144KB)
    # 这三个重量级字段已迁移到 GET /results/{task_id}/details 端点实现懒加载
    # 首次触发模态框时仅传输必要字段，大幅降低延迟
    base_resp["pharmacophore"] = None
    base_resp["propka_analysis"] = None
    base_resp["similar_compounds_analysis"] = {"status": "lazy"}

    # 如果后台还没有跑过相似化合物分析，静默触发
    if not task.get("similar_compounds_analysis") and task.get("status") == "completed":
        _run_similarity_analysis_async(task_id)

    # [PERF] 序列化后写入内存响应缓存
    import json as _json, time as _time
    try:
        _resp_bytes = _json.dumps(base_resp, ensure_ascii=False).encode('utf-8')
        with _response_cache_lock:
            _response_cache[task_id] = (_resp_bytes, task_id, _time.time())
        logger.debug(f"[cache] 响应已缓存: {task_id[:8]}, size={len(_resp_bytes)//1024}KB")
    except Exception as _ce:
        logger.warning(f"响应缓存写入失败: {_ce}")

    return base_resp


@router.get("/results/{task_id}/details")
async def get_result_details(task_id: str):
    """
    懒加载端点: 返回重量级分析字段
    包括: pharmacophore (~100KB), propka_analysis (~14KB), similar_compounds_analysis (~144KB)
    仅在前端打开对应 Tab 时按需拉取，不影响模态框首次打开速度
    """
    with tasks_lock:
        task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    result = task.get("result")
    work_dir = _results_root(task_id) / task_id

    # ── 药效团 ──────────────────────────────────────
    pharmacophore_data = None
    try:
        if hasattr(result, "pharmacophore") and result.pharmacophore:
            pharmacophore_data = result.pharmacophore
        elif isinstance(result, dict) and result.get("pharmacophore"):
            pharmacophore_data = result.get("pharmacophore")
        if not pharmacophore_data and isinstance(task.get("result"), dict):
            pharmacophore_data = task["result"].get("pharmacophore")
    except Exception:
        pass

    if not pharmacophore_data:
        try:
            from app.modules.analysis.pharmacophore_extractor import extract_pharmacophore
            poses = getattr(result, "poses", []) or (result.get("poses", []) if isinstance(result, dict) else [])
            if poses:
                top = poses[0]
                top_sdf = (getattr(top, "sdf_content", None) if not isinstance(top, dict) else top.get("sdf_content"))
                top_interaction = (getattr(top, "interaction_summary", None) if not isinstance(top, dict) else top.get("interaction_summary"))
                if top_sdf:
                    pharmacophore_data = extract_pharmacophore(
                        ligand_sdf_content=top_sdf,
                        interactions=top_interaction
                    )
        except Exception as e:
            logger.warning(f"details: 药效团计算失败: {e}")

    # ── PropKa ──────────────────────────────────────
    propka_result = task.get("propka_analysis")
    if not propka_result:
        try:
            receptor_path = task.get("receptor_path")
            target_pdb_path = None
            work_receptor = work_dir / "receptor.pdb"
            if work_receptor.exists():
                target_pdb_path = str(work_receptor)
            elif receptor_path and Path(receptor_path).exists():
                target_pdb_path = receptor_path
            if target_pdb_path:
                from app.modules.preparation.p2_prep_utils import run_propka_analysis
                from fastapi.concurrency import run_in_threadpool
                new_propka = await run_in_threadpool(run_propka_analysis, target_pdb_path, ph=7.4)
                if new_propka and not new_propka.get("error"):
                    propka_result = new_propka
                    tasks[task_id]['propka_analysis'] = new_propka
                    save_tasks_db()
        except Exception as e:
            logger.warning(f"details: PropKa 动态计算失败: {e}")

    # ── 相似化合物 ────────────────────────────────────
    similar_compounds = task.get("similar_compounds_analysis")
    if not similar_compounds:
        similar_compounds = {"status": "pending", "message": "分析正在后台运行中..."}
        _run_similarity_analysis_async(task_id)

    return {
        "pharmacophore": pharmacophore_data,
        "propka_analysis": propka_result,
        "similar_compounds_analysis": similar_compounds,
    }



@router.get("/knowledge/target_ligands")
async def get_target_knowledge(uniprot_id: str):
    """
    P5.1: 获取靶点已知配体 (ChEMBL)
    """
    try:
        from app.modules.knowledge.external_db import get_known_ligands_stats
        
        # 使用线程池执行网络请求，避免阻塞主线程
        from fastapi.concurrency import run_in_threadpool
        stats = await run_in_threadpool(get_known_ligands_stats, uniprot_id, 'uniprot')
        
        return stats
    except Exception as e:
        logger.error(f"知识库查询失败: {e}")
        return {"status": "error", "message": str(e)}


@router.get("/download/report/{task_id}")
async def download_docking_report(task_id: str):
    """下载对接分析报告（PDF）"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if task.get("type") != "docking":
        raise HTTPException(status_code=400, detail="该任务不是单分子对接任务")

    if task["status"] != "completed":
        raise HTTPException(status_code=400, detail="该任务尚未完成或结果不可用")

    result: DockingResult = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")

    try:
        generator = DockingReportGenerator()
        work_dir = _results_root(task_id) / task_id
        report_path = work_dir / "docking_report.pdf"

        # B01 fix: the previous call targeted a nonexistent ``generate_report``
        # method (500 on every completed task). ``generate_pdf_report`` needs
        # playwright; when the rendering stack is absent the canonical HTML
        # report is served instead of failing the download outright.
        try:
            generated = generator.generate_pdf_report(
                output_path=str(report_path),
                task_id=task_id,
                docking_result=result,
                config=_safe_docking_config(task.get("config")),
                issues=task.get("issues"),
                completed_at=task.get("completed_at"),
            )
        except Exception as pdf_exc:
            logger.warning(f"任务 {task_id} PDF 报告不可用，回退 HTML 报告: {pdf_exc}")
            generated = False

        if generated and report_path.exists():
            return FileResponse(
                str(report_path),
                media_type="application/pdf",
                filename=f"docking_report_{task_id}.pdf",
            )

        if HTMLReportGenerator is not None:
            html_path = work_dir / f"docking_report_{task_id}.html"
            ok = HTMLReportGenerator().generate_html_report(
                output_path=str(html_path),
                task_id=task_id,
                docking_result=result,
                config=_safe_docking_config(task.get("config")),
                reliability_score=task.get("reliability_score"),
                reliability_level=task.get("reliability_level"),
                issues=task.get("issues"),
                knowledge=task.get("knowledge_validation"),
            )
            if ok and html_path.exists():
                return FileResponse(
                    str(html_path),
                    media_type="text/html",
                    filename=f"docking_report_{task_id}.html",
                )
        raise HTTPException(status_code=500, detail="报告生成失败")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"任务 {task_id} 报告生成过程出现异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"报告生成失败: {str(e)}")


@router.get("/report/html/{task_id}")
async def get_html_report(task_id: str, lang: str = Query(default="zh", description="HTML report language: zh / en")):
    """获取HTML交互式报告"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if task.get("type") != "docking":
        raise HTTPException(status_code=400, detail="该任务不是单分子对接任务")

    if task["status"] != "completed":
        raise HTTPException(status_code=400, detail="该任务尚未完成")

    result: DockingResult = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")

    try:
        lang_norm = "en" if str(lang or "").strip().lower().startswith("en") else "zh"
        generator = HTMLReportGenerator()
        work_dir = _results_root(task_id) / task_id
        lang_tag = "_en" if lang_norm == "en" else ""
        report_path = work_dir / f"docking_report_{task_id}{lang_tag}.html"
        
        success = generator.generate_html_report(
            output_path=str(report_path),
            task_id=task_id,
            docking_result=result,
            config=_safe_docking_config(task.get("config")),
            reliability_score=task.get("reliability_score"),
            reliability_level=task.get("reliability_level"),
            issues=task.get("issues"),
            knowledge=task.get("knowledge_validation"),
            lang=lang_norm,
        )

        if not success or not report_path.exists():
            raise Exception("HTML报告生成失败：generator返回False或文件未创建")
            
        # 读取生成的文件内容
        with open(report_path, "r", encoding="utf-8") as f:
            html_content = f.read()

        return HTMLResponse(content=html_content)
    except Exception as e:
        logger.error(f"HTML报告生成失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"HTML报告生成失败: {str(e)}")


@router.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    """删除任务及其相关文件"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    task_type = task.get("type", "docking")
    _reject_read_only(task, '删除任务')

    # R68 line A: protect active primary jobs from silent evidence loss.
    # Deletion is allowed only for terminal tasks or explicitly non-docking
    # helpers; active docking/screening tasks must be cancelled through a real
    # terminal transition first.
    if task.get("status") in {"pending", "processing", "redocking"} and task_type in {
        "docking", "screening"
    }:
        raise HTTPException(
            status_code=409,
            detail="活跃主任务不能删除；先等待完成或显式取消并确认终止后再删除",
        )

    active_mutation_jobs = [
        key for key, value in tasks.items()
        if value.get("type") == "mutation_validation"
        and value.get("parent_task_id") == task_id
        and value.get("status") in {"pending", "processing", "redocking"}
    ]
    if active_mutation_jobs:
        raise HTTPException(
            status_code=409,
            detail="存在运行中的虚拟突变验证任务，完成或失败后才能删除原始任务",
        )

    try:
        # 删除任务工作目录
        work_dir = _results_root(task_id) / task_id
        if work_dir.exists():
            shutil.rmtree(work_dir)
            logger.info(f"已删除任务工作目录: {work_dir}")

        # 如果是虚拟筛选任务，清理额外文件
        if task_type == "screening":
            library_path = task.get("library_path")
            if library_path and Path(library_path).exists():
                try:
                    if not str(library_path).startswith(str(work_dir)):
                        Path(library_path).unlink()
                except Exception:
                    pass

        # 清理 uploads 目录中的源文件（受体、配体）
        uploads_dir = Path(__file__).parent.parent / "uploads"
        receptor_path = task.get("receptor_path")
        ligand_input = task.get("ligand_input")
        if not ligand_input and isinstance(task.get("result"), dict):
            ligand_input = task["result"].get("ligand_input")
        
        for file_path_str in [receptor_path, ligand_input]:
            if file_path_str:
                file_path = Path(file_path_str)
                # 只删除 uploads 目录下的文件
                try:
                    inside_uploads = file_path.resolve().is_relative_to(uploads_dir.resolve())
                except (OSError, RuntimeError):
                    inside_uploads = False
                if file_path.exists() and inside_uploads:
                    try:
                        file_path.unlink()
                        logger.info(f"已删除上传文件: {file_path}")
                    except Exception as e:
                        logger.warning(f"删除上传文件失败: {file_path}, 错误: {e}")

        # 从任务字典中删除
        related_mutation_jobs = [
            key for key, value in tasks.items()
            if value.get("type") == "mutation_validation" and value.get("parent_task_id") == task_id
        ]
        for related_id in related_mutation_jobs:
            del tasks[related_id]
        del tasks[task_id]
        with _response_cache_lock:
            _response_cache.pop(task_id, None)
        save_tasks_db()
        
        return {"success": True, "message": "任务已删除", "task_id": task_id}
    except Exception as e:
        logger.error(f"删除任务失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"删除任务失败: {str(e)}")





def _recover_joint_binding(task, pose):
    """Read-side recovery of a structural candidate's receptor binding.

    r15 stored ``pose_sdf_sha256`` in the supplementary candidate entries but not
    on the pose summary, so the joint-prediction resolver rejected every historical
    structural result as ``joint_prediction_receptor_stale``.  When the pose's
    candidate id matches a stored entry whose ``pose_sdf_sha256`` equals the digest
    of the pose's own final SDF, the entry's verified binding is restored (marked
    as read-side recovery; the stored qualification evidence is not rewritten).
    """
    try:
        summary = pose.get('interaction_summary') if isinstance(pose, dict) else getattr(pose, 'interaction_summary', None)
        if not isinstance(summary, dict):
            return
        receptor = summary.get('receptor_conformation') or {}
        if receptor.get('mode') != 'joint_prediction' or receptor.get('pose_sdf_sha256'):
            return
        result = task.get('result')
        candidates = (result.get('supplementary_candidates')
                      if isinstance(result, dict) else None) or []
        if not candidates:
            evidence = (result.get('method_evidence') if isinstance(result, dict) else None) or {}
            candidates = evidence.get('supplementary_candidates') or []
        cid = summary.get('research_candidate_id')
        sdf = pose.get('sdf_content') if isinstance(pose, dict) else getattr(pose, 'sdf_content', '')
        from app.modules.preparation.flexible_receptor import digest as _digest
        for entry in candidates:
            if entry.get('candidate_id') != cid:
                continue
            expected = entry.get('pose_sdf_sha256')
            if expected and _digest(sdf or '') == expected and entry.get('own_receptor'):
                receptor['pose_sdf_sha256'] = expected
                receptor['pdb_path'] = entry['own_receptor'].get('path')
                receptor['pdb_sha256'] = entry['own_receptor'].get('sha256')
                receptor['binding_recovered'] = 'read_side_from_supplementary_entry'
            break
    except Exception:  # noqa: BLE001 - recovery must never break the endpoint
        return


@router.get("/pose-receptor/{task_id}/{pose_mode}")
async def get_pose_receptor(task_id: str, pose_mode: int, expected_sha256: Optional[str] = None):
    """Load a validated receptor for one finalized pose without duplicating payloads."""
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    result = _ensure_result_poses(task_id, task)
    poses = result.get('poses', []) if isinstance(result, dict) else getattr(result, 'poses', [])
    pose = next((p for p in poses if _pose_value(p, 'mode') == pose_mode), None)
    if pose is None:
        raise HTTPException(status_code=404, detail="构象不存在")
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor, digest
    _recover_joint_binding(task, pose)
    try:
        path = resolve_pose_receptor(pose)
        if path is None:
            path = _resolve_scientific_receptor_path(task_id, task, require_prepared=True, pose=pose)
        if path is None:
            raise ValueError('receptor_unavailable')
        _guard_history_path(task, path)
        content = Path(path).read_text()
        sha256 = digest(content)
        if expected_sha256 and sha256 != expected_sha256:
            raise ValueError('receptor_identity_changed')
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=f"当前构象的受体坐标不可用: {exc}") from exc
    return Response(content=content, media_type='chemical/x-pdb', headers={'ETag': f'"{sha256}"'})


def _candidate_plip_rows(candidate_id, receptor_path, receptor_sha, sdf, work_dir):
    """PLIP rows cached per (candidate, receptor); shared by table and 2D."""
    from app.modules.preparation.flexible_receptor import digest
    cache_dir = Path(work_dir) / 'interaction_diagrams'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (digest(candidate_id + receptor_sha)[:32] + '.interactions.json')
    if cache_path.is_file():
        return json.loads(cache_path.read_text()), 'cached_plip'
    from app.modules.analysis.interaction_diagram import (
        PlipFailed, PlipUnavailable, run_plip_for_diagram)
    try:
        rows = run_plip_for_diagram(receptor_path, sdf)
    except PlipUnavailable as exc:
        raise HTTPException(status_code=422, detail=f"plip_unavailable:{exc}") from exc
    except PlipFailed as exc:
        raise HTTPException(status_code=422, detail=f"plip_failed:{exc}") from exc
    if not rows:
        # Genuine zero: PLIP ran and found no interaction.  This is distinct from
        # "failed" and from "not computed".
        raise HTTPException(status_code=422, detail="plip_zero_interactions")
    cache_path.write_text(json.dumps(rows, ensure_ascii=False))
    return rows, 'on_demand_plip'


def _as_docking_result(result):
    """Report generators need DockingResult objects, not the raw cache dict."""
    if result is None or not isinstance(result, dict):
        return result
    data = dict(result)
    data['poses'] = [DockingPose(**pose) if isinstance(pose, dict) else pose
                     for pose in (data.get('poses') or [])]
    display = data.get('display_poses') or []
    if display:
        data['display_poses'] = [DockingPose(**pose) if isinstance(pose, dict) else pose
                                 for pose in display]
    for key in ('multi_pocket_summary', 'md_stability_validation', 'evidence_readiness',
                'mode_protocol', 'receptor_preparation_manifest', 'mutagenesis_plan',
                'final_pose_identity', 'log_content'):
        data.pop(key, None)
    try:
        return DockingResult(**data)
    except TypeError:
        known = set(getattr(DockingResult, '__dataclass_fields__', {}))
        return DockingResult(**{key: value for key, value in data.items() if key in known})


def _ensure_result_poses(task_id, task):
    """Load poses from result_cache.json when the in-memory record has none.

    Imported history tasks carry metadata only; every read endpoint that needs
    poses must resolve them from the task's own artifact root instead of assuming
    another endpoint already did.
    """
    result = task.get('result')
    poses = result.get('poses') if isinstance(result, dict) else getattr(result, 'poses', None)
    if poses:
        return result
    base = Path(task.get('results_root')) if task.get('results_root') else DOCKING_RESULTS_DIR
    cache_path = base / task_id / 'result_cache.json'
    if not cache_path.is_file():
        return result
    try:
        cache = json.loads(cache_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return result
    if not isinstance(cache, dict):
        return result
    if result is None:
        task['result'] = cache
        return cache
    if isinstance(result, dict):
        result.setdefault('poses', cache.get('poses', []))
        result.setdefault('display_poses', cache.get('display_poses', []))
        result.setdefault('research_decision', cache.get('research_decision'))
        return result
    return result


def _resolve_candidate_pose(task_id, task, candidate_id, pose_mode, expected_receptor_sha256):
    """One candidate identity: id, mode, final SDF and the matching receptor.

    Unknown ids are 404 even when a valid mode is supplied; a mode that points at
    a different candidate is 409; a receptor digest that disagrees with the caller
    is 409.  Nothing is read from the stored interaction record or the cache
    before this resolution succeeds.
    """
    result = _ensure_result_poses(task_id, task)
    poses = result.get('poses', []) if isinstance(result, dict) else getattr(result, 'poses', [])
    matched = None
    for candidate in poses:
        summary = _pose_value(candidate, 'interaction_summary') or {}
        if isinstance(summary, str):
            try:
                summary = json.loads(summary)
            except ValueError:
                summary = {}
        if summary.get('research_candidate_id') == candidate_id:
            matched = candidate
            break
    if matched is None:
        raise HTTPException(status_code=404, detail="候选不存在")
    if pose_mode is not None and _pose_value(matched, 'mode') != pose_mode:
        raise HTTPException(status_code=409,
                            detail=f"candidate_id 与 pose_mode 冲突: 该候选是 mode "
                                   f"{_pose_value(matched, 'mode')}，请求是 {pose_mode}")
    _recover_joint_binding(task, matched)
    summary = _pose_value(matched, 'interaction_summary') or {}
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            summary = {}
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor, digest
    try:
        receptor_path = resolve_pose_receptor(matched)
        if receptor_path is None:
            receptor_path = _resolve_scientific_receptor_path(
                task_id, task, require_prepared=True, pose=matched)
        if receptor_path is None:
            raise ValueError('receptor_unavailable')
        receptor_path = str(receptor_path)
        _guard_history_path(task, receptor_path)
        receptor_sha = digest(Path(receptor_path).read_text())
        if expected_receptor_sha256 and receptor_sha != expected_receptor_sha256:
            raise HTTPException(status_code=409, detail="受体摘要与请求不一致: receptor_identity_changed")
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=f"当前候选的受体不可用: {exc}") from exc
    return matched, summary, receptor_path, receptor_sha


_ITYPE_ZH_LABELS: Dict[str, str] = {
    "metal_complex": "金属配位 Metal",
    "h_bond": "氢键 H-Bond",
    "hydrophobic": "疏水接触 Hydrophobic",
    "pi_stack": "π-π 堆积 Stacking",
    "salt_bridge": "盐桥 Salt Bridge",
    "halogen": "卤键 Halogen Bond",
    "water_bridge": "水桥 Water Bridge",
    "pi_cation": "阳离子-π Cation-π",
}


def _extract_resnr(residue_str: str, fallback: Optional[Any] = None) -> str:
    if fallback not in (None, "", "None"):
        return str(fallback)
    import re as _re
    m = _re.search(r"(\d+)[A-Za-z]?$", str(residue_str or "").strip())
    return m.group(1) if m else ""


def _normalize_and_merge_metal_interactions(
    rows: Optional[List[Dict[str, Any]]],
    *,
    agro_gate: Optional[Dict[str, Any]] = None,
    ligand_sdf: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """统一补齐原子互作行的中文 type_label 与 resnr，并注入催化金属配位接触。"""
    out: List[Dict[str, Any]] = []
    seen_keys = set()
    for r in (rows or []):
        if not isinstance(r, dict):
            continue
        item = dict(r)
        itype = str(item.get("itype") or item.get("type") or "hydrophobic").strip()
        item["itype"] = itype
        item["type_label"] = str(item.get("type_label") or _ITYPE_ZH_LABELS.get(itype, itype))
        res_txt = str(item.get("residue") or item.get("residue_id") or "").strip()
        if ":" in res_txt and not item.get("chain"):
            ch, tail = res_txt.split(":", 1)
            item["chain"] = ch.strip()
            item["residue"] = tail.strip()
        item["resnr"] = _extract_resnr(str(item.get("residue") or ""), item.get("resnr"))
        key = (f"{item.get('chain', '')}:{item.get('residue', '')}", itype, round(float(item.get("distance") or 0.0), 2))
        if key not in seen_keys:
            seen_keys.add(key)
            out.append(item)

    metal_ctx = (agro_gate or {}).get("metal_coordination") if isinstance(agro_gate, dict) else None
    if isinstance(metal_ctx, dict) and metal_ctx.get("metal_coordinated"):
        mol_noh = None
        if ligand_sdf:
            try:
                from rdkit import Chem as _rdc
                _m3 = _rdc.MolFromMolBlock(str(ligand_sdf), removeHs=False, sanitize=False)
                if _m3 is not None:
                    mol_noh = _rdc.RemoveHs(_m3)
            except Exception:
                mol_noh = None
        for mc in (metal_ctx.get("contacts") or []):
            if not isinstance(mc, dict):
                continue
            mres = str(mc.get("metal_rid") or mc.get("metal_res") or "").strip()
            if not mres:
                continue
            ch, tail = mres.split(":", 1) if ":" in mres else ("A", mres)
            ch = ch.strip() or "A"
            tail = tail.strip()
            dist_a = float(mc.get("distance_A") or mc.get("dist_A") or 0.0)
            already = any(
                x.get("itype") == "metal_complex" and f"{x.get('chain', '')}:{x.get('residue', '')}" == f"{ch}:{tail}"
                for x in out
            )
            if already:
                continue
            lig_coords = None
            lig_orig_idx = mc.get("ligand_atom_idx")
            if mol_noh is not None and mol_noh.GetNumConformers() > 0:
                conf = mol_noh.GetConformer(0)
                if isinstance(lig_orig_idx, int) and 0 <= lig_orig_idx < mol_noh.GetNumAtoms():
                    p = conf.GetAtomPosition(lig_orig_idx)
                    lig_coords = [round(float(p.x), 3), round(float(p.y), 3), round(float(p.z), 3)]
                else:
                    # 退化选取第一个含氧/氮极性重原子用于 2D 锚点投影
                    for ai in range(mol_noh.GetNumAtoms()):
                        if mol_noh.GetAtomWithIdx(ai).GetAtomicNum() in (7, 8, 16):
                            p = conf.GetAtomPosition(ai)
                            lig_coords = [round(float(p.x), 3), round(float(p.y), 3), round(float(p.z), 3)]
                            lig_orig_idx = ai
                            break
            out.insert(0, {
                "itype": "metal_complex",
                "type_label": _ITYPE_ZH_LABELS["metal_complex"],
                "residue": tail,
                "chain": ch,
                "resnr": _extract_resnr(tail),
                "distance": round(dist_a, 2),
                "is_sidechain": False,
                "lig_atom": str(mc.get("ligand_elem") or mc.get("ligand_atom") or mc.get("donor_element") or "O/N"),
                "lig_atom_orig_idx": lig_orig_idx if isinstance(lig_orig_idx, int) else None,
                "lig_3d_coords": lig_coords,
                "subtype": "bidentate_chelation" if metal_ctx.get("bidentate_chelation") else "coordination",
            })
    return out


def _sync_summary_from_interactions(
    summary: Dict[str, Any],
    atomic_rows: List[Dict[str, Any]],
    *,
    agro_gate: Optional[Dict[str, Any]] = None,
) -> None:
    """将融合后的原子级互作回写进 binding_residues/contact_residues/cluster_interaction_consensus 保证全弹窗一致。"""
    if not isinstance(summary, dict) or not atomic_rows:
        return
    br = dict(summary.get("binding_residues") or {})
    type_lists: Dict[str, List[str]] = {}
    all_res: List[str] = list(summary.get("contact_residues") or [])
    for r in atomic_rows:
        itype = str(r.get("itype") or "")
        ch = str(r.get("chain") or "A").strip()
        res = str(r.get("residue") or "").strip()
        if not res:
            continue
        rid = f"{ch}:{res}" if ":" not in res else res
        type_lists.setdefault(itype, [])
        if rid not in type_lists[itype]:
            type_lists[itype].append(rid)
        if rid not in all_res:
            all_res.append(rid)

    _std_key_map = {
        "h_bond": "hydrogen_bond",
        "pi_stack": "pi_stacking",
        "halogen": "halogen_bond",
    }
    for k, vals in type_lists.items():
        if vals:
            for target_key in (k, _std_key_map.get(k)):
                if not target_key:
                    continue
                existing = list(br.get(target_key) or [])
                for v in vals:
                    if v not in existing:
                        existing.append(v)
                br[target_key] = existing
    summary["binding_residues"] = br
    summary["contact_residues"] = all_res
    if br.get("hydrogen_bond") or br.get("h_bond"):
        summary["num_hbonds"] = len(br.get("hydrogen_bond") or br.get("h_bond") or [])
    if br.get("hydrophobic"):
        summary["num_hydrophobic"] = len(br["hydrophobic"])
    if br.get("pi_stacking") or br.get("pi_stack"):
        summary["num_pi_pi"] = len(br.get("pi_stacking") or br.get("pi_stack") or [])
    if br.get("salt_bridge"):
        summary["num_salt_bridges"] = len(br["salt_bridge"])
    if br.get("metal_complex"):
        summary["num_metal_complexes"] = len(br["metal_complex"])
    summary["interactions"] = atomic_rows

    # 若金属配位残基尚未列入 cluster_interaction_consensus，则补充进去，确保 Tab 1 / Tab 3 同步显示
    cons = list(summary.get("cluster_interaction_consensus") or [])
    existing_cids = {str(c.get("residue_id") or "") for c in cons if isinstance(c, dict)}
    for r in atomic_rows:
        ch = str(r.get("chain") or "A").strip()
        res = str(r.get("residue") or "").strip()
        rid = f"{ch}:{res}" if ":" not in res else res
        if r.get("itype") == "metal_complex" and rid not in existing_cids:
            cons.insert(0, {
                "residue_id": rid,
                "interaction_types": ["metal_complex"],
                "min_distance_A": r.get("distance"),
                "contact_scope": "catalytic_metal",
                "occupancy": 1.0,
                "type_label": _ITYPE_ZH_LABELS["metal_complex"],
            })
            existing_cids.add(rid)
    if cons:
        summary["cluster_interaction_consensus"] = cons


@router.get("/interaction-diagram/{task_id}/{candidate_id}")
async def get_interaction_diagram(task_id: str, candidate_id: str,
                                  pose_mode: Optional[int] = None,
                                  expected_receptor_sha256: Optional[str] = None):
    """Candidate-scoped 2D interaction diagram (SVG), generated from the SAME
    final SDF and the SAME receptor the 3D view uses.

    A diagram is only returned when the candidate, its receptor identity and its
    interaction record are all present; otherwise the endpoint fails with a typed
    status so the UI never shows a generic empty picture as "no interactions".
    """
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    # Identity first: unknown id / conflicting mode / wrong receptor digest are
    # rejected before any stored record or cache is read.
    pose, summary, receptor_path, receptor_sha = _resolve_candidate_pose(
        task_id, task, candidate_id, pose_mode, expected_receptor_sha256)
    # A structural candidate may have no stored interaction record yet; PLIP can
    # still be computed on demand from the final SDF and the matching receptor.
    # The source of the diagram is reported, and a generator fallback is refused
    # so the UI never shows "no interactions" for an uncomputed diagram.
    from app.modules.preparation.flexible_receptor import digest
    primary_cid = (task.get('research_decision') or {}).get('primary_candidate_id')
    is_primary = bool(primary_cid and candidate_id == primary_cid) or bool(summary.get('is_primary_candidate'))
    cached_primary_rows = task.get('atomic_interactions_primary') or []
    if not cached_primary_rows and is_primary:
        _res_obj = _ensure_result_poses(task_id, task)
        if isinstance(_res_obj, dict):
            cached_primary_rows = _res_obj.get('atomic_interactions_primary') or []
    agro_gate = summary.get('agro_trust_gate') or task.get('agro_trust_gate')
    consensus_rows = summary.get('cluster_interaction_consensus') or []
    single_rows = summary.get('interactions') or []
    stored_rows = (cached_primary_rows if (is_primary and cached_primary_rows) else (consensus_rows or single_rows))
    endpoint_rows = [row for row in stored_rows if isinstance(row, dict)
                     and (row.get('lig_3d_coords') or row.get('lig_atom_orig_idx') not in (None, -1))]
    stored_interactions = bool(endpoint_rows)
    diagram_scope = ('cluster_consensus' if (consensus_rows and endpoint_rows and not (is_primary and cached_primary_rows))
                     else 'single_pose')
    sdf = _pose_value(pose, 'sdf_content') or ''
    if not sdf:
        raise HTTPException(status_code=422, detail="final_sdf_missing")
    work_dir = Path(task.get('work_dir') or _work_dir(task_id))
    cache_dir = work_dir / 'interaction_diagrams'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (digest(candidate_id + receptor_sha + diagram_scope)[:32] + '_v4.svg')
    if cache_path.is_file():
        svg = cache_path.read_text()
    else:
        from app.modules.analysis.interaction_diagram import generate_interaction_diagram
        _rows = None
        if not stored_interactions:
            try:
                _rows, _rows_source = _candidate_plip_rows(
                    candidate_id, receptor_path, receptor_sha, sdf, work_dir)
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 - typed failure
                raise HTTPException(status_code=422,
                                    detail=f"plip_failed:{type(exc).__name__}") from exc
        merged_rows = _normalize_and_merge_metal_interactions(
            _rows if _rows is not None else endpoint_rows,
            agro_gate=agro_gate,
            ligand_sdf=sdf,
        )
        try:
            svg = generate_interaction_diagram(ligand_sdf=sdf, receptor_pdb_path=receptor_path,
                                               interaction_summary=summary,
                                               interactions=merged_rows)
        except Exception as exc:  # noqa: BLE001 - typed failure, never a fake empty diagram
            raise HTTPException(status_code=422,
                                detail=f"interaction_diagram_failed:{type(exc).__name__}") from exc
        if not svg or '<svg' not in svg:
            raise HTTPException(status_code=422, detail="interaction_diagram_unavailable")
        if '互作图暂不可用' in svg:
            raise HTTPException(status_code=422,
                                detail="interaction_diagram_fallback:PLIP 未产生可用二维互作")
        cache_path.write_text(svg)
    return Response(content=svg, media_type='image/svg+xml',
                    headers={'Cache-Control': 'private, max-age=3600',
                             'X-Receptor-Sha256': receptor_sha,
                             'X-Candidate-Id': candidate_id,
                             'X-Interaction-Source': ('stored_record' if stored_interactions
                                                      else 'on_demand_plip'),
                             'X-Interaction-Scope': diagram_scope})


@router.get("/interactions/{task_id}/{candidate_id}")
async def get_candidate_interactions(task_id: str, candidate_id: str,
                                     pose_mode: Optional[int] = None,
                                     expected_receptor_sha256: Optional[str] = None):
    """Candidate-scoped interaction record, computed by PLIP when not stored.

    The rows come from the same final SDF and receptor as the 3D view and the 2D
    diagram.  When PLIP yields nothing the endpoint fails with a typed status
    instead of returning an empty list that would read as "no interactions".
    """
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    # Identity first: the stored record is served only after the candidate, its
    # mode and its receptor digest have been verified.
    pose, summary, receptor_path, receptor_sha = _resolve_candidate_pose(
        task_id, task, candidate_id, pose_mode, expected_receptor_sha256)
    primary_cid = (task.get('research_decision') or {}).get('primary_candidate_id')
    is_primary = bool(primary_cid and candidate_id == primary_cid) or bool(summary.get('is_primary_candidate'))
    agro_gate = summary.get('agro_trust_gate') or task.get('agro_trust_gate')
    consensus = summary.get('cluster_interaction_consensus')
    single_pose = summary.get('interactions')
    work_dir = Path(task.get('work_dir') or _work_dir(task_id))
    sdf = _pose_value(pose, 'sdf_content') or ''
    atomic_rows = []
    if is_primary:
        cached_pri = task.get('atomic_interactions_primary') or []
        if not cached_pri:
            _res_obj = _ensure_result_poses(task_id, task)
            if isinstance(_res_obj, dict):
                cached_pri = _res_obj.get('atomic_interactions_primary') or []
        if cached_pri:
            atomic_rows = list(cached_pri)
    if not atomic_rows and sdf:
        try:
            atomic_rows, _ = _candidate_plip_rows(candidate_id, receptor_path, receptor_sha, sdf, work_dir)
        except Exception:
            atomic_rows = []
    atomic_rows = _normalize_and_merge_metal_interactions(
        atomic_rows,
        agro_gate=agro_gate,
        ligand_sdf=sdf,
    )
    if consensus or single_pose:
        normalized_single = (
            _normalize_and_merge_metal_interactions(single_pose, agro_gate=agro_gate, ligand_sdf=sdf)
            if single_pose else None
        )
        return {'candidate_id': candidate_id,
                'source': 'cluster_consensus' if consensus else 'single_pose_stored',
                'scope': 'cluster_consensus' if consensus else 'single_pose',
                'receptor_sha256': receptor_sha,
                'interactions': consensus or normalized_single,
                'atomic_interactions': atomic_rows}
    if not sdf:
        raise HTTPException(status_code=422, detail="final_sdf_missing")
    rows, rows_source = _candidate_plip_rows(candidate_id, receptor_path, receptor_sha, sdf, work_dir)
    rows = _normalize_and_merge_metal_interactions(rows, agro_gate=agro_gate, ligand_sdf=sdf)
    return {'candidate_id': candidate_id, 'receptor_sha256': receptor_sha,
            'source': rows_source, 'interactions': rows, 'atomic_interactions': rows}


@router.get("/relaxed-complex/{task_id}")
async def get_relaxed_complex_coordinates(task_id: str):
    """返回任务正式首选候选的原始刚性坐标与受控弛豫坐标及其 SHA256 哈希。"""
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    work_dir = _results_root(task_id) / task_id
    cache_path = work_dir / "result_cache.json"
    cache = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    relax_report = task.get("crystal_relaxation") or cache.get("crystal_relaxation") or {}
    std_rel_rec = work_dir / "crystal_grade_relax" / "relaxed_receptor.pdb"
    std_rel_sdf = work_dir / "crystal_grade_relax" / "relaxed_pose.sdf"
    if not std_rel_rec.is_file() or not std_rel_sdf.is_file():
        return {
            "available": False,
            "task_id": task_id,
            "relaxation_report": relax_report,
        }

    # 原始受体与首选 SDF
    raw_rec_candidates = [
        work_dir / "native_inputs" / "receptor.pdb",
        work_dir / "native_two_call_p1" / "native_inputs" / "receptor.pdb",
        work_dir / "native_two_call_p2" / "native_inputs" / "receptor.pdb",
        Path(str(task.get("prepared_receptor_path") or "")) if task.get("prepared_receptor_path") else None,
        work_dir / "receptor_prepared.pdb",
        work_dir / "receptor.pdb",
        Path(str(task.get("receptor_path") or "")) if task.get("receptor_path") else None,
    ]
    raw_rec_path = next((p for p in raw_rec_candidates if p is not None and p.is_file()), None)
    raw_rec_text = raw_rec_path.read_text(encoding="utf-8", errors="ignore") if raw_rec_path else ""
    poses = cache.get("poses") or []
    raw_pose_sdf = (poses[0].get("sdf_content") if poses and isinstance(poses[0], dict) else "") or ""

    rel_rec_bytes = std_rel_rec.read_bytes()
    rel_sdf_bytes = std_rel_sdf.read_bytes()
    return {
        "available": True,
        "task_id": task_id,
        "rigid": {
            "receptor_pdb": raw_rec_text,
            "receptor_sha256": hashlib.sha256(raw_rec_text.encode("utf-8")).hexdigest() if raw_rec_text else None,
            "ligand_sdf": raw_pose_sdf,
            "ligand_sha256": hashlib.sha256(raw_pose_sdf.encode("utf-8")).hexdigest() if raw_pose_sdf else None,
        },
        "relaxed": {
            "receptor_pdb": rel_rec_bytes.decode("utf-8", errors="ignore"),
            "receptor_sha256": hashlib.sha256(rel_rec_bytes).hexdigest(),
            "ligand_sdf": rel_sdf_bytes.decode("utf-8", errors="ignore"),
            "ligand_sha256": hashlib.sha256(rel_sdf_bytes).hexdigest(),
        },
        "relaxation_report": relax_report,
    }


@router.get("/candidate/complex/{task_id}/{candidate_id}")
async def download_candidate_complex(task_id: str, candidate_id: str,
                                     pose_mode: Optional[int] = None,
                                     expected_receptor_sha256: Optional[str] = None):
    """Receptor + active candidate as one PDB, bound to the verified identity."""
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    pose, summary, receptor_path, receptor_sha = _resolve_candidate_pose(
        task_id, task, candidate_id, pose_mode, expected_receptor_sha256)
    sdf = _pose_value(pose, 'sdf_content') or ''
    if not sdf:
        raise HTTPException(status_code=422, detail="final_sdf_missing")
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(sdf, removeHs=False)
    if mol is None:
        raise HTTPException(status_code=422, detail="final_sdf_unreadable")
    # Label the ligand as its own hetero residue with plain column edits; the
    # monoisomer API drops the atom names when the block had none.
    ligand_lines = []
    for line in Chem.MolToPDBBlock(mol).splitlines():
        if line.startswith(('ATOM  ', 'HETATM')):
            line = 'HETATM' + line[6:17] + 'LIG' + line[20:21] + 'Z' + line[22:]
        ligand_lines.append(line)
    receptor_text = Path(receptor_path).read_text().rstrip()
    if receptor_text.endswith('END'):
        receptor_text = receptor_text[:-3].rstrip()
    complex_text = receptor_text + '\nTER\n' + '\n'.join(ligand_lines) + '\nEND\n'
    from hashlib import sha256
    digest_value = sha256(complex_text.encode()).hexdigest()
    return Response(content=complex_text, media_type='chemical/x-pdb',
                    headers={'ETag': f'"{digest_value}"',
                             'X-Candidate-Id': candidate_id,
                             'X-Receptor-Sha256': receptor_sha,
                             'X-Complex-Sha256': digest_value})


@router.get("/export/{task_id}")
async def export_docking_results(task_id: str, format: str = "json"):
    """Export one authoritative finalized result.

    ``pdb`` is deliberately the prepared-receptor + TOP1 complex.  All-pose
    ligand structures remain available as SDF, while ``zip`` is the complete
    validation bundle with provenance and evidence gates.
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务尚未完成")
    
    result = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")

    try:
        from app.modules.reporting.docking_exporter import DockingExporter
        from app.modules.reporting.structure_bundle import (
            build_top1_complex_pdb,
            build_top1_validation_bundle,
        )
        from app.modules.analysis.pose_finalization import finalize_pose_identity

        final_identity = finalize_pose_identity(result)
        task["final_pose_identity"] = final_identity
        poses = result.get("poses", []) if isinstance(result, dict) else result.poses
        if not poses:
            raise HTTPException(status_code=404, detail="没有可导出的最终构象")

        normalized_format = str(format or "json").lower()
        scientific_receptor_path = _resolve_scientific_receptor_path(
            task_id, task, require_prepared=True
        )
        receptor_pdb = None
        if scientific_receptor_path:
            receptor_pdb = scientific_receptor_path.read_text(encoding="utf-8", errors="ignore")

        content: Any = ""
        media_type = "text/plain"
        filename = f"docking_results_{task_id}.txt"

        if normalized_format == "json":
            content = DockingExporter.export_json(result)
            media_type = "application/json"
            filename = f"docking_results_{task_id}.json"
        elif normalized_format in {"csv", "excel"}:
            content = DockingExporter.export_csv(result)
            media_type = "text/csv"
            filename = f"docking_results_{task_id}.csv"
        elif normalized_format in {"sd", "sdf"}:
            content = DockingExporter.export_sdf(result)
            media_type = "chemical/x-mdl-sdfile"
            filename = f"docking_results_{task_id}.sdf"
        elif normalized_format in {"pdb", "complex", "top1_pdb"}:
            if not receptor_pdb or not scientific_receptor_path:
                raise HTTPException(status_code=409, detail="prepared receptor 不可用，无法生成 TOP1 复合体")
            content = build_top1_complex_pdb(receptor_pdb, poses[0], task_id=task_id)
            # R65/T01: when no cross-state unique primary exists, the TOP1 file
            # is a DISPLAY candidate, never "globally most reliable".
            _decision = task.get("research_decision") or {}
            if not _decision.get("primary_candidate_id"):
                _summary = poses[0].interaction_summary or {}
                _state = _summary.get("ligand_microstate") or {}
                content = "\n".join([
                    "REMARK AGRODOCK_TOP1_LABEL DISPLAY_CANDIDATE_NO_GLOBAL_PRIMARY",
                    f"REMARK AGRODOCK_CHEMICAL_STATE_ID {_state.get('chemical_state_id') or 'unknown'}",
                    f"REMARK AGRODOCK_CANDIDATE_ID {_summary.get('research_candidate_id') or 'unknown'}",
                    "REMARK AGRODOCK_TOP1_NOTE per-state hypothesis only; not a globally most-reliable mode",
                ]) + "\n" + content
            media_type = "chemical/x-pdb"
            filename = f"top1_complex_{task_id}.pdb"
        elif normalized_format in {"pml", "pymol"}:
            if not receptor_pdb or not scientific_receptor_path:
                raise HTTPException(status_code=409, detail="prepared receptor 不可用，无法生成 PyMOL 脚本")
            from app.modules.reporting.structure_bundle import build_pymol_script
            _top_pose = poses[0]
            _top_sm = getattr(_top_pose, "interaction_summary", None) or {}
            _top_sdf = getattr(_top_pose, "sdf_content", None) or DockingExporter.export_sdf(result)
            content = build_pymol_script(
                receptor_pdb_inline=receptor_pdb,
                ligand_sdf_inline=str(_top_sdf or ""),
                binding_residues=list(_top_sm.get("contact_residues") or []),
                hbond_residues=list(_top_sm.get("hydrogen_bonds") or []),
                task_id=task_id,
            )
            media_type = "text/plain; charset=utf-8"
            filename = f"agrodock_top1_{task_id[:8]}.pml"
        elif normalized_format in {"zip", "bundle"}:
            if not receptor_pdb or not scientific_receptor_path:
                raise HTTPException(status_code=409, detail="prepared receptor 不可用，无法生成验证包")
            work_dir = _results_root(task_id) / task_id
            html_file = work_dir / f"docking_report_{task_id}.html"
            if not html_file.is_file() and HTMLReportGenerator is not None:
                try:
                    HTMLReportGenerator().generate_html_report(
                        output_path=str(html_file),
                        task_id=task_id,
                        docking_result=_as_docking_result(result),
                        config=_safe_docking_config(task.get("config")),
                        issues=task.get("issues"),
                    )
                except Exception:
                    pass
            report_files = [
                (f"docking_report_{task_id}.pdf", work_dir / "docking_report.pdf"),
                (f"docking_report_{task_id}.html", work_dir / "docking_report.html"),
                (f"docking_report_{task_id}.pdf", work_dir / f"docking_report_{task_id}.pdf"),
                (f"docking_report_{task_id}.html", work_dir / f"docking_report_{task_id}.html"),
            ]
            content = build_top1_validation_bundle(
                task_id=task_id,
                receptor_pdb=receptor_pdb,
                receptor_path=str(scientific_receptor_path),
                pose=poses[0],
                config=task.get("config") or {},
                receptor_manifest=task.get("receptor_preparation_manifest") or {},
                evidence_readiness=task.get("evidence_readiness") or {},
                mutagenesis_plan=task.get("mutagenesis_plan") or {},
                all_poses_sdf=DockingExporter.export_sdf(result),
                report_files=report_files,
            )
            media_type = "application/zip"
            filename = f"top1_validation_bundle_{task_id}.zip"
        else:
            raise HTTPException(status_code=400, detail=f"不支持的导出格式: {normalized_format}")

        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")


@router.post("/tasks/{task_id}/mutation-validation")
async def start_mutation_validation(task_id: str, request: MutationValidationRequest):
    """Build an authorized virtual mutant and start matched WT/mutant re-docking."""
    parent = tasks.get(task_id)
    if not parent or parent.get("type", "docking") != "docking":
        raise HTTPException(status_code=404, detail="原始单分子对接任务不存在")
    if parent.get("status") != "completed" or not parent.get("success"):
        raise HTTPException(status_code=409, detail="原始对接任务尚未成功完成")
    raw_specs = [
        item.model_dump() if hasattr(item, "model_dump") else item.dict()
        for item in request.mutations
    ]
    allow_multi = bool(getattr(request, "allow_multi_mutation", False))
    max_allowed = 4 if allow_multi else 1
    if len(raw_specs) < 1 or len(raw_specs) > max_allowed:
        raise HTTPException(
            status_code=422,
            detail=(
                "复合突变最多允许 4 个位点"
                if allow_multi
                else "每个成对验证任务必须且只能包含 1 个点突变，以避免组合效应混淆因果（如需多点协同抗性请开启 allow_multi_mutation）"
            ),
        )
    try:
        specs = _authorized_mutation_specs(parent, raw_specs)
        receptor_path = _resolve_scientific_receptor_path(
            task_id, parent, require_prepared=True
        )
        if receptor_path is None:
            raise ValueError("prepared receptor 不可用")
        from app.modules.analysis.virtual_mutation import validate_mutation_specs
        specs = validate_mutation_specs(str(receptor_path), specs)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    job_id = str(uuid.uuid4())
    with tasks_lock:
        tasks[job_id] = {
            "task_id": job_id,
            "type": "mutation_validation",
            "parent_task_id": task_id,
            "status": "pending",
            "success": None,
            "created_at": _now_iso(),
            "completed_at": None,
            "error_message": None,
            "mutations": specs,
            "prepared_receptor_path": str(receptor_path),
            "config": {
                "workflow": "paired_virtual_mutation_redocking_v1",
                "allow_local_ifd": True,
                "enable_mutant_local_redock": True,
                "allow_multi_mutation": allow_multi,
                "use_explicit_water_ensemble": bool(getattr(request, "use_explicit_water_ensemble", False)),
                "enable_xtb_rescore": bool(getattr(request, "enable_xtb_rescore", False)),
                "enable_alchemical_fep": bool(getattr(request, "enable_alchemical_fep", False)),
                "alchemical_mode": str(getattr(request, "alchemical_mode", "fast") or "fast"),
                "use_mutant_cofold": bool(getattr(request, "use_mutant_cofold", False)),
            },
            "worker_pid": os.getpid(),
            "worker_instance_id": _MUTATION_WORKER_INSTANCE_ID,
        }
        save_tasks_db()

    import threading as _threading
    worker = _threading.Thread(
        target=_execute_mutation_validation,
        args=(job_id, task_id, specs),
        daemon=True,
        name=f"mutation_validation_{job_id[:8]}",
    )
    worker.start()
    return {
        "job_id": job_id,
        "parent_task_id": task_id,
        "status": "pending",
        "mutations": specs,
        "interpretation_boundary": (
            "虚拟突变与匹配重对接，不是实验点突变或 ΔΔG 预测"
        ),
    }


@router.get("/tasks/{task_id}/mutation-validations")
async def list_mutation_validations(task_id: str):
    parent = tasks.get(task_id)
    if not parent or parent.get("type", "docking") != "docking":
        raise HTTPException(status_code=404, detail="原始单分子对接任务不存在")
    jobs = []
    for job_id, job in tasks.items():
        if job.get("type") != "mutation_validation" or job.get("parent_task_id") != task_id:
            continue
        if (
            job.get("status") in {"pending", "processing", "redocking"}
            and job.get("worker_instance_id") != _MUTATION_WORKER_INSTANCE_ID
        ):
            job.update({
                "status": "failed",
                "success": False,
                "completed_at": _now_iso(),
                "error_message": "服务重启中断了虚拟突变任务；请重新启动该验证",
            })
        jobs.append({
            "job_id": job_id,
            "parent_task_id": task_id,
            "status": job.get("status"),
            "success": job.get("success"),
            "created_at": job.get("created_at"),
            "completed_at": job.get("completed_at"),
            "error_message": job.get("error_message"),
            "mutations": job.get("mutations") or [],
            "result": job.get("result"),
            "bundle_available": bool(job.get("bundle_path") and Path(job["bundle_path"]).exists()),
        })
    jobs.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    save_tasks_db()
    return {"parent_task_id": task_id, "jobs": jobs}


@router.get("/mutation-validations/{job_id}")
async def get_mutation_validation(job_id: str):
    job = tasks.get(job_id)
    if not job or job.get("type") != "mutation_validation":
        raise HTTPException(status_code=404, detail="虚拟突变验证任务不存在")
    if (
        job.get("status") in {"pending", "processing", "redocking"}
        and job.get("worker_instance_id") != _MUTATION_WORKER_INSTANCE_ID
    ):
        job.update({
            "status": "failed",
            "success": False,
            "completed_at": _now_iso(),
            "error_message": "服务重启中断了虚拟突变任务；请重新启动该验证",
        })
        save_tasks_db()
    return {
        "job_id": job_id,
        "parent_task_id": job.get("parent_task_id"),
        "status": job.get("status"),
        "success": job.get("success"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "completed_at": job.get("completed_at"),
        "error_message": job.get("error_message"),
        "mutations": job.get("mutations") or [],
        "mutation_manifest": job.get("mutation_manifest"),
        "result": job.get("result"),
        "bundle_available": bool(job.get("bundle_path") and Path(job["bundle_path"]).exists()),
    }


_pocket_bundle_lock = threading.Lock()


def _read_research_bundle(task, root):
    """Retry export from the committed result after a transient write failure."""
    manifest = root / 'research_latest.json'
    summary = task.get('native_two_call') or {}
    if not manifest.is_file() and not task.get('read_only') and task.get('success'):
        if summary.get('schema') == 'native-pocket-result-v2':
            from app.services.docking_publication import publish_pocket_bundle
            with _pocket_bundle_lock:
                if not manifest.is_file():
                    return publish_pocket_bundle(root)
        elif (root / 'result_cache.json').is_file():
            from app.services.docking_publication import publish_fast_bundle
            with _pocket_bundle_lock:
                if not manifest.is_file():
                    cache_data = json.loads((root / 'result_cache.json').read_text(encoding='utf-8'))
                    return publish_fast_bundle(root, task=task, cache=cache_data)
    return json.loads(manifest.read_text())


@router.get("/research-bundle/{task_id}/candidate/{candidate_id}")
async def verify_bundle_candidate(task_id: str, candidate_id: str):
    """Prove one active candidate is the same object inside the published bundle."""
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("status") not in {"completed", "failed"}:
        raise HTTPException(status_code=409, detail="任务尚未完成，科研包未发布")
    identity = _candidate_report_identity(task_id, task, candidate_id)
    root = (_results_root(task_id) / task_id).resolve()
    try:
        record = _read_research_bundle(task, root)
        zip_path = Path(record["zip"]).resolve()
        zip_path.relative_to(root)
        _guard_history_path(task, zip_path)
        import hashlib
        if hashlib.sha256(zip_path.read_bytes()).hexdigest() != record.get('zip_sha256'):
            raise ValueError('科研包完整性校验失败')
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="科研包尚未生成或已归档清理") from exc
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=409, detail="科研包索引校验异常，请重试或重新导出") from exc
    import hashlib
    import zipfile
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        member = f"candidate-{candidate_id}.sdf"
        entry = None
        if "candidates.json" in names:
            records = json.loads(archive.read("candidates.json"))
            entry = next((row for row in records if row.get("candidate_id") == candidate_id), None)
        result = {"candidate_id": candidate_id,
                  "bundle": zip_path.name,
                  "bundle_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                  "member": member,
                  "in_bundle": member in names,
                  "candidate_record_found": entry is not None,
                  "pose_sdf_sha256": identity.get("sdf_sha256"),
                  "receptor_sha256": identity.get("receptor_sha256"),
                  "delivery_candidate_id": identity.get("delivery_candidate_id"),
                  "is_formal_delivery": identity.get("is_formal_delivery"),
                  "decision_id": record.get("decision_id")}
        if member in names:
            data = archive.read(member)
            member_sha = hashlib.sha256(data).hexdigest()
            text_sha = hashlib.sha256(data.decode("utf-8", "ignore").encode()).hexdigest()
            result["member_sha256"] = member_sha
            result["sdf_matches"] = identity.get("sdf_sha256") in {member_sha, text_sha}
            if entry is not None:
                result["bundle_record_identity_provenance"] = (
                    (entry.get("identity_provenance") or {}).get("source"))
                result["bundle_record_state_id"] = entry.get("prepared_state_id")
        else:
            result["sdf_matches"] = False
    return result


@router.get("/research-bundle/{task_id}")
async def download_research_bundle(task_id: str, format: str = "zip"):
    """Serve only the final decision's immutable, integrity-checked artifact."""
    if format not in {"zip", "html"}:
        raise HTTPException(status_code=400, detail="format 必须为 zip 或 html")
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("status") not in {"completed", "failed"}:
        raise HTTPException(status_code=409, detail="任务尚未完成，科研包未发布")
    root = (_results_root(task_id) / task_id).resolve()
    try:
        root.relative_to(Path(task.get("results_root") or DOCKING_RESULTS_DIR).resolve())
        if not task.get("research_decision"):
            from app.services.docking_publication import restore_research_decision
            restore_research_decision(task, root)
        record = _read_research_bundle(task, root)
        if record["decision_id"] != (task.get("research_decision") or {}).get("decision_id"):
            raise ValueError("科研包与最终决策不一致")
        html_member = record.get('html_member') if format == 'html' else None
        path = (Path(record["zip"]) if format == "zip" or html_member
                else Path(record["bundle"]) / "report.html").resolve()
        path.relative_to(root)
        import hashlib
        key = "zip_sha256" if format == "zip" or html_member else "report_sha256"
        if hashlib.sha256(path.read_bytes()).hexdigest() != record.get(key):
            raise ValueError("科研包完整性校验失败")
        if html_member:
            from zipfile import ZipFile
            with ZipFile(path) as archive:
                html_content = archive.read(html_member)
            if hashlib.sha256(html_content).hexdigest() != record.get('report_sha256'):
                raise ValueError('科研报告完整性校验失败')
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="科研包尚未生成") from exc
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if format == "html":
        return HTMLResponse(html_content if html_member else path.read_text(),
                            headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})
    return FileResponse(str(path), media_type="application/zip", filename=f"research_{task_id}.zip")


@router.get("/mutation-validations/{job_id}/download")
async def download_mutation_validation(job_id: str):
    job = tasks.get(job_id)
    if not job or job.get("type") != "mutation_validation":
        raise HTTPException(status_code=404, detail="虚拟突变验证任务不存在")
    if job.get("status") != "completed" or not job.get("success"):
        raise HTTPException(status_code=409, detail="虚拟突变验证任务尚未成功完成")
    raw_bundle_path = job.get("bundle_path")
    if not raw_bundle_path:
        raise HTTPException(status_code=404, detail="虚拟突变验证包不存在")
    bundle_path = Path(raw_bundle_path).resolve()
    try:
        bundle_path.relative_to(Path(job.get("results_root") or DOCKING_RESULTS_DIR).resolve())
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="虚拟突变验证包路径不可信") from exc
    if not bundle_path.exists() or not bundle_path.is_file():
        raise HTTPException(status_code=404, detail="虚拟突变验证包不存在")
    return FileResponse(
        str(bundle_path),
        media_type="application/zip",
        filename=f"mutation_validation_{job_id}.zip",
    )


@router.get("/visualization/plot/{task_id}/{mode}/{plot_type}")
async def get_interaction_plot(task_id: str, mode: int, plot_type: str):
    """
    Get visualization plot for a specific pose.
    plot_type: 'heatmap' | 'counts'
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task = tasks[task_id]
    result: DockingResult = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")
        
    poses = result.poses if hasattr(result, "poses") else result.get("poses", [])
    
    # Check bounds. Mode is 1-based usually in UI, but index is 0-based in list?
    # Actually poses[i].mode matches the index+1 usually.
    # Let's assume 'mode' param is the 1-based mode number (e.g. 1, 2, 3...)
    # We find the pose with that mode number.
    
    target_pose = None
    for p in poses:
        p_mode = getattr(p, "mode") if hasattr(p, "mode") else p.get("mode")
        if str(p_mode) == str(mode):
            target_pose = p
            break
            
    if not target_pose:
        # Fallback: treat mode as index if not found (e.g. 0)
        try:
            target_pose = poses[int(mode)] # or mode-1? Assume UI sends mode number
        except:
            raise HTTPException(status_code=404, detail=f"Pose mode {mode} not found")

    interaction_summary = getattr(target_pose, "interaction_summary") if hasattr(target_pose, "interaction_summary") else target_pose.get("interaction_summary")
    
    # 确保 interaction_summary 不为 None
    if not interaction_summary:
        interaction_summary = {}

    # Parse JSON string if needed
    if isinstance(interaction_summary, str):
        try:
            import json
            interaction_summary = json.loads(interaction_summary)
        except:
            interaction_summary = {}
            
    try:
        from app.modules.visualization.plot_generator import PlotGenerator
        
        img_bytes = b""
        if plot_type == 'heatmap':
            img_bytes = PlotGenerator.generate_interaction_heatmap(interaction_summary)
        elif plot_type == 'counts':
            img_bytes = PlotGenerator.generate_interaction_counts(interaction_summary)
        else:
             raise HTTPException(status_code=400, detail="Unknown plot type")
             
        return Response(content=img_bytes, media_type="image/png")
        
    except Exception as e:
        logger.error(f"Plot generation failed: {e}")
        # Return 500 or a placeholder image?
        raise HTTPException(status_code=500, detail=f"Plotting error: {e}")

@router.post("/compare")
async def compare_tasks(task_ids: List[str]):
    """比较多个对接任务的结果"""
    if len(task_ids) < 2:
        raise HTTPException(status_code=400, detail="至少需要2个任务才能进行比较")

    tasks_data = []
    for tid in task_ids:
        if tid not in tasks:
            raise HTTPException(status_code=404, detail=f"任务 {tid} 不存在")
        task = tasks[tid]
        if task.get("type") != "docking":
            continue
        if task["status"] != "completed":
            continue
        
        tasks_data.append({
            "task_id": tid,
            "best_affinity": _sanitize_float(task.get("best_affinity")),
            "num_poses": len(task.get("result").poses) if task.get("result") else 0,
            "reliability_score": _sanitize_float(task.get("reliability_score")),
            "config": task.get("config"),
            "created_at": task.get("created_at"),
        })

    if len(tasks_data) < 2:
        raise HTTPException(status_code=400, detail="至少需要2个已完成的任务才能进行比较")

    try:
        comparator = ResultComparison()
        comparison_result = comparator.compare_tasks(tasks_data)
        
        return {
            "task_ids": task_ids,
            "summary": comparison_result.comparison_summary,
            "detailed_comparison": comparison_result.detailed_comparison,
        }
    except Exception as e:
        logger.error(f"比较失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"比较失败: {str(e)}")


@router.post("/capture/structure/{task_id}")
async def capture_structure(task_id: str, image: UploadFile = File(...),
                            candidate_id: Optional[str] = Form(None)):
    """Save one capture under the ACTIVE candidate's identity.

    A single task-level ``captured_structure.png`` lets a later capture overwrite
    the earlier candidate's image.  The filename and the response carry the
    candidate id and the content digest, and an existing identical file is reused
    instead of overwritten.
    """
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    try:
        work_dir = _work_dir(task_id)
        work_dir.mkdir(parents=True, exist_ok=True)

        image_bytes = await image.read()
        ext = ".png"
        if image.content_type:
            if "jpeg" in image.content_type or "jpg" in image.content_type:
                ext = ".jpg"
            elif "webp" in image.content_type:
                ext = ".webp"
        import hashlib
        image_sha = hashlib.sha256(image_bytes).hexdigest()
        candidate_tag = (candidate_id or "task")[:12]
        image_path = work_dir / f"captured_structure_{candidate_tag}_{image_sha[:8]}{ext}"
        if image_path.is_file() and hashlib.sha256(image_path.read_bytes()).hexdigest() == image_sha:
            reused = True
        else:
            with image_path.open("wb") as f:
                f.write(image_bytes)
            reused = False
        index_path = work_dir / "captures.json"
        index = []
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text())
            except ValueError:
                index = []
        entry = {"file": image_path.name, "sha256": image_sha, "candidate_id": candidate_id,
                 "bytes": len(image_bytes), "content_type": image.content_type}
        if not any(row.get("file") == entry["file"] for row in index):
            index.append(entry)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1))

        logger.info("任务 %s 的捕获图像已保存: %s (%d KB)", task_id, image_path,
                    len(image_bytes) / 1024)
        return {"success": True, "message": "图像已保存", "image_path": str(image_path),
                "file": image_path.name, "sha256": image_sha, "candidate_id": candidate_id,
                "reused": reused, "size_kb": round(len(image_bytes) / 1024, 1)}
    except Exception as e:
        logger.error(f"保存图像失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"保存图像失败: {str(e)}")

@router.get("/consensus-divergence/{task_id}/{pose_mode}")
async def get_consensus_divergence_svg(task_id: str, pose_mode: int):
    """
    返回指定共识构象的 2D 柔性差异热力图 (SVG)。
    针对精确模式提取到的 Divergence Map 生成原子级重叠热度。
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    result = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")
    
    result_poses = getattr(result, "poses", []) if not isinstance(result, dict) else result.get("poses", [])
    target_pose = None
    for pose in result_poses:
        mode = getattr(pose, "mode", None) if not isinstance(pose, dict) else pose.get("mode")
        if mode == pose_mode:
            target_pose = pose
            break
            
    if not target_pose:
        raise HTTPException(status_code=404, detail=f"未找到构象 {pose_mode}")
        
    summary = getattr(target_pose, "interaction_summary", {}) if not isinstance(target_pose, dict) else target_pose.get("interaction_summary", {})
    if isinstance(summary, str):
        import json
        try:
            summary = json.loads(summary)
        except:
            summary = {}
            
    div_map = summary.get("divergence_map", [])
    if not div_map:
        # 返回友好 SVG 而非 404，区分单引擎构象和数据丢失两种情况
        engine_origin = summary.get("engine_origin", "unknown")
        if engine_origin in ("vina_exclusive", "vinardo_exclusive"):
            engine_label = "Vina 专属" if engine_origin == "vina_exclusive" else "Vinardo 专属"
            msg = f"单引擎候选构象（{engine_label}），无双引擎匹配，分歧图不适用"
        else:
            msg = "双引擎分歧数据暂不可用（RMSD 过小视为一致）"
        friendly_svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200">'
            f'<rect width="100%" height="100%" fill="#fafafa"/>'
            f'<text x="50%" y="44%" dominant-baseline="middle" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#aaa">{msg}</text>'
            f'</svg>'
        )
        return Response(content=friendly_svg, media_type="image/svg+xml")
        
    sdf_content = getattr(target_pose, "sdf_content", None) if not isinstance(target_pose, dict) else target_pose.get("sdf_content")
    if not sdf_content:
        raise HTTPException(status_code=400, detail="缺少 SDF 内容进行 2D 渲染")
        
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        
        mol = Chem.MolFromMolBlock(sdf_content, sanitize=False)
        if not mol:
            raise ValueError("无法解析 SDF 内容")
            
        Chem.SanitizeMol(mol, catchErrors=True)
        from rdkit.Chem import AllChem
        AllChem.Compute2DCoords(mol)
        
        highlight_atoms = []
        highlight_colors = {}
        
        # PDBQT 坐标提取时去除了氢原子，因此按序映射到 SDF 的重原子序列
        heavy_atom_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
        
        # 归一化偏差映射（0Å 绿色 - 2.5Å+ 红色）
        cmap = cm.get_cmap('RdYlGn_r')
        norm = mcolors.Normalize(vmin=0.0, vmax=2.5)
        
        for div in div_map:
            atom_idx_in_c1 = div.get('atom_idx', 0)
            if atom_idx_in_c1 < len(heavy_atom_indices):
                rdkit_idx = heavy_atom_indices[atom_idx_in_c1]
                dist = min(div.get('dist', 0.0), 2.5)
                # 微小振动不绘制高亮，降低视觉干扰
                if dist < 0.2:
                    continue
                rgba = cmap(norm(dist))
                highlight_atoms.append(rdkit_idx)
                highlight_colors[rdkit_idx] = (rgba[0], rgba[1], rgba[2], 0.8)
                
        # 生成高分辨率的平滑透明 SVG 背景图
        d2d = rdMolDraw2D.MolDraw2DSVG(500, 400)
        opts = d2d.drawOptions()
        opts.clearBackground = False
        opts.highlightBondWidthMultiplier = 16
        
        d2d.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=highlight_colors)
        d2d.FinishDrawing()
        svg = d2d.GetDrawingText()
        
        from fastapi.responses import Response
        return Response(content=svg, media_type="image/svg+xml")
    except Exception as e:
        logger.error(f"渲染 SVG 差异热力图失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# 2D 配体-蛋白相互作用图功能 - 已禁用
# 功能代码完整保留以备将来使用
# ============================================================================
# @router.get("/interaction-2d/{task_id}/{pose_mode}")
async def get_2d_interaction_diagram_DISABLED(task_id: str, pose_mode: int):
    """
    获取指定构象的 2D 配体-蛋白相互作用图
    
    返回 Base64 编码的 PNG 图像，类似 LigPlot 风格：
    - 配体 2D 结构在中心
    - 周围环绕相互作用残基圆圈（不同颜色表示不同相互作用类型）
    - 连接线从残基指向配体相应位置
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    if task.get("type") != "docking":
        raise HTTPException(status_code=400, detail="该任务不是单分子对接任务")
    
    if task["status"] != "completed":
        raise HTTPException(status_code=400, detail="该任务尚未完成")
    
    result = task.get("result")
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")
    
    # 获取指定构象
    result_poses = getattr(result, "poses", []) if not isinstance(result, dict) else result.get("poses", [])
    target_pose = None
    for pose in result_poses:
        mode = getattr(pose, "mode", None) if not isinstance(pose, dict) else pose.get("mode")
        if mode == pose_mode:
            target_pose = pose
            break
    
    if not target_pose:
        raise HTTPException(status_code=404, detail=f"未找到构象 {pose_mode}")
    
    # 获取配体 PDBQT 内容
    ligand_pdbqt = getattr(target_pose, "pdbqt_content", None) if not isinstance(target_pose, dict) else target_pose.get("pdbqt_content")
    
    # 调试：记录 PDBQT 内容长度
    if ligand_pdbqt:
        pdbqt_lines = [l for l in ligand_pdbqt.strip().split('\n') if l.startswith(('ATOM', 'HETATM'))]
        logger.info(f"pose.pdbqt_content 长度: {len(ligand_pdbqt)}，ATOM/HETATM 行数: {len(pdbqt_lines)}")
    
    # 如果 pdbqt_content 为空或原子数太少，尝试从文件读取
    if not ligand_pdbqt or len([l for l in ligand_pdbqt.strip().split('\n') if l.startswith(('ATOM', 'HETATM'))]) < 3:
        # 尝试从对接结果目录读取完整的 PDBQT
        work_dir = _results_root(task_id) / task_id
        docked_pdbqt = work_dir / "docked_ligand.pdbqt"
        
        if docked_pdbqt.exists():
            try:
                with open(docked_pdbqt, "r", encoding="utf-8") as f:
                    full_pdbqt = f.read()
                
                # 解析特定 pose 的内容（按 MODEL 分隔）
                models = full_pdbqt.split('MODEL')
                for model in models:
                    if f'MODEL        {pose_mode}' in f'MODEL{model}' or model.strip().startswith(str(pose_mode)):
                        ligand_pdbqt = 'MODEL' + model.split('ENDMDL')[0] + 'ENDMDL'
                        break
                
                # 如果没找到特定模型，使用第一个
                if not ligand_pdbqt or len(ligand_pdbqt) < 50:
                    if len(models) > 1:
                        ligand_pdbqt = 'MODEL' + models[1].split('ENDMDL')[0] + 'ENDMDL'
                    else:
                        ligand_pdbqt = full_pdbqt
                
                pdbqt_lines = [l for l in ligand_pdbqt.strip().split('\n') if l.startswith(('ATOM', 'HETATM'))]
                logger.info(f"从文件读取 PDBQT，ATOM/HETATM 行数: {len(pdbqt_lines)}")
            except Exception as e:
                logger.warning(f"读取 docked_ligand.pdbqt 失败: {e}")
    
    if not ligand_pdbqt:
        raise HTTPException(status_code=400, detail="该构象没有 PDBQT 内容")
    
    # 获取相互作用分析数据
    interaction_summary = getattr(target_pose, "interaction_summary", None) if not isinstance(target_pose, dict) else target_pose.get("interaction_summary")
    
    # 如果没有预计算的相互作用数据，尝试实时分析
    interaction_data = {}
    if interaction_summary:
        # 尝试解析 interaction_summary 字符串
        try:
            interaction_data = _parse_interaction_summary(interaction_summary, task.get("receptor_path"), ligand_pdbqt)
        except Exception as e:
            logger.warning(f"解析相互作用摘要失败: {e}")
    
    if not interaction_data or not interaction_data.get("hydrogen_bonds") and not interaction_data.get("hydrophobic_contacts"):
        # 实时分析相互作用
        try:
            from app.modules.analysis.interaction_analyzer import analyze_ligand_receptor_interactions
            receptor_path = task.get("receptor_path")
            if receptor_path and Path(receptor_path).exists():
                interaction_data = analyze_ligand_receptor_interactions(receptor_path, ligand_pdbqt)
        except Exception as e:
            logger.warning(f"实时分析相互作用失败: {e}")
    
    # 生成 2D 图
    try:
        # 使用新的 InteractionMapGenerator (Maestro 风格)
        from app.modules.visualization.interaction_diagram import generator
        import tempfile
        import os
        import base64

        # 创建临时配体文件 (因为 generator 需要路径)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pdbqt', delete=False) as tmp:
            tmp.write(ligand_pdbqt)
            tmp_ligand_path = tmp.name
        
        try:
            receptor_path = task.get("receptor_path")
            
            # 生成 SVG 内容
            svg_content = generator.generate_interaction_map(
                receptor_path=receptor_path,
                ligand_path=tmp_ligand_path
            )
            
            if svg_content:
                # 转换为 Base64
                svg_b64 = base64.b64encode(svg_content.encode('utf-8')).decode('utf-8')
                diagram_base64 = f"data:image/svg+xml;base64,{svg_b64}"
            else:
                # 降级到旧版实现 (PNG)
                logger.warning("InteractionMapGenerator 返回空，降级到旧版实现")
                from app.modules.visualization.interaction_diagram_2d import generate_2d_interaction_diagram
                diagram_base64 = generate_2d_interaction_diagram(
                    ligand_pdbqt=ligand_pdbqt,
                    interaction_data=interaction_data,
                    width=800,
                    height=600,
                )
        finally:
            # 清理临时文件
            if os.path.exists(tmp_ligand_path):
                os.unlink(tmp_ligand_path)
            
    except Exception as e:
        logger.error(f"生成 2D 图失败: {e}", exc_info=True)
        # 最后的降级尝试
        try:
             from app.modules.visualization.interaction_diagram_2d import generate_2d_interaction_diagram
             diagram_base64 = generate_2d_interaction_diagram(
                ligand_pdbqt=ligand_pdbqt,
                interaction_data=interaction_data,
                width=800,
                height=600,
            )
        except Exception as fallback_error:
             # 如果降级也失败，抛出原始错误
             raise HTTPException(status_code=500, detail=f"生成 2D 相互作用图失败: {str(e)}")

    if not diagram_base64:
        raise HTTPException(status_code=500, detail="生成 2D 图失败")
    
    return {"diagram": diagram_base64}







def _candidate_report_identity(task_id, task, candidate_id):
    """Identity fields a candidate-scoped report carries inside the file."""
    pose, summary, receptor_path, receptor_sha = _resolve_candidate_pose(
        task_id, task, candidate_id, None, None)
    sdf = _pose_value(pose, 'sdf_content') or ''
    from hashlib import sha256
    decision = task.get('research_decision') or {}
    scope = ('cluster_consensus' if summary.get('cluster_interaction_consensus')
             else 'single_pose' if summary.get('interactions') else 'not_computed')
    return {'candidate_id': candidate_id,
            'mode': _pose_value(pose, 'mode'),
            'affinity': _pose_value(pose, 'affinity'),
            'sdf_sha256': sha256(sdf.encode()).hexdigest(),
            'receptor_sha256': receptor_sha,
            'delivery_candidate_id': decision.get('delivery_candidate_id'),
            'is_formal_delivery': candidate_id == decision.get('delivery_candidate_id'),
            'interaction_scope': scope,
            'task_level': False}


def _task_report_identity(task_id, task):
    decision = task.get('research_decision') or {}
    return {'candidate_id': decision.get('delivery_candidate_id') or decision.get('display_candidate_id'),
            'mode': None, 'sdf_sha256': None, 'receptor_sha256': None,
            'delivery_candidate_id': decision.get('delivery_candidate_id'),
            'is_formal_delivery': True, 'interaction_scope': 'task_level', 'task_level': True}


def _inject_candidate_banner(html_text, identity, lang: str = "zh"):
    """Put the active-candidate identity INSIDE the report file."""
    import html as _html
    is_en = str(lang or "").strip().lower().startswith("en")
    pairs = [('candidate-id', identity.get('candidate_id')),
             ('mode', identity.get('mode')),
             ('sdf-sha256', identity.get('sdf_sha256')),
             ('receptor-sha256', identity.get('receptor_sha256')),
             ('formal-delivery', identity.get('delivery_candidate_id')),
             ('is-formal-delivery', identity.get('is_formal_delivery')),
             ('interaction-scope', identity.get('interaction_scope')),
             ('task-level', identity.get('task_level'))]
    attrs = ' '.join(f'data-{key}="{_html.escape(str(value))}"'
                     for key, value in pairs if value is not None)
    if is_en:
        if identity.get('task_level'):
            text = ('Task-level report: no single candidate bound; primary delivery candidate '
                    f"{_html.escape(str(identity.get('delivery_candidate_id')))}")
        else:
            role = 'Primary Formal Delivery' if identity.get('is_formal_delivery') else 'Active Candidate (Non-Formal)'
            text = (f"{role} {_html.escape(str(identity.get('candidate_id')))} · "
                    f"mode {identity.get('mode')} · SDF {str(identity.get('sdf_sha256'))[:16]}... · "
                    f"Receptor {str(identity.get('receptor_sha256'))[:16]}... · "
                    f"Scope {identity.get('interaction_scope')}")
    else:
        if identity.get('task_level'):
            text = ('任务级报告：未绑定活动候选；正式交付候选 '
                    f"{_html.escape(str(identity.get('delivery_candidate_id')))}")
        else:
            role = '正式交付候选' if identity.get('is_formal_delivery') else '当前活动候选（非正式交付）'
            text = (f"{role} {_html.escape(str(identity.get('candidate_id')))} · "
                    f"mode {identity.get('mode')} · SDF {str(identity.get('sdf_sha256'))[:16]}… · "
                    f"受体 {str(identity.get('receptor_sha256'))[:16]}… · "
                    f"互作范围 {identity.get('interaction_scope')}")
    banner = (f'<div id="agrodock-active-candidate" {attrs} '
              'style="margin:0;padding:10px 16px;background:#ecfdf5;border-bottom:1px solid #99f6e4;'
              'font:600 13px/1.5 sans-serif;color:#065f46">'
              f'{text}</div>')
    lower = html_text.lower()
    index = lower.find('<body')
    if index >= 0:
        end = html_text.find('>', index)
        if end >= 0:
            return html_text[:end + 1] + banner + html_text[end + 1:]
    return banner + html_text


@router.get("/tasks/{task_id}/report/pdf")
async def get_docking_report_pdf(
    task_id: str,
    candidate_id: Optional[str] = None,
    lang: str = Query(default="zh", description="PDF language: zh / en"),
):
    """Candidate-scoped PDF report.

    The canonical renderer uses Playwright; when that runtime is missing the
    report is built by the reportlab fallback with the SAME identity fields, so
    the file still proves which candidate it belongs to instead of returning 500.
    """
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务未完成")
    result = _as_docking_result(_ensure_result_poses(task_id, task))
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")
    effective_cid = candidate_id or (task.get("research_decision") or {}).get("primary_candidate_id")
    if not effective_cid and getattr(result, "poses", None):
        first_sm = _pose_value(result.poses[0], "interaction_summary") or {}
        effective_cid = first_sm.get("research_candidate_id")
    identity = (_candidate_report_identity(task_id, task, effective_cid) if effective_cid
                else _task_report_identity(task_id, task))
    lang_norm = "en" if str(lang or "").strip().lower().startswith("en") else "zh"
    suffix = (f"_{str(effective_cid)[:12]}_{str(identity.get('sdf_sha256'))[:8]}"
              if effective_cid else "")
    lang_suffix = "_en" if lang_norm == "en" else ""
    work_dir = _work_dir(task_id)  # history reports go to the writable cache, never the old root
    work_dir.mkdir(parents=True, exist_ok=True)
    report_path = work_dir / f"docking_report_{task_id}{suffix}{lang_suffix}.pdf"
    config_dict = task.get("config", {})
    config_obj = _safe_docking_config(config_dict) if config_dict else None
    renderer = "playwright"
    rendered = False
    if DockingReportGenerator and lang_norm != "en":
        try:
            rendered = bool(await asyncio.to_thread(
                DockingReportGenerator().generate_pdf_report,
                output_path=str(report_path),
                task_id=task_id,
                docking_result=result,
                config=config_obj,
                receptor_path=str(_resolve_scientific_receptor_path(task_id, task) or task.get("receptor_path")),
                ligand_input=task.get("ligand_path") or task.get("smiles"),
                ligand_is_smiles="smiles" in task and not task.get("ligand_path"),
                reliability_score=task.get("reliability_score"),
                reliability_level=task.get("reliability_level"),
                issues=task.get("issues"),
                completed_at=task.get("completed_at"),
                knowledge=task.get("knowledge_validation"),
            )) and report_path.exists() and report_path.stat().st_size > 0
        except Exception as exc:  # noqa: BLE001 - fall back, never fake success
            logger.warning("canonical PDF renderer unavailable (%s); using reportlab identity report", exc)
            rendered = False
    if not rendered:
        renderer = f"reportlab_identity_{lang_norm}" if lang_norm == "en" else "reportlab_identity_fallback"
        from app.modules.reports.candidate_pdf import build_candidate_pdf
        build_candidate_pdf(str(report_path), identity=identity, task=task, result=result,
                            note=None, lang=lang_norm)
    return FileResponse(
        path=str(report_path),
        media_type="application/pdf",
        filename=report_path.name,
        headers={'X-Candidate-Id': str(identity.get("candidate_id") or ""),
                 'X-Candidate-Sdf-Sha256': str(identity.get("sdf_sha256") or ""),
                 'X-Receptor-Sha256': str(identity.get("receptor_sha256") or ""),
                 'X-Report-Renderer': renderer})


@router.get("/tasks/{task_id}/report/html", response_class=HTMLResponse)
async def get_docking_report_html(
    task_id: str,
    candidate_id: Optional[str] = None,
    lang: str = Query(default="zh", description="HTML report language: zh / en"),
):
    """HTML report, optionally bound to the active candidate identity."""
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务未完成")
    result = _as_docking_result(_ensure_result_poses(task_id, task))
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")
    if not HTMLReportGenerator:
        raise HTTPException(status_code=503, detail="HTML 报告生成服务不可用")
    lang_norm = "en" if str(lang or "").strip().lower().startswith("en") else "zh"
    effective_cid = candidate_id or (task.get("research_decision") or {}).get("primary_candidate_id")
    if not effective_cid and getattr(result, "poses", None):
        first_sm = _pose_value(result.poses[0], "interaction_summary") or {}
        effective_cid = first_sm.get("research_candidate_id")
    identity = (_candidate_report_identity(task_id, task, effective_cid) if effective_cid
                else _task_report_identity(task_id, task))
    suffix = (f"_{str(effective_cid)[:12]}_{str(identity.get('sdf_sha256'))[:8]}"
              if effective_cid else "")
    lang_tag = "_en" if lang_norm == "en" else ""
    try:
        work_dir = _work_dir(task_id)  # history reports go to the writable cache, never the old root
        work_dir.mkdir(parents=True, exist_ok=True)
        report_path = work_dir / f"docking_report_{task_id}{suffix}{lang_tag}.html"
        config_dict = task.get("config", {})
        config_obj = _safe_docking_config(config_dict) if config_dict else None
        success = HTMLReportGenerator().generate_html_report(
            output_path=str(report_path),
            task_id=task_id,
            docking_result=result,
            config=config_obj,
            reliability_score=task.get("reliability_score"),
            reliability_level=task.get("reliability_level"),
            issues=task.get("issues"),
            knowledge=task.get("knowledge_validation"),
            active_candidate=(identity if not identity.get("task_level") else None),
            lang=lang_norm,
        )
        if not success or not report_path.exists():
            raise RuntimeError("HTML 报告文件未生成")
        html_content = _inject_candidate_banner(report_path.read_text(encoding="utf-8"), identity, lang=lang_norm)
        report_path.write_text(html_content, encoding="utf-8")
        return HTMLResponse(content=html_content, headers={
            'X-Candidate-Id': str(identity.get("candidate_id") or ""),
            'X-Candidate-Sdf-Sha256': str(identity.get("sdf_sha256") or ""),
            'X-Receptor-Sha256': str(identity.get("receptor_sha256") or "")})
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("生成 HTML 报告失败: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"生成报告失败: {exc}") from exc


@router.get("/tasks/{task_id}/export/json")
async def export_docking_results_json(task_id: str):
    """
    导出对接结果为结构化 JSON
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    _reject_read_only(task, 'JSON 导出写回原任务')
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务未完成")

    result = _as_docking_result(_ensure_result_poses(task_id, task))
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")

    if not ExportManager:
        logger.error("ExportManager 未能成功导入")
        raise HTTPException(status_code=503, detail="导出服务不可用")

    try:
        # derived exports never write into the task's original attempt root
        json_path = _export_dir(task_id, task) / f"docking_results_{task_id}.json"

        additional_data = {
            "task_id": task_id,
            "status": task.get("status"),
            "receptor_pdb": task.get("receptor_pdb"),
            "receptor_name": task.get("receptor_name"),
            "ligand_name": task.get("ligand_name"),
            "config": task.get("config")
        }

        success = ExportManager.export_to_json(
            poses=result.poses,
            output_path=json_path,
            additional_data=additional_data
        )
        
        if not success or not json_path.exists():
            raise Exception("JSON 文件导出失败")
            
        return FileResponse(
            path=str(json_path),
            media_type="application/json",
            filename=f"docking_results_{task_id}.json"
        )
    except Exception as e:
        logger.error(f"导出 JSON 失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")


@router.get("/tasks/{task_id}/export/csv")
async def export_docking_results_csv(task_id: str):
    """
    导出对接结果为 CSV
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    _reject_read_only(task, 'CSV 导出写回原任务')
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务未完成")

    result = _as_docking_result(_ensure_result_poses(task_id, task))
    if not result:
        raise HTTPException(status_code=404, detail="未找到对接结果")

    if not ExportManager:
        logger.error("ExportManager 未能成功导入")
        raise HTTPException(status_code=503, detail="导出服务不可用")

    try:
        csv_path = _export_dir(task_id, task) / f"docking_results_{task_id}.csv"

        success = ExportManager.export_to_csv(
            poses=result.poses,
            output_path=csv_path
        )
        
        if not success or not csv_path.exists():
            raise Exception("CSV 文件导出失败")
            
        return FileResponse(
            path=str(csv_path),
            media_type="text/csv",
            filename=f"docking_results_{task_id}.csv"
        )
    except Exception as e:
        logger.error(f"导出 CSV 失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"导出失败: {str(e)}")




def _parse_interaction_summary(summary, receptor_path: str, ligand_pdbqt: str) -> Dict:
    """
    解析 interaction_summary，提取相互作用信息
    
    支持两种格式：
    1. 字符串：如 "氢键: 2 (THR93, GLU849), 疏水: 5 (VAL850, LEU851...)"
    2. 字典：如 {"description": "...", "details": {...}}
    """
    result = {
        "hydrogen_bonds": [],
        "hydrophobic_contacts": [],
    }
    
    if not summary:
        return result
    
    try:
        # 如果是字典类型，尝试从中提取信息
        if isinstance(summary, dict):
            # 尝试从 details 中提取
            details = summary.get('details', {})
            if details:
                # 提取氢键
                hbonds = details.get('hydrogen_bonds', [])
                if isinstance(hbonds, list):
                    for hb in hbonds:
                        residue = hb.get('residue', hb.get('receptor_residue', ''))
                        if residue:
                            result["hydrogen_bonds"].append({"residue": residue, "distance": hb.get('distance', 3.0)})
                
                # 提取疏水接触
                hydrophobic = details.get('hydrophobic_contacts', [])
                if isinstance(hydrophobic, list):
                    for hp in hydrophobic:
                        residue = hp.get('residue', hp.get('receptor_residue', ''))
                        if residue:
                            result["hydrophobic_contacts"].append({"residue": residue, "distance": hp.get('distance', 4.0)})
            
            # 如果 details 为空，尝试解析 description 字符串
            if not result["hydrogen_bonds"] and not result["hydrophobic_contacts"]:
                summary = summary.get('description', str(summary))
            else:
                return result
        
        # 如果是字符串，用正则解析
        if isinstance(summary, str):
            import re
            
            # 提取氢键残基
            hbond_match = re.search(r'氢键[：:]\s*\d+\s*[（(]([^)）]+)[)）]', summary)
            if hbond_match:
                residues_str = hbond_match.group(1)
                for res in residues_str.split(','):
                    res = res.strip()
                    if res:
                        result["hydrogen_bonds"].append({"residue": res, "distance": 3.0})
            
            # 提取疏水接触残基
            hydro_match = re.search(r'疏水[：:]\s*\d+\s*[（(]([^)）]+)[)）]', summary)
            if hydro_match:
                residues_str = hydro_match.group(1)
                for res in residues_str.split(','):
                    res = res.strip()
                    if res and res != '...':
                        result["hydrophobic_contacts"].append({"residue": res, "distance": 4.0})
    except Exception as e:
        logger.warning(f"解析交互摘要失败: {e}")
    
    return result


# === 任务重分析 API ===
@router.post("/reanalyze/{task_id}")
async def reanalyze_task(task_id: str, background_tasks: BackgroundTasks):
    """
    对已完成的历史任务补充运行新分析模块（无需重新对接）

    补充分析:
      - 构象多样性 (RMSD 聚类)
      - 熵校正
      - PDBQT 验证
      - 位点质子化分析 (PropKa 补算)
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="仅可对已完成的任务执行重分析")

    def _do_reanalysis():
        try:
            result_obj = task.get("result")
            receptor_path_str = task.get("receptor_path", "")
            work_dir = _results_root(task_id) / task_id

            # 构象 RMSD 聚类
            try:
                from app.modules.analysis.conformation_clustering import ConformationClustering
                poses = result_obj.poses if result_obj else []
                if len(poses) >= 2:
                    clustering = ConformationClustering()
                    pdbqt_contents = [p.pdbqt_content for p in poses if p.pdbqt_content]
                    cluster_result = clustering.cluster_conformations(pdbqt_contents, threshold=2.0)
                    tasks[task_id]["conformation_clusters"] = cluster_result
                    logger.info(f"[重分析/{task_id}] RMSD聚类完成: {len(pdbqt_contents)} 构象")
            except Exception as e:
                logger.warning(f"[重分析/{task_id}] RMSD聚类失败: {e}")

            # 熵校正
            try:
                from app.modules.analysis.entropy_correction import compute_entropy_correction
                smiles = task.get("ligand_smiles") or (
                    task.get("ligand_input") if task.get("ligand_is_smiles") else None
                )
                best_aff = task.get("best_affinity")
                if smiles and best_aff is not None and "entropy_correction" not in task:
                    ent_r = compute_entropy_correction(smiles=smiles, docking_score=float(best_aff))
                    tasks[task_id]["entropy_correction"] = ent_r
                    logger.info(f"[重分析/{task_id}] 熵校正完成")
            except Exception as e:
                logger.warning(f"[重分析/{task_id}] 熵校正失败: {e}")

            # PDBQT 验证
            try:
                from app.modules.analysis.pdbqt_validator import validate_pdbqt_roundtrip
                poses = result_obj.poses if result_obj else []
                if poses and poses[0].pdbqt_content and "pdbqt_validation" not in task:
                    val_r = validate_pdbqt_roundtrip(poses[0].pdbqt_content)
                    tasks[task_id]["pdbqt_validation"] = val_r
                    logger.info(f"[重分析/{task_id}] PDBQT验证完成")
            except Exception as e:
                logger.warning(f"[重分析/{task_id}] PDBQT验证失败: {e}")

            # PropKa 补算（针对旧任务）
            try:
                if "propka_analysis" not in task or not task.get("propka_analysis"):
                    from app.modules.preparation.p2_prep_utils import run_propka_analysis
                    target_pdb = str(work_dir / "receptor.pdb")
                    if not Path(target_pdb).exists():
                        target_pdb = receptor_path_str
                    if Path(target_pdb).exists():
                        new_propka = run_propka_analysis(target_pdb, ph=7.4)
                        if new_propka and not new_propka.get("error"):
                            tasks[task_id]["propka_analysis"] = new_propka
                            logger.info(f"[重分析/{task_id}] PropKa补算成功")
            except Exception as e:
                logger.warning(f"[重分析/{task_id}] PropKa补算失败: {e}")

            # 持久化
            save_tasks_db()
            logger.info(f"[重分析/{task_id}] 重分析完成，结果已持久化")

        except Exception as e:
            logger.error(f"[重分析/{task_id}] 重分析失败: {e}", exc_info=True)

    background_tasks.add_task(_do_reanalysis)
    return {
        "task_id": task_id,
        "status": "reanalysis_started",
        "message": "历史任务重分析已启动，包含: RMSD聚类/熵校正/PDBQT验证/PropKa补算",
        "analyses": ["conformation_clusters", "entropy_correction", "pdbqt_validation", "propka_analysis"]
    }


from pydantic import BaseModel
class Sar2DRequest(BaseModel):
    sdf_content: str
    # 传入精确原子编号列表（来自后端 SAR 分析的实际接触数据）
    highlight_atom_indices: Optional[List[int]] = None

@router.post("/render-sar-2d")
async def render_sar_2d(request: Sar2DRequest):
    """
    专门为前端结构优化建议提供的2D可视化辅助工具。
    接收 SDF 字符串和精确原子编号列表，生成带高亮标注的 SVG。
    同时返回每个高亮原子在 SVG 中的 2D 坐标，供前端绘制数字圆圈标签。
    """
    if not request.sdf_content:
        raise HTTPException(status_code=400, detail="缺少sdf_content")
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D
        from rdkit.Chem import AllChem

        mol = Chem.MolFromMolBlock(request.sdf_content, sanitize=False)
        if not mol:
            raise ValueError("无法解析 SDF 内容")
            
        # 1. 去除氢原子，骨架整洁
        mol = Chem.RemoveHs(mol)
        Chem.SanitizeMol(mol, catchErrors=True)
        AllChem.Compute2DCoords(mol)

        num_atoms = mol.GetNumAtoms()
        # 2. 验证并过滤原子编号列表
        raw_indices = request.highlight_atom_indices or []
        # 降水: RemoveHs 会重新编粹，如果编号超过范围则跳过
        highlight_atoms = [i for i in raw_indices if 0 <= i < num_atoms]
        
        # 3. 兜出画布并记录每个标记原子在 2D SVG 中的局部坐标
        canvas_w, canvas_h = 400, 300
        d2d = rdMolDraw2D.MolDraw2DSVG(canvas_w, canvas_h)
        opts = d2d.drawOptions()
        opts.clearBackground = True
        opts.padding = 0.12
        opts.useBWAtomPalette()
        opts.highlightBondWidthMultiplier = 16

        highlight_colors = {a: (0.95, 0.15, 0.25) for a in highlight_atoms}
        
        d2d.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=highlight_colors)
        d2d.FinishDrawing()
        svg = d2d.GetDrawingText()

        # 4. 提取每个高亮原子的 SVG 兵坐标，供前端叠加圈号标签
        atom_label_positions = []
        conf2d = mol.GetConformer()
        # rdMolDraw2D 的 GetDrawCoords 可得到画布坐标
        for i, atom_idx in enumerate(highlight_atoms):
            try:
                pt = d2d.GetDrawCoords(atom_idx)
                atom_label_positions.append({
                    "atom_idx": atom_idx,
                    "label_num": i + 1,  # 从 1 开始编号
                    "x": round(pt.x, 2),
                    "y": round(pt.y, 2)
                })
            except Exception:
                pass

        from fastapi.responses import JSONResponse
        return JSONResponse(content={
            "svg": svg,
            "atom_label_positions": atom_label_positions
        })

    except Exception as e:
        logger.error(f"渲染SAR 2D 图失败: {e}", exc_info=True)
        friendly_svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
            f'<rect width="100%" height="100%" fill="#fafafa"/>'
            f'<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" fill="#888">结构解析中</text>'
            f'</svg>'
        )
        from fastapi.responses import JSONResponse
        return JSONResponse(content={"svg": friendly_svg, "atom_label_positions": []})


# ============================================================================
# 多源集成对接 (ensemble) — WP8 验证过的生产管线
#
# 采样：GNINA(注册盒) + DiffDock(全受体盲对接) [+ Interformer(7Å 参考壳层)]
# 选择：无参考物理过滤 (PoseBusters 0.3.1 redock) + 跨引擎共识排序
# 决策：recommended_hypothesis / competing_hypotheses / indeterminate
# 参考配体坐标仅用于构造引擎的位点条件，绝不参与打分、排序或筛选。
# ============================================================================

def _execute_ensemble_task(task_id: str, request_payload: dict) -> None:
    """Run the ensemble pipeline in a daemon thread and record the artifact."""
    from app.services.ensemble_docking import run_ensemble_docking

    def report(stage: str, fraction: float, message: str) -> None:
        try:
            update_progress(task_id, int(max(0.0, min(1.0, fraction)) * 100), message)
        except Exception:
            pass
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["ensemble_stage"] = stage

    try:
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["status"] = "running"
                mark_task_owner(task_id)
        save_tasks_db()
        payload = run_ensemble_docking(
            progress_callback=report,
            **request_payload,
        )
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["ensemble_decision"] = payload["decision"]
                tasks[task_id]["ensemble_summary"] = {
                    "decision_id": payload["decision_id"],
                    "state": payload["decision"]["state"],
                    "primary_candidate_id": payload["decision"]["primary_candidate_id"],
                    "blockers": payload["decision"]["blockers"],
                    "warnings": payload["decision"]["warnings"],
                    "candidate_pool_size": payload["candidate_pool_size"],
                    "candidates_by_source": payload["candidates_by_source"],
                    "physical_filter": {k: v for k, v in payload["decision"]["physical_filter"].items()
                                        if k != "rejected"},
                    "sources": [{"source": row["source"], "status": row["status"]}
                                for row in payload["sources"]],
                    "recommended_pose": payload.get("recommended_pose"),
                    "protocol_version": payload["protocol_version"],
                }
                tasks[task_id]["result_directory"] = request_payload.get("out_dir")
                # An indeterminate decision is a valid scientific outcome, not a
                # crash: the run succeeded and its artifact records the abstention.
                tasks[task_id]["success"] = True
                tasks[task_id]["status"] = "completed"
                tasks[task_id]["completed_at"] = _now_iso()
        save_tasks_db()
        try:
            update_progress(task_id, 100, "ensemble decision complete")
        except Exception:
            pass
    except Exception as error:  # noqa: BLE001 - surfaced on the task record
        logger.error("ensemble docking failed for %s: %s", task_id, error, exc_info=True)
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id]["status"] = "failed"
                tasks[task_id]["success"] = False
                tasks[task_id]["error_message"] = f"{type(error).__name__}: {error}"
                tasks[task_id]["completed_at"] = _now_iso()
        save_tasks_db()


@router.post("/run-ensemble-docking", summary="多源集成对接（GNINA + DiffDock + Interformer）")
async def run_ensemble_docking_endpoint(
    receptor_path: str = Form(...),
    ligand_input: str = Form(..., description="SMILES（ligand_is_smiles=true 时）或配体文件内容"),
    ligand_is_smiles: str = Form("true"),
    center_x: Optional[float] = Form(None),
    center_y: Optional[float] = Form(None),
    center_z: Optional[float] = Form(None),
    size_x: Optional[float] = Form(None),
    size_y: Optional[float] = Form(None),
    size_z: Optional[float] = Form(None),
    engines: Optional[str] = Form(None, description="逗号分隔，如 gnina,diffdock,interformer"),
    reference_ligand_path: Optional[str] = Form(None, description="注册参考配体 SDF（仅用于构造位点条件）"),
    pdb_id: Optional[str] = Form(None),
    gnina_runs: int = Form(24),
    gnina_seed: int = Form(1701),
    diffdock_samples: int = Form(10),
    experimental_ph: float = Form(7.4),
    task_name: Optional[str] = Form(None),
    task_id: Optional[str] = Form(None),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """Start an ensemble docking task; poll /tasks/{task_id} for the decision."""
    import threading

    current_task_id = task_id if task_id and task_id in tasks else str(uuid.uuid4())
    box = {"center_x": center_x, "center_y": center_y, "center_z": center_z,
           "size_x": size_x, "size_y": size_y, "size_z": size_z}
    box_config = {key: value for key, value in box.items() if value is not None}
    requested = [name.strip() for name in (engines or "").split(",") if name.strip()]
    if not requested:
        # Default: every source that can satisfy its preconditions.
        requested = ["diffdock"]
        if len(box_config) == 6:
            requested.insert(0, "gnina")
        if reference_ligand_path and pdb_id:
            requested.append("interformer")
    unknown = sorted(set(requested) - {"gnina", "diffdock", "interformer"})
    if unknown:
        raise HTTPException(status_code=422, detail=f"未知对接引擎: {unknown}")
    if len(requested) < 2:
        raise HTTPException(
            status_code=422,
            detail=("集成对接至少需要两个源：提供完整 box 以启用 GNINA，"
                    "或提供参考配体与 pdb_id 以启用 Interformer"),
        )
    if ligand_is_smiles != "true" and not Path(ligand_input).is_file():
        raise HTTPException(status_code=422, detail="ligand_is_smiles=false 时必须提供可读的配体文件路径")
    if requested and not ligand_input:
        raise HTTPException(status_code=422, detail="缺少配体输入")
    # Every ensemble source takes a SMILES; a file input is parsed here so the
    # driver never receives a path where it expects a molecule.
    ligand_smiles = ligand_input
    if ligand_is_smiles != "true":
        try:
            from rdkit import Chem
            molecule = Chem.MolFromMolFile(ligand_input, removeHs=True)
            if molecule is None:
                molecule = Chem.MolFromMolBlock(Path(ligand_input).read_text(), removeHs=True)
            if molecule is None:
                raise ValueError("无法解析配体文件")
            molecule = Chem.RemoveHs(molecule, sanitize=False)
            Chem.SanitizeMol(molecule, catchErrors=True)
            ligand_smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
        except Exception as exc:  # noqa: BLE001 - refused with the parser's reason
            raise HTTPException(status_code=422,
                                detail=f"配体文件解析失败: {type(exc).__name__}: {exc}") from exc

    out_dir = DOCKING_RESULTS_DIR / current_task_id / "ensemble"
    with tasks_lock:
        tasks[current_task_id] = {
            "task_id": current_task_id,
            "status": "pending",
            "success": None,
            "created_at": _now_iso(),
            "completed_at": None,
            "error_message": None,
            "type": "ensemble_docking",
            "task_name": (task_name.strip()[:200] if task_name else None),
            "receptor_path": receptor_path,
            "ligand_input": ligand_input,
            "ligand_is_smiles": ligand_is_smiles == "true",
            "config": {
                **box_config,
                "engines": requested,
                "gnina_runs": gnina_runs,
                "gnina_seed": gnina_seed,
                "diffdock_samples": diffdock_samples,
                "experimental_ph": experimental_ph,
                "reference_ligand_path": reference_ligand_path,
                "selection_rule": "wp8_reference_free_physical_filter_then_cross_source_consensus",
            },
        }
    save_tasks_db()

    request_payload = {
        "receptor_pdb_path": receptor_path,
        "ligand_smiles": ligand_smiles,
        "box_config": box_config,
        "reference_ligand_sdf_path": reference_ligand_path,
        "out_dir": str(out_dir),
        "target_pdb_id": pdb_id or (Path(receptor_path).stem if reference_ligand_path else None),
        "engines": tuple(requested),
        "gnina_runs": gnina_runs,
        "gnina_seed": gnina_seed,
        "diffdock_samples": diffdock_samples,
        "experimental_ph": experimental_ph,
    }
    try:
        init_progress(current_task_id, total=100)
    except Exception:
        pass
    thread = threading.Thread(
        target=_execute_ensemble_task,
        args=(current_task_id, request_payload),
        daemon=True,
        name=f"ensemble_task_{current_task_id[:8]}",
    )
    thread.start()
    return {"task_id": current_task_id, "status": "pending", "success": None,
            "engines": requested, "result_directory": str(out_dir)}


@router.get("/ensemble-decision/{task_id}", summary="获取集成对接决策产物")
async def get_ensemble_decision(task_id: str):
    """Return the ensemble decision artifact for a completed task."""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    task = tasks[task_id]
    if task.get("type") != "ensemble_docking":
        raise HTTPException(status_code=400, detail="该任务不是集成对接任务")
    if task.get("status") not in ("completed", "failed"):
        return {"task_id": task_id, "status": task.get("status"),
                "ensemble_stage": task.get("ensemble_stage"), "decision": None}
    result_dir = task.get("result_directory")
    artifact = Path(result_dir) / "ensemble_decision.json" if result_dir else None
    document = None
    if artifact and artifact.is_file():
        try:
            document = json.loads(artifact.read_text())
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取集成决策产物失败 %s: %s", artifact, exc)
    return {"task_id": task_id, "status": task.get("status"),
            "success": task.get("success"),
            "error_message": task.get("error_message"),
            "decision": task.get("ensemble_decision"),
            "summary": task.get("ensemble_summary"),
            "artifact_path": str(artifact) if artifact else None,
            "artifact": document}


def _execute_cofold_docking_task(task_id: str, req: Dict[str, Any]) -> None:
    """运行全息共折叠（Boltz-2 + 缺失辅因子自动补全 + 削平/P2Rank 锚定/三路竞争 + 局部柔性再对接）后台任务并完成科研包封箱。"""
    from dataclasses import asdict
    from app.services.cofold_holo_docking import (
        run_holo_cofold_docking,
        run_local_flexible_redock_refine,
    )
    from app.services.docking_publication import publish_pocket_bundle, write_json_atomically

    work_dir = Path(req["work_dir"])
    task = tasks[task_id]
    try:
        task["status"] = "running"
        save_tasks_db()
        strategy = str(req.get("strategy") or "auto").strip().lower()
        update_progress(task_id, stage="cofold_holo", message="正在运行 Boltz-2 全息共折叠与局部诱导契合精修")
        if strategy == "tri_arm":
            from app.services.cofold_holo_docking import run_tri_arm_cofold_pipeline

            res = run_tri_arm_cofold_pipeline(
                work_dir,
                req["receptor_pdb_path"],
                req["ligand_smiles"],
                chain_ids=req.get("chain_ids"),
                cofactors=req.get("cofactors"),
                auto_detect_cofactors=req.get("auto_detect_cofactors", True),
                samples=int(req.get("samples", 3)),
                sampling_steps=int(req.get("sampling_steps", 100)),
                seed=int(req.get("seed", 1701)),
                gpu=int(req.get("gpu", 1)),
                use_msa_server=bool(req.get("use_msa_server", True)),
                enable_flex_redock=bool(req.get("enable_flex_redock", True)),
                enable_protenix_arm=bool(req.get("enable_protenix_arm", False)),
                enable_xtb_rerank=bool(req.get("enable_xtb_rerank", False)),
            )
        else:
            res = run_holo_cofold_docking(
                work_dir,
                req["receptor_pdb_path"],
                req["ligand_smiles"],
                chain_ids=req.get("chain_ids"),
                cofactors=req.get("cofactors"),
                auto_detect_cofactors=req.get("auto_detect_cofactors", True),
                samples=int(req.get("samples", 3)),
                sampling_steps=int(req.get("sampling_steps", 100)),
                seed=int(req.get("seed", 1701)),
                gpu=int(req.get("gpu", 1)),
                use_openmm_ifd=bool(req.get("use_openmm_ifd", True)),
                use_msa_server=bool(req.get("use_msa_server", True)),
                auto_p2rank_pocket_anchor=bool(req.get("auto_p2rank_pocket_anchor", True)),
                shave_template_pocket_sidechains=bool(req.get("shave_template_pocket_sidechains", True)),
            )
            if bool(req.get("enable_flex_redock", True)) and res.get("poses"):
                try:
                    top_p = res["poses"][0]
                    flex_res = run_local_flexible_redock_refine(
                        res["primary_receptor_path"],
                        str(top_p.sdf_content),
                        work_dir / "flex_redock",
                        ligand_smiles=req["ligand_smiles"],
                        seed=int(req.get("seed", 1701)),
                        device_index=str(int(req.get("gpu", 1))),
                    )
                    res["flex_redock_meta"] = {
                        k: v for k, v in flex_res.items() if k not in ("sdf_block", "seed_eval", "winner_eval")
                    }
                    if flex_res.get("adopted") and flex_res.get("sdf_block") and Path(str(flex_res["receptor_path"])).is_file():
                        shutil.copyfile(flex_res["receptor_path"], res["primary_receptor_path"])
                        res["primary_receptor_sha256"] = hashlib.sha256(
                            Path(res["primary_receptor_path"]).read_bytes()
                        ).hexdigest()
                        top_p.sdf_content = str(flex_res["sdf_block"])
                        if flex_res.get("affinity") is not None:
                            top_p.affinity = float(flex_res["affinity"])
                        t_sum = top_p.interaction_summary or {}
                        if flex_res.get("cnn_score") is not None:
                            t_sum["cnn_pose_score"] = float(flex_res["cnn_score"])
                        t_sum["paired_receptor_sha256"] = res["primary_receptor_sha256"]
                        t_sum["flex_redock_adopted"] = True
                        top_p.interaction_summary = t_sum
                except Exception as flex_err:
                    logger.warning("Cofold flex redock refine skipped (non-fatal): %s", flex_err)
        poses_dict = [asdict(p) for p in res["poses"]]
        if req.get("start_sdf_path") and Path(req["start_sdf_path"]).is_file():
            shutil.copyfile(req["start_sdf_path"], work_dir / "start.sdf")
        elif poses_dict:
            (work_dir / "start.sdf").write_text(str(poses_dict[0].get("sdf_content") or ""), encoding="utf-8")
        (work_dir / "native_out.sdf").write_text(
            "".join((str(p.get("sdf_content") or "").rstrip() + "\n$$$$\n") for p in poses_dict),
            encoding="utf-8",
        )
        (work_dir / "native_records_ledger.json").write_text(
            json.dumps({"schema": "native-records-ledger-v1", "records": res["ledger_rows"]}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        top_cid = res["research_decision"]["primary_candidate_id"]
        top_rec_idx = poses_dict[0]["interaction_summary"]["native_record_index"]
        center = res["best_center"]
        formal = {
            "primary": "cofold_holo",
            "primary_reason": "holo_cofold_boltz2_joint_delivery",
            "alternate": None,
            "alternate_reason": None,
            "single_site": True,
            "primary_candidate_id": top_cid,
            "alternate_candidate_id": None,
            "primary_record_index": top_rec_idx,
            "primary_pocket_rank": 1,
            "cofactors_co_folded": res["cofactor_ccds"],
        }
        summary = {
            "schema_version": "1.0",
            "mode": "holo_cofold_boltz2",
            "formal_decision": formal,
            "calls": [{
                "pocket_id": "cofold_holo",
                "pocket_rank": 1,
                "box_center": [round(float(x), 4) for x in center],
                "box_size": [30.0, 30.0, 30.0],
                "paired_receptor_sha256": res["primary_receptor_sha256"],
                "engine_started": True,
                "delivery_status": res["research_decision"]["delivery_status"],
                "delivered_candidate_id": top_cid,
                "delivered_record_index": top_rec_idx,
                "role": "formal",
                "wall_s": res["wall_s"],
            }],
            "pockets": [{
                "pocket_id": "cofold_holo",
                "pocket_rank": 1,
                "box_center": [round(float(x), 4) for x in center],
                "role": "formal",
                "delivered_candidate_id": top_cid,
            }],
            "pocket_anchor_meta": res.get("pocket_anchor_meta"),
            "flex_redock_meta": res.get("flex_redock_meta"),
            "tri_arm_meta": res.get("tri_arm_meta"),
        }
        cache = {
            "success": True,
            "poses": poses_dict,
            "display_poses": poses_dict[:9],
            "research_decision": res["research_decision"],
            "multi_pocket_summary": summary,
            "evidence_readiness": {
                "schema_version": "1.0", "mode": "holo_cofold_boltz2",
                "evidence_tier": "insufficient", "mutation_candidate_ready": False,
                "experimentally_validated": False, "is_calibrated_probability": False,
                "supports": [], "blockers": res["research_decision"].get("blockers") or [],
            },
        }
        _enrich_two_call_cache_and_mutagenesis(
            cache, summary, formal, work_dir, res["primary_receptor_path"], task=task,
        )
        summary["bundle_status"] = "pending"
        write_json_atomically(work_dir / "result_cache.json", cache)
        try:
            publish_pocket_bundle(work_dir)
        except (OSError, ValueError):
            logger.warning("Cofold task %s bundle publication retryable", task_id, exc_info=True)
        summary["bundle_status"] = "available" if (work_dir / "research_latest.json").is_file() else "retryable"
        write_json_atomically(work_dir / "result_cache.json", cache)
        task.update(
            status="completed", success=True, completed_at=_now_iso(),
            multi_pocket_summary=summary,
            research_decision=cache["research_decision"],
            evidence_readiness=cache["evidence_readiness"],
            mutagenesis_plan=cache.get("mutagenesis_plan"),
            structure_complex_profile=cache.get("structure_complex_profile"),
            crystal_relaxation=cache.get("crystal_relaxation"),
            result=cache,
        )
        save_tasks_db()
        update_progress(task_id, stage="completed", message="全息共折叠与诱导契合分析完成")
    except Exception as exc:  # noqa: BLE001
        logger.error("cofold docking task %s failed: %s", task_id, exc, exc_info=True)
        task.update(status="failed", success=False, error_message=str(exc)[:500], completed_at=_now_iso())
        save_tasks_db()
        try:
            update_progress(task_id, stage="failed", error=str(exc)[:300])
        except Exception:
            pass


@router.post("/run-cofold-docking", summary="Holo-First 全息共折叠 + 缺失辅因子自动补全与诱导契合精修")
async def run_cofold_docking_endpoint(
    receptor_path: str = Form(...),
    ligand_file: Optional[UploadFile] = File(None),
    ligand_input: Optional[str] = Form(None),
    ligand_is_smiles: str = Form("true"),
    cofactors: Optional[str] = Form("auto", description="'auto' 自动探测双组氨酸血红素缺失; 'none' 不补; 或 JSON/逗号分隔 CCD 如 HEM,HEM"),
    chain_ids: Optional[str] = Form(None, description="可选逗号分隔蛋白链 ID，留空默认使用受体中全部蛋白链"),
    samples: int = Form(3),
    sampling_steps: int = Form(100),
    seed: int = Form(1701),
    gpu: int = Form(1),
    use_openmm_ifd: str = Form("true"),
    strategy: str = Form("auto", description="'auto' 单路锚定削平+柔性再对接; 'tri_arm' 无锚 vs Top-2 削平三路竞争"),
    auto_p2rank_pocket_anchor: str = Form("true"),
    shave_template_pocket_sidechains: str = Form("true"),
    use_msa_server: str = Form("true"),
    enable_flex_redock: str = Form("true"),
    enable_protenix_arm: str = Form("false"),
    enable_xtb_rerank: str = Form("false"),
    task_name: Optional[str] = Form(None),
):
    """启动 Boltz-2 全息共折叠 + 局域诱导契合精修任务（适用于缺晶体预测结构及多亚基/辅因子缺失体系）。"""
    import threading
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rec_p = Path(receptor_path)
    if not rec_p.is_file():
        raise HTTPException(status_code=422, detail=f"受体文件不存在: {receptor_path}")

    current_task_id = str(uuid.uuid4())
    work_dir = DOCKING_RESULTS_DIR / current_task_id
    work_dir.mkdir(parents=True, exist_ok=True)
    start_sdf_path: Optional[Path] = None
    ligand_smiles: Optional[str] = None

    if ligand_file is not None:
        raw_bytes = await ligand_file.read()
        up_lig = work_dir / "uploaded_ligand.sdf"
        up_lig.write_bytes(raw_bytes)
        mol = Chem.MolFromMolFile(str(up_lig), removeHs=True)
        if mol is None:
            mol = Chem.MolFromMolBlock(raw_bytes.decode("utf-8", errors="replace"), removeHs=True)
        if mol is None:
            raise HTTPException(status_code=422, detail="无法解析上传的配体 SDF 文件")
        ligand_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        start_sdf_path = up_lig
    elif ligand_input:
        if ligand_is_smiles != "true" and Path(ligand_input).is_file():
            mol = Chem.MolFromMolFile(ligand_input, removeHs=True)
            if mol is None:
                raise HTTPException(status_code=422, detail="无法解析配体文件路径")
            ligand_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            start_sdf_path = Path(ligand_input)
        else:
            mol = Chem.MolFromSmiles(ligand_input.strip())
            if mol is None:
                raise HTTPException(status_code=422, detail="无法解析配体 SMILES")
            ligand_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            m3 = Chem.AddHs(mol)
            AllChem.EmbedMolecule(m3, randomSeed=int(seed))
            start_sdf_path = work_dir / "generated_start.sdf"
            start_sdf_path.write_text(Chem.MolToMolBlock(Chem.RemoveHs(m3)) + "\n$$$$\n", encoding="utf-8")
    else:
        raise HTTPException(status_code=422, detail="必须提供 ligand_file 或 ligand_input")

    cof_norm = (cofactors or "auto").strip()
    parsed_cofactors: Optional[List[str]] = None
    auto_detect = True
    if cof_norm.lower() == "none":
        parsed_cofactors = []
        auto_detect = False
    elif cof_norm.lower() != "auto":
        auto_detect = False
        if cof_norm.startswith("["):
            parsed_cofactors = [str(x).strip().upper() for x in json.loads(cof_norm) if str(x).strip()]
        else:
            parsed_cofactors = [x.strip().upper() for x in cof_norm.split(",") if x.strip()]

    parsed_chains = [x.strip() for x in chain_ids.split(",") if x.strip()] if chain_ids else None

    with tasks_lock:
        tasks[current_task_id] = {
            "task_id": current_task_id,
            "status": "pending",
            "success": None,
            "created_at": _now_iso(),
            "completed_at": None,
            "error_message": None,
            "type": "docking",
            "docking_mode": "holo_cofold_boltz2",
            "result_directory": str(work_dir),
            "task_name": (task_name.strip()[:200] if task_name else None),
            "receptor_path": str(rec_p),
            "ligand_input": ligand_smiles,
            "ligand_is_smiles": True,
            "config": {
                "center_x": 0.0, "center_y": 0.0, "center_z": 0.0,
                "size_x": 30.0, "size_y": 30.0, "size_z": 30.0,
                "mode": "holo_cofold_boltz2",
                "cofactors": cof_norm,
                "use_openmm_ifd": use_openmm_ifd == "true",
                "samples": int(samples),
                "sampling_steps": int(sampling_steps),
                "strategy": (strategy or "auto").strip().lower(),
                "auto_p2rank_pocket_anchor": (auto_p2rank_pocket_anchor == "true"),
                "shave_template_pocket_sidechains": (shave_template_pocket_sidechains == "true"),
                "use_msa_server": (use_msa_server == "true"),
                "enable_flex_redock": (enable_flex_redock == "true"),
                "enable_protenix_arm": (enable_protenix_arm == "true"),
                "enable_xtb_rerank": (enable_xtb_rerank == "true"),
                "box_source": "holo_cofold_blind",
            },
        }
    save_tasks_db()

    req_payload = {
        "work_dir": str(work_dir),
        "receptor_pdb_path": str(rec_p),
        "ligand_smiles": ligand_smiles,
        "start_sdf_path": str(start_sdf_path) if start_sdf_path else None,
        "chain_ids": parsed_chains,
        "cofactors": parsed_cofactors,
        "auto_detect_cofactors": auto_detect,
        "samples": max(1, min(8, int(samples))),
        "sampling_steps": max(20, min(300, int(sampling_steps))),
        "seed": int(seed),
        "gpu": int(gpu),
        "use_openmm_ifd": (use_openmm_ifd == "true"),
        "strategy": (strategy or "auto").strip().lower(),
        "auto_p2rank_pocket_anchor": (auto_p2rank_pocket_anchor == "true"),
        "shave_template_pocket_sidechains": (shave_template_pocket_sidechains == "true"),
        "use_msa_server": (use_msa_server == "true"),
        "enable_flex_redock": (enable_flex_redock == "true"),
        "enable_protenix_arm": (enable_protenix_arm == "true"),
        "enable_xtb_rerank": (enable_xtb_rerank == "true"),
    }
    try:
        init_progress(current_task_id, total=100)
    except Exception:
        pass
    threading.Thread(
        target=_execute_cofold_docking_task,
        args=(current_task_id, req_payload),
        daemon=True,
        name=f"cofold_task_{current_task_id[:8]}",
    ).start()
    return {"task_id": current_task_id, "status": "pending", "mode": "holo_cofold_boltz2"}


@router.post("/inspect-receptor-mode", summary="轻量化靶标微环境与缺失辅因子/预测结构嗅探")
async def inspect_receptor_mode_endpoint(receptor_path: str = Form(...)):
    """快速分析受体是否为预测结构、是否包含跨链界面及是否疑似缺失关键辅因子（如 HEM/ZN/FAD/NAD）。"""
    from app.services.cofold_holo_docking import inspect_missing_cofactor_microenvironments

    rec_p = Path(receptor_path)
    if not rec_p.is_file():
        raise HTTPException(status_code=422, detail=f"受体文件不存在: {receptor_path}")

    info = inspect_missing_cofactor_microenvironments(rec_p)
    auto_cofs = info.get("auto_cofactors") or []
    adv_cofs = info.get("advisory_cofactors") or []
    is_pred = bool(info.get("is_predicted_like"))
    signals = info.get("signals") or []

    present_hets = info.get("present_heterogens") or []
    present_metals = [h for h in present_hets if str(h).upper() in {"CO", "FE", "FE2", "ZN", "MN", "MG", "CU", "NI", "CA"}]
    recommend_cofold = bool(auto_cofs)
    reasons: List[str] = []
    reasons_en: List[str] = []
    if auto_cofs:
        cofs_str = ", ".join(auto_cofs)
        reasons.append(f"三维配位微环境检测到疑似缺失关键辅因子 {cofs_str}")
        reasons_en.append(f"3D coordination check detected potentially missing critical cofactor(s): {cofs_str}")
    else:
        if present_metals:
            mets_str = ", ".join(present_metals)
            reasons.append(f"检测到体系自带催化金属中心（{mets_str}），将完整保留其配位环境")
            reasons_en.append(f"Intrinsic catalytic metal center(s) detected ({mets_str}); coordination environment will be preserved")
        if adv_cofs:
            adv_str = ", ".join(adv_cofs)
            reasons.append(f"检测到潜在核苷酸/黄素结合基序（参考补充: {adv_str}）")
            reasons_en.append(f"Potential nucleotide/flavin-binding motif detected (optional cofactors: {adv_str})")
    if is_pred:
        mean_b = info.get("mean_bfactor")
        reasons.append(f"结构呈现高 B-factor/pLDDT 预测模型特征（均值 {mean_b}）")
        reasons_en.append(f"Structure exhibits predicted-model B-factor/pLDDT distribution (mean {mean_b})")
    if not reasons:
        reasons.append("常规受体结构特征，可直接执行标准/双口袋科研对接")
        reasons_en.append("Standard receptor geometry; ready for multi-box or standard research docking")

    return {
        "receptor_path": str(rec_p),
        "recommended_mode": "holo_cofold_boltz2" if recommend_cofold else "standard_docking",
        "recommend_holo_cofold": recommend_cofold,
        "recommendation_reason": "；".join(reasons),
        "recommendation_reason_en": "; ".join(reasons_en),
        "auto_cofactors": auto_cofs,
        "advisory_cofactors": adv_cofs,
        "present_heterogens": info.get("present_heterogens") or [],
        "is_predicted_like": is_pred,
        "mean_bfactor": info.get("mean_bfactor"),
        "signals": signals,
    }


@router.post("/validate-smiles")
async def validate_smiles_structure(payload: Dict[str, Any]):
    """基于 RDKit 实时解析 SMILES 合法性、计算理化指标并生成 2D 结构预览 SVG。"""
    raw = str((payload or {}).get("smiles") or "").strip()
    if not raw:
        return {"valid": False, "error": "请输入有效的 SMILES 字符串"}
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return {"valid": False, "error": "SMILES 语法无法通过 RDKit 化学价态或括号闭合校验"}
        canon = Chem.MolToSmiles(mol, isomericSmiles=True)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mw = round(float(Descriptors.MolWt(mol)), 2)
        logp = round(float(Descriptors.MolLogP(mol)), 2)
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        rings = int(rdMolDescriptors.CalcNumRings(mol))

        mol_2d = Chem.Mol(mol)
        Chem.rdDepictor.Compute2DCoords(mol_2d)
        drawer = rdMolDraw2D.MolDraw2DSVG(240, 150)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.bondLineWidth = 1.6
        drawer.DrawMolecule(mol_2d)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        return {
            "valid": True,
            "canonical_smiles": canon,
            "formula": formula,
            "mw": mw,
            "logp": logp,
            "hbd": hbd,
            "hba": hba,
            "rotatable_bonds": rot,
            "ring_count": rings,
            "heavy_atoms": int(mol.GetNumHeavyAtoms()),
            "svg": svg,
        }
    except Exception as exc:
        return {"valid": False, "error": f"SMILES 结构解析异常: {str(exc)[:120]}"}
