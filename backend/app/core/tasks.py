# -*- coding: utf-8 -*-
"""
任务管理与持久化模块
负责管理全局任务状态、文件持久化以及线程锁
"""
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

from app.core.utils import clean_dict

# 基础目录配置 (backend/)
BASE_DIR = Path(__file__).resolve().parent.parent.parent


# 数据文件路径。
# AGRODOCK_TASKS_DB allows storing persistent task databases outside an immutable installation directory.
TASKS_DB_FILE = Path(os.environ.get("AGRODOCK_TASKS_DB") or (BASE_DIR / "tasks_db.json"))
MD_TASKS_DB_FILE = Path(os.environ.get("AGRODOCK_MD_TASKS_DB") or (BASE_DIR / "md_tasks_db.json"))

# 全局变量
tasks: Dict[str, Dict[str, Any]] = {}
md_tasks: Dict[str, Dict[str, Any]] = {}

# 全局锁
# 使用 RLock 防止同一线程在持锁更新任务后调用 save_tasks_db()
# 再次进入锁时发生自死锁（reload/shutdown 时会表现为卡在 application shutdown）。
tasks_lock = threading.RLock()
md_tasks_lock = threading.RLock()

# 本进程的运行实例标识。任务在开始时记录 owner；进程退出后 owner 的 pid
# 不再存活，据此可判定"仍在处理中但没有 worker"的孤儿任务。
PROCESS_INSTANCE_ID = uuid.uuid4().hex


def import_history_tasks(attempt_roots) -> Dict[str, Any]:
    """Register completed tasks of earlier attempts as READ-ONLY history.

    ``attempt_roots`` is a sequence of dicts ``{version, attempt, root}``.  Only
    terminal tasks are imported; an in-flight record from another process is not
    revived.  The original records are never modified: each imported task keeps
    ``results_root`` pointing at its own attempt so the read endpoints resolve
    the original artifacts, and ``read_only`` makes the write paths refuse it.
    """
    report = {"imported": [], "skipped": [], "roots": []}
    for spec in attempt_roots or []:
        root = Path(spec["root"])
        db_path = root / "tasks_db.json"
        report["roots"].append({"version": spec.get("version"), "attempt": spec.get("attempt"),
                                "root": str(root), "db": db_path.is_file()})
        if not db_path.is_file():
            continue
        try:
            data = json.loads(db_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - history must not break startup
            report["skipped"].append({"root": str(root), "reason": f"unreadable:{exc}"})
            continue
        with tasks_lock:
            for task_id, record in (data or {}).items():
                if task_id in tasks:
                    report["skipped"].append({"task_id": task_id, "reason": "already_registered"})
                    continue
                status = str(record.get("status") or "")
                if status in {"processing", "pending", "running", "queued"}:
                    report["skipped"].append({"task_id": task_id, "reason": "non_terminal_record"})
                    continue
                imported = dict(record)
                imported.update({
                    "read_only": True,
                    "results_root": str(root / "results"),
                    "history_version": spec.get("version"),
                    "history_attempt": spec.get("attempt"),
                })
                tasks[task_id] = imported
                report["imported"].append(task_id)
    return report


def history_path_allowed(task: Dict[str, Any], path) -> bool:
    """A read-only task may only serve files inside its own attempt root."""
    if not task.get("read_only"):
        return True
    root = Path(task.get("results_root") or "")
    candidate = Path(str(path))
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False
PROCESS_STARTED_AT = datetime.now(timezone.utc).isoformat()

# 非终态且需要 worker 的状态。启动对账与关闭标记都以此为范围。
INFLIGHT_STATUSES = ("pending", "processing", "running", "redocking")

logger = logging.getLogger(__name__)


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def mark_task_owner(task_id: str) -> None:
    """Record which process instance owns a task's worker."""
    t = tasks.get(task_id)
    if t is None:
        return
    t["runtime_owner"] = {
        "instance_id": PROCESS_INSTANCE_ID,
        "pid": os.getpid(),
        "claimed_at": datetime.now(timezone.utc).isoformat(),
    }


def reconcile_orphaned_tasks(reason: str = "orphaned_by_service_restart",
                             *, force: bool = False) -> list:
    """Fail tasks that claim to be in flight but have no live worker.

    A freshly started backend owns no workers.  Any task left non-terminal is
    therefore an orphan from a previous process; leaving it ``processing``
    forever hides the real outcome and corrupts run accounting.  The work
    directory and every produced artifact are preserved so the case can be
    re-submitted with full provenance -- nothing is deleted and no result is
    invented.

    A task is left untouched when its recorded owner pid is still alive and
    belongs to another instance (a second backend must not fail a peer's
    work); ``force`` overrides this for shutdown-time bookkeeping.
    """
    now = datetime.now(timezone.utc).isoformat()
    touched = []
    with tasks_lock:
        for task_id, t in tasks.items():
            if not isinstance(t, dict):
                continue
            status = t.get("status")
            if status not in INFLIGHT_STATUSES:
                continue
            owner = t.get("runtime_owner") or {}
            owner_pid = owner.get("pid")
            owner_instance = owner.get("instance_id")
            if not force and owner_instance != PROCESS_INSTANCE_ID \
                    and _pid_alive(owner_pid):
                continue
            t["status"] = "failed"
            t["success"] = False
            if not t.get("completed_at"):
                t["completed_at"] = now
            t["error_message"] = (
                f"{reason}: 上一个后端进程在任务运行中退出（原状态={status}），"
                "本进程不存在该任务的 worker；工作目录与已产出产物保留，可重新提交。"
            )
            t["interruption"] = {
                "reason": reason,
                "previous_status": status,
                "detected_at": now,
                "detected_by_instance": PROCESS_INSTANCE_ID,
                "process_started_at": PROCESS_STARTED_AT,
                "previous_owner": owner or None,
                "workdir_preserved": True,
            }
            touched.append(task_id)
    if touched:
        save_tasks_db()
        logger.warning("任务对账：%d 个无 worker 的在途任务标记为 failed（%s）",
                       len(touched), reason)
    return touched


def mark_inflight_interrupted(reason: str = "interrupted_by_service_shutdown") -> list:
    """Bookkeeping at graceful shutdown: in-flight tasks cannot finish."""
    return reconcile_orphaned_tasks(reason, force=True)


def save_tasks_db() -> None:
    """保存任务数据库到 JSON 文件"""
    with tasks_lock:
        try:
            data: Dict[str, Any] = {}
            for task_id, t in tasks.items():
                # Read-only history belongs to its own attempt database; writing
                # it into this attempt would duplicate records and could overwrite
                # a newer record with an older snapshot.
                if t.get("read_only"):
                    continue
                task_data = {
                    "task_id": t.get("task_id"),
                    "task_name": t.get("task_name"),
                    "status": t.get("status"),
                    "success": t.get("success"),
                    "created_at": t.get("created_at"),
                    "completed_at": t.get("completed_at"),
                    "error_message": t.get("error_message"),
                    "type": t.get("type", "docking"),  # 任务类型：docking 或 screening
                    "config": t.get("config"),
                }

                if t.get("type") == "screening":
                    task_data.update({
                        "receptor_path": t.get("receptor_path"),
                        "library_source": t.get("library_source"),
                        "library_path": t.get("library_path"),
                        "library_id": t.get("library_id"),
                        "screening_progress": t.get("screening_progress", {}),
                        "results_file": t.get("results_file"),
                    })
                elif t.get("type") == "mutation_validation":
                    task_data.update({
                        "parent_task_id": t.get("parent_task_id"),
                        "mutations": t.get("mutations"),
                        "prepared_receptor_path": t.get("prepared_receptor_path"),
                        "mutant_receptor_path": t.get("mutant_receptor_path"),
                        "mutation_manifest": t.get("mutation_manifest"),
                        "result": t.get("result"),
                        "bundle_path": t.get("bundle_path"),
                        "started_at": t.get("started_at"),
                        "worker_pid": t.get("worker_pid"),
                        "worker_instance_id": t.get("worker_instance_id"),
                    })
                else:
                    task_data.update({
                        "receptor_path": t.get("receptor_path"),
                        "prepared_receptor_path": t.get("prepared_receptor_path"),
                        "tier": t.get("tier") or (t.get("config") or {}).get("tier"),
                        "tier_name": t.get("tier_name"),
                        "enable_protenix": t.get("enable_protenix"),
                        "consensus_channel": t.get("consensus_channel"),
                        "cross_engine_consensus": t.get("cross_engine_consensus"),
                        "cross_validation_result": t.get("cross_validation_result"),
                        "tiered_engine_status": t.get("tiered_engine_status"),
                        "agro_trust_gate": t.get("agro_trust_gate"),
                        "structure_complex_profile": t.get("structure_complex_profile"),
                        "crystal_relaxation": t.get("crystal_relaxation"),
                        "openmm_ifd": t.get("openmm_ifd"),
                        "p4_analysis": t.get("p4_analysis"),
                        "research_bundle": t.get("research_bundle"),
                        "research_bundle_available": t.get("research_bundle_available"),
                        "atomic_interactions_primary": t.get("atomic_interactions_primary"),
                        # run identity (r44): a persisted record without these
                        # cannot prove which build/namespace actually ran after
                        # a restart, so they survive persistence like config
                        "submission_fingerprint": t.get("submission_fingerprint"),
                        "run_namespace": t.get("run_namespace"),
                        "confirmation": t.get("confirmation"),
                        "build_id": t.get("build_id"),
                        "results_root": t.get("results_root"),
                        "ligand_input": t.get("ligand_input"),
                        "ligand_is_smiles": t.get("ligand_is_smiles", False),
                        "best_affinity": t.get("best_affinity"),
                        "reliability_score": t.get("reliability_score"),
                        "reliability_level": t.get("reliability_level"),
                        "issues": t.get("issues"),
                        "propka_analysis": t.get("propka_analysis"),
                        "knowledge_validation": t.get("knowledge_validation"),
                        "adaptive_box_info": t.get("adaptive_box_info"),
                        "boundary_check": t.get("boundary_check"),
                        # 后台分析字段（必须持久化，否则重启后丢失）
                        "similar_compounds_analysis": t.get("similar_compounds_analysis"),
                        "mode_analysis": t.get("mode_analysis"),
                        "qc_analysis": t.get("qc_analysis"),
                        "design_analysis": t.get("design_analysis"),
                        "druggability": t.get("druggability"),
                        "entropy_correction": t.get("entropy_correction"),
                        "metal_analysis": t.get("metal_analysis"),
                        "ligand_smiles": t.get("ligand_smiles"),
                        # === 高价值科学元数据（曾因白名单缺失而重启丢失）===
                        # 多口袋对比对接
                        "multi_pockets": t.get("multi_pockets"),
                        "multi_pocket_summary": t.get("multi_pocket_summary"),
                        "native_two_call": t.get("native_two_call"),
                        # AI 交叉验证 + MD 稳定性验证
                        "cross_validation_result": t.get("cross_validation_result"),
                        "md_stability_validation": t.get("md_stability_validation"),
                        # 受体优化与膜感知
                        "receptor_optimization": t.get("receptor_optimization"),
                        "membrane_info": t.get("membrane_info"),
                        "membrane_binding_zone": t.get("membrane_binding_zone"),
                        "membrane_pka_corrections": t.get("membrane_pka_corrections"),
                        # 模式自适应调整记录
                        "standard_mode_adjustments": t.get("standard_mode_adjustments"),
                        "precise_mode_adjustments": t.get("precise_mode_adjustments"),
                        # 参考配体 RMSD 叠合
                        "reference_rmsd_result": t.get("reference_rmsd_result"),
                        # TOP1/实验解释必须在服务重启后保持同一对象和同一门控。
                        "mode_protocol": t.get("mode_protocol"),
                        "receptor_preparation_manifest": t.get("receptor_preparation_manifest"),
                        "evidence_readiness": t.get("evidence_readiness"),
                        "mutagenesis_plan": t.get("mutagenesis_plan"),
                        "final_pose_identity": t.get("final_pose_identity"),
                        "research_decision": t.get("research_decision"),
                        # site-clue provenance survives restarts
                        "site_clue": t.get("site_clue"),
                        # worker ownership + typed interruption record
                        # must survive a restart, otherwise an orphaned task
                        # cannot be distinguished from a live one.
                        "runtime_owner": t.get("runtime_owner"),
                        "interruption": t.get("interruption"),
                        # r96: mid-run recovery record for native_two_call tasks
                        # (which pockets survived the restart, p2 interrupted/failed
                        # state and the resubmit hint) must survive reloads.
                        "native_two_call_recovery": t.get("native_two_call_recovery"),
                    })

                data[task_id] = task_data
            
            # 清理数据
            data = clean_dict(data)
            
            # Write-then-replace prevents a process interruption from leaving a
            # truncated JSON database that would hide completed docking or
            # mutation-validation provenance after restart.
            tmp_file = TASKS_DB_FILE.with_suffix(".tmp")
            with tmp_file.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            tmp_file.replace(TASKS_DB_FILE)
            logger.info("对接任务元数据已保存到 %s（%d 条）", TASKS_DB_FILE, len(data))
        except Exception as e:
            logger.error("保存任务数据库失败: %s", e, exc_info=True)
            tmp_file = TASKS_DB_FILE.with_suffix(".tmp")
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except OSError:
                    pass

def load_tasks_db() -> None:
    """从 JSON 文件加载任务数据库"""
    global tasks
    if not TASKS_DB_FILE.exists():
        return
    
    try:
        with TASKS_DB_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
            tasks.clear()
            tasks.update(data)
        logger.info("已加载对接任务数据库（%d 条）", len(tasks))
    except Exception as e:
        logger.error("加载任务数据库失败: %s", e, exc_info=True)

def save_md_tasks_db() -> None:
    """保存MD任务数据库到 JSON 文件"""
    with md_tasks_lock:
        try:
            data: Dict[str, Any] = {}
            for task_id, t in md_tasks.items():
                task_data = {
                    "task_id": t.get("task_id"),
                    "task_name": t.get("task_name"),
                    "status": t.get("status"),
                    "created_at": t.get("created_at"),
                    "completed_at": t.get("completed_at"),
                    "success": t.get("success"),
                    "error_message": t.get("error_message"),
                    "receptor_path": t.get("receptor_path"),
                    "simulation_time_ns": t.get("simulation_time_ns"),
                    "result": t.get("result"),
                    "trajectory_path": t.get("trajectory_path"),
                    "energy_path": t.get("energy_path"),
                    "log_path": t.get("log_path"),
                    "final_structure_path": t.get("final_structure_path"),
                }
                data[task_id] = clean_dict(task_data)
            
            # 与对接任务数据库使用相同的 write+fsync+atomic replace 协议。
            # 先删除目标再 move 会制造一个无数据库窗口，进程中断时可丢失
            # 全部历史 MD 证据。
            tmp_file = MD_TASKS_DB_FILE.with_suffix(".tmp")
            try:
                with tmp_file.open("w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                tmp_file.replace(MD_TASKS_DB_FILE)
                logger.info("MD任务元数据已保存到 %s（%d 条）", MD_TASKS_DB_FILE, len(data))
            except Exception as write_err:
                logger.error(f"写入MD任务数据库文件失败: {write_err}")
                if tmp_file.exists():
                    try:
                        tmp_file.unlink()
                    except:
                        pass
        except Exception as e:
            logger.error("保存MD任务数据库失败: %s", e, exc_info=True)

def load_md_tasks_db() -> None:
    """从 JSON 文件加载MD任务数据库"""
    global md_tasks
    if not MD_TASKS_DB_FILE.exists():
        logger.info("MD任务数据库文件不存在，首次启动或尚无MD任务记录。")
        return
    
    try:
        with MD_TASKS_DB_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
            md_tasks.clear()
            md_tasks.update(data)
        logger.info("已加载MD任务数据库（%d 条）", len(md_tasks))
    except Exception as e:
        logger.error("加载MD任务数据库失败: %s", e, exc_info=True)
