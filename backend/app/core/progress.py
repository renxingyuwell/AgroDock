# -*- coding: utf-8 -*-
"""
任务进度管理模块 (Task Progress Manager)

提供 SSE (Server-Sent Events) 实时进度推送功能。
"""

import asyncio
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Generator, AsyncGenerator
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class TaskProgress:
    """任务进度状态"""
    task_id: str
    stage: str = "queued"  # queued, receptor_prep, ligand_prep, docking, analysis, finalizing, completed, failed
    stage_name: str = "等待中"  # 人类可读的阶段名称
    progress: float = 0.0  # 0-100
    sub_progress: str = ""  # 子进度描述，如 "Replicate 2/5"
    started_at: float = field(default_factory=time.time)  # Unix timestamp
    updated_at: float = field(default_factory=time.time)
    estimated_total_seconds: Optional[float] = None  # 预估总耗时
    message: str = ""  # 额外信息
    error: Optional[str] = None
    total_sub_steps: Optional[int] = None # 总子任务数
    current_sub_step: int = 0             # 当前子任务
    docking_config: Optional[Dict] = None # 对接配置快照
    
    @property
    def elapsed_seconds(self) -> float:
        """已运行时长（秒）"""
        return time.time() - self.started_at
    
    @property
    def remaining_seconds(self) -> Optional[float]:
        """预估剩余时间（秒）"""
        if self.estimated_total_seconds and self.progress > 0:
            elapsed = self.elapsed_seconds
            if self.progress >= 100:
                return 0.0
            # 基于当前进度推算
            rate = elapsed / self.progress
            remaining_progress = 100 - self.progress
            return rate * remaining_progress
        return None
    
    def to_sse_dict(self) -> Dict:
        """转换为 SSE 发送的字典格式"""
        elapsed = self.elapsed_seconds
        remaining = self.remaining_seconds
        
        return {
            "task_id": self.task_id,
            "stage": self.stage,
            "stage_name": self.stage_name,
            "progress": round(self.progress, 1),
            "sub_progress": self.sub_progress,
            "elapsed_seconds": round(elapsed, 1),
            "elapsed_formatted": self._format_time(elapsed),
            "remaining_seconds": round(remaining, 1) if remaining else None,
            "remaining_formatted": self._format_time(remaining) if remaining else "计算中...",
            "message": self.message,
            "error": self.error,
            "total_sub_steps": self.total_sub_steps,
            "current_sub_step": self.current_sub_step,
            "docking_config": self.docking_config,
            "updated_at": datetime.fromtimestamp(self.updated_at).isoformat(),
        }
    
    @staticmethod
    def _format_time(seconds: Optional[float]) -> str:
        """格式化时间为 mm:ss 或 hh:mm:ss"""
        if seconds is None:
            return "--:--"
        seconds = int(seconds)
        if seconds < 3600:
            return f"{seconds // 60:02d}:{seconds % 60:02d}"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            secs = seconds % 60
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# 全局进度存储
_progress_store: Dict[str, TaskProgress] = {}

# 阶段定义（进度百分比映射）
STAGE_PROGRESS = {
    "queued": (0, 0, "等待中"),
    "benchmark_init": (0, 5, "初始化"),
    "benchmark_running": (5, 95, "基准测试中"),
    "prep": (0, 12, "受体与配体准备"),
    "pocket": (12, 24, "P2Rank 口袋定位"),
    "fast_docking": (24, 38, "多盒物理-CNN 对接"),
    "fast_docking_p1": (24, 30, "候选口袋 P1 采样"),
    "fast_docking_p2": (30, 35, "候选口袋 P2 采样"),
    "fast_docking_p3": (35, 38, "条件口袋 P3 补搜"),
    "boltz2_cofold": (38, 62, "Boltz-2 全原子共折叠"),
    "diffdock_sampling": (62, 72, "DiffDock-L 扩散采样"),
    "protenix_cofold": (72, 78, "Protenix 难例共折叠"),
    "consensus_arbitration": (78, 84, "Ch0–Ch7 跨引擎三维共识仲裁"),
    "openmm_ifd": (84, 90, "OpenMM 18 Å 局部诱导契合精修"),
    "native_two_call": (15, 82, "跨模型共折叠与仲裁"),
    "pb_audit": (78, 88, "物理合规与 Agro-CIQ 审计"),
    "enrichment": (88, 95, "互作与突变分析"),
    "packaging": (95, 99, "生成科研包与报告"),
    "cancelled": (0, 0, "已取消"),
    "receptor_prep": (0, 10, "受体准备"),
    "receptor_opt": (10, 20, "受体优化"),
    "ligand_prep": (20, 30, "配体准备"),
    "docking": (30, 80, "对接运行"),
    "interaction": (80, 85, "相互作用分析"),
    "mmgbsa": (85, 90, "能量精化"),
    "energy_decomp": (90, 95, "能量分解"),
    "pharmacophore": (95, 98, "药效团提取"),
    "finalizing": (98, 100, "保存结果"),
    "completed": (100, 100, "已完成"),
    "failed": (0, 0, "失败"),
}


def init_progress(task_id: str) -> TaskProgress:
    """初始化任务进度"""
    progress = TaskProgress(task_id=task_id)
    _progress_store[task_id] = progress
    logger.debug(f"初始化任务进度: {task_id}")
    return progress


def update_progress(
    task_id: str,
    stage: Optional[str] = None,
    sub_progress: Optional[str] = None,
    message: Optional[str] = None,
    progress_within_stage: Optional[float] = None,  # 0-100 within current stage
    error: Optional[str] = None,
    total_sub_steps: Optional[int] = None,
    current_sub_step: Optional[int] = None,
    docking_config: Optional[Dict] = None,
) -> Optional[TaskProgress]:
    """
    更新任务进度
    
    Args:
        task_id: 任务 ID
        stage: 阶段名称 (receptor_prep, ligand_prep, docking, analysis, ...)
        sub_progress: 子进度描述 (如 "Replicate 2/5")
        message: 额外信息
        progress_within_stage: 当前阶段内的进度 (0-100)
        error: 错误信息
    """
    if task_id not in _progress_store:
        _progress_store[task_id] = TaskProgress(task_id=task_id)
    
    p = _progress_store[task_id]
    p.updated_at = time.time()
    
    if stage:
        p.stage = stage
        if stage in STAGE_PROGRESS:
            start, end, name = STAGE_PROGRESS[stage]
            p.stage_name = name
            if progress_within_stage is not None:
                # 计算总进度（封顶 [0,100]，防止回调次数超出估算导致进度越界）
                _within = max(0.0, min(100.0, float(progress_within_stage)))
                p.progress = start + (end - start) * (_within / 100)
                p.progress = max(0.0, min(100.0, p.progress))
            else:
                p.progress = start
    
    if sub_progress is not None:
        p.sub_progress = sub_progress
    
    if message is not None:
        p.message = message
    
    if error is not None:
        p.error = error
        p.stage = "failed"
        p.stage_name = "失败"
    
    if total_sub_steps is not None:
        p.total_sub_steps = total_sub_steps
    if current_sub_step is not None:
        p.current_sub_step = current_sub_step
    if docking_config is not None:
        p.docking_config = docking_config
    
    logger.debug(f"进度更新: {task_id} -> {p.stage} {p.progress:.1f}%")
    return p


def get_progress(task_id: str) -> Optional[TaskProgress]:
    """获取任务进度"""
    return _progress_store.get(task_id)


def clear_progress(task_id: str):
    """清除任务进度（任务完成或删除后调用）"""
    if task_id in _progress_store:
        del _progress_store[task_id]


async def progress_event_generator(task_id: str, poll_interval: float = 0.5) -> AsyncGenerator[str, None]:
    """
    SSE 事件生成器
    
    持续产生进度更新事件，直到任务完成或失败。
    
    Yields:
        SSE 格式的事件字符串
    """
    import json
    
    last_data = None
    consecutive_same = 0
    # 5 分钟无任何进度变化才断开（GNINA 单轮长任务可能在同一子阶段停留 1~3 分钟）
    max_consecutive = 600
    
    while True:
        progress = get_progress(task_id)
        
        if progress is None:
            # 任务不存在，发送完成事件
            yield f"event: not_found\ndata: {json.dumps({'task_id': task_id, 'error': 'Task not found'})}\n\n"
            break
        
        data = progress.to_sse_dict()
        
        # 检查数据是否变化
        data_str = json.dumps(data, ensure_ascii=False)
        if data_str == last_data:
            consecutive_same += 1
            if consecutive_same >= max_consecutive:
                yield f"event: timeout\ndata: {json.dumps({'task_id': task_id, 'message': 'No updates for 60s'})}\n\n"
                break
        else:
            consecutive_same = 0
            last_data = data_str
        
        # 发送进度事件
        yield f"event: progress\ndata: {data_str}\n\n"
        
        # 检查是否完成
        if progress.stage in ("completed", "failed"):
            yield f"event: complete\ndata: {data_str}\n\n"
            break
        
        await asyncio.sleep(poll_interval)
