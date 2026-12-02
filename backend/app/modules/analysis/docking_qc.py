# -*- coding: utf-8 -*-
"""对接结果质量分析 (QC) 模块

在现有 DockingResult 基础上给出“可靠性评分”和问题提示，
用于在前端提示本次对接结果大致是否可信，以及可能存在的问题。

设计目标：
- 不依赖额外大型库，只基于已有的对接结果和简单的几何信息。
- 即使未使用 pocketeer 也能正常工作。
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from app.services.docking_service import DockingResult, DockingPose
except ImportError:
    from docking_service import DockingResult, DockingPose

import logging

logger = logging.getLogger(__name__)


def _load_pdbqt_coords(pdbqt_path: str) -> List[Tuple[float, float, float]]:
    """从 PDBQT 文件中提取原子坐标 (x, y, z)。"""
    coords: List[Tuple[float, float, float]] = []
    path = Path(pdbqt_path)
    if not path.is_file():
        logger.warning("PDBQT 文件不存在，无法进行几何分析: %s", pdbqt_path)
        return coords

    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("ATOM") or line.startswith("HETATM"):
                    try:
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                        coords.append((x, y, z))
                    except ValueError:
                        continue
    except Exception as e:  # pragma: no cover - IO fallback
        logger.error("读取 PDBQT 失败: %s, 错误: %s", pdbqt_path, e)

    return coords


def _load_ca_coords(pdb_path: str) -> List[Tuple[float, float, float]]:
    """从 PDB 文件中读取所有 CA 原子坐标。"""
    coords: List[Tuple[float, float, float]] = []
    path = Path(pdb_path)
    if not path.is_file():
        return coords

    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("ATOM") and " CA " in line:
                    try:
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                        coords.append((x, y, z))
                    except ValueError:
                        continue
    except Exception as e:  # pragma: no cover
        logger.error("读取 PDB 失败: %s, 错误: %s", pdb_path, e)

    return coords


def _analyze_log_basic(log_content: str) -> Dict[str, Any]:
    """对 Vina 日志做一个轻量级分析，用于 QC 打分和问题提示。

    不尝试完整解析，只基于关键字做启发式判断：
    - has_score_table: 是否包含打分表头/分隔线
    - warning_count:   WARNING 关键字出现次数
    - error_count:     ERROR/FATAL/error 等出现次数
    - warnings/errors: 具体的错误日志行文本
    """
    info: Dict[str, Any] = {
        "has_score_table": False,
        "warning_count": 0,
        "error_count": 0,
        "warnings": [],
        "errors": []
    }

    if not log_content:
        return info

    lower_log = log_content.lower()

    # 打分表：同时出现 mode 和 affinity 基本可以认为表存在
    if "mode" in lower_log and "affinity" in lower_log:
        info["has_score_table"] = True

    # WARNING/FATAL/ERROR 统计（大小写不敏感）
    warning_keywords = ["warning", "warn"]
    error_keywords = ["error", "fatal"]

    for line in log_content.split('\n'):
        line_str = line.strip()
        lower_line = line_str.lower()
        if not lower_line: 
            continue
            
        matched_warning = any(kw in lower_line for kw in warning_keywords)
        matched_error = any(kw in lower_line for kw in error_keywords)
        
        # 排除自己的日志前缀等干扰
        if "=== stdout ===" in lower_line or "=== stderr ===" in lower_line:
            continue
            
        if matched_error:
            if line_str not in info["errors"]:
                info["errors"].append(line_str)
                info["error_count"] += 1
        elif matched_warning:
            if line_str not in info["warnings"]:
                info["warnings"].append(line_str)
                info["warning_count"] += 1

    return info


def analyze_docking(
    result: DockingResult,
    receptor_pdb_path: str,
    grid_center: Tuple[float, float, float],
    grid_size: Tuple[float, float, float],
    ligand_pdbqt_path: Optional[str] = None,
) -> Dict[str, Any]:
    """对一次对接结果进行质量评估并返回结构化信息。

    返回示例::

        {
            "issues": ["...", "..."],
            "metrics": { ... }
        }
    """

    issues: List[str] = []
    metrics: Dict[str, Any] = {}

    # 0. 基本任务状态检查
    if not result.success:
        # 任务整体失败，直接给出最低可靠性
        msg = result.error_message or "AutoDock Vina 执行失败或未成功完成"
        issues.append(msg)
        metrics["num_poses"] = len(result.poses or [])
        return {
            "issues": issues,
            "metrics": metrics,
        }

    # 1. 没有构象 → 直接判为 0 分
    if not result.poses:
        issues.append("未生成任何对接构象")
        metrics["num_poses"] = 0
        return {
            "issues": issues,
            "metrics": metrics,
        }

    poses: List[DockingPose] = result.poses
    metrics["num_poses"] = len(poses)

    # 2. 亲和力统计
    affinities = [p.affinity for p in poses]
    best_aff = min(affinities)
    metrics["best_affinity"] = best_aff
    metrics["mean_affinity"] = statistics.mean(affinities)
    metrics["std_affinity"] = (
        statistics.pstdev(affinities) if len(affinities) > 1 else 0.0
    )

    # 3. 构象聚类（基于 rmsd_lb < 2.0 且亲和力接近）
    main_cluster: List[DockingPose] = []
    for p in poses:
        if abs(p.affinity - best_aff) <= 1.0 and p.rmsd_lb <= 2.0:
            main_cluster.append(p)
    cluster_ratio = len(main_cluster) / len(poses)
    metrics["cluster_ratio"] = cluster_ratio

    # 4. Grid Box 与配体位置关系（如果有 PDBQT 文件）
    center_x, center_y, center_z = grid_center
    size_x, size_y, size_z = grid_size
    half_min = min(size_x, size_y, size_z) / 2.0

    ligand_center_dist: Optional[float] = None
    if ligand_pdbqt_path:
        lig_coords = _load_pdbqt_coords(ligand_pdbqt_path)
        if lig_coords:
            lx = sum(c[0] for c in lig_coords) / len(lig_coords)
            ly = sum(c[1] for c in lig_coords) / len(lig_coords)
            lz = sum(c[2] for c in lig_coords) / len(lig_coords)
            ligand_center_dist = math.sqrt(
                (lx - center_x) ** 2 + (ly - center_y) ** 2 + (lz - center_z) ** 2
            )
            metrics["ligand_center_distance_to_grid_center"] = ligand_center_dist

            if ligand_center_dist > half_min * 0.9:
                issues.append(
                    "配体重心接近或超出 Grid Box 边界，Grid Box 可能未准确覆盖活性腔"
                )

    # 5. Grid Box 中心与蛋白 CA 原子的距离（粗略检查 box 是否贴近蛋白）
    ca_coords = _load_ca_coords(receptor_pdb_path)
    if ca_coords:
        d_min = float("inf")
        for x, y, z in ca_coords:
            d = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2)
            if d < d_min:
                d_min = d
        metrics["grid_center_min_distance_to_CA"] = d_min
        if d_min > half_min + 5.0:
            issues.append("Grid Box 中心距离蛋白主体较远，可能没有正确覆盖蛋白表面")

    # 6. 日志基础分析（WARNING/ERROR、是否有打分表）
    log_info = _analyze_log_basic(getattr(result, "log_content", "") or "")
    log_warnings: List[str] = log_info.get("warnings") or []
    log_errors: List[str] = log_info.get("errors") or []

    metrics.update(
        {
            "has_score_table": bool(log_info.get("has_score_table")),
            "log_warning_count": int(log_info.get("warning_count") or 0),
            "log_error_count": int(log_info.get("error_count") or 0),
            "log_warnings": log_warnings,
            "log_errors": log_errors,
        }
    )

    # 将具体的 WARNING/ERROR 行写入 issues（截断过长文本）
    for w in log_warnings[:5]:
        msg = w[:200] if len(w) > 200 else w
        issues.append(f"[Vina WARNING] {msg}")
    for e in log_errors[:3]:
        msg = e[:200] if len(e) > 200 else e
        issues.append(f"[Vina ERROR] {msg}")

    if not issues:
        issues.append("未检测到明显异常，结果整体看起来合理")

    return {
        "issues": issues,
        "metrics": metrics,
    }


























