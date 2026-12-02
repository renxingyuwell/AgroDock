# -*- coding: utf-8 -*-
"""
结果比较模块

支持多个对接任务的结果比较分析。
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import math
import statistics

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """比较分析结果"""
    task_ids: List[str]
    comparison_summary: Dict[str, Any]
    detailed_comparison: List[Dict[str, Any]]


class ResultComparison:
    """结果比较分析器"""
    
    @staticmethod
    def compare_tasks(
        tasks_data: List[Dict[str, Any]],
    ) -> ComparisonResult:
        """
        比较多个对接任务的结果
        
        Args:
            tasks_data: 任务数据列表，每个元素包含：
                - task_id: 任务ID
                - best_affinity: 最佳结合亲和力
                - num_poses: 构象数量
                - reliability_score: 可靠性评分
                - config: 对接配置
                - created_at: 创建时间
        
        Returns:
            ComparisonResult 对象
        """
        if len(tasks_data) < 2:
            raise ValueError("至少需要2个任务才能进行比较")
        
        task_ids = [t["task_id"] for t in tasks_data]
        
        # 提取关键指标
        affinities = [t.get("best_affinity") for t in tasks_data if t.get("best_affinity") is not None]
        num_poses_list = [t.get("num_poses", 0) for t in tasks_data]
        reliability_scores = [t.get("reliability_score") for t in tasks_data if t.get("reliability_score") is not None]
        
        # 构建比较摘要（基础统计）
        summary = {
            "total_tasks": len(tasks_data),
            "best_affinity": {
                "min": min(affinities) if affinities else None,
                "max": max(affinities) if affinities else None,
                "avg": sum(affinities) / len(affinities) if affinities else None,
            },
            "num_poses": {
                "min": min(num_poses_list) if num_poses_list else 0,
                "max": max(num_poses_list) if num_poses_list else 0,
                "avg": sum(num_poses_list) / len(num_poses_list) if num_poses_list else 0,
            },
            "reliability_score": {
                "min": min(reliability_scores) if reliability_scores else None,
                "max": max(reliability_scores) if reliability_scores else None,
                "avg": sum(reliability_scores) / len(reliability_scores) if reliability_scores else None,
            },
            "best_task": None,  # 最佳任务（亲和力最低的）
            "significance": None,  # 显著性检验结果（后面填充）
            "recommendations": [],  # 经验性优化建议
        }
        
        # 找出最佳任务（以最佳亲和力为准）
        if affinities:
            best_idx = affinities.index(min(affinities))
            summary["best_task"] = {
                "task_id": task_ids[best_idx],
                "best_affinity": affinities[best_idx],
                "reliability_score": reliability_scores[best_idx] if best_idx < len(reliability_scores) else None,
            }
        
        # 构建详细比较
        detailed: List[Dict[str, Any]] = []
        for i, task in enumerate(tasks_data):
            detailed.append({
                "task_id": task["task_id"],
                "best_affinity": task.get("best_affinity"),
                "num_poses": task.get("num_poses", 0),
                "reliability_score": task.get("reliability_score"),
                "reliability_level": task.get("reliability_level"),
                "created_at": task.get("created_at"),
                "config": task.get("config", {}),
                # 额外携带一份 affinity 列表，便于前端做更丰富的图表
                "affinities": task.get("affinities", []),
            })
        
        # 按亲和力排序（能量越低越好）
        detailed.sort(key=lambda x: x["best_affinity"] if x["best_affinity"] is not None else float('inf'))

        # ------------------------------------------------------------------
        # 显著性检验（简化版 Welch t 检验 + 实用阈值）
        # ------------------------------------------------------------------
        # 说明：
        # - 这里不依赖 SciPy，只做近似的 t 值与经验阈值判断，不给出精确 p 值；
        # - 判定“显著更优”的条件：
        # 1）能量平均差 |ΔE| >= 1.0 kcal/mol（化学意义上常用的显著差异阈值）
        # 2）简化 t 值 |t| >= 2.0（对应双侧 p≈0.05 的经验门槛）
        significance_info: Dict[str, Any] = {
            "method": "heuristic_welch_t",
            "description": "基于构象能量分布的简化 Welch t 检验与经验阈值（|ΔE|≥1.0 kcal/mol 且 |t|≥2 视为显著差异）",
            "pairs": [],
        }

        try:
            # 只对具有构象能量列表的任务进行统计
            enriched_tasks = [
                t for t in tasks_data
                if t.get("affinities") and isinstance(t.get("affinities"), list) and len(t["affinities"]) >= 2
            ]

            for i in range(len(enriched_tasks)):
                for j in range(i + 1, len(enriched_tasks)):
                    ta = enriched_tasks[i]
                    tb = enriched_tasks[j]
                    a_vals = [float(x) for x in ta["affinities"]]
                    b_vals = [float(x) for x in tb["affinities"]]

                    # 需要至少 2 个构象才能估计方差
                    if len(a_vals) < 2 or len(b_vals) < 2:
                        continue

                    mean_a = statistics.mean(a_vals)
                    mean_b = statistics.mean(b_vals)
                    var_a = statistics.pvariance(a_vals)
                    var_b = statistics.pvariance(b_vals)
                    n_a = len(a_vals)
                    n_b = len(b_vals)
                    delta = mean_a - mean_b  # a - b，越负说明 a 更好

                    # 避免除零
                    denom = math.sqrt(var_a / n_a + var_b / n_b) if (var_a > 0 or var_b > 0) else 0.0
                    if denom == 0.0:
                        t_value = 0.0
                    else:
                        t_value = delta / denom

                    approx_significant = (abs(delta) >= 1.0) and (abs(t_value) >= 2.0)

                    # 文本结论（偏向直观描述）
                    if approx_significant:
                        if delta < 0:
                            comment = f"任务 {ta['task_id']} 的平均结合能显著优于任务 {tb['task_id']}（ΔE={delta:.2f} kcal/mol，|t|≈{abs(t_value):.1f}）。"
                        else:
                            comment = f"任务 {tb['task_id']} 的平均结合能显著优于任务 {ta['task_id']}（ΔE={-delta:.2f} kcal/mol，|t|≈{abs(t_value):.1f}）。"
                    else:
                        comment = (
                            f"任务 {ta['task_id']} 与 {tb['task_id']} 的能量分布差异在经验阈值内，"
                            f"尚不能认为存在显著优劣（ΔE={delta:.2f} kcal/mol，|t|≈{abs(t_value):.1f}）。"
                        )

                    significance_info["pairs"].append(
                        {
                            "task_a": ta["task_id"],
                            "task_b": tb["task_id"],
                            "mean_affinity_a": mean_a,
                            "mean_affinity_b": mean_b,
                            "delta_mean": delta,
                            "t_value_approx": t_value,
                            "is_significant": approx_significant,
                            "comment": comment,
                        }
                    )

            if significance_info["pairs"]:
                summary["significance"] = significance_info
        except Exception as e:
            logger.warning(f"显著性检验计算失败，将跳过显著性结果: {e}")

        # ------------------------------------------------------------------
        # 经验性优化建议（基于统计结果与配置差异）
        # ------------------------------------------------------------------
        recommendations: List[str] = []

        try:
            best_task_info: Optional[Dict[str, Any]] = None
            if summary.get("best_task"):
                best_id = summary["best_task"]["task_id"]
                best_task_info = next((t for t in detailed if t["task_id"] == best_id), None)

            # 1）如果存在明显更优的任务，建议优先采用其参数配置
            if summary.get("significance") and summary["significance"]["pairs"]:
                # 把“显著更优”的关系抽出来
                sig_pairs = [
                    p for p in summary["significance"]["pairs"]
                    if p.get("is_significant")
                ]
                if sig_pairs:
                    # 统计每个任务被判定为“显著更优”的次数
                    win_count: Dict[str, int] = {}
                    for p in sig_pairs:
                        if p["delta_mean"] < 0:
                            winner = p["task_a"]
                        else:
                            winner = p["task_b"]
                        win_count[winner] = win_count.get(winner, 0) + 1

                    # 找到经验上“最常胜”的任务
                    best_by_significance = max(win_count.items(), key=lambda kv: kv[1])[0]
                    if best_by_significance:
                        recommendations.append(
                            f"在多次两两比较中，任务 {best_by_significance} 的平均结合能在统计上更常显著优于其它任务，"
                            f"建议优先参考该任务的对接参数（如 Grid Box 与 exhaustiveness 设置）作为后续优化的基准配置。"
                        )

            # 2）如果最佳任务的可靠性评分明显更高，提醒优先采纳
            if best_task_info and best_task_info.get("reliability_score") is not None:
                best_rel = best_task_info["reliability_score"]
                rel_all = [
                    t["reliability_score"]
                    for t in detailed
                    if t.get("reliability_score") is not None
                ]
                if rel_all and best_rel is not None and best_rel >= (max(rel_all) - 0.05):
                    recommendations.append(
                        "最佳结合能对应的任务同时具有较高的可靠性评分，"
                        "整体结果更加稳健，优先建议基于该任务的构象与相互作用模式开展后续实验验证与优化设计。"
                    )

            # 3）对 exhaustiveness / Grid Box 的经验指导
            # - 如果最优任务使用了更高 exhaustiveness，提示“提高详尽度可进一步增强稳健性，但代价是计算时间”
            try:
                exha_values: List[float] = []
                for t in detailed:
                    cfg = t.get("config") or {}
                    if isinstance(cfg, dict) and "exhaustiveness" in cfg:
                        try:
                            exha_values.append(float(cfg["exhaustiveness"]))
                        except Exception:
                            continue

                if exha_values:
                    max_exha = max(exha_values)
                    min_exha = min(exha_values)
                    if max_exha - min_exha >= 4:
                        recommendations.append(
                            "不同任务之间的搜索详尽度（exhaustiveness）差异较大。"
                            "通常更高的 exhaustiveness 有助于找到能量更低且更稳定的构象，但会显著增加计算时间，"
                            "建议在关键候选体系上适度提高 exhaustiveness，而在大规模筛选时采用中等水平以平衡效率与准确性。"
                        )
            except Exception:
                pass

            # 4）如果多个任务 Grid Box 相差较大但能量差异不明显，建议收敛到较紧凑 box
            try:
                # 收集平均 box 体积
                volumes: List[float] = []
                for t in detailed:
                    cfg = t.get("config") or {}
                    try:
                        sx = float(cfg.get("size_x", 0.0))
                        sy = float(cfg.get("size_y", 0.0))
                        sz = float(cfg.get("size_z", 0.0))
                        if sx > 0 and sy > 0 and sz > 0:
                            volumes.append(sx * sy * sz)
                    except Exception:
                        continue

                if volumes and len(volumes) >= 2:
                    v_min = min(volumes)
                    v_max = max(volumes)
                    # 体积差异超过 2 倍，同时最佳亲和力差异不大 → 提示 Grid Box 可以收紧
                    if v_max / max(v_min, 1e-6) >= 2.0 and summary["best_affinity"]["max"] is not None and summary["best_affinity"]["min"] is not None:
                        if abs(summary["best_affinity"]["max"] - summary["best_affinity"]["min"]) < 1.0:
                            recommendations.append(
                                "不同任务使用的 Grid Box 体积差异较大，但最佳结合能差异有限，"
                                "说明当前候选口袋已经比较稳定。建议在后续正式对接中优先采用体积更紧凑、"
                                "更贴合真实活性口袋的 Grid Box，以降低假阳性并提高局部采样密度。"
                            )
            except Exception:
                pass

            summary["recommendations"] = recommendations
        except Exception as e:
            logger.warning(f"生成经验性优化建议失败，将返回基础统计结果: {e}")
        
        return ComparisonResult(
            task_ids=task_ids,
            comparison_summary=summary,
            detailed_comparison=detailed,
        )





















