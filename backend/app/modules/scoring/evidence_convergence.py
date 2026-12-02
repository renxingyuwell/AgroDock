# -*- coding: utf-8 -*-
"""
多证据收敛评分 (Evidence Convergence Scoring)

目标：对同一任务的候选构象做透明的启发式证据一致性排序。

这些输入多数由同一 pose、受体和评分链路派生，彼此相关，不能解释为
独立证据、真实概率或实验置信度。本模块聚合 7 类计算检查：

  1. 口袋内     (pocket)     —— 配体是否在所选活性口袋内（结合位点正确性）
  2. 双引擎共识 (consensus)  —— Vina 与 Vinardo 是否给出一致构象
  3. 精化       (refined)    —— 配体无内部应变、无 clash（物理合理性）
  4. 边界安全   (boundary)   —— 原子不贴盒子边界（打分完整性）
  5. 多打分融合 (ensemble_rank) —— affinity/CNN/RF 相对排序一致性
  6. 主导聚类   (cluster)    —— 该结合模式在能量窗口内被多少 pose 复现
  7. MD 稳定    (md)         —— 构象在动力学模拟下是否稳定（若已运行）

固定七类诊断记录的支持摘要；缺失记录不缩小分母。
此摘要不参与排序或推荐；资格由独立物理验证及决策规则判断。
"""

import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# 共识级别 → 得分
_CONSENSUS_SCORE = {
    "high": 1.0,
    "medium": 0.6,
    "low": 0.3,
    "strict": 1.0,   # 兼容旧字段
    "loose": 0.6,
    "none": 0.2,
    "no_match": 0.0,
    "not_validated": 0.5,
}
# MD 判定 → 得分
_MD_SCORE = {
    "stable": 1.0,
    "marginal": 0.5,
    "unstable": 0.0,
    "drifted": 0.0,
    "success": 1.0,
}


def _threshold_score(value: Optional[float], t80: float, t60: float, t40: float) -> float:
    """通用的分档映射：≥t80→1.0, ≥t60→0.7, ≥t40→0.4, 否则 0.2；None→None"""
    if value is None:
        return None
    if value >= t80:
        return 1.0
    if value >= t60:
        return 0.7
    if value >= t40:
        return 0.4
    return 0.2


def compute_evidence_convergence(
    pose_interaction_summary: Optional[Dict[str, Any]],
    pocket_fit: Optional[Dict[str, Any]] = None,
    dominant_cluster_ratio: Optional[float] = None,
    md_pose: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    计算单个 pose 的多证据收敛评分。

    Args:
        pose_interaction_summary: pose.interaction_summary（dict）
        pocket_fit: 口袋内符合度 {'out_of_pocket': bool, 'dist_to_pocket_center': float}
        dominant_cluster_ratio: 该 pose 所在能量窗口内的 pose 占比 (0-1)
        md_pose: MD 稳定性 per_pose {'verdict': 'stable'|'marginal'|'unstable'}

    Returns:
        {
            "score": float,          # convergence 0-100
            "evidence": {label: 0-1}, # 各证据得分
            "covered": int,          # 参与的证据数
            "recommendation": "推荐"|"较可信"|"存疑"|"不推荐",
        }
    """
    sm = pose_interaction_summary or {}
    evidence: List[Dict[str, Any]] = []

    # 1. 口袋内
    if pocket_fit is not None:
        evidence.append({
            "label": "口袋内",
            "score": 0.0 if pocket_fit.get("out_of_pocket") else 1.0,
            "weight": 1.0,
            "detail": f"距口袋中心 {pocket_fit.get('dist_to_pocket_center', '?')}Å",
        })

    # 2. 相关评分器共识（Vina/Vinardo 共享采样家族，不是独立引擎）
    consensus = sm.get("consensus") or {}
    level = consensus.get("level")
    if level is not None:
        evidence.append({
            "label": "相关评分器共识",
            "score": _CONSENSUS_SCORE.get(str(level).lower(), 0.3),
            "weight": 1.0,
            "detail": f"{level} (RMSD {consensus.get('rmsd', '?')}Å)",
        })

    # 3. 精化（MMFF 应变 + clash）
    refined = sm.get("refined") or {}
    r_score = refined.get("refined_score")
    if r_score is not None:
        evidence.append({
            "label": "精化",
            "score": _threshold_score(float(r_score), 80, 60, 40),
            "weight": 1.0,
            "detail": f"{r_score:.0f} ({refined.get('quality_label', '?')})",
        })

    # 4. 边界安全
    if "boundary_warning" in sm:
        bw = sm.get("boundary_warning")
        evidence.append({
            "label": "边界安全",
            "score": 0.0 if bw else 1.0,
            "weight": 1.0,
            "detail": "有警告" if bw else "安全",
        })

    # 5. 多打分融合 (ensemble_rank)
    er = sm.get("ensemble_rank")
    if er is not None:
        evidence.append({
            "label": "多打分融合",
            "score": _threshold_score(float(er), 80, 60, 40),
            "weight": 1.0,
            "detail": f"{er:.0f}",
        })

    # 6. 主导结构聚类复现率
    if dominant_cluster_ratio is not None:
        evidence.append({
            "label": "主导聚类",
            "score": min(1.0, float(dominant_cluster_ratio) / 0.4),  # 40% 复现 → 满分
            "weight": 0.8,
            "detail": f"{dominant_cluster_ratio * 100:.0f}% pose 复现",
        })

    # 7. MD 稳定性
    if md_pose is not None:
        verdict = (md_pose.get("verdict") or "").lower()
        evidence.append({
            "label": "MD稳定",
            "score": _MD_SCORE.get(verdict, 0.3),
            "weight": 1.0,
            "detail": f"{verdict} (RMSD {md_pose.get('rmsd_avg_late', '?')}Å)",
        })

    # Fixed diagnostic inventory: removing a check never increases this score.
    # A diagnostic is not a recommendation, irrespective of its numeric value.
    total_w = 6.8
    score = round(sum(e["score"] * e["weight"] for e in evidence) / total_w * 100.0, 1)
    active_w = sum(e["weight"] for e in evidence)
    applicable_score = round(sum(e["score"] * e["weight"] for e in evidence) / active_w * 100.0, 1) if active_w > 0 else 0.0
    return {
        "schema_version": "2.0", "score": score,
        "applicable_score": applicable_score,
        "applicable_summary": f"本档位实测 {len(evidence)} 项 · {applicable_score:.0f}/100",
        "score_kind": "fixed_inventory_diagnostic_support",
        "is_calibrated_probability": False, "used_for_selection": False,
        "evidence": {e["label"]: round(e["score"], 2) for e in evidence},
        "details": {e["label"]: e["detail"] for e in evidence},
        "covered": len(evidence), "inventory_size": 7,
        "recommendation": "诊断记录完整" if len(evidence) == 7 else f"本档位实测覆盖 {len(evidence)}/7 项",
    }


def compute_dominant_cluster_ratios(poses: List[Any], energy_window: float = 1.0) -> Dict[int, float]:
    """
    读取 receptor-frame 结构聚类产生的 cluster_fraction。亲和力接近不代表
    结构相近，因此不再用能量窗口冒充结构簇。

    Returns:
        {pose_index_in_list: ratio(0-1)}
    """
    ratios: Dict[int, float] = {}
    for i, pose in enumerate(poses):
        summary = getattr(pose, "interaction_summary", None) or {}
        try:
            ratios[i] = max(0.0, min(1.0, float(summary.get("cluster_fraction") or 0.0)))
        except (TypeError, ValueError):
            ratios[i] = 0.0
    return ratios
