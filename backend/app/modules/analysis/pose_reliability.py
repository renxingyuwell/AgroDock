# -*- coding: utf-8 -*-
"""
对接构象可靠性评估模块

使用多种方法综合评估对接构象的可靠性，替代 GNINA CNN 打分。
评估因素包括：
1. 结合亲和力（affinity）
2. 构象一致性（RMSD 分析）
3. 构象稳定性（与最佳构象的差异）
4. 打分函数一致性（如果使用多个打分函数）
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np
import math

logger = logging.getLogger(__name__)


@dataclass
class PoseReliabilityScore:
    """单个构象的可靠性评分"""
    mode: int
    reliability_score: float  # 综合可靠性评分 (0-1)
    affinity_score: float  # 亲和力得分 (归一化)
    consistency_score: float  # 一致性得分
    stability_score: float  # 稳定性得分
    details: Dict[str, Any]  # 详细评估信息


class PoseReliabilityAssessor:
    """对接构象可靠性评估器"""
    
    @staticmethod
    def assess_poses(
        poses: List[Any],  # List[DockingPose]
        best_affinity: Optional[float] = None,
    ) -> List[PoseReliabilityScore]:
        """
        综合评估多个对接构象的可靠性
        
        Args:
            poses: 对接构象列表（已按亲和力排序）
            best_affinity: 最佳亲和力（如果为 None，则使用 poses[0].affinity）
            
        Returns:
            可靠性评分列表
        """
        if not poses:
            return []
        
        # 获取最佳亲和力
        if best_affinity is None:
            best_affinity = poses[0].affinity if poses else 0.0
        
        # 计算所有亲和力值
        affinities = [p.affinity for p in poses]
        min_affinity = min(affinities)
        max_affinity = max(affinities)
        affinity_range = max_affinity - min_affinity if max_affinity != min_affinity else 1.0
        
        # 计算 RMSD 统计信息（用于一致性评估）
        # gnina 输出不带 rmsd_ub（值为 None）；不过滤 None 会让 np.mean 抛
        # TypeError，使整个可靠性评估退化为默认值（日志里是一行非致命告警，
        # 但真实分数就此丢失）。
        rmsd_ub_values = [p.rmsd_ub for p in poses
                          if getattr(p, 'rmsd_ub', None) is not None]
        avg_rmsd = float(np.mean(rmsd_ub_values)) if rmsd_ub_values else 0.0
        std_rmsd = float(np.std(rmsd_ub_values)) if len(rmsd_ub_values) > 1 else 0.0
        
        reliability_scores = []
        
        for i, pose in enumerate(poses):
            
            # --- 采样质量描述量 (Sampling Quality Descriptor) ---
            # 使用 Logistic 函数将多个对接质量指标压缩到 0~1；数值范围
            # 不能赋予概率语义。
            # 特征值：
            # X1: 能量劣势 (ΔE) = 相对最优构象的能量差 (kcal/mol)
            # X2: 空间偏离度 (RMSD UB) = 相对最优构象的均方根偏差 (Å)
            # X3: 次序参数 (Rank) = 搜索命中的顺位
            
            delta_e = pose.affinity - min_affinity
            rmsd = pose.rmsd_ub if hasattr(pose, 'rmsd_ub') else 0.0
            rank = i
            
            # 检查是否为共识模式数据（存在 engine_origin）
            interact_sum = getattr(pose, 'interaction_summary', {})
            if isinstance(interact_sum, str):
                import json
                try: interact_sum = json.loads(interact_sum)
                except: interact_sum = {}
            interact_sum = interact_sum or {}
            engine_origin = interact_sum.get('engine_origin')
            is_consensus_data = engine_origin is not None
            
            # 统一可靠性逻辑斯蒂（标准/共识模式共用同一套系数，消除模式间口径不一致）。
            # 关键修复：旧实现共识模式用宽松的 rank 衰减（0.9-0.015*rank，rank 30 仍 0.45）
            # 且 consensus_match 直接 +0.25 → 所有共识 pose 几乎都 ≥0.65，区分度极低；
            # 而标准模式用严格的启发式 Sigmoid → 同一体系两种模式可信度天差地别。
            # 现统一为 calibration 模块的多变量逻辑斯蒂（可回算校准）：
            # z = b0 + b1*ΔE + b2*RMSD + b3*Rank + b4*consensus_match
            # 共识匹配作为独立证据项加分（b4=+1.0），其余证据尺度与标准模式完全一致。
            from app.modules.scoring.calibration import reliability_logit,load_calibration
            calibration=load_calibration()
            _consensus_match = is_consensus_data and engine_origin == 'consensus_match'
            reliability_score = reliability_logit(
                delta_e=delta_e,
                rmsd=rmsd,
                rank=rank,
                consensus_match=_consensus_match,
            )

            # 兼容子分数（下游展示用）
            affinity_score = math.exp(-0.5 * delta_e)
            if is_consensus_data:
                consistency_score = 1.0 if _consensus_match else 0.5
                stability_score = 1.0 if _consensus_match else 0.5
            else:
                consistency_score = math.exp(-0.25 * rmsd)
                stability_score = 1.0 / (1.0 + math.exp(- (2.0 - 0.8 * delta_e - 0.2 * rank)))
            
            # 限制分数边界
            reliability_score = max(0.0, min(1.0, reliability_score))
            
            reliability_scores.append(PoseReliabilityScore(
                mode=pose.mode,
                reliability_score=reliability_score,
                affinity_score=affinity_score,
                consistency_score=consistency_score,
                stability_score=stability_score,
                details={
                    "affinity": pose.affinity,
                    "rmsd_ub": pose.rmsd_ub if hasattr(pose, 'rmsd_ub') else None,
                    "rank": i + 1,
                    "affinity_diff_from_best": delta_e,
                    "score_is_calibrated_probability": bool(calibration['reliability_calibrated']),
                    "calibration_model_id": calibration['model_ids']['reliability'],
                    "score_scope": ("calibrated pose-correctness probability under the registered label/domain"
                                    if calibration['reliability_calibrated'] else
                                    "heuristic protocol-internal quality descriptor; not experimental correctness"),
                }
            ))
        
        logger.info(f"完成 {len(reliability_scores)} 个构象的可靠性评估")
        return reliability_scores
    
    @staticmethod
    def get_reliability_label(score: float) -> str:
        """
        根据可靠性评分返回标签
        
        Args:
            score: 可靠性评分 (0-1)
            
        Returns:
            可靠性标签
        """
        if score >= 0.75:
            return "启发式分较高"
        elif score >= 0.5:
            return "启发式分中等"
        else:
            return "启发式分较低"
    
    @staticmethod
    def get_reliability_color(score: float) -> str:
        """
        根据可靠性评分返回颜色类名（用于前端显示）
        
        Args:
            score: 可靠性评分 (0-1)
            
        Returns:
            Tailwind CSS 颜色类名
        """
        if score >= 0.75:
            return "text-green-600"
        elif score >= 0.5:
            return "text-yellow-600"
        else:
            return "text-red-600"


# === AG-04.1: 结构化置信度评估 ===

def evaluate_structured_confidence(
    result,  # DockingResult
    config,  # DockingConfig (dataclass 或 dict)
    qc_report: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    AG-04.1: 将传统单一可靠性评分拆分为可解释的多维度置信度。
    
    四个维度:
      - site_confidence:    口袋定义质量（来源、分数、是否盲对接）
      - pose_confidence:    构象采样质量（聚类比、亲和力稳定性）
      - state_confidence:   配体/受体状态覆盖度
      - scoring_confidence: 打分函数一致性 / 日志质量
    
    每个维度: 0.0-1.0 分值 + low_reasons 列表
    """
    import math as _math
    
    _get = lambda o, k, d=None: getattr(o, k, d) if not isinstance(o, dict) else o.get(k, d)
    
    # ---------- 1. site_confidence ----------
    site_score = 0.7  # 基线
    site_reasons = []
    
    box_source = _get(config, 'box_source', 'manual')
    pocket_predictor = _get(config, 'pocket_predictor', None)
    pocket_score = _get(config, 'pocket_score', None)
    
    center_x = _get(config, 'center_x', 0)
    center_y = _get(config, 'center_y', 0)
    center_z = _get(config, 'center_z', 0)
    
    # 盲对接检查
    if center_x == 0 and center_y == 0 and center_z == 0:
        site_score -= 0.4
        site_reasons.append("Grid Box 中心为 (0,0,0)，可能为盲对接")
    
    # 口袋来源质量
    if box_source in ('p2rank', 'fpocket', 'pocketeer') and pocket_score is not None:
        # 关键修正：P2Rank 的 probability 才是 0-1 置信度；score 是 0-30 加权分。
        # 旧实现用 pocket_score>=0.7 判断（P2Rank score 20+ 永远≥0.7 → 恒判高置信，失真）。
        _prob = _get(config, 'pocket_probability', None)
        if _prob is not None:
            _conf = float(_prob)
        elif box_source == 'p2rank':
            # 兼容旧数据：P2Rank score (0-30) → 粗略映射，>15 视为高置信
            _conf = min(1.0, float(pocket_score) / 15.0)
        elif box_source == 'fpocket':
            # fpocket：score 是 raw 分（0-1 量级），druggability 才是 0-1 可药性
            _conf = min(1.0, float(pocket_score))
        else:
            # 旧 Pocketeer 无置信度语义 → 中性（兼容历史数据）
            _conf = 0.5
        if _conf >= 0.7:
            site_score += 0.15
        elif _conf < 0.3:
            site_score -= 0.1
            site_reasons.append(f"口袋预测置信度较低 ({_conf:.2f})")
    elif box_source == 'manual':
        site_reasons.append("手动定义 Grid Box，未使用口袋预测器验证")
    
    site_score = max(0.0, min(1.0, site_score))
    
    # ---------- 2. pose_confidence ----------
    pose_score = 0.5
    pose_reasons = []
    
    docking_mode = _get(config, 'docking_mode', 'standard')
    is_consensus = docking_mode == 'consensus'
    
    poses = getattr(result, 'poses', []) or []
    if not poses:
        pose_score = 0.0
        pose_reasons.append("未生成任何对接构象")
    else:
        affinities = [p.affinity for p in poses]
        best_aff = min(affinities)
        std_aff = np.std(affinities) if len(affinities) > 1 else 0.0
        
        # 亲和力强度
        if best_aff <= -7.0:
            pose_score += 0.2
        elif best_aff <= -5.5:
            pose_score += 0.1
        else:
            pose_score -= 0.1
            pose_reasons.append(f"最佳亲和力较弱 ({best_aff:.1f} kcal/mol)")
        
        # 稳定性
        if std_aff < 0.5:
            pose_score += 0.1
        elif std_aff > 1.5:
            if is_consensus:
                # 共识模式由于合并了 Vinardo (-7级) 和 Vina (-10级) 两种尺度，标准差必然显著偏大，免除惩罚
                pose_reasons.append(f"构象亲和力异构分布 (σ={std_aff:.2f}, 共识免检)")
            else:
                pose_score -= 0.1
                pose_reasons.append(f"构象间亲和力波动较大 (σ={std_aff:.2f})")
        
        # 聚类比（来自 QC）
        cluster_ratio = (qc_report or {}).get('metrics', {}).get('cluster_ratio')
        if cluster_ratio is not None:
            if cluster_ratio >= 0.5:
                pose_score += 0.15
            elif cluster_ratio < 0.2:
                if not is_consensus:
                    pose_score -= 0.15
                    pose_reasons.append("构象聚类比低，采样可能未收敛")
                else:
                    pose_reasons.append("双引擎探索各自次序的主成分，聚类占比分散属于合理现象")
    
    pose_score = max(0.0, min(1.0, pose_score))
    
    # ---------- 3. state_confidence ----------
    state_score = 0.5
    state_reasons = []
    
    docking_mode = _get(config, 'docking_mode', 'standard')
    enumerate_tautomers = _get(config, 'enumerate_tautomers', False)
    num_replicates = _get(config, 'num_replicates', 1) or 1
    
    if docking_mode == 'standard' and not enumerate_tautomers and num_replicates <= 1:
        state_score = 0.4
        state_reasons.append("单状态对接，未覆盖互变异构体或重复采样")
    elif docking_mode == 'consensus':
        state_score = 0.7
    elif docking_mode == 'ensemble':
        state_score = 0.85
    
    if enumerate_tautomers:
        state_score = min(1.0, state_score + 0.15)
    if num_replicates >= 3:
        state_score = min(1.0, state_score + 0.1)
    
    state_score = max(0.0, min(1.0, state_score))
    
    # ---------- 4. scoring_confidence ----------
    scoring_score = 0.6
    scoring_reasons = []
    
    if is_consensus:
        # 共识模式下：通过双引擎结果互证比例打分
        consensus_count = 0
        for p in poses:
            s_sum = getattr(p, 'interaction_summary', {})
            if isinstance(s_sum, str):
                import json
                try: s_sum = json.loads(s_sum)
                except: s_sum = {}
            s_sum = s_sum or {}
            if s_sum.get('engine_origin') == 'consensus_match':
                consensus_count += 1
        
        match_rate = consensus_count / max(1, len(poses))
        if match_rate >= 0.4:
            scoring_score = 0.95
            scoring_reasons.append(f"双打分体系高度一致 (共识率 {match_rate:.0%})，系统置信极高")
        elif match_rate >= 0.1:
            scoring_score = 0.75
            scoring_reasons.append(f"双打分体系部分收效 (共识率 {match_rate:.0%})")
        else:
            scoring_score = 0.5
            scoring_reasons.append(f"双打分体系无共识，得分独立离散，受系统柔性干扰较大")
    else:
        # 标准模式
        if qc_report:
            metrics = qc_report.get('metrics', {})
            if not metrics.get('has_score_table', True):
                scoring_score -= 0.2
                scoring_reasons.append("Vina 日志中未检测到标准打分表")
            if metrics.get('log_error_count', 0) > 0:
                scoring_score -= 0.2
                scoring_reasons.append(f"日志包含 {metrics['log_error_count']} 条 ERROR")
            if metrics.get('log_warning_count', 0) > 2:
                scoring_score -= 0.1
                scoring_reasons.append("日志包含多条 WARNING")
        
        # 检查打分函数
        scoring_fn = _get(config, 'scoring_function', 'vinardo')
        if scoring_fn == 'vina':
            scoring_score += 0.05  # 经典 Vina 打分
        elif scoring_fn == 'vinardo':
            scoring_score += 0.1  # 优化过的打分函数
    
    scoring_score = max(0.0, min(1.0, scoring_score))
    
    # ---------- AG-05.2: 模式特有置信度校准 ----------
    # 不同模式下各维度的权重不同，反映各模式的科学关注重点
    MODE_WEIGHTS = {
        # 标准模式: 强调口袋质量和构象采样
        'standard':  {'site': 0.30, 'pose': 0.35, 'state': 0.10, 'scoring': 0.25},
        # 共识模式: 强调打分一致性和状态覆盖
        'consensus': {'site': 0.20, 'pose': 0.25, 'state': 0.25, 'scoring': 0.30},
        # 集成模式: 均匀分配
        'ensemble':  {'site': 0.25, 'pose': 0.25, 'state': 0.25, 'scoring': 0.25},
    }
    weights = MODE_WEIGHTS.get(docking_mode, MODE_WEIGHTS['standard'])
    
    aggregate = (
        weights['site'] * site_score +
        weights['pose'] * pose_score +
        weights['state'] * state_score +
        weights['scoring'] * scoring_score
    )
    aggregate = max(0.0, min(1.0, aggregate))
    
    all_reasons = site_reasons + pose_reasons + state_reasons + scoring_reasons
    
    if aggregate >= 0.75:
        level = "high"
    elif aggregate >= 0.45:
        level = "medium"
    else:
        level = "low"
    
    return {
        "aggregate_score": round(aggregate, 3),
        "aggregate_level": level,
        "calibration_mode": docking_mode,  # AG-05.2: 记录校准模式
        "weights_used": weights,           # AG-05.2: 记录使用的权重
        "site_confidence": {"score": round(site_score, 3), "low_reasons": site_reasons},
        "pose_confidence": {"score": round(pose_score, 3), "low_reasons": pose_reasons},
        "state_confidence": {"score": round(state_score, 3), "low_reasons": state_reasons},
        "scoring_confidence": {"score": round(scoring_score, 3), "low_reasons": scoring_reasons},
        "all_low_reasons": all_reasons,
    }

















