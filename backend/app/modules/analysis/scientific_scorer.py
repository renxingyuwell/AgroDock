# -*- coding: utf-8 -*-
"""
科学对接评分模块 (Scientific Docking Scorer)

提供多维度、归一化的分子对接结果评分，生成综合质量评分。

设计原则：
- 结合亲和力: Vina/Vinardo/GNINA 经典打分
- 相互作用质量: 按类型加权的相互作用评估
- RF-Score: ODDT/PDBbind 训练模型给出的亲和力估计
- GNINA CNN: 深度学习位姿与亲和力评分
- 采样置信度: 多次运行的收敛性
- 几何合理性: clash 检测等
"""

import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ==================== 相互作用权重配置 ====================
# 基于结构生物学和药物化学的经验权重
INTERACTION_WEIGHTS = {
    'hydrogen_bond': 3.0,       # 氢键: 方向性强，特异性高
    'hbond': 3.0,               # 别名
    'num_hbonds': 3.0,          # PLIP 格式
    'salt_bridge': 4.0,         # 盐桥: 能量贡献大
    'num_salt_bridges': 4.0,
    'pi_stacking': 2.0,         # π堆积: 芳香体系常见
    'pi_pi': 2.0,
    'num_pi_pi': 2.0,
    'num_pi_stacking': 2.0,
    'pi_cation': 2.5,           # π-阳离子: 定向性好
    'num_pi_cation': 2.5,
    'hydrophobic': 1.0,         # 疏水: 普遍但非特异
    'num_hydrophobic': 1.0,
    'halogen_bond': 2.5,        # 卤键: 药化优化常用
    'num_halogen_bonds': 2.5,
    'metal_coordination': 3.5,  # 金属配位: 某些靶点关键
    'num_metal_complexes': 3.5,
    'water_bridge': 1.5,        # 水桥: 间接相互作用
    'num_water_bridges': 1.5,
}

# 默认权重配置 (单次对接)
DEFAULT_WEIGHTS = {
    'affinity': 0.25,
    'interaction': 0.20,
    'ml': 0.20,
    'gnina': 0.20,
    'sampling': 0.10,
    'geometry': 0.05,
}

# 三轮对接权重配置 (强调采样置信度)
ENSEMBLE_WEIGHTS = {
    'affinity': 0.25,
    'interaction': 0.25,
    'ml': 0.15,
    'sampling': 0.25,  # 提升采样置信度权重
    'geometry': 0.10,
}

# 共识对接权重配置 (强调引擎一致性)
CONSENSUS_WEIGHTS = {
    'affinity': 0.20,
    'interaction': 0.20,
    'ml': 0.15,
    'gnina': 0.15,
    'consensus': 0.25,  # 共识一致性
    'geometry': 0.05,
}


@dataclass
class ScoreBreakdown:
    """评分详情"""
    affinity_score: float
    interaction_score: float
    ml_score: float
    sampling_score: float
    geometry_score: float
    composite_score: float
    mode_type: str = 'standard'
    gnina_score: float = 0.0
    consensus_score: float = 0.0
    score_level: str = 'C'
    uncertainty: float = 0.0        # 综合分误差带（±X，基于可用证据维度数）
    dimensions_used: int = 0        # 实际参与评分的证据维度数
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'affinity_score': round(self.affinity_score, 1),
            'interaction_score': round(self.interaction_score, 1),
            'ml_score': round(self.ml_score, 1),
            'gnina_score': round(self.gnina_score, 1),
            'sampling_score': round(self.sampling_score, 1),
            'geometry_score': round(self.geometry_score, 1),
            'composite_score': round(self.composite_score, 1),
            'mode_type': self.mode_type,
            'consensus_score': round(self.consensus_score, 1) if self.consensus_score is not None else 0.0,
            'score_level': self.score_level,
            'uncertainty': round(self.uncertainty, 1),
            'dimensions_used': self.dimensions_used,
            'score_semantics': 'heuristic multi-dimension quality index',
            'is_calibrated_probability': False,
        }


def estimate_uncertainty(available_dimensions: int) -> float:
    """
    基于参与评分的证据维度数估计综合分误差带（±X 分，0-100 制）。

    科学性：可用证据越少，综合分的统计不确定性越大。
    - ≥6 维（affinity+interaction+ml+gnina+sampling+geometry）→ ±5
    - 5 维 → ±8
    - 4 维 → ±12
    - ≤3 维 → ±15（证据严重不足）
    """
    if available_dimensions >= 6:
        return 5.0
    if available_dimensions == 5:
        return 8.0
    if available_dimensions == 4:
        return 12.0
    return 15.0


def affinity_score(affinity: float) -> float:
    """
    结合亲和力评分 (0-100)
    
    基于可校准的广义逻辑斯蒂（Sigmoid）映射，替代线性映射。
    线性映射把 -12→100、-4→0 等权处理，但 Vina 打分与真实 ΔG 非线性相关：
    强结合区间（-10~-12）的 1 kcal 差异远比弱结合区间（-5~-6）重要。
    Sigmoid 在分水岭（默认 center=-8 kcal/mol）附近区分度最大，两端饱和。
    
    默认参数下：
    - 优秀: < -10 kcal/mol → ≈80-94
    - 分水岭: -8 → 50
    - 一般: -6 → ≈20
    - 差: > -4 → ≈6
    
    参数可通过 calibration 模块（app.modules.scoring.calibration）回算校准，
    提供已知复合物数据后自动生效。
    """
    if affinity is None:
        return 0.0
    from app.modules.scoring.calibration import affinity_to_score
    return affinity_to_score(affinity)


def interaction_quality_score(
    interactions: Optional[Dict[str, Any]],
    raw_score: Optional[float] = None
) -> float:
    """
    相互作用质量评分 (0-100)
    
    按相互作用类型加权计算，考虑各类型的能量贡献和结合特异性。
    
    归一化改进：用**指数饱和**替代固定除以 30。
    - 旧实现 weighted_sum/30*100：小体系（1-2 个氢键）被压到 10-20 分，
      强相互作用体系（多位点）又被低估，无法区分。
    - 指数饱和 score = 100*(1-exp(-weighted_sum/SAT))：
      加权和越小增长越陡（少量氢键就有可观分），
      加权和越大逐渐饱和（再多互作收益递减），符合物理直觉。
    """
    import math
    if raw_score is not None:
        # 直接提供的原始得分（假设范围 0-30）也改用饱和归一
        return min(100.0, max(0.0, 100.0 * (1.0 - math.exp(-max(0.0, raw_score) / 30.0 * 4.0))))

    if not interactions:
        return 0.0

    # 计算加权得分
    weighted_sum = 0.0
    for key, value in interactions.items():
        if key in INTERACTION_WEIGHTS and isinstance(value, (int, float)):
            weighted_sum += value * INTERACTION_WEIGHTS[key]

    if weighted_sum <= 0:
        return 0.0
    # 饱和阈值：加权和 ≈8 时达到 ~63%（4 个氢键或 2 个盐桥），
    # 之后收益递减；同时用接触规模系数做轻量自适应。
    SAT = 8.0
    score = 100.0 * (1.0 - math.exp(-max(0.0, weighted_sum) / SAT))
    return max(0.0, min(100.0, score))


def ml_score(
    ai_score: Optional[float] = None,
    rf_score: Optional[float] = None
) -> Optional[float]:
    """
    机器学习评分 (0-100)
    
    综合 AI Score 和 RF-SCORE。
    
    Args:
        ai_score: AI 评分 (0-1 或 0-100)
        rf_score: RF-SCORE (pKd, 典型范围 4-10)
        
    Returns:
        归一化评分 0-100，如无数据返回 None (Q5: 用于动态权重计算)
    """
    scores = []
    weights = []
    
    if ai_score is not None:
        # 如果 AI Score 在 0-1 范围，转换为 0-100
        if ai_score <= 1.0:
            ai_normalized = ai_score * 100
        else:
            ai_normalized = min(100.0, ai_score)
        scores.append(ai_normalized)
        weights.append(1.0)
    
    if rf_score is not None:
        # RF-SCORE: pKd 单位，典型范围 4-10
        # 4 → 0分，10 → 100分
        rf_normalized = min(100.0, max(0.0, (rf_score - 4) / 6 * 100))
        scores.append(rf_normalized)
        weights.append(1.0)
    
    if not scores:
        return None  # Q5修正：无数据返回 None 停止参与权重污染
    
    return sum(s * w for s, w in zip(scores, weights)) / sum(weights)


def gnina_cnn_score(
    cnn_pose_score: Optional[float] = None,
    cnn_affinity: Optional[float] = None
) -> Optional[float]:
    """
    GNINA CNN 评分归一化 (0-100)。

    cnn_pose_score 是位姿可信度概率，cnn_affinity 是 pKd 量纲的亲和力估计。
    同时存在时更强调 pose 质量，因为它更直接反映当前构象是否合理。
    """
    scores = []
    weights = []

    if cnn_pose_score is not None and cnn_pose_score > 0:
        pose_score = min(100.0, max(0.0, cnn_pose_score * 100.0))
        scores.append(pose_score)
        weights.append(0.7)

    if cnn_affinity is not None and cnn_affinity > 0:
        affinity_score_norm = min(100.0, max(0.0, (cnn_affinity - 4.0) / 6.0 * 100.0))
        scores.append(affinity_score_norm)
        weights.append(0.3)

    if not scores:
        return None

    return sum(s * w for s, w in zip(scores, weights)) / sum(weights)


def sampling_confidence(
    unique_runs: Optional[int] = None,
    total_runs: Optional[int] = None,
    convergence: Optional[float] = None
) -> float:
    """
    采样置信度 (0-100)
    
    衡量多次独立运行中发现该构象的频率。
    
    Args:
        unique_runs: 找到该构象的独立运行次数
        total_runs: 总运行次数
        convergence: 或直接提供收敛比例 (0-1)
        
    Returns:
        归一化评分 0-100
    """
    if convergence is not None:
        # 如果是 0-1 范围，转换为百分比
        if convergence <= 1.0:
            return convergence * 100
        return min(100.0, convergence)
    
    if unique_runs is not None and total_runs is not None and total_runs > 0:
        return (unique_runs / total_runs) * 100
    
    # 无任何采样重复/收敛证据：返回 30（不确定性惩罚），而非旧实现的中性 50。
    # 科学性："未验证采样收敛"不应被视为中性，而应视为弱证据并降低置信度。
    return 30.0


def geometry_score(
    has_clashes: bool = False,
    near_boundary: bool = False,
    unusual_geometry: bool = False
) -> float:
    """
    几何合理性评分 (0-100)
    
    检测结构的几何合理性问题。
    
    Args:
        has_clashes: 是否有原子 clash (距离 < 2.0 Å)
        near_boundary: 配体是否接近盒子边界
        unusual_geometry: 是否有异常的键长/键角
        
    Returns:
        归一化评分 0-100
    """
    score = 100.0
    
    if has_clashes:
        score -= 30
    if near_boundary:
        score -= 20
    if unusual_geometry:
        score -= 20
    
    return max(0.0, score)


def calculate_composite_score(
    affinity: Optional[float] = None,
    interactions: Optional[Dict[str, Any]] = None,
    interaction_raw_score: Optional[float] = None,
    ai_score: Optional[float] = None,
    rf_score: Optional[float] = None,
    gnina_pose_score: Optional[float] = None,
    gnina_affinity: Optional[float] = None,
    unique_runs: Optional[int] = None,
    total_runs: Optional[int] = None,
    convergence: Optional[float] = None,
    geometry_valid: bool = True,
    weights: Optional[Dict[str, float]] = None,
    mode_type: str = 'standard'
) -> ScoreBreakdown:
    """
    计算综合对接评分
    
    综合多维度指标，生成单一可解读的质量评分。
    
    评分解读:
    - 80-100: 极高置信度，建议优先实验验证
    - 60-80: 较高置信度，值得关注
    - 40-60: 中等置信度，需结合其他证据
    - 0-40: 较低置信度，建议重新对接或检查输入
    
    Args:
        affinity: Vina 亲和力 (kcal/mol)
        interactions: 相互作用字典
        interaction_raw_score: 或直接提供原始相互作用得分
        ai_score: 兼容旧字段的 AI 评分（当前主流程不再使用默认 AIScorer）
        rf_score: RF-SCORE
        gnina_pose_score: GNINA CNN pose score
        gnina_affinity: GNINA CNN affinity (pKd)
        unique_runs: 独立运行次数
        total_runs: 总运行次数
        convergence: 或直接提供收敛比例
        geometry_valid: 几何是否合理
        weights: 自定义权重
        
    Returns:
        ScoreBreakdown 包含各维度评分和综合评分
    """
    w = weights or DEFAULT_WEIGHTS
    
    # 计算各维度评分
    aff_score = affinity_score(affinity)
    int_score = interaction_quality_score(interactions, interaction_raw_score)
    ml_s = ml_score(ai_score, rf_score)
    gnina_s = gnina_cnn_score(gnina_pose_score, gnina_affinity)
    samp_score = sampling_confidence(unique_runs, total_runs, convergence)
    geo_score = geometry_score() if geometry_valid else geometry_score(has_clashes=True)
    
    # Q5修正：加权求和，支持动态权重归一
    total_weight = 0.0
    composite = 0.0
    
    # 亲和力
    composite += aff_score * w.get('affinity', 0.35)
    total_weight += w.get('affinity', 0.35)
    
    # 相互作用
    composite += int_score * w.get('interaction', 0.25)
    total_weight += w.get('interaction', 0.25)
    
    # 机器学习 (动态归一)
    if ml_s is not None:
        composite += ml_s * w.get('ml', 0.20)
        total_weight += w.get('ml', 0.20)
        final_ml_s = ml_s
    else:
        final_ml_s = 0.0

    # GNINA CNN (动态归一)
    if gnina_s is not None:
        composite += gnina_s * w.get('gnina', 0.20)
        total_weight += w.get('gnina', 0.20)
        final_gnina_s = gnina_s
    else:
        final_gnina_s = 0.0
        
    # 采样置信度
    composite += samp_score * w.get('sampling', 0.10)
    total_weight += w.get('sampling', 0.10)
    
    # 几何合理性
    composite += geo_score * w.get('geometry', 0.10)
    total_weight += w.get('geometry', 0.10)
    
    # 反归一化到 0-100
    if total_weight > 0:
        composite = composite / total_weight
    
    
    # 动态分级判定 (P3 重构)
    score_level = compute_score_level(
        composite_score=composite,
        mode_type=mode_type,
        ml_score=final_ml_s
    )
    
    # 统计实际参与评分的证据维度数（用于不确定性估计）
    _dims = 4  # affinity + interaction + sampling + geometry 始终参与
    if ml_s is not None:
        _dims += 1
    if gnina_s is not None:
        _dims += 1
    _uncertainty = estimate_uncertainty(_dims)
    
    return ScoreBreakdown(
        affinity_score=aff_score,
        interaction_score=int_score,
        ml_score=final_ml_s,
        sampling_score=samp_score,
        geometry_score=geo_score,
        composite_score=composite,
        mode_type=mode_type,
        gnina_score=final_gnina_s,
        score_level=score_level,
        uncertainty=_uncertainty,
        dimensions_used=_dims,
    )


def compute_ensemble_rank_scores(poses: List[Any]) -> Dict[int, float]:
    """
    多打分融合（rank-by-rank）。

    对每个构象的 Vina affinity、GNINA CNN pose score、RF-Score 三个独立打分维度
    **各自排序**，取平均排名并归一化为 0-100（越大越好）。

    与 calculate_composite_score（加权融合）互补：
    - 加权融合对打分尺度敏感：若某维度数值范围大（如 affinity -4~-11），会主导加权和。
    - rank-by-rank 只看相对顺序，对尺度/偏移不敏感，多个打分维度地位对等。

    Args:
        poses: 构象列表（对象需有 affinity、interaction_summary['cnn_pose_score']、
              interaction_summary['rf_score_avg']）

    Returns:
        {pose_index: ensemble_rank(0-100)}，越大表示综合排名越靠前
    """
    n = len(poses)
    if n == 0:
        return {}

    def _cnn(p):
        s = getattr(p, 'interaction_summary', None)
        if isinstance(s, dict):
            v = s.get('cnn_pose_score')
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return None

    def _rf(p):
        s = getattr(p, 'interaction_summary', None)
        if isinstance(s, dict):
            v = s.get('rf_score_avg')
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return None

    # 各维度排序：affinity 越小越好；cnn/rf 越大越好。rank 0 = 该维度最好。
    valid_aff = [(i, p.affinity) for i, p in enumerate(poses) if p.affinity is not None]
    valid_aff.sort(key=lambda x: x[1])
    rank_aff = {i: r for r, (i, _) in enumerate(valid_aff)}

    valid_cnn = [(i, _cnn(p)) for i, p in enumerate(poses) if _cnn(p) is not None]
    valid_cnn.sort(key=lambda x: x[1], reverse=True)
    rank_cnn = {i: r for r, (i, _) in enumerate(valid_cnn)}

    valid_rf = [(i, _rf(p)) for i, p in enumerate(poses) if _rf(p) is not None]
    valid_rf.sort(key=lambda x: x[1], reverse=True)
    rank_rf = {i: r for r, (i, _) in enumerate(valid_rf)}

    scores: Dict[int, float] = {}
    denom = max(n - 1, 1)
    # 加权 rank 融合：affinity 是主打分函数（0.5），GNINA CNN 位姿分（0.3），
    # RF-Score 为辅助（0.2）。旧实现三维等权，弱维度可能干扰主维度排序。
    RANK_WEIGHTS = {'affinity': 0.5, 'cnn': 0.3, 'rf': 0.2}
    for i in range(n):
        ranks = []
        weights = []
        if i in rank_aff:
            ranks.append(rank_aff[i])
            weights.append(RANK_WEIGHTS['affinity'])
        if i in rank_cnn:
            ranks.append(rank_cnn[i])
            weights.append(RANK_WEIGHTS['cnn'])
        if i in rank_rf:
            ranks.append(rank_rf[i])
            weights.append(RANK_WEIGHTS['rf'])
        if not ranks:
            scores[i] = 0.0
            continue
        total_w = sum(weights)
        avg_rank = sum(r * w for r, w in zip(ranks, weights)) / total_w
        # avg_rank=0（所有维度都最好）→ 100；avg_rank=n-1（最差）→ 0
        scores[i] = round(max(0.0, 100.0 * (1.0 - avg_rank / denom)), 1)
    return scores


def compute_score_level(
    composite_score: float,
    mode_type: str = 'standard',
    consensus_rmsd: Optional[float] = None,
    ml_score: Optional[float] = None
) -> str:
    """
    计算特定模式下的动态 score_level (S/A/B/C)
    """
    if mode_type == 'consensus':
        # 共识模式: 主推高收敛率。
        # 当共识达成一致且综合得分尚可时，提档为S
        if consensus_rmsd is not None and consensus_rmsd <= 2.0 and composite_score >= 70:
            return 'S'
        elif composite_score >= 75:
            return 'A'
        elif composite_score >= 50:
            return 'B'
        else:
            return 'C'
            
    elif mode_type == 'ai_cross':
        # AI交叉验证模式：具备一票否决权
        if ml_score is not None and ml_score < 40.0:
            return 'C' # 强行降级，防假阳性
        
        if composite_score >= 80 and ml_score is not None and ml_score >= 70:
            return 'S' # 双百优等生
        elif composite_score >= 70:
            return 'A'
        elif composite_score >= 45:
            return 'B'
        else:
            return 'C'
            
    else:
        # Standard: 常规阈值
        if composite_score >= 85:
            return 'S'
        elif composite_score >= 65:
            return 'A'
        elif composite_score >= 45:
            return 'B'
        else:
            return 'C'


def get_score_color(score: float) -> str:
    """
    获取评分对应的颜色 (用于前端)
    
    Args:
        score: 综合评分 (0-100)
        
    Returns:
        颜色代码
    """
    if score >= 80:
        return "#10B981"  # green-500
    elif score >= 60:
        return "#F59E0B"  # amber-500
    elif score >= 40:
        return "#F97316"  # orange-500
    else:
        return "#EF4444"  # red-500


# ==================== 共识对接评分 ====================

def consensus_agreement_score(
    rmsd: Optional[float],
    affinity_diff: Optional[float] = None,
    threshold: float = 2.0
) -> float:
    """
    计算双引擎共识一致性评分 (0-100)
    
    根据两个引擎 Top-1 构象的 RMSD 和亲和力差异来评估一致性。
    
    评分标准:
    - RMSD < 1.0 Å: 100分 (完美共识)
    - RMSD < 2.0 Å: 80-100分 (高共识)
    - RMSD < 3.0 Å: 60-80分 (中等共识)
    - RMSD < 5.0 Å: 40-60分 (低共识)
    - RMSD >= 5.0 Å: <40分 (无共识)
    
    Args:
        rmsd: 两个引擎 Top-1 构象的 RMSD (Å)
        affinity_diff: 两个引擎亲和力差值的绝对值 (可选)
        threshold: 高共识 RMSD 阈值
        
    Returns:
        共识一致性评分 0-100
    """
    if rmsd is None:
        return 50.0  # 无法计算时返回中等分
    
    # RMSD 评分
    if rmsd < 1.0:
        rmsd_score = 100.0
    elif rmsd < 2.0:
        # 线性插值: 1.0 -> 100, 2.0 -> 80
        rmsd_score = 100.0 - (rmsd - 1.0) * 20.0
    elif rmsd < 3.0:
        # 线性插值: 2.0 -> 80, 3.0 -> 60
        rmsd_score = 80.0 - (rmsd - 2.0) * 20.0
    elif rmsd < 5.0:
        # 线性插值: 3.0 -> 60, 5.0 -> 40
        rmsd_score = 60.0 - (rmsd - 3.0) * 10.0
    else:
        # > 5.0 Å: 快速衰减
        rmsd_score = max(0.0, 40.0 - (rmsd - 5.0) * 5.0)
    
    # 亲和力差异修正 (可选)
    if affinity_diff is not None:
        # 亲和力差异 < 0.5 kcal/mol: 无惩罚
        # 亲和力差异 > 2.0 kcal/mol: 最多扣 10 分
        if affinity_diff > 0.5:
            affinity_penalty = min(10.0, (affinity_diff - 0.5) * 5.0)
            rmsd_score = max(0.0, rmsd_score - affinity_penalty)
    
    return rmsd_score


def calculate_consensus_score(
    affinity: Optional[float] = None,
    interactions: Optional[Dict[str, Any]] = None,
    interaction_raw_score: Optional[float] = None,
    ai_score: Optional[float] = None,
    rf_score: Optional[float] = None,
    gnina_pose_score: Optional[float] = None,
    gnina_affinity: Optional[float] = None,
    consensus_rmsd: Optional[float] = None,
    consensus_affinity_diff: Optional[float] = None,
    geometry_valid: bool = True,
    weights: Optional[Dict[str, float]] = None
) -> ScoreBreakdown:
    """
    计算共识对接综合评分
    
    专为双引擎共识对接设计，强调两个引擎结果的一致性。
    
    评分解读:
    - 80-100: 两引擎高度一致，结果极为可靠
    - 60-80: 两引擎基本一致，结果可靠
    - 40-60: 两引擎有分歧，需谨慎解读
    - 0-40: 两引擎严重分歧，建议重新对接
    
    Args:
        affinity: 最终采用的亲和力 (通常取 Vinardo)
        interactions: 相互作用字典
        interaction_raw_score: 或直接提供原始相互作用得分
        ai_score: 兼容旧字段的 AI 评分（当前主流程不再使用默认 AIScorer）
        rf_score: RF-SCORE
        gnina_pose_score: GNINA CNN pose score
        gnina_affinity: GNINA CNN affinity (pKd)
        consensus_rmsd: 两引擎 Top-1 RMSD
        consensus_affinity_diff: 两引擎亲和力差值绝对值
        geometry_valid: 几何是否合理
        weights: 自定义权重
        
    Returns:
        ScoreBreakdown 包含各维度评分和综合评分
    """
    w = weights or CONSENSUS_WEIGHTS
    
    # 计算各维度评分
    aff_score = affinity_score(affinity)
    int_score = interaction_quality_score(interactions, interaction_raw_score)
    ml_s = ml_score(ai_score, rf_score)
    gnina_s = gnina_cnn_score(gnina_pose_score, gnina_affinity)
    cons_score = consensus_agreement_score(consensus_rmsd, consensus_affinity_diff)
    geo_score = geometry_score() if geometry_valid else geometry_score(has_clashes=True)
    
    # Q5修正：加权求和，支持动态权重归一 (共识对接专用权重)
    total_weight = 0.0
    composite = 0.0
    
    # 亲和力
    composite += aff_score * w.get('affinity', 0.25)
    total_weight += w.get('affinity', 0.25)
    
    # 相互作用
    composite += int_score * w.get('interaction', 0.20)
    total_weight += w.get('interaction', 0.20)
    
    # 机器学习 (动态归一)
    if ml_s is not None:
        composite += ml_s * w.get('ml', 0.15)
        total_weight += w.get('ml', 0.15)
        final_ml_s = ml_s
    else:
        final_ml_s = 0.0

    # GNINA CNN
    if gnina_s is not None:
        composite += gnina_s * w.get('gnina', 0.15)
        total_weight += w.get('gnina', 0.15)
        final_gnina_s = gnina_s
    else:
        final_gnina_s = 0.0
        
    # 共识一致性
    composite += cons_score * w.get('consensus', 0.25)
    total_weight += w.get('consensus', 0.25)
    
    # 几何合理性
    composite += geo_score * w.get('geometry', 0.15)
    total_weight += w.get('geometry', 0.15)
    
    # 反归一化到 0-100
    if total_weight > 0:
        composite = composite / total_weight
    
    # 独立结算分级
    score_level = compute_score_level(
        composite_score=composite,
        mode_type='consensus',
        consensus_rmsd=consensus_rmsd,
        ml_score=final_ml_s
    )
    
    # 共识路径证据维度：affinity + interaction + consensus + geometry 始终参与
    _dims = 4
    if ml_s is not None:
        _dims += 1
    if gnina_s is not None:
        _dims += 1
    _uncertainty = estimate_uncertainty(_dims)
    
    return ScoreBreakdown(
        affinity_score=aff_score,
        interaction_score=int_score,
        ml_score=final_ml_s,
        sampling_score=0.0,  # Keep sampling_score decoupled from consensus_score
        geometry_score=geo_score,
        composite_score=composite,
        mode_type='consensus',
        gnina_score=final_gnina_s,
        consensus_score=cons_score,
        score_level=score_level,
        uncertainty=_uncertainty,
        dimensions_used=_dims,
    )


# ==================== P1.2 盒子边界验证 ====================

def check_boundary_proximity(
    pose_coords: List[tuple],
    box_center: tuple,
    box_size: tuple,
    threshold: float = 2.0
) -> Dict[str, Any]:
    """
    P1.2: 检查配体原子是否距离盒子边界过近
    
    当原子距离盒子边界 < threshold Å 时，可能表明：
    - 配体没有足够的采样空间
    - 对接结果被截断
    - 需要扩大盒子重新对接
    
    Args:
        pose_coords: 配体原子坐标列表 [(x, y, z), ...]
        box_center: 盒子中心 (cx, cy, cz)
        box_size: 盒子尺寸 (sx, sy, sz)
        threshold: 警告阈值 (Å)
        
    Returns:
        包含警告信息的字典:
        - near_boundary: bool
        - warnings: list of warning messages
        - min_distance: 最小边界距离
    """
    if not pose_coords or not box_center or not box_size:
        return {'near_boundary': False, 'warnings': [], 'min_distance': None}
    
    cx, cy, cz = box_center
    sx, sy, sz = box_size
    
    # 计算盒子边界
    x_min, x_max = cx - sx / 2, cx + sx / 2
    y_min, y_max = cy - sy / 2, cy + sy / 2
    z_min, z_max = cz - sz / 2, cz + sz / 2
    
    warnings = []
    min_distance = float('inf')
    atoms_near_boundary = 0
    
    for i, coord in enumerate(pose_coords):
        x, y, z = coord[0], coord[1], coord[2]
        
        # 计算到各边界的距离
        distances = [
            x - x_min,  # 到 X 下界
            x_max - x,  # 到 X 上界
            y - y_min,  # 到 Y 下界
            y_max - y,  # 到 Y 上界
            z - z_min,  # 到 Z 下界
            z_max - z,  # 到 Z 上界
        ]
        
        min_dist_for_atom = min(distances)
        if min_dist_for_atom < min_distance:
            min_distance = min_dist_for_atom
        
        if min_dist_for_atom < threshold:
            atoms_near_boundary += 1
    
    near_boundary = atoms_near_boundary > 0
    
    if near_boundary:
        if min_distance < 1.0:
            warnings.append(f"⚠️ 严重警告: {atoms_near_boundary} 个原子距离盒子边界仅 {min_distance:.1f} Å，强烈建议扩大盒子重新对接")
        else:
            warnings.append(f"⚠️ 警告: {atoms_near_boundary} 个原子距离盒子边界 < {threshold} Å (最小: {min_distance:.1f} Å)")
    
    return {
        'near_boundary': near_boundary,
        'warnings': warnings,
        'min_distance': min_distance if min_distance != float('inf') else None,
        'atoms_near_boundary': atoms_near_boundary
    }


def extract_pose_coords_from_pdbqt(pdbqt_content: str) -> List[tuple]:
    """
    从 PDBQT 内容中提取原子坐标
    
    Args:
        pdbqt_content: PDBQT 格式字符串
        
    Returns:
        原子坐标列表 [(x, y, z), ...]
    """
    coords = []
    if not pdbqt_content:
        return coords
    
    for line in pdbqt_content.split('\n'):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            try:
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                coords.append((x, y, z))
            except (ValueError, IndexError):
                continue
    
    return coords


# ==================== P1.3 Replicate 统计 ====================

def calculate_replicate_statistics(
    affinities: List[float]
) -> Dict[str, Any]:
    """
    P1.3: 计算多次重复对接的统计信息
    
    提供均值、标准差和 95% 置信区间，帮助用户判断结果的可靠性。
    
    Args:
        affinities: 多次运行的亲和力值列表
        
    Returns:
        统计信息字典:
        - mean: 均值
        - std: 标准差
        - ci_95_lower: 95% CI 下界
        - ci_95_upper: 95% CI 上界
        - n: 样本数
        - formatted: 格式化字符串 (如 "-8.5 ± 0.3 kcal/mol")
    """
    import math
    
    if not affinities:
        return {
            'mean': None,
            'std': None,
            'ci_95_lower': None,
            'ci_95_upper': None,
            'n': 0,
            'formatted': 'N/A'
        }
    
    n = len(affinities)
    mean = sum(affinities) / n
    
    if n == 1:
        return {
            'mean': mean,
            'std': 0.0,
            'ci_95_lower': mean,
            'ci_95_upper': mean,
            'n': n,
            'formatted': f"{mean:.2f} kcal/mol"
        }
    
    # 计算标准差
    variance = sum((x - mean) ** 2 for x in affinities) / (n - 1)
    std = math.sqrt(variance)
    
    # 95% CI (使用 t 分布近似，对于小样本)
    # t 值近似 (n-1 自由度): 2.0 for n~20, 2.26 for n=10, 2.78 for n=5, 4.3 for n=3
    t_values = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}
    t_value = t_values.get(n, 2.0)  # 默认使用 2.0
    
    margin = t_value * std / math.sqrt(n)
    ci_lower = mean - margin
    ci_upper = mean + margin
    
    return {
        'mean': round(mean, 2),
        'std': round(std, 2),
        'ci_95_lower': round(ci_lower, 2),
        'ci_95_upper': round(ci_upper, 2),
        'n': n,
        'formatted': f"{mean:.2f} ± {std:.2f} kcal/mol (95% CI: {ci_lower:.2f} ~ {ci_upper:.2f})"
    }
