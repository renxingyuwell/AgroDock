"""
CrossValidator（交叉验证器）
将物理引擎（Vina/Vinardo）和 AI 引擎（DiffDock）的对接结果进行交叉对比，
计算受体坐标系 RMSD 并生成构象一致性描述。

当两种不同采样范式（经验势能搜索 vs 扩散生成模型）在共同受体坐标系中
给出相近 pose 时，可提高构象假说的优先级；这种一致性仍不是实验概率，
也不能单独证明天然结合模式。
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# 尝试导入 RMSD 计算工具
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    logger.warning("NumPy 不可用，交叉验证 RMSD 计算将不可用。")

# ==================== 数据结构 ====================

@dataclass
class CrossValidationPose:
    """交叉验证后的构象"""
    vina_affinity: float           # 旧字段名：Vina/Vinardo 协议内排序分
    vina_pose_index: int           # 对应 Vina 构象编号
    diffdock_confidence: Optional[float] = None  # DiffDock 置信度
    diffdock_rank: Optional[int] = None  # DiffDock 排名
    cross_rmsd: Optional[float] = None   # 两种方法构象的 RMSD (Å)
    consensus_level: str = "unknown"     # 一致性级别: high/medium/low/no_match
    combined_score: float = 0.0          # 旧 API 兼容字段；固定 0，不作决策
    vina_sdf: Optional[str] = None       # Vina 构象 SDF
    diffdock_sdf: Optional[str] = None   # DiffDock 构象 SDF
    wet_lab_confidence: str = "未知"     # 旧字段名；内容仅描述构象一致性/实验边界


@dataclass
class CrossValidationResult:
    """完整的交叉验证结果"""
    success: bool
    method: str = "Vina/Vinardo + DiffDock"
    poses: List[CrossValidationPose] = field(default_factory=list)
    ai_rescued_poses: List[Tuple[int, float, str]] = field(default_factory=list)  # [(rank, confidence, sdf_content), ...]
    summary: str = ""
    vina_runtime: float = 0.0
    diffdock_runtime: float = 0.0
    best_consensus_rmsd: Optional[float] = None
    overall_consensus: str = "unknown"  # overall: high/medium/low/no_overlap/not_validated/inconclusive_low_confidence
    wet_lab_recommendation: str = ""
    error_message: Optional[str] = None
    diffdock_confidence_threshold: Optional[float] = None
    diffdock_confidence_filtered: int = 0  # 因置信度过低被排除出比较的构象数

    @property
    def best_pose(self) -> Optional[CrossValidationPose]:
        if not self.poses:
            return None
        rank = {"high": 0, "medium": 1, "low": 2, "no_match": 3, "not_validated": 4}
        return min(
            self.poses,
            key=lambda p: (
                rank.get(p.consensus_level, 5),
                p.cross_rmsd if p.cross_rmsd is not None else float("inf"),
                p.vina_pose_index,
            ),
        )


# ==================== 核心交叉验证器 ====================

class CrossValidator:
    """
    物理引擎 vs AI 引擎交叉验证器。

    核心逻辑：
    1. 接收 Vina 的 Top-N 构象和 DiffDock 的 Top-M 构象
    2. 计算每对 (Vina_i, DiffDock_j) 的 RMSD
    3. 找到 RMSD < 阈值的一致性对
    4. 给出透明的一致性分类和实验边界
    """

    # RMSD 阈值（Å）
    RMSD_HIGH_CONSENSUS = 2.0      # < 2Å = 高一致性
    RMSD_MEDIUM_CONSENSUS = 4.0    # < 4Å = 中等一致性
    RMSD_LOW_CONSENSUS = 6.0       # < 6Å = 低一致性

    def validate(
        self,
        vina_poses_sdf: List[Tuple[int, float, str]],  # [(pose_index, affinity, sdf_content), ...]
        diffdock_poses: List[Tuple[int, float, str]],   # [(rank, confidence, sdf_content), ...]
        top_n_vina: int = 3,
        top_m_diffdock: int = 5,
        min_diffdock_confidence: Optional[float] = -1.0,
    ) -> CrossValidationResult:
        """
        执行交叉验证。

        Args:
            vina_poses_sdf: Vina 构象列表 [(构象编号, 亲和力, SDF内容), ...]
            diffdock_poses: DiffDock 构象列表 [(排名, 置信度, SDF内容), ...]
            top_n_vina: 使用 Vina 前 N 个构象进行比较
            top_m_diffdock: 使用 DiffDock 前 M 个构象进行比较

        Returns:
            CrossValidationResult: 交叉验证结果
        """
        if not vina_poses_sdf:
            return CrossValidationResult(
                success=False,
                error_message="Vina 构象列表为空，无法进行交叉验证。"
            )

        if not diffdock_poses:
            # DiffDock 不可用时，仅保留 Vina 结果，标记为"未交叉验证"
            poses = []
            for idx, affinity, sdf in vina_poses_sdf[:top_n_vina]:
                poses.append(CrossValidationPose(
                    vina_affinity=affinity,
                    vina_pose_index=idx,
                    consensus_level="not_validated",
                    combined_score=self._vina_only_score(affinity),
                    vina_sdf=sdf,
                    wet_lab_confidence="需额外验证（仅物理引擎）",
                ))
            return CrossValidationResult(
                success=False,
                method="Vina/Vinardo only (DiffDock 不可用)",
                poses=poses,
                summary="DiffDock 引擎不可用，仅提供 Vina 物理引擎结果。建议安装 DiffDock 以启用 AI 交叉验证。",
                overall_consensus="not_validated",
                wet_lab_recommendation="建议通过 SPR/ITC 等生物物理方法验证结合位点。",
            )

        # DiffDock 置信度门槛：confidence < 阈值 的构象是模型自身判定为低质量的
        # 采样（对预测受体/高电荷配体尤为常见）。用低置信构象与 Vina 做 RMSD
        # 硬比较会制造误导性 no_overlap——构象差异可能来自模型失效而非真实分歧。
        if min_diffdock_confidence is not None:
            accepted_dd = [
                (rank, conf, sdf) for rank, conf, sdf in diffdock_poses
                if conf is not None and conf >= min_diffdock_confidence
            ]
            filtered = len(diffdock_poses) - len(accepted_dd)
        else:
            accepted_dd = list(diffdock_poses)
            filtered = 0

        if not accepted_dd:
            # 所有 DiffDock 构象均低于置信度门槛：模型对此受体/配体组合
            # 不自信，交叉验证无法给出有意义的构象比较。这不是"方法分歧"，
            # 而是"独立方法不可用"——不能据此否决或支持 Vina 构象。
            return CrossValidationResult(
                success=True,
                method="Vina/Vinardo + DiffDock (low confidence)",
                summary=(
                    f"⚠️ DiffDock 生成的 {len(diffdock_poses)} 个构象置信度全部低于 "
                    f"{min_diffdock_confidence:.1f}（模型对该受体/配体组合不自信，常见于预测受体或高电荷配体）。"
                    "交叉验证结论为 inconclusive：既不支持也不否决 Vina 构象。"
                ),
                overall_consensus="inconclusive_low_confidence",
                wet_lab_recommendation=(
                    "独立 AI 引擎对此受体/配体组合置信度不足，构象交叉验证无效。"
                    "不应据此否定物理引擎构象；结论仍仅作假说，需生物物理实验直接验证结合位点。"
                ),
                diffdock_confidence_threshold=min_diffdock_confidence,
                diffdock_confidence_filtered=filtered,
            )

        # 截取用于比较的构象
        vina_top = vina_poses_sdf[:top_n_vina]
        dd_top = accepted_dd[:top_m_diffdock]

        # 计算所有 RMSD 对
        rmsd_matrix = self._compute_rmsd_matrix(vina_top, dd_top)

        # 执行匹配
        validated_poses, ai_rescued_poses = self._match_and_score(vina_top, dd_top, rmsd_matrix)

        # 计算总体一致性
        best_rmsd = None
        if validated_poses:
            rmsds = [p.cross_rmsd for p in validated_poses if p.cross_rmsd is not None]
            if rmsds:
                best_rmsd = min(rmsds)

        overall = self._classify_overall_consensus(validated_poses)
        wet_lab_rec = self._generate_wet_lab_recommendation(overall, best_rmsd, validated_poses)
        summary = self._generate_summary(overall, best_rmsd, len(vina_top), len(dd_top))

        return CrossValidationResult(
            success=True,
            poses=validated_poses,
            ai_rescued_poses=ai_rescued_poses,
            summary=summary,
            best_consensus_rmsd=best_rmsd,
            overall_consensus=overall,
            wet_lab_recommendation=wet_lab_rec,
            diffdock_confidence_threshold=min_diffdock_confidence,
            diffdock_confidence_filtered=filtered,
        )

    def _compute_rmsd_matrix(
        self,
        vina_poses: List[Tuple[int, float, str]],
        dd_poses: List[Tuple[int, float, str]],
    ) -> List[List[Optional[float]]]:
        """计算 Vina × DiffDock 的 RMSD 矩阵"""
        matrix = []
        for v_idx, v_aff, v_sdf in vina_poses:
            row = []
            for d_rank, d_conf, d_sdf in dd_poses:
                rmsd = self._compute_rmsd(v_sdf, d_sdf)
                row.append(rmsd)
            matrix.append(row)
        return matrix

    def _compute_rmsd(self, sdf1: str, sdf2: str) -> Optional[float]:
        """
        计算两个 SDF 构象的 RMSD。
        优先使用 RDKit，回退到 spyrmsd。
        """
        try:
            from app.modules.analysis.pose_metrics import receptor_frame_rmsd_sdf
            metric = receptor_frame_rmsd_sdf(
                sdf1,
                sdf2,
                allow_mcs=False,  # 共识必须比较完整的同一配体化学图
                require_same_identity=True,
            )
            if metric is not None:
                return metric.rmsd
        except Exception as e:
            logger.debug(f"receptor-frame RMSD 计算失败: {e}")

        # Do not fall back to an atom-order-dependent metric: failure to establish
        # a full-graph mapping is missing evidence, not permission to compare a
        # potentially different atom ordering.
        logger.warning("无法建立完整配体图映射，交叉验证 RMSD 不可用。")
        return None

    def _optimal_assignment(
        self,
        n_vina: int,
        n_dd: int,
        rmsd_matrix: List[List[Optional[float]]],
    ) -> dict:
        """
        计算 Vina 构象与 DiffDock 构象之间的最优一对一双射匹配。
        优先使用 scipy 匈牙利算法；不可用时降级为带互斥的贪心算法。

        普适原则：同一个 DiffDock 构象不应重复分配给多个 Vina 构象，
        否则会虚报高一致性（多个 Vina 构象都匹配到同一个 DiffDock 构象）。
        """
        INF = 999.0
        assignment: dict = {}

        if n_vina == 0 or n_dd == 0:
            return assignment

        # 优先路径：scipy 匈牙利算法（O(n^3) 全局最优双射分配）
        if NUMPY_AVAILABLE:
            try:
                from scipy.optimize import linear_sum_assignment
                cost = np.full((n_vina, n_dd), INF)
                for i in range(n_vina):
                    for j in range(n_dd):
                        v = rmsd_matrix[i][j]
                        if v is not None:
                            cost[i, j] = v
                row_ind, col_ind = linear_sum_assignment(cost)
                for r, c in zip(row_ind, col_ind):
                    if cost[r, c] < INF:
                        assignment[r] = c
                logger.debug("[CrossVal] 使用 scipy 匈牙利算法完成最优匹配")
                return assignment
            except ImportError:
                logger.debug("[CrossVal] scipy 不可用，降级为互斥贪心匹配")
            except Exception as e:
                logger.debug(f"[CrossVal] 匈牙利算法异常，降级贪心: {e}")

        # 降级路径：带互斥集合的贪心（确保每个 DiffDock 构象只被分配一次）
        used_dd: set = set()
        for i in range(n_vina):
            best_j = None
            best_r = None
            for j, rmsd_val in enumerate(rmsd_matrix[i]):
                if j not in used_dd and rmsd_val is not None:
                    if best_r is None or rmsd_val < best_r:
                        best_r = rmsd_val
                        best_j = j
            if best_j is not None:
                assignment[i] = best_j
                used_dd.add(best_j)

        return assignment

    def _match_and_score(
        self,
        vina_poses: List[Tuple[int, float, str]],
        dd_poses: List[Tuple[int, float, str]],
        rmsd_matrix: List[List[Optional[float]]],
    ) -> Tuple[List[CrossValidationPose], List[Tuple[int, float, str]]]:
        """一对一匹配 Vina 与 DiffDock 构象；不混合异质量纲分数。"""
        results = []
        ai_rescued_poses = []

        # 使用最优双射分配：每个 DiffDock 构象只分配给一个 Vina 构象
        assignment = self._optimal_assignment(len(vina_poses), len(dd_poses), rmsd_matrix)

        for i, (v_idx, v_aff, v_sdf) in enumerate(vina_poses):
            best_dd_j = assignment.get(i)
            best_rmsd = rmsd_matrix[i][best_dd_j] if best_dd_j is not None else None

            # 分类一致性级别
            consensus = "no_match"
            if best_rmsd is not None:
                if best_rmsd < self.RMSD_HIGH_CONSENSUS:
                    consensus = "high"
                elif best_rmsd < self.RMSD_MEDIUM_CONSENSUS:
                    consensus = "medium"
                elif best_rmsd < self.RMSD_LOW_CONSENSUS:
                    consensus = "low"
                    # low consensus 往往意味着口袋位置不一致或朝向完全相反，
                    # 此时不视为“已被有效匹配”，允许 DiffDock 构象被 Rescue。

            # 获取 DiffDock 信息
            dd_conf = None
            dd_rank = None
            dd_sdf = None
            if best_dd_j is not None:
                dd_rank, dd_conf, dd_sdf = dd_poses[best_dd_j]

            # 兼容字段仅描述一致性与实验边界，不是正确 pose 概率。
            wet_lab = self._wet_lab_confidence(consensus, best_rmsd, v_aff)

            results.append(CrossValidationPose(
                vina_affinity=v_aff,
                vina_pose_index=v_idx,
                diffdock_confidence=dd_conf,
                diffdock_rank=dd_rank,
                cross_rmsd=round(best_rmsd, 2) if best_rmsd is not None else None,
                consensus_level=consensus,
                # Legacy API field retained as a neutral sentinel.  Mixing Vina
                # score, DiffDock model output and RMSD into a 0-100 number is
                # not calibrated and must not drive pose selection.
                combined_score=0.0,
                vina_sdf=v_sdf,
                diffdock_sdf=dd_sdf,
                wet_lab_confidence=wet_lab,
            ))

        # Do not inject or "rescue" unmatched DiffDock poses using an arbitrary
        # confidence threshold.  They remain available in the raw DiffDock result
        # for expert inspection but cannot enter the selected Vina population.
        consensus_rank = {"high": 0, "medium": 1, "low": 2, "no_match": 3}
        results.sort(key=lambda p: (
            consensus_rank.get(p.consensus_level, 4),
            p.cross_rmsd if p.cross_rmsd is not None else float("inf"),
            p.vina_pose_index,
        ))
        return results, ai_rescued_poses

    def _calculate_combined_score(
        self,
        vina_affinity: float,
        diffdock_confidence: Optional[float],
        cross_rmsd: Optional[float],
        consensus: str,
    ) -> float:
        """Deprecated compatibility hook; no calibrated combined score exists."""
        del vina_affinity, diffdock_confidence, cross_rmsd, consensus
        return 0.0

    def _vina_only_score(self, affinity: float) -> float:
        """Deprecated compatibility hook; a single engine is not cross-validation."""
        del affinity
        return 0.0

    def _wet_lab_confidence(self, consensus: str, rmsd: Optional[float], affinity: float) -> str:
        """生成构象一致性与湿实验边界说明（旧 API 字段名）。"""
        if consensus == "high":
            return f"高构象一致性 — 两种采样范式一致 (RMSD={rmsd:.1f}Å)；仍需独立结合实验"
        elif consensus == "medium":
            return f"中等构象一致性 — 两方法部分一致 (RMSD={rmsd:.1f}Å)，先完成物理筛查再选择突变候选"
        elif consensus == "low":
            return f"低构象一致性 — 两方法差异较大 (RMSD={rmsd:.1f}Å)，不应直接设计突变"
        elif consensus == "not_validated":
            return "未交叉验证 — 仅物理引擎结果，建议额外实验验证"
        else:
            return "无法评估 — 两方法未找到匹配构象，建议重新评估结合位点"

    def _classify_overall_consensus(self, poses: List[CrossValidationPose]) -> str:
        """判断整体一致性级别"""
        if not poses:
            return "unknown"
        levels = [p.consensus_level for p in poses]
        if "high" in levels:
            return "high"
        elif "medium" in levels:
            return "medium"
        elif "low" in levels:
            return "low"
        return "no_overlap"

    def _generate_summary(self, overall: str, best_rmsd: Optional[float],
                          n_vina: int, n_dd: int) -> str:
        """生成验证摘要"""
        rmsd_str = f"{best_rmsd:.1f}Å" if best_rmsd is not None else "N/A"
        summaries = {
            "high": f"✅ 经验势搜索与扩散模型在受体坐标系中高度一致（最佳 RMSD={rmsd_str}），该构象假说优先级较高。"
                     f"已比对 {n_vina} 个 Vina 构象 × {n_dd} 个 DiffDock 构象。",
            "medium": f"⚠️ 物理引擎与 AI 引擎部分一致（最佳 RMSD={rmsd_str}），"
                      f"结合区域基本吻合，但精确构象存在差异。",
            "low": f"🔶 物理引擎与 AI 引擎构象差异较大（最佳 RMSD={rmsd_str}），"
                   f"可能存在多个竞争性结合模式。",
            "no_overlap": f"🔴 两种方法预测的结合模式不一致，建议重新评估结合位点选择。",
        }
        return summaries.get(overall, f"交叉验证完成：{n_vina} × {n_dd} 构象对比。")

    def _generate_wet_lab_recommendation(self, overall: str, best_rmsd: Optional[float],
                                         poses: List[CrossValidationPose]) -> str:
        """生成湿实验指导建议"""
        if overall == "high":
            return ("两种采样范式给出一致构象假说。先用 SPR/BLI/MST/ITC 确认直接结合；只有最终 pose 的"
                    "微状态、重复采样、短 MD 和链识别直接接触全部通过，才生成突变候选。")
        elif overall == "medium":
            return ("两种方法仅部分一致。应先确认直接结合并扩大采样；"
                    "当前一致性本身不足以支持丙氨酸扫描。")
        elif overall == "low":
            return ("两种方法存在显著差异，不应据此选择突变位点。"
                    "先复核受体状态、配体微状态、口袋和水/辅因子处理，再扩大采样。")
        else:
            return ("两种方法未形成构象重叠，不应据此选择突变位点。"
                    "先复核输入化学、受体状态与口袋定义。")
