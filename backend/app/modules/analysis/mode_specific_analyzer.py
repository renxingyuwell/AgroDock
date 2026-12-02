"""Scientifically conservative, mode-specific docking summaries.

This module describes what each protocol actually sampled.  It deliberately
does not convert docking or machine-learning scores into affinity/Kd, does not
treat correlated scoring functions as experimental validation, and does not
create mutation recommendations.  Mutation eligibility is owned by
``mutagenesis_planner`` after the evidence gates have been evaluated.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModeAnalysisResult:
    mode_type: str
    mode_label: str
    analysis_depth: str
    sections: List[Dict[str, Any]] = field(default_factory=list)
    dual_engine_consistency: Optional[Dict[str, Any]] = None
    convergence_analysis: Optional[Dict[str, Any]] = None
    ai_comparison: Optional[Dict[str, Any]] = None
    site_recommendation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {
            "mode_type": self.mode_type,
            "mode_label": self.mode_label,
            "analysis_depth": self.analysis_depth,
            "sections": self.sections,
        }
        for name in (
            "dual_engine_consistency",
            "convergence_analysis",
            "ai_comparison",
            "site_recommendation",
        ):
            payload = getattr(self, name)
            if payload is not None:
                value[name] = payload
        return value


class ModeSpecificAnalyzer:
    """Build a mode-aware evidence summary without making affinity claims."""

    def analyze(
        self,
        poses: List[Any],
        config: Dict[str, Any],
        cross_validation: Optional[Dict[str, Any]] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        explicit_mode = str(config.get("docking_mode") or "").lower()
        has_crossval = bool(cross_validation and cross_validation.get("success"))
        if explicit_mode == "crossval" or has_crossval:
            return self._analyze_crossval(poses, config, cross_validation or {})
        if explicit_mode in {"precise", "research"} or config.get("consensus_mode", False):
            return self._analyze_precise(poses, config)
        return self._analyze_standard(poses, config, extra_context)

    def _analyze_standard(
        self,
        poses: List[Any],
        config: Dict[str, Any],
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del extra_context
        result = ModeAnalysisResult("standard", "标准对接", "exploratory")
        scores = self._scores(poses)
        items = [
            {
                "label": "用途边界",
                "value": "探索性构象生成与协议内优先级排序；不能单独用于亲和力或突变结论",
                "type": "text",
            },
            {
                "label": "采样设置",
                "value": (
                    f"单评分协议 · exhaustiveness={config.get('exhaustiveness', 'N/A')} · "
                    f"{config.get('num_replicates', 1)} 次重复"
                ),
                "type": "text",
            },
            {"label": "候选构象数", "value": str(len(poses)), "type": "metric"},
        ]
        if scores:
            items.extend(
                [
                    {
                        "label": "最佳协议内排序分",
                        "value": f"{min(scores):.2f} kcal/mol",
                        "type": "metric",
                    },
                    {
                        "label": "排序分跨度",
                        "value": f"{max(scores) - min(scores):.2f} kcal/mol",
                        "type": "metric",
                    },
                ]
            )
        result.sections.append(
            {
                "title": "探索性结果",
                "icon": "🧭",
                "items": items,
                "note": (
                    "对接分数是该搜索/打分协议内的排序量，不是实验结合自由能，不能换算 Kd/Ki。"
                    "Top-1 是优先验证的构象假设，不是已证明的天然最佳构象。"
                ),
            }
        )
        self._append_interaction_observation(result, poses)
        return result.to_dict()

    def _analyze_precise(self, poses: List[Any], config: Dict[str, Any]) -> Dict[str, Any]:
        result = ModeAnalysisResult("precise", "精确对接", "replicated_hypothesis")
        consensus = self._extract_consensus(poses)
        if consensus:
            consistency = self._consensus_summary(consensus)
            result.dual_engine_consistency = consistency
            result.sections.append(
                {
                    "title": "评分函数间构象一致性",
                    "icon": "🔁",
                    "items": [
                        {
                            "label": "Top 构象受体坐标系 RMSD",
                            "value": self._fmt_angstrom(consistency.get("rmsd")),
                            "type": "metric",
                        },
                        {
                            "label": "一致性分类",
                            "value": consistency.get("level_label", "证据缺失"),
                            "type": "badge",
                            "badge_color": consistency.get("level_color", "gray"),
                        },
                    ],
                    "note": (
                        "Vina 与 Vinardo 共享搜索框架且打分项相关；构象重现可支持采样稳健性，"
                        "但不构成独立实验验证。不同引擎的原始分数不直接相减或平均。"
                    ),
                }
            )

        convergence = self._convergence_summary(poses)
        result.convergence_analysis = convergence
        result.sections.append(
            {
                "title": "重复采样与状态覆盖",
                "icon": "📊",
                "items": [
                    {
                        "label": "重复运行覆盖",
                        "value": f"{convergence['replicate_count']} 个独立重复",
                        "type": "metric",
                    },
                    {
                        "label": "配体微状态覆盖",
                        "value": f"{convergence['microstate_count']} 个状态",
                        "type": "metric",
                    },
                    {
                        "label": "同引擎/同电荷分数组内离散度",
                        "value": convergence["score_dispersion_label"],
                        "type": "text",
                    },
                ],
                "note": (
                    "重复和微状态覆盖用于发现不稳定或状态依赖的结果。该模式可产生更稳健的"
                    "构象假设，但在缺少独立范式支持和构象特异稳定性证据时不得生成突变方案。"
                ),
            }
        )
        self._append_interaction_observation(result, poses)
        return result.to_dict()

    def _analyze_crossval(
        self,
        poses: List[Any],
        config: Dict[str, Any],
        cross_validation: Dict[str, Any],
    ) -> Dict[str, Any]:
        result = ModeAnalysisResult("crossval", "AI 交叉验证", "gated_mutation_candidate")
        cv_poses = cross_validation.get("poses") or []
        level_counts = {
            level: sum(1 for pose in cv_poses if pose.get("consensus_level") == level)
            for level in ("high", "medium", "low", "no_match", "not_validated")
        }
        ai_comparison = {
            "overall_consensus": cross_validation.get("overall_consensus", "unknown"),
            "best_rmsd": cross_validation.get("best_consensus_rmsd"),
            "num_high": level_counts["high"],
            "num_medium": level_counts["medium"],
            "num_low": level_counts["low"],
            "num_no_match": level_counts["no_match"] + level_counts["not_validated"],
            "ligand_microstate_matched": cross_validation.get("ligand_microstate_matched", False),
            "selected_pose_coordinates_reused": cross_validation.get(
                "selected_pose_coordinates_reused"
            ),
        }
        result.ai_comparison = ai_comparison
        result.sections.append(
            {
                "title": "独立构象生成支持",
                "icon": "🧬",
                "items": [
                    {
                        "label": "DiffDock 总体支持",
                        "value": str(ai_comparison["overall_consensus"]),
                        "type": "badge",
                    },
                    {
                        "label": "最佳受体坐标系 RMSD",
                        "value": self._fmt_angstrom(ai_comparison["best_rmsd"]),
                        "type": "metric",
                    },
                    {
                        "label": "完全相同配体微状态",
                        "value": "是" if ai_comparison["ligand_microstate_matched"] else "否/未证明",
                        "type": "text",
                    },
                    {
                        "label": "是否复用所选构象坐标",
                        "value": (
                            "否"
                            if ai_comparison["selected_pose_coordinates_reused"] is False
                            else "是/未证明"
                        ),
                        "type": "text",
                    },
                    {
                        "label": "Pose 支持分布",
                        "value": (
                            f"high={level_counts['high']}, medium={level_counts['medium']}, "
                            f"low={level_counts['low']}, unmatched={ai_comparison['num_no_match']}"
                        ),
                        "type": "text",
                    },
                ],
                "note": (
                    "DiffDock 是不同的构象生成范式，可提供交叉模型支持，但仍是计算预测，"
                    "不是实验验证。只有最终 Top-1 本身通过全部证据门控，才能进入突变候选阶段。"
                ),
            }
        )

        readiness = self._extract_evidence_readiness(poses)
        mutation_ready = bool(readiness and readiness.get("mutation_candidate_ready"))
        blockers = list((readiness or {}).get("blockers") or [])
        result.site_recommendation = {
            "eligible": mutation_ready,
            "source": "mutagenesis_plan",
            "items": [],
            "note": (
                "已通过计算证据准入；具体位点必须读取统一 mutagenesis_plan，并经 WT 直接结合与"
                "突变体折叠/表达质控后验证。"
                if mutation_ready
                else "未通过计算证据准入，不生成突变位点。"
            ),
            "blockers": blockers,
        }
        result.sections.append(
            {
                "title": "定点突变准入",
                "icon": "🧪",
                "items": [
                    {
                        "label": "准入状态",
                        "value": "可形成突变候选" if mutation_ready else "阻断",
                        "type": "badge",
                        "badge_color": "emerald" if mutation_ready else "red",
                    },
                    {
                        "label": "阻断项",
                        "value": "；".join(blockers) if blockers else "无已记录阻断项",
                        "type": "text",
                    },
                ],
                "note": result.site_recommendation["note"],
            }
        )
        return result.to_dict()

    def _append_interaction_observation(
        self, result: ModeAnalysisResult, poses: List[Any]
    ) -> None:
        summary = self._summary(poses[0]) if poses else {}
        if not summary:
            return
        interactions = summary.get("plip", {}).get("interactions", {})

        def count(*names: str) -> int:
            for name in names:
                value = summary.get(name)
                if value is None:
                    value = interactions.get(name)
                if isinstance(value, list):
                    return len(value)
                if isinstance(value, (int, float)):
                    return int(value)
            return 0

        result.sections.append(
            {
                "title": "Top-1 几何相互作用观察",
                "icon": "🔎",
                "items": [
                    {
                        "label": "氢键几何",
                        "value": str(count("hydrogen_bonds", "num_hydrogen_bonds")),
                        "type": "metric",
                    },
                    {
                        "label": "疏水接触几何",
                        "value": str(
                            count(
                                "hydrophobic_contacts",
                                "hydrophobic_interactions",
                                "num_hydrophobic_contacts",
                            )
                        ),
                        "type": "metric",
                    },
                ],
                "note": (
                    "这是静态候选构象上的几何分类，不等同于相互作用能或真实占有率。"
                    "用于突变时还必须满足链编号明确且跨重复、微状态和短时稳定性筛查可复现。"
                ),
            }
        )

    @staticmethod
    def _get(obj: Any, name: str, default: Any = None) -> Any:
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

    def _summary(self, pose: Any) -> Dict[str, Any]:
        value = self._get(pose, "interaction_summary", {}) or {}
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                return {}
        return value if isinstance(value, dict) else {}

    def _scores(self, poses: List[Any]) -> List[float]:
        values: List[float] = []
        for pose in poses:
            value = self._get(pose, "affinity")
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                values.append(numeric)
        return values

    def _extract_consensus(self, poses: List[Any]) -> Optional[Dict[str, Any]]:
        for pose in poses:
            value = self._summary(pose).get("consensus")
            if isinstance(value, dict):
                return value
        return None

    def _extract_evidence_readiness(self, poses: List[Any]) -> Optional[Dict[str, Any]]:
        for pose in poses:
            value = self._summary(pose).get("evidence_readiness")
            if isinstance(value, dict):
                return value
        return None

    @staticmethod
    def _consensus_summary(consensus: Dict[str, Any]) -> Dict[str, Any]:
        rmsd = consensus.get("rmsd")
        level = str(consensus.get("level") or "unknown").lower()
        labels = {
            "high": ("构象高度重现", "emerald"),
            "medium": ("构象部分重现", "amber"),
            "low": ("构象不一致", "red"),
            "unknown": ("证据缺失", "gray"),
        }
        label, color = labels.get(level, labels["unknown"])
        return {"rmsd": rmsd, "level": level, "level_label": label, "level_color": color}

    def _convergence_summary(self, poses: List[Any]) -> Dict[str, Any]:
        replicate_ids = {
            self._get(pose, "replicate_id")
            for pose in poses
            if self._get(pose, "replicate_id") is not None
        }
        microstates = {
            (self._get(pose, "tautomer_id"), self._get(pose, "protomer_id"))
            for pose in poses
        }
        microstates.discard((None, None))

        # Only summarize score dispersion within explicit engine/formal-charge
        # groups. Scores from different functions or charge states are not on a
        # common thermodynamic scale.
        groups: Dict[tuple, List[float]] = {}
        for pose in poses:
            summary = self._summary(pose)
            engine = summary.get("engine") or summary.get("scoring_function")
            charge = summary.get("formal_charge")
            score = self._get(pose, "affinity")
            if engine is None or charge is None or score is None:
                continue
            try:
                groups.setdefault((str(engine), int(charge)), []).append(float(score))
            except (TypeError, ValueError):
                continue
        dispersions = [statistics.pstdev(v) for v in groups.values() if len(v) >= 2]
        if dispersions:
            dispersion_label = ", ".join(f"{value:.2f}" for value in dispersions) + " kcal/mol"
        else:
            dispersion_label = "数据不足（不跨引擎或电荷合并）"
        return {
            "replicate_count": len(replicate_ids),
            "microstate_count": len(microstates),
            "score_dispersion": dispersions,
            "score_dispersion_label": dispersion_label,
        }

    @staticmethod
    def _fmt_angstrom(value: Any) -> str:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "N/A"
        return f"{numeric:.2f} Å" if math.isfinite(numeric) else "N/A"
