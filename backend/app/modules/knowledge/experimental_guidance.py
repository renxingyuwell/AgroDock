# -*- coding: utf-8 -*-
"""Experiment-planning guidance that does not reinterpret docking scores as Kd.

Vina/Vinardo scores are empirical ranking functions.  They are not standard-state
binding free energies, so applying ``Kd = exp(score / RT)`` produces a precise-
looking but uncalibrated number.  This module intentionally returns a qualitative,
orthogonal validation sequence and leaves Kd/Ki unset until measured.
"""

from typing import Any, Dict


def affinity_to_kd(affinity_kcal: float) -> float:
    """Refuse the historically unsafe docking-score-to-Kd conversion."""
    raise ValueError(
        "Docking scores are not thermodynamic binding free energies and cannot "
        "be converted to Kd/Ki without an experimentally calibrated model."
    )


def generate_experimental_guidance(docking_score: float) -> Dict[str, Any]:
    """Return an assay cascade independent of the numerical docking score."""
    return {
        "predicted_kd": "需实验测定（对接分数不可换算）",
        "affinity_kcal": None,
        "docking_score_kcal_mol": float(docking_score),
        "score_interpretation": (
            "Vina/Vinardo 经验排序分，仅用于本协议内构象排序；"
            "不是标准结合自由能，不能换算 Ki/Kd/pKi。"
        ),
        "concentration_note": (
            "实验浓度范围应由溶解度、非特异结合和预实验信号决定，"
            "不由对接分数推导。"
        ),
        "methods": [
            {
                "method": "SPR / BLI / MST 直接结合预实验",
                "suitability": "High",
                "parameters": {
                    "CONCENTRATION / 浓度": "依溶解度设置 6–8 点对数梯度",
                    "CONTROLS / 对照": "空白、无关蛋白/空载体、已知配体（若有）",
                    "REPLICATES / 重复": "至少 3 个独立实验",
                },
                "notes": "先确认可饱和、可重复的直接结合，再拟合 Kd 或动力学常数。",
            },
            {
                "method": "DSF/TSA 或竞争实验（正交辅助）",
                "suitability": "Medium",
                "parameters": {
                    "CONTROLS / 对照": "DMSO 匹配、无配体、已知配体（若有）",
                    "AGGREGATION / 聚集": "并行检查配体自身荧光/聚集和蛋白浑浊",
                },
                "notes": "阴性 DSF 不能排除结合；阳性结果仍需直接结合方法复核。",
            },
            {
                "method": "ITC 定量热力学",
                "suitability": "Medium",
                "parameters": {
                    "PREREQUISITE / 前提": "在预实验中获得可测 Kd 范围后设计 c 值",
                    "CONTROLS / 对照": "配体注射入缓冲液的稀释热对照",
                },
                "notes": "样品浓度必须基于预实验 Kd 与溶解度，不基于对接分数。",
            },
        ],
    }
