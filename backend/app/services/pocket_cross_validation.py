# -*- coding: utf-8 -*-
"""
P2Rank 深度证据 + 多方法交叉验证 (Deep Evidence & Cross-Validation)

方案 A：保留 fpocket（经典几何权威参考），同时把 P2Rank 的**残基级证据**
（residues.csv：每个残基的结合位点概率 + 口袋归属）纳入判定，并对
P2Rank 口袋与 fpocket 口袋做**空间交叉验证**，形成"更科学、更可信"的口袋结论。

1. residue_evidence（P2Rank 残基级证据）
   - 从 {name}_residues.csv 提取每个口袋的支持残基（probability、名称、编号）
   - 附加到 P2Rank 口袋 dict：pocket['residue_evidence']

2. cross_validation（双方法空间交叉验证）
   - 对每个 P2Rank 口袋，找最近的 fpocket 口袋（中心距离）
   - 中心距离 < 阈值 → 'dual_confirmed'（双方法确认，高可信）
   - 否则 → 'p2rank_only'（仅 P2Rank，中等可信，标注"建议复核"）
   - 反向标注 fpocket 口袋 → 'dual_confirmed' / 'fpocket_only'
"""

import logging
import math
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _parse_residues_csv(residues_csv: Path) -> List[Dict[str, Any]]:
    """解析 P2Rank residues.csv → 残基记录列表。"""
    records: List[Dict[str, Any]] = []
    try:
        with open(residues_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
                try:
                    records.append({
                        "chain": clean.get("chain", "A"),
                        "residue_label": int(clean.get("residue_label", 0) or 0),
                        "residue_name": clean.get("residue_name", "?"),
                        "score": float(clean.get("score", 0) or 0),
                        "probability": float(clean.get("probability", 0) or 0),
                        "pocket": int(clean.get("pocket", 0) or 0),
                    })
                except (ValueError, TypeError):
                    continue
    except Exception as e:
        logger.warning(f"解析 P2Rank residues.csv 失败: {e}")
    return records


def enrich_p2rank_pockets(
    p2rank_pockets: List[Dict[str, Any]],
    residues_csv_path: Optional[Path],
    min_probability: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    把 P2Rank 残基级证据附加到每个口袋。

    P2Rank 的 residues.csv 里 pocket 字段 = 该残基被分配到的口袋编号
    （与 predictions.csv 的 rank 对应）。对每个口袋收集支持残基。

    Returns:
        附加 pocket['residue_evidence'] 后的口袋列表
    """
    if not residues_csv_path or not Path(residues_csv_path).exists():
        return p2rank_pockets

    records = _parse_residues_csv(Path(residues_csv_path))
    if not records:
        return p2rank_pockets

    # 按口袋编号分组（pocket>0 才算支持残基）
    by_pocket: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        pk = rec["pocket"]
        if pk > 0:
            by_pocket.setdefault(pk, []).append(rec)

    for pocket in p2rank_pockets:
        pk_id = pocket.get("pocket_id")
        res_list = by_pocket.get(pk_id, [])
        # 只保留概率 >= 阈值的残基（更严格）
        strong = [r for r in res_list if r["probability"] >= min_probability]
        pocket["residue_evidence"] = {
            "available": bool(strong),
            "count": len(strong),
            "total_contact": len(res_list),
            "avg_probability": round(sum(r["probability"] for r in strong) / len(strong), 3) if strong else None,
            "residues": [
                {
                    "chain": r["chain"],
                    "label": r["residue_label"],
                    "name": r["residue_name"],
                    "probability": round(r["probability"], 3),
                }
                for r in sorted(strong, key=lambda r: -r["probability"])[:20]
            ],
        }
    return p2rank_pockets


def cross_validate_pockets(
    p2rank_pockets: List[Dict[str, Any]],
    fpocket_pockets: List[Dict[str, Any]],
    dist_threshold: float = 8.0,
) -> Dict[str, Any]:
    """
    双方法空间交叉验证：P2Rank（ML 权威）↔ fpocket（经典几何）。

    - 对每个 P2Rank 口袋找最近的 fpocket 口袋（中心距离）
    - 距离 < threshold → 'dual_confirmed'（两独立方法一致，高可信）
    - 否则 → 'p2rank_only'（仅 P2Rank 支持，建议复核）
    - 反向：fpocket 口袋 → 'dual_confirmed' / 'fpocket_only'

    Returns:
        {
            "p2rank_pockets": [...已标注 cross_validation...],
            "fpocket_pockets": [...已标注...],
            "summary": {
                "dual_confirmed": int, "p2rank_only": int, "fpocket_only": int,
                "best_pocket_id": int|None,  # 双确认且 P2Rank 分最高的口袋
            }
        }
    """

    def _center(p):
        return (p.get("center_x"), p.get("center_y"), p.get("center_z"))

    def _dist(p1, p2):
        c1, c2 = _center(p1), _center(p2)
        if None in c1 or None in c2:
            return float("inf")
        return math.sqrt(
            (c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2
        )

    # P2Rank 口袋：找最近 fpocket 口袋
    for p in p2rank_pockets:
        best = None
        best_d = float("inf")
        for f in fpocket_pockets:
            d = _dist(p, f)
            if d < best_d:
                best_d = d
                best = f
        if best is not None and best_d < dist_threshold:
            p["cross_validation"] = {
                "status": "dual_confirmed",
                "nearest_fpocket_id": best.get("pocket_id"),
                "center_distance": round(best_d, 2),
                "note": "P2Rank 与 fpocket 预测位置接近",
            }
        else:
            p["cross_validation"] = {
                "status": "p2rank_only",
                "nearest_fpocket_id": best.get("pocket_id") if best else None,
                "center_distance": round(best_d, 2) if best_d != float("inf") else None,
                "note": "仅 P2Rank 支持（fpocket 未确认），建议人工复核",
            }

    # fpocket 口袋：找最近 P2Rank 口袋
    for f in fpocket_pockets:
        best = None
        best_d = float("inf")
        for p in p2rank_pockets:
            d = _dist(p, f)
            if d < best_d:
                best_d = d
                best = p
        if best is not None and best_d < dist_threshold:
            f["cross_validation"] = {
                "status": "dual_confirmed",
                "nearest_p2rank_id": best.get("pocket_id"),
                "center_distance": round(best_d, 2),
                "note": "fpocket 与 P2Rank 预测位置接近",
            }
        else:
            f["cross_validation"] = {
                "status": "fpocket_only",
                "nearest_p2rank_id": best.get("pocket_id") if best else None,
                "center_distance": round(best_d, 2) if best_d != float("inf") else None,
                "note": "仅 fpocket 支持（P2Rank 未确认），几何参考",
            }

    # 汇总：仅当双确认口袋自身得分/概率不显著劣于 P2Rank Top-1 时才优先选择双确认口袋，
    # 防止低分几何假腔反超 P2Rank 高置信度主口袋（如 Score 4.39 覆盖 19.70）。
    dual = [p for p in p2rank_pockets if p.get("cross_validation", {}).get("status") == "dual_confirmed"]
    p2_only = [p for p in p2rank_pockets if p.get("cross_validation", {}).get("status") == "p2rank_only"]
    fp_only = [f for f in fpocket_pockets if f.get("cross_validation", {}).get("status") == "fpocket_only"]
    best_pocket_id = None
    if p2rank_pockets:
        top_ml = max(p2rank_pockets, key=lambda p: float(p.get("score") or p.get("probability") or 0))
        top_ml_score = float(top_ml.get("score") or top_ml.get("probability") or 0)
        if dual:
            best_dual = max(dual, key=lambda p: float(p.get("score") or p.get("probability") or 0))
            best_dual_score = float(best_dual.get("score") or best_dual.get("probability") or 0)
            if top_ml_score <= 0 or best_dual_score >= 0.70 * top_ml_score:
                best_pocket_id = best_dual.get("pocket_id")
            else:
                best_pocket_id = top_ml.get("pocket_id")
        else:
            best_pocket_id = top_ml.get("pocket_id")

    summary = {
        "dual_confirmed": len(dual),
        "p2rank_only": len(p2_only),
        "fpocket_only": len(fp_only),
        "best_pocket_id": best_pocket_id,
        "dist_threshold": dist_threshold,
    }
    logger.info(
        f"[PocketCV] 交叉验证: 双确认 {len(dual)} / P2Rank-only {len(p2_only)} / "
        f"fpocket-only {len(fp_only)}"
    )
    return {
        "p2rank_pockets": p2rank_pockets,
        "fpocket_pockets": fpocket_pockets,
        "summary": summary,
    }
