# -*- coding: utf-8 -*-
"""
统一口袋预测服务 (Unified Pocket Predictor)

以"权威优先"原则组织多个口袋预测引擎：

1. **P2Rank 2.5.1**（机器学习，Bioinformatics 2018，权威）→ 首选主方法
2. **fpocket**（经典几何，J. Comput.-Aided Mol. Des. 2009）→ 几何参考方法
3. **DeepSite2**（3D CNN，2024，深度学习口袋预测）→ 预留（检测到 deepsite 包即启用）

统一输出格式（每个口袋 dict）：
{
    "pocket_id", "score", "probability"(P2Rank 0-1 置信度 / fpocket 可药性),
    "center_x/y/z", "size_x/y/z", "volume",
    "description", "predictor"("p2rank"|"fpocket"|"deepsite"),
}

主流程：
- predict_pockets(pdb) → 优先 P2Rank（权威）；P2Rank 不可用时 fpocket；再不行空
- predict_all(pdb)   → 并行跑所有可用方法，供前端切换对比
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# DeepSite2 预留：检测到包则启用
DEEPSITE_AVAILABLE = False
try:
    import deepsite  # type: ignore  # 预留扩展点
    DEEPSITE_AVAILABLE = True
except Exception:
    DEEPSITE_AVAILABLE = False


class PocketPredictorService:
    """统一口袋预测服务"""

    @staticmethod
    def available_methods() -> List[str]:
        """返回当前可用的预测方法列表（按权威性排序）。"""
        methods: List[str] = []
        from app.services.p2rank_service import P2RankService
        if P2RankService.is_available():
            methods.append("p2rank")
        from app.services.fpocket_service import FpocketService
        if FpocketService.is_available():
            methods.append("fpocket")
        if DEEPSITE_AVAILABLE:
            methods.append("deepsite")
        return methods

    @staticmethod
    def predict_pockets(pdb_path: str, threads: int = 4) -> Dict[str, Any]:
        """
        预测口袋（权威优先）：P2Rank → fpocket → deepsite。

        Returns:
            {"success", "pockets", "method", "methods_available", "error"?}
        """
        pdb = Path(pdb_path).resolve()
        methods = PocketPredictorService.available_methods()
        logger.info(f"[Pocket] 可用方法: {methods}")

        # 1) P2Rank（ML 权威，首选）
        if "p2rank" in methods:
            try:
                from app.services.p2rank_service import P2RankService
                res = P2RankService.predict_pockets(str(pdb), threads=threads)
                if res.get("success") and res.get("pockets"):
                    return {
                        "success": True,
                        "pockets": res["pockets"],
                        "method": "p2rank",
                        "methods_available": methods,
                    }
                logger.warning(f"[Pocket] P2Rank 无结果: {res.get('error')}")
            except Exception as e:
                logger.warning(f"[Pocket] P2Rank 失败: {e}")

        # 2) fpocket（几何参考）
        if "fpocket" in methods:
            try:
                from app.services.fpocket_service import FpocketService
                res = FpocketService.predict_pockets(str(pdb), threads=threads)
                if res.get("success") and res.get("pockets"):
                    return {
                        "success": True,
                        "pockets": res["pockets"],
                        "method": "fpocket",
                        "methods_available": methods,
                    }
                logger.warning(f"[Pocket] fpocket 无结果: {res.get('error')}")
            except Exception as e:
                logger.warning(f"[Pocket] fpocket 失败: {e}")

        # 3) DeepSite2（预留）
        if "deepsite" in methods:
            try:
                from app.services.deepsite_service import DeepSiteService  # type: ignore
                res = DeepSiteService.predict_pockets(str(pdb))
                if res.get("success") and res.get("pockets"):
                    return {
                        "success": True,
                        "pockets": res["pockets"],
                        "method": "deepsite",
                        "methods_available": methods,
                    }
            except Exception as e:
                logger.warning(f"[Pocket] DeepSite2 失败: {e}")

        return {
            "success": False,
            "pockets": [],
            "method": None,
            "methods_available": methods,
            "error": "所有口袋预测方法均失败",
        }

    @staticmethod
    def predict_all(pdb_path: str, threads: int = 4) -> Dict[str, Any]:
        """
        并行运行所有可用方法，供前端切换对比。

        Returns:
            {"results": {method: pockets}, "methods_available": [...]}
        """
        pdb = Path(pdb_path).resolve()
        methods = PocketPredictorService.available_methods()
        results: Dict[str, List[Dict[str, Any]]] = {}

        if "p2rank" in methods:
            try:
                from app.services.p2rank_service import P2RankService
                res = P2RankService.predict_pockets(str(pdb), threads=threads)
                if res.get("success"):
                    results["p2rank"] = res["pockets"]
            except Exception as e:
                logger.warning(f"[Pocket] P2Rank 失败: {e}")
        if "fpocket" in methods:
            try:
                from app.services.fpocket_service import FpocketService
                res = FpocketService.predict_pockets(str(pdb), threads=threads)
                if res.get("success"):
                    results["fpocket"] = res["pockets"]
            except Exception as e:
                logger.warning(f"[Pocket] fpocket 失败: {e}")
        if "deepsite" in methods:
            try:
                from app.services.deepsite_service import DeepSiteService  # type: ignore
                res = DeepSiteService.predict_pockets(str(pdb))
                if res.get("success"):
                    results["deepsite"] = res["pockets"]
            except Exception as e:
                logger.warning(f"[Pocket] DeepSite2 失败: {e}")

        return {
            "results": results,
            "methods_available": methods,
        }
