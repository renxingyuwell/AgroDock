# -*- coding: utf-8 -*-
"""活性口袋分析模块 (Binding Pocket Analysis)

提供稳定、无外部依赖的活性口袋分析器（基于 Cα 几何中心的轻量回退）。

注意：正式口袋预测请使用统一服务 app.services.pocket_predictor（P2Rank 权威 +
 fpocket 几何参考）。本模块仅作为前序口袋识别均不可用时的几何中心回退，
并被 MD 流程复用。Pocketeer 已移除（纯几何 alpha-sphere，假阳性较高）。

设计目标：
- 一定返回**贴在蛋白本体附近**的 Grid Box
- 即使算法不精确，也不要把 Grid Box 放到蛋白远处
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class Pocket:
    """活性口袋信息（供前端 Grid Box 使用）"""

    pocket_id: int  # 口袋编号（从 1 开始）
    center_x: float  # Grid Box 中心 X 坐标 (Å)
    center_y: float  # Grid Box 中心 Y 坐标 (Å)
    center_z: float  # Grid Box 中心 Z 坐标 (Å)
    size_x: float  # Grid Box X 方向大小 (Å)
    size_y: float  # Grid Box Y 方向大小 (Å)
    size_z: float  # Grid Box Z 方向大小 (Å)
    score: float  # 口袋打分（越高越好，仅排序用）
    volume: Optional[float] = None
    num_atoms: Optional[int] = None
    description: Optional[str] = None
    predictor: Optional[str] = None  # 使用的预测工具: 'p2rank', 'fpocket', 或 'simple'


class PocketAnalyzer:
    """活性口袋分析器（Simple CA 几何回退）

    使用 CA 原子做一个稳定的"中心 Grid Box"（仅回退用途）。
    """

    # ==================== 对外主入口 ====================
    def analyze_pockets(self, pdb_path: str, max_pockets: int = 5) -> List[Pocket]:
        """分析 PDB 文件中的活性口袋，返回若干 Grid Box。

        无论哪种算法，都保证：
        - Grid Box 中心一定在蛋白 CA 原子云附近
        - 尺寸在 [15Å, 40Å] 之间
        """

        pdb_path = str(pdb_path)
        if not Path(pdb_path).is_file():
            logger.error(f"PDB 文件不存在: {pdb_path}")
            return []

        # 先解析 CA 原子坐标
        ca_coords = _load_ca_coords(pdb_path)
        if len(ca_coords) < 10:
            logger.warning("PDB 文件中 CA 原子太少，无法进行可靠的口袋分析，返回空列表")
            return []

        pockets = self._analyze_simple_with_ca(ca_coords, max_pockets)

        # 回退：若几何识别未返回有效口袋，则使用蛋白几何中心盒
        if not pockets:
            logger.warning("口袋分析未返回任何结果，使用蛋白整体中心生成默认 Grid Box")
            pockets = [_create_center_pocket_from_ca(ca_coords, pocket_id=1)]

        # 统一按 score 排序，score 越大越靠前
        pockets.sort(key=lambda p: p.score, reverse=True)
        for i, p in enumerate(pockets, start=1):
            p.pocket_id = i
            if not p.description:
                p.description = f"Pocket {i} (Score: {p.score:.2f})"

        return pockets

    # ==================== 简单 CA 几何分析（回退） ====================
    def _analyze_simple_with_ca(
        self,
        ca_coords: List[Tuple[float, float, float]],
        max_pockets: int,
    ) -> List[Pocket]:
        """基于 CA 原子的简单分析：

        - 默认总是返回一个“蛋白中心 Grid Box”
        - 可选再给出 2 个沿主轴方向偏移一点的候选 pocket
        """

        if len(ca_coords) < 10:
            return []

        # 基本的中心 pocket
        pockets: List[Pocket] = []
        center_pocket = _create_center_pocket_from_ca(ca_coords, pocket_id=1)
        pockets.append(center_pocket)

        # 若需要更多口袋，可在未来根据主轴方向扩展
        return pockets[: max_pockets or 1]


# ==================== 辅助函数 ====================

def _load_ca_coords(pdb_path: str) -> List[Tuple[float, float, float]]:
    """从 PDB 文件中读取所有 CA 原子坐标。"""

    coords: List[Tuple[float, float, float]] = []
    try:
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("ATOM") and " CA " in line:
                    try:
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                        coords.append((x, y, z))
                    except ValueError:
                        continue
    except Exception as e:  # pragma: no cover - IO fallback
        logger.error(f"读取 PDB 文件失败: {pdb_path}, 错误: {e}")

    logger.info(f"从 {pdb_path} 读取到 {len(coords)} 个 CA 原子")
    return coords


def _create_center_pocket_from_ca(
    ca_coords: List[Tuple[float, float, float]],
    pocket_id: int = 1,
) -> Pocket:
    """基于所有 CA 原子生成一个"蛋白中心" Grid Box。

    - 中心 = 所有 CA 原子的几何中心
    - 尺寸 = 蛋白整体平均尺寸的 ~40%，限制在 [18Å, 30Å]
    """

    xs = [c[0] for c in ca_coords]
    ys = [c[1] for c in ca_coords]
    zs = [c[2] for c in ca_coords]

    center_x = sum(xs) / len(xs)
    center_y = sum(ys) / len(ys)
    center_z = sum(zs) / len(zs)

    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    z_range = max(zs) - min(zs)

    avg_range = (x_range + y_range + z_range) / 3.0
    # 基础盒子大小取整体尺寸的 40%，再做约束
    base_size = avg_range * 0.4
    box_size = max(18.0, min(30.0, base_size))

    score = float(len(ca_coords)) * 0.1

    return Pocket(
        pocket_id=pocket_id,
        center_x=center_x,
        center_y=center_y,
        center_z=center_z,
        size_x=box_size,
        size_y=box_size,
        size_z=box_size,
        score=score,
        volume=None,
        num_atoms=len(ca_coords),
        description=f"Pocket {pocket_id} (Protein center)",
        predictor="simple",
    )


# 全局单例
_analyzer: Optional[PocketAnalyzer] = None


def get_pocket_analyzer() -> PocketAnalyzer:
    """获取全局 PocketAnalyzer 实例。"""

    global _analyzer
    if _analyzer is None:
        _analyzer = PocketAnalyzer()
    return _analyzer


























