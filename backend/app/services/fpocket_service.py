# -*- coding: utf-8 -*-
"""
fpocket 口袋预测服务 (Classic Geometry Method)

fpocket (Le Guilloux et al., J. Comput.-Aided Mol. Des. 2009) 是学界广泛使用、
最成熟的几何口袋预测工具（Voronoi + alpha sphere）。

作为 P2Rank（机器学习权威方法）的**几何参考方法**，用于交叉验证与多口袋对比。

输出解析：
- {stem}_out/{stem}_info.txt  → 每口袋 Score / Druggability Score
- {stem}_out/pockets/pocketN_atm.pdb → alpha sphere 坐标（用于计算口袋中心与尺寸）
"""

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# fpocket 可执行文件路径缓存（探测一次后复用）
_FPOCKET_PATH: Optional[str] = None


def _find_fpocket() -> Optional[str]:
    """
    探测 fpocket 可执行文件路径。

    不只依赖 PATH（后端进程 PATH 可能不含 conda base 的 bin，导致
    shutil.which('fpocket') 返回 None，fpocket previously failed silently).
    额外探测常见 conda 位置：
      - $CONDA_PREFIX/bin/fpocket（当前激活环境）
      - ~/miniconda3/bin/fpocket、~/miniconda3/envs/agrodock/bin/fpocket
      - ~/anaconda3/bin、~/miniforge3/bin
    """
    global _FPOCKET_PATH
    if _FPOCKET_PATH:
        return _FPOCKET_PATH

    import os
    candidates: List[Path] = []
    w = shutil.which("fpocket")
    if w:
        candidates.append(Path(w))
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "bin" / "fpocket")
    home = Path.home()
    candidates += [
        home / "miniconda3" / "bin" / "fpocket",
        home / "miniconda3" / "envs" / "agrodock" / "bin" / "fpocket",
        home / "anaconda3" / "bin" / "fpocket",
        home / "miniforge3" / "bin" / "fpocket",
    ]
    seen = set()
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        try:
            if c.is_file() and os.access(c, os.X_OK):
                _FPOCKET_PATH = str(c)
                logger.info(f"[fpocket] 找到可执行文件: {_FPOCKET_PATH}")
                return _FPOCKET_PATH
        except OSError:
            continue
    return None


class FpocketService:
    """fpocket 口袋预测服务"""

    @staticmethod
    def is_available() -> bool:
        """检查 fpocket 是否可用（PATH + 常见 conda 路径）"""
        return _find_fpocket() is not None

    @staticmethod
    def predict_pockets(
        pdb_path: str,
        threads: int = 1,
        max_pockets: int = 15,
    ) -> Dict[str, Any]:
        """
        使用 fpocket 预测口袋。

        Args:
            pdb_path: PDB 文件路径（内部会转绝对路径）
            threads: 线程数（fpocket -r 参数）
            max_pockets: 最多返回的口袋数（fpocket 可能输出数十个，按 score 取 top）

        Returns:
            {"success": bool, "pockets": [...], "output_dir": str, "error": str?}
            每个口袋:
            {
                "pocket_id": int,
                "score": float,            # fpocket Score
                "druggability": float,     # Druggability Score (0-1 可药性)
                "center_x/y/z": float,
                "size_x/y/z": float,       # 从 alpha sphere 分布推导
                "volume": float,
                "description": str,
                "predictor": "fpocket",
            }
        """
        pdb = Path(pdb_path).resolve()
        if not pdb.exists():
            return {"success": False, "error": f"PDB 文件不存在: {pdb}", "pockets": []}
        fpocket_exe = _find_fpocket()
        if not fpocket_exe:
            return {"success": False, "error": "fpocket 不可用", "pockets": []}

        work_dir = pdb.parent
        out_dir = work_dir / f"{pdb.stem}_out"
        # 清理旧的 fpocket 输出（避免残留损坏/不完整结果被复用）
        import shutil
        if out_dir.exists():
            try:
                shutil.rmtree(out_dir)
            except Exception as _rm_e:
                logger.debug(f"清理旧 fpocket 输出失败: {_rm_e}")
        try:
            cmd = [fpocket_exe, "-f", str(pdb)]
            # 注意：fpocket 没有线程参数（-r 是 --custom_ligand，指定配体），
            # 切勿误用 -r 传线程数，否则 fpocket 会解析失败。threads 参数仅保留兼容。
            logger.info(f"运行 fpocket: {' '.join(cmd)}")
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=600, cwd=str(work_dir),
            )
            logger.debug(f"fpocket stdout: {result.stdout[:300]}")
            if result.stderr:
                logger.debug(f"fpocket stderr: {result.stderr[:300]}")

            info_path = out_dir / f"{pdb.stem}_info.txt"
            if not info_path.exists():
                # 兼容：fpocket 输出目录可能在别处
                cands = list(work_dir.glob(f"{pdb.stem}_out/*_info.txt")) + \
                        list(work_dir.glob(f"{pdb.stem}_out/*info.txt"))
                if cands:
                    info_path = cands[0]
                    out_dir = info_path.parent
            if not info_path.exists():
                logger.error(f"fpocket 未生成 info.txt: {info_path}")
                return {
                    "success": False,
                    "error": f"fpocket 未生成结果 (returncode={result.returncode})",
                    "pockets": [],
                }

            pockets = FpocketService._parse(info_path, out_dir, max_pockets)
            logger.info(f"fpocket 解析到 {len(pockets)} 个口袋")
            return {
                "success": bool(pockets),
                "pockets": pockets,
                "output_dir": str(out_dir),
            }
        except subprocess.TimeoutExpired:
            logger.error("fpocket 运行超时（>10分钟）")
            return {"success": False, "error": "fpocket 运行超时", "pockets": []}
        except Exception as e:
            logger.error(f"fpocket 运行异常: {e}", exc_info=True)
            return {"success": False, "error": str(e), "pockets": []}

    @staticmethod
    def _parse(info_path: Path, out_dir: Path, max_pockets: int = 15) -> List[Dict[str, Any]]:
        """解析 fpocket info.txt + pockets/*.pdb → 口袋列表。"""
        try:
            text = info_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            logger.warning(f"读取 fpocket info.txt 失败: {e}")
            return []

        # 按 "Pocket N :" 分块
        blocks = re.split(r"\n(?=Pocket \d+ :)", text)
        pockets: List[Dict[str, Any]] = []
        pockets_dir = out_dir / "pockets"

        for blk in blocks:
            m = re.match(r"Pocket (\d+) :", blk)
            if not m:
                continue
            num = int(m.group(1))
            # Score / Druggability Score（注意：必须行首匹配 "Score"，否则会
            # 误匹配 "Druggability Score" 的子串）
            score = 0.0
            druggability = 0.0
            sm = re.search(r"^\s*Score\s*:\s*([-\d.]+)", blk, re.M)
            if sm:
                score = float(sm.group(1))
            dm = re.search(r"Druggability Score\s*:\s*([-\d.]+)", blk)
            if dm:
                druggability = max(0.0, min(1.0, float(dm.group(1))))
            vm = re.search(r"Volume\s*:\s*([-\d.]+)", blk)
            volume = float(vm.group(1)) if vm else None

            # alpha sphere 坐标
            coords: List[tuple] = []
            atm = pockets_dir / f"pocket{num}_atm.pdb"
            if atm.exists():
                for line in atm.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith(("ATOM", "HETATM")):
                        try:
                            coords.append((
                                float(line[30:38]), float(line[38:46]), float(line[46:54]),
                            ))
                        except (ValueError, IndexError):
                            continue
            if not coords:
                continue
            # 关键过滤：fpocket 对多聚体/大蛋白可能把整个蛋白表面凹陷识别为
            # 巨型"口袋"（alpha sphere 数百~数千、体积上万），并非真实结合位点。
            # 真实口袋 alpha sphere 通常在 20~200 个。超过阈值视为假阳性跳过。
            if len(coords) > 300:
                logger.debug(f"fpocket 口袋 {num} 过大（{len(coords)} 个 alpha sphere），"
                             f"视为蛋白表面假阳性，跳过")
                continue

            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            zs = [c[2] for c in coords]
            center_x = sum(xs) / len(xs)
            center_y = sum(ys) / len(ys)
            center_z = sum(zs) / len(zs)
            x_range = max(xs) - min(xs)
            y_range = max(ys) - min(ys)
            z_range = max(zs) - min(zs)
            # 尺寸 = 分布范围 + 边距（保证配体活动空间）
            margin = 8.0
            size_x = max(15.0, min(40.0, x_range + margin * 2))
            size_y = max(15.0, min(40.0, y_range + margin * 2))
            size_z = max(15.0, min(40.0, z_range + margin * 2))

            pockets.append({
                "pocket_id": num,
                "score": round(score, 3),
                "druggability": round(druggability, 3),
                # 统一置信度字段（0-1）：fpocket 用 Druggability Score
                "probability": round(druggability, 3),
                "center_x": round(center_x, 3),
                "center_y": round(center_y, 3),
                "center_z": round(center_z, 3),
                "size_x": round(size_x, 2),
                "size_y": round(size_y, 2),
                "size_z": round(size_z, 2),
                "volume": round(volume, 1) if volume is not None else None,
                "description": f"fpocket 口袋 {num} (可药性: {druggability:.2f})",
                "predictor": "fpocket",
            })

        # 按 score 降序重排、重编号，并限制返回数量（fpocket 输出通常数十个）
        pockets.sort(key=lambda p: -p["score"])
        pockets = pockets[:max_pockets]
        for i, p in enumerate(pockets, start=1):
            p["pocket_id"] = i
        return pockets
