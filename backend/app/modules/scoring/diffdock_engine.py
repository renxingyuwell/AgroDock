"""
DiffDock AI 对接引擎适配器
基于扩散生成模型的分子对接，与 Vina 物理力场搜索形成本质互补。
当 DiffDock 环境不可用时优雅降级，不影响系统其他功能。
"""

import os
import sys
import json
import time
import logging
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ==================== DiffDock 可用性检测 ====================

DIFFDOCK_AVAILABLE = False
DIFFDOCK_PATH: Optional[str] = None

def _detect_diffdock() -> Tuple[bool, Optional[str]]:
    """
    检测 DiffDock 是否可用。
    支持环境根目录自动解析（DiffDock / DiffDock-1.1）、DIFFDOCK_PATH、./engines/DiffDock 与 CLI。
    """
    try:
        from app.core.runtime_paths import resolve_dir
        resolved_dir = resolve_dir(
            ["DiffDock", "DiffDock-1.1", "external/DiffDock", "external/DiffDock-1.1"],
            env_vars=("AGRODOCK_DIFFDOCK_DIR", "DIFFDOCK_PATH"),
        )
        if resolved_dir and (resolved_dir / "inference.py").is_file():
            logger.info(f"DiffDock 检测到：{resolved_dir}")
            return True, str(resolved_dir)
    except Exception:
        pass

    # 方式 1：环境变量
    env_path = os.getenv("AGRODOCK_DIFFDOCK_DIR") or os.getenv("DIFFDOCK_PATH")
    if env_path and os.path.isdir(env_path):
        inference_script = os.path.join(env_path, "inference.py")
        if os.path.isfile(inference_script):
            logger.info(f"DiffDock 检测到：{env_path}")
            return True, env_path

    # 方式 2：默认路径（相对于 backend 根目录）
    backend_root = Path(__file__).resolve().parent.parent.parent.parent
    default_path = backend_root / "engines" / "DiffDock"
    if default_path.is_dir() and (default_path / "inference.py").exists():
        logger.info(f"DiffDock 检测到（默认路径）：{default_path}")
        return True, str(default_path)

    # 方式 3：检测 diffdock CLI（pip 安装）
    diffdock_bin = shutil.which("diffdock")
    if diffdock_bin:
        logger.info(f"DiffDock CLI 检测到：{diffdock_bin}")
        return True, diffdock_bin

    logger.info("DiffDock 未检测到，AI 交叉验证模式将不可用。")
    return False, None

try:
    DIFFDOCK_AVAILABLE, DIFFDOCK_PATH = _detect_diffdock()
except Exception as e:
    logger.warning(f"DiffDock 检测异常: {e}")


# ==================== 数据结构 ====================

@dataclass
class DiffDockPose:
    """DiffDock 预测的结合构象"""
    rank: int                    # 排名 (1-based)
    confidence: float            # DiffDock 置信度分数
    sdf_content: str             # SDF 格式的 3D 构象
    affinity_estimate: Optional[float] = None  # 估算的结合亲和力（如果可用）


@dataclass
class DiffDockResult:
    """DiffDock 对接结果"""
    success: bool
    poses: List[DiffDockPose] = field(default_factory=list)
    runtime_seconds: float = 0.0
    error_message: Optional[str] = None
    model_version: str = "DiffDock-L"
    device: str = "cpu"

    @property
    def best_pose(self) -> Optional[DiffDockPose]:
        return self.poses[0] if self.poses else None

    @property
    def best_confidence(self) -> Optional[float]:
        return self.poses[0].confidence if self.poses else None


# ==================== DiffDock 引擎 ====================

class DiffDockEngine:
    """
    DiffDock AI 对接引擎封装器。

    设计原则：
    - 与 GninaScorer 类似的优雅降级模式
    - 输入：受体 PDB + 配体 SDF/SMILES
    - 输出：排序后的结合构象列表（含置信度分数）
    - 自动使用 diffdock conda 环境的 Python，无需手动激活环境
    """

    # diffdock 环境的候选 Python 路径（按优先级排序）
    @staticmethod
    def _default_python_candidates() -> List[str]:
        cands: List[Optional[str]] = [
            os.environ.get("AGRODOCK_DIFFDOCK_PYTHON"),
            os.environ.get("AGRODOCK_DIFFDOCK_PYTHON"),
        ]
        try:
            from app.core.runtime_paths import get_agrodock_home, resolve_python_env
            cands.append(resolve_python_env("diffdock", env_vars=("AGRODOCK_DIFFDOCK_PYTHON",), fallback_import="e3nn"))
            cands.append(str(get_agrodock_home() / "venvs/diffdock/bin/python"))
        except Exception:
            pass
        cands.extend([
            str(Path.home() / ".agrodock/venvs/diffdock/bin/python"),
            str(Path.home() / "miniconda3/envs/diffdock/bin/python"),
            "/opt/conda/envs/agrodock/bin/python",
            "/opt/conda/envs/diffdock/bin/python",
        ])
        return [p for p in cands if p]

    DIFFDOCK_PYTHON_CANDIDATES = _default_python_candidates.__func__()

    def __init__(self, diffdock_path: Optional[str] = None, gpu_device: Optional[int] = None):
        self.diffdock_path = diffdock_path or DIFFDOCK_PATH
        self.is_available = DIFFDOCK_AVAILABLE if diffdock_path is None else self._verify_path(diffdock_path)
        self.gpu_device = gpu_device

        # 自动定位 DiffDock 尓用 Python 解释器
        # 优先使用 diffdock conda 环境，备用为当前进程的 Python
        self.python_exe = self._find_python_executable()

        # 检测 GPU：调用 DiffDock 环境的 Python 来检测
        self.device = self._detect_device()

    def _find_python_executable(self) -> str:
        """自动定位 DiffDock 环境的 Python 解释器"""
        import os
        for candidate in self.DIFFDOCK_PYTHON_CANDIDATES:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                logger.info(f"[DiffDock] 使用专用 Python: {candidate}")
                return candidate
        # 备用：使用当前进程的 Python
        logger.warning("[DiffDock] 未找到 diffdock conda 环境，使用当前 Python（可能缺少依赖）")
        return sys.executable

    def _detect_device(self) -> str:
        """通过 DiffDock 环境的 Python 检测 GPU 可用性"""
        try:
            result = subprocess.run(
                [self.python_exe, "-c",
                 "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"],
                capture_output=True, text=True, timeout=15
            )
            gpu_count = int(result.stdout.strip() or 0)
            if gpu_count > 0:
                device_idx = 0
                if self.gpu_device is not None:
                    device_idx = int(self.gpu_device) % gpu_count
                # 获取 GPU 名称用于日志
                name_result = subprocess.run(
                    [self.python_exe, "-c",
                     f"import torch; print(torch.cuda.get_device_name({device_idx}))"],
                    capture_output=True, text=True, timeout=15
                )
                gpu_name = name_result.stdout.strip() or 'Unknown GPU'
                logger.info(f"[DiffDock] GPU 模式: cuda:{device_idx} ({gpu_name})")
                return f"cuda:{device_idx}"
            else:
                logger.info("[DiffDock] CPU 模式（未检测到 CUDA GPU）")
                return "cpu"
        except Exception as e:
            logger.debug(f"[DiffDock] GPU 检测失败: {e}")
            return "cpu"

    def _verify_path(self, path: str) -> bool:
        """验证指定路径是否是有效的 DiffDock 安装"""
        if not path:
            return False
        p = Path(path)
        if p.is_dir() and (p / "inference.py").exists():
            return True
        if p.is_file() and os.access(str(p), os.X_OK):
            return True
        return False

    @staticmethod
    def _crop_receptor_to_pocket(
        pdb_path: str,
        center: Tuple[float, float, float],
        radius: float,
        min_residues: int = 10,
    ) -> Optional[str]:
        """
        将受体 PDB 裁剪为口袋球内的完整残基集合（用于 pocket-local DiffDock）。

        与简单地按原子距离裁剪不同，这里先找出任何原子落入球内的残基，
        再输出这些残基的**全部**原子行（含球外原子），避免残基被截断导致
        化学图损坏。HETATM（金属/辅因子）按原子级距离判断保留。

        Args:
            pdb_path: 输入受体 PDB
            center: 口袋中心 (x, y, z)
            radius: 球半径（Å）
            min_residues: 最少残基数，低于此值返回 None（裁剪无效）

        Returns:
            裁剪后的 PDB 文本；失败返回 None
        """
        import math as _math
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        r2 = float(radius) ** 2

        atoms = []          # (chain, resseq, icode, resname, is_het, x, y, z, raw_line)
        inside = set()      # (chain, resseq, icode) 球内残基
        het_inside = set()  # 球内 HETATM 原始行
        try:
            with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
                lines = fh.readlines()
        except OSError as exc:
            logger.error(f"[DiffDock] 读取受体失败: {exc}")
            return None

        for line in lines:
            record = line[0:6].strip()
            if record not in {"ATOM", "HETATM"}:
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except (ValueError, IndexError):
                continue
            chain = line[21:22].strip()
            resseq = line[22:26].strip()
            icode = line[26:27].strip()
            resname = line[17:20].strip()
            key = (chain, resseq, icode)
            is_inside = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2
            if record == "HETATM":
                if is_inside:
                    het_inside.add(line.rstrip("\n"))
                continue
            atoms.append((key, resname, line.rstrip("\n")))
            if is_inside:
                inside.add(key)

        residue_keys = inside
        # 球内没有残基但有 HETATM（金属口袋等）：仍输出球内 HETATM + 最近残基不可行，
        # 直接判定裁剪无效，避免生成退化受体。
        if len(residue_keys) < min_residues:
            logger.warning(
                f"[DiffDock] 口袋球内残基不足 ({len(residue_keys)} < {min_residues})，"
                f"裁剪无效，不构造 pocket-local 受体"
            )
            return None

        out_lines = []
        for key, resname, raw in atoms:
            if key in residue_keys:
                out_lines.append(raw)
        for raw in sorted(het_inside):
            out_lines.append(raw)
        out_lines.append("END")
        if len(out_lines) < min_residues * 3:
            return None
        return "\n".join(out_lines) + "\n"

    def dock(
        self,
        receptor_pdb_path: str,
        ligand_sdf_path: Optional[str] = None,
        ligand_smiles: Optional[str] = None,
        num_poses: int = 10,
        samples_per_complex: int = 10,
        inference_steps: int = 20,
        actual_steps: int = 18,
        no_final_step_noise: bool = True,
        timeout: int = 600,
        pocket_center: Optional[Tuple[float, float, float]] = None,
        pocket_radius: float = 25.0,
    ) -> DiffDockResult:
        """
        使用 DiffDock 进行 AI 对接。
        
        Args:
            receptor_pdb_path: 受体 PDB 文件路径
            ligand_sdf_path: 配体 SDF 文件路径（与 ligand_smiles 二选一）
            ligand_smiles: 配体 SMILES 字符串（与 ligand_sdf_path 二选一）
            num_poses: 输出构象数量
            samples_per_complex: 每个复合物的采样数
            inference_steps: 扩散模型推理步数
            actual_steps: 实际去噪步数
            no_final_step_noise: 最后一步是否去噪
            timeout: 超时时间（秒），CPU 环境建议 600+
            pocket_center: 口袋中心坐标（Å）。提供时启用 pocket-local 采样：
                受体被裁剪到口袋球内（完整残基），使 DiffDock 与 Vina 的
                搜索空间对齐——否则全蛋白盲对接与口袋约束对接的 no_overlap
                是任务定义差异，不是真实方法分歧。
            pocket_radius: 口袋球半径（Å），默认 25
            
        Returns:
            DiffDockResult: 对接结果
        """
        if not self.is_available:
            logger.warning("DiffDock 不可用，返回空结果。请安装 DiffDock 依赖或设置 DIFFDOCK_PATH。")
            return DiffDockResult(
                success=False,
                error_message="DiffDock 引擎未安装。请参阅文档安装 DiffDock 依赖。"
            )

        if not ligand_sdf_path and not ligand_smiles:
            return DiffDockResult(
                success=False,
                error_message="必须提供配体 SDF 文件或 SMILES。"
            )

        # DiffDock/ProDy 需要绝对路径（相对路径会被误判为 PDB 标识符）
        receptor_pdb_path = os.path.abspath(receptor_pdb_path)
        if ligand_sdf_path:
            ligand_sdf_path = os.path.abspath(ligand_sdf_path)

        # Pocket-local 受体裁剪：让 AI 引擎与物理引擎在同一口袋内搜索。
        # 裁剪失败（如口袋残基不足）时不静默降级——返回失败并说明原因。
        pocket_local = pocket_center is not None
        effective_receptor_path = receptor_pdb_path
        if pocket_local:
            cropped_content = self._crop_receptor_to_pocket(
                receptor_pdb_path, pocket_center, pocket_radius
            )
            if cropped_content is None:
                return DiffDockResult(
                    success=False,
                    error_message=(
                        f"口袋局部裁剪失败：中心 {pocket_center} 半径 {pocket_radius}Å "
                        "内残基不足，无法为 DiffDock 构造有效的口袋局部受体"
                    ),
                )
            import tempfile as _tf
            _dd_rec_dir = _tf.mkdtemp(prefix="dd_pocket_rec_")
            effective_receptor_path = os.path.join(_dd_rec_dir, "pocket_receptor.pdb")
            with open(effective_receptor_path, "w", encoding="utf-8") as _fh:
                _fh.write(cropped_content)
            logger.info(
                f"[DiffDock] Pocket-local 模式：受体裁剪至 {pocket_center} 半径 "
                f"{pocket_radius}Å（含完整残基），搜索空间与 Vina 盒子对齐"
            )

        # 创建临时工作目录
        work_dir = tempfile.mkdtemp(prefix="diffdock_")
        start_time = time.time()

        # DiffDock 上游在构建蛋白质图时存在随机性失败
        # ("ValueError: No edges and no nodes" / "Failed on complex_0")，
        # 同一输入重复运行有的会成功。这里做最多 3 次重试，直到解析到构象。
        max_attempts = 3
        last_error = ""

        try:
            # 准备输入 CSV（DiffDock 标准输入格式）
            csv_path = os.path.join(work_dir, "input.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("complex_name,protein_path,ligand_description,protein_sequence\n")
                ligand_desc = ligand_smiles if ligand_smiles else ligand_sdf_path
                f.write(f"complex_0,{effective_receptor_path},{ligand_desc},\n")

            poses: List[DiffDockPose] = []
            for attempt in range(1, max_attempts + 1):
                if attempt > 1:
                    logger.warning(f"[DiffDock] 第 {attempt}/{max_attempts} 次重试（上次无有效构象输出）")
                # 每次重试使用独立输出目录，避免残留半成品
                out_dir = os.path.join(work_dir, f"output_a{attempt}")
                os.makedirs(out_dir, exist_ok=True)

                # 构建命令
                cmd = self._build_command(
                    csv_path=csv_path,
                    out_dir=out_dir,
                    samples_per_complex=samples_per_complex,
                    inference_steps=inference_steps,
                    actual_steps=actual_steps,
                    no_final_step_noise=no_final_step_noise,
                )

                logger.info(f"启动 DiffDock 对接：{' '.join(cmd[:5])}...")

                # 执行 DiffDock
                process = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    cwd=self.diffdock_path if Path(self.diffdock_path).is_dir() else None,
                    timeout=timeout,
                    env=self._build_env(),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                )

                if process.returncode != 0:
                    last_error = process.stderr[-500:] if process.stderr else "未知错误"
                    logger.error(f"DiffDock 执行失败 (exit={process.returncode}): {last_error}")
                    continue

                # 解析输出
                poses = self._parse_output(out_dir, num_poses)
                if poses:
                    break

                # 无构象输出：检查是否为上游随机图构建失败
                combined = (process.stdout or "") + (process.stderr or "")
                if "No edges and no nodes" in combined or "Failed on" in combined:
                    last_error = "DiffDock 蛋白质图构建随机失败（No edges and no nodes），已重试"
                else:
                    last_error = "DiffDock 完成但未解析到构象"

            runtime = time.time() - start_time

            if poses:
                logger.info(f"DiffDock 完成：{len(poses)} 个构象，耗时 {runtime:.1f}s")
                return DiffDockResult(
                    success=True,
                    poses=poses,
                    runtime_seconds=runtime,
                    device=self.device,
                )

            return DiffDockResult(
                success=False,
                error_message=last_error or "DiffDock 未生成有效构象",
                runtime_seconds=runtime,
            )

        except subprocess.TimeoutExpired:
            runtime = time.time() - start_time
            logger.error(f"DiffDock 超时 ({timeout}s)")
            return DiffDockResult(
                success=False,
                error_message=f"DiffDock 运行超时 ({timeout}s)，CPU 环境下单分子对接通常需要 2-5 分钟。",
                runtime_seconds=runtime,
            )
        except Exception as e:
            runtime = time.time() - start_time
            logger.error(f"DiffDock 异常: {e}", exc_info=True)
            return DiffDockResult(
                success=False,
                error_message=str(e),
                runtime_seconds=runtime,
            )
        finally:
            # 清理临时目录（保留结果文件在使用完毕后由调用者清理）
            try:
                shutil.rmtree(work_dir, ignore_errors=True)
            except:
                pass

    def _build_command(
        self,
        csv_path: str,
        out_dir: str,
        samples_per_complex: int,
        inference_steps: int,
        actual_steps: int,
        no_final_step_noise: bool,
    ) -> List[str]:
        """构建 DiffDock 命令行（自动使用 diffdock 环境的 Python）"""
        use_gpu = self.device.startswith("cuda")
        # batch_size=1 最稳妥：实测 batch_size=8 在当前 DiffDock 代码 +
        # pandas 2.x/torch 2.1 环境下触发 "tensor size (2) vs (8) mismatch"
        # （最后一个 batch 不整除导致 CNN 特征 batch 维度冲突）。
        # 分子对接吞吐瓶颈在扩散采样步数，而非 CNN batch，单分子任务
        # 用 batch=1 的额外开销可忽略。
        batch_size = "1"

        if Path(self.diffdock_path).is_dir():
            # 仓库克隆模式：直接用 diffdock 环境的 Python 调用 inference.py
            # 无需手动 conda activate，全自动
            inference_script = str(Path(self.diffdock_path) / "inference.py")
            cmd = [
                self.python_exe,  # diffdock 环境的 Python
                inference_script,
                "--protein_ligand_csv", csv_path,
                "--out_dir", out_dir,
                "--samples_per_complex", str(samples_per_complex),
                "--inference_steps", str(inference_steps),
                "--actual_steps", str(actual_steps),
                "--batch_size", batch_size,
            ]
        else:
            # CLI 模式
            cmd = [
                self.diffdock_path,
                "--protein_ligand_csv", csv_path,
                "--out_dir", out_dir,
                "--samples_per_complex", str(samples_per_complex),
                "--inference_steps", str(inference_steps),
                "--actual_steps", str(actual_steps),
                "--batch_size", batch_size,
            ]

        if not use_gpu:
            logger.info("[DiffDock] CPU 模式（CUDA_VISIBLE_DEVICES=''；DiffDock v1.1 自动回退 CPU）")
        else:
            logger.info(f"[DiffDock] 使用 GPU 加速: {self.device}, batch_size={batch_size}")

        if no_final_step_noise:
            cmd.append("--no_final_step_noise")

        return cmd

    def _build_env(self) -> Dict[str, str]:
        """
        构建 DiffDock 子进程环境。
        DiffDock 原始 inference.py 不暴露 --device 参数，因此通过 CUDA_VISIBLE_DEVICES
        绑定物理 GPU；脚本内部仍会看到 cuda:0。
        """
        env = os.environ.copy()
        if self.device.startswith("cuda:"):
            try:
                physical_idx = self.device.split(":", 1)[1]
                env["CUDA_VISIBLE_DEVICES"] = physical_idx
            except Exception:
                pass
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def _parse_output(self, out_dir: str, max_poses: int = 10) -> List[DiffDockPose]:
        """
        解析 DiffDock 输出目录。
        DiffDock 输出结构：
        out_dir/
          complex_0/
            rank1.sdf
            rank2.sdf
            ...
            rank1_confidence-1.23.sdf (或类似命名)
        """
        poses = []
        complex_dir = Path(out_dir)

        # 找到包含输出的子目录
        for subdir in sorted(complex_dir.iterdir()):
            if subdir.is_dir():
                complex_dir = subdir
                break

        # 收集所有 SDF 文件
        # 优先匹配带置信度后缀的文件（rank1_confidence-1.64.sdf），
        # 避免与纯 rank1.sdf 主文件重复计数同一构象。
        sdf_files = sorted(complex_dir.glob("rank*_confidence*.sdf"))
        if not sdf_files:
            sdf_files = sorted(complex_dir.glob("rank*.sdf"))
        if not sdf_files:
            # 备用：收集任何 SDF 文件
            sdf_files = sorted(complex_dir.glob("*.sdf"))

        for i, sdf_file in enumerate(sdf_files[:max_poses]):
            try:
                sdf_content = sdf_file.read_text(encoding="utf-8")

                # 从文件名解析置信度
                confidence = self._extract_confidence(sdf_file.stem)

                poses.append(DiffDockPose(
                    rank=i + 1,
                    confidence=confidence,
                    sdf_content=sdf_content,
                ))
            except Exception as e:
                logger.warning(f"解析 DiffDock 输出文件 {sdf_file} 失败: {e}")

        # 按置信度降序排列（越高越好）
        poses.sort(key=lambda p: p.confidence, reverse=True)
        for i, pose in enumerate(poses):
            pose.rank = i + 1

        return poses

    def _extract_confidence(self, filename: str) -> float:
        """
        从 DiffDock 输出文件名提取置信度分数。
        文件名格式通常为: rank1_confidence-1.23.sdf 或 rank1_confidence0.85.sdf

        修复 P6：原正则 [_-]? 会将负号本身当作分隔符吞掉，
        导致 confidence-1.23 被错误解析为 1.23（丢失负号）。
        改为只允许下划线作可选分隔符，让 ([-]?\\d+...) 独立捕获负号。
        """
        import re
        # 只允许可选下划线作分隔符，避免 `-` 被当成分隔符消耗掉
        match = re.search(r'confidence_?([-]?\d+\.?\d*)', filename)
        if match:
            return float(match.group(1))

        # 备用方案：从排名推断默认置信度（排名越高越好）
        match = re.search(r'rank(\d+)', filename)
        if match:
            rank = int(match.group(1))
            # 排名 1 → 0.0（DiffDock 置信度的中位数），排名越低越差
            return 0.0 - (rank - 1) * 0.3

        return -5.0  # 无法解析时给最低置信度，避免误判


    def get_status(self) -> Dict[str, Any]:
        """返回 DiffDock 引擎的状态信息"""
        return {
            "available": self.is_available,
            "path": self.diffdock_path,
            "device": self.device,
            "model_version": "DiffDock-L",
            "message": "DiffDock AI 引擎就绪" if self.is_available
                       else "DiffDock 未安装。需要: torch_geometric + e3nn + DiffDock 仓库",
        }
