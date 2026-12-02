"""
P2Rank 口袋预测服务

P2Rank 是一个基于机器学习的蛋白质结合位点预测工具，
比纯几何方法（如 Pocketeer）具有更高的准确性。

使用前需要：
1. 安装 Java 8+
2. 下载 p2rank 发行版到 backend/tools/p2rank/
"""

import subprocess
import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import csv
import hashlib
import json
import math
import time

logger = logging.getLogger(__name__)

import platform
from app.core.runtime_paths import get_agrodock_home, get_agrodock_root, resolve_binary

_p2rank_entry_name = "prank.bat" if platform.system() == "Windows" else "prank"
_resolved_p2rank = resolve_binary(
    [_p2rank_entry_name],
    env_vars=("AGRODOCK_P2RANK_BIN",),
    extra_paths=(
        get_agrodock_home() / "external/p2rank_2.5.1" / _p2rank_entry_name,
        get_agrodock_root() / "external/p2rank_2.5.1" / _p2rank_entry_name,
        Path(__file__).parent.parent.parent / "tools/p2rank" / _p2rank_entry_name,
    ),
)
if _resolved_p2rank:
    P2RANK_SCRIPT = Path(_resolved_p2rank)
    P2RANK_DIR = P2RANK_SCRIPT.parent
else:
    P2RANK_DIR = get_agrodock_home() / "external/p2rank_2.5.1"
    P2RANK_SCRIPT = P2RANK_DIR / _p2rank_entry_name

# Java 可执行文件路径（自动检测）
JAVA_PATH: Optional[str] = None


def find_java_executable() -> Optional[str]:
    """
    自动查找 Java 可执行文件路径
    
    检测顺序:
    1. 系统 PATH 中的 java
    2. Eclipse Adoptium 安装路径
    3. Oracle JDK 安装路径
    4. 其他常见路径
    """
    global JAVA_PATH
    
    if JAVA_PATH and JAVA_PATH != "java":
        return JAVA_PATH
    
    import platform
    
    # Windows: 首先在已知安装位置搜索（更可靠）
    if platform.system() == "Windows":
        search_paths = [
            Path("C:/Program Files/Eclipse Adoptium"),
            Path("C:/Program Files/Java"),
            Path("C:/Program Files (x86)/Java"),
            Path(os.environ.get("LOCALAPPDATA", "") + "/Programs/Eclipse Adoptium"),
        ]
        
        for base_path in search_paths:
            if not base_path.exists():
                continue
            
            # 查找 java.exe
            try:
                for java_exe in base_path.rglob("java.exe"):
                    if "bin" in str(java_exe):
                        # 验证这是有效的 java
                        try:
                            result = subprocess.run(
                                [str(java_exe), "-version"],
                                capture_output=True,
                                text=True,
                                timeout=5
                            )
                            if result.returncode == 0:
                                JAVA_PATH = str(java_exe)
                                logger.info(f"找到 Java: {JAVA_PATH}")
                                return JAVA_PATH
                        except Exception:
                            continue
            except Exception as e:
                logger.debug(f"搜索 {base_path} 失败: {e}")
                continue
    
    # 最后尝试 PATH 中的 java（备用方案）
    try:
        result = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # 尝试获取完整路径
            where_result = subprocess.run(
                ["where", "java"] if platform.system() == "Windows" else ["which", "java"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if where_result.returncode == 0 and where_result.stdout.strip():
                JAVA_PATH = where_result.stdout.strip().split('\n')[0]
                logger.info(f"从 PATH 找到 Java: {JAVA_PATH}")
                return JAVA_PATH
            # 如果无法获取完整路径，返回 "java"
            JAVA_PATH = "java"
            return JAVA_PATH
    except Exception:
        pass
    
    # Linux/Mac 路径（仅在非 Windows 系统上执行）
    if platform.system() != "Windows":
        linux_paths = [
            "/usr/bin/java",
            "/usr/local/bin/java",
            "/opt/java/bin/java",
        ]
        for java_path in linux_paths:
            if Path(java_path).exists():
                JAVA_PATH = java_path
                return JAVA_PATH
    
    return None


class P2RankService:
    """P2Rank 口袋预测服务"""
    
    _java_available: Optional[bool] = None
    _java_version: Optional[str] = None
    _java_path: Optional[str] = None
    _p2rank_status: Optional[Dict[str, Any]] = None
    
    @staticmethod
    def check_java_version() -> Dict[str, Any]:
        """
        检查 Java 版本（自动检测 Java 安装路径）
        
        Returns:
            包含 java_available, version, message, java_path 的字典
        """
        # 首先尝试自动查找 Java
        java_exe = find_java_executable()
        
        if not java_exe:
            return {
                "java_available": False,
                "version": None,
                "java_path": None,
                "message": "Java 未安装，请从 https://adoptium.net/ 下载安装 Java 8+"
            }
        
        try:
            result = subprocess.run(
                [java_exe, "-version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            # Java 版本信息通常在 stderr 中
            output = result.stderr or result.stdout
            
            if result.returncode != 0:
                return {
                    "java_available": False,
                    "version": None,
                    "java_path": java_exe,
                    "message": "Java 检测失败"
                }
            
            # 解析版本号 (格式如: openjdk version "11.0.2" 或 java version "1.8.0_392")
            import re
            version_match = re.search(r'version "([^"]+)"', output)
            if version_match:
                version = version_match.group(1)
                # 检查版本是否 >= 8
                major_version = version.split('.')[0]
                if major_version == '1':
                    # 旧版本格式 1.8.x
                    major_version = version.split('.')[1]
                
                try:
                    if int(major_version) >= 8:
                        P2RankService._java_available = True
                        P2RankService._java_version = version
                        P2RankService._java_path = java_exe
                        return {
                            "java_available": True,
                            "version": version,
                            "java_path": java_exe,
                            "message": f"Java {version} 已安装"
                        }
                    else:
                        return {
                            "java_available": False,
                            "version": version,
                            "java_path": java_exe,
                            "message": f"Java 版本 {version} 过低，需要 Java 8+"
                        }
                except ValueError:
                    pass
            
            return {
                "java_available": True,
                "version": "unknown",
                "java_path": java_exe,
                "message": "Java 已安装（版本未知）"
            }
            
        except Exception as e:
            return {
                "java_available": False,
                "version": None,
                "java_path": java_exe,
                "message": f"检查 Java 失败: {e}"
            }
    
    @staticmethod
    def ensure_p2rank_ready(auto_download: bool = True) -> Dict[str, Any]:
        """
        确保 P2Rank 准备就绪（自动下载如果缺失）
        
        Args:
            auto_download: 是否自动下载 P2Rank
            
        Returns:
            状态信息字典
        """
        status = {
            "ready": False,
            "java_status": None,
            "p2rank_installed": False,
            "message": "",
            "actions_taken": []
        }
        
        # 1. 检查 Java
        java_info = P2RankService.check_java_version()
        status["java_status"] = java_info
        
        if not java_info["java_available"]:
            status["message"] = java_info["message"]
            P2RankService._p2rank_status = status
            return status
        
        status["actions_taken"].append(f"Java {java_info.get('version', 'unknown')} 已检测")
        
        # 2. 检查 P2Rank 脚本
        if P2RANK_SCRIPT.exists():
            status["p2rank_installed"] = True
            status["actions_taken"].append("P2Rank 已安装")
        elif auto_download:
            logger.info("P2Rank 未安装，开始自动下载...")
            status["actions_taken"].append("P2Rank 未安装，正在自动下载...")
            
            if P2RankService.download_p2rank():
                status["p2rank_installed"] = True
                status["actions_taken"].append("P2Rank 下载成功")
            else:
                status["message"] = "P2Rank 自动下载失败，请手动下载"
                P2RankService._p2rank_status = status
                return status
        else:
            status["message"] = "P2Rank 未安装"
            P2RankService._p2rank_status = status
            return status
        
        # 3. 最终验证
        if P2RankService.is_available():
            status["ready"] = True
            status["message"] = "P2Rank 已就绪"
        else:
            status["message"] = "P2Rank 验证失败"
        
        P2RankService._p2rank_status = status
        return status
    
    @staticmethod
    def get_status() -> Dict[str, Any]:
        """获取当前 P2Rank 状态"""
        if P2RankService._p2rank_status is None:
            return P2RankService.ensure_p2rank_ready(auto_download=False)
        return P2RankService._p2rank_status
    
    @staticmethod
    def is_available() -> bool:
        """检查 P2Rank 是否可用"""
        # 检查脚本文件
        if not P2RANK_SCRIPT.exists():
            logger.warning(f"P2Rank 脚本不存在: {P2RANK_SCRIPT}")
            return False
        
        # 检查 Java（使用缓存或自动检测）
        if P2RankService._java_available is not None:
            return P2RankService._java_available
        
        java_exe = find_java_executable()
        if not java_exe:
            logger.warning("Java 不可用")
            P2RankService._java_available = False
            return False
        
        P2RankService._java_available = True
        P2RankService._java_path = java_exe
        return True
    
    @staticmethod
    def predict_pockets(
        pdb_path: str,
        output_dir: Optional[str] = None,
        threads: int = 4
    ) -> Dict[str, Any]:
        """
        使用 P2Rank 预测蛋白质口袋
        
        Args:
            pdb_path: PDB 文件路径
            output_dir: 输出目录（默认为 PDB 文件同目录下的 p2rank_output）
            threads: 使用的线程数
            
        Returns:
            包含预测结果的字典
        """
        pdb_path = Path(pdb_path).resolve()
        if not pdb_path.exists():
            raise FileNotFoundError(f"PDB 文件不存在: {pdb_path}")
        
        if output_dir is None:
            output_dir = pdb_path.parent / "p2rank_output"
        else:
            output_dir = Path(output_dir).resolve()
        
        output_dir.mkdir(parents=True, exist_ok=True)
        import tempfile
        output_dir = Path(tempfile.mkdtemp(prefix="prediction_", dir=output_dir))
        
        # 获取 Java 可执行文件路径
        java_exe = P2RankService._java_path or find_java_executable()
        if not java_exe:
            return {
                "success": False,
                "error": "Java 不可用",
                "pockets": []
            }
        
        # 构建 P2Rank 命令（使用 prank.bat/prank 脚本）
        cmd = [
            str(P2RANK_SCRIPT),
            "predict",
            "-f", str(pdb_path),
            "-o", str(output_dir),
            "-threads", str(threads)
        ]
        
        logger.info(f"运行 P2Rank: {' '.join(cmd)}")
        
        # 设置环境变量，确保 prank.bat 能找到 Java
        env = os.environ.copy()
        # 从 java_exe 路径推断 JAVA_HOME（java.exe 在 bin 目录下）
        if java_exe and java_exe != "java":
            java_home = str(Path(java_exe).parent.parent)
            env["JAVA_HOME"] = java_home
            logger.info(f"设置 JAVA_HOME={java_home}")
        elif "JAVA_HOME" not in env:
            # 尝试从已检测的路径获取
            detected_java = find_java_executable()
            if detected_java and detected_java != "java":
                java_home = str(Path(detected_java).parent.parent)
                env["JAVA_HOME"] = java_home
                logger.info(f"从检测结果设置 JAVA_HOME={java_home}")
        
        logger.info(f"工作目录: {P2RANK_DIR}")
        logger.info(f"JAVA_HOME: {env.get('JAVA_HOME', '未设置')}")
        
        started = time.time()
        provenance = {
            "input_path": str(pdb_path), "input_sha256": hashlib.sha256(pdb_path.read_bytes()).hexdigest(),
            "command": cmd, "cwd": str(P2RANK_DIR), "java_path": java_exe,
            "script_sha256": hashlib.sha256(P2RANK_SCRIPT.read_bytes()).hexdigest(),
            "jar_sha256": hashlib.sha256((P2RANK_DIR / "bin/p2rank.jar").read_bytes()).hexdigest(),
            "status": "running", "started_unix": started,
        }
        audit_path = output_dir / "execution.json"
        def save_audit(status, **details):
            provenance.update(status=status, elapsed_seconds=time.time() - started, **details)
            audit_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        save_audit("running")
        try:
            import platform as _platform
            use_shell = _platform.system() == "Windows"
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,  # 5分钟超时
                cwd=str(P2RANK_DIR),
                env=env,
                shell=use_shell  # Windows 需要 shell=True 执行 .bat 文件，Linux 不需要
            )
            
            (output_dir / "stdout.log").write_text(result.stdout or "", encoding="utf-8")
            (output_dir / "stderr.log").write_text(result.stderr or "", encoding="utf-8")
            save_audit("completed" if result.returncode == 0 else "failed", returncode=result.returncode,
                       artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in output_dir.glob("*.csv")})
            logger.info(f"P2Rank 输出: {result.stdout[:500] if result.stdout else ''}")
            if result.stderr:
                logger.info(f"P2Rank 日志: {result.stderr[:500]}")
            
            if result.returncode != 0:
                return {"success": False, "pockets": [], "error": f"p2rank_exit_{result.returncode}", "output_dir": str(output_dir)}
            # 解析本次输入对应的结果
            pockets = P2RankService._parse_predictions(output_dir, pdb_path.name)
            
            if not pockets:
                # N01/S03: a normal empty P2Rank output triggers exactly one
                # PUResNetV2 CPU top-1 fallback; failure here means declared
                # no-site (never a pocket-engine tournament).
                from app.modules.preparation.puresnet_fallback import puresnet_top1_site
                logger.warning("P2Rank 无口袋输出（returncode=%s），触发一次性 PUResNetV2 CPU 后备", result.returncode)
                fallback = puresnet_top1_site(str(pdb_path))
                if fallback:
                    save_audit("puresnet_fallback_used", center=fallback["center"])
                    return {"success": True, "pockets": [fallback],
                            "output_dir": str(output_dir), "provenance": provenance,
                            "fallback": "puresnet_cpu_fallback"}
                logger.error("PUResNetV2 后备也未找到位点：声明无位点（no-site）")
                return {
                    "success": False,
                    "error": f"no_site_declared (p2rank empty, puresnet fallback empty) (returncode={result.returncode})",
                    "pockets": []
                }

            # 【深度证据】附加残基级结合位点证据（residues.csv）
            try:
                from app.services.pocket_cross_validation import enrich_p2rank_pockets
                residues_file = P2RankService._result_file(output_dir, pdb_path.name, "residues")
                if residues_file:
                    pockets = enrich_p2rank_pockets(pockets, residues_file)
            except Exception as _res_e:
                logger.debug(f"[Pocket] 残基证据附加失败（不影响主结果）: {_res_e}")
            
            return {
                "success": True,
                "pockets": pockets,
                "output_dir": str(output_dir),
                "provenance": provenance,
            }
            
        except subprocess.TimeoutExpired as exc:
            for name, data in [("stdout", exc.stdout), ("stderr", exc.stderr)]:
                (output_dir / f"{name}.log").write_text(data.decode(errors="replace") if isinstance(data, bytes) else data or "", encoding="utf-8")
            save_audit("timed_out")
            logger.error("P2Rank 运行超时")
            return {
                "success": False,
                "error": "P2Rank 运行超时（>5分钟）",
                "pockets": []
            }
        except Exception as e:
            save_audit("failed", error=str(e))
            logger.error(f"P2Rank 运行异常: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "pockets": []
            }

    
    @staticmethod
    def _result_file(output_dir: Path, pdb_name: str, kind: str):
        # P2Rank normally includes the input extension. Never read another
        # molecule's output merely because it is first in a shared directory.
        names = {pdb_name, pdb_name + ".pdb"} if not pdb_name.lower().endswith(".pdb") else {pdb_name}
        matches = [Path(output_dir) / f"{name}_{kind}.csv" for name in sorted(names)]
        matches = [path for path in matches if path.is_file()]
        if len(matches) > 1:
            raise ValueError("ambiguous_p2rank_input_identity")
        return matches[0] if matches else None

    @staticmethod
    def _parse_predictions(output_dir: Path, pdb_name: str) -> List[Dict[str, Any]]:
        """
        解析 P2Rank 预测结果
        
        P2Rank 输出文件格式：
        - {pdb_name}_predictions.csv: 口袋预测结果
        - {pdb_name}_residues.csv: 残基级别预测
        """
        predictions_file = P2RankService._result_file(output_dir, pdb_name, "predictions")
        if predictions_file is None:
            logger.warning("No predictions for the requested input: %s", pdb_name)
            return []

        pockets = []
        try:
            with open(predictions_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        # P2Rank CSV 列名和值都有空格，需要去除
                        # 创建去除空格的行数据
                        clean_row = {k.strip(): v.strip() if isinstance(v, str) else v for k, v in row.items()}
                        
                        # P2Rank 输出列: name, rank, score, probability, sas_points, surf_atoms, center_x, center_y, center_z, residue_ids
                        rank = int(clean_row.get("rank", len(pockets) + 1))
                        score = float(clean_row["score"])
                        probability = float(clean_row["probability"])
                        center = [float(clean_row[f"center_{axis}"]) for axis in "xyz"]
                        if not all(math.isfinite(v) for v in [score, probability, *center]):
                            raise ValueError("nonfinite_pocket_prediction")
                        if not 0 <= probability <= 1 or rank < 1:
                            raise ValueError("invalid_pocket_rank_or_probability")
                        
                        pocket = {
                            "pocket_id": rank,
                            "score": score,
                            "probability": probability,
                            "center_x": center[0],
                            "center_y": center[1],
                            "center_z": center[2],
                            # P2Rank 不直接输出尺寸，使用默认值
                            "size_x": 15.0,
                            "size_y": 15.0,
                            "size_z": 15.0,
                            "volume": None,  # Surface-point count is not a cavity volume.
                            "sas_points": int(clean_row["sas_points"]),
                            "box_basis": "fixed_15_angstrom_search_default",
                            "probability_scope": "p2rank_binding_site_classifier",
                            "residue_ids": clean_row.get("residue_ids", ""),
                            "surf_atoms": int(clean_row.get("surf_atoms", 0)),
                            "description": f"P2Rank 口袋 {rank} (概率: {probability:.1%}) (得分: {score:.2f})",
                            "predictor": "p2rank"  # 标识使用的预测工具
                        }
                        pockets.append(pocket)
                        logger.debug(f"解析口袋: {pocket['description']}")
                    except (ValueError, KeyError) as e:
                        logger.warning(f"解析口袋行失败: {e}, row={row}")
                        continue
        except Exception as e:
            logger.error(f"解析 P2Rank 预测文件失败: {e}", exc_info=True)
        
        logger.info(f"P2Rank 解析到 {len(pockets)} 个口袋")
        return pockets
    
    @staticmethod
    def download_p2rank(version: str = "2.5.1") -> bool:
        """
        下载 P2Rank 发行版
        
        Args:
            version: P2Rank 版本号
            
        Returns:
            是否下载成功
        """
        import urllib.request
        import tarfile
        
        # P2Rank 使用 tar.gz 格式
        url = f"https://github.com/rdk/p2rank/releases/download/{version}/p2rank_{version}.tar.gz"
        tar_path = P2RANK_DIR.parent / f"p2rank_{version}.tar.gz"
        
        try:
            P2RANK_DIR.parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"下载 P2Rank {version} 从 {url}")
            urllib.request.urlretrieve(url, tar_path)
            
            logger.info(f"解压到 {P2RANK_DIR}")
            with tarfile.open(tar_path, 'r:gz') as tar_ref:
                tar_ref.extractall(P2RANK_DIR.parent)
            
            # 重命名目录
            extracted_dir = P2RANK_DIR.parent / f"p2rank_{version}"
            if extracted_dir.exists() and not P2RANK_DIR.exists():
                extracted_dir.rename(P2RANK_DIR)
            elif extracted_dir.exists() and P2RANK_DIR.exists():
                # 如果 p2rank 目录已存在，删除后重命名
                import shutil
                shutil.rmtree(P2RANK_DIR)
                extracted_dir.rename(P2RANK_DIR)
            
            # 清理 tar.gz 文件
            tar_path.unlink()
            
            logger.info("P2Rank 下载完成")
            return True
            
        except Exception as e:
            logger.error(f"下载 P2Rank 失败: {e}", exc_info=True)
            return False


def get_pocket_predictor(method: str = "pocketeer"):
    """
    获取口袋预测器
    
    Args:
        method: 预测方法 ("pocketeer" | "p2rank")
        
    Returns:
        (predictor_func, warning_message)
    """
    if method == "p2rank":
        if P2RankService.is_available():
            return P2RankService.predict_pockets, None
        else:
            return None, "P2Rank 不可用，请检查 Java 环境和 p2rank.jar 安装"
    else:
        # 默认使用 Pocketeer
        return None, None  # Pocketeer 在现有代码中处理


# 测试函数
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print(f"P2Rank 脚本路径: {P2RANK_SCRIPT}")
    print(f"P2Rank 可用: {P2RankService.is_available()}")
    
    if not P2RankService.is_available():
        print("尝试下载 P2Rank...")
        P2RankService.download_p2rank()
        print(f"下载后可用: {P2RankService.is_available()}")
