import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional
import shutil

import logging

logger = logging.getLogger(__name__)

class GninaScorer:
    """
    GNINA CNN 打分与构象优化封装器。
    要求系统环境中存在 gnina 可执行文件（基于配置项或系统 PATH）。
    单分子对接场景下，GNINA 主要用于:
    1. 计算 CNN 亲配力 (pKd) 与 CNN 位姿打分。
    2. 如果开启 refinement，进行细粒度的 CNN 能量优化。
    """
    
    def __init__(self, gnina_path: Optional[str] = None):
        # 允许传入自定义路径，优先读取配置中的 GNINA_PATH，最后寻找 PATH
        self.gnina_path = gnina_path or os.getenv("GNINA_PATH", "gnina")
        self.is_available = self._check_availability()
        
    def _check_availability(self) -> bool:
        """检查 GNINA 引擎是否可用"""
        try:
            exe_path = (
                shutil.which(self.gnina_path) or
                shutil.which('/usr/local/bin/gnina')
            )
            if not exe_path and os.path.exists(self.gnina_path):
                exe_path = self.gnina_path

            if not exe_path:
                return False

            self.gnina_path = exe_path  # 更新为实际路径

            # 尝试运行 gnina --version（比 --help 更快）
            from app.core.runtime_paths import build_runtime_env
            result = subprocess.run(
                [exe_path, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                env=build_runtime_env(dict(os.environ))
            )
            return result.returncode == 0 or "gnina" in (result.stdout + result.stderr).lower()
        except Exception as e:
            logger.debug(f"GNINA 检查失败: {e}")
            return False

    def score_and_refine(self, 
                         receptor_path: str, 
                         ligand_pdbqt_content: str, 
                         do_refinement: bool = False,
                         cnn_scoring: str = "rescore") -> Dict[str, Any]:
        """
        利用 GNINA 对输入构象进行重打分或优化。
        
        Args:
            receptor_path: 受体文件路径 (PDB或PDBQT)
            ligand_pdbqt_content: 配体 3D PDBQT 字符串
            do_refinement: 是否让 GNINA 用 CNN 针对该姿势执行 minimize（非常耗时但更精准）
            cnn_scoring: options: 'none', 'rescore', 'refinement' (与命令行对应)
            
        Returns:
            Dict: {
                'cnn_pose_score': float, # 位姿好坏的概率 [0, 1]
                'cnn_affinity': float,   # CNN 预测亲和力 pKd
                'vinardo_affinity': float, # 经典的 Vina/Vinardo 分数
                'refined_pdbqt': str     # 如果进行了 refinement，则返回优化后的构象
            }
        """
        if not self.is_available:
            logger.warning("GNINA 不可用，返回默认空结果。")
            return {
                'cnn_pose_score': 0.0,
                'cnn_affinity': 0.0,
                'vinardo_affinity': 0.0,
                'refined_pdbqt': ligand_pdbqt_content
            }
            
        temp_ligand = None
        temp_out = None
        
        try:
            # 写入临时文件。GNINA 的 --score_only 不接受 Vina 多模型输出中的
            # MODEL/ENDMDL 包装；这里只传入单个配体构象的合法 PDBQT 块。
            sanitized_ligand = self._sanitize_ligand_pdbqt(ligand_pdbqt_content)
            temp_ligand = tempfile.NamedTemporaryFile(mode='w', suffix='.pdbqt', delete=False, encoding='utf-8')
            temp_ligand.write(sanitized_ligand)
            temp_ligand.close()
            
            temp_out = tempfile.NamedTemporaryFile(mode='r', suffix='.pdbqt', delete=False, encoding='utf-8')
            temp_out.close()
            
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()

            cmd = [
                self.gnina_path,
                "-r", receptor_path,
                "-l", temp_ligand.name,
                "--score_only" if not do_refinement else "--local_only",
                "--cnn_scoring", cnn_scoring,
                "--out", temp_out.name,
                # gnina 自动使用 GPU（CUDA 可用时），无需 --gpu / --cpu 标志
            ]

            
            # 全口袋自由采样时可移除 --score_only / --local_only 标志以执行完整构象搜索
            
            logger.info(f"正在启动 GNINA 进行重评: {' '.join(cmd)}")
            
            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                timeout=600  # CPU 下单分子 refine 可能需数分钟，给 10 分钟裕量
            )
            
            if process.returncode != 0:
                logger.error(f"GNINA 执行失败: {process.stderr}")
                raise RuntimeError(f"GNINA error: {process.stderr}")
            
            # 解析输出，GNINA 类似 Vina，但在 REMARK 会写入 CNN_score / CNN_affinity
            refined_pdbqt = sanitized_ligand
            if os.path.exists(temp_out.name) and os.path.getsize(temp_out.name) > 0:
                with open(temp_out.name, 'r', encoding='utf-8') as f:
                    refined_pdbqt = f.read()

            parsed_res = self._parse_gnina_pdbqt(refined_pdbqt)
            parsed_res['refined_pdbqt'] = refined_pdbqt
            
            logger.info(f"GNINA 分数已提取：CNN Pose={parsed_res['cnn_pose_score']:.3f}, CNN pKd={parsed_res['cnn_affinity']:.2f}")
            return parsed_res

        except subprocess.TimeoutExpired:
            logger.error("GNINA 运行超时！放弃本次重打分。")
            return {'cnn_pose_score': 0.0, 'cnn_affinity': 0.0, 'vinardo_affinity': 0.0, 'refined_pdbqt': ligand_pdbqt_content}
        except Exception as e:
            logger.error(f"GNINA 打分模块异常: {e}")
            return {'cnn_pose_score': 0.0, 'cnn_affinity': 0.0, 'vinardo_affinity': 0.0, 'refined_pdbqt': ligand_pdbqt_content}
        finally:
            # 清理临时文件
            for t_file in [temp_ligand, temp_out]:
                if t_file and os.path.exists(t_file.name):
                    try:
                        os.remove(t_file.name)
                    except:
                        pass

    @staticmethod
    def _sanitize_ligand_pdbqt(pdbqt_content: str) -> str:
        """
        规范化传给 GNINA 的配体 PDBQT。

        Vina/GNINA 的对接输出常包含多模型包装（MODEL/ENDMDL）。GNINA 在
        --score_only 读取配体时会把 ENDMDL 视为非法 tag，因此这里提取第一个
        模型并移除这些包装行，保留 REMARK/ROOT/BRANCH/ATOM/TORSDOF 等 PDBQT
        内容。
        """
        lines = pdbqt_content.splitlines()
        selected_lines = []
        in_first_model = False
        saw_model = False

        for line in lines:
            tag = line.strip().split(maxsplit=1)[0] if line.strip() else ""
            if tag == "MODEL":
                if saw_model:
                    break
                saw_model = True
                in_first_model = True
                continue
            if tag == "ENDMDL":
                if saw_model:
                    break
                continue
            if saw_model and not in_first_model:
                continue
            selected_lines.append(line)

        sanitized = "\n".join(selected_lines).strip()
        if sanitized:
            return sanitized + "\n"
        return pdbqt_content

    def _parse_gnina_pdbqt(self, pdbqt_content: str) -> Dict[str, float]:
        """
        从 GNINA 的输出 PDBQT 中的 REMARK 段解析各项分数。
        示例:
        REMARK VINA RESULT:     -8.1     0.000     0.000
        REMARK CNN score: 0.981  CNN affinity: 7.23
        REMARK CNNscore 0.981
        REMARK CNNaffinity 7.23
        """
        cnn_pose_score = 0.0
        cnn_affinity = 0.0
        vina_score = 0.0
        
        for line in pdbqt_content.split('\n'):
            line = line.strip()
            if line.startswith("REMARK CNN score:"):
                # REMARK CNN score: 0.98565  CNN affinity: 6.78
                parts = line.split()
                try:
                    cnn_pose_score = float(parts[3])
                    cnn_affinity = float(parts[6])
                except:
                    pass
            elif line.startswith("REMARK CNNscore"):
                parts = line.split()
                try:
                    cnn_pose_score = float(parts[2])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("REMARK CNNaffinity"):
                parts = line.split()
                try:
                    cnn_affinity = float(parts[2])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        vina_score = float(parts[3])
                    except:
                        pass
                        
        return {
            'cnn_pose_score': cnn_pose_score,
            'cnn_affinity': cnn_affinity,
            'vinardo_affinity': vina_score
        }
