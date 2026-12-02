import os
import subprocess
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

class ReceptorPreprocessor:
    """
    高级受体预处理模块
    具备后向兼容性：如果检测不到 pdb2pqr 环境，将安全回退原版输出，确保现有系统绝对不崩溃。
    """
    
    @staticmethod
    def _is_tool_installed(tool_name: str) -> bool:
        """检查命令行工具是否在环境中可用（含当前 Python 与 AgroDock bin 探测）"""
        from app.core.runtime_paths import resolve_binary
        return resolve_binary([tool_name]) is not None

    @staticmethod
    def has_metal_coordination(input_pdb_path: str) -> bool:
        """检测 PDB 是否含常见金属离子（用于金属配位保护决策）。"""
        metals = {"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI", "CD"}
        try:
            with open(input_pdb_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith("HETATM") or line.startswith("ATOM"):
                        res_name = line[17:20].strip().upper()
                        if res_name in metals:
                            return True
        except Exception:
            pass
        return False

    @classmethod
    def prepare_receptor_protonation(cls, input_pdb_path: str, output_pdb_path: str, ph: float = 7.4) -> Tuple[bool, str]:
        """
        基于 PROPKA 的精准质子化加氢
        :param input_pdb_path: 原始 PDB 文件路径
        :param output_pdb_path: 修复后的 PDB 文件路径
        :param ph: 生理 pH 设置
        :return: (是否成功执行强质子化, 最终使用的 pdb 路径)
        """
        if not os.path.exists(input_pdb_path):
            logger.error(f"[ReceptorPrep] 找不到输入文件: {input_pdb_path}")
            return False, input_pdb_path

        # I-4 金属配位保护 (Metal Coordination Protection)
        # 检测是否包含常见金属离子。如果包含，PROPKA/PDB2PQR 通常会因为缺乏金属力场参数
        # 而强行质子化周围的 HIS/ASP/CYS 配位原子，从而彻底破坏活性口袋。
        # 因此，若检测到金属，我们主动跳过 pdb2pqr，进入安全回退模式，交由下游的 
        # PDBFixer (具有几何配位识别能力) 或 Vina (内置金属原子势) 自动处理。
        if cls.has_metal_coordination(input_pdb_path):
            logger.info(f"[ReceptorPrep] [I-4 保护] 检测到金属离子(如Zn/Mg)。为防 PROPKA 破坏配位场，跳过强质子化。")
            return False, input_pdb_path

        # 策略 1: 尝试使用 pdb2pqr 
        # (conda install -c conda-forge pdb2pqr 或 pip install pdb2pqr)
        # Note: pdb2pqr 相比老旧 MGLTools 强在对 HIS, ASP, GLU 的准确 pKa 判断
        
        has_pdb2pqr = cls._is_tool_installed('pdb2pqr')
        if has_pdb2pqr:
            try:
                from app.core.runtime_paths import resolve_binary
                pdb2pqr_path = resolve_binary(["pdb2pqr"])
                if pdb2pqr_path is None:
                    logger.warning("[ReceptorPrep] pdb2pqr 可探测但无法定位可执行文件")
                    return False, input_pdb_path
                logger.info(f"[ReceptorPrep] 检测到 pdb2pqr，开始在 pH {ph} 下进行严格受体质子化...")
                # PDB2PQR 命令构建: 使用 AMBER 力场，PROPKA 计算 pKa，保留链 ID，输出改过的 PDB 格式
                # 注意：pdb2pqr 3.x 语法已变革，使用 --titration-state-method 和 --pdb-output
                pqr_output = output_pdb_path.replace(".pdb", ".pqr")
                cmd = [
                    pdb2pqr_path,
                    "--titration-state-method=propka",
                    f"--with-ph={ph}",
                    "--ff=AMBER",
                    "--keep-chain",
                    "--whitespace",
                    f"--pdb-output={output_pdb_path}",
                    input_pdb_path,
                    pqr_output
                ]
                
                result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                
                if result.returncode == 0 and os.path.exists(output_pdb_path):
                    logger.info(f"[ReceptorPrep] pdb2pqr 质子化成功，输出至 `{output_pdb_path}`")
                    return True, output_pdb_path
                else:
                    logger.warning(f"[ReceptorPrep] pdb2pqr 执行报警告或失败: {result.stderr}。将平滑退降。")
            except Exception as e:
                logger.error(f"[ReceptorPrep] pdb2pqr 处理异常: {e}")

        # 如果没有安装或失败，执行安全的回退策略 (Fallback)
        # 直接使用输入文件，把对接主流程交给后续标准的 MGLTools (prepare_receptor4.py)
        # 这确保了在当前用户的 Windows 环境下绝对不崩溃
        logger.info(f"[ReceptorPrep] 使用兼容性回退机制，跳过高级 pKa 质子化阶段。")
        return False, input_pdb_path
