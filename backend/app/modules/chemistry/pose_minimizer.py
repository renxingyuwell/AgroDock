# -*- coding: utf-8 -*-
"""
对接构象后处理能量最小化模块

对对接后的构象进行局部能量最小化，去除不合理构象，提升结果准确性。
"""

import logging
from typing import List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class MinimizedPose:
    """能量最小化后的构象"""
    original_mode: int
    minimized: bool  # 是否成功最小化
    energy_before: Optional[float] = None  # 最小化前能量
    energy_after: Optional[float] = None  # 最小化后能量
    energy_change: Optional[float] = None  # 能量变化
    is_valid: bool = True  # 构象是否合理（无异常键长、原子重叠等）


class PoseMinimizer:
    """对接构象能量最小化器"""
    # minimize_pose 和 _validate_conformation 已移除（死代码）
    # 实际对接流程使用 minimize_complex_in_pocket (Smina 引擎原位弛豫)
    
    @staticmethod
    def _update_mol_coords_from_pdbqt(template_mol: Chem.Mol, pdbqt_content: str) -> Optional[Chem.Mol]:
        """Return a fully mapped pose; do not greedily match remaining atoms."""
        from app.modules.preparation.ligand_reconstruction import reconstruct_ligand
        mol, audit = reconstruct_ligand(pdbqt_content, template_mol)
        if mol is None:
            logger.warning("Post-minimization chemical reconstruction unavailable: %s", audit['reason'])
        return mol

    @staticmethod
    def minimize_poses(
        poses: List[Any],  # List[DockingPose]
        template_mol: Optional[Chem.Mol] = None,
        force_field: str = 'MMFF94',
    ) -> List[MinimizedPose]:
        """
        对多个对接构象进行能量最小化
        
        Args:
            poses: 对接构象列表
            template_mol: 模板分子对象（用于更新坐标）
            force_field: 使用的力场
            
        Returns:
            最小化结果列表
        """
        if not RDKIT_AVAILABLE or not poses:
            return []
        
        if template_mol is None:
            logger.warning("未提供模板分子，跳过能量最小化")
            return []
        
        results = []
        
        for pose in poses:
            minimized_result = PoseMinimizer.minimize_pose(
                mol=template_mol,
                pose_pdbqt=pose.pdbqt_content,
                force_field=force_field,
            )
            
            if minimized_result:
                minimized_result.original_mode = pose.mode
                results.append(minimized_result)
                logger.debug(f"构象 {pose.mode} 最小化完成: 能量变化 = {minimized_result.energy_change:.2f} kcal/mol" if minimized_result.energy_change else f"构象 {pose.mode} 最小化完成")
            else:
                # 即使最小化失败，也记录为未最小化但可能仍然有效
                results.append(MinimizedPose(
                    original_mode=pose.mode,
                    minimized=False,
                    is_valid=True,  # 假设原始构象是有效的
                ))
        
        logger.info(f"完成 {len(results)} 个构象的能量最小化，成功 {sum(1 for r in results if r.minimized)} 个")
        return results

    @staticmethod
    def minimize_complex_in_pocket(
        receptor_pdbqt: str,
        pose_pdbqt_content: str,
        work_dir: str,
        pose_id: str = "pose",
    ) -> Optional[tuple]:
        """
        真实的复合物原位全局弛豫 (In-Pocket Smina/Vina Relaxation)
        使用外部引擎 (Smina/Vina) 对配体进行受体口袋内的局部能量最小化。
        如果具备 smina，甚至可以自动将周围 5A 的残基设为柔性并一起松弛。
        
        Args:
            receptor_pdbqt: 受体 PDBQT 文件路径
            pose_pdbqt_content: 待弛豫的配体构象文本
            work_dir: 临时工作目录
            pose_id: 构象标识符
            
        Returns:
            (弛豫后的 PDBQT 文本, 弛豫后亲和力 kcal/mol 或 None)，失败返回 None
        """
        import os
        import shutil
        import subprocess
        import re
        
        # 写入临时文件
        temp_lig = os.path.join(work_dir, f"temp_{pose_id}_in.pdbqt")
        temp_out = os.path.join(work_dir, f"temp_{pose_id}_out.pdbqt")
        
        with open(temp_lig, "w") as f:
            f.write(pose_pdbqt_content)
            
        # 检测工具
        smina_exe = shutil.which('smina') or shutil.which('smina.exe')
        vina_exe = shutil.which('vina') or shutil.which('vina.exe')
        
        cmd = []
        is_smina = False
        
        if smina_exe:
            # Smina 的特权：--minimize 和 --flexdist_ligand
            cmd = [
                smina_exe,
                "--receptor", receptor_pdbqt,
                "--ligand", temp_lig,
                "--out", temp_out,
                "--minimize", 
                "--flexdist_ligand", "5.0"  # 核心物理释放：允许 5A 内侧链自由调整
            ]
            is_smina = True
        elif vina_exe:
            # Vina 只能做配体的 local optimization
            cmd = [
                vina_exe,
                "--receptor", receptor_pdbqt,
                "--ligand", temp_lig,
                "--out", temp_out,
                "--local_only"
            ]
        else:
            logger.warning("未找到 smina 或 vina，跳过 In-Pocket 弛豫")
            return None
            
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode == 0 and os.path.exists(temp_out):
                with open(temp_out, "r") as f:
                    lines = f.readlines()
                
                # 解析弛豫后的亲和力（从 REMARK VINA RESULT 行提取）
                # 格式: "REMARK VINA RESULT:    -8.5      0.000      0.000"
                relaxed_affinity = None
                for line in lines:
                    if 'VINA RESULT' in line or 'minimizedAffinity' in line:
                        try:
                            # 匹配数字（含负号和小数点）
                            numbers = re.findall(r'[-+]?\d+\.?\d*', line)
                            if numbers:
                                relaxed_affinity = float(numbers[0])
                        except (ValueError, IndexError):
                            pass
                
                # 极其关键的清理：Smina 的 --flexdist_ligand 必定会把柔性受体残基夹杂输出
                # 如果不将它们滤除，随后的提取算法会把蛋白原子坐标强行塞入配体，造成扭曲炸裂。
                ligand_only_lines = []
                in_flex = False
                for line in lines:
                    if line.startswith("BEGIN_RES"):
                        in_flex = True
                        continue
                    if line.startswith("END_RES"):
                        in_flex = False
                        continue
                    if not in_flex:
                        ligand_only_lines.append(line)
                        
                relaxed_content = "".join(ligand_only_lines)
                logger.debug(f"复合物弛豫成功 ({'Smina' if is_smina else 'Vina'})"
                             f"，弛豫后亲和力: {relaxed_affinity} kcal/mol")
                return (relaxed_content, relaxed_affinity)
            else:
                logger.debug(f"弛豫失败: {result.stderr}")
                return None
        except Exception as e:
            logger.debug(f"弛豫异常: {e}")
            return None





















