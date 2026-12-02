# -*- coding: utf-8 -*-
"""
多格式导出管理器

支持将对接结果导出为多种格式：PDB、SDF、Mol2、Excel、JSON等。
"""

import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
import json

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

logger = logging.getLogger(__name__)


class ExportManager:
    """多格式导出管理器"""
    
    @staticmethod
    def export_to_pdb(
        poses: List[Any],
        output_path: Path,
        receptor_pdb: Optional[str] = None,
    ) -> bool:
        """
        导出对接构象为PDB格式
        
        Args:
            poses: 对接构象列表
            output_path: 输出文件路径
            receptor_pdb: 受体PDB内容（可选，用于生成复合物）
            
        Returns:
            是否成功
        """
        try:
            with output_path.open("w", encoding="utf-8") as f:
                # 如果提供了受体，先写入受体
                if receptor_pdb:
                    f.write(receptor_pdb)
                    f.write("\n")
                
                # 写入每个构象
                for i, pose in enumerate(poses):
                    f.write(f"MODEL {i + 1}\n")
                    if hasattr(pose, 'pdbqt_content') and pose.pdbqt_content:
                        # 将PDBQT转换为PDB格式（简化版）
                        for line in pose.pdbqt_content.split('\n'):
                            if line.startswith('ATOM') or line.startswith('HETATM'):
                                # 简单的PDBQT到PDB转换（移除原子类型后缀）
                                pdb_line = line[:30] + line[30:54] + "  1.00 20.00           " + line[77:78] + "\n"
                                f.write(pdb_line)
                    f.write("ENDMDL\n")
                
                f.write("END\n")
            
            logger.info(f"已导出 {len(poses)} 个构象到PDB文件: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出PDB失败: {e}", exc_info=True)
            return False
    
    @staticmethod
    def export_to_sdf(
        poses: List[Any],
        output_path: Path,
    ) -> bool:
        """
        导出对接构象为SDF格式
        
        Args:
            poses: 对接构象列表
            output_path: 输出文件路径
            
        Returns:
            是否成功
        """
        if not RDKIT_AVAILABLE:
            logger.error("RDKit 未安装，无法导出SDF格式")
            return False
        
        try:
            with output_path.open("w", encoding="utf-8") as f:
                for i, pose in enumerate(poses):
                    # 优先使用SDF内容
                    if hasattr(pose, 'sdf_content') and pose.sdf_content:
                        f.write(pose.sdf_content)
                        if not pose.sdf_content.endswith('\n'):
                            f.write('\n')
                        f.write("$$$$\n")
                    elif hasattr(pose, 'pdbqt_content') and pose.pdbqt_content:
                        # 从PDBQT转换（需要模板分子，这里简化处理）
                        logger.warning(f"构象 {i+1} 没有SDF内容，跳过")
                        continue
            
            logger.info(f"已导出 {len(poses)} 个构象到SDF文件: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出SDF失败: {e}", exc_info=True)
            return False
    
    @staticmethod
    def export_to_excel(
        poses: List[Any],
        output_path: Path,
        additional_data: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        导出对接结果到Excel格式
        
        Args:
            poses: 对接构象列表
            output_path: 输出文件路径
            additional_data: 额外数据（字典，每个键对应一个工作表）
            
        Returns:
            是否成功
        """
        if not PANDAS_AVAILABLE:
            logger.error("pandas 未安装，无法导出Excel格式")
            return False
        
        try:
            # 准备构象数据
            poses_data = []
            for i, pose in enumerate(poses):
                poses_data.append({
                    "构象编号": i + 1,
                    "模式": getattr(pose, 'mode', i + 1),
                    "结合亲和力 (kcal/mol)": getattr(pose, 'affinity', 0.0),
                    "RMSD下限": getattr(pose, 'rmsd_lb', 0.0),
                    "RMSD上限": getattr(pose, 'rmsd_ub', 0.0),
                })
            
            # 创建Excel写入器
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # 写入构象数据
                df_poses = pd.DataFrame(poses_data)
                df_poses.to_excel(writer, sheet_name='对接构象', index=False)
                
                # 写入额外数据（如果有）
                if additional_data:
                    for sheet_name, data in additional_data.items():
                        if isinstance(data, dict):
                            df = pd.DataFrame([data])
                        elif isinstance(data, list):
                            df = pd.DataFrame(data)
                        else:
                            continue
                        df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            logger.info(f"已导出数据到Excel文件: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出Excel失败: {e}", exc_info=True)
            return False
    
    @staticmethod
    def export_to_json(
        poses: List[Any],
        output_path: Path,
        additional_data: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        导出对接结果到JSON格式
        
        Args:
            poses: 对接构象列表
            output_path: 输出文件路径
            additional_data: 额外数据
            
        Returns:
            是否成功
        """
        try:
            # 准备数据
            data = {
                "poses": [
                    {
                        "mode": getattr(pose, 'mode', i + 1),
                        "affinity": getattr(pose, 'affinity', 0.0),
                        "rmsd_lb": getattr(pose, 'rmsd_lb', 0.0),
                        "rmsd_ub": getattr(pose, 'rmsd_ub', 0.0),
                        "pdbqt_content": getattr(pose, 'pdbqt_content', None),
                        "sdf_content": getattr(pose, 'sdf_content', None),
                    }
                    for i, pose in enumerate(poses)
                ],
            }
            
            if additional_data:
                data.update(additional_data)
            
            # 写入JSON文件
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"已导出数据到JSON文件: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出JSON失败: {e}", exc_info=True)
            return False
    
    @staticmethod
    def export_to_csv(
        poses: List[Any],
        output_path: Path,
    ) -> bool:
        """
        导出对接结果到CSV格式
        
        Args:
            poses: 对接构象列表
            output_path: 输出文件路径
            
        Returns:
            是否成功
        """
        if not PANDAS_AVAILABLE:
            logger.error("pandas 未安装，无法导出CSV格式")
            return False
        
        try:
            # 准备数据
            data = []
            for i, pose in enumerate(poses):
                data.append({
                    "构象编号": i + 1,
                    "模式": getattr(pose, 'mode', i + 1),
                    "结合亲和力": getattr(pose, 'affinity', 0.0),
                    "RMSD下限": getattr(pose, 'rmsd_lb', 0.0),
                    "RMSD上限": getattr(pose, 'rmsd_ub', 0.0),
                })
            
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            logger.info(f"已导出数据到CSV文件: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"导出CSV失败: {e}", exc_info=True)
            return False





















