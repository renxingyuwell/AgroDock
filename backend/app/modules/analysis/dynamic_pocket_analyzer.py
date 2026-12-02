# -*- coding: utf-8 -*-
"""
动态口袋分析器 (Dynamic Pocket Analyzer)

用于分析 MD 轨迹中活性口袋的动态演化：
1. 体积变化 (Volume Validation)
2. 形状稳定性
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import warnings

# MDTraj 导入
try:
    import mdtraj as md
    MDTRAJ_AVAILABLE = True
except ImportError:
    MDTRAJ_AVAILABLE = False

# Pocketeer 导入 (基于 biotite 或其他后端)
try:
    # 尝试复用现有的 pocket_analyzer 逻辑或直接使用 pocketeer
    from app.modules.analysis.pocket_analyzer import get_pocket_analyzer, Pocket
    POCKET_ANALYZER_AVAILABLE = True
except ImportError:
    POCKET_ANALYZER_AVAILABLE = False

logger = logging.getLogger(__name__)

class DynamicPocketAnalyzer:
    """
    动态口袋分析器
    
    追踪轨迹中的口袋变化。
    """
    
    def __init__(self):
        if not MDTRAJ_AVAILABLE:
            logger.warning("MDTraj 未安装，无法处理轨迹文件")
            
    def analyze_pocket_volume_evolution(
        self,
        trajectory_path: str,
        topology_path: str,
        pocket_res_ids: Optional[List[int]] = None,
        stride: int = 10
    ) -> Dict[str, Any]:
        """
        分析口袋体积随时间的演化
        
        Args:
            trajectory_path: 轨迹文件 (.xtc, .dcd)
            topology_path: 拓扑文件 (.pdb, .gro)
            pocket_res_ids: 定义口袋的残基ID列表 (如果为 None，尝试自动检测或使用整体 Rg)
            stride: 步长 (每多少帧分析一次)
            
        Returns:
            { "time": [], "volume": [], "metric_type": "volume" | "rg" }
        """
        if not MDTRAJ_AVAILABLE:
            return {"error": "MDTraj required"}
            
        try:
            # 加载轨迹
            traj = md.load(trajectory_path, top=topology_path, stride=stride)
            times = traj.time / 1000.0 # ps -> ns
            
            results = {
                "time": times.tolist(),
                "values": [],
                "metric_name": "Pocket Volume (A^3)",
                "metric_type": "volume"
            }
            
            # 策略 1: 如果有明确的 Pocket Residues，计算这些残基的 Rg (回转半径) 作为口袋紧凑度替代指标
            # (体积计算太慢且不稳定，Rg 是很好的动态代理)
            if pocket_res_ids:
                # 转换 residue indices 为 atom indices
                atom_indices = traj.top.select(f"resid {' '.join(map(str, pocket_res_ids))}")
                
                if len(atom_indices) > 0:
                    # 计算 Rg of pocket residues
                    rgs = md.compute_rg(traj, atom_indices=atom_indices)
                    results["values"] = rgs.tolist()
                    results["metric_name"] = "Pocket Rg (nm)"
                    results["metric_type"] = "rg"
                    return results

            # 策略 2: 如果没有指定残基，尝试使用全自动方法 (Stub for future Pocketeer integration per frame)
            # 由于 Pocketeer 速度问题，通常不建议每帧跑。
            # 这里我们降级为计算整体 Rg 或 Sasa，提示用户指定口袋
            
            logger.info("未指定口袋残基，计算整体 SASA 作为参考")
            sasa = md.shrake_rupley(traj, mode='residue')
            total_sasa = np.sum(sasa, axis=1)
            results["values"] = total_sasa.tolist()
            results["metric_name"] = "Total SASA (nm^2)"
            results["metric_type"] = "sasa"
            
            return results
            
        except Exception as e:
            logger.error(f"口袋动态分析失败: {e}", exc_info=True)
            return {"error": str(e)}

    def calculate_dccm(self, trajectory_path: str, topology_path: str, stride: int = 10) -> Dict[str, Any]:
        """
        计算动态互相关矩阵 (Dynamic Cross-Correlation Matrix)
        
        Ref: Pearson correlation of C-alpha fluctuations
        """
        if not MDTRAJ_AVAILABLE:
            return {"error": "MDTraj required"}
            
        try:
            traj = md.load(trajectory_path, top=topology_path, stride=stride)
            
            # 选取 CA 原子
            ca_indices = traj.top.select("name CA")
            if len(ca_indices) < 2:
                # Fallback to all atoms if no CA (e.g. small molecule only? unlikely for protein MD)
                return {"error": "No Alpha Carbons found"}
                
            traj_ca = traj.atom_slice(ca_indices)
            
            # Superpose to reference (first frame) to remove rotation/translation
            traj_ca.superpose(traj_ca, 0)
            
            # Calculate fluctuations
            xyz = traj_ca.xyz # (n_frames, n_atoms, 3)
            mean_xyz = np.mean(xyz, axis=0) # (n_atoms, 3)
            fluc = xyz - mean_xyz # (n_frames, n_atoms, 3)
            
            # Calculate Covariance Matrix (N, N)
            # Dot product of fluctuations vectors
            # C_ij = < (r_i - <r_i>) * (r_j - <r_j>) >
            # = < fluc_i * fluc_j >
            
            n_atoms = traj_ca.n_atoms
            # Reshape to (n_frames, n_atoms * 3) to use numpy corrcoef? No, DCCM is usually dot product of 3D vectors.
            
            # Faster way: output matrix size N_res x N_res
            # Matrix[i, j] = average over frames of (fluc[t, i] dot fluc[t, j])
            # Normalize by sqrt( <fluc_i^2> * <fluc_j^2> )
            
            correlation_matrix = np.zeros((n_atoms, n_atoms))
            
            # Compute inner products
            # fluc: (T, N, 3)
            # We want (N, N)
            
            # A bit heavy loop in python, use tensordot if possible
            # fluc_i dot fluc_j = sum_k(x_ik * x_jk + y_ik * y_jk + z_ik * z_jk)
            
            # Reshape: (T, N, 3)
            # Einstein summation: c[i,j] = sum_t ( fluc[t,i,k] * fluc[t,j,k] ) / T
            
            cov = np.einsum('tik,tjk->ij', fluc, fluc) / traj.n_frames
            
            # Diagonal elements (variance)
            diag = np.diag(cov)
            sigma = np.sqrt(diag)
            
            # Correlation
            # Corr_ij = Cov_ij / (sigma_i * sigma_j)
            
            outer_sigma = np.outer(sigma, sigma)
            # Avoid division by zero
            outer_sigma[outer_sigma == 0] = 1e-10
            
            dccm = cov / outer_sigma
            
            # Ensure range -1 to 1 (numerical errors)
            dccm = np.clip(dccm, -1.0, 1.0)
            
            # Return valid JSON data (list of lists)
            return {
                "correlation_matrix": dccm.tolist(),
                "residue_ids": [a.residue.resSeq for a in traj_ca.top.atoms], # Use resSeq (PDB numbering) instead of index (0-based)
                "residue_names": [a.residue.name for a in traj_ca.top.atoms]
            }
            
        except Exception as e:
            logger.error(f"DCCM calculation failed: {e}", exc_info=True)
            return {"error": str(e)}
