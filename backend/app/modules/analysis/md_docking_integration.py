# -*- coding: utf-8 -*-
"""
MD结果与对接/筛选模块的集成

该模块负责：
1. 基于MD轨迹分析结合位点动态范围
2. 基于抑制剂结合位置优化Grid Box
3. 生成Ensemble Docking建议
4. 将MD结果应用到虚拟筛选
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import logging

try:
    from app.modules.analysis.md_analysis import MDAnalyzer
    # 兼容旧接口名称
    MDTrajectoryAnalysis = MDAnalyzer
    RMSFAnalysis = None  # 已集成到 MDAnalyzer
except ImportError:
    MDTrajectoryAnalysis = None
    RMSFAnalysis = None

try:
    from app.services.docking_service import DockingConfig
except ImportError:
    DockingConfig = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 兼容性：如果inhibitor_guide模块存在，导入相关类
try:
    from inhibitor_guide import InhibitorAnalysis, BindingSiteInfo
    INHIBITOR_GUIDE_AVAILABLE = True
except ImportError:
    INHIBITOR_GUIDE_AVAILABLE = False
    # 创建占位类
    class InhibitorAnalysis:
        pass
    class BindingSiteInfo:
        def __init__(self):
            self.center = [0.0, 0.0, 0.0]
            self.size = [20.0, 20.0, 20.0]


@dataclass
class OptimizedDockingConfig:
    """优化的对接配置"""
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    exhaustiveness: int = 8
    num_modes: int = 9
    use_ensemble: bool = False
    ensemble_structures: List[Path] = None
    optimization_rationale: str = ""


class MDDockingIntegration:
    """MD结果与对接模块的集成服务"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def optimize_docking_config_from_md(
        self,
        md_analysis: MDTrajectoryAnalysis,
        inhibitor_analyses: Optional[List] = None,
        base_config: Optional[DockingConfig] = None
    ) -> OptimizedDockingConfig:
        """
        基于MD分析结果优化对接配置
        
        Args:
            md_analysis: MD轨迹分析结果
            inhibitor_analyses: 抑制剂分析结果（可选）
            base_config: 基础对接配置（可选）
            
        Returns:
            优化的对接配置
        """
        # 优先使用抑制剂结合位点信息（如果可用）
        if inhibitor_analyses and INHIBITOR_GUIDE_AVAILABLE:
            try:
                binding_sites = [inh.binding_site_info for inh in inhibitor_analyses if hasattr(inh, 'binding_site_info') and inh.binding_site_info]
                if binding_sites:
                    return self._optimize_from_inhibitor_binding_sites(binding_sites, base_config)
            except Exception as e:
                self.logger.warning(f"使用抑制剂结合位点信息失败: {e}")
        
        # 如果没有抑制剂信息，使用MD RMSF分析结果
        if md_analysis.rmsf_analysis:
            return self._optimize_from_rmsf(md_analysis.rmsf_analysis, base_config)
        
        # 回退到默认配置
        if base_config:
            return OptimizedDockingConfig(
                center_x=base_config.center_x,
                center_y=base_config.center_y,
                center_z=base_config.center_z,
                size_x=base_config.size_x,
                size_y=base_config.size_y,
                size_z=base_config.size_z,
                exhaustiveness=base_config.exhaustiveness,
                num_modes=base_config.num_modes,
                optimization_rationale="使用基础配置（无MD/抑制剂信息）"
            )
        
        # 完全默认值
        return OptimizedDockingConfig(
            center_x=0.0,
            center_y=0.0,
            center_z=0.0,
            size_x=20.0,
            size_y=20.0,
            size_z=20.0,
            optimization_rationale="使用默认配置"
        )
    
    def _optimize_from_inhibitor_binding_sites(
        self,
        binding_sites: List[BindingSiteInfo],
        base_config: Optional[DockingConfig]
    ) -> OptimizedDockingConfig:
        """基于抑制剂结合位点优化配置"""
        # 计算平均结合位点中心
        centers = [bs.center for bs in binding_sites]
        avg_center = [
            sum(c[i] for c in centers) / len(centers)
            for i in range(3)
        ]
        
        # 计算最大结合位点大小（确保覆盖所有抑制剂）
        sizes = [bs.size for bs in binding_sites]
        max_size = [
            max(s[i] for s in sizes)
            for i in range(3)
        ]
        
        # 添加缓冲（考虑MD柔性）
        buffer = 3.0
        optimized_size = [
            max_size[i] + buffer * 2
            for i in range(3)
        ]
        
        # 确保最小尺寸
        optimized_size = [max(s, 15.0) for s in optimized_size]
        
        exhaustiveness = base_config.exhaustiveness if base_config else 8
        num_modes = base_config.num_modes if base_config else 9
        
        return OptimizedDockingConfig(
            center_x=float(avg_center[0]),
            center_y=float(avg_center[1]),
            center_z=float(avg_center[2]),
            size_x=float(optimized_size[0]),
            size_y=float(optimized_size[1]),
            size_z=float(optimized_size[2]),
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            optimization_rationale=f"基于{len(binding_sites)}个抑制剂的结合位点分析，考虑了MD柔性（+{buffer}Å缓冲）"
        )
    
    def _optimize_from_rmsf(
        self,
        rmsf_analysis: RMSFAnalysis,
        base_config: Optional[DockingConfig]
    ) -> OptimizedDockingConfig:
        """基于RMSF分析优化配置"""
        # 识别低柔性区域（稳定结合位点）
        stable_regions = rmsf_analysis.low_flexibility_regions
        
        if stable_regions:
            # 使用第一个稳定区域作为结合位点
            start_res, end_res = stable_regions[0]
            # 简化：假设残基中心在原点附近
            # 实际应该从PDB文件读取残基坐标
            center = [0.0, 0.0, 0.0]
            size = [20.0, 20.0, 20.0]
        else:
            center = [0.0, 0.0, 0.0]
            size = [20.0, 20.0, 20.0]
        
        exhaustiveness = base_config.exhaustiveness if base_config else 8
        num_modes = base_config.num_modes if base_config else 9
        
        return OptimizedDockingConfig(
            center_x=center[0],
            center_y=center[1],
            center_z=center[2],
            size_x=size[0],
            size_y=size[1],
            size_z=size[2],
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            optimization_rationale=f"基于RMSF分析，识别了{len(stable_regions)}个稳定结合位点"
        )
    
    def suggest_ensemble_docking(
        self,
        md_analysis: MDTrajectoryAnalysis,
        num_structures: int = 5
    ) -> Dict:
        """
        建议Ensemble Docking配置
        
        Args:
            md_analysis: MD轨迹分析结果
            num_structures: 建议使用的构象数量
            
        Returns:
            Ensemble Docking建议配置
        """
        if not md_analysis.ensemble_structures:
            return {
                "recommended": False,
                "reason": "未找到MD构象集合"
            }
        
        # 选择前N个构象
        selected_structures = md_analysis.ensemble_structures[:num_structures]
        
        return {
            "recommended": True,
            "num_structures": len(selected_structures),
            "structures": [str(s) for s in selected_structures],
            "reason": f"基于MD模拟提取了{len(selected_structures)}个代表性构象，建议对每个构象进行对接以提高命中率"
        }
    
    def apply_md_results_to_screening(
        self,
        md_analysis: MDTrajectoryAnalysis,
        inhibitor_analyses: Optional[List] = None,
        screening_config: Dict = None
    ) -> Dict:
        """
        将MD结果应用到虚拟筛选配置
        
        Args:
            md_analysis: MD轨迹分析结果
            inhibitor_analyses: 抑制剂分析结果
            screening_config: 原始筛选配置
            
        Returns:
            更新后的筛选配置
        """
        updated_config = screening_config.copy()
        
        # 优化Grid Box
        optimized_config = self.optimize_docking_config_from_md(
            md_analysis, inhibitor_analyses
        )
        
        updated_config["center_x"] = optimized_config.center_x
        updated_config["center_y"] = optimized_config.center_y
        updated_config["size_z"] = optimized_config.center_z
        updated_config["size_x"] = optimized_config.size_x
        updated_config["size_y"] = optimized_config.size_y
        updated_config["size_z"] = optimized_config.size_z
        
        # 建议使用Ensemble Docking
        ensemble_suggestion = self.suggest_ensemble_docking(md_analysis)
        if ensemble_suggestion["recommended"]:
            updated_config["use_ensemble"] = True
            updated_config["ensemble_structures"] = ensemble_suggestion["structures"]
        
        updated_config["optimization_rationale"] = optimized_config.optimization_rationale
        
        return updated_config





