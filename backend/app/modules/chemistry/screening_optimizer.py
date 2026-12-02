"""
虚拟筛选参数优化模块：根据分子特性智能优化对接参数
针对小型虚拟筛选场景，最大化准确性和效率
"""
import logging
from typing import Dict, Any, Tuple
from rdkit import Chem
from rdkit.Chem import Descriptors
from app.services.docking_service import DockingConfig

logger = logging.getLogger(__name__)


class ScreeningOptimizer:
    """虚拟筛选参数优化器"""
    
    @staticmethod
    def get_optimal_conformer_count(mol: Chem.Mol) -> int:
        """
        根据分子特性确定最优构象生成数量
        
        策略：
        - 小分子：少量构象即可（构象空间小）
        - 中等分子：标准数量
        - 大但刚性分子：中等数量
        - 大且柔性分子：较多构象（覆盖构象空间）
        
        Args:
            mol: RDKit分子对象
            
        Returns:
            建议的构象生成数量
        """
        try:
            num_atoms = mol.GetNumAtoms()
            num_rotatable = Descriptors.NumRotatableBonds(mol)
            
            # 小分子（<20原子）：少量构象即可
            if num_atoms < 20:
                return 3
            # 中等分子（20-50原子）：标准数量
            elif num_atoms < 50:
                return 5
            # 大但刚性的分子（>50原子，但可旋转键少）：中等数量
            elif num_rotatable < 5:
                return 7
            # 大且柔性的分子：较多构象
            else:
                return 10
        except Exception as e:
            logger.warning(f"计算最优构象数失败，使用默认值: {e}")
            return 5
    
    @staticmethod
    def optimize_docking_config(
        mol: Chem.Mol, 
        base_config: DockingConfig
    ) -> Tuple[DockingConfig, str]:
        """
        根据分子特性优化对接参数
        
        策略：
        - 小且刚性分子：降低exhaustiveness和num_modes（构象空间小）
        - 大且柔性分子：提高exhaustiveness和num_modes（需要充分搜索）
        - 中等分子：使用基础配置
        
        Args:
            mol: RDKit分子对象
            base_config: 基础对接配置
            
        Returns:
            (优化后的配置, 优化理由)
        """
        try:
            num_atoms = mol.GetNumAtoms()
            num_rotatable = Descriptors.NumRotatableBonds(mol)
            
            # 小且刚性分子：降低搜索强度
            if num_atoms < 30 and num_rotatable < 5:
                exhaustiveness = max(6, base_config.exhaustiveness - 2)
                num_modes = max(2, base_config.num_modes - 1)
                reasoning = f"小且刚性分子（{num_atoms}原子，{num_rotatable}可旋转键），降低搜索强度以提升效率"
            
            # 大且柔性分子：提高搜索强度
            elif num_atoms > 60 or num_rotatable > 10:
                exhaustiveness = min(12, base_config.exhaustiveness + 2)
                num_modes = min(5, base_config.num_modes + 1)
                reasoning = f"大且柔性分子（{num_atoms}原子，{num_rotatable}可旋转键），提高搜索强度以确保准确性"
            
            # 中等分子：使用基础配置
            else:
                exhaustiveness = base_config.exhaustiveness
                num_modes = base_config.num_modes
                reasoning = f"中等分子（{num_atoms}原子，{num_rotatable}可旋转键），使用基础配置"
            
            optimized_config = DockingConfig(
                center_x=base_config.center_x,
                center_y=base_config.center_y,
                center_z=base_config.center_z,
                size_x=base_config.size_x,
                size_y=base_config.size_y,
                size_z=base_config.size_z,
                exhaustiveness=exhaustiveness,
                num_modes=num_modes,
                scoring_function=base_config.scoring_function,
                cpu_threads=base_config.cpu_threads,
            )
            
            return optimized_config, reasoning
            
        except Exception as e:
            logger.warning(f"参数优化失败，使用基础配置: {e}")
            return base_config, "参数优化失败，使用基础配置"
    
    @staticmethod
    def validate_grid_box(config: DockingConfig) -> Dict[str, Any]:
        """
        验证Grid Box合理性
        
        检查：
        1. 尺寸是否在合理范围（5-50 Å）
        2. 体积是否过大（可能影响计算时间）
        3. 中心位置是否合理（如果已知受体结构）
        
        Args:
            config: 对接配置
            
        Returns:
            包含errors和warnings的字典
        """
        errors = []
        warnings = []
        
        # 检查尺寸
        if config.size_x > 50 or config.size_y > 50 or config.size_z > 50:
            warnings.append(
                f"Grid Box尺寸较大（{config.size_x:.1f}×{config.size_y:.1f}×{config.size_z:.1f} Å），"
                "可能增加计算时间和假阳性"
            )
        
        if config.size_x < 5 or config.size_y < 5 or config.size_z < 5:
            errors.append(
                f"Grid Box尺寸过小（{config.size_x:.1f}×{config.size_y:.1f}×{config.size_z:.1f} Å），"
                "可能无法容纳配体"
            )
        
        # 检查体积
        volume = config.size_x * config.size_y * config.size_z
        if volume > 125000:  # 50^3
            warnings.append(
                f"Grid Box体积过大（{volume:.0f} Å³），计算时间可能较长，建议优化Grid Box尺寸"
            )
        elif volume < 125:  # 5^3
            warnings.append(
                f"Grid Box体积较小（{volume:.0f} Å³），可能无法充分搜索结合位点"
            )
        
        # 检查尺寸比例（避免极端的长条形或扁平形）
        sizes = sorted([config.size_x, config.size_y, config.size_z])
        if sizes[2] / sizes[0] > 3:
            warnings.append(
                "Grid Box尺寸比例不均衡，可能影响搜索效率"
            )
        
        return {
            "errors": errors,
            "warnings": warnings,
            "valid": len(errors) == 0
        }
    
    @staticmethod
    def get_docking_timeout(mol: Chem.Mol, base_timeout: int = 600) -> int:
        """
        根据分子复杂度确定超时时间
        
        Args:
            mol: RDKit分子对象
            base_timeout: 基础超时时间（秒）
            
        Returns:
            建议的超时时间（秒）
        """
        try:
            num_atoms = mol.GetNumAtoms()
            num_rotatable = Descriptors.NumRotatableBonds(mol)
            
            # 小分子：较短超时
            if num_atoms < 30:
                return min(120, base_timeout // 3)  # 2分钟
            # 中等分子
            elif num_atoms < 60:
                return min(300, base_timeout // 2)  # 5分钟
            # 大分子：较长超时
            else:
                return base_timeout  # 10分钟
        except Exception as e:
            logger.warning(f"计算超时时间失败，使用基础值: {e}")
            return base_timeout
