# -*- coding: utf-8 -*-
"""
膜蛋白系统构建模块

该模块负责：
1. 构建脂质双分子层
2. 将膜蛋白嵌入双分子层
3. 添加溶剂和离子
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# OpenMM 导入
try:
    from openmm import app, unit
    from openmm.app import PDBFile, ForceField, Modeller
    from openmm.unit import nanometers, molar
    OPENMM_AVAILABLE = True
except ImportError:
    OPENMM_AVAILABLE = False
    logger.warning("OpenMM 未安装，膜蛋白构建功能不可用")


@dataclass
class MembraneConfig:
    """膜蛋白模拟配置"""
    lipid_type: str = "POPC"  # POPC, POPE, DPPC 等
    membrane_padding: float = 1.0  # nm, 膜与蛋白边界的距离
    ionic_strength: float = 0.15  # M, 离子强度
    positive_ion: str = "Na+"
    negative_ion: str = "Cl-"


class MembraneBuilder:
    """膜蛋白系统构建器"""
    
    # 支持的脂质类型
    SUPPORTED_LIPIDS = ["POPC", "POPE", "DPPC", "DLPC", "DMPC", "DOPC", "PALMITOYL"]
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not OPENMM_AVAILABLE:
            raise ImportError("OpenMM 未安装，无法使用膜蛋白构建功能")
    
    def build_membrane_system(
        self,
        protein_pdb_path: Path,
        config: MembraneConfig,
        output_dir: Optional[Path] = None
    ) -> Tuple[Any, Any, Path]:
        """
        构建膜蛋白-脂质双分子层系统
        
        Args:
            protein_pdb_path: 蛋白 PDB 文件路径
            config: 膜蛋白配置
            output_dir: 输出目录
            
        Returns:
            (modeller, forcefield, output_pdb_path) 元组
        """
        self.logger.info(f"开始构建膜蛋白系统 (脂质类型: {config.lipid_type})")
        
        # 验证脂质类型
        if config.lipid_type not in self.SUPPORTED_LIPIDS:
            raise ValueError(f"不支持的脂质类型: {config.lipid_type}。支持: {self.SUPPORTED_LIPIDS}")
        
        # 设置输出目录
        if output_dir is None:
            output_dir = protein_pdb_path.parent
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 1. 加载蛋白结构
            self.logger.info("加载蛋白结构...")
            pdb = PDBFile(str(protein_pdb_path))
            
            # 2. 加载力场 (CHARMM36 支持膜系统)
            self.logger.info("加载 CHARMM36 力场...")
            forcefield = ForceField('charmm36.xml', 'charmm36/water.xml')
            
            # 3. 创建 Modeller
            modeller = Modeller(pdb.topology, pdb.positions)
            
            # 4. 添加氢原子
            self.logger.info("添加氢原子...")
            modeller.addHydrogens(forcefield, pH=7.4)
            
            # 5. 添加膜和溶剂
            self.logger.info(f"添加 {config.lipid_type} 双分子层和溶剂...")
            modeller.addMembrane(
                forcefield,
                lipidType=config.lipid_type,
                minimumPadding=config.membrane_padding * nanometers,
                ionicStrength=config.ionic_strength * molar,
                positiveIon=config.positive_ion,
                negativeIon=config.negative_ion
            )
            
            # 6. 保存构建好的系统
            output_path = output_dir / "membrane_system.pdb"
            self.logger.info(f"保存膜蛋白系统到 {output_path}...")
            
            with open(str(output_path), 'w') as f:
                PDBFile.writeFile(modeller.topology, modeller.positions, f)
            
            # 统计信息
            n_atoms = modeller.topology.getNumAtoms()
            n_residues = modeller.topology.getNumResidues()
            self.logger.info(f"膜蛋白系统构建完成: {n_atoms} 原子, {n_residues} 残基")
            
            return modeller, forcefield, output_path
            
        except Exception as e:
            self.logger.error(f"膜蛋白系统构建失败: {e}", exc_info=True)
            raise
    
    def get_membrane_equilibration_protocol(self) -> dict:
        """
        获取膜蛋白平衡协议参数
        
        膜蛋白需要特殊的平衡协议：
        1. NVT 平衡 (约束蛋白和脂质头基)
        2. 逐步释放约束
        3. NPT 平衡 (各向异性压力耦合)
        
        Returns:
            平衡协议参数字典
        """
        return {
            "equilibration_stages": [
                {
                    "stage": 1,
                    "name": "NVT_constrained",
                    "duration_ps": 100,
                    "temperature_k": 310,
                    "constraints": "protein_and_lipid_heavy",
                    "force_constant_kj": 1000
                },
                {
                    "stage": 2,
                    "name": "NVT_partial_release",
                    "duration_ps": 100,
                    "temperature_k": 310,
                    "constraints": "protein_backbone",
                    "force_constant_kj": 500
                },
                {
                    "stage": 3,
                    "name": "NPT_anisotropic",
                    "duration_ps": 500,
                    "temperature_k": 310,
                    "pressure_bar": 1.0,
                    "constraints": "protein_backbone",
                    "force_constant_kj": 100,
                    "barostat": "membrane"  # 各向异性压力耦合
                },
                {
                    "stage": 4,
                    "name": "NPT_production_ready",
                    "duration_ps": 1000,
                    "temperature_k": 310,
                    "pressure_bar": 1.0,
                    "constraints": None,
                    "barostat": "membrane"
                }
            ],
            "notes": [
                "膜蛋白模拟推荐使用 2fs 步长 (不使用 HMR)",
                "温度建议使用 310K (生理温度)",
                "使用各向异性压力耦合 (MonteCarloMembraneBarostat)"
            ]
        }
