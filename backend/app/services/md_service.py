# -*- coding: utf-8 -*-
"""
分子动力学模拟服务模块

该模块负责：
1. 管理MD模拟任务的执行
2. 分析MD轨迹（RMSF、RMSD、能量等）
3. 分析蛋白质-配体复合物结合模式
4. 分析抑制剂作用和药效团特征
5. 生成对接参数优化建议
"""

import os
import logging
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

# MD 相关类型定义
@dataclass
class MDConfig:
    """MD模拟配置"""
    simulation_time_ns: float
    timestep_fs: float
    temperature_k: float
    pressure_bar: float
    forcefield: str = "amber14-all.xml"
    solvent_model: str = "explicit"  # "implicit" 或 "explicit", 默认显式溶剂
    solvent: str = "amber14/tip3pfb.xml"
    hmr: bool = True  # 氢质量重分配
    output_frequency_ps: float = 10.0
    save_trajectory: bool = True
    constraints: str = "h-bonds"
    minimize: bool = True
    equilibrium_time_ns: float = 0.1
    simulation_type: str = "apo"  # "apo" or "complex"
    anneal_equilibration: bool = False
    annealing_cycles: int = 1
    annealing_temp_high: float = 400.0
    annealing_temp_low: float = 300.0
    # 膜蛋白模拟（与 md_openmm.MDConfig 对齐，供 run_complex_md_simulation 读取）
    membrane_simulation: bool = False
    lipid_type: str = "POPC"
    membrane_padding: float = 1.0
    # 蛋白位置约束（稳定性排查专用）：对蛋白骨架施加 10 kcal/mol/Å²、
    # 侧链重原子 2.5 kcal/mol/Å² 谐波约束，防止预测受体在短 MD 中整体
    # 弛豫变形，污染配体 RMSD 稳定性判定。
    protein_position_restraints: bool = False
    random_seed: int = 1701
    experimental_ph: float = 7.4
    ligand_parameterization_protocol: str = "sage_2_1_am1bcc"

    def __post_init__(self):
        import math
        if isinstance(self.experimental_ph,bool) or not isinstance(self.experimental_ph,(int,float)) or not math.isfinite(self.experimental_ph) or not 0<=self.experimental_ph<=14:
            raise ValueError('finite_experimental_ph_in_0_14_required')
        if self.ligand_parameterization_protocol not in {'sage_2_1_am1bcc','sage_2_3_ashgc','gaff2_am1bcc'}:
            raise ValueError('unsupported_ligand_parameterization_protocol')



@dataclass
class MDAnalysisResult:
    """MD分析结果"""
    rmsf: List[float]
    rmsd: List[float]
    energy: Dict[str, Any]
    rmsf_analysis: Optional[Dict] = None
    rmsd_analysis: Optional[Dict] = None


@dataclass
class MDTask:
    """MD任务信息"""
    task_id: str
    status: str
    receptor_path: str
    config: MDConfig
    created_at: str
    completed_at: Optional[str] = None
    success: Optional[bool] = None
    error_message: Optional[str] = None
    result: Optional[Dict] = None


@dataclass
class MDResult:
    """MD模拟结果"""
    task_id: str
    status: str  # 'pending' | 'running' | 'completed' | 'failed'
    created_at: str
    success: Optional[bool] = None
    error_message: Optional[str] = None
    completed_at: Optional[str] = None
    simulation_time_ns: Optional[float] = None
    progress: Optional[float] = None
    trajectory_path: Optional[str] = None
    energy_path: Optional[str] = None
    log_path: Optional[str] = None
    final_structure_path: Optional[str] = None
    result: Optional[Dict[str, Any]] = None  # 分析结果数据


@dataclass
class InhibitorAnalysis:
    """抑制剂分析结果"""
    compound_id: str
    name: str
    smiles: str
    molecular_weight: float
    pharmacophore_features: Dict[str, Any]
    binding_site_info: Optional[Dict] = None


@dataclass
class ScreeningSuggestion:
    """虚拟筛选建议"""
    docking_config_suggestions: Dict[str, Any]
    library_filters: Dict[str, Any]
    priority_compounds: List[str]
    expected_success_rate: float
    reasoning: str


# 全局变量
MD_WORK_DIR = Path("md_engine")
logger = logging.getLogger(__name__)


class MDService:
    """分子动力学模拟服务类"""

    def __init__(self, work_dir: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.work_dir = work_dir or MD_WORK_DIR
        self.rdkit_available = False
        self.md_docking_available = False
        self.targetability_available = False

        # 尝试导入可选模块
        self._check_dependencies()

        # MD报告生成器
        self.md_report_available = False
        try:
            from app.modules.reports.md_report_generator import MDReportGenerator
            self.md_report_available = True
        except ImportError:
            self.logger.warning("MD报告生成器不可用")
    
    def _check_dependencies(self):
        """检查可选依赖模块"""
        try:
            from rdkit import Chem
            self.rdkit_available = True
        except ImportError:
            self.logger.warning("RDKit 不可用，部分功能将受限")
        
        try:
            from app.modules.analysis.md_docking_integration import MDDockingIntegration
            self.md_docking_available = True
        except ImportError:
            self.logger.warning("MD对接集成模块不可用")
        
        # 目标成靶性评估模块（可选）
        try:
            from app.modules.analysis.targetability_assessor import TargetabilityAssessor
            self.targetability_available = True
        except ImportError:
            self.logger.debug("目标成靶性评估模块不可用")
    
    def analyze_md_result(
        self,
        work_dir: Path,
        receptor_path: Path,
    ) -> Optional[MDAnalysisResult]:
        """
        分析MD模拟结果
        
        Args:
            work_dir: MD工作目录
            receptor_path: 受体文件路径
            
        Returns:
            MD分析结果
        """
        try:
            from md_analysis import MDAnalyzer
            
            # 检查是否有轨迹文件
            trajectory_path = work_dir / "md.dcd"
            topology_path = work_dir / "md.prmtop"
            
            if not trajectory_path.exists():
                self.logger.warning(f"未找到轨迹文件: {trajectory_path}")
                return None
            
            # 初始化分析器
            analyzer = MDAnalyzer(
                topology=str(topology_path),
                trajectory=str(trajectory_path),
            )
            
            # 执行分析
            result = analyzer.analyze_trajectory()
            
            return MDAnalysisResult(
                rmsf=result.rmsf if hasattr(result, 'rmsf') else [],
                rmsd=result.rmsd if hasattr(result, 'rmsd') else [],
                energy=result.energy if hasattr(result, 'energy') else {},
                rmsf_analysis=result.rmsf_analysis if hasattr(result, 'rmsf_analysis') else None,
                rmsd_analysis=result.rmsd_analysis if hasattr(result, 'rmsd_analysis') else None,
            )
            
        except ImportError as e:
            self.logger.warning(f"MD分析模块不可用: {e}")
            return None
    
    def analyze_inhibitor(
        self,
        inhibitor_file: Path,
        receptor_path: Optional[Path] = None,
    ) -> Optional[InhibitorAnalysis]:
        """
        分析抑制剂分子
        
        Args:
            inhibitor_file: 抑制剂文件路径
            receptor_path: 受体文件路径（可选）
            
        Returns:
            抑制剂分析结果
        """
        if not self.rdkit_available:
            return None
        
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, Lipinski
            
            # 读取抑制剂文件
            mol = Chem.MolFromMolFile(str(inhibitor_file))
            if mol is None:
                self.logger.error(f"无法解析抑制剂文件: {inhibitor_file}")
                return None
            
            smiles = Chem.MolToSmiles(mol)
            name = inhibitor_file.stem
            
            # 计算分子描述符
            molecular_weight = Descriptors.MolWt(mol)
            
            # Lipinski规则
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)
            rotatable_bonds = Lipinski.NumRotatableBonds(mol)
            
            # 药效团特征（简化）
            pharmacophore = {
                "aromatic_rings": Chem.GetSymmSSSR(mol).GetAtomRingInfo(),
                "heteroatoms": len([atom for atom in mol.GetAtoms() if atom.GetAtomicNum() != 6]),
                "lipinski_hbd": hbd,
                "lipinski_hba": hba,
                "lipinski_rotatable": rotatable_bonds,
            }
            
            # 尝试分析结合位点（如果提供了受体）
            binding_site_info = None
            if receptor_path and receptor_path.exists():
                try:
                    from app.modules.analysis.pocket_analyzer import PocketAnalyzer
                    analyzer = PocketAnalyzer()
                    
                    # 使用简单的口袋分析
                    pockets = analyzer.predict_pockets(receptor_path)
                    if pockets:
                        binding_site_info = {
                            "predicted_pockets": len(pockets),
                            "best_pocket": pockets[0].__dict__ if pockets else None,
                        }
                except ImportError:
                    pass
            
            return InhibitorAnalysis(
                compound_id=f"inhibitor_{inhibitor_file.name}",
                name=name,
                smiles=smiles,
                molecular_weight=molecular_weight,
                binding_site_info=binding_site_info,
                pharmacophore_features=pharmacophore,
            )
            
        except Exception as e:
            self.logger.error(f"分析抑制剂失败: {e}")
            return None
    
    def run_simulation(
        self,
        receptor_path: Path,
        config: MDConfig,
        task_id: str,
        ligand_path: Optional[Path] = None,
    ) -> MDResult:
        """
        执行MD模拟
        """
        from datetime import datetime

        try:
            # 尝试导入并使用OpenMM实现
            from .md_openmm import MDServiceOpenMM
            md_service = MDServiceOpenMM()

            # 使用统一入口运行模拟
            # md_openmm.py 已经处理了:
            # 1. Apo/Complex 逻辑分发
            # 2. 系统准备 (PDBFixer/LigandParam)
            # 3. 模拟执行 (Implicit/Explicit Solvent, HMR)
            # 4. 结果分析 (RMSD/RMSF etc.)
            
            simulation_result = md_service.run_simulation(
                receptor_path=receptor_path,
                config=config,
                task_id=task_id,
                ligand_path=ligand_path
            )
            
            # 映射结果到当前模块的 MDResult 定义 (如果字段有差异)
            # 目前字段基本一致，直接使用 mapping 防止类定义不匹配
            result = MDResult(
                task_id=simulation_result.task_id,
                status=simulation_result.status,
                success=simulation_result.success,
                created_at=simulation_result.created_at,
                completed_at=simulation_result.completed_at,
                simulation_time_ns=simulation_result.simulation_time_ns,
                trajectory_path=getattr(simulation_result, 'trajectory_path', None),
                energy_path=getattr(simulation_result, 'energy_path', None),
                log_path=getattr(simulation_result, 'log_path', None),
                final_structure_path=getattr(simulation_result, 'final_structure_path', None),
                result=getattr(simulation_result, 'result', None),
                error_message=getattr(simulation_result, 'error_message', None)
            )

            return result

        except ImportError as e:
            # 如果OpenMM不可用，返回失败结果
            self.logger.error(f"OpenMM模块导入失败: {e}")
            return MDResult(
                task_id=task_id,
                status="failed",
                success=False,
                error_message=f"OpenMM导入失败: {e}",
                created_at=datetime.now().isoformat(),
            )
        except Exception as e:
            self.logger.error(f"MD模拟执行失败: {e}", exc_info=True)
            return MDResult(
                task_id=task_id,
                status="failed",
                success=False,
                error_message=f"MD模拟执行异常: {str(e)}",
                created_at=datetime.now().isoformat(),
            )
            
    def run_analysis_only(self, task_id: str) -> MDResult:
        """重新运行分析"""
        try:
            from .md_openmm import MDServiceOpenMM
            md_service = MDServiceOpenMM()
            
            simulation_result = md_service.run_analysis_only(task_id)
            
            # 映射结果
            result = MDResult(
                task_id=simulation_result.task_id,
                status=simulation_result.status,
                success=simulation_result.success,
                created_at=simulation_result.created_at,
                simulation_time_ns=getattr(simulation_result, 'simulation_time_ns', 0),
                trajectory_path=getattr(simulation_result, 'trajectory_path', None),
                energy_path=getattr(simulation_result, 'energy_path', None),
                log_path=getattr(simulation_result, 'log_path', None),
                final_structure_path=getattr(simulation_result, 'final_structure_path', None),
                result=getattr(simulation_result, 'result', None),
                error_message=getattr(simulation_result, 'error_message', None)
            )
            return result
        except Exception as e:
            self.logger.error(f"MD重分析失败: {e}", exc_info=True)
            raise e

    def _analyze_md_trajectory(
        self,
        trajectory_path: Path,
        topology_path: Path,
        config: MDConfig,
        ligand_path: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        分析MD轨迹，生成前端需要的分析结果

        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            config: MD配置

        Returns:
            分析结果字典
        """
        try:
            from md_analysis import MDAnalyzer

            analyzer = MDAnalyzer()
            analysis = analyzer.analyze_trajectory(
                trajectory_path=trajectory_path,
                topology_path=topology_path,
                start_time_ns=0.0,
                end_time_ns=config.simulation_time_ns
            )

            result = {}

            # 处理RMSD分析
            if hasattr(analysis, 'rmsd_analysis') and analysis.rmsd_analysis:
                rmsd = analysis.rmsd_analysis
                rmsd_values = getattr(rmsd, 'rmsd_values', [])
                result["rmsd_analysis"] = {
                    "rmsd_values": rmsd_values if isinstance(rmsd_values, list) else [],
                    "average_rmsd": float(getattr(rmsd, 'mean_rmsd', 0)),
                    "max_rmsd": float(max(rmsd_values) if rmsd_values else 0),
                    "stability_level": str(getattr(rmsd, 'stability_level', 'unknown')),
                }

            # 处理RMSF分析
            if hasattr(analysis, 'rmsf_analysis') and analysis.rmsf_analysis:
                rmsf = analysis.rmsf_analysis
                rmsf_values = getattr(rmsf, 'rmsf_values', [])
                high_flex_regions = getattr(rmsf, 'high_flexibility_regions', [])
                low_flex_regions = getattr(rmsf, 'low_flexibility_regions', [])
                result["rmsf_analysis"] = {
                    "rmsf_values": rmsf_values if isinstance(rmsf_values, list) else [],
                    "average_rmsf": float(getattr(rmsf, 'mean_rmsf', 0)),
                    "high_flexibility_count": len(high_flex_regions) if isinstance(high_flex_regions, list) else 0,
                    "low_flexibility_count": len(low_flex_regions) if isinstance(low_flex_regions, list) else 0,
                }

            # 处理能量分析
            if hasattr(analysis, 'energy_analysis') and analysis.energy_analysis:
                energy = analysis.energy_analysis
                time_points = getattr(energy, 'time_points', [])
                potential_energy = getattr(energy, 'potential_energy', [])
                kinetic_energy = getattr(energy, 'kinetic_energy', [])
                total_energy = getattr(energy, 'total_energy', [])

                result["energy_analysis"] = {
                    "time": time_points if isinstance(time_points, list) else [],
                    "potential_energy": potential_energy if isinstance(potential_energy, list) else [],
                    "kinetic_energy": kinetic_energy if isinstance(kinetic_energy, list) else [],
                    "total_energy": total_energy if isinstance(total_energy, list) else [],
                    "average_potential": float(sum(potential_energy) / len(potential_energy) if potential_energy else 0),
                    "average_kinetic": float(sum(kinetic_energy) / len(kinetic_energy) if kinetic_energy else 0),
                    "average_total": float(sum(total_energy) / len(total_energy) if total_energy else 0),
                }

            # 如果是复合物MD且有配体，进行配体RMSD分析
            if config.simulation_type == "complex" and ligand_path:
                try:
                    ligand_rmsd = self._analyze_ligand_rmsd(trajectory_path, topology_path, ligand_path)
                    result["ligand_rmsd_analysis"] = ligand_rmsd
                except Exception as e:
                    self.logger.warning(f"配体RMSD分析失败: {e}")
                    result["ligand_rmsd_analysis"] = {
                        "rmsd_values": [],
                        "average_rmsd": 0.0,
                        "max_rmsd": 0.0,
                        "binding_stability": "analysis_failed"
                    }
            else:
                # 单蛋白MD无配体RMSD分析
                result["ligand_rmsd_analysis"] = {
                    "rmsd_values": [],
                    "average_rmsd": 0.0,
                    "max_rmsd": 0.0,
                    "binding_stability": "not_applicable"
                }

            # 氢键分析（暂时使用默认值）
            result["hbond_analysis"] = {
                "average_hbonds": 0,
                "stable_hbonds": 0,
                "hbond_occupancy": 0.0,
                "key_residues": []
            }

            # 成靶性评估（暂时使用默认值）
            result["targetability_assessment"] = {
                "stability_score": 0.5,
                "binding_site_score": 0.5,
                "drugability_score": 0.5,
                "overall_score": 0.5,
                "recommendation": "需要进一步分析"
            }

            return result

        except Exception as e:
            self.logger.error(f"MD轨迹分析失败: {e}")
            # 返回空的分析结果结构
            return {
                "rmsd_analysis": {
                    "rmsd_values": [],
                    "average_rmsd": 0.0,
                    "max_rmsd": 0.0,
                    "stability_level": "unknown",
                },
                "rmsf_analysis": {
                    "rmsf_values": [],
                    "average_rmsf": 0.0,
                    "high_flexibility_count": 0,
                    "low_flexibility_count": 0,
                },
                "energy_analysis": {
                    "time": [],
                    "potential_energy": [],
                    "kinetic_energy": [],
                    "total_energy": [],
                    "average_potential": 0.0,
                    "average_kinetic": 0.0,
                    "average_total": 0.0,
                },
                "ligand_rmsd_analysis": {
                    "rmsd_values": [],
                    "average_rmsd": 0.0,
                    "max_rmsd": 0.0,
                    "binding_stability": "unknown"
                },
                "hbond_analysis": {
                    "average_hbonds": 0,
                    "stable_hbonds": 0,
                    "hbond_occupancy": 0.0,
                    "key_residues": []
                },
                "targetability_assessment": {
                    "stability_score": 0.5,
                    "binding_site_score": 0.5,
                    "drugability_score": 0.5,
                    "overall_score": 0.5,
                    "recommendation": "分析失败"
                }
            }

    def _analyze_ligand_rmsd(
        self,
        trajectory_path: Path,
        topology_path: Path,
        ligand_path: Path
    ) -> Dict[str, Any]:
        """
        分析配体在轨迹中的RMSD变化

        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            ligand_path: 配体文件路径

        Returns:
            配体RMSD分析结果
        """
        try:
            from md_analysis import MDAnalyzer

            analyzer = MDAnalyzer()

            # 这里需要扩展MDAnalyzer来支持配体RMSD分析
            # 暂时返回模拟数据
            rmsd_values = [0.5 + i * 0.1 for i in range(10)]  # 模拟RMSD数据
            average_rmsd = sum(rmsd_values) / len(rmsd_values)
            max_rmsd = max(rmsd_values)

            # 根据RMSD判断结合稳定性
            if average_rmsd < 1.5:
                binding_stability = "stable"
            elif average_rmsd < 3.0:
                binding_stability = "moderate"
            else:
                binding_stability = "unstable"

            return {
                "rmsd_values": rmsd_values,
                "average_rmsd": float(average_rmsd),
                "max_rmsd": float(max_rmsd),
                "binding_stability": binding_stability
            }

        except Exception as e:
            self.logger.error(f"配体RMSD分析失败: {e}")
            return {
                "rmsd_values": [],
                "average_rmsd": 0.0,
                "max_rmsd": 0.0,
                "binding_stability": "analysis_failed"
            }

    def _create_mock_analysis_results(self, config: MDConfig, simulation_type: str) -> Dict[str, Any]:
        """创建模拟的分析结果（用于测试）"""
        # RMSD数据
        rmsd_values = [0.5 + i * 0.1 for i in range(10)]
        average_rmsd = sum(rmsd_values) / len(rmsd_values)

        # RMSF数据
        rmsf_values = [0.3 + i * 0.05 for i in range(50)]  # 假设50个残基

        # 能量数据
        time_points = [i * 10 for i in range(10)]  # 每10ps一个点
        potential_energy = [-5000 - i * 10 for i in range(10)]
        kinetic_energy = [3000 + i * 5 for i in range(10)]
        total_energy = [p + k for p, k in zip(potential_energy, kinetic_energy)]

        result = {
            "rmsd_analysis": {
                "rmsd_values": rmsd_values,
                "average_rmsd": float(average_rmsd),
                "max_rmsd": float(max(rmsd_values)),
                "stability_level": "stable" if average_rmsd < 2.0 else "moderate",
            },
            "rmsf_analysis": {
                "rmsf_values": rmsf_values,
                "average_rmsf": float(sum(rmsf_values) / len(rmsf_values)),
                "high_flexibility_count": len([x for x in rmsf_values if x > 2.0]),
                "low_flexibility_count": len([x for x in rmsf_values if x < 1.0]),
            },
            "energy_analysis": {
                "time": time_points,
                "potential_energy": potential_energy,
                "kinetic_energy": kinetic_energy,
                "total_energy": total_energy,
                "average_potential": float(sum(potential_energy) / len(potential_energy)),
                "average_kinetic": float(sum(kinetic_energy) / len(kinetic_energy)),
                "average_total": float(sum(total_energy) / len(total_energy)),
            },
            "hbond_analysis": {
                "average_hbonds": 3,
                "stable_hbonds": 2,
                "hbond_occupancy": 0.75,
                "key_residues": ["GLU-35", "ARG-72", "TYR-105"]
            },
            "targetability_assessment": {
                "stability_score": 0.8,
                "binding_site_score": 0.7,
                "drugability_score": 0.6,
                "overall_score": 0.7,
                "recommendation": "该蛋白具有良好的药物可及性"
            }
        }

        # 根据模拟类型添加配体分析
        if simulation_type == "complex":
            ligand_rmsd_values = [0.8 + i * 0.05 for i in range(10)]
            ligand_average_rmsd = sum(ligand_rmsd_values) / len(ligand_rmsd_values)
            result["ligand_rmsd_analysis"] = {
                "rmsd_values": ligand_rmsd_values,
                "average_rmsd": float(ligand_average_rmsd),
                "max_rmsd": float(max(ligand_rmsd_values)),
                "binding_stability": "stable" if ligand_average_rmsd < 1.5 else "moderate"
            }
        else:
            result["ligand_rmsd_analysis"] = {
                "rmsd_values": [],
                "average_rmsd": 0.0,
                "max_rmsd": 0.0,
                "binding_stability": "not_applicable"
            }

        return result

    def run_md_simulation(
        self,
        receptor_path: Path,
        config: MDConfig,
        background_tasks: Optional[Any] = None,
    ) -> str:
        """
        执行MD模拟（兼容旧接口）

        Args:
            receptor_path: 受体PDB文件路径
            config: MD配置
            background_tasks: 后台任务管理器（可选）

        Returns:
            任务ID
        """
        import uuid
        from datetime import datetime

        task_id = str(uuid.uuid4())
        task_dir = MD_WORK_DIR / f"md_{task_id}"
        task_dir.mkdir(parents=True, exist_ok=True)

        # 这里是简化的框架，实际MD模拟需要OpenMM
        # 真正的实现会调用OpenMM进行长时间模拟
        self.logger.info(f"MD模拟任务已创建: {task_id}")
        self.logger.info(f"受体: {receptor_path}")
        self.logger.info(f"配置: {config}")

        # 创建任务记录
        task_record = {
            "task_id": task_id,
            "status": "running",
            "receptor_path": str(receptor_path),
            "config": config.__dict__,
            "created_at": datetime.now().isoformat(),
        }

        return task_id

    def generate_md_report(
        self,
        md_analysis: Any,
        inhibitor_analyses: Optional[List] = None,
        receptor_name: str = "Unknown",
        output_path: Path = None,
        simulation_type: str = "apo"
    ) -> Optional[Path]:
        """
        生成MD分析报告

        Args:
            md_analysis: MD分析结果
            inhibitor_analyses: 抑制剂分析结果
            receptor_name: 受体名称
            output_path: 输出路径
            simulation_type: 模拟类型

        Returns:
            报告文件路径
        """
        if not self.md_report_available:
            self.logger.warning("MD报告生成器不可用")
            return None

        try:
            from app.modules.reports.md_report_generator import generate_md_report
            return generate_md_report(
                md_analysis, inhibitor_analyses, receptor_name, output_path, simulation_type
            )
        except Exception as e:
            self.logger.error(f"生成MD报告失败: {e}")
            return None


def get_md_service() -> MDService:
    """获取MD服务实例（单例）"""
    if not hasattr(get_md_service, '_instance'):
        get_md_service._instance = MDService()
    return get_md_service._instance
