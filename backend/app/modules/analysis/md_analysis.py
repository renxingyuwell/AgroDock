# -*- coding: utf-8 -*-
"""
MD轨迹分析模块

该模块负责：
1. RMSD分析（蛋白骨架RMSD随时间变化）
2. RMSF分析（每个残基的柔性）
3. 能量分析（总能量、动能、势能变化）
4. 构象集合提取（基于聚类分析）
5. 平衡态识别
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import logging
import numpy as np

import os
import base64
from app.modules.analysis.dynamic_pocket_analyzer import DynamicPocketAnalyzer
from app.modules.visualization.md_plot_generator import MDPlotGenerator

# 避免 Windows 下 KMeans 多线程死锁/内存泄漏
os.environ["OMP_NUM_THREADS"] = "1"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import rms, align
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
    MDAVAIL_AVAILABLE = True
except ImportError as e:
    MDAVAIL_AVAILABLE = False
    logger.warning(f"MDAnalysis导入失败: {e}，将使用简化分析方法")

try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn未安装，将使用简化聚类方法")


@dataclass
class RMSDAnalysis:
    """RMSD分析结果"""
    time_points: List[float]  # 时间点（ns）
    rmsd_values: List[float]  # RMSD值（Å）
    mean_rmsd: float  # 平均RMSD
    std_rmsd: float  # RMSD标准差
    equilibrium_start: Optional[float] = None  # 平衡态开始时间（ns）
    stability_level: str = "unknown"  # stable, moderate, unstable
    stability_score: float = 0.0  # 0-1，稳定性评分


@dataclass
class RMSFAnalysis:
    """RMSF分析结果"""
    residue_numbers: List[int]  # 残基编号
    residue_names: List[str]  # 残基名称
    rmsf_values: List[float]  # RMSF值（Å）
    mean_rmsf: float  # 平均RMSF
    high_flexibility_regions: List[Tuple[int, int]] = field(default_factory=list)  # 高柔性区域
    low_flexibility_regions: List[Tuple[int, int]] = field(default_factory=list)  # 低柔性区域（稳定结合位点）


@dataclass
class EnergyAnalysis:
    """能量分析结果"""
    time_points: List[float]  # 时间点（ns）
    total_energy: List[float]  # 总能量（kJ/mol）
    kinetic_energy: List[float]  # 动能（kJ/mol）
    potential_energy: List[float]  # 势能（kJ/mol）
    energy_converged: bool = False  # 能量是否收敛
    convergence_time: Optional[float] = None  # 收敛时间（ns）


@dataclass
class RgAnalysis:
    """回转半径分析"""
    time_points: List[float]
    rg_values: List[float]
    mean_rg: float
    std_rg: float


@dataclass
class HBondAnalysis:
    """氢键分析"""
    time_points: List[float]
    hbond_counts: List[int]
    mean_count: float
    max_count: int
    most_frequent_bonds: List[Dict] = field(default_factory=list)  # 频率最高的氢键 (res1, res2, occupancy)


@dataclass
class MDTrajectoryAnalysis:
    rmsd_analysis: Optional[RMSDAnalysis] = None
    rmsf_analysis: Optional[RMSFAnalysis] = None
    energy_analysis: Optional[EnergyAnalysis] = None
    rg_analysis: Optional[RgAnalysis] = None
    hbond_analysis: Optional[HBondAnalysis] = None
    ensemble_structures: List[Path] = field(default_factory=list)  # 提取的代表性构象
    analysis_summary: Dict = field(default_factory=dict)  # 分析总结
    pocket_analysis: Optional[Dict] = None
    dccm_analysis: Optional[Dict] = None
    pocket_plot: Optional[str] = None
    dccm_plot: Optional[str] = None


class MDAnalyzer:
    """MD轨迹分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.mdanalysis_available = MDAVAIL_AVAILABLE
        self.sklearn_available = SKLEARN_AVAILABLE
    
    def analyze_trajectory(
        self,
        trajectory_path: Path,
        topology_path: Path,
        reference_structure: Optional[Path] = None,
        start_time_ns: float = 0.0,
        end_time_ns: Optional[float] = None
    ) -> MDTrajectoryAnalysis:
        """
        分析MD轨迹
        
        Args:
            trajectory_path: 轨迹文件路径（OpenMM使用.dcd格式）
            topology_path: 拓扑文件路径（OpenMM使用.pdb格式）
            reference_structure: 参考结构路径（用于RMSD计算，默认使用第一帧）
            start_time_ns: 分析起始时间（ns）
            end_time_ns: 分析结束时间（ns，None表示到轨迹末尾）
            
        Returns:
            MDTrajectoryAnalysis对象
        """
        if not self.mdanalysis_available:
            self.logger.warning("MDAnalysis未安装，使用简化分析方法")
            return self._simplified_analysis(trajectory_path, topology_path)
        
        # 验证文件存在性和有效性
        if not trajectory_path.exists():
            raise FileNotFoundError(f"轨迹文件不存在: {trajectory_path}")
        
        if not topology_path.exists():
            raise FileNotFoundError(f"拓扑文件不存在: {topology_path}")
        
        # 检查DCD文件大小和有效性
        file_size = trajectory_path.stat().st_size
        if file_size == 0:
            raise ValueError(f"DCD文件大小为0字节，可能模拟未正确完成或输出频率设置不当: {trajectory_path}")
        
        # 检查DCD文件头部（至少应该有头部信息）
        if file_size < 100:
            raise ValueError(f"DCD文件太小（{file_size}字节），可能不完整: {trajectory_path}")
        
        # 尝试读取DCD文件头部验证格式
        try:
            with open(trajectory_path, 'rb') as f:
                header = f.read(100)
                # DCD文件应该以特定字节开头
                if len(header) < 4:
                    raise ValueError(f"DCD文件头部太短，文件可能损坏: {trajectory_path}")
        except Exception as header_error:
            self.logger.warning(f"读取DCD文件头部失败: {header_error}")
        
        try:
            # 加载轨迹
            u = mda.Universe(str(topology_path), str(trajectory_path))
            
            # 选择蛋白骨架（CA原子）
            protein = u.select_atoms("protein and name CA")
            
            if len(protein) == 0:
                self.logger.warning("未找到蛋白骨架原子，尝试选择所有蛋白原子")
                protein = u.select_atoms("protein")
            
            # RMSD分析
            rmsd_analysis = self._analyze_rmsd(u, protein, reference_structure, start_time_ns, end_time_ns)
            
            # RMSF分析
            rmsf_analysis = self._analyze_rmsf(u, protein, start_time_ns, end_time_ns)
            
            # 能量分析（如果能量文件可用）
            energy_analysis = None
            energy_file = trajectory_path.parent / "md.edr"
            if energy_file.exists():
                try:
                    energy_analysis = self._analyze_energy(energy_file, start_time_ns, end_time_ns)
                except Exception as e:
                    self.logger.warning(f"能量分析失败: {e}")
            
            # 生成分析总结
            summary = self._generate_summary(rmsd_analysis, rmsf_analysis, energy_analysis)

            # Rg 分析
            rg_analysis = None
            try:
                rg_analysis = self._analyze_rg(u, protein, start_time_ns, end_time_ns)
            except Exception as e:
                self.logger.warning(f"Rg分析失败: {e}")

            # 氢键分析
            hbond_analysis = None
            try:
                hbond_analysis = self._analyze_hbonds(u, protein, start_time_ns, end_time_ns)
            except Exception as e:
                self.logger.warning(f"氢键分析失败: {e}")

            # 动态口袋与变构分析
            pocket_analysis = None
            dccm_analysis = None
            pocket_plot = None
            dccm_plot = None
            
            try:
                dyn_analyzer = DynamicPocketAnalyzer()
                plot_gen = MDPlotGenerator()
                
                # Dynamic Pocket
                pocket_analysis = dyn_analyzer.analyze_pocket_volume_evolution(str(trajectory_path), str(topology_path))
                if "values" in pocket_analysis and len(pocket_analysis["values"]) > 0:
                     img_bytes = plot_gen.generate_pocket_evolution_plot(
                         pocket_analysis["time"], 
                         pocket_analysis["values"], 
                         pocket_analysis["metric_name"]
                     )
                     pocket_plot = base64.b64encode(img_bytes).decode('utf-8')

                # DCCM
                dccm_analysis = dyn_analyzer.calculate_dccm(str(trajectory_path), str(topology_path))
                if "correlation_matrix" in dccm_analysis:
                     img_bytes = plot_gen.generate_dccm_heatmap(dccm_analysis["correlation_matrix"])
                     dccm_plot = base64.b64encode(img_bytes).decode('utf-8')
                     
            except Exception as e:
                self.logger.warning(f"高级MD分析(Pocket/DCCM)失败: {e}")

            # 自动执行聚类提取构象
            ensemble_structures = []
            try:
                if self.sklearn_available:
                     # 默认提取 3 个代表性构象
                     output_dir = trajectory_path.parent / "ensemble"
                     output_dir.mkdir(exist_ok=True)
                     ensemble_structures = self._extract_clustered_structures(u, protein, 3, output_dir)
            except Exception as e:
                 self.logger.warning(f"自动聚类失败: {e}")
            
            return MDTrajectoryAnalysis(
                rmsd_analysis=rmsd_analysis,
                rmsf_analysis=rmsf_analysis,
                energy_analysis=energy_analysis,
                rg_analysis=rg_analysis,
                hbond_analysis=hbond_analysis,
                ensemble_structures=ensemble_structures,

                analysis_summary=summary,
                pocket_analysis=pocket_analysis,
                dccm_analysis=dccm_analysis,
                pocket_plot=pocket_plot,
                dccm_plot=dccm_plot
            )
            
            
        except OSError as e:
            if "premature EOF" in str(e):
                self.logger.warning(f"轨迹文件损坏或未完成写入 (EOF): {trajectory_path}. 分析已跳过。")
            else:
                self.logger.error(f"轨迹分析IO错误: {e}")
            return MDTrajectoryAnalysis()
        except Exception as e:
            self.logger.error(f"轨迹分析失败: {e}", exc_info=True)
            return MDTrajectoryAnalysis()
    
    def _analyze_rmsd(
        self,
        universe: mda.Universe,
        selection: mda.AtomGroup,
        reference_structure: Optional[Path],
        start_time_ns: float,
        end_time_ns: Optional[float]
    ) -> RMSDAnalysis:
        """分析RMSD"""
        try:
            # 设置参考结构
            if reference_structure and reference_structure.exists():
                ref = mda.Universe(str(reference_structure))
                ref_selection = ref.select_atoms("protein and name CA")
                if len(ref_selection) == 0:
                    ref_selection = ref.select_atoms("protein")
                # 关键修复：保存参考坐标快照（深拷贝）
                ref_positions = ref_selection.positions.copy()
            else:
                # 使用第一帧作为参考
                universe.trajectory[0]
                # 关键修复：保存参考坐标快照（深拷贝），而非 selection.copy()
                # selection.copy() 只复制原子选择，坐标仍会随遍历变化
                ref_positions = selection.positions.copy()
            
            # 计算RMSD
            rmsd_values = []
            time_points = []
            
            # 根据轨迹实际帧数和时间步长计算帧范围
            # 注意：不能假设每帧1ps，需要从轨迹本身获取时间信息
            total_frames = len(universe.trajectory)
            if total_frames == 0:
                self.logger.warning("轨迹文件无帧数据")
                return RMSDAnalysis(time_points=[], rmsd_values=[], mean_rmsd=0.0, std_rmsd=0.0)
            
            # 获取轨迹时间步长
            universe.trajectory[0]
            first_time = universe.trajectory.time
            if total_frames > 1:
                universe.trajectory[1]
                dt = universe.trajectory.time - first_time
            else:
                dt = 1.0  # 默认 1 ps
            
            # 根据时间计算帧范围
            start_frame = int((start_time_ns * 1000) / dt) if dt > 0 else 0
            end_frame = int((end_time_ns * 1000) / dt) if end_time_ns and dt > 0 else None
            
            # 确保帧范围有效
            start_frame = max(0, min(start_frame, total_frames - 1))
            if end_frame is not None:
                end_frame = min(end_frame, total_frames)
            
            for ts in universe.trajectory[start_frame:end_frame]:
                # 关键修复：使用保存的参考坐标快照
                rmsd = rms.rmsd(
                    selection.positions,
                    ref_positions,
                    center=True,
                    superposition=True
                )
                rmsd_values.append(float(rmsd))
                time_points.append(ts.time / 1000.0)  # 转换为ns
            
            if not rmsd_values:
                # 如果切片失败，使用所有帧
                self.logger.info("帧切片为空，使用所有帧进行 RMSD 分析")
                for ts in universe.trajectory:
                    rmsd = rms.rmsd(
                        selection.positions,
                        ref_positions,  # 使用保存的参考坐标
                        center=True,
                        superposition=True
                    )
                    rmsd_values.append(float(rmsd))
                    time_points.append(ts.time / 1000.0)
            
            rmsd_array = np.array(rmsd_values)
            mean_rmsd = float(np.mean(rmsd_array))
            std_rmsd = float(np.std(rmsd_array))
            
            # 识别平衡态（RMSD稳定后的区间）
            equilibrium_start = self._identify_equilibrium(time_points, rmsd_values)
            
            # 评估稳定性（传递蛋白大小以使用动态阈值）
            protein_size = len(selection.residues) if hasattr(selection, 'residues') else 0
            stability_level, stability_score = self._assess_stability(rmsd_array, protein_size)
            
            return RMSDAnalysis(
                time_points=time_points,
                rmsd_values=rmsd_values,
                mean_rmsd=mean_rmsd,
                std_rmsd=std_rmsd,
                equilibrium_start=equilibrium_start,
                stability_level=stability_level,
                stability_score=stability_score
            )
            
        except Exception as e:
            self.logger.error(f"RMSD分析失败: {e}", exc_info=True)
            return RMSDAnalysis(
                time_points=[],
                rmsd_values=[],
                mean_rmsd=0.0,
                std_rmsd=0.0
            )
    
    def _analyze_rmsf(
        self,
        universe: mda.Universe,
        selection: mda.AtomGroup,
        start_time_ns: float,
        end_time_ns: Optional[float]
    ) -> RMSFAnalysis:
        """分析RMSF"""
        try:
            # 计算RMSF
            rmsf_calc = rms.RMSF(selection)
            
            start_frame = int(start_time_ns * 1000)
            end_frame = None
            if end_time_ns:
                end_frame = int(end_time_ns * 1000)
            
            rmsf_calc.run(start=start_frame, stop=end_frame)
            rmsf_values = rmsf_calc.results.rmsf.tolist()
            
            # 获取残基信息
            residue_numbers = []
            residue_names = []
            for residue in selection.residues:
                residue_numbers.append(int(residue.resnum))
                residue_names.append(str(residue.resname))
            
            mean_rmsf = float(np.mean(rmsf_values))
            
            # 识别高/低柔性区域
            high_flexibility_regions = self._identify_flexibility_regions(
                residue_numbers, rmsf_values, threshold=mean_rmsf * 1.5, high=True
            )
            low_flexibility_regions = self._identify_flexibility_regions(
                residue_numbers, rmsf_values, threshold=mean_rmsf * 0.7, high=False
            )
            
            return RMSFAnalysis(
                residue_numbers=residue_numbers,
                residue_names=residue_names,
                rmsf_values=rmsf_values,
                mean_rmsf=mean_rmsf,
                high_flexibility_regions=high_flexibility_regions,
                low_flexibility_regions=low_flexibility_regions
            )
            
        except Exception as e:
            self.logger.error(f"RMSF分析失败: {e}", exc_info=True)
            return RMSFAnalysis(
                residue_numbers=[],
                residue_names=[],
                rmsf_values=[],
                mean_rmsf=0.0
            )


    def _analyze_rg(
        self,
        universe: mda.Universe,
        selection: mda.AtomGroup,
        start_time_ns: float,
        end_time_ns: Optional[float]
    ) -> RgAnalysis:
        """分析回转半径 (Radius of Gyration) - Custom Implementation"""
        try:
            start_frame = int(start_time_ns * 1000)
            end_frame = int(end_time_ns * 1000) if end_time_ns else universe.trajectory.n_frames
            
            time_points = []
            rg_values = []
            
            masses = selection.masses
            total_mass = np.sum(masses)
            
            # Iterate through trajectory
            for ts in universe.trajectory[start_frame:end_frame]:
                time_points.append(ts.time / 1000.0)
                
                # Calculate Center of Mass
                com = selection.center_of_mass()
                
                # Calculate Rg
                # Rg^2 = sum(m_i * |r_i - r_com|^2) / M
                diff = selection.positions - com
                sq_dist = np.sum(diff**2, axis=1) # (N,)
                sq_rg = np.sum(masses * sq_dist) / total_mass
                rg = float(np.sqrt(sq_rg))
                
                rg_values.append(rg)
            
            if not rg_values:
                 return RgAnalysis([], [], 0.0, 0.0)

            mean_rg = float(np.mean(rg_values))
            std_rg = float(np.std(rg_values))
            
            return RgAnalysis(
                time_points=time_points,
                rg_values=rg_values,
                mean_rg=mean_rg,
                std_rg=std_rg
            )
        except Exception as e:
            self.logger.error(f"Rg分析失败: {e}", exc_info=True)
            return RgAnalysis([], [], 0.0, 0.0)

    def _analyze_hbonds(
        self,
        universe: mda.Universe,
        selection: mda.AtomGroup,
        start_time_ns: float,
        end_time_ns: Optional[float]
    ) -> HBondAnalysis:
        """
        分析氢键 (Hydrogen Bonds)
        
        增强功能：
        - 检测氢原子是否存在
        - 详细日志记录分析过程
        - 更健壮的错误处理
        """
        try:
            # 检测氢原子是否存在
            hydrogen_atoms = universe.select_atoms("element H or name H*")
            if len(hydrogen_atoms) == 0:
                self.logger.warning("系统中未检测到氢原子，氢键分析可能不准确！建议使用 PDBFixer 添加氢原子。")
            else:
                self.logger.info(f"检测到 {len(hydrogen_atoms)} 个氢原子")
            
            # 获取蛋白原子统计
            protein_atoms = universe.select_atoms("protein")
            self.logger.info(f"蛋白原子数: {len(protein_atoms)}, 残基数: {len(protein_atoms.residues) if hasattr(protein_atoms, 'residues') else 'N/A'}")
            # 补充缺失的电荷信息（如果拓扑中没有），以允许HydrogenBondAnalysis运行
            try:
                if not hasattr(universe.atoms, "charges"):
                     universe.add_TopologyAttr("charges", np.zeros(len(universe.atoms)))
            except Exception:
                pass

            # 检查是否有键信息，如果没有则猜测 (OpenMM PDB可能缺少CONECT)
            try:
                if not hasattr(universe.atoms, "bonds") or len(universe.atoms.bonds) == 0:
                    self.logger.info("拓扑缺少键信息，尝试猜测键连接...")
                    
                    # 1. 确保有元素信息 (猜测键需要范德华半径，依赖元素)
                    if not hasattr(universe.atoms, "elements") or len(universe.atoms.elements) == 0 or all(e == '' for e in universe.atoms.elements):
                        self.logger.info("缺少元素信息，尝试猜测...")
                        universe.guess_TopologyAttrs(to_guess=['elements'])

                    # 2. 清洗数据：确保 types 和 names 是字符串 (修复 'list' object has no attribute 'upper')
                    # 有时 PDBParser 解析出的某些属性可能类型异常
                    try:
                        # 强制转换 types 为字符串
                        if hasattr(universe.atoms, "types"):
                             universe.atoms.types = np.array([str(t) for t in universe.atoms.types], dtype=object)
                        # 强制转换 names 为字符串
                        if hasattr(universe.atoms, "names"):
                             universe.atoms.names = np.array([str(n) for n in universe.atoms.names], dtype=object)
                    except Exception as e:
                        self.logger.warning(f"清洗拓扑数据时发生警告: {e}")

                    # 3. 猜测键
                    universe.guess_TopologyAttrs(to_guess=['bonds'])
            except Exception as e:
                self.logger.warning(f"猜测键信息失败: {e}")

            # 蛋白内部氢键分析
            # 使用两套条件：标准条件和宽松条件
            standard_cutoff = 3.0
            standard_angle = 150.0
            relaxed_cutoff = 3.5
            relaxed_angle = 120.0
            
            hbond_result = None
            used_relaxed = False
            
            # 首先尝试标准条件
            try:
                hb_calc = HydrogenBondAnalysis(
                    universe=universe,
                    between=["protein", "protein"],
                    d_a_cutoff=standard_cutoff,
                    d_h_a_angle_cutoff=standard_angle
                )
                
                start_frame = int(start_time_ns * 1000)
                end_frame = int(end_time_ns * 1000) if end_time_ns else None
                
                hb_calc.run(start=start_frame, stop=end_frame)
                
                # 检查是否找到氢键
                counts = hb_calc.count_by_time()
                times = np.atleast_1d(counts[0])
                counts_val = np.atleast_1d(counts[1])
                
                if np.sum(counts_val) == 0:
                    # 标准条件未找到氢键，尝试宽松条件
                    self.logger.info(f"标准条件 (距离<{standard_cutoff}Å, 角度>{standard_angle}°) 未找到氢键，尝试宽松条件...")
                    raise ValueError("No H-bonds with standard criteria")
                
                time_points = [float(t)/1000.0 for t in times]
                hbond_counts = [int(c) for c in counts_val]
                
                hbond_result = HBondAnalysis(
                    time_points=time_points,
                    hbond_counts=hbond_counts,
                    mean_count=float(np.mean(hbond_counts)),
                    max_count=int(np.max(hbond_counts)) if hbond_counts else 0,
                    most_frequent_bonds=[]
                )
                self.logger.info(f"标准条件找到氢键，平均数量: {hbond_result.mean_count:.1f}")
                
            except Exception as e:
                # 标准条件失败，尝试宽松条件
                self.logger.info(f"使用宽松条件 (距离<{relaxed_cutoff}Å, 角度>{relaxed_angle}°) 重新分析...")
                
                try:
                    hb_calc_relaxed = HydrogenBondAnalysis(
                        universe=universe,
                        between=["protein", "protein"],
                        d_a_cutoff=relaxed_cutoff,
                        d_h_a_angle_cutoff=relaxed_angle
                    )
                    
                    start_frame = int(start_time_ns * 1000)
                    end_frame = int(end_time_ns * 1000) if end_time_ns else None
                    
                    hb_calc_relaxed.run(start=start_frame, stop=end_frame)
                    
                    counts = hb_calc_relaxed.count_by_time()
                    times = np.atleast_1d(counts[0])
                    counts_val = np.atleast_1d(counts[1])
                    
                    time_points = [float(t)/1000.0 for t in times]
                    hbond_counts = [int(c) for c in counts_val]
                    
                    used_relaxed = True
                    hbond_result = HBondAnalysis(
                        time_points=time_points,
                        hbond_counts=hbond_counts,
                        mean_count=float(np.mean(hbond_counts)),
                        max_count=int(np.max(hbond_counts)) if hbond_counts else 0,
                        most_frequent_bonds=[]
                    )
                    
                    if np.sum(counts_val) > 0:
                        self.logger.info(f"宽松条件找到氢键，平均数量: {hbond_result.mean_count:.1f}")
                    else:
                        self.logger.warning("即使使用宽松条件也未找到氢键。这可能表明蛋白结构高度无序或氢原子缺失。")
                        
                except Exception as e2:
                    self.logger.warning(f"宽松条件分析也失败: {e2}")
                    # 返回空结果而不是抛出异常
                    hbond_result = HBondAnalysis(
                        time_points=[],
                        hbond_counts=[],
                        mean_count=0.0,
                        max_count=0,
                        most_frequent_bonds=[]
                    )
            
            return hbond_result
        except Exception as e:
            # logging done in caller
            raise e
    def _analyze_energy(
        self,
        energy_file: Path,
        start_time_ns: float,
        end_time_ns: Optional[float]
    ) -> Optional[EnergyAnalysis]:
        """分析能量文件（OpenMM使用CSV格式）"""
        # OpenMM使用CSV格式存储能量数据，可以直接解析
        # 如果文件是CSV格式，尝试解析
        try:
            import csv
            if energy_file.suffix.lower() == '.csv':
                energies = {}
                with energy_file.open('r') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        for key, value in row.items():
                            if key not in energies:
                                energies[key] = []
                            try:
                                energies[key].append(float(value))
                            except (ValueError, TypeError):
                                pass
                if energies:
                    return EnergyAnalysis(
                        potential_energy=energies.get('Potential Energy (kJ/mole)', []),
                        kinetic_energy=energies.get('Kinetic Energy (kJ/mole)', []),
                        total_energy=energies.get('Total Energy (kJ/mole)', []),
                        temperature=energies.get('Temperature (K)', []),
                    )
        except Exception as e:
            self.logger.debug(f"解析能量文件失败: {e}")
        return None
    
    def _identify_equilibrium(self, time_points: List[float], rmsd_values: List[float]) -> Optional[float]:
        """识别平衡态开始时间"""
        if len(rmsd_values) < 10:
            return None
        
        # 使用滑动窗口方法：找到RMSD变化率最小的区间
        window_size = min(20, len(rmsd_values) // 5)
        min_variance = float('inf')
        equilibrium_start_idx = 0
        
        for i in range(len(rmsd_values) - window_size):
            window_rmsd = rmsd_values[i:i+window_size]
            variance = np.var(window_rmsd)
            if variance < min_variance:
                min_variance = variance
                equilibrium_start_idx = i
        
        if equilibrium_start_idx < len(time_points):
            return time_points[equilibrium_start_idx]
        return None
    
    def _assess_stability(self, rmsd_array: np.ndarray, protein_size: int = 0) -> Tuple[str, float]:
        """
        评估蛋白稳定性
        
        Args:
            rmsd_array: RMSD 值数组
            protein_size: 蛋白残基数（用于动态阈值计算）
        
        Returns:
            (stability_level, stability_score): 稳定性等级和评分
        
        科学依据:
        - 小蛋白 (<100 残基): 通常 RMSD < 1.5 Å 视为稳定
        - 中等蛋白 (100-300 残基): RMSD < 2.0 Å 视为稳定
        - 大蛋白 (>300 残基): RMSD < 3.0 Å 仍可能稳定（柔性区域贡献更大）
        """
        if len(rmsd_array) == 0:
            return "unknown", 0.0
        
        mean_rmsd = float(np.mean(rmsd_array))
        std_rmsd = float(np.std(rmsd_array))
        
        # 特殊处理：当 RMSD 极小时（< 0.1 Å），说明蛋白几乎没有构象变化
        # 这可能意味着模拟时间太短或存在问题，但结构确实稳定
        if mean_rmsd < 0.1:
            self.logger.info(f"RMSD 极小 ({mean_rmsd:.4f} Å)，判定为极稳定结构")
            return "stable", 1.0
        
        # 动态计算稳定性阈值
        if protein_size > 0:
            # 根据蛋白大小调整阈值：log(残基数) 作为基准
            # 100 残基 → base ~1.6 Å; 300 残基 → base ~2.5 Å; 600 残基 → base ~2.8 Å
            base_threshold = 0.8 + np.log10(max(protein_size, 50)) * 0.7
            # 限制阈值范围在 [1.5, 4.0] Å
            base_threshold = max(1.5, min(base_threshold, 4.0))
            self.logger.info(f"蛋白大小 {protein_size} 残基，动态阈值: {base_threshold:.2f} Å")
        else:
            # 无蛋白大小信息时使用默认阈值
            base_threshold = 2.5
        
        # 变异系数（CV）反映 RMSD 的波动程度
        cv = std_rmsd / mean_rmsd if mean_rmsd > 0 else 1.0
        
        # 综合评分计算
        # 1. RMSD 评分 (0-1): 越接近 0 越好
        rmsd_score = max(0, 1.0 - (mean_rmsd / (base_threshold * 2)))
        
        # 2. 稳定性评分 (0-1): CV 越低越稳定
        cv_score = max(0, 1.0 - cv * 2)  # CV < 0.5 时有正分
        
        # 3. 综合评分 (加权平均)
        stability_score = rmsd_score * 0.6 + cv_score * 0.4
        stability_score = max(0.0, min(1.0, stability_score))  # 限制在 [0, 1]
        
        # 根据综合评分和阈值判断等级
        if mean_rmsd < base_threshold * 0.8 and cv < 0.25:
            stability_level = "stable"
        elif mean_rmsd < base_threshold * 1.2 and cv < 0.4:
            stability_level = "moderate"
        else:
            stability_level = "unstable"
        
        self.logger.info(f"稳定性评估: RMSD={mean_rmsd:.3f}Å, CV={cv:.3f}, score={stability_score:.2f} -> {stability_level}")
        
        return stability_level, float(stability_score)
    
    def _identify_flexibility_regions(
        self,
        residue_numbers: List[int],
        rmsf_values: List[float],
        threshold: float,
        high: bool = True
    ) -> List[Tuple[int, int]]:
        """识别柔性区域"""
        regions = []
        in_region = False
        region_start = None
        
        for i, (resnum, rmsf) in enumerate(zip(residue_numbers, rmsf_values)):
            if high:
                condition = rmsf > threshold
            else:
                condition = rmsf < threshold
            
            if condition:
                if not in_region:
                    region_start = resnum
                    in_region = True
            else:
                if in_region:
                    regions.append((region_start, residue_numbers[i-1]))
                    in_region = False
        
        if in_region:
            regions.append((region_start, residue_numbers[-1]))
        
        return regions
    
    def extract_ensemble_structures(
        self,
        trajectory_path: Path,
        topology_path: Path,
        num_structures: int = 10,
        method: str = "cluster"
    ) -> List[Path]:
        """
        从轨迹中提取代表性构象集合
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            num_structures: 提取的构象数量
            method: 提取方法（cluster, uniform）
            
        Returns:
            构象PDB文件路径列表
        """
        if not self.mdanalysis_available:
            self.logger.warning("MDAnalysis未安装，无法提取构象集合")
            return []
        
        try:
            u = mda.Universe(str(topology_path), str(trajectory_path))
            protein = u.select_atoms("protein")
            
            output_dir = trajectory_path.parent / "ensemble"
            output_dir.mkdir(exist_ok=True)
            
            if method == "cluster" and self.sklearn_available:
                return self._extract_clustered_structures(
                    u, protein, num_structures, output_dir
                )
            else:
                return self._extract_uniform_structures(
                    u, num_structures, output_dir
                )
                
        except OSError as e:
            if "premature EOF" in str(e):
                self.logger.warning(f"无法提取构象：轨迹文件可能损坏 (EOF): {trajectory_path}")
            else:
                self.logger.error(f"提取构象IO错误: {e}")
            return []
        except Exception as e:
            self.logger.error(f"提取构象集合失败: {e}", exc_info=True)
            return []
    
    def extract_trajectory_frames(
        self,
        trajectory_path: Path,
        topology_path: Path,
        num_frames: int = 20,
        output_dir: Optional[Path] = None
    ) -> List[str]:
        """
        从轨迹中提取关键帧用于动态播放
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            num_frames: 提取的帧数量
            output_dir: 输出目录（可选）
            
        Returns:
            PDB 内容字符串列表（每帧一个）
        """
        if not self.mdanalysis_available:
            self.logger.warning("MDAnalysis 未安装，无法提取轨迹帧")
            return []
        
        try:
            import tempfile
            import os
            
            u = mda.Universe(str(topology_path), str(trajectory_path))
            protein = u.select_atoms("protein")
            
            total_frames = len(u.trajectory)
            if total_frames == 0:
                self.logger.warning("轨迹文件无帧")
                return []
            
            # 计算采样间隔
            step = max(1, total_frames // num_frames)
            frame_indices = list(range(0, total_frames, step))[:num_frames]
            
            self.logger.info(f"提取轨迹帧：总帧数={total_frames}, 提取={len(frame_indices)}帧")
            
            pdb_contents = []
            
            for frame_idx in frame_indices:
                try:
                    u.trajectory[frame_idx]
                    
                    # 将当前帧写入临时文件，然后读取内容
                    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
                        tmp_path = tmp.name
                    
                    try:
                        protein.write(tmp_path)
                        with open(tmp_path, 'r') as f:
                            pdb_content = f.read()
                        pdb_contents.append(pdb_content)
                    finally:
                        # 清理临时文件
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    
                except Exception as e:
                    self.logger.debug(f"提取帧 {frame_idx} 失败: {e}")
                    continue
            
            self.logger.info(f"成功提取 {len(pdb_contents)} 个轨迹帧")
            return pdb_contents
            
        except Exception as e:
            self.logger.error(f"提取轨迹帧失败: {e}", exc_info=True)
            return []
    
    def _extract_clustered_structures(
        self,
        universe: mda.Universe,
        selection: mda.AtomGroup,
        num_structures: int,
        output_dir: Path
    ) -> List[Path]:
        """使用聚类方法提取代表性构象"""
        try:
            # 采样轨迹（避免内存问题）
            n_frames = len(universe.trajectory)
            sample_interval = max(1, n_frames // (num_structures * 10))
            
            coordinates = []
            frame_indices = []
            
            for i, ts in enumerate(universe.trajectory[::sample_interval]):
                coordinates.append(selection.positions.flatten())
                frame_indices.append(i * sample_interval)
            
            coordinates = np.array(coordinates)
            
            # K-means聚类
            kmeans = KMeans(n_clusters=num_structures, random_state=42)
            kmeans.fit(coordinates)
            
            # 找到每个簇的中心帧
            cluster_centers = kmeans.cluster_centers_
            structures = []
            
            for cluster_id in range(num_structures):
                # 找到最接近簇中心的帧
                distances = np.linalg.norm(coordinates - cluster_centers[cluster_id], axis=1)
                closest_idx = np.argmin(distances)
                frame_idx = frame_indices[closest_idx]
                
                # 提取该帧
                universe.trajectory[frame_idx]
                output_path = output_dir / f"cluster_{cluster_id}.pdb"
                selection.write(str(output_path))
                structures.append(output_path)
            
            return structures
            
        except Exception as e:
            self.logger.warning(f"聚类提取失败，使用均匀采样: {e}")
            return self._extract_uniform_structures(universe, num_structures, output_dir)
    
    def _extract_uniform_structures(
        self,
        universe: mda.Universe,
        num_structures: int,
        output_dir: Path
    ) -> List[Path]:
        """均匀采样提取构象"""
        structures = []
        n_frames = len(universe.trajectory)
        step = max(1, n_frames // num_structures)
        
        protein = universe.select_atoms("protein")
        
        for i in range(0, n_frames, step):
            if len(structures) >= num_structures:
                break
            
            universe.trajectory[i]
            output_path = output_dir / f"frame_{len(structures)}.pdb"
            protein.write(str(output_path))
            structures.append(output_path)
        
        return structures
    
    def _simplified_analysis(
        self,
        trajectory_path: Path,
        topology_path: Path
    ) -> MDTrajectoryAnalysis:
        """简化分析方法（当MDAnalysis不可用时）"""
        self.logger.info("使用简化分析方法")
        return MDTrajectoryAnalysis(
            analysis_summary={
                "method": "simplified",
                "note": "MDAnalysis未安装，无法进行详细分析"
            }
        )
    
    def _generate_summary(
        self,
        rmsd_analysis: Optional[RMSDAnalysis],
        rmsf_analysis: Optional[RMSFAnalysis],
        energy_analysis: Optional[EnergyAnalysis]
    ) -> Dict:
        """生成分析总结"""
        summary = {}
        
        if rmsd_analysis:
            summary["rmsd"] = {
                "mean": rmsd_analysis.mean_rmsd,
                "std": rmsd_analysis.std_rmsd,
                "stability": rmsd_analysis.stability_level,
                "stability_score": rmsd_analysis.stability_score,
                "equilibrium_start_ns": rmsd_analysis.equilibrium_start
            }
        
        if rmsf_analysis:
            summary["rmsf"] = {
                "mean": rmsf_analysis.mean_rmsf,
                "high_flexibility_regions": len(rmsf_analysis.high_flexibility_regions),
                "low_flexibility_regions": len(rmsf_analysis.low_flexibility_regions)
            }
        
        if energy_analysis:
            summary["energy"] = {
                "converged": energy_analysis.energy_converged,
                "convergence_time_ns": energy_analysis.convergence_time
            }
        
        return summary

    def generate_rmsf_colored_pdb(
        self,
        topology_path: Path,
        rmsf_values: List[float],
        residue_numbers: List[int],
        output_path: Path
    ) -> Optional[Path]:
        """
        生成 RMSF 着色的 PDB 文件
        
        将 RMSF 值归一化后写入 PDB 的 B-factor 列，前端可直接按 B-factor 着色。
        归一化范围：0（最低柔性）到 100（最高柔性）
        
        Args:
            topology_path: 原始拓扑 PDB 路径
            rmsf_values: 每个残基的 RMSF 值
            residue_numbers: 残基编号列表
            output_path: 输出 PDB 路径
            
        Returns:
            成功返回输出路径，失败返回 None
        """
        try:
            if not self.mdanalysis_available:
                self.logger.warning("MDAnalysis 不可用，无法生成着色 PDB")
                return None
            
            # 归一化 RMSF 值到 0-100 范围
            rmsf_array = np.array(rmsf_values)
            rmsf_min = np.min(rmsf_array)
            rmsf_max = np.max(rmsf_array)
            
            # 避免除零
            if rmsf_max - rmsf_min < 0.001:
                # 如果所有值几乎相同，使用中间值
                normalized_rmsf = np.ones_like(rmsf_array) * 50.0
                self.logger.info(f"RMSF 值范围极小 ({rmsf_min:.3f} - {rmsf_max:.3f})，使用统一着色")
            else:
                # 线性归一化到 0-100
                normalized_rmsf = (rmsf_array - rmsf_min) / (rmsf_max - rmsf_min) * 100.0
                self.logger.info(f"RMSF 归一化: 原始范围 [{rmsf_min:.3f}, {rmsf_max:.3f}] -> [0, 100]")
            
            # 创建残基号到归一化 RMSF 的映射
            rmsf_map = dict(zip(residue_numbers, normalized_rmsf.tolist()))
            
            # 读取原始 PDB
            u = mda.Universe(str(topology_path))
            
            # 为每个原子设置 B-factor（使用所属残基的归一化 RMSF 值）
            for atom in u.atoms:
                resnum = atom.resnum
                if resnum in rmsf_map:
                    atom.tempfactor = rmsf_map[resnum]
                else:
                    atom.tempfactor = 0.0
            
            # 写入新 PDB
            protein = u.select_atoms("protein")
            protein.write(str(output_path))
            
            self.logger.info(f"已生成 RMSF 着色 PDB: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"生成 RMSF 着色 PDB 失败: {e}")
            return None

    def analyze_pca(
        self,
        trajectory_path: Path,
        topology_path: Path,
        n_components: int = 3,
        selection: str = "protein and name CA"
    ) -> Optional[Dict]:
        """
        主成分分析 (Principal Component Analysis, PCA)
        
        ===== 科学意义 =====
        PCA 是分子动力学轨迹分析中最重要的降维技术之一：
        
        1. **识别主要运动模式**：
           - 蛋白在模拟过程中会产生大量构象变化
           - PCA 将这些变化分解为若干"主成分"
           - PC1（第一主成分）代表最大幅度的集体运动
           - PC2、PC3 代表次要的运动模式
        
        2. **构象采样评估**：
           - 通过 PC1 vs PC2 散点图可以观察构象空间的采样情况
           - 如果点分布在多个"簇"中，说明蛋白在多个构象态间转换
           - 如果点分布紧凑，说明构象变化较小
        
        3. **方差贡献**：
           - 如果 PC1+PC2 解释了 >60% 的方差，说明主要运动模式被捕获
           - 这有助于理解蛋白的功能性构象变化
        
        4. **药物设计应用**：
           - 高柔性区域（与主成分相关的残基）可能影响药物结合
           - 可用于识别变构位点
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            n_components: 主成分数量（默认 3，通常 PC1+PC2 足够）
            selection: 原子选择字符串（默认 CA 原子，减少计算量）
            
        Returns:
            PCA 分析结果字典，包含：
            - variance_explained: 各主成分方差贡献比例
            - cumulative_variance: 累积方差贡献
            - pc1, pc2, pc3: 各帧在主成分空间的投影
            - time_points: 时间点
        """
        try:
            if not self.mdanalysis_available:
                self.logger.warning("MDAnalysis 不可用，无法进行 PCA 分析")
                return None
            
            from MDAnalysis.analysis import pca as mda_pca
            
            u = mda.Universe(str(topology_path), str(trajectory_path))
            atoms = u.select_atoms(selection)
            
            if len(atoms) == 0:
                self.logger.warning(f"选择器 '{selection}' 未选中任何原子")
                return None
            
            self.logger.info(f"开始 PCA 分析，选中 {len(atoms)} 个原子...")
            
            pca_analyzer = mda_pca.PCA(u, select=selection)
            pca_analyzer.run()
            
            # 提取方差贡献 (MDAnalysis 使用 cumulated_variance 和 results.variance)
            # cumulated_variance: 累积方差比例
            # results.variance: 各主成分的原始方差
            total_variance = np.sum(pca_analyzer.results.variance) if hasattr(pca_analyzer.results, 'variance') else np.sum(pca_analyzer.variance)
            
            # 计算每个主成分的方差比例
            if hasattr(pca_analyzer.results, 'variance'):
                individual_variance = pca_analyzer.results.variance[:n_components]
            else:
                individual_variance = pca_analyzer.variance[:n_components]
            
            variance_ratio = (individual_variance / total_variance).tolist() if total_variance > 0 else []
            
            # 累积方差 (使用 results.cumulated_variance 避免弃用警告)
            if hasattr(pca_analyzer.results, 'cumulated_variance'):
                cumulative_variance = pca_analyzer.results.cumulated_variance[:n_components].tolist()
            elif hasattr(pca_analyzer, 'cumulated_variance'):
                cumulative_variance = pca_analyzer.cumulated_variance[:n_components].tolist()
            else:
                cumulative_variance = np.cumsum(variance_ratio).tolist()
            
            # 投影到主成分空间
            transformed = pca_analyzer.transform(atoms, n_components)
            pc1 = transformed[:, 0].tolist()
            pc2 = transformed[:, 1].tolist() if n_components > 1 else []
            pc3 = transformed[:, 2].tolist() if n_components > 2 else []
            
            # 时间点
            time_points = [ts.time / 1000.0 for ts in u.trajectory]  # ns
            
            # ===== 自由能面 (FEL) 计算 =====
            # 基于 PC1-PC2 空间的概率密度估算自由能
            # F = -kT * ln(P)，其中 k=Boltzmann常数, T=温度, P=概率密度
            fel_data = None
            try:
                if len(pc1) > 10 and len(pc2) > 10:
                    pc1_arr = np.array(pc1)
                    pc2_arr = np.array(pc2)
                    
                    # 2D 直方图估计概率密度
                    n_bins = min(50, int(np.sqrt(len(pc1))))  # 自适应 bin 数
                    hist, xedges, yedges = np.histogram2d(pc1_arr, pc2_arr, bins=n_bins, density=True)
                    
                    # 避免 log(0)
                    hist[hist == 0] = hist[hist > 0].min() * 0.1
                    
                    # 计算自由能 (kT 单位，T=300K 时 kT ≈ 2.5 kJ/mol)
                    kT = 2.494  # kJ/mol at 300K
                    free_energy = -kT * np.log(hist)
                    
                    # 归一化：最低自由能设为 0
                    free_energy -= free_energy.min()
                    
                    # 限制最大值（避免极端值）
                    max_fe = 20.0  # kJ/mol
                    free_energy = np.clip(free_energy, 0, max_fe)
                    
                    # 创建网格中心点
                    x_centers = (xedges[:-1] + xedges[1:]) / 2
                    y_centers = (yedges[:-1] + yedges[1:]) / 2
                    
                    fel_data = {
                        "x": x_centers.tolist(),  # PC1 坐标
                        "y": y_centers.tolist(),  # PC2 坐标
                        "z": free_energy.T.tolist(),  # 自由能矩阵 (转置以匹配 x-y)
                        "unit": "kJ/mol",
                        "temperature_K": 300
                    }
                    self.logger.info(f"FEL 计算完成，网格 {n_bins}x{n_bins}")
            except Exception as e:
                self.logger.warning(f"自由能面计算失败: {e}")
            
            result = {
                "variance_explained": variance_ratio,
                "cumulative_variance": cumulative_variance,
                "pc1": pc1,
                "pc2": pc2,
                "pc3": pc3,
                "time_points": time_points,
                "free_energy_landscape": fel_data  # 新增 FEL 数据
            }
            
            final_cumvar = cumulative_variance[-1] * 100 if cumulative_variance else 0
            self.logger.info(f"PCA 分析完成，前 {n_components} 个主成分解释方差: {final_cumvar:.1f}%")
            return result
            
        except ImportError:
            self.logger.warning("MDAnalysis.analysis.pca 不可用")
            return None
        except Exception as e:
            self.logger.error(f"PCA 分析失败: {e}", exc_info=True)
            return None

    def analyze_secondary_structure(
        self,
        trajectory_path: Path,
        topology_path: Path,
        stride: int = 10
    ) -> Optional[Dict]:
        """
        二级结构演化分析 (使用 MDTraj)
        
        追踪 α-螺旋、β-折叠随时间的变化。
        MDTraj 内置 DSSP 功能，无需 PyTorch。
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            stride: 采样间隔（每 N 帧分析一次）
            
        Returns:
            二级结构演化结果字典
        """
        try:
            # 使用 MDTraj 进行二级结构分析
            try:
                import mdtraj as md
            except ImportError:
                self.logger.warning("MDTraj 未安装，无法进行二级结构分析。请运行: conda install -c conda-forge mdtraj")
                return None
            
            # 先加载轨迹以获取总帧数，然后计算动态 stride
            try:
                # 先加载一帧获取元信息
                traj_info = md.load(str(trajectory_path), top=str(topology_path), frame=0)
                # 重新加载获取帧数
                from mdtraj.formats import DCDTrajectoryFile
                with DCDTrajectoryFile(str(trajectory_path)) as f:
                    total_frames = len(f)
            except Exception as e:
                self.logger.warning(f"无法获取轨迹帧数: {e}，使用默认 stride={stride}")
                total_frames = 100  # 默认值
            
            # 动态计算 stride：确保分析帧数在 15-50 之间
            target_frames = 25  # 目标分析帧数
            min_frames = 15
            max_frames = 50
            
            # 计算 stride
            if total_frames <= min_frames:
                final_stride = 1  # 帧数很少，不跳帧
            else:
                final_stride = max(1, total_frames // target_frames)
                # 确保不会导致帧数太少
                expected_frames = total_frames // final_stride
                if expected_frames < min_frames:
                    final_stride = max(1, total_frames // min_frames)
            
            self.logger.info(f"开始二级结构演化分析 (MDTraj, 总帧数={total_frames}, stride={final_stride})...")
            
            # 加载轨迹（使用计算出的 stride）
            try:
                traj = md.load(str(trajectory_path), top=str(topology_path), stride=final_stride)
            except Exception as e:
                self.logger.warning(f"MDTraj 加载轨迹失败: {e}")
                return None
            
            if len(traj) == 0:
                self.logger.warning("轨迹为空")
                return None
            
            self.logger.info(f"MDTraj 加载了 {len(traj)} 帧")
            
            # 计算 DSSP 二级结构
            # MDTraj DSSP 返回: H=alpha helix, E=extended strand, C=coil/other
            try:
                dssp = md.compute_dssp(traj, simplified=True)
            except Exception as e:
                self.logger.warning(f"DSSP 计算失败: {e}")
                return None
            
            # dssp 形状: (n_frames, n_residues)
            n_frames, n_residues = dssp.shape
            
            if n_residues == 0:
                self.logger.warning("未找到可分析的残基")
                return None
            
            time_points = []
            helix_fraction = []
            sheet_fraction = []
            coil_fraction = []
            
            for frame_idx in range(n_frames):
                ss_array = dssp[frame_idx]
                
                # 统计各类二级结构的比例
                helix_count = np.sum(ss_array == 'H')
                sheet_count = np.sum(ss_array == 'E')
                coil_count = np.sum((ss_array == 'C') | (ss_array == ' ') | (ss_array == 'NA'))
                
                total = helix_count + sheet_count + coil_count
                if total == 0:
                    total = n_residues
                
                helix_frac = helix_count / total
                sheet_frac = sheet_count / total
                coil_frac = coil_count / total
                
                # 时间点：使用 MDTraj 的时间信息（单位: ps，转换为 ns）
                time_ns = traj.time[frame_idx] / 1000.0 if traj.time is not None else frame_idx * stride * 0.002
                
                time_points.append(time_ns)
                helix_fraction.append(helix_frac)
                sheet_fraction.append(sheet_frac)
                coil_fraction.append(coil_frac)
            
            if not time_points:
                self.logger.warning("未能成功分析任何帧的二级结构")
                return None
            
            result = {
                "time_points": time_points,
                "helix_fraction": helix_fraction,
                "sheet_fraction": sheet_fraction,
                "coil_fraction": coil_fraction
            }
            
            self.logger.info(f"二级结构分析完成，分析了 {len(time_points)} 帧")
            return result
            
        except Exception as e:
            self.logger.error(f"二级结构分析失败: {e}", exc_info=True)
            return None


    def analyze_clustering(
        self,
        trajectory_path: Path,
        topology_path: Path,
        n_clusters: int = 3,
        stride: int = 1
    ) -> Optional[Dict]:
        """
        构象聚类分析
        
        使用 KMeans 算法基于 CA 原子 RMSD 将轨迹聚类，
        并提取每个聚类的代表性构象（距离聚类中心最近的帧）。
        """
        try:
            if not self.mdanalysis_available:
                return None
                
            from sklearn.cluster import KMeans
            from sklearn.metrics import pairwise_distances_argmin_min
            
            u = mda.Universe(str(topology_path), str(trajectory_path))
            ca = u.select_atoms("name CA")
            
            # 提取对齐后的坐标
            from MDAnalysis.analysis import align
            from MDAnalysis.analysis import rms
            
            # 对齐到第一帧
            aligner = align.AlignTraj(u, u, select="name CA", in_memory=True).run()
            
            # 获取 CA 坐标数据 (n_frames, n_atoms * 3)
            data = []
            frame_indices = []
            
            for i, ts in enumerate(u.trajectory[::stride]):
                data.append(ca.positions.reshape(-1))
                frame_indices.append(i * stride)
                
            data = np.array(data)
            
            # 执行聚类
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            kmeans.fit(data)
            labels = kmeans.labels_
            
            # ===== 聚类质量评估 =====
            # Silhouette Score: -1 到 1，越高越好
            # Davies-Bouldin Index: 越低越好
            silhouette_score_val = None
            davies_bouldin_score_val = None
            optimal_n_clusters = None
            
            try:
                from sklearn.metrics import silhouette_score, davies_bouldin_score
                
                if len(set(labels)) > 1:  # 至少需要2个聚类
                    silhouette_score_val = float(silhouette_score(data, labels))
                    davies_bouldin_score_val = float(davies_bouldin_score(data, labels))
                    
                    self.logger.info(f"聚类质量: Silhouette={silhouette_score_val:.3f}, DB Index={davies_bouldin_score_val:.3f}")
                    
                    # 尝试找到最优聚类数（测试 2-6 个簇）
                    if len(data) > 20:
                        best_score = silhouette_score_val
                        optimal_n_clusters = n_clusters
                        
                        for k in range(2, min(7, len(data) // 5)):
                            if k == n_clusters:
                                continue
                            try:
                                test_kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                                test_labels = test_kmeans.fit_predict(data)
                                test_score = silhouette_score(data, test_labels)
                                if test_score > best_score:
                                    best_score = test_score
                                    optimal_n_clusters = k
                            except Exception:
                                pass
                        
                        if optimal_n_clusters != n_clusters:
                            self.logger.info(f"建议最优聚类数: {optimal_n_clusters} (当前: {n_clusters})")
            except ImportError:
                self.logger.warning("sklearn.metrics 不可用，跳过聚类质量评估")
            except Exception as e:
                self.logger.warning(f"聚类质量评估失败: {e}")
            
            # 找出每个聚类的代表性帧（距离中心最近）
            closest, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, data)
            representative_frames = [frame_indices[idx] for idx in closest]
            
            # 统计各聚类占比
            cluster_counts = np.bincount(labels)
            total_frames = len(labels)
            cluster_ratios = (cluster_counts / total_frames).tolist()
            
            # 提取代表性构象的 PDB 内容
            representative_pdbs = []
            import tempfile
            import os
            
            u_original = mda.Universe(str(topology_path), str(trajectory_path))
            protein = u_original.select_atoms("protein")
            
            for frame_idx in representative_frames:
                u_original.trajectory[frame_idx]
                with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
                    protein.write(tmp.name)
                    tmp_path = tmp.name
                
                with open(tmp_path, 'r') as f:
                    representative_pdbs.append(f.read())
                os.remove(tmp_path)
                
            result = {
                "n_clusters": n_clusters,
                "labels": labels.tolist(),
                "cluster_ratios": cluster_ratios,
                "representative_frames": representative_frames,
                "representative_pdbs": representative_pdbs,
                # 新增聚类质量指标
                "silhouette_score": silhouette_score_val,
                "davies_bouldin_index": davies_bouldin_score_val,
                "optimal_n_clusters": optimal_n_clusters
            }
            
            self.logger.info(f"聚类分析完成，识别出 {n_clusters} 个主要构象簇")
            return result
            
        except Exception as e:
            self.logger.error(f"聚类分析失败: {e}", exc_info=True)
            return None

    def analyze_salt_bridges(
        self,
        trajectory_path: Path,
        topology_path: Path,
        distance_cutoff: float = 4.0,
        stride: int = 1
    ) -> Optional[Dict]:
        """
        盐桥分析
        
        识别带正电残基（Arg, Lys, His）和带负电残基（Asp, Glu）之间的静电相互作用。
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            distance_cutoff: 盐桥距离阈值（Å），默认 4.0
            stride: 帧采样步长
            
        Returns:
            盐桥分析结果字典
        """
        try:
            u = mda.Universe(str(topology_path), str(trajectory_path))
            
            # 定义带电残基
            positive_resnames = ['ARG', 'LYS', 'HIS']
            negative_resnames = ['ASP', 'GLU']
            
            # 选择带电原子
            # Arg: NH1, NH2; Lys: NZ; His: ND1, NE2
            positive_sel = u.select_atoms(
                "(resname ARG and (name NH1 or name NH2)) or "
                "(resname LYS and name NZ) or "
                "(resname HIS and (name ND1 or name NE2))"
            )
            
            # Asp: OD1, OD2; Glu: OE1, OE2
            negative_sel = u.select_atoms(
                "(resname ASP and (name OD1 or name OD2)) or "
                "(resname GLU and (name OE1 or name OE2))"
            )
            
            if len(positive_sel) == 0 or len(negative_sel) == 0:
                self.logger.warning("未找到带电残基，无法进行盐桥分析")
                return None
            
            self.logger.info(f"盐桥分析: {len(positive_sel)} 个正电荷原子, {len(negative_sel)} 个负电荷原子")
            
            # 统计盐桥
            salt_bridges = {}  # key: (pos_resid, neg_resid), value: frame_count
            frame_counts = []
            
            for ts in u.trajectory[::stride]:
                frame_salt_bridges = 0
                
                for pos_atom in positive_sel:
                    for neg_atom in negative_sel:
                        # 跳过相邻残基
                        if abs(pos_atom.resid - neg_atom.resid) <= 1:
                            continue
                        
                        dist = np.linalg.norm(pos_atom.position - neg_atom.position)
                        if dist <= distance_cutoff:
                            key = (f"{pos_atom.resname}{pos_atom.resid}", 
                                   f"{neg_atom.resname}{neg_atom.resid}")
                            salt_bridges[key] = salt_bridges.get(key, 0) + 1
                            frame_salt_bridges += 1
                
                frame_counts.append(frame_salt_bridges)
            
            total_frames = len(u.trajectory[::stride])
            
            # 计算频率并排序
            salt_bridge_list = []
            for (pos_res, neg_res), count in salt_bridges.items():
                frequency = count / total_frames
                if frequency > 0.1:  # 只保留频率 > 10% 的盐桥
                    salt_bridge_list.append({
                        "positive_residue": pos_res,
                        "negative_residue": neg_res,
                        "frequency": round(frequency, 3),
                        "frame_count": count
                    })
            
            salt_bridge_list.sort(key=lambda x: x["frequency"], reverse=True)
            
            result = {
                "salt_bridges": salt_bridge_list[:20],  # 取前 20 个
                "average_per_frame": float(np.mean(frame_counts)) if frame_counts else 0,
                "max_per_frame": int(np.max(frame_counts)) if frame_counts else 0,
                "distance_cutoff": distance_cutoff,
                "total_frames_analyzed": total_frames
            }
            
            self.logger.info(f"盐桥分析完成，发现 {len(salt_bridge_list)} 个显著盐桥")
            return result
            
        except Exception as e:
            self.logger.error(f"盐桥分析失败: {e}", exc_info=True)
            return None

    def analyze_sasa(
        self,
        trajectory_path: Path,
        topology_path: Path,
        stride: int = 5
    ) -> Optional[Dict]:
        """
        溶剂可及表面积 (SASA) 分析
        
        计算蛋白整体及各残基的溶剂可及表面积随时间的变化。
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            stride: 帧采样步长
            
        Returns:
            SASA 分析结果字典
        """
        try:
            # 使用 MDTraj 计算 SASA（更准确）
            try:
                import mdtraj as md
            except ImportError:
                self.logger.warning("MDTraj 未安装，无法进行 SASA 分析")
                return None
            
            self.logger.info("开始 SASA 分析...")
            
            traj = md.load(str(trajectory_path), top=str(topology_path), stride=stride)
            
            if len(traj) == 0:
                self.logger.warning("轨迹为空")
                return None
            
            # 计算 SASA（nm²）
            sasa = md.shrake_rupley(traj, mode='residue')
            
            # 转换为 Å²
            sasa_angstrom = sasa * 100  # nm² -> Å²
            
            # 获取残基信息
            residue_names = [str(r) for r in traj.topology.residues]
            
            # 计算统计
            total_sasa = sasa_angstrom.sum(axis=1)  # 每帧总 SASA
            mean_residue_sasa = sasa_angstrom.mean(axis=0)  # 每个残基的平均 SASA
            
            # 识别暴露残基（平均 SASA > 50 Å²）
            exposed_residues = []
            for i, (name, sasa_val) in enumerate(zip(residue_names, mean_residue_sasa)):
                if sasa_val > 50:
                    exposed_residues.append({
                        "residue": name,
                        "index": i + 1,
                        "mean_sasa": round(float(sasa_val), 2)
                    })
            
            exposed_residues.sort(key=lambda x: x["mean_sasa"], reverse=True)
            
            # 时间点
            time_points = [float(i * stride) / 1000.0 for i in range(len(traj))]  # ns
            
            result = {
                "time_points": time_points,
                "total_sasa": total_sasa.tolist(),
                "mean_total_sasa": float(total_sasa.mean()),
                "std_total_sasa": float(total_sasa.std()),
                "exposed_residues": exposed_residues[:20],  # 前 20 个最暴露的残基
                "unit": "Å²"
            }
            
            self.logger.info(f"SASA 分析完成，平均总表面积: {result['mean_total_sasa']:.1f} Å²")
            return result
            
        except Exception as e:
            self.logger.error(f"SASA 分析失败: {e}", exc_info=True)
            return None

    def analyze_contact_map(
        self,
        trajectory_path: Path,
        topology_path: Path,
        distance_cutoff: float = 8.0,
        stride: int = 1
    ) -> Optional[Dict]:
        """
        残基接触图 (Contact Map) 分析
        
        计算残基 C-alpha 原子间的平均距离和接触频率。
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            distance_cutoff: 接触距离阈值（Å），默认 8.0
            stride: 帧采样步长
            
        Returns:
            接触图分析结果字典
        """
        try:
            u = mda.Universe(str(topology_path), str(trajectory_path))
            
            # 选择 C-alpha 原子
            ca_atoms = u.select_atoms("protein and name CA")
            n_residues = len(ca_atoms)
            
            if n_residues == 0:
                self.logger.warning("未找到 C-alpha 原子")
                return None
            
            self.logger.info(f"Contact Map 分析: {n_residues} 个残基")
            
            # 初始化接触矩阵
            contact_counts = np.zeros((n_residues, n_residues))
            total_frames = 0
            
            # 遍历轨迹计算接触
            for ts in u.trajectory[::stride]:
                positions = ca_atoms.positions
                
                # 计算距离矩阵
                for i in range(n_residues):
                    for j in range(i + 1, n_residues):
                        # 跳过相邻残基（序列距离 < 3）
                        if abs(i - j) < 3:
                            continue
                        
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist <= distance_cutoff:
                            contact_counts[i, j] += 1
                            contact_counts[j, i] += 1
                
                total_frames += 1
            
            # 计算接触频率
            contact_frequency = contact_counts / total_frames
            
            # 获取残基信息
            residue_ids = ca_atoms.resids.tolist()
            residue_names = ca_atoms.resnames.tolist()
            
            # 识别高频接触对（频率 > 80%）
            high_frequency_contacts = []
            for i in range(n_residues):
                for j in range(i + 1, n_residues):
                    freq = contact_frequency[i, j]
                    if freq > 0.8:
                        high_frequency_contacts.append({
                            "residue_i": f"{residue_names[i]}{residue_ids[i]}",
                            "residue_j": f"{residue_names[j]}{residue_ids[j]}",
                            "frequency": round(float(freq), 3),
                            "sequence_distance": abs(i - j)
                        })
            
            high_frequency_contacts.sort(key=lambda x: x["frequency"], reverse=True)
            
            result = {
                "contact_frequency_matrix": contact_frequency.tolist(),
                "residue_ids": residue_ids,
                "residue_names": residue_names,
                "high_frequency_contacts": high_frequency_contacts[:30],  # 前 30 个
                "distance_cutoff": distance_cutoff,
                "total_frames_analyzed": total_frames
            }
            
            self.logger.info(f"Contact Map 分析完成，发现 {len(high_frequency_contacts)} 个高频接触")
            return result
            
        except Exception as e:
            self.logger.error(f"Contact Map 分析失败: {e}", exc_info=True)
            return None

    def analyze_rg(
        self,
        trajectory_path: Path,
        topology_path: Path,
        stride: int = 1
    ) -> Optional[Dict]:
        """
        回旋半径 (Radius of Gyration, Rg) 分析
        
        计算蛋白质的回旋半径，反映蛋白质的紧密程度和折叠状态。
        
        Args:
            trajectory_path: 轨迹文件路径
            topology_path: 拓扑文件路径
            stride: 帧采样步长
            
        Returns:
            Rg 分析结果字典
        """
        try:
            # 使用 MDTraj 计算 Rg
            try:
                import mdtraj as md
            except ImportError:
                self.logger.warning("MDTraj 未安装，无法进行 Rg 分析")
                return None
            
            self.logger.info("开始 Rg 分析...")
            
            traj = md.load(str(trajectory_path), top=str(topology_path), stride=stride)
            
            if len(traj) == 0:
                self.logger.warning("轨迹为空")
                return None
            
            # 计算 Rg（单位：nm）
            rg = md.compute_rg(traj)
            
            # 转换为 Å
            rg_angstrom = rg * 10.0  # nm -> Å
            
            # 时间点
            time_points = [float(i * stride) / 1000.0 for i in range(len(traj))]  # ns
            
            result = {
                "time_points": time_points,
                "rg_values": rg_angstrom.tolist(),
                "mean_rg": float(rg_angstrom.mean()),
                "std_rg": float(rg_angstrom.std()),
                "min_rg": float(rg_angstrom.min()),
                "max_rg": float(rg_angstrom.max()),
                "unit": "Å"
            }
            
            self.logger.info(f"Rg 分析完成，平均 Rg: {result['mean_rg']:.2f} Å")
            return result
            
        except Exception as e:
            self.logger.error(f"Rg 分析失败: {e}", exc_info=True)
            return None

    def analyze_rmsd_rg_correlation(
        self,
        rmsd_analysis: Dict,
        rg_analysis: Dict
    ) -> Optional[Dict]:
        """
        RMSD-Rg 相关性分析
        
        分析结构偏离与紧密度的关系，揭示构象转变特征。
        
        Args:
            rmsd_analysis: RMSD 分析结果
            rg_analysis: Rg 分析结果
            
        Returns:
            相关性分析结果字典
        """
        try:
            if not rmsd_analysis or not rg_analysis:
                return None
            
            rmsd_values = np.array(rmsd_analysis.get('rmsd_values', []))
            rg_values = np.array(rg_analysis.get('rg_values', []))
            
            # 确保长度一致
            min_len = min(len(rmsd_values), len(rg_values))
            if min_len == 0:
                return None
            
            rmsd_values = rmsd_values[:min_len]
            rg_values = rg_values[:min_len]
            
            # 计算相关系数
            correlation = float(np.corrcoef(rmsd_values, rg_values)[0, 1])
            
            # 判断相关性类型
            if abs(correlation) > 0.7:
                correlation_type = "strong"
            elif abs(correlation) > 0.4:
                correlation_type = "moderate"
            else:
                correlation_type = "weak"
            
            # 构象转变分析
            # RMSD 增加 + Rg 增加 = 展开
            # RMSD 增加 + Rg 减少 = 折叠/压缩
            # RMSD 变化 + Rg 不变 = 局部重排
            
            rmsd_change = float((rmsd_values[-1] - rmsd_values[0]) / (rmsd_values[0] + 1e-6))
            rg_change = float((rg_values[-1] - rg_values[0]) / (rg_values[0] + 1e-6))
            
            if abs(rmsd_change) < 0.1 and abs(rg_change) < 0.05:
                conformational_state = "stable"
            elif rmsd_change > 0.1 and rg_change > 0.05:
                conformational_state = "unfolding"
            elif rmsd_change > 0.1 and rg_change < -0.05:
                conformational_state = "compacting"
            else:
                conformational_state = "rearranging"
            
            result = {
                "correlation": correlation,
                "correlation_type": correlation_type,
                "conformational_state": conformational_state,
                "rmsd_change_percent": rmsd_change * 100,
                "rg_change_percent": rg_change * 100,
                "scatter_data": [
                    {"rmsd": float(r), "rg": float(g), "time": float(t)}
                    for r, g, t in zip(
                        rmsd_values[::max(1, min_len//100)],  # 最多100个点
                        rg_values[::max(1, min_len//100)],
                        rmsd_analysis.get('time_points', list(range(min_len)))[::max(1, min_len//100)]
                    )
                ]
            }
            
            self.logger.info(f"RMSD-Rg 相关性: {correlation:.3f} ({correlation_type}), 状态: {conformational_state}")
            return result
            
        except Exception as e:
            self.logger.error(f"RMSD-Rg 相关性分析失败: {e}", exc_info=True)
            return None

    def analyze_dccm(
        self,
        trajectory_path: Path,
        topology_path: Path,
        stride: int = 1
    ) -> Optional[Dict]:
        """
        动态互相关分析 (DCCM)
        
        计算残基 C-alpha 原子的运动互相关矩阵。
        值范围 [-1, 1]：+1 表示完全正相关（同向），-1 表示完全负相关（反向）。
        """
        try:
            if not self.mdanalysis_available:
                return None
                
            u = mda.Universe(str(topology_path), str(trajectory_path))
            ca = u.select_atoms("name CA")
            
            # 需要先对齐轨迹
            from MDAnalysis.analysis import align
            aligner = align.AlignTraj(u, u, select="name CA", in_memory=True).run()
            
            # 提取坐标 (n_frames, n_atoms, 3)
            coords = np.array([ca.positions for ts in u.trajectory[::stride]])
            
            # 计算平均结构
            mean_coords = np.mean(coords, axis=0)
            
            # 计算波动 (fluctuations)
            fluctuations = coords - mean_coords  # (n_frames, n_atoms, 3)
            
            # 计算协方差矩阵
            # 展平为 (n_frames, n_atoms * 3) 还是按原子计算点积？
            # DCCM 通常是 (n_atoms, n_atoms) 矩阵
            # C_ij = < (r_i - <r_i>) * (r_j - <r_j>) > / sqrt(<dr_i^2> * <dr_j^2>)
            # 这里是向量点积
            
            n_atoms = ca.n_atoms
            correlation_matrix = np.zeros((n_atoms, n_atoms))
            
            # 计算协方差 (未归一化)
            # 向量化计算: dot product of fluctuations[t, i] and fluctuations[t, j], averaged over t
            
            # 这种三重循环太慢，使用矩阵运算优化
            # Reshape to (n_frames, n_atoms, 3)
            # Inner product over axis 2 (xyz)
            # Result (n_frames, n_atoms, n_atoms) -> mean over frames
            
            # 但内存可能爆，所以不用全矩阵
            # 优化：Einstein summation
            # Mean over frames: A_ij = sum_t (fluct[t,i] . fluct[t,j]) / T
            
            # 使用 tensordot 计算 sum_t (fluct[t,i,k] * fluct[t,j,k])
            # k is xyz index
            
            cov_matrix = np.einsum('tik,tjk->ij', fluctuations, fluctuations) / coords.shape[0]
            
            # 计算方差 (对角线元素)
            variances = np.diag(cov_matrix)
            std_devs = np.sqrt(variances)
            
            # 归一化得到相关系数矩阵
            # C_ij = cov_ij / (std_i * std_j)
            outer_std = np.outer(std_devs, std_devs)
            correlation_matrix = cov_matrix / outer_std
            
            # 处理可能的除零（不太可能，除非原子完全不动）
            correlation_matrix = np.nan_to_num(correlation_matrix)
            
            # 为了前端展示，可能需要下采样，如果原子数太多
            # 比如 > 200 个残基，可能需要 binning
            # 暂时原样返回，前端用 heatmap 展示
            
            result = {
                "correlation_matrix": correlation_matrix.tolist(),
                "residue_ids": ca.resids.tolist(),
                "residue_names": ca.resnames.tolist()
            }
            
            self.logger.info(f"DCCM 分析完成，矩阵大小 {n_atoms}x{n_atoms}")
            return result
            
        except Exception as e:
            self.logger.error(f"DCCM 分析失败: {e}", exc_info=True)
            return None

    def analyze_interaction_fingerprint(
        self,
        trajectory_path: Path,
        topology_path: Path,
        ligand_selection: str = "resname UNK or resname LIG or resname MOL",
        stride: int = 1
    ) -> Optional[Dict]:
        """
        相互作用指纹图谱分析
        
        统计配体与蛋白关键残基的相互作用频率（氢键、疏水接触）。
        """
        try:
            if not self.mdanalysis_available:
                return None

            u = mda.Universe(str(topology_path), str(trajectory_path))
            ligand = u.select_atoms(ligand_selection)
            
            if len(ligand) == 0:
                # 尝试自动检测：非蛋白且非水/离子
                ligand = u.select_atoms("not protein and not (resname HOH or resname WAT or resname TIP3 or resname NA or resname CL or resname K or resname MG or name H*)")
                if len(ligand) == 0:
                    self.logger.warning("未找到配体，跳过相互作用分析")
                    return None
            
            self.logger.info(f"相互作用分析: 检测到配体 {ligand.resnames[0]} {ligand.resids[0]} ({len(ligand)} atoms)")
            
            protein = u.select_atoms("protein")
            
            # 1. 氢键分析
            # 使用 HydrogenBondAnalysis
            from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
            
            # 蛋白做供体，配体做受体
            hb_p_l = HydrogenBondAnalysis(
                universe=u,
                donors_sel="protein",
                hydrogens_sel="protein and name H*",
                acceptors_sel=f"group ligand",
                d_a_cutoff=3.5,
                d_h_a_angle_cutoff=150,
                update_selection=False,
                ligand=ligand  # 显式传递 ligand 供 internal 使用 (如果有)
            )
            
            # 配体做供体，蛋白做受体
            hb_l_p = HydrogenBondAnalysis(
                universe=u,
                donors_sel=f"group ligand",
                hydrogens_sel=f"group ligand and name H*",
                acceptors_sel="protein",
                d_a_cutoff=3.5,
                d_h_a_angle_cutoff=150,
                update_selection=False,
                ligand=ligand
            )
            
            # 运行分析 (使用 stride, 这里的 step=stride 是 run() 方法的参数)
            try:
                # MDAnalysis 2.x run(start=None, stop=None, step=None, verbose=None)
                hb_p_l.run(step=stride)
                hb_l_p.run(step=stride)
            except Exception as e:
                self.logger.warning(f"HBAnalysis run 失败: {e}")
                # 如果失败，可能是版本问题，尝试无参数运行（慢）
                try:
                     hb_p_l.run()
                     hb_l_p.run()
                except:
                     return None
                
            # 统计氢键
            # results 结构: 根据版本不同
            hbond_counts = {} # "Residue-ID": count
            total_frames = hb_p_l.n_frames
            
            def process_hb_results(analysis_obj, is_ligand_donor):
                # 检查 results 所在位置
                if hasattr(analysis_obj, 'results') and hasattr(analysis_obj.results, 'hbonds'):
                    hbonds = analysis_obj.results.hbonds
                elif hasattr(analysis_obj, 'hbonds'):
                    hbonds = analysis_obj.hbonds
                else:
                    return

                for row in hbonds:
                    # row: [frame, donor_idx, hydrogen_idx, acceptor_idx, distance, angle]
                    # donor_idx, acceptor_idx 是原子索引
                    if is_ligand_donor:
                        # 配体供体 -> 蛋白受体 (acceptor_idx 是蛋白)
                        atom_idx = int(row[3])
                    else:
                        # 蛋白供体 -> 配体受体 (donor_idx 是蛋白)
                        atom_idx = int(row[1])
                    
                    atom = u.atoms[atom_idx]
                    res_key = f"{atom.resname}{atom.resid}"
                    hbond_counts[res_key] = hbond_counts.get(res_key, 0) + 1

            process_hb_results(hb_p_l, False)
            process_hb_results(hb_l_p, True)

            # 2. 疏水接触分析
            # 定义：C-C 距离 < 4.0 Å
            hydrophobic_counts = {}
            ligand_c = ligand.select_atoms("element C")
            protein_c = protein.select_atoms("element C")
            
            if len(ligand_c) > 0 and len(protein_c) > 0:
                # 简化计算：只选配体附近的蛋白C原子
                # 为了速度，只在每帧进行选择
                for ts in u.trajectory[::stride]:
                    # 找出蛋白C原子，在配体C原子 4.0A 范围内
                    close_atoms = protein_c.select_atoms(f"around 4.0 group ligand_c", ligand_c=ligand_c)
                    
                    unique_residues = set()
                    for atom in close_atoms:
                        unique_residues.add(f"{atom.resname}{atom.resid}")
                    
                    for res in unique_residues:
                        hydrophobic_counts[res] = hydrophobic_counts.get(res, 0) + 1
            
            # 整理结果
            interaction_data = [] # {residue: "ALA123", hbond_freq: 0.8, hydrophobic_freq: 0.5}
            
            all_residues = set(hbond_counts.keys()) | set(hydrophobic_counts.keys())
            
            # 计算实际分析的帧数
            analyzed_frames = len(u.trajectory[::stride])
            
            for res in all_residues:
                h_freq = hbond_counts.get(res, 0) / analyzed_frames
                hy_freq = hydrophobic_counts.get(res, 0) / analyzed_frames
                
                # 过滤低频相互作用 (< 10%)
                if h_freq > 0.1 or hy_freq > 0.1:
                    interaction_data.append({
                        "residue": res,
                        "hbond_frequency": float(f"{h_freq:.2f}"),
                        "hydrophobic_frequency": float(f"{hy_freq:.2f}")
                    })
            
            # 按频率排序
            interaction_data.sort(key=lambda x: x["hbond_frequency"] + x["hydrophobic_frequency"], reverse=True)
            
            result = {
                "ligand_name": ligand.resnames[0],
                "total_frames": total_frames,
                "analyzed_frames": analyzed_frames,
                "interactions": interaction_data[:20] # Top 20
            }
            
            self.logger.info(f"相互作用分析完成，找到 {len(interaction_data)} 个关键残基")
            return result
            
        except Exception as e:
            self.logger.error(f"相互作用分析失败: {e}", exc_info=True)
            return None
