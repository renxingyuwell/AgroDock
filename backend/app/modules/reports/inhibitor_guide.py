# -*- coding: utf-8 -*-
"""
基于已知抑制剂的虚拟筛选指导服务

该模块负责：
1. 分析已知抑制剂的理化性质和结构特征
2. 提取药效团特征
3. 生成虚拟筛选建议
4. 提供与现有筛选功能的联动接口
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import logging
import math

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import DataStructs
import math

from screening_postprocess import calculate_molecular_properties, get_scaffold, calculate_extended_properties
from pains_detector import get_pains_info
from docking_service import DockingService, DockingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PharmacophoreFeature:
    """药效团特征"""
    feature_type: str  # HBD, HBA, Hydrophobic, Aromatic, Positive, Negative
    position: List[float]  # [x, y, z]
    atom_indices: List[int]
    description: str = ""


@dataclass
class Interaction:
    """受体-配体相互作用"""
    interaction_type: str  # H-bond, Hydrophobic, Pi-Pi, Pi-Cation, Salt-bridge, etc.
    receptor_residue: str  # 例如: "THR93"
    receptor_atom: Optional[str] = None
    ligand_atom_idx: Optional[int] = None
    distance: Optional[float] = None  # 距离（Å）
    angle: Optional[float] = None  # 角度（对于氢键）
    strength: str = "medium"  # weak, medium, strong


@dataclass
class BindingSiteInfo:
    """结合位点信息"""
    center: List[float]  # [x, y, z] 结合位点中心
    size: List[float]  # [size_x, size_y, size_z] 结合位点大小
    key_residues: List[str]  # 关键残基列表
    interactions: List[Interaction]  # 相互作用列表
    binding_pocket_volume: Optional[float] = None  # 结合口袋体积（Å³）


@dataclass
class InhibitorAnalysis:
    """抑制剂分析结果"""
    inhibitor_id: str
    name: str
    smiles: str
    canonical_smiles: str
    inchi_key: Optional[str] = None
    
    # 理化性质
    mw: Optional[float] = None
    clogp: Optional[float] = None
    hba: Optional[int] = None
    hbd: Optional[int] = None
    rotatable_bonds: Optional[int] = None
    tpsa: Optional[float] = None
    qed_score: Optional[float] = None
    formal_charge: Optional[int] = None
    
    # 结构特征
    scaffold_smiles: Optional[str] = None
    scaffold_type: Optional[str] = None
    ring_count: Optional[int] = None
    aromatic_ring_count: Optional[int] = None
    
    # 药效团特征
    pharmacophore_features: List[PharmacophoreFeature] = field(default_factory=list)
    
    # PAINS检测
    pains_flag: bool = False
    pains_level: Optional[str] = None
    
    # 结构数据（用于可视化）
    structure_data: Optional[Dict] = None
    
    # 对接和相互作用信息（新增）
    docking_affinity: Optional[float] = None  # 对接亲和力 (kcal/mol)
    binding_site_info: Optional[BindingSiteInfo] = None  # 结合位点信息
    key_interactions: List[Interaction] = field(default_factory=list)  # 关键相互作用


@dataclass
class ScreeningSuggestion:
    """虚拟筛选建议"""
    # 基于抑制剂的筛选条件
    recommended_filters: Dict[str, Any] = field(default_factory=dict)
    
    # 相似性建议
    similarity_threshold: float = 0.6
    use_similarity_search: bool = True
    
    # 药效团模型
    pharmacophore_model: Optional[Dict] = None
    
    # 对接参数建议
    docking_config_suggestions: Optional[Dict] = None
    
    # 库筛选建议
    library_filters: Dict[str, Any] = field(default_factory=dict)
    
    # 优先级特征
    priority_features: List[str] = field(default_factory=list)
    
    # 建议理由
    rationale: str = ""


class InhibitorGuideService:
    """基于抑制剂的虚拟筛选指导服务"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_receptor_inhibitor_interaction(
        self,
        receptor_pdb_path: Path,
        inhibitor_mol: Chem.Mol,
        docking_result: Optional[Dict] = None
    ) -> Tuple[BindingSiteInfo, List[Interaction]]:
        """
        分析受体-抑制剂相互作用
        
        Args:
            receptor_pdb_path: 受体PDB文件路径
            inhibitor_mol: 抑制剂分子对象
            docking_result: 对接结果（如果已对接）
            
        Returns:
            (结合位点信息, 相互作用列表)
        """
        interactions = []
        key_residues = []
        
        # 如果已有对接结果，从对接结果中提取相互作用
        if docking_result and docking_result.get('poses'):
            best_pose = docking_result['poses'][0]  # 使用最佳构象
            
            # 解析PDBQT内容，提取配体原子坐标
            ligand_atoms = self._parse_pdbqt_atoms(best_pose.get('pdbqt_content', ''))
            
            # 解析受体PDB文件，提取残基和原子信息
            receptor_residues = self._parse_receptor_pdb(receptor_pdb_path)
            
            # 分析相互作用
            interactions = self._analyze_interactions(
                ligand_atoms=ligand_atoms,
                receptor_residues=receptor_residues
            )
            
            # 提取关键残基（有相互作用的残基）
            key_residues = list(set([inter.receptor_residue for inter in interactions]))
            
            # 计算结合位点中心
            if ligand_atoms:
                center = self._calculate_ligand_center(ligand_atoms)
                # 计算结合位点大小（基于配体范围+缓冲）
                size = self._calculate_binding_site_size(ligand_atoms, buffer=5.0)
            else:
                center = [0.0, 0.0, 0.0]
                size = [20.0, 20.0, 20.0]
        else:
            # 如果没有对接结果，使用默认值
            center = [0.0, 0.0, 0.0]
            size = [20.0, 20.0, 20.0]
        
        binding_site = BindingSiteInfo(
            center=center,
            size=size,
            key_residues=key_residues,
            interactions=interactions
        )
        
        return binding_site, interactions
    
    def _parse_pdbqt_atoms(self, pdbqt_content: str) -> List[Dict]:
        """解析PDBQT内容，提取原子坐标"""
        atoms = []
        for line in pdbqt_content.split('\n'):
            if line.startswith('ATOM') or line.startswith('HETATM'):
                try:
                    # PDBQT格式: ATOM/HETATM 序号 原子类型 残基 链 残基号 X Y Z 电荷 类型
                    parts = line.split()
                    if len(parts) >= 8:
                        atoms.append({
                            'x': float(parts[5]),
                            'y': float(parts[6]),
                            'z': float(parts[7]),
                            'element': parts[2][0] if parts[2] else 'C',  # 取第一个字符作为元素
                            'idx': len(atoms)
                        })
                except (ValueError, IndexError):
                    continue
        return atoms
    
    def _parse_receptor_pdb(self, pdb_path: Path) -> Dict[str, List[Dict]]:
        """解析受体PDB文件，按残基组织原子"""
        residues = {}
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith('ATOM') or line.startswith('HETATM'):
                    try:
                        # PDB格式解析
                        residue_name = line[17:20].strip()
                        residue_num = line[22:26].strip()
                        chain = line[21:22].strip() or 'A'
                        residue_key = f"{residue_name}{residue_num}{chain}"
                        
                        atom_name = line[12:16].strip()
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        element = line[76:78].strip() or atom_name[0]
                        
                        if residue_key not in residues:
                            residues[residue_key] = []
                        
                        residues[residue_key].append({
                            'atom_name': atom_name,
                            'element': element,
                            'x': x,
                            'y': y,
                            'z': z,
                            'residue_name': residue_name,
                            'residue_num': residue_num,
                            'chain': chain
                        })
                    except (ValueError, IndexError):
                        continue
        return residues
    
    def _analyze_interactions(
        self,
        ligand_atoms: List[Dict],
        receptor_residues: Dict[str, List[Dict]]
    ) -> List[Interaction]:
        """分析受体-配体相互作用"""
        interactions = []
        
        for lig_atom in ligand_atoms:
            lig_pos = [lig_atom['x'], lig_atom['y'], lig_atom['z']]
            lig_element = lig_atom['element']
            
            for residue_key, res_atoms in receptor_residues.items():
                for res_atom in res_atoms:
                    res_pos = [res_atom['x'], res_atom['y'], res_atom['z']]
                    # 计算欧氏距离
                    distance = math.sqrt(
                        (lig_pos[0] - res_pos[0])**2 +
                        (lig_pos[1] - res_pos[1])**2 +
                        (lig_pos[2] - res_pos[2])**2
                    )
                    
                    # 氢键分析（距离 < 3.5 Å，且涉及N/O/F）
                    if distance < 3.5:
                        if lig_element in ['N', 'O', 'F'] and res_atom['element'] in ['N', 'O']:
                            # 检查角度（简化：如果距离很近，认为是氢键）
                            if distance < 3.0:
                                strength = "strong"
                            elif distance < 3.2:
                                strength = "medium"
                            else:
                                strength = "weak"
                            
                            interactions.append(Interaction(
                                interaction_type="H-bond",
                                receptor_residue=residue_key,
                                receptor_atom=res_atom['atom_name'],
                                ligand_atom_idx=lig_atom['idx'],
                                distance=float(distance),
                                strength=strength
                            ))
                    
                    # 疏水相互作用（距离 < 4.0 Å，涉及C原子）
                    if distance < 4.0:
                        if lig_element == 'C' and res_atom['element'] == 'C':
                            # 检查是否已有氢键，避免重复
                            if not any(inter.receptor_residue == residue_key and 
                                     inter.interaction_type == "H-bond" 
                                     for inter in interactions):
                                interactions.append(Interaction(
                                    interaction_type="Hydrophobic",
                                    receptor_residue=residue_key,
                                    receptor_atom=res_atom['atom_name'],
                                    ligand_atom_idx=lig_atom['idx'],
                                    distance=float(distance),
                                    strength="medium"
                                ))
        
        return interactions
    
    def _calculate_ligand_center(self, ligand_atoms: List[Dict]) -> List[float]:
        """计算配体中心"""
        if not ligand_atoms:
            return [0.0, 0.0, 0.0]
        
        x = sum(atom['x'] for atom in ligand_atoms) / len(ligand_atoms)
        y = sum(atom['y'] for atom in ligand_atoms) / len(ligand_atoms)
        z = sum(atom['z'] for atom in ligand_atoms) / len(ligand_atoms)
        
        return [float(x), float(y), float(z)]
    
    def _calculate_binding_site_size(
        self,
        ligand_atoms: List[Dict],
        buffer: float = 5.0
    ) -> List[float]:
        """计算结合位点大小（基于配体范围+缓冲）"""
        if not ligand_atoms:
            return [20.0, 20.0, 20.0]
        
        xs = [atom['x'] for atom in ligand_atoms]
        ys = [atom['y'] for atom in ligand_atoms]
        zs = [atom['z'] for atom in ligand_atoms]
        
        size_x = (max(xs) - min(xs)) + buffer * 2
        size_y = (max(ys) - min(ys)) + buffer * 2
        size_z = (max(zs) - min(zs)) + buffer * 2
        
        # 确保最小尺寸
        size_x = max(size_x, 15.0)
        size_y = max(size_y, 15.0)
        size_z = max(size_z, 15.0)
        
        return [float(size_x), float(size_y), float(size_z)]
    
    def analyze_inhibitor(
        self,
        mol: Chem.Mol,
        inhibitor_id: str,
        name: Optional[str] = None,
        docking_result: Optional[Dict] = None,
        receptor_pdb_path: Optional[Path] = None
    ) -> InhibitorAnalysis:
        """
        分析单个抑制剂
        
        Args:
            mol: RDKit分子对象
            inhibitor_id: 抑制剂ID
            name: 抑制剂名称
            docking_result: 可选的对接结果（用于分析结合模式）
            
        Returns:
            InhibitorAnalysis对象
        """
        if mol is None:
            raise ValueError("分子对象不能为空")
        
        # 获取SMILES
        smiles = Chem.MolToSmiles(mol)
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        
        # 计算InChIKey
        try:
            from rdkit.Chem.inchi import MolToInchiKey
            inchi_key = MolToInchiKey(mol)
        except Exception as e:
            self.logger.warning(f"计算InChIKey失败: {e}")
            inchi_key = None
        
        # 计算理化性质
        props = calculate_molecular_properties(mol)
        extended_props = calculate_extended_properties(mol)
        
        # 计算骨架
        scaffold_smiles = get_scaffold(mol)
        
        # PAINS检测
        pains_info = get_pains_info(mol)
        
        # 提取药效团特征
        pharmacophore_features = self._extract_pharmacophore_features(mol)
        
        # 生成结构数据（用于可视化）
        structure_data = self._generate_structure_data(mol)
        
        # 如果有受体文件，分析相互作用
        binding_site_info = None
        key_interactions = []
        docking_affinity = None
        
        if receptor_pdb_path and receptor_pdb_path.exists():
            try:
                binding_site_info, key_interactions = self.analyze_receptor_inhibitor_interaction(
                    receptor_pdb_path=receptor_pdb_path,
                    inhibitor_mol=mol,
                    docking_result=docking_result
                )
                
                # 如果有对接结果，提取亲和力
                if docking_result and docking_result.get('poses'):
                    docking_affinity = docking_result['poses'][0].get('affinity')
            except Exception as e:
                self.logger.warning(f"分析受体-抑制剂相互作用失败: {e}")
        
        # 构建分析结果
        analysis = InhibitorAnalysis(
            inhibitor_id=inhibitor_id,
            name=name or f"Inhibitor_{inhibitor_id}",
            smiles=smiles,
            canonical_smiles=canonical_smiles,
            inchi_key=inchi_key,
            mw=props.get('mw'),
            clogp=props.get('clogp'),
            hba=props.get('hba'),
            hbd=props.get('hbd'),
            rotatable_bonds=props.get('rotatable_bonds'),
            tpsa=props.get('tpsa'),
            qed_score=extended_props.get('qed_score'),
            formal_charge=props.get('formal_charge'),
            scaffold_smiles=scaffold_smiles,
            scaffold_type=extended_props.get('scaffold_type'),
            ring_count=extended_props.get('ring_count'),
            aromatic_ring_count=extended_props.get('aromatic_ring_count'),
            pharmacophore_features=pharmacophore_features,
            pains_flag=pains_info.get('pains_flag', False),
            pains_level=pains_info.get('pains_level'),
            structure_data=structure_data,
            docking_affinity=docking_affinity,
            binding_site_info=binding_site_info,
            key_interactions=key_interactions
        )
        
        return analysis
    
    def _extract_pharmacophore_features(self, mol: Chem.Mol) -> List[PharmacophoreFeature]:
        """
        提取药效团特征
        
        包括：
        - 氢键供体 (HBD)
        - 氢键受体 (HBA)
        - 疏水中心
        - 芳香环
        - 正离子中心
        - 负离子中心
        """
        features = []
        
        # 确保有3D坐标
        if mol.GetNumConformers() == 0:
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
        
        if mol.GetNumConformers() == 0:
            # 如果仍然没有构象，使用2D坐标
            mol_2d = Chem.Mol(mol)
            rdDepictor.Compute2DCoords(mol_2d)
            mol = mol_2d
        
        conf = mol.GetConformer(0)
        
        # 氢键供体 (HBD): N-H, O-H
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in ['N', 'O']:
                # 检查是否有连接的H原子
                hs = [n for n in atom.GetNeighbors() if n.GetSymbol() == 'H']
                if hs:
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    features.append(PharmacophoreFeature(
                        feature_type="HBD",
                        position=[pos.x, pos.y, pos.z],
                        atom_indices=[atom.GetIdx()],
                        description=f"氢键供体: {atom.GetSymbol()}"
                    ))
        
        # 氢键受体 (HBA): N, O, F, Cl等
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in ['N', 'O', 'F', 'Cl', 'S']:
                # 排除已经是供体的原子
                is_donor = any(f.feature_type == "HBD" and atom.GetIdx() in f.atom_indices 
                              for f in features)
                if not is_donor:
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    features.append(PharmacophoreFeature(
                        feature_type="HBA",
                        position=[pos.x, pos.y, pos.z],
                        atom_indices=[atom.GetIdx()],
                        description=f"氢键受体: {atom.GetSymbol()}"
                    ))
        
        # 疏水中心: 非极性碳原子
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'C' and not atom.GetIsAromatic():
                # 检查是否为非极性（没有连接的N、O等）
                neighbors = [n.GetSymbol() for n in atom.GetNeighbors()]
                if not any(s in ['N', 'O', 'F', 'Cl', 'S'] for s in neighbors):
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    features.append(PharmacophoreFeature(
                        feature_type="Hydrophobic",
                        position=[pos.x, pos.y, pos.z],
                        atom_indices=[atom.GetIdx()],
                        description="疏水中心"
                    ))
        
        # 芳香环中心
        ring_info = mol.GetRingInfo()
        aromatic_rings = ring_info.AtomRings()
        for ring in aromatic_rings:
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                # 计算环中心
                ring_positions = [conf.GetAtomPosition(i) for i in ring]
                center_x = sum(p.x for p in ring_positions) / len(ring_positions)
                center_y = sum(p.y for p in ring_positions) / len(ring_positions)
                center_z = sum(p.z for p in ring_positions) / len(ring_positions)
                
                features.append(PharmacophoreFeature(
                    feature_type="Aromatic",
                    position=[center_x, center_y, center_z],
                    atom_indices=list(ring),
                    description="芳香环"
                ))
        
        # 正离子中心: 带正电荷的原子
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() > 0:
                pos = conf.GetAtomPosition(atom.GetIdx())
                features.append(PharmacophoreFeature(
                    feature_type="Positive",
                    position=[pos.x, pos.y, pos.z],
                    atom_indices=[atom.GetIdx()],
                    description=f"正离子中心: {atom.GetSymbol()}"
                ))
        
        # 负离子中心: 带负电荷的原子
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() < 0:
                pos = conf.GetAtomPosition(atom.GetIdx())
                features.append(PharmacophoreFeature(
                    feature_type="Negative",
                    position=[pos.x, pos.y, pos.z],
                    atom_indices=[atom.GetIdx()],
                    description=f"负离子中心: {atom.GetSymbol()}"
                ))
        
        return features
    
    def _generate_structure_data(self, mol: Chem.Mol) -> Dict:
        """生成结构数据（用于前端可视化）"""
        try:
            # 生成2D结构SVG
            mol_2d = Chem.Mol(mol)
            rdDepictor.Compute2DCoords(mol_2d)
            
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
            drawer.DrawMolecule(mol_2d)
            drawer.FinishDrawing()
            svg = drawer.GetDrawingText()
            
            # 生成MolBlock
            molblock = Chem.MolToMolBlock(mol_2d)
            
            return {
                "svg": svg,
                "molblock": molblock,
                "smiles": Chem.MolToSmiles(mol)
            }
        except Exception as e:
            self.logger.warning(f"生成结构数据失败: {e}")
            return {
                "smiles": Chem.MolToSmiles(mol)
            }
    
    def build_pharmacophore_model(
        self,
        inhibitors: List[InhibitorAnalysis]
    ) -> Dict:
        """
        基于多个抑制剂构建药效团模型
        
        提取共同特征，构建简化的药效团模型
        """
        if not inhibitors:
            return {}
        
        # 统计特征类型
        feature_counts = {}
        for inh in inhibitors:
            for feat in inh.pharmacophore_features:
                feat_type = feat.feature_type
                if feat_type not in feature_counts:
                    feature_counts[feat_type] = 0
                feature_counts[feat_type] += 1
        
        # 提取出现频率高的特征（至少50%的抑制剂都有）
        min_count = len(inhibitors) * 0.5
        common_features = {
            feat_type: count 
            for feat_type, count in feature_counts.items() 
            if count >= min_count
        }
        
        # 计算平均特征数量
        hba_values = [inh.hba or 0 for inh in inhibitors]
        hbd_values = [inh.hbd or 0 for inh in inhibitors]
        avg_hba = sum(hba_values) / len(hba_values) if hba_values else 0
        avg_hbd = sum(hbd_values) / len(hbd_values) if hbd_values else 0
        
        return {
            "common_features": common_features,
            "required_features": list(common_features.keys()),
            "avg_hba": float(avg_hba),
            "avg_hbd": float(avg_hbd),
            "inhibitor_count": len(inhibitors)
        }
    
    def generate_screening_suggestions(
        self,
        inhibitors: List[InhibitorAnalysis],
        receptor_info: Optional[Dict] = None
    ) -> ScreeningSuggestion:
        """
        生成虚拟筛选建议
        
        基于抑制剂分析结果，生成筛选条件、相似性阈值等建议
        """
        if not inhibitors:
            raise ValueError("至少需要一个抑制剂")
        
        # 1. 理化性质范围建议
        mw_values = [inh.mw for inh in inhibitors if inh.mw is not None]
        clogp_values = [inh.clogp for inh in inhibitors if inh.clogp is not None]
        hba_values = [inh.hba for inh in inhibitors if inh.hba is not None]
        hbd_values = [inh.hbd for inh in inhibitors if inh.hbd is not None]
        tpsa_values = [inh.tpsa for inh in inhibitors if inh.tpsa is not None]
        
        recommended_filters = {}
        if mw_values:
            sorted_mw = sorted(mw_values)
            recommended_filters["min_mw"] = float(sorted_mw[int(len(sorted_mw) * 0.1)])
            recommended_filters["max_mw"] = float(sorted_mw[int(len(sorted_mw) * 0.9)])
        if clogp_values:
            sorted_clogp = sorted(clogp_values)
            recommended_filters["min_clogp"] = float(sorted_clogp[int(len(sorted_clogp) * 0.1)])
            recommended_filters["max_clogp"] = float(sorted_clogp[int(len(sorted_clogp) * 0.9)])
        if hba_values:
            recommended_filters["min_hba"] = max(0, int(min(hba_values)) - 1)
            recommended_filters["max_hba"] = int(max(hba_values)) + 2
        if hbd_values:
            recommended_filters["min_hbd"] = max(0, int(min(hbd_values)) - 1)
            recommended_filters["max_hbd"] = int(max(hbd_values)) + 2
        if tpsa_values:
            sorted_tpsa = sorted(tpsa_values)
            recommended_filters["min_tpsa"] = float(sorted_tpsa[int(len(sorted_tpsa) * 0.1)])
            recommended_filters["max_tpsa"] = float(sorted_tpsa[int(len(sorted_tpsa) * 0.9)])
        
        # 2. 相似性阈值（基于抑制剂之间的相似性）
        similarity_threshold = 0.6
        if len(inhibitors) > 1:
            similarities = []
            for i in range(len(inhibitors)):
                for j in range(i + 1, len(inhibitors)):
                    sim = self._calculate_similarity(
                        inhibitors[i].canonical_smiles,
                        inhibitors[j].canonical_smiles
                    )
                    if sim is not None:
                        similarities.append(sim)
            if similarities:
                # 使用中位数相似性作为阈值
                sorted_sims = sorted(similarities)
                median_idx = len(sorted_sims) // 2
                if len(sorted_sims) % 2 == 0:
                    median = (sorted_sims[median_idx - 1] + sorted_sims[median_idx]) / 2
                else:
                    median = sorted_sims[median_idx]
                similarity_threshold = float(median) * 0.8
        
        # 3. 药效团模型
        pharmacophore_model = self.build_pharmacophore_model(inhibitors)
        
        # 4. 库筛选建议
        library_filters = {
            "exclude_pains": True,  # 默认排除PAINS
        }
        
        # 如果所有抑制剂都有特定特征，添加到筛选条件
        if all(inh.qed_score and inh.qed_score > 0.5 for inh in inhibitors if inh.qed_score):
            library_filters["min_qed"] = 0.4
        
        # 5. 优先级特征
        priority_features = []
        if all(inh.hba and inh.hba >= 2 for inh in inhibitors if inh.hba):
            priority_features.append("hydrogen_bond_acceptors")
        if all(inh.clogp and inh.clogp > 2 for inh in inhibitors if inh.clogp):
            priority_features.append("lipophilicity")
        if all(inh.scaffold_type for inh in inhibitors if inh.scaffold_type):
            priority_features.append("scaffold_diversity")
        
        # 6. 生成建议理由
        rationale = self._generate_rationale(inhibitors, recommended_filters, pharmacophore_model)
        
        return ScreeningSuggestion(
            recommended_filters=recommended_filters,
            similarity_threshold=similarity_threshold,
            pharmacophore_model=pharmacophore_model,
            library_filters=library_filters,
            priority_features=priority_features,
            rationale=rationale
        )
    
    def _calculate_similarity(self, smiles1: str, smiles2: str) -> Optional[float]:
        """计算两个SMILES的Tanimoto相似性"""
        try:
            mol1 = Chem.MolFromSmiles(smiles1)
            mol2 = Chem.MolFromSmiles(smiles2)
            if mol1 is None or mol2 is None:
                return None
            
            fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2)
            fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2)
            
            return DataStructs.TanimotoSimilarity(fp1, fp2)
        except Exception as e:
            self.logger.warning(f"计算相似性失败: {e}")
            return None
    
    def _generate_rationale(
        self,
        inhibitors: List[InhibitorAnalysis],
        filters: Dict,
        pharmacophore: Dict
    ) -> str:
        """生成建议理由说明"""
        parts = []
        
        parts.append(f"基于 {len(inhibitors)} 个已知抑制剂的分析：")
        
        if filters.get("min_mw") and filters.get("max_mw"):
            parts.append(f"分子量范围建议: {filters['min_mw']:.1f} - {filters['max_mw']:.1f} Da")
        
        if pharmacophore.get("required_features"):
            parts.append(f"关键药效团特征: {', '.join(pharmacophore['required_features'])}")
        
        if all(not inh.pains_flag for inh in inhibitors):
            parts.append("所有抑制剂均无PAINS特征，建议排除PAINS化合物")
        
        return "；".join(parts)
    
    def suggest_docking_config(
        self,
        inhibitors: List[InhibitorAnalysis],
        receptor_pdb_path: Optional[Path] = None
    ) -> Optional[Dict]:
        """
        基于抑制剂结合位点建议对接参数
        
        分析抑制剂结合位置，优化Grid Box
        """
        # 收集所有有结合位点信息的抑制剂
        inhibitors_with_binding = [inh for inh in inhibitors if inh.binding_site_info]
        
        if not inhibitors_with_binding:
            return None
        
        # 计算平均结合位点中心
        centers = [inh.binding_site_info.center for inh in inhibitors_with_binding]
        avg_center = [
            sum(c[i] for c in centers) / len(centers)
            for i in range(3)
        ]
        
        # 计算平均结合位点大小（取最大值，确保覆盖所有抑制剂）
        sizes = [inh.binding_site_info.size for inh in inhibitors_with_binding]
        max_size = [
            max(s[i] for s in sizes)
            for i in range(3)
        ]
        
        return {
            "center_x": float(avg_center[0]),
            "center_y": float(avg_center[1]),
            "center_z": float(avg_center[2]),
            "size_x": float(max_size[0]),
            "size_y": float(max_size[1]),
            "size_z": float(max_size[2]),
            "rationale": f"基于{len(inhibitors_with_binding)}个抑制剂的结合位点分析"
        }

























