# -*- coding: utf-8 -*-
"""
相互作用分析器 (Interaction Analyzer)

分析受体-配体复合物的全类型相互作用：
1. 氢键 (Hydrogen Bonds) — 距离 < 3.5Å, 供体-受体极性原子
2. 疏水接触 (Hydrophobic Contacts) — 距离 < 4.5Å, C-C 非极性
3. π-π 堆积 (Pi-Stacking) — 环中心距 < 5.5Å, 面角/边角判定
4. 盐桥 (Salt Bridges) — 正负电基团距 < 4.0Å
5. 卤键 (Halogen Bonds) — X···O/N/S 距 < 3.5Å, C-X···Y 角 > 140°
6. 阳离子-π (Cation-Pi) — 正电残基与芳环距 < 6.0Å
"""

import logging
import numpy as np
import math
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors, Descriptors
    from scipy.spatial.distance import cdist
except ImportError:
    pass

logger = logging.getLogger(__name__)

# ==================== 常量定义 ====================

# 带正电的残基侧链原子 (盐桥/阳离子-π 用)
POSITIVE_RESIDUES = {"ARG", "LYS", "HIS"}
# 带负电的残基侧链原子
NEGATIVE_RESIDUES = {"ASP", "GLU"}
# 芳香残基
AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
# 芳香残基环原子名称
AROMATIC_RING_ATOMS = {
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TRP": ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
}
# 正电残基的正电中心原子
POSITIVE_CENTER_ATOMS = {
    "ARG": ["NH1", "NH2", "NE", "CZ"],   # 胍基
    "LYS": ["NZ"],                         # ε-氨基
    "HIS": ["ND1", "NE2"],                 # 咪唑
}
# 负电残基的负电中心原子
NEGATIVE_CENTER_ATOMS = {
    "ASP": ["OD1", "OD2"],  # 羧基
    "GLU": ["OE1", "OE2"],  # 羧基
}
# 卤素元素
HALOGENS = {"Cl", "Br", "I", "F"}


class InteractionAnalyzer:
    def __init__(self):
        self.residue_cache = {}

    def _parse_pdb_residues(self, pdb_path: str) -> Dict[str, Dict[str, Any]]:
        """
        解析 PDB 文件，提取每个残基的原子坐标和类型

        Returns:
            { "A_ASP_123": { "coords": np.array, "atoms": [], "resname": str, ... } }
        """
        residues = {}

        try:
            with open(pdb_path, 'r') as f:
                for line in f:
                    if line.startswith("ATOM") or line.startswith("HETATM"):
                        atom_name = line[12:16].strip()
                        res_name = line[17:20].strip()
                        chain = line[21].strip()
                        res_seq = line[22:26].strip()

                        try:
                            x = float(line[30:38])
                            y = float(line[38:46])
                            z = float(line[46:54])
                        except ValueError:
                            continue

                        res_id = f"{chain}_{res_name}_{res_seq}" if chain else f"{res_name}_{res_seq}"

                        if res_id not in residues:
                            residues[res_id] = {
                                "coords": [],
                                "atoms": [],
                                "types": [],
                                "resname": res_name.upper(),
                            }

                        residues[res_id]["coords"].append([x, y, z])
                        residues[res_id]["atoms"].append(atom_name)

                        # 原子极性分类
                        if atom_name.startswith(("C",)) and not atom_name.startswith(("CL",)):
                            a_type = "hydrophobic"
                        elif atom_name.startswith(("N", "O")):
                            a_type = "polar"
                        elif atom_name.startswith(("S",)):
                            a_type = "polar"
                        else:
                            a_type = "other"
                        residues[res_id]["types"].append(a_type)

            # 转为 numpy 数组 + 计算中心
            for res_id in residues:
                residues[res_id]["coords"] = np.array(residues[res_id]["coords"])
                residues[res_id]["center"] = np.mean(residues[res_id]["coords"], axis=0)

        except Exception as e:
            logger.error(f"解析 PDB 失败 {pdb_path}: {e}")

        return residues

    def _get_ring_center_and_normal(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算环的中心和法向量"""
        center = np.mean(coords, axis=0)
        # 用前3个原子的叉积近似法向量
        if len(coords) >= 3:
            v1 = coords[1] - coords[0]
            v2 = coords[2] - coords[0]
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm > 1e-6:
                normal = normal / norm
            else:
                normal = np.array([0, 0, 1])
        else:
            normal = np.array([0, 0, 1])
        return center, normal

    def _detect_ligand_aromatic_rings(self, mol) -> List[Dict[str, Any]]:
        """检测配体的芳香环"""
        rings = []
        try:
            ring_info = mol.GetRingInfo()
            conf = mol.GetConformer()
            for ring_atoms in ring_info.AtomRings():
                # 检测是否芳香
                is_aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring_atoms)
                if is_aromatic:
                    coords = np.array([list(conf.GetAtomPosition(i)) for i in ring_atoms])
                    center, normal = self._get_ring_center_and_normal(coords)
                    rings.append({
                        "atom_indices": list(ring_atoms),
                        "coords": coords,
                        "center": center,
                        "normal": normal,
                    })
        except Exception:
            pass
        return rings

    def _detect_ligand_charged_groups(self, mol) -> Dict[str, List[np.ndarray]]:
        """检测配体中的带电基团"""
        charged = {"positive": [], "negative": []}
        try:
            conf = mol.GetConformer()
            for atom in mol.GetAtoms():
                fc = atom.GetFormalCharge()
                pos = np.array(list(conf.GetAtomPosition(atom.GetIdx())))
                if fc > 0:
                    charged["positive"].append(pos)
                elif fc < 0:
                    charged["negative"].append(pos)

                # 检测质子化胺 (即使 formal charge 为 0 的 -NH2 也可能是正电)
                if atom.GetSymbol() == "N" and atom.GetTotalNumHs() >= 2:
                    neighbors = [n.GetSymbol() for n in atom.GetNeighbors()]
                    if all(s == "C" for s in neighbors):
                        charged["positive"].append(pos)
        except Exception:
            pass
        return charged

    def _detect_ligand_halogens(self, mol) -> List[Dict[str, Any]]:
        """检测配体中的卤素原子及其几何信息"""
        halogens = []
        try:
            conf = mol.GetConformer()
            for atom in mol.GetAtoms():
                if atom.GetSymbol() in HALOGENS:
                    hal_pos = np.array(list(conf.GetAtomPosition(atom.GetIdx())))
                    # 获取连接的碳原子位置 (C-X 向量)
                    c_pos = None
                    for neighbor in atom.GetNeighbors():
                        if neighbor.GetSymbol() == "C":
                            c_pos = np.array(list(conf.GetAtomPosition(neighbor.GetIdx())))
                            break
                    halogens.append({
                        "symbol": atom.GetSymbol(),
                        "position": hal_pos,
                        "carbon_position": c_pos,
                    })
        except Exception:
            pass
        return halogens

    def analyze_complex(self, receptor_path: str, ligand_mol) -> Dict[str, Any]:
        """
        分析配体与受体的全类型相互作用

        Returns:
            {
                "res_id": ["h_bond", "hydrophobic", "pi_stacking", ...],
                ...
            }
        """
        if receptor_path not in self.residue_cache:
            self.residue_cache[receptor_path] = self._parse_pdb_residues(receptor_path)

        receptor_residues = self.residue_cache[receptor_path]

        if not ligand_mol or ligand_mol.GetNumConformers() == 0:
            return {}

        conf = ligand_mol.GetConformer()
        ligand_coords = conf.GetPositions()
        ligand_atoms = list(ligand_mol.GetAtoms())
        ligand_center = np.mean(ligand_coords, axis=0)

        # 预计算配体特征
        lig_rings = self._detect_ligand_aromatic_rings(ligand_mol)
        lig_charged = self._detect_ligand_charged_groups(ligand_mol)
        lig_halogens = self._detect_ligand_halogens(ligand_mol)

        interactions = {}

        # 粗筛: 距离配体中心 15Å 内的残基
        nearby_residues = []
        for res_id, res_data in receptor_residues.items():
            dist = np.linalg.norm(res_data["center"] - ligand_center)
            if dist < 15.0:
                nearby_residues.append(res_id)

        for res_id in nearby_residues:
            res_data = receptor_residues[res_id]
            res_coords = res_data["coords"]
            res_types = res_data["types"]
            res_atoms = res_data["atoms"]
            resname = res_data["resname"]

            # 距离矩阵: (配体原子, 残基原子)
            dists = cdist(ligand_coords, res_coords)
            min_dist = np.min(dists)

            if min_dist > 6.0:
                continue

            contact_types = set()
            # 记录每种相互作用关联的配体原子编号
            ligand_atom_indices: dict = {}  # {interaction_type: set(atom_idx)}

            # === 1. 氢键 (< 3.5Å, 极性-极性) ===
            rows, cols = np.where(dists < 3.5)
            for r, c in zip(rows, cols):
                l_symbol = ligand_atoms[int(r)].GetSymbol()
                r_type = res_types[int(c)]
                if l_symbol in ("N", "O", "F") and r_type == "polar":
                    contact_types.add("h_bond")
                    ligand_atom_indices.setdefault("h_bond", set()).add(int(r))

            # === 2. 疏水接触 (< 4.5Å, 非极性-非极性) ===
            rows, cols = np.where(dists < 4.5)
            for r, c in zip(rows, cols):
                l_symbol = ligand_atoms[int(r)].GetSymbol()
                r_type = res_types[int(c)]
                if l_symbol in ("C", "S", "I", "Br", "Cl") and r_type == "hydrophobic":
                    contact_types.add("hydrophobic")
                    ligand_atom_indices.setdefault("hydrophobic", set()).add(int(r))

            # === 3. π-π 堆积 (芳香环距 < 5.5Å) ===
            if resname in AROMATIC_RING_ATOMS and lig_rings:
                ring_atom_names = AROMATIC_RING_ATOMS[resname]
                # 提取残基环原子坐标
                res_ring_coords = []
                for i, atom_name in enumerate(res_atoms):
                    if atom_name in ring_atom_names:
                        res_ring_coords.append(res_coords[i])

                if len(res_ring_coords) >= 3:
                    res_ring_coords = np.array(res_ring_coords)
                    res_ring_center, res_ring_normal = self._get_ring_center_and_normal(res_ring_coords)

                    for lig_ring in lig_rings:
                        ring_dist = np.linalg.norm(lig_ring["center"] - res_ring_center)
                        if ring_dist < 5.5:
                            # 计算环面角
                            cos_angle = abs(np.dot(lig_ring["normal"], res_ring_normal))
                            cos_angle = min(1.0, cos_angle)
                            angle_deg = math.degrees(math.acos(cos_angle))

                            # 面对面: 角度 < 30° | 边对面(T形): 角度 > 60°
                            if angle_deg < 30:
                                contact_types.add("pi_stacking_parallel")
                                for idx in lig_ring["atom_indices"]:
                                    ligand_atom_indices.setdefault("pi_stacking", set()).add(idx)
                            elif angle_deg > 60:
                                contact_types.add("pi_stacking_t_shaped")
                                for idx in lig_ring["atom_indices"]:
                                    ligand_atom_indices.setdefault("pi_stacking", set()).add(idx)

            # === 4. 盐桥 (正负电距 < 4.0Å) ===
            # 4a: 配体正电 ↔ 残基负电
            if resname in NEGATIVE_RESIDUES and lig_charged["positive"]:
                neg_atom_names = NEGATIVE_CENTER_ATOMS.get(resname, [])
                neg_coords = [res_coords[i] for i, a in enumerate(res_atoms) if a in neg_atom_names]
                if neg_coords:
                    neg_center = np.mean(neg_coords, axis=0)
                    for atom in ligand_mol.GetAtoms():
                        if atom.GetFormalCharge() > 0 or (atom.GetSymbol() == "N" and atom.GetTotalNumHs() >= 2):
                            pos = np.array(list(conf.GetAtomPosition(atom.GetIdx())))
                            if np.linalg.norm(pos - neg_center) < 4.0:
                                contact_types.add("salt_bridge")
                                ligand_atom_indices.setdefault("salt_bridge", set()).add(atom.GetIdx())

            # 4b: 配体负电 ↔ 残基正电
            if resname in POSITIVE_RESIDUES and lig_charged["negative"]:
                pos_atom_names = POSITIVE_CENTER_ATOMS.get(resname, [])
                pos_coords = [res_coords[i] for i, a in enumerate(res_atoms) if a in pos_atom_names]
                if pos_coords:
                    pos_center = np.mean(pos_coords, axis=0)
                    for atom in ligand_mol.GetAtoms():
                        if atom.GetFormalCharge() < 0:
                            neg_pos = np.array(list(conf.GetAtomPosition(atom.GetIdx())))
                            if np.linalg.norm(neg_pos - pos_center) < 4.0:
                                contact_types.add("salt_bridge")
                                ligand_atom_indices.setdefault("salt_bridge", set()).add(atom.GetIdx())

            # === 5. 卤键 (X···Y < 3.5Å, C-X···Y > 140°) ===
            if lig_halogens:
                for hal in lig_halogens:
                    hal_pos = hal["position"]
                    c_pos = hal["carbon_position"]
                    for i, r_type in enumerate(res_types):
                        if r_type == "polar":
                            y_pos = res_coords[i]
                            xy_dist = np.linalg.norm(hal_pos - y_pos)
                            if xy_dist < 3.5 and c_pos is not None:
                                # 计算 C-X···Y 角度
                                v_cx = hal_pos - c_pos
                                v_xy = y_pos - hal_pos
                                cos_a = np.dot(v_cx, v_xy) / (np.linalg.norm(v_cx) * np.linalg.norm(v_xy) + 1e-8)
                                angle = math.degrees(math.acos(min(1, max(-1, cos_a))))
                                if angle > 140:
                                    contact_types.add("halogen_bond")

            # === 6. 阳离子-π (正电残基 ↔ 配体芳环 < 6.0Å) ===
            if resname in POSITIVE_RESIDUES and lig_rings:
                pos_atom_names = POSITIVE_CENTER_ATOMS.get(resname, [])
                pos_coords_list = [res_coords[i] for i, a in enumerate(res_atoms) if a in pos_atom_names]
                if pos_coords_list:
                    pos_center = np.mean(pos_coords_list, axis=0)
                    for lig_ring in lig_rings:
                        if np.linalg.norm(pos_center - lig_ring["center"]) < 6.0:
                            contact_types.add("cation_pi")

            if contact_types:
                # 将 set 转为 list 便于 JSON 序列化
                interactions[res_id] = {
                    "types": list(contact_types),
                    "ligand_atom_indices": {k: sorted(list(v)) for k, v in ligand_atom_indices.items()}
                }

        return interactions


    def generate_fingerprint_matrix(self, complex_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成多个复合物的相互作用指纹矩阵"""
        all_residues = set()
        for item in complex_list:
            all_residues.update(item["interactions"].keys())

        sorted_residues = sorted(list(all_residues),
            key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0)

        matrix = []
        ligands = []

        for item in complex_list:
            ligands.append(item["name"])
            row = []
            ints = item["interactions"]
            for res in sorted_residues:
                val = 0
                if res in ints:
                    types = ints[res]
                    if "salt_bridge" in types:
                        val = 4  # 最强
                    elif "h_bond" in types:
                        val = 3
                    elif any("pi_stacking" in t for t in types):
                        val = 2
                    elif "hydrophobic" in types:
                        val = 1
                row.append(val)
            matrix.append(row)

        return {
            "matrix": matrix,
            "residues": sorted_residues,
            "ligands": ligands,
        }


# ==================== 便捷函数 ====================

def analyze_ligand_receptor_interactions(
    receptor_path: str,
    ligand_pdbqt: str,
    distance_cutoff: float = 5.0
) -> Dict[str, Any]:
    """
    分析配体-受体相互作用（供 docking_service 调用的便捷函数）

    Returns:
        完整的相互作用分析结果，包含所有 6 种类型
    """
    import tempfile
    import os

    result = {
        'total_score': 0.0,
        'num_hbonds': 0,
        'num_hydrophobic': 0,
        'num_pi_pi': 0,
        'num_salt_bridges': 0,
        'num_halogen_bonds': 0,
        'num_cation_pi': 0,
        'description': '',
        'binding_residues': {},
        'contact_residues': [],
        'hydrogen_bonds': [],
        'hydrophobic_contacts': [],
        'pi_stacking': [],
        'salt_bridges': [],
        'halogen_bonds': [],
        'cation_pi': [],
    }

    try:
        # 性能优化：使用内存字符串流替代磁盘临时文件
        # 转换 PDBQT 到 PDB 格式
        ad_type_to_element = {
            'A': ' C', 'C': ' C', 'N': ' N', 'NA': ' N', 'NS': ' N',
            'O': ' O', 'OA': ' O', 'OS': ' O', 'S': ' S', 'SA': ' S',
            'H': ' H', 'HD': ' H', 'HS': ' H', 'HC': ' H',
            'P': ' P', 'F': ' F', 'CL': 'CL', 'BR': 'BR', 'I': ' I',
            'FE': 'FE', 'ZN': 'ZN', 'MG': 'MG', 'CA': 'CA', 'MN': 'MN'
        }

        pdb_lines = []
        for line in ligand_pdbqt.split('\n'):
            if line.startswith(('ATOM', 'HETATM')):
                if len(line) >= 78:
                    ad_type = line[77:79].strip().upper()
                    element = ad_type_to_element.get(ad_type)
                    if element:
                        line = line[:76] + element.rjust(2) + (line[78:] if len(line) > 78 else '')
                    elif ad_type and ad_type[0] in 'CNOFPSHIBR':
                        line = line[:76] + ad_type[0].rjust(2) + (line[78:] if len(line) > 78 else '')
                pdb_lines.append(line[:78])
            elif line.startswith(('CONECT', 'END')):
                pdb_lines.append(line)

        pdb_block = '\n'.join(pdb_lines)
        ligand_mol = Chem.MolFromPDBBlock(pdb_block, removeHs=False, sanitize=False)

        if ligand_mol is None or ligand_mol.GetNumAtoms() == 0:
            logger.debug("RDKit 无法从内存解析 PDBQT 配体")
            result['description'] = '配体解析失败'
            return result

        # 修复：由于禁用了 sanitize，必须显式初始化环信息，否则分析芳香环时会报错 RingInfo not initialized
        try:
            Chem.FastFindRings(ligand_mol)
        except Exception as ring_err:
            logger.warning(f"RDKit 环信息初始化失败: {ring_err}")

        if ligand_mol.GetNumConformers() == 0:
            result['description'] = '配体没有 3D 构象'
            return result

        # 性能优化：使用单例/缓存模式的分析器，避免由于实例化导致的受体重复解析
        if not hasattr(analyze_ligand_receptor_interactions, "_analyzer"):
            analyze_ligand_receptor_interactions._analyzer = InteractionAnalyzer()
        
        analyzer = analyze_ligand_receptor_interactions._analyzer
        interactions = analyzer.analyze_complex(receptor_path, ligand_mol)

        # 统计各类型相互作用
        contact_residues = []
        binding_residues_by_type = {
            'hydrogen_bond': [],
            'hydrophobic': [],
            'pi_stacking': [],
            'salt_bridge': [],
            'halogen_bond': [],
            'cation_pi': [],
        }

        hydrogen_bonds = []
        hydrophobic_contacts = []
        pi_stacking_list = []
        salt_bridges_list = []
        halogen_bonds_list = []
        cation_pi_list = []

        for res_id, res_contact in interactions.items():
            contact_residues.append(res_id)
            # 兼容新版字典格式 {types: [...], ligand_atom_indices: {...}}
            if isinstance(res_contact, dict):
                interaction_types = res_contact.get('types', [])
                lig_atom_idx = res_contact.get('ligand_atom_indices', {})
            else:
                interaction_types = res_contact  # 向后兼容旧版 list 格式
                lig_atom_idx = {}

            if 'h_bond' in interaction_types:
                binding_residues_by_type['hydrogen_bond'].append(res_id)
                hydrogen_bonds.append({
                    'residue': res_id, 'type': 'hydrogen_bond',
                    'ligand_atom_indices': lig_atom_idx.get('h_bond', [])
                })

            if 'hydrophobic' in interaction_types:
                binding_residues_by_type['hydrophobic'].append(res_id)
                hydrophobic_contacts.append({
                    'residue': res_id, 'type': 'hydrophobic',
                    'ligand_atom_indices': lig_atom_idx.get('hydrophobic', [])
                })

            if 'pi_stacking_parallel' in interaction_types:
                binding_residues_by_type['pi_stacking'].append(res_id)
                pi_stacking_list.append({
                    'residue': res_id, 'type': 'parallel', 'label': '面对面',
                    'ligand_atom_indices': lig_atom_idx.get('pi_stacking', [])
                })
            elif 'pi_stacking_t_shaped' in interaction_types:
                binding_residues_by_type['pi_stacking'].append(res_id)
                pi_stacking_list.append({
                    'residue': res_id, 'type': 't_shaped', 'label': 'T 形',
                    'ligand_atom_indices': lig_atom_idx.get('pi_stacking', [])
                })

            if 'salt_bridge' in interaction_types:
                binding_residues_by_type['salt_bridge'].append(res_id)
                salt_bridges_list.append({
                    'residue': res_id, 'type': 'salt_bridge',
                    'ligand_atom_indices': lig_atom_idx.get('salt_bridge', [])
                })

            if 'halogen_bond' in interaction_types:
                binding_residues_by_type['halogen_bond'].append(res_id)
                halogen_bonds_list.append({'residue': res_id, 'type': 'halogen_bond'})

            if 'cation_pi' in interaction_types:
                binding_residues_by_type['cation_pi'].append(res_id)
                cation_pi_list.append({'residue': res_id, 'type': 'cation_pi'})

        num_hbonds = len(hydrogen_bonds)
        num_hydrophobic = len(hydrophobic_contacts)
        num_pi_pi = len(pi_stacking_list)
        num_salt_bridges = len(salt_bridges_list)
        num_halogen_bonds = len(halogen_bonds_list)
        num_cation_pi = len(cation_pi_list)

        # 综合评分 (权重: 盐桥3 > 氢键2 > π-π 1.5 > 卤键1.5 > 阳离子-π 1 > 疏水0.5)
        total_score = (num_salt_bridges * 3.0 + num_hbonds * 2.0 +
                      num_pi_pi * 1.5 + num_halogen_bonds * 1.5 +
                      num_cation_pi * 1.0 + num_hydrophobic * 0.5)

        # 生成描述
        desc_parts = []

        # 概述
        type_counts = []
        if num_hbonds > 0: type_counts.append(f"{num_hbonds} 个氢键")
        if num_hydrophobic > 0: type_counts.append(f"{num_hydrophobic} 个疏水接触")
        if num_pi_pi > 0: type_counts.append(f"{num_pi_pi} 个 π-π 堆积")
        if num_salt_bridges > 0: type_counts.append(f"{num_salt_bridges} 个盐桥")
        if num_halogen_bonds > 0: type_counts.append(f"{num_halogen_bonds} 个卤键")
        if num_cation_pi > 0: type_counts.append(f"{num_cation_pi} 个阳离子-π")

        if type_counts:
            desc_parts.append(f"配体与受体形成 {'、'.join(type_counts)}")
        else:
            desc_parts.append("未检测到明显的非共价相互作用")

        # 关键残基
        for type_label, residues in [
            ("氢键", binding_residues_by_type['hydrogen_bond']),
            ("π-π 堆积", binding_residues_by_type['pi_stacking']),
            ("盐桥", binding_residues_by_type['salt_bridge']),
            ("疏水", binding_residues_by_type['hydrophobic']),
        ]:
            if residues:
                names = [r.split('_')[-1] if '_' in r else r for r in residues[:5]]
                desc_parts.append(f"{type_label}作用残基: {', '.join(names)}" +
                                ("等" if len(residues) > 5 else ""))

        # 结合模式评估
        total_types = sum(1 for c in [num_hbonds, num_hydrophobic, num_pi_pi,
                                      num_salt_bridges, num_halogen_bonds, num_cation_pi] if c > 0)
        if total_types >= 4:
            desc_parts.append("结合模式多样，具有丰富的非共价相互作用网络")
        elif num_salt_bridges > 0 and num_hbonds >= 2:
            desc_parts.append("结合模式以强极性相互作用（盐桥+氢键）为核心")
        elif num_hbonds >= 3 and num_hydrophobic >= 5:
            desc_parts.append("结合模式稳定，兼具极性和非极性相互作用")
        elif num_pi_pi >= 2:
            desc_parts.append("芳香堆积是结合的重要驱动力")

        description = '。'.join(desc_parts) + '。' if desc_parts else '未检测到明显相互作用'

        result = {
            'total_score': round(total_score, 2),
            'num_hbonds': num_hbonds,
            'num_hydrophobic': num_hydrophobic,
            'num_pi_pi': num_pi_pi,
            'num_salt_bridges': num_salt_bridges,
            'num_halogen_bonds': num_halogen_bonds,
            'num_cation_pi': num_cation_pi,
            'description': description,
            'binding_residues': binding_residues_by_type,
            'contact_residues': contact_residues,
            'hydrogen_bonds': hydrogen_bonds,
            'hydrophobic_contacts': hydrophobic_contacts,
            'pi_stacking': pi_stacking_list,
            'salt_bridges': salt_bridges_list,
            'halogen_bonds': halogen_bonds_list,
            'cation_pi': cation_pi_list,
        }

        logger.debug(f"相互作用分析完成: {description}")

    except Exception as e:
        logger.warning(f"相互作用分析失败: {e}", exc_info=True)
        result['description'] = f'分析失败: {str(e)}'

    return result
