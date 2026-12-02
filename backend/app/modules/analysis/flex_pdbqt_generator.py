import os
import copy
from typing import List, Dict, Tuple, Set, Any
import logging

logger = logging.getLogger(__name__)

# 定义支持的柔性残基和其旋转拓扑树
# 结构: [ROOT_atoms], [[bond_start, bond_end, [branch_atoms], [sub_branches]]]
# 使用递归或扁平结构定义
# Vina 的拓扑要求：ROOT 必须是定点分支的起点，通常 N, CA, C, O 是不动的，CB 随之也不动(实际上 CA-CB 键可旋转，所以 ROOT 应包含 CA, CB 应该是第一分支的起点? 
# 根据 standard prepare_flexreceptor，通常 N, CA, C, O 留在 rigid receptor 中，
# 而在 flex receptor 里，ROOT 至少要包含 CA 和 CB。
# 但为使得化学键不断开且保证锚点，通常把 N, CA, C, O, CB 等不能旋转的部分放在 rigid，或者放进 flex 的 ROOT。
# 这里我们采用一种简化版但 Vina 完全接受的方案：
# 1. 提取所有侧链原子（CB及以后）
# 2. 从原 rigid PDBQT 移除这些侧链原子（保留 N, CA, C, O, 以及 CB？Vina 推荐保留主链，将 CB 放入 Flex 的 ROOT）
# 让我们使用经典的 MGLTools 分配：
# - Rigid Receptor 保留: N, CA, C, O, H, HA 等主链原子（有些时候连 CB 都在 Flex 的 ROOT）
# 我们统一策略：Rigid 包含 N, CA, C, O, 主链H。Flex 包含 CB 作为 ROOT，并且定义随后的 Branch。

FLEX_TOPOLOGY = {
    # 例子：ARG
    # ROOT: CB, HB1, HB2
    # Branch 1 (CB-CG): CG, HG1, HG2
    # Branch 1.1 (CG-CD): CD, HD1, HD2
    # Branch 1.1.1 (CD-NE): NE, HE
    # Branch 1.1.1.1 (NE-CZ): CZ, NH1, HH11, HH12, NH2, HH21, HH22
    'ARG': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG1', 'HG2', 'HG3', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'CD'), 'atoms': ['CD', 'HD1', 'HD2', 'HD3', 'HD'], 'sub_branches': [
                    {'bond': ('CD', 'NE'), 'atoms': ['NE', 'HE'], 'sub_branches': [
                        {'bond': ('NE', 'CZ'), 'atoms': ['CZ', 'NH1', 'HH11', 'HH12', 'HH1', 'NH2', 'HH21', 'HH22', 'HH2'], 'sub_branches': []}
                    ]}
                ]}
            ]}
        ]
    },
    'LYS': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG1', 'HG2', 'HG3', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'CD'), 'atoms': ['CD', 'HD1', 'HD2', 'HD3', 'HD'], 'sub_branches': [
                    {'bond': ('CD', 'CE'), 'atoms': ['CE', 'HE1', 'HE2', 'HE3', 'HE'], 'sub_branches': [
                        {'bond': ('CE', 'NZ'), 'atoms': ['NZ', 'HZ1', 'HZ2', 'HZ3', 'HZ'], 'sub_branches': []}
                    ]}
                ]}
            ]}
        ]
    },
    'MET': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG1', 'HG2', 'HG3', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'SD'), 'atoms': ['SD'], 'sub_branches': [
                    {'bond': ('SD', 'CE'), 'atoms': ['CE', 'HE1', 'HE2', 'HE3', 'HE'], 'sub_branches': []}
                ]}
            ]}
        ]
    },
    'GLU': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG1', 'HG2', 'HG3', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'CD'), 'atoms': ['CD', 'OE1', 'OE2', 'HE1', 'HE2', 'HE'], 'sub_branches': []}
            ]}
        ]
    },
    'GLN': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG1', 'HG2', 'HG3', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'CD'), 'atoms': ['CD', 'OE1', 'NE2', 'HE21', 'HE22', 'HE2'], 'sub_branches': []}
            ]}
        ]
    },
    'ASP': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'OD1', 'OD2', 'HD1', 'HD2', 'HD'], 'sub_branches': []}
        ]
    },
    'ASN': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'OD1', 'ND2', 'HD21', 'HD22', 'HD2'], 'sub_branches': []}
        ]
    },
    'PHE': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'CD1', 'HD1', 'CD2', 'HD2', 'CE1', 'HE1', 'CE2', 'HE2', 'CZ', 'HZ'], 'sub_branches': []}
        ]
    },
    'TYR': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'CD1', 'HD1', 'CD2', 'HD2', 'CE1', 'HE1', 'CE2', 'HE2', 'CZ', 'OH', 'HH'], 'sub_branches': []}
        ]
    },
    'TRP': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'CD1', 'HD1', 'CD2', 'NE1', 'HE1', 'CE2', 'CE3', 'HE3', 'CZ2', 'HZ2', 'CZ3', 'HZ3', 'CH2', 'HH2'], 'sub_branches': []}
        ]
    },
    'HIS': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'ND1', 'HD1', 'CD2', 'HD2', 'CE1', 'HE1', 'NE2', 'HE2'], 'sub_branches': []}
        ]
    },
    'LEU': {
        'root': ['CB', 'HB1', 'HB2', 'HB3', 'HB'],
        'branches': [
            {'bond': ('CB', 'CG'), 'atoms': ['CG', 'HG'], 'sub_branches': [
                {'bond': ('CG', 'CD1'), 'atoms': ['CD1', 'HD11', 'HD12', 'HD13', 'HD1'], 'sub_branches': []},
                {'bond': ('CG', 'CD2'), 'atoms': ['CD2', 'HD21', 'HD22', 'HD23', 'HD2'], 'sub_branches': []}
            ]}
        ]
    },
    'ILE': {
        'root': ['CB', 'HB', 'CG2', 'HG21', 'HG22', 'HG23', 'HG2'],
        'branches': [
            {'bond': ('CB', 'CG1'), 'atoms': ['CG1', 'HG12', 'HG13', 'HG1'], 'sub_branches': [
                {'bond': ('CG1', 'CD1'), 'atoms': ['CD1', 'HD11', 'HD12', 'HD13', 'HD1', 'CD'], 'sub_branches': []}
            ]}
        ]
    }
}

class FlexPDBQTGenerator:
    """生成柔性受体和刚性受体的 PDBQT 文件对。"""

    @classmethod
    def generate(cls, receptor_pdbqt: str, flexible_residues: List[Dict[str, Any]]) -> Tuple[str, str]:
        """
        分离出刚性和柔性部分，并写入新的 PDBQT 文件。
        
        Args:
            receptor_pdbqt: 原始刚性全量受体文件的路径
            flexible_residues: 需要设定为柔性的残基列表，如 [{"chain": "A", "resid": 215, "resname": "ARG"}, ...]
            
        Returns:
            Tuple[str, str]: (rigid_pdbqt_path, flex_pdbqt_path)
        """
        if not flexible_residues:
            return receptor_pdbqt, None

        logger.info(f"生成柔性和刚性分离的 PDBQT (柔性残基数: {len(flexible_residues)})")

        with open(receptor_pdbqt, 'r') as f:
            lines = f.readlines()

        # Parse the original file into structured dict
        # We need atoms grouped by residue
        residues_data = {}
        header_lines = []
        
        for line in lines:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                chain = line[21]
                try:
                    resid = int(line[22:26].strip())
                    resname = line[17:20].strip()
                    atom_name = line[12:16].strip()
                except ValueError:
                    continue
                
                key = f"{chain}:{resid}"
                if key not in residues_data:
                    residues_data[key] = {'resname': resname, 'chain': chain, 'resid': resid, 'atoms': []}
                residues_data[key]['atoms'].append((atom_name, line))
            elif not line.startswith("ROOT") and not line.startswith("BRANCH") and not line.startswith("END"):
                header_lines.append(line)

        # Set of flexible keys
        flex_keys = {f"{r['chain']}:{r['resid']}" for r in flexible_residues}
        
        rigid_lines = header_lines[:]
        flex_lines = []

        atom_type_warns = set()

        # Process each residue
        for key, rdata in residues_data.items():
            resname = rdata['resname']
            
            if key in flex_keys and resname in FLEX_TOPOLOGY:
                # 柔性拆分逻辑
                topology = FLEX_TOPOLOGY[resname]
                
                # Rigid部分：主链原子 (不包含在 ROOT 和 Branches 里的原子，比如 N, CA, C, O)
                flex_atom_names = set(topology['root'])
                
                # 递归搜集所有分配给 flex 的原子名
                def get_all_branch_atoms(branches):
                    names = set()
                    for b in branches:
                        names.update(b['atoms'])
                        if 'sub_branches' in b:
                            names.update(get_all_branch_atoms(b['sub_branches']))
                    return names
                
                flex_atom_names.update(get_all_branch_atoms(topology['branches']))
                
                # Identify atoms
                rigid_res_lines = []
                flex_atoms_map = {} # atom_name -> line
                
                for atom_name, line in rdata['atoms']:
                    if atom_name in flex_atom_names:
                        flex_atoms_map[atom_name] = line
                    else:
                        rigid_res_lines.append(line)
                
                rigid_lines.extend(rigid_res_lines)
                
                # 构建 Flex PDBQT 块
                flex_lines.append(f"BEGIN_RES {resname} {rdata['chain']} {rdata['resid']}\n")
                
                # Write ROOT
                flex_lines.append("ROOT\n")
                for aname in topology['root']:
                    if aname in flex_atoms_map:
                        flex_lines.append(flex_atoms_map[aname])
                flex_lines.append("ENDROOT\n")
                
                # 递归写入 Branch
                def write_branch(branches):
                    for b in branches:
                        bond_start, bond_end = b['bond']
                        # Find indices in PDBQT (atom index is at col 6:11)
                        if bond_start not in flex_atoms_map or bond_end not in flex_atoms_map:
                            # 缺失某些原子（如已优化去除氢），跳过 BRANCH 但是连带 atoms 写出
                            for aname in b['atoms']:
                                if aname in flex_atoms_map:
                                    flex_lines.append(flex_atoms_map[aname])
                            if 'sub_branches' in b:
                                write_branch(b['sub_branches'])
                            continue
                            
                        idx_start = flex_atoms_map[bond_start][6:11].strip()
                        idx_end = flex_atoms_map[bond_end][6:11].strip()
                        
                        flex_lines.append(f"BRANCH {idx_start:>3} {idx_end:>3}\n")
                        for aname in b['atoms']:
                            if aname in flex_atoms_map:
                                flex_lines.append(flex_atoms_map[aname])
                                
                        if 'sub_branches' in b:
                            write_branch(b['sub_branches'])
                            
                        flex_lines.append(f"ENDBRANCH {idx_start:>3} {idx_end:>3}\n")
                
                write_branch(topology['branches'])
                flex_lines.append(f"END_RES {resname} {rdata['chain']} {rdata['resid']}\n")
                
            else:
                # 非柔性残基或未知拓扑残基：直接放入 Rigid
                if key in flex_keys and resname not in FLEX_TOPOLOGY:
                    if resname not in atom_type_warns:
                        logger.warning(f"由于缺少拓扑定义，残基 {resname} 将被强制降级为刚性模块")
                        atom_type_warns.add(resname)
                        
                for _, line in rdata['atoms']:
                    rigid_lines.append(line)

        # 写入返回路径
        base_dir = os.path.dirname(receptor_pdbqt)
        base_name = os.path.basename(receptor_pdbqt).replace('.pdbqt', '')
        
        rigid_path = os.path.join(base_dir, f"{base_name}_rigid.pdbqt")
        flex_path = os.path.join(base_dir, f"{base_name}_flex.pdbqt")

        with open(rigid_path, 'w') as f:
            f.writelines(rigid_lines)
            
        with open(flex_path, 'w') as f:
            f.writelines(flex_lines)
            
        return rigid_path, flex_path
