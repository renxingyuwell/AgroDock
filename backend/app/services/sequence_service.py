"""
序列提取服务 - 从 PDB 文件提取蛋白质序列
"""
from typing import Optional
import re


class SequenceService:
    """从 PDB 内容提取蛋白质序列"""
    
    # 标准氨基酸三字母码到单字母码映射
    AA_MAP = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E',
        'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N',
        'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
        'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }
    
    @staticmethod
    def extract_from_pdb(pdb_content: str, chain_id: Optional[str] = None) -> str:
        """
        从 PDB 内容提取氨基酸序列
        
        Args:
            pdb_content: PDB 文件内容
            chain_id: 链 ID，如果为 None 则提取第一条链
            
        Returns:
            单字母氨基酸序列字符串
        """
        if not pdb_content:
            raise ValueError("PDB content is empty")
        
        lines = pdb_content.split('\n')
        residues = {}
        target_chain = chain_id
        
        for line in lines:
            # 只处理 ATOM 或 HETATM 记录
            if not line.startswith(('ATOM', 'HETATM')):
                continue
            
            # PDB 格式固定列位置
            try:
                atom_name = line[12:16].strip()
                res_name = line[17:20].strip()
                chain = line[21:22].strip()
                res_seq = int(line[22:26].strip())
            except (ValueError, IndexError):
                continue
            
            # 如果没有指定链，使用第一条链
            if target_chain is None and chain:
                target_chain = chain
            
            # 只处理目标链
            if chain != target_chain:
                continue
            
            # 只保留 CA 原子（每个残基一个）
            if atom_name != 'CA':
                continue
            
            # 转换为单字母码
            if res_name in SequenceService.AA_MAP:
                residues[res_seq] = SequenceService.AA_MAP[res_name]
        
        if not residues:
            raise ValueError(f"No valid residues found in PDB (chain: {target_chain or 'auto'})")
        
        # 按残基编号排序并组合成序列
        sorted_residues = sorted(residues.items())
        sequence = ''.join([res[1] for res in sorted_residues])
        
        return sequence
    
    @staticmethod
    def validate_sequence(sequence: str) -> bool:
        """验证序列是否为合法的氨基酸序列"""
        if not sequence:
            return False
        return bool(re.match(r'^[ACDEFGHIKLMNPQRSTVWY]+$', sequence))


# 创建单例实例
sequence_service = SequenceService()
