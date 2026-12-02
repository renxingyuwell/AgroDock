"""
分子验证模块：全面的化学合理性检查
用于虚拟筛选前的分子质量控制和过滤
"""
import logging
from typing import Dict, Any, List
from rdkit import Chem

logger = logging.getLogger(__name__)


class MoleculeValidator:
    """分子验证器"""
    
    @staticmethod
    def validate_molecule_comprehensive(mol: Chem.Mol) -> Dict[str, Any]:
        """
        全面的分子验证
        
        检查项：
        1. 基础有效性（非空、原子数>0）
        2. 价态合理性
        3. 金属原子检测
        4. 环张力检查（大环）
        5. 原子数范围（5-200）
        
        Args:
            mol: RDKit分子对象
            
        Returns:
            包含valid, issues, warnings的字典
        """
        issues: List[str] = []
        warnings: List[str] = []
        
        # 1. 基础检查
        if mol is None:
            return {
                "valid": False,
                "issues": ["分子对象为空"],
                "warnings": []
            }
        
        if mol.GetNumAtoms() == 0:
            return {
                "valid": False,
                "issues": ["分子原子数为0"],
                "warnings": []
            }
        
        num_atoms = mol.GetNumAtoms()
        
        # 2. 原子数范围检查
        if num_atoms < 5:
            return {
                "valid": False,
                "issues": [f"分子原子数过少({num_atoms})，可能是无效分子"],
                "warnings": []
            }
        elif num_atoms > 200:
            return {
                "valid": False,
                "issues": [f"分子过大({num_atoms}个原子)，计算成本过高"],
                "warnings": []
            }
        
        # 3. 价态检查
        try:
            for atom in mol.GetAtoms():
                try:
                    # 获取价态
                    valence = atom.GetTotalValence()
                    # 某些原子类型可能没有MaxValence，需要异常处理
                    try:
                        max_valence = atom.GetMaxValence()
                        if max_valence > 0 and valence > max_valence:
                            issues.append(
                                f"原子 {atom.GetIdx()} ({atom.GetSymbol()}) 价态异常: "
                                f"当前价态={valence}, 最大价态={max_valence}"
                            )
                    except:
                        # 某些原子类型可能无法获取MaxValence，跳过
                        pass
                except Exception as e:
                    logger.debug(f"检查原子 {atom.GetIdx()} 价态时出错: {e}")
        except Exception as e:
            logger.warning(f"价态检查失败: {e}")
        
        # 4. 金属原子检测（某些金属可能需要特殊处理）
        try:
            metal_symbols = ['Li', 'Na', 'K', 'Rb', 'Cs', 'Fr',  # 碱金属
                            'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra',  # 碱土金属
                            'Fe', 'Zn', 'Cu', 'Mn', 'Co', 'Ni']  # 过渡金属
            metal_atoms = [atom for atom in mol.GetAtoms() 
                          if atom.GetSymbol() in metal_symbols]
            if metal_atoms:
                metal_list = [atom.GetSymbol() for atom in metal_atoms]
                warnings.append(
                    f"检测到金属原子: {', '.join(set(metal_list))}。"
                    "金属原子可能需要特殊处理（如添加电荷），可能影响对接结果"
                )
        except Exception as e:
            logger.debug(f"金属原子检测失败: {e}")
        
        # 5. 环张力检查（大环可能有问题）
        try:
            ring_info = mol.GetRingInfo()
            if ring_info:
                large_rings = []
                for ring in ring_info.AtomRings():
                    if len(ring) > 12:
                        large_rings.append(len(ring))
                
                if large_rings:
                    max_ring_size = max(large_rings)
                    warnings.append(
                        f"检测到大环结构（最大环大小: {max_ring_size}原子）。"
                        "大环结构可能影响构象生成和对接准确性"
                    )
        except Exception as e:
            logger.debug(f"环张力检查失败: {e}")
        
        # 6. 检查是否有明显的结构问题
        try:
            # 检查是否有孤立的原子（未连接的原子）
            isolated_atoms = []
            for atom in mol.GetAtoms():
                if atom.GetDegree() == 0:
                    isolated_atoms.append(atom.GetIdx())
            
            if isolated_atoms:
                issues.append(f"检测到孤立原子（未连接的原子）: {isolated_atoms}")
        except Exception as e:
            logger.debug(f"孤立原子检查失败: {e}")
        
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings
        }
    
    @staticmethod
    def validate_molecule_simple(mol: Chem.Mol) -> bool:
        """
        简单的分子验证（快速检查）
        
        仅检查基础有效性，用于快速过滤
        
        Args:
            mol: RDKit分子对象
            
        Returns:
            是否有效
        """
        if mol is None:
            return False
        
        num_atoms = mol.GetNumAtoms()
        if num_atoms == 0:
            return False
        
        if num_atoms < 5 or num_atoms > 200:
            return False
        
        return True




















