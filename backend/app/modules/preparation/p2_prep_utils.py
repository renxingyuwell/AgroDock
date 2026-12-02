# -*- coding: utf-8 -*-
"""
P2 受体/配体准备增强模块 (Receptor/Ligand Preparation Enhancement)

提供智能质子化、结构水处理、互变异构体枚举等功能。

功能列表:
- P2.1 PropKa 质子化状态预测 (需要安装 propka)
- P2.2 结构水保留策略
- P2.3 互变异构体枚举增强
"""

import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


# ==================== P2.1 PropKa 质子化 ====================

def run_propka_analysis(pdb_path: str, ph: float = 7.4) -> Dict[str, Any]:
    """
    使用 PropKa 预测蛋白质残基的 pKa 值
    
    Args:
        pdb_path: PDB 文件路径
        ph: 目标 pH 值 (默认 7.4)
        
    Returns:
        包含各残基 pKa 预测值的字典
    """
    try:
        # 抑制 PropKa 的冗余日志
        propka_logger = logging.getLogger('propka')
        propka_logger.setLevel(logging.WARNING)
        
        import propka.run as pk
        import shutil as _shutil
        import tempfile as _tempfile
        from pathlib import Path as _Path

        # 运行 PropKa 分析：禁用落盘 .pka 文件并在临时沙箱执行以彻底避免污染工作目录
        try:
            my_molecule = pk.single(pdb_path, write_pka=False)
        except TypeError:
            with _tempfile.TemporaryDirectory(prefix="propka_iso_") as _tmp_dir:
                _src_p = _Path(pdb_path)
                _dst_p = _Path(_tmp_dir) / _src_p.name
                _shutil.copyfile(_src_p, _dst_p)
                _old_cwd = os.getcwd()
                try:
                    os.chdir(_tmp_dir)
                    my_molecule = pk.single(str(_dst_p))
                finally:
                    os.chdir(_old_cwd)
        
        results = {
            'ph': ph,
            'residues': {},
            'protonation_changes': []
        }
        
        # 提取相关残基的 CA 坐标，用于检测催化三联体 (HIS-ASP/GLU-SER/CYS/THR)
        ca_coords = {}
        try:
            with open(pdb_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                        res_name = line[17:20].strip()
                        chain_id = line[21].strip()
                        try:
                            res_num = int(line[22:26].strip())
                            x = float(line[30:38].strip())
                            y = float(line[38:46].strip())
                            z = float(line[46:54].strip())
                            k = f"{chain_id}:{res_name}{res_num}"
                            ca_coords[k] = (x, y, z)
                        except ValueError:
                            pass
        except Exception as e:
            logger.debug(f"提取坐标失败: {e}")
            
        def _dist(c1, c2):
            return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2 + (c1[2]-c2[2])**2)**0.5
        
        # 收集各残基的 pKa 值
        for group in my_molecule.conformations["AVR"].groups:
            res_name = group.residue_type
            
            # 兼容性修复: PropKa 3.4+ Group 对象属性变化
            # res_num 和 chain_id 可能位于 group.atom
            atom = getattr(group, 'atom', None)
            
            if hasattr(group, 'res_num'):
                res_num = group.res_num
            elif atom and hasattr(atom, 'res_num'):
                res_num = atom.res_num
            else:
                res_num = -1  # Fallback
                
            if hasattr(group, 'chain_id'):
                chain_id = group.chain_id
            elif atom and hasattr(atom, 'chain_id'):
                chain_id = atom.chain_id
            else:
                chain_id = 'A' # Fallback
                
            pka = group.pka_value
            
            key = f"{chain_id}:{res_name}{res_num}"
            results['residues'][key] = {
                'residue': res_name,
                'chain': chain_id,
                'number': res_num,
                'pka': pka
            }
            
            # 判断是否需要调整质子化状态
            if res_name in ['ASP', 'GLU'] and pka > ph:
                results['protonation_changes'].append({
                    'residue': key,
                    'type': 'protonate',
                    'reason': f'pKa ({pka:.1f}) > pH ({ph})'
                })
            elif res_name == 'HIS' and pka < ph:
                # 模块 1：催化三联体自动检测与保护 (丝氨酸/半胱氨酸蛋白酶)
                is_catalytic = False
                if key in ca_coords:
                    c1 = ca_coords[key]
                    has_acid = False
                    has_nuc = False
                    for o_key, c2 in ca_coords.items():
                        if o_key != key and _dist(c1, c2) < 9.0:  # CA-CA 距离阈值 (通常催化三联体 CA 间距在 6-8A)
                            if 'ASP' in o_key or 'GLU' in o_key:
                                has_acid = True
                            if 'SER' in o_key or 'CYS' in o_key or 'THR' in o_key:
                                has_nuc = True
                    if has_acid and has_nuc:
                        is_catalytic = True
                
                if is_catalytic:
                    logger.info(f"[PropKa] 保护催化三联体候选 HIS: {key} (pKa={pka:.1f}), 维持原始质子化状态")
                else:
                    results['protonation_changes'].append({
                        'residue': key,
                        'type': 'deprotonate',
                        'reason': f'pKa ({pka:.1f}) < pH ({ph})'
                    })
        
        logger.info(f"PropKa 分析完成: {len(results['residues'])} 残基, "
                   f"{len(results['protonation_changes'])} 需调整质子化")
        return results
        
    except ImportError:
        logger.warning("PropKa 未安装，请运行: pip install propka")
        return {'error': 'PropKa not installed', 'residues': {}, 'protonation_changes': []}
    except Exception as e:
        logger.error(f"PropKa 分析失败: {e}")
        return {'error': str(e), 'residues': {}, 'protonation_changes': []}


# ==================== P2.2 结构水保留 ====================

def identify_binding_site_waters(
    pdb_path: str,
    ligand_center: Tuple[float, float, float],
    distance_threshold: float = 3.5,
    max_waters: int = 10
) -> List[Dict[str, Any]]:
    """
    P2.2: 识别结合位点的结构水分子
    
    在晶体结构中，某些水分子介导蛋白-配体相互作用，应保留。
    
    Args:
        pdb_path: PDB 文件路径
        ligand_center: 配体/口袋中心坐标 (x, y, z)
        distance_threshold: 保留距离阈值 (Å)
        max_waters: 最大保留水分子数
        
    Returns:
        应保留的水分子列表
    """
    import math
    
    waters_to_keep = []
    
    try:
        with open(pdb_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            if line.startswith('HETATM') and line[17:20].strip() in ['HOH', 'WAT']:
                try:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    
                    # 计算到配体中心的距离
                    dist = math.sqrt(
                        (x - ligand_center[0])**2 +
                        (y - ligand_center[1])**2 +
                        (z - ligand_center[2])**2
                    )
                    
                    if dist <= distance_threshold:
                        # 获取 B-factor
                        try:
                            b_factor = float(line[60:66].strip())
                        except:
                            b_factor = 30.0
                        
                        atom_name = line[12:16].strip()
                        res_num = int(line[22:26].strip())
                        chain_id = line[21].strip()
                        
                        waters_to_keep.append({
                            'chain': chain_id,
                            'res_num': res_num,
                            'atom_name': atom_name,
                            'coords': (x, y, z),
                            'distance': round(dist, 2),
                            'b_factor': b_factor,
                            'line': line.rstrip()
                        })
                except (ValueError, IndexError):
                    continue
        
        # 按距离排序，保留最近的 max_waters 个
        waters_to_keep.sort(key=lambda w: w['distance'])
        waters_to_keep = waters_to_keep[:max_waters]
        
        logger.info(f"识别到 {len(waters_to_keep)} 个结合位点水分子 (阈值: {distance_threshold} Å)")
        return waters_to_keep
        
    except Exception as e:
        logger.error(f"结构水识别失败: {e}")
        return []


def filter_pdb_waters(
    pdb_content: str,
    keep_waters: List[Dict[str, Any]],
    mode: str = 'remove_all'
) -> str:
    """
    根据策略过滤 PDB 中的水分子
    
    Args:
        pdb_content: PDB 文件内容
        keep_waters: 要保留的水分子列表 (来自 identify_binding_site_waters)
        mode: 处理模式
            - 'remove_all': 删除所有水分子 (默认)
            - 'keep_binding_site': 保留结合位点水
            - 'keep_all': 保留所有水
            
    Returns:
        处理后的 PDB 内容
    """
    if mode == 'keep_all':
        return pdb_content
    
    lines = pdb_content.split('\n')
    output_lines = []
    
    # 构建要保留的水分子的 key
    keep_keys = set()
    for w in keep_waters:
        keep_keys.add((w['chain'], w['res_num']))
    
    for line in lines:
        if line.startswith('HETATM') and line[17:20].strip() in ['HOH', 'WAT']:
            if mode == 'remove_all':
                continue  # 跳过所有水
            elif mode == 'keep_binding_site':
                # 只保留结合位点水
                try:
                    chain_id = line[21].strip()
                    res_num = int(line[22:26].strip())
                    if (chain_id, res_num) in keep_keys:
                        output_lines.append(line)
                except:
                    continue
        else:
            output_lines.append(line)
    
    return '\n'.join(output_lines)


# ==================== P2.3 互变异构体枚举配置 ====================

class TautomerEnumeratorConfig:
    """互变异构体枚举配置"""
    
    def __init__(
        self,
        enabled: bool = True,
        max_tautomers: int = 10,
        include_stereoisomers: bool = True,
        max_stereoisomers: int = 8,
        canonicalize: bool = True
    ):
        self.enabled = enabled
        self.max_tautomers = max_tautomers
        self.include_stereoisomers = include_stereoisomers
        self.max_stereoisomers = max_stereoisomers
        self.canonicalize = canonicalize
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'enabled': self.enabled,
            'max_tautomers': self.max_tautomers,
            'include_stereoisomers': self.include_stereoisomers,
            'max_stereoisomers': self.max_stereoisomers,
            'canonicalize': self.canonicalize
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TautomerEnumeratorConfig':
        return cls(
            enabled=d.get('enabled', True),
            max_tautomers=d.get('max_tautomers', 10),
            include_stereoisomers=d.get('include_stereoisomers', True),
            max_stereoisomers=d.get('max_stereoisomers', 8),
            canonicalize=d.get('canonicalize', True)
        )


def enumerate_tautomers_enhanced(mol, config: Optional[TautomerEnumeratorConfig] = None):
    """
    P2.3: 增强的互变异构体枚举
    
    相比原有 enumerate_states，提供更多控制选项。
    
    Args:
        mol: RDKit 分子对象
        config: 枚举配置
        
    Returns:
        互变异构体列表
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError:
        logger.error("RDKit 未安装")
        return [mol] if mol else []
    
    if mol is None:
        return []
    
    if config is None:
        config = TautomerEnumeratorConfig()
    
    if not config.enabled:
        return [mol]
    
    tautomers = []
    seen_smiles = set()
    
    try:
        # 配置枚举器
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetMaxTautomers(config.max_tautomers)
        
        # 标准化 - 获取规范互变异构体
        if config.canonicalize:
            try:
                canonical = enumerator.Canonicalize(mol)
                smiles = Chem.MolToSmiles(canonical, isomericSmiles=True)
                if smiles not in seen_smiles:
                    tautomers.append(canonical)
                    seen_smiles.add(smiles)
            except:
                pass
        
        # 枚举所有互变异构体
        try:
            all_tautomers = list(enumerator.Enumerate(mol))
            for t in all_tautomers[:config.max_tautomers]:
                try:
                    smiles = Chem.MolToSmiles(t, isomericSmiles=True)
                    if smiles not in seen_smiles:
                        tautomers.append(t)
                        seen_smiles.add(smiles)
                except:
                    continue
        except:
            pass
        
        # 如果没有生成任何互变异构体，返回原分子
        if not tautomers:
            tautomers = [mol]
        
        logger.info(f"互变异构体枚举: 生成 {len(tautomers)} 个变体")
        return tautomers
        
    except Exception as e:
        logger.warning(f"互变异构体枚举失败: {e}")
        return [mol]


# ==================== 配置数据类 ====================

class LigandPrepConfig:
    """配体准备配置"""
    
    def __init__(
        self,
        enumerate_tautomers: bool = False,
        max_tautomers: int = 10,
        enumerate_stereoisomers: bool = False,
        max_stereoisomers: int = 8,
        add_hydrogens: bool = True,
        optimize_3d: bool = True
    ):
        self.enumerate_tautomers = enumerate_tautomers
        self.max_tautomers = max_tautomers
        self.enumerate_stereoisomers = enumerate_stereoisomers
        self.max_stereoisomers = max_stereoisomers
        self.add_hydrogens = add_hydrogens
        self.optimize_3d = optimize_3d


class ReceptorPrepConfig:
    """受体准备配置"""
    
    def __init__(
        self,
        use_propka: bool = False,
        target_ph: float = 7.4,
        water_handling: str = 'remove_all',  # 'remove_all', 'keep_binding_site', 'keep_all'
        water_distance_threshold: float = 3.5,
        max_waters: int = 10,
        fix_missing_atoms: bool = True,
        fix_missing_residues: bool = False
    ):
        self.use_propka = use_propka
        self.target_ph = target_ph
        self.water_handling = water_handling
        self.water_distance_threshold = water_distance_threshold
        self.max_waters = max_waters
        self.fix_missing_atoms = fix_missing_atoms
        self.fix_missing_residues = fix_missing_residues
