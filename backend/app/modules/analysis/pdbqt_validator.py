# -*- coding: utf-8 -*-
"""
PDBQT 往返转换验证

在配体 PDBQT 生成后，做 round-trip 检验：
  SMILES → Mol → PDBQT → (反解) → SMILES'
  比较 SMILES 与 SMILES' 是否一致。

目的：
  - 检测 Meeko 转换中可能丢失的化学键信息
  - 捕获含硼/有机硅/高不饱和度分子的价态异常
  - 在转换失败时提前警告，避免无意义对接

输出：
  - match: bool — 往返是否一致
  - original_smiles: str
  - roundtrip_smiles: str
  - warnings: list[str]
"""

import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def validate_pdbqt_roundtrip(
    original_mol=None,
    original_smiles: Optional[str] = None,
    pdbqt_content: Optional[str] = None,
    pdbqt_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    验证 PDBQT 往返转换的化学一致性

    Args:
        original_mol: 原始 RDKit 分子对象
        original_smiles: 原始 SMILES（如果没有 mol）
        pdbqt_content: PDBQT 内容字符串
        pdbqt_path: PDBQT 文件路径

    Returns:
        {
            "valid": bool,
            "original_smiles": str,
            "roundtrip_smiles": str | None,
            "atom_count_match": bool,
            "original_atoms": int,
            "roundtrip_atoms": int,
            "warnings": list[str],
        }
    """
    result: Dict[str, Any] = {
        "valid": True,
        "original_smiles": "",
        "roundtrip_smiles": None,
        "atom_count_match": True,
        "original_atoms": 0,
        "roundtrip_atoms": 0,
        "warnings": [],
    }

    try:
        from rdkit import Chem

        # 1. 获取原始 canonical SMILES
        if original_mol is None and original_smiles:
            original_mol = Chem.MolFromSmiles(original_smiles)

        if original_mol is None:
            result["valid"] = False
            result["warnings"].append("无法解析原始分子")
            return result

        # 去氢后标准化 SMILES
        mol_noh = Chem.RemoveHs(original_mol)
        canon_smiles = Chem.MolToSmiles(mol_noh, isomericSmiles=True)
        result["original_smiles"] = canon_smiles
        result["original_atoms"] = mol_noh.GetNumAtoms()

        # 2. 读取 PDBQT 内容
        if pdbqt_content is None and pdbqt_path:
            try:
                with open(pdbqt_path, 'r', encoding='utf-8') as f:
                    pdbqt_content = f.read()
            except Exception as e:
                result["warnings"].append(f"无法读取 PDBQT 文件: {e}")
                return result

        if not pdbqt_content:
            result["warnings"].append("无 PDBQT 内容可用于验证")
            return result

        # 3. 从 PDBQT 提取重原子数
        pdbqt_heavy_atoms = 0
        for line in pdbqt_content.split('\n'):
            if line.startswith('ATOM') or line.startswith('HETATM'):
                # 提取元素
                element = ""
                if len(line) >= 78:
                    element = line[76:78].strip().upper()
                if not element:
                    atom_name = line[12:16].strip()
                    element = atom_name.lstrip('0123456789')[:1].upper()
                if element not in ('H', 'HD', 'HS', ''):
                    pdbqt_heavy_atoms += 1

        result["roundtrip_atoms"] = pdbqt_heavy_atoms

        # 4. 原子数比对
        atom_diff = abs(result["original_atoms"] - pdbqt_heavy_atoms)
        if atom_diff > 0:
            result["atom_count_match"] = False
            result["warnings"].append(
                f"重原子数不一致: 原始={result['original_atoms']}, "
                f"PDBQT={pdbqt_heavy_atoms} (差异={atom_diff})"
            )
            if atom_diff > 2:
                result["valid"] = False
                result["warnings"].append(
                    "⚠ 重原子差异 >2，PDBQT 转换可能丢失了重要原子"
                )

        # 5. 尝试用 Meeko 反解 PDBQT → RDKit Mol → SMILES
        try:
            from meeko import PDBQTMolecule, RDKitMolCreate
            pdbqt_mol = PDBQTMolecule(pdbqt_content, is_dlg=False, skip_typing=True)
            
            for pose in pdbqt_mol:
                try:
                    rd_mol_list = RDKitMolCreate.from_pdbqt_mol(pose)
                    if rd_mol_list and rd_mol_list[0] is not None:
                        rt_mol = rd_mol_list[0]
                        rt_mol_noh = Chem.RemoveHs(rt_mol)
                        rt_smiles = Chem.MolToSmiles(rt_mol_noh, isomericSmiles=True)
                        result["roundtrip_smiles"] = rt_smiles

                        if canon_smiles == rt_smiles:
                            logger.info("[PDBQTValidator] PDBQT 往返验证通过 ✓")
                        else:
                            result["valid"] = False
                            result["warnings"].append(
                                f"SMILES 不一致: 原始={canon_smiles}, 往返={rt_smiles}"
                            )
                            logger.warning(
                                f"[PDBQTValidator] PDBQT 往返不一致: {canon_smiles} ≠ {rt_smiles}"
                            )
                        break
                except Exception:
                    continue
        except ImportError:
            # Meeko 反解不可用，仅依赖原子数比对
            result["warnings"].append("Meeko 反解不可用，仅进行原子数验证")
        except Exception as e:
            result["warnings"].append(f"PDBQT 反解异常: {e}")

        # 6. 特殊元素检测（硼、硅等高风险原子）
        risky_elements = set()
        for atom in mol_noh.GetAtoms():
            symbol = atom.GetSymbol()
            if symbol in ('B', 'Si', 'Se', 'Te', 'P'):
                risky_elements.add(symbol)

        if risky_elements:
            result["warnings"].append(
                f"配体含特殊元素 {risky_elements}，Meeko/Vina 转换可能不完全支持"
            )

    except ImportError:
        result["warnings"].append("RDKit 不可用，跳过往返验证")
    except Exception as e:
        result["valid"] = True  # 验证失败不阻断管线
        result["warnings"].append(f"往返验证异常: {e}")

    return result
