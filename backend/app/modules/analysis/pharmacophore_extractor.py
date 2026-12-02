# -*- coding: utf-8 -*-
"""
药效团自动提取模块

从对接构象的相互作用模式中提取空间约束的药效团特征（含 HBD/HBA/HYD/AR/PI/NI/XBD），
并基于残基-特征映射关系提供分子优化与生物等排体改造建议。

药效团类型:
  - HBD: 氢键供体 (N-H, O-H)
  - HBA: 氢键受体 (合理的 N, O, F，排除共轭体系弱受体)
  - HYD: 疏水中心 (碳环 + 链状脂肪基团)
  - AR:  芳香中心 (芳香环几何中心)
  - PI:  正电荷中心 (形式正电荷)
  - NI:  负电荷中心 (形式负电荷)
  - XBD: 卤键供体 (有机 Cl, Br, I 的 σ-hole)

输出:
  每个特征点包含空间坐标 (x, y, z) + 半径容差 + 重要性权重
"""

import logging
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("agrodock.analysis.pharmacophore")

RDKIT_AVAILABLE = False
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    pass


# ─────────────────────────────────────────────
# SMARTS 定义 (符合 RDKit 标准)
# ─────────────────────────────────────────────

# [P0 修复] HBA：具有孤对电子、未被共轭完全消耗的 N/O/F
# 严格区分强 HBA (孤电子对未共轭) 和弱 HBA (如酰胺 N、酯 O 等)
_HBA_STRONG_SMARTS = [
    "[#7;H0;v3,v4&+1]",
    "[#8;H0;-0;!$(OC=O);!$(O~N~O)]",
    "[F;H0;!$(FC=O)]"
]
# 弱 HBA：标记但不升 critical
_HBA_WEAK_SMARTS = [
    "[n,o,s]",
    "[#8;$(OC=O)]"
]

# [P0 修复] HYD：链状脂肪碳 (≥2个连续 CH2/CH3) 和脂肪碳环
# 使用 chunksize 2: 要求碳原子不直接键连极性原子
_HYD_CHAIN_SMARTS  = "[CX4;H2,H3;!$([C]~[N,O,F,S,P,Cl,Br,I])]"

# [P1 新增] XBD：有机卤素 σ-hole 供体 (Cl, Br, I)
# 芳香/不饱和 C 上的卤素 σ-hole 效应更强
_XBD_SMARTS        = "[Cl,Br,I;$([*]~[c,C])]"


def _compile_smarts(smarts_input):
    """编译多个 SMARTS 返回模式列表（现已支持直接接收 List[str]）"""
    if not RDKIT_AVAILABLE:
        return []
    patterns = []
    
    # 兼容老版本传字符串的用法
    if isinstance(smarts_input, str):
        smarts_input = [s.strip() for s in smarts_input.split(",") if s.strip()]
        
    for s in smarts_input:
        s = s.strip()
        if s:
            p = Chem.MolFromSmarts(s)
            if p:
                patterns.append(p)
    return patterns


_HBA_STRONG_PATTERNS = None
_HBA_WEAK_PATTERNS   = None
_HYD_CHAIN_PATTERN   = None
_XBD_PATTERN         = None


def _ensure_patterns():
    """延迟初始化 SMARTS 编译（避免在导入时崩溃）"""
    global _HBA_STRONG_PATTERNS, _HBA_WEAK_PATTERNS, _HYD_CHAIN_PATTERN, _XBD_PATTERN
    if _HBA_STRONG_PATTERNS is None and RDKIT_AVAILABLE:
        _HBA_STRONG_PATTERNS = _compile_smarts(_HBA_STRONG_SMARTS)
        _HBA_WEAK_PATTERNS   = _compile_smarts(_HBA_WEAK_SMARTS)
        _HYD_CHAIN_PATTERN   = Chem.MolFromSmarts(_HYD_CHAIN_SMARTS)
        _XBD_PATTERN         = Chem.MolFromSmarts(_XBD_SMARTS)


def _match_atoms(mol, patterns) -> List[int]:
    """返回所有匹配任一 SMARTS 的原子索引集合"""
    matched = set()
    for pat in patterns:
        if pat:
            for match in mol.GetSubstructMatches(pat):
                matched.update(match)
    return list(matched)


def extract_pharmacophore(
    ligand_sdf_content: str,
    interactions: Optional[Dict[str, Any]] = None,
    receptor_pdb_content: Optional[str] = None,  # 可选口袋上下文
) -> Dict[str, Any]:
    """
    从对接构象提取药效团特征 (v2.0)

    Args:
        ligand_sdf_content: 配体 SDF 内容 (对接后构象)
        interactions: 相互作用分析结果 (来自 interaction_analyzer)
                      格式: {"binding_residues": {
                               "hydrogen_bond": ["HIS124", ...],
                               "pi_stacking": ["PHE50", ...],
                               "salt_bridge": ["ASP101", ...],
                               "halogen_bond": ["SER72", ...],
                               "hydrophobic": ["LEU95", ...]
                             }}
        receptor_pdb_content: 受体 PDB (预留，用于未来口袋空间分析)

    Returns:
        {
            "available": bool,
            "features": [
                {
                    "type": str,         # HBD / HBA / HYD / AR / PI / NI / XBD
                    "label": str,        # 中文标签
                    "x": float, "y": float, "z": float,
                    "radius": float,     # 容差半径 (Å)
                    "importance": str,   # critical / important / supplementary
                    "atom_indices": [int],
                    "description": str,
                },
                ...
            ],
            "n_features": int,
            "n_critical": int,
            "summary": str,
            "modification_guidance": [...],
        }
    """
    result: Dict[str, Any] = {
        "available": False,
        "features": [],
        "n_features": 0,
        "n_critical": 0,
        "summary": "",
        "modification_guidance": [],
    }

    if not RDKIT_AVAILABLE:
        result["message"] = "RDKit 不可用"
        return result

    _ensure_patterns()

    try:
        mol = Chem.MolFromMolBlock(ligand_sdf_content, removeHs=False)
        if mol is None or mol.GetNumConformers() == 0:
            result["message"] = "无法解析配体 SDF"
            return result

        conf = mol.GetConformer()
        features: List[Dict[str, Any]] = []

        # ─────────────────────────────────────────────
        # 1. HBD：氢键供体 (N-H, O-H)
        # ─────────────────────────────────────────────
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in ("N", "O") and atom.GetTotalNumHs() > 0:
                pos = conf.GetAtomPosition(atom.GetIdx())
                features.append(_make_feature(
                    ftype="HBD",
                    label="氢键供体",
                    pos=(pos.x, pos.y, pos.z),
                    radius=1.5,
                    importance="important",
                    atom_indices=[atom.GetIdx()],
                    description=f"{atom.GetSymbol()}{atom.GetIdx()+1}-H 氢键供体",
                ))

        # ─────────────────────────────────────────────
        # 2. HBA：氢键受体 [P0 修复：使用 SMARTS 精确识别]
        # ─────────────────────────────────────────────
        hba_strong_idxs = set(_match_atoms(mol, _HBA_STRONG_PATTERNS))
        hba_weak_idxs   = set(_match_atoms(mol, _HBA_WEAK_PATTERNS))
        hbd_idxs        = {f["atom_indices"][0] for f in features if f["type"] == "HBD"}

        for idx in hba_strong_idxs:
            atom = mol.GetAtomWithIdx(idx)
            pos  = conf.GetAtomPosition(idx)
            is_hbd = idx in hbd_idxs
            features.append(_make_feature(
                ftype="HBA",
                label="氢键受体",
                pos=(pos.x, pos.y, pos.z),
                radius=1.5,
                importance="important" if not is_hbd else "supplementary",
                atom_indices=[idx],
                description=f"{atom.GetSymbol()}{idx+1} 氢键受体（强）"
                            + ("（兼供体）" if is_hbd else ""),
            ))
        for idx in hba_weak_idxs - hba_strong_idxs:
            atom = mol.GetAtomWithIdx(idx)
            pos  = conf.GetAtomPosition(idx)
            features.append(_make_feature(
                ftype="HBA",
                label="氢键受体（弱）",
                pos=(pos.x, pos.y, pos.z),
                radius=1.2,
                importance="supplementary",
                atom_indices=[idx],
                description=f"{atom.GetSymbol()}{idx+1} 弱 HBA（共轭体系）",
            ))

        # ─────────────────────────────────────────────
        # 3. HYD：疏水中心 [P0 修复：加入链状疏水基团]
        # ─────────────────────────────────────────────
        ring_info = mol.GetRingInfo()

        # 3a. 非芳香碳环（脂环）
        for ring in ring_info.AtomRings():
            is_aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
            all_carbon   = all(mol.GetAtomWithIdx(i).GetSymbol() == "C" for i in ring)
            if not is_aromatic and all_carbon:
                coords = np.array([list(conf.GetAtomPosition(i)) for i in ring])
                center = np.mean(coords, axis=0)
                features.append(_make_feature(
                    ftype="HYD",
                    label="疏水中心",
                    pos=(center[0], center[1], center[2]),
                    radius=2.0,
                    importance="supplementary",
                    atom_indices=list(ring),
                    description=f"脂环疏水中心 ({len(ring)} 元环)",
                ))

        # 3b. 链状脂肪疏水基团 (≥2个连续符合 SMARTS 的碳) [P0 新增]
        if _HYD_CHAIN_PATTERN:
            hyd_chain_matches = mol.GetSubstructMatches(_HYD_CHAIN_PATTERN)
            if len(hyd_chain_matches) >= 2:
                # 聚类：将相邻原子归为一个中心点
                hyd_idxs = [m[0] for m in hyd_chain_matches]
                # 排除已在碳环中的原子
                ring_atoms = {a for ring in ring_info.AtomRings() for a in ring}
                hyd_chain_idxs = [i for i in hyd_idxs if i not in ring_atoms]
                if hyd_chain_idxs:
                    coords = np.array([list(conf.GetAtomPosition(i)) for i in hyd_chain_idxs])
                    center = np.mean(coords, axis=0)
                    features.append(_make_feature(
                        ftype="HYD",
                        label="疏水链段",
                        pos=(center[0], center[1], center[2]),
                        radius=1.8,
                        importance="supplementary",
                        atom_indices=hyd_chain_idxs[:8],  # 截取代表原子
                        description=f"链状疏水区域 ({len(hyd_chain_idxs)} 个脂肪碳)",
                    ))

        # ─────────────────────────────────────────────
        # 4. AR：芳香中心
        # ─────────────────────────────────────────────
        for ring in ring_info.AtomRings():
            is_aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
            if is_aromatic:
                coords = np.array([list(conf.GetAtomPosition(i)) for i in ring])
                center = np.mean(coords, axis=0)
                features.append(_make_feature(
                    ftype="AR",
                    label="芳香中心",
                    pos=(center[0], center[1], center[2]),
                    radius=1.5,
                    importance="important",
                    atom_indices=list(ring),
                    description=f"芳香环 ({len(ring)} 元)",
                ))

        # ─────────────────────────────────────────────
        # 5. PI / NI：电荷中心
        # ─────────────────────────────────────────────
        for atom in mol.GetAtoms():
            charge = atom.GetFormalCharge()
            if charge > 0:
                pos = conf.GetAtomPosition(atom.GetIdx())
                features.append(_make_feature(
                    ftype="PI",
                    label="正电荷中心",
                    pos=(pos.x, pos.y, pos.z),
                    radius=1.5,
                    importance="critical",
                    atom_indices=[atom.GetIdx()],
                    description=f"{atom.GetSymbol()}{atom.GetIdx()+1}⁺ 正电荷",
                ))
            elif charge < 0:
                pos = conf.GetAtomPosition(atom.GetIdx())
                features.append(_make_feature(
                    ftype="NI",
                    label="负电荷中心",
                    pos=(pos.x, pos.y, pos.z),
                    radius=1.5,
                    importance="critical",
                    atom_indices=[atom.GetIdx()],
                    description=f"{atom.GetSymbol()}{atom.GetIdx()+1}⁻ 负电荷",
                ))

        # ─────────────────────────────────────────────
        # 6. XBD：卤键供体 [P1 新增]
        # ─────────────────────────────────────────────
        if _XBD_PATTERN:
            xbd_matches = mol.GetSubstructMatches(_XBD_PATTERN)
            for match in xbd_matches:
                idx  = match[0]
                atom = mol.GetAtomWithIdx(idx)
                pos  = conf.GetAtomPosition(idx)
                sym  = atom.GetSymbol()
                # 卤键势 σ-hole 半径按卤素大小调整
                radius_map = {"Cl": 1.8, "Br": 2.0, "I": 2.2}
                features.append(_make_feature(
                    ftype="XBD",
                    label="卤键供体",
                    pos=(pos.x, pos.y, pos.z),
                    radius=radius_map.get(sym, 2.0),
                    importance="important",
                    atom_indices=[idx],
                    description=f"{sym}{idx+1} σ-hole 卤键供体",
                ))

        # ─────────────────────────────────────────────
        # 7. 升级重要性：[P0 修复] 精细化残基配对
        # ─────────────────────────────────────────────
        if interactions:
            _upgrade_importance_precise(features, interactions, mol, conf)

        # ─────────────────────────────────────────────
        # 8. 改造指导 [P2 增强]
        # ─────────────────────────────────────────────
        guidance = _generate_modification_guidance_v2(features, mol)

        # ─────────────────────────────────────────────
        # 9. 摘要统计
        # ─────────────────────────────────────────────
        type_counts: Dict[str, int] = {}
        n_critical = 0
        for f in features:
            type_counts[f["label"]] = type_counts.get(f["label"], 0) + 1
            if f["importance"] == "critical":
                n_critical += 1

        summary_parts = [f"{count} 个{label}" for label, count in type_counts.items()]
        summary = (
            f"药效团模型包含 {'、'.join(summary_parts)}，其中 {n_critical} 个关键特征"
            if summary_parts else "未提取到药效团特征"
        )

        map_svg = _generate_2d_reference_map(mol)
        
        result.update({
            "available": True,
            "reference_map_svg": map_svg,
            "features": features,
            "n_features": len(features),
            "n_critical": n_critical,
            "summary": summary,
            "modification_guidance": guidance,
        })

        logger.info(f"[Pharmacophore v2] 提取 {len(features)} 个特征点（{n_critical} 个关键）: {summary}")

    except Exception as e:
        logger.warning(f"[Pharmacophore v2] 提取失败: {e}", exc_info=True)
        result["message"] = str(e)

    return result


# ═════════════════════════════════════════════════════════

def _generate_2d_reference_map(mol):
    """生成带原子标号的 2D 参照图 (SVG格式)"""
    try:
        from rdkit.Chem.Draw import rdMolDraw2D
        from rdkit.Chem import AllChem
        import rdkit.Chem as Chem
        
        # 复制一个分子用于2D绘图
        m2d = Chem.Mol(mol)
        m2d = Chem.RemoveHs(m2d)
        AllChem.Compute2DCoords(m2d)
        
        # 扩大画布尺寸，提升清晰度
        d2d = rdMolDraw2D.MolDraw2DSVG(600, 400)
        opts = d2d.drawOptions()
        opts.addAtomIndices = True
        opts.clearBackground = False
        # 加粗键线与字体参数，确保缩放时序号可见
        opts.bondLineWidth = 2
        
        # 尝试通过设置较大字体下限，并提升全局缩放比例
        try:
            opts.minFontSize = 16
            opts.annotationFontScale = 1.3
        except AttributeError:
            pass # 兼容不同版本的 RDKit
            
        d2d.DrawMolecule(m2d)
        d2d.FinishDrawing()
        return d2d.GetDrawingText()
    except Exception as e:
        logger.warning(f"[Pharmacophore] 生成 2D 参照图失败: {e}")
        return ""

# 辅助函数
# ═════════════════════════════════════════════════════════

def _make_feature(
    ftype: str,
    label: str,
    pos: Tuple[float, float, float],
    radius: float,
    importance: str,
    atom_indices: List[int],
    description: str,
) -> Dict[str, Any]:
    """构造标准化的药效团特征字典"""
    return {
        "type": ftype,
        "label": label,
        "x": round(pos[0], 2),
        "y": round(pos[1], 2),
        "z": round(pos[2], 2),
        "radius": radius,
        "importance": importance,
        "atom_indices": atom_indices,
        "description": description,
    }


def _upgrade_importance_precise(
    features: List[Dict],
    interactions: Dict[str, Any],
    mol,
    conf,
) -> None:
    """
    [P0 修复] 精细化重要性升级：逐特征点判断是否有残基交互证据。

    原版 v1 的问题：只要有任何 H-bond 就升级「所有」HBD/HBA 为 critical，
    这在口袋内同时有多个 HBD/HBA 时会导致大量假 critical。

    v2 改进：
    - 优先使用 interaction_details（per-atom 级别的交互信息）做精确配对
    - 回退：如果只有分类统计数据，才做粗粒度的分类级升级，
      但加上置信度标注 "inferred"
    """
    binding_residues = interactions.get("binding_residues", {})
    interaction_details = interactions.get("interaction_details", [])  # 详细交互列表

    # 构建原子 → 残基 映射
    atom_to_residues: Dict[int, List[str]] = {}
    for detail in interaction_details:
        # 期望字段: {"ligand_atom_idx": int, "type": str, "residue": str}
        try:
            atom_idx = int(detail.get("ligand_atom_idx", -1))
            residue  = detail.get("residue", "")
            itype    = detail.get("type", "")
            if atom_idx >= 0 and residue:
                atom_to_residues.setdefault(atom_idx, []).append(f"{residue}({itype})")
        except Exception:
            pass

    # 逐特征点精细升级
    for feat in features:
        matched_residues = []
        for idx in feat.get("atom_indices", []):
            matched_residues.extend(atom_to_residues.get(idx, []))

        if matched_residues:
            feat["importance"] = "critical"
            existing = feat["description"]
            residue_str = ", ".join(set(matched_residues[:3]))
            feat["description"] = existing + f" ✓ [{residue_str}]"
            feat["matched_residues"] = list(set(matched_residues))
            continue

        # 回退：粗粒度类型升级（带 inferred 标注）
        ftype = feat["type"]
        hbond_residues = binding_residues.get("hydrogen_bond", [])
        pi_residues    = binding_residues.get("pi_stacking", [])
        salt_residues  = binding_residues.get("salt_bridge", [])
        xbond_residues = binding_residues.get("halogen_bond", [])
        hydro_residues = binding_residues.get("hydrophobic", [])

        if ftype in ("HBD", "HBA") and hbond_residues and feat["importance"] != "critical":
            feat["importance"] = "important"  # 不直接 critical，仅升为 important
            feat["description"] += " [H键证据(推断)]"
        elif ftype == "AR" and pi_residues and feat["importance"] != "critical":
            feat["importance"] = "critical"
            feat["description"] += f" [π 堆积: {pi_residues[0]}]"
        elif ftype in ("PI", "NI") and salt_residues:
            feat["importance"] = "critical"
            feat["description"] += f" [盐桥: {salt_residues[0]}]"
        elif ftype == "XBD" and xbond_residues and feat["importance"] != "critical":
            feat["importance"] = "critical"
            feat["description"] += f" [卤键: {xbond_residues[0]}]"
        elif ftype == "HYD" and hydro_residues and feat["importance"] == "supplementary":
            feat["importance"] = "important"
            feat["description"] += " [疏水口袋证据]"


# ─────────────────────────────────────────────────────────
# 生物等排体数据库 (常用药效团替换策略)
# ─────────────────────────────────────────────────────────
_BIOISOSTERE_DB = {
    "HBD": [
        ("引入 -OH → -NH₂", "胺基可同时作为供体/受体，提升溶解度但可能降低膜通透性"),
        ("保留供体但改官能团", "考虑将 -OH 替换为磺酰胺 -SO₂NH₂，保持供体能力同时提升代谢稳定性"),
    ],
    "HBA": [
        ("酯 O → 酰胺 N", "-COO- 替换为 -CONH- 可增强 H 键受体能力并提升血浆稳定性"),
        ("-COOH → 四唑", "四唑的 pKa 与 -COOH 相近，但更稳定且生物利用度更高"),
        ("-COOH → 磺酰胺", "-SO₂NH₂ 作为弱酸性生物等排体，提升膜通透性"),
    ],
    "AR": [
        ("苯环 → 吡啶", "降低 LogP、提升水溶性；若口袋有金属离子可形成配位键"),
        ("苯环 → 嘧啶", "双氮引入可提供额外极性相互作用"),
        ("苯环 → 噻吩", "保留芳香性的同时引入 S 原子药效团"),
        ("苯环 → 环丙基", "可保留疏水填充，同时降低 MW 和 LogP"),
    ],
    "HYD": [
        ("替换链状碳 → 环化", "将柔性疏水链环化为环己基或 spiro 结构，减少熵损失"),
        ("引入 F 替代 H", "氟化可提升疏水性（σ效应）并增加代谢稳定性"),
    ],
    "XBD": [
        ("I/Br → Cl", "卤键强度: I > Br > Cl，替换可调节亲和力与毒性权衡"),
        ("保留 C-Cl 朝向 HBA 残基", "确保 C-Cl···O/N 角度接近 180° 以维持卤键"),
    ],
}


def _generate_modification_guidance_v2(
    features: List[Dict],
    mol,
) -> List[Dict[str, str]]:
    """
    生成定向改造建议与生物等排体替换方案
    """
    guidance = []

    critical_features  = [f for f in features if f["importance"] == "critical"]
    important_features = [f for f in features if f["importance"] == "important"]
    suppl_features     = [f for f in features if f["importance"] == "supplementary"]

    # 1. 保留关键药效团
    if critical_features:
        crit_desc = "; ".join(f["description"][:40] for f in critical_features[:4])
        guidance.append({
            "rule": "保留关键药效团",
            "description": f"以下 {len(critical_features)} 个特征是结合核心，改造时必须保留其空间位置和化学性质: {crit_desc}",
            "priority": "high",
            "category": "preservation",
        })

    # 2. 统计各类型药效团数量
    type_count = {}
    for f in features:
        type_count[f["type"]] = type_count.get(f["type"], 0) + 1

    hbd_n = type_count.get("HBD", 0)
    hba_n = type_count.get("HBA", 0)
    ar_n  = type_count.get("AR", 0)
    hyd_n = type_count.get("HYD", 0)
    xbd_n = type_count.get("XBD", 0)
    pi_n  = type_count.get("PI", 0)
    ni_n  = type_count.get("NI", 0)

    # 3. 氢键优化建议
    if hbd_n == 0 and hba_n > 0:
        guidance.append({
            "rule": "可考虑引入 HBD",
            "description": "当前无氢键供体，在 HBA 附近引入 -NH 或 -OH 基团，可能增强与口袋极性残基的相互作用",
            "priority": "medium",
            "category": "addition",
        })
    if hbd_n > 3:
        guidance.append({
            "rule": "减少过多 HBD",
            "description": f"当前 HBD 数量 ({hbd_n}) 较多，过多极性基团会降低细胞膜通透性（Lipinski Rule）。考虑将部分 -OH/-NH 替换为非质子极性基团",
            "priority": "medium",
            "category": "optimization",
        })

    # 4. 芳香性优化建议 + 生物等排体
    if ar_n == 0:
        guidance.append({
            "rule": "可考虑引入芳香环",
            "description": "当前无芳香中心。若结合口袋含 PHE/TYR/TRP 残基，引入苯环或杂芳环可形成 π-π 堆积，显著增强结合亲和力",
            "priority": "medium",
            "category": "addition",
        })
    elif ar_n > 0:
        bioisosteres = _BIOISOSTERE_DB.get("AR", [])
        if bioisosteres:
            guidance.append({
                "rule": "芳香环生物等排体改造",
                "description": "当前芳香中心可尝试以下等排体优化: " + "; ".join(b[0] for b in bioisosteres[:2]),
                "priority": "low",
                "category": "bioisostere",
            })

    # 5. 卤键利用建议
    if xbd_n > 0:
        guidance.append({
            "rule": "维持卤键角度",
            "description": f"发现 {xbd_n} 个卤键供体。请确保 C-X···O/N 角度接近 180°（允差 ±20°）以维持卤键的定向性。改造时不要遮挡 σ-hole 方向",
            "priority": "high",
            "category": "preservation",
        })

    # 6. HBA 生物等排体
    if hba_n > 0:
        guidance.append({
            "rule": "HBA 生物等排体替换",
            "description": "氢键受体优化策略: " + "; ".join(b[0] for b in _BIOISOSTERE_DB.get("HBA", [])[:2]),
            "priority": "low",
            "category": "bioisostere",
        })

    # 7. 辅助药效团优化
    if suppl_features:
        guidance.append({
            "rule": "辅助药效团调整",
            "description": f"{len(suppl_features)} 个辅助特征（不参与关键相互作用），可尝试结构替换以优化 ADMET 性质，调整时对结合亲和力影响相对较小",
            "priority": "low",
            "category": "optimization",
        })

    # 8. 整体评价
    total_critical = len(critical_features)
    total_pharm    = len(features)
    if total_pharm > 0:
        critical_ratio = total_critical / total_pharm
        if critical_ratio < 0.2 and total_pharm > 5:
            guidance.append({
                "rule": "结合效率偏低",
                "description": f"关键药效团比例 ({critical_ratio:.0%}) 偏低，配体可能存在冗余基团。考虑 fragment-based 修剪，删除贡献小的基团后重新对接验证",
                "priority": "medium",
                "category": "optimization",
            })

    return guidance
