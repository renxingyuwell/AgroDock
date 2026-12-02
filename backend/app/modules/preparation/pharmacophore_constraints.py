# -*- coding: utf-8 -*-
"""
药效团空间约束提取模块

从参考配体（晶体配体）中提取关键药效团特征点，
转化为对接采样过程中可施加的软性空间约束。

设计原则：
- 只提取 critical 级特征（HBD/HBA/AR/PI/NI）作为强约束
- 约束以"软性惩罚"形式施加（违反→ CNN 降权），不硬性过滤
- 参考配体来源于晶体结构，约束点坐标代表已知正确结合位置
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("agrodock.preparation.pharmacophore_constraints")

RDKIT_AVAILABLE = False
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import numpy as np
    RDKIT_AVAILABLE = True
except ImportError:
    pass


# ── SMARTS 定义 ───────────────────────────────────────────────────────────────
_HBD_SMARTS = "[#7,#8;H1,H2,H3]"  # N-H / O-H 氢键供体
_HBA_STRONG_SMARTS = [
    "[#7;H0;v3,v4&+1]",            # 叔胺、带正电 N
    "[#8;H0;-0;!$(OC=O);!$(O~N~O)]",  # 醚/醇氧（非羧酸酯/硝基）
    "[F;H0;!$(FC=O)]",              # 有机氟（非酰基氟）
]
_AR_SMARTS = "a1aaaaa1"            # 6元芳香环（简单匹配）
_PI_SMARTS = "[*;+]"               # 正电荷中心
_NI_SMARTS = "[*;-]"               # 负电荷中心


def extract_reference_pharmacophore_constraints(
    ref_sdf_content: str,
    max_constraints: int = 6,
) -> List[Dict[str, Any]]:
    """
    从参考配体 MolBlock 中提取关键药效团约束点。

    Args:
        ref_sdf_content: 参考配体 MolBlock 字符串（来自 split_receptor_ligand）
        max_constraints: 最多返回的约束点数量，避免过度约束

    Returns:
        List of constraint dicts:
        [
            {
                "x": float, "y": float, "z": float,
                "radius": float,          # 容差半径（Å）
                "weight": float,          # 惩罚权重 [0.03-0.10]
                "type": str,              # HBD / HBA / AR / PI / NI
                "importance": str,        # critical / important
                "description": str,
            },
            ...
        ]
    """
    if not RDKIT_AVAILABLE:
        logger.warning("[PharmaConstraints] RDKit 不可用，跳过约束提取")
        return []

    if not ref_sdf_content:
        return []

    try:
        mol = Chem.MolFromMolBlock(ref_sdf_content, removeHs=False, sanitize=True)
        if mol is None:
            # 尝试不做 sanitize
            mol = Chem.MolFromMolBlock(ref_sdf_content, removeHs=False, sanitize=False)
            if mol:
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    pass
        if mol is None or mol.GetNumConformers() == 0:
            logger.warning("[PharmaConstraints] 参考配体解析失败")
            return []

        conf = mol.GetConformer()
        constraints: List[Dict[str, Any]] = []

        # ── 1. HBD：N-H / O-H ────────────────────────────────────────────────
        hbd_pat = Chem.MolFromSmarts(_HBD_SMARTS)
        if hbd_pat:
            for match in mol.GetSubstructMatches(hbd_pat):
                idx = match[0]
                pos = conf.GetAtomPosition(idx)
                atom = mol.GetAtomWithIdx(idx)
                constraints.append({
                    "x": round(pos.x, 3), "y": round(pos.y, 3), "z": round(pos.z, 3),
                    "radius": 1.5,
                    "weight": 0.08,   # HBD 是强约束
                    "type": "HBD",
                    "importance": "critical",
                    "description": f"{atom.GetSymbol()}{idx+1}-H 氢键供体",
                })

        # ── 2. HBA：强氢键受体 ───────────────────────────────────────────────
        for smarts in _HBA_STRONG_SMARTS:
            pat = Chem.MolFromSmarts(smarts)
            if pat is None:
                continue
            for match in mol.GetSubstructMatches(pat):
                idx = match[0]
                # 避免重复（HBD 原子可兼 HBA）
                if any(c["type"] == "HBD" and c.get("_atom_idx") == idx for c in constraints):
                    continue
                pos = conf.GetAtomPosition(idx)
                atom = mol.GetAtomWithIdx(idx)
                constraints.append({
                    "x": round(pos.x, 3), "y": round(pos.y, 3), "z": round(pos.z, 3),
                    "radius": 1.5,
                    "weight": 0.07,
                    "type": "HBA",
                    "importance": "critical",
                    "_atom_idx": idx,
                    "description": f"{atom.GetSymbol()}{idx+1} 氢键受体",
                })

        # ── 3. AR：芳香环中心 ─────────────────────────────────────────────────
        ring_info = mol.GetRingInfo()
        for ring in ring_info.AtomRings():
            if len(ring) not in (5, 6):
                continue
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                coords = [conf.GetAtomPosition(i) for i in ring]
                cx = sum(p.x for p in coords) / len(coords)
                cy = sum(p.y for p in coords) / len(coords)
                cz = sum(p.z for p in coords) / len(coords)
                constraints.append({
                    "x": round(cx, 3), "y": round(cy, 3), "z": round(cz, 3),
                    "radius": 1.8,
                    "weight": 0.06,
                    "type": "AR",
                    "importance": "important",
                    "description": f"芳香环中心 ({len(ring)}元)",
                })

        # ── 4. PI / NI：电荷中心 ─────────────────────────────────────────────
        for atom in mol.GetAtoms():
            charge = atom.GetFormalCharge()
            if charge == 0:
                continue
            idx = atom.GetIdx()
            pos = conf.GetAtomPosition(idx)
            ftype = "PI" if charge > 0 else "NI"
            constraints.append({
                "x": round(pos.x, 3), "y": round(pos.y, 3), "z": round(pos.z, 3),
                "radius": 1.5,
                "weight": 0.10,   # 电荷匹配是最强约束
                "type": ftype,
                "importance": "critical",
                "description": f"{atom.GetSymbol()}{idx+1}{'⁺' if charge > 0 else '⁻'} 电荷中心",
            })

        # ── 去重：合并距离 < 1.5Å 的同类特征点 ─────────────────────────────
        constraints = _deduplicate_constraints(constraints)

        # ── 优先级排序并截断 ──────────────────────────────────────────────────
        _PRIORITY = {"PI": 0, "NI": 1, "HBD": 2, "HBA": 3, "AR": 4}
        constraints.sort(key=lambda c: _PRIORITY.get(c["type"], 9))
        constraints = constraints[:max_constraints]

        logger.info(
            f"[PharmaConstraints] 提取 {len(constraints)} 个约束点: "
            + ", ".join(f"{c['type']}({c['radius']}Å)" for c in constraints)
        )
        return constraints

    except Exception as e:
        logger.warning(f"[PharmaConstraints] 约束提取失败: {e}")
        return []


def _deduplicate_constraints(
    constraints: List[Dict[str, Any]],
    min_dist: float = 1.5,
) -> List[Dict[str, Any]]:
    """合并距离过近的同类特征点（取均值中心）"""
    if len(constraints) <= 1:
        return constraints

    kept: List[Dict[str, Any]] = []
    used = [False] * len(constraints)

    for i, ci in enumerate(constraints):
        if used[i]:
            continue
        group = [ci]
        for j, cj in enumerate(constraints):
            if i == j or used[j]:
                continue
            if ci["type"] != cj["type"]:
                continue
            dist = ((ci["x"] - cj["x"])**2 + (ci["y"] - cj["y"])**2 + (ci["z"] - cj["z"])**2) ** 0.5
            if dist < min_dist:
                group.append(cj)
                used[j] = True
        # 合并 group -> 质心
        merged = dict(ci)
        merged["x"] = round(sum(g["x"] for g in group) / len(group), 3)
        merged["y"] = round(sum(g["y"] for g in group) / len(group), 3)
        merged["z"] = round(sum(g["z"] for g in group) / len(group), 3)
        merged["weight"] = max(g["weight"] for g in group)
        kept.append(merged)
        used[i] = True

    return kept


def compute_pose_pharmacophore_penalty(
    sdf_content: str,
    constraints: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    计算单个 pose 对于所有约束点的违反情况和惩罚值。

    Args:
        sdf_content: pose 的 SDF 字符串
        constraints: 由 extract_reference_pharmacophore_constraints 返回的约束列表

    Returns:
        {
            "violations": int,         # 违反约束数
            "penalty": float,          # 总惩罚（CNN 分数扣减值）
            "details": List[str],      # 各违反点描述
        }
    """
    if not RDKIT_AVAILABLE or not sdf_content or not constraints:
        return {"violations": 0, "penalty": 0.0, "details": []}

    result = {"violations": 0, "penalty": 0.0, "details": []}

    try:
        mol = Chem.MolFromMolBlock(sdf_content, removeHs=True, sanitize=False)
        if mol is None or mol.GetNumConformers() == 0:
            return result

        conf = mol.GetConformer()
        atom_positions = [
            (conf.GetAtomPosition(i).x,
             conf.GetAtomPosition(i).y,
             conf.GetAtomPosition(i).z)
            for i in range(mol.GetNumAtoms())
        ]

        for constraint in constraints:
            cx, cy, cz = constraint["x"], constraint["y"], constraint["z"]
            radius = constraint["radius"]
            weight = constraint["weight"]

            # 最近原子到约束中心的距离
            min_dist = min(
                ((px - cx)**2 + (py - cy)**2 + (pz - cz)**2) ** 0.5
                for px, py, pz in atom_positions
            ) if atom_positions else 999.0

            if min_dist > radius:
                # 违反：距离超出容差半径
                excess = min_dist - radius
                # 软性惩罚：距离越远惩罚越重，但有上限
                penalty = min(weight, weight * (excess / radius))
                result["violations"] += 1
                result["penalty"] += penalty
                result["details"].append(
                    f"{constraint['type']} 约束违反: 距离={min_dist:.2f}Å > {radius:.1f}Å (惩罚={penalty:.3f})"
                )

        result["penalty"] = round(result["penalty"], 4)

    except Exception as e:
        logger.debug(f"[PharmaConstraints] 惩罚计算失败: {e}")

    return result


def extract_pharmacophore_from_plip(
    receptor_pdb_path: str,
    ref_sdf_content: str,
    max_constraints: int = 6,
) -> List[Dict[str, Any]]:
    """
    基于 PLIP 从受体-参考配体复合物中提取真实相互作用中心作为药效团约束。

    与 extract_reference_pharmacophore_constraints 不同，本函数：
    - 不依赖 SMARTS 模式匹配（绕过 PDB 格式键级缺失问题）
    - 直接从晶体结合模式中提取"已知发生的"相互作用坐标
    - 每个约束点都来自真实蛋白-配体接触，物理上更可靠

    Args:
        receptor_pdb_path: 受体 PDB 文件路径
        ref_sdf_content:   参考配体 MolBlock 字符串（来自 split_receptor_ligand）
        max_constraints:   最多返回的约束点数量

    Returns:
        List of constraint dicts（与 extract_reference_pharmacophore_constraints 格式一致）
    """
    constraints: List[Dict[str, Any]] = []
    try:
        from app.modules.analysis.plip_analyzer import PLIPAnalyzer
        result = PLIPAnalyzer.analyze_complex(receptor_pdb_path, ref_sdf_content)
        if not result:
            logger.warning("[PharmaConstraints/PLIP] analyze_complex 返回空结果")
            return []

        interactions = result.get("interactions", {})

        # 使用独立进程 PLIP CLI XML 解析提取配体特征点三维坐标（避免进程内导入 GPL 包）
        from rdkit import Chem
        import os as _os
        import shutil
        import subprocess
        import sys
        import tempfile
        import xml.etree.ElementTree as ET

        mol = Chem.MolFromMolBlock(ref_sdf_content, removeHs=True, sanitize=False)
        if mol is None:
            logger.warning("[PharmaConstraints/PLIP] ref_sdf 解析失败")
            return []
        lig_pdb_block = Chem.MolToPDBBlock(mol).replace("UNL", "LIG")

        from app.core.runtime_paths import get_agrodock_home

        py_bin = Path(sys.executable).resolve().parent
        plip_bin = next(
            (
                c
                for c in (
                    _os.environ.get("AGRODOCK_PLIP_BIN"),
                                str(py_bin / "plip"),
                    str(get_agrodock_home() / "bin" / "plip"),
                    str(Path.home() / ".agrodock/bin/plip"),
                    shutil.which("plip"),
                )
                if c and Path(c).is_file() and _os.access(c, _os.X_OK)
            ),
            None,
        )
        if not plip_bin:
            logger.warning("[PharmaConstraints/PLIP] 未检测到 plip CLI 可执行程序")
            return []

        with open(receptor_pdb_path, "r", encoding="utf-8", errors="ignore") as f:
            rec_lines = f.read()

        used_chains = {
            ln[21]
            for ln in rec_lines.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) > 21
        }
        lig_chain = next((c for c in "ZYXWVUTSRQPONMLKJIHGFEDCBA" if c not in used_chains), "Z")
        lig_lines = []
        for ln in lig_pdb_block.splitlines():
            if ln.startswith(("HETATM", "ATOM")):
                lig_lines.append(ln[:17] + "LIG" + ln[20:21] + lig_chain + "   1 " + ln[27:])
            elif not ln.startswith(("CONECT", "END")):
                lig_lines.append(ln)

        with tempfile.TemporaryDirectory(prefix="agrodock_pharma_plip_") as td:
            cpx_path = Path(td) / "complex.pdb"
            cpx_path.write_text(rec_lines + "\n" + "\n".join(lig_lines) + "\nEND\n", encoding="utf-8")
            proc = subprocess.run(
                [plip_bin, "-f", str(cpx_path), "-x", "-O", "--nofixfile", "-q"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not (proc.stdout or "").strip():
                logger.warning("[PharmaConstraints/PLIP] PLIP CLI 执行失败")
                return []
            root = ET.fromstring(proc.stdout)

        target_bs = None
        for bs in root.findall("bindingsite"):
            ident = bs.find("identifiers")
            if ident is not None and (ident.findtext("hetid") or "").strip().upper() == "LIG" and (ident.findtext("chain") or "").strip() == lig_chain:
                target_bs = bs
                break
        if target_bs is None:
            sites = root.findall("bindingsite")
            target_bs = sites[0] if sites else None
        if target_bs is None or target_bs.find("interactions") is None:
            logger.warning("[PharmaConstraints/PLIP] 未找到任何相互作用位点")
            return []

        inter = target_bs.find("interactions")
        type_map = {
            'HBD': {'weight': 0.08, 'radius': 2.0, 'importance': 'critical'},
            'HBA': {'weight': 0.07, 'radius': 2.0, 'importance': 'critical'},
            'AR':  {'weight': 0.06, 'radius': 2.5, 'importance': 'important'},
            'PI':  {'weight': 0.10, 'radius': 2.5, 'importance': 'critical'},
            'NI':  {'weight': 0.10, 'radius': 2.5, 'importance': 'critical'},
        }

        def _coo(node, tag="ligcoo"):
            el = node.find(tag)
            if el is None:
                return None
            try:
                return (float(el.findtext("x") or 0.0), float(el.findtext("y") or 0.0), float(el.findtext("z") or 0.0))
            except ValueError:
                return None

        raw_points: List[Dict] = []

        for hb in inter.findall("./hydrogen_bonds/hydrogen_bond"):
            pt = _coo(hb, "ligcoo")
            if pt:
                protisdon = (hb.findtext("protisdon") or "").strip().lower() == "true"
                raw_points.append({'type': 'HBA' if protisdon else 'HBD', 'x': pt[0], 'y': pt[1], 'z': pt[2]})

        for ps in inter.findall("./pi_stacks/pi_stack"):
            pt = _coo(ps, "ligcoo")
            if pt:
                raw_points.append({'type': 'AR', 'x': pt[0], 'y': pt[1], 'z': pt[2]})

        for pc in inter.findall("./pi_cation_interactions/pi_cation_interaction"):
            pt = _coo(pc, "ligcoo")
            if pt:
                protcharged = (pc.findtext("protcharged") or "").strip().lower() == "true"
                raw_points.append({'type': 'AR' if protcharged else 'PI', 'x': pt[0], 'y': pt[1], 'z': pt[2]})

        for sb in inter.findall("./salt_bridges/salt_bridge"):
            pt = _coo(sb, "ligcoo")
            if pt:
                protispos = (sb.findtext("protispos") or "").strip().lower() == "true"
                raw_points.append({'type': 'NI' if protispos else 'PI', 'x': pt[0], 'y': pt[1], 'z': pt[2]})

        if not raw_points:
            logger.warning("[PharmaConstraints/PLIP] 未提取到任何约束点（无相互作用被识别）")
            return []

        # 去重（合并 2Å 以内的同类约束）
        dedup: List[Dict] = []
        for pt in raw_points:
            merged = False
            for ex in dedup:
                if ex['type'] == pt['type']:
                    dist = ((ex['x'] - pt['x'])**2 + (ex['y'] - pt['y'])**2 + (ex['z'] - pt['z'])**2) ** 0.5
                    if dist < 2.0:
                        ex['x'] = (ex['x'] + pt['x']) / 2
                        ex['y'] = (ex['y'] + pt['y']) / 2
                        ex['z'] = (ex['z'] + pt['z']) / 2
                        merged = True
                        break
            if not merged:
                dedup.append(dict(pt))

        # 优先级排序：PI > NI > HBD > HBA > AR
        _priority = {'PI': 0, 'NI': 1, 'HBD': 2, 'HBA': 3, 'AR': 4}
        dedup.sort(key=lambda p: _priority.get(p['type'], 5))

        for pt in dedup[:max_constraints]:
            tp = pt['type']
            tm = type_map.get(tp, {'weight': 0.05, 'radius': 2.0, 'importance': 'important'})
            constraints.append({
                'x': round(pt['x'], 3),
                'y': round(pt['y'], 3),
                'z': round(pt['z'], 3),
                'radius': tm['radius'],
                'weight': tm['weight'],
                'type': tp,
                'importance': tm['importance'],
                'source': 'plip',
            })

        logger.info(
            "[PharmaConstraints/PLIP] 成功提取 %d 个约束点（原始 %d 个，去重后 %d 个）",
            len(constraints), len(raw_points), len(dedup)
        )

    except Exception as e:
        logger.warning("[PharmaConstraints/PLIP] 提取失败（不影响对接）: %s", e)

    return constraints
