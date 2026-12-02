# -*- coding: utf-8 -*-
"""
蛋白-配体二维互作图生成器 v2.0 (PLIP 精确原子级驱动)
Protein-Ligand 2D Interaction Diagram - Publication Quality

架构：
  阶段1 [run_plip_for_diagram]:
    - 构建受体+配体复合物 PDB
    - 调用 PLIP，提取每种互作的精确原子对（含3D坐标）和接触距离(Å)
  
  阶段2 [generate_interaction_diagram]:
    - RDKit Compute2DCoords 得到配体 2D 坐标
    - 建立「配体3D原子 orig_idx → 2D画布坐标」映射
    - 每条连线从**精确配体原子**出发 → 受体残基节点
    - 疏水接触渲染为外轮廓弧带，而非连线
    - 精确距离标注贴合每条互作线中点

满足可发表标准：
  - LigPlot+ 同等视觉规范
  - 矢量 SVG 无损输出
  - IEEE/Nature 等期刊配色方案
"""

import logging
import math
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("agrodock.analysis.interaction_diagram")

# ── RDKit ──────────────────────────────────────────────
RDKIT_AVAILABLE = False
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except ImportError:
    pass

# ── PLIP CLI 探测（进程外隔离，避免进程内 import GPL 包）────────────────────
from app.modules.analysis.plip_analyzer import _resolve_plip_bin
PLIP_AVAILABLE = _resolve_plip_bin() is not None


# ─────────────────────────────────────────────────────────────────
# 视觉设计系统 (IEEE / Nature 期刊规范配色)
# ─────────────────────────────────────────────────────────────────

CANVAS_W = 960
CANVAS_H = 720
# 配体绘制区域（画布中央偏左）
LIG_X = 220
LIG_Y = 150
LIG_W = 420
LIG_H = 380
# 残基节点外环半径（从配体中心到节点中心）
OUTER_RADIUS = 275

COLOR = {
    "h_bond":       "#2F5D8A",  # 钢青深蓝 — 氢键
    "hydrophobic":  "#C88A32",  # 暖琥珀 — 疏水
    "pi_stack":     "#6B4E8E",  # 学术紫 — π-π堆积
    "salt_bridge":  "#B23A3E",  # 砖红 — 盐桥
    "halogen":      "#2A7B76",  # 深青绿 — 卤键
    "water_bridge": "#4A77A8",  # 天蓝 — 水桥
    "pi_cation":    "#3B7A57",  # 鼠尾草绿 — 阳离子π
    "metal_complex": "#0D9488", # 青碧色 — 催化金属配位
    "node_fill":    "#FFFFFF",
    "node_stroke":  "#94A3B8",
    "canvas_bg":    "#FFFFFF",
    "grid":         "#F1F5F9",
    "lig_area":     "#FCFDFF",
    "lig_border":   "#E2E8F0",
    "text_dark":    "#1E293B",
    "text_muted":   "#64748B",
}

ITYPE_LABEL = {
    "h_bond":       "氢键 H-Bond",
    "hydrophobic":  "疏水接触 Hydrophobic",
    "pi_stack":     "π-π 堆积 Stacking",
    "salt_bridge":  "盐桥 Salt Bridge",
    "halogen":      "卤键 Halogen Bond",
    "water_bridge": "水桥 Water Bridge",
    "pi_cation":    "阳离子-π Cation-π",
    "metal_complex": "金属配位 Metal",
}

# NOTE: 以下 AD_TYPE_MAP 用于 PDBQT → PDB 格式转换
AD_TYPE_MAP = {
    'C': 'C', 'A': 'C', 'N': 'N', 'NA': 'N', 'NS': 'N',
    'O': 'O', 'OA': 'O', 'OS': 'O', 'S': 'S', 'SA': 'S',
    'H': 'H', 'HD': 'H', 'HS': 'H', 'P': 'P', 'F': 'F',
    'CL': 'CL', 'BR': 'BR', 'I': 'I', 'MG': 'MG', 'CA': 'CA',
    'FE': 'FE', 'ZN': 'ZN', 'MN': 'MN',
}


# ─────────────────────────────────────────────────────────────────
# 阶段 1: PLIP 精确互作数据提取
# ─────────────────────────────────────────────────────────────────

class PlipUnavailable(RuntimeError):
    """PLIP is not installed in this runtime."""


class PlipFailed(RuntimeError):
    """PLIP ran but failed; this is not the same as 'no interactions'."""


def run_plip_for_diagram(
    receptor_pdb_path: str,
    ligand_sdf_content: str,
    ligand_name: str = "LIG",
) -> List[Dict[str, Any]]:
    """
    调用 PLIP 分析复合物，提取供绘图使用的精确互作数据列表。

    每个互作条目格式：
    {
        "itype":          str,         # "h_bond"|"hydrophobic"|...
        "residue":        str,         # "TRP63", "ASP65"
        "chain":          str,         # "A"
        "distance":       float,       # 精确接触距离 (Å)
        "lig_3d_coords":  (x, y, z),  # 配体参与原子的3D坐标
        "lig_atom_orig_idx": int,      # 配体原子原始 idx（用于匹配2D坐标）
        "angle":          float,       # 角度（如氢键角，供标注）
        "subtype":        str,         # π堆积为 'P'(平行)/'T'(T形)
        "is_sidechain":   bool,
    }
    """
    receptor_pdb_path = str(receptor_pdb_path) if receptor_pdb_path is not None else ''
    plip_bin = _resolve_plip_bin()
    if not plip_bin:
        raise PlipUnavailable('plip_not_installed')

    if not receptor_pdb_path or not os.path.exists(receptor_pdb_path):
        raise PlipFailed('receptor_missing')

    temp_lig_path = None

    try:
        import subprocess
        import xml.etree.ElementTree as ET
        from rdkit import Chem as _Chem

        tmp_lig = tempfile.NamedTemporaryFile(
            mode='w', suffix='.sdf', delete=False, encoding='utf-8')
        tmp_lig.write(ligand_sdf_content)
        tmp_lig.close()
        temp_lig_path = tmp_lig.name

        mol = _Chem.MolFromMolFile(temp_lig_path, removeHs=False)
        if mol is None:
            mol = _Chem.MolFromMolFile(temp_lig_path, removeHs=False, sanitize=False)
        if mol is None:
            raise PlipFailed('ligand_sdf_unreadable')
        ligand_pdb_block = _Chem.MolToPDBBlock(mol)

        with open(receptor_pdb_path, 'r', encoding='utf-8', errors='ignore') as f:
            receptor_raw = f.read()

        is_pdbqt = receptor_pdb_path.endswith('.pdbqt') or any(
            len(ln) > 66 and (ln.startswith('ATOM') or ln.startswith('HETATM'))
            for ln in receptor_raw.split('\n')[:100]
        )
        receptor_lines = []
        for ln in receptor_raw.split('\n'):
            if ln.startswith('END'):
                continue
            if is_pdbqt and (ln.startswith('ATOM') or ln.startswith('HETATM')):
                pdb_ln = ln[:66].ljust(66)
                if len(ln) >= 78:
                    ad_type = ln[77:79].strip().upper()
                    elem = AD_TYPE_MAP.get(ad_type, (ad_type[:1] if ad_type else ''))
                    pdb_ln = pdb_ln + ' ' * 10 + elem.rjust(2)
                receptor_lines.append(pdb_ln)
            else:
                receptor_lines.append(ln)

        used_chains = {
            ln[21] for ln in receptor_lines
            if ln.startswith(('ATOM  ', 'HETATM')) and len(ln) > 21
        }
        lig_chain = next((c for c in 'ZYXWVUTSRQPONMLKJIHGFEDCBA' if c not in used_chains), 'Z')
        target_resname = ligand_name[:3].strip().upper()
        lig_lines = []
        for ln in ligand_pdb_block.split('\n'):
            if ln.startswith(('HETATM', 'ATOM')):
                lig_lines.append(ln[:17] + target_resname.ljust(3) + ln[20:21] + lig_chain + '   1 ' + ln[27:])
            elif not ln.startswith(('CONECT', 'END', 'MASTER')):
                lig_lines.append(ln)

        complex_content = '\n'.join(receptor_lines) + '\n' + '\n'.join(lig_lines) + '\nEND\n'
        with tempfile.TemporaryDirectory(prefix='agrodock_diag_plip_') as work_td:
            cpx_path = os.path.join(work_td, 'complex.pdb')
            with open(cpx_path, 'w', encoding='utf-8') as cf:
                cf.write(complex_content)
            proc = subprocess.run(
                [plip_bin, '-f', cpx_path, '-x', '-O', '--nofixfile', '-q'],
                cwd=work_td,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not (proc.stdout or '').strip():
                raise PlipFailed(f'plip_cli_rc_{proc.returncode}')
            root = ET.fromstring(proc.stdout)

        def _f(node, tag, default=0.0):
            raw = node.findtext(tag)
            try:
                return float(raw.strip()) if raw else default
            except ValueError:
                return default

        def _i(node, tag, default=-1):
            raw = node.findtext(tag)
            try:
                return int(float(raw.strip())) if raw else default
            except ValueError:
                return default

        def _b(node, tag, default=True):
            raw = (node.findtext(tag) or '').strip().lower()
            if raw in ('true', '1', 'yes'):
                return True
            if raw in ('false', '0', 'no'):
                return False
            return default

        def _coo(node, tag):
            el = node.find(tag)
            if el is None:
                return None
            return (
                round(_f(el, 'x', 0.0), 3),
                round(_f(el, 'y', 0.0), 3),
                round(_f(el, 'z', 0.0), 3),
            )

        contacts: List[Dict[str, Any]] = []
        for bs in root.findall('bindingsite'):
            ident = bs.find('identifiers')
            if ident is None:
                continue
            hetid = (ident.findtext('hetid') or '').strip().upper()
            s_chain = (ident.findtext('chain') or '').strip()
            s_pos = (ident.findtext('position') or '').strip()
            if hetid != target_resname or s_pos != '1' or (s_chain and s_chain != lig_chain):
                continue
            inter = bs.find('interactions')
            if inter is None:
                continue

            for hb in inter.findall('./hydrogen_bonds/hydrogen_bond'):
                protisdon = _b(hb, 'protisdon', True)
                lig_3d = _coo(hb, 'ligcoo') or (0.0, 0.0, 0.0)
                prot_3d = _coo(hb, 'protcoo')
                contacts.append({
                    "itype": "h_bond",
                    "residue": f"{(hb.findtext('restype') or '').strip()}{(hb.findtext('resnr') or '').strip()}",
                    "chain": (hb.findtext('reschain') or '').strip(),
                    "distance": round(_f(hb, 'dist_d-a', _f(hb, 'dist_h-a', 0.0)), 2),
                    "angle": round(_f(hb, 'don_angle', 0.0), 1),
                    "lig_3d_coords": lig_3d,
                    "prot_3d_coords": prot_3d,
                    "prot_atom_name": (hb.findtext('donortype' if protisdon else 'acceptortype') or '').strip(),
                    "lig_atom_name": (hb.findtext('acceptortype' if protisdon else 'donortype') or '').strip(),
                    "lig_atom_orig_idx": _i(hb, 'acceptoridx' if protisdon else 'donoridx', -1),
                    "is_sidechain": _b(hb, 'sidechain', True),
                    "subtype": "",
                })

            for hc in inter.findall('./hydrophobic_interactions/hydrophobic_interaction'):
                contacts.append({
                    "itype": "hydrophobic",
                    "residue": f"{(hc.findtext('restype') or '').strip()}{(hc.findtext('resnr') or '').strip()}",
                    "chain": (hc.findtext('reschain') or '').strip(),
                    "distance": round(_f(hc, 'dist', 0.0), 2),
                    "angle": 0.0,
                    "lig_3d_coords": _coo(hc, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(hc, 'protcoo'),
                    "prot_atom_name": "C",
                    "lig_atom_name": "C",
                    "lig_atom_orig_idx": _i(hc, 'ligcarbonidx', -1),
                    "is_sidechain": True,
                    "subtype": "",
                })

            for ps in inter.findall('./pi_stacks/pi_stack'):
                idx_node = ps.find('./lig_idx_list/idx')
                lig_orig = int(idx_node.text.strip()) if (idx_node is not None and idx_node.text) else -1
                contacts.append({
                    "itype": "pi_stack",
                    "residue": f"{(ps.findtext('restype') or '').strip()}{(ps.findtext('resnr') or '').strip()}",
                    "chain": (ps.findtext('reschain') or '').strip(),
                    "distance": round(_f(ps, 'centdist', _f(ps, 'dist', 0.0)), 2),
                    "angle": round(_f(ps, 'angle', 0.0), 1),
                    "lig_3d_coords": _coo(ps, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(ps, 'protcoo'),
                    "prot_atom_name": "RING",
                    "lig_atom_name": "RING",
                    "lig_atom_orig_idx": lig_orig,
                    "is_sidechain": True,
                    "subtype": (ps.findtext('type') or 'P').strip(),
                })

            for sb in inter.findall('./salt_bridges/salt_bridge'):
                idx_node = sb.find('./lig_idx_list/idx')
                lig_orig = int(idx_node.text.strip()) if (idx_node is not None and idx_node.text) else -1
                contacts.append({
                    "itype": "salt_bridge",
                    "residue": f"{(sb.findtext('restype') or '').strip()}{(sb.findtext('resnr') or '').strip()}",
                    "chain": (sb.findtext('reschain') or '').strip(),
                    "distance": round(_f(sb, 'dist', 0.0), 2),
                    "angle": 0.0,
                    "lig_3d_coords": _coo(sb, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(sb, 'protcoo'),
                    "prot_atom_name": "ION_CTR",
                    "lig_atom_name": "ION_CTR",
                    "lig_atom_orig_idx": lig_orig,
                    "is_sidechain": True,
                    "subtype": "",
                })

            for hal in inter.findall('./halogen_bonds/halogen_bond'):
                contacts.append({
                    "itype": "halogen",
                    "residue": f"{(hal.findtext('restype') or '').strip()}{(hal.findtext('resnr') or '').strip()}",
                    "chain": (hal.findtext('reschain') or '').strip(),
                    "distance": round(_f(hal, 'dist', 0.0), 2),
                    "angle": round(_f(hal, 'don_angle', 0.0), 1),
                    "lig_3d_coords": _coo(hal, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(hal, 'protcoo'),
                    "prot_atom_name": (hal.findtext('acceptortype') or '').strip(),
                    "lig_atom_name": (hal.findtext('donortype') or '').strip(),
                    "lig_atom_orig_idx": _i(hal, 'don_idx', -1),
                    "is_sidechain": _b(hal, 'sidechain', True),
                    "subtype": "",
                })

            for wb in inter.findall('./water_bridges/water_bridge'):
                contacts.append({
                    "itype": "water_bridge",
                    "residue": f"{(wb.findtext('restype') or '').strip()}{(wb.findtext('resnr') or '').strip()}",
                    "chain": (wb.findtext('reschain') or '').strip(),
                    "distance": round(_f(wb, 'dist_a-w', 0.0), 2),
                    "angle": 0.0,
                    "lig_3d_coords": _coo(wb, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(wb, 'protcoo'),
                    "prot_atom_name": (wb.findtext('donortype') or 'O').strip(),
                    "lig_atom_name": (wb.findtext('acceptortype') or 'O').strip(),
                    "lig_atom_orig_idx": -1,
                    "is_sidechain": True,
                    "subtype": "water",
                })

            for pc in inter.findall('./pi_cation_interactions/pi_cation_interaction'):
                idx_node = pc.find('./lig_idx_list/idx')
                lig_orig = int(idx_node.text.strip()) if (idx_node is not None and idx_node.text) else -1
                contacts.append({
                    "itype": "pi_cation",
                    "residue": f"{(pc.findtext('restype') or '').strip()}{(pc.findtext('resnr') or '').strip()}",
                    "chain": (pc.findtext('reschain') or '').strip(),
                    "distance": round(_f(pc, 'dist', 0.0), 2),
                    "angle": 0.0,
                    "lig_3d_coords": _coo(pc, 'ligcoo') or (0.0, 0.0, 0.0),
                    "prot_3d_coords": _coo(pc, 'protcoo'),
                    "prot_atom_name": "RING/CHG",
                    "lig_atom_name": "RING/CHG",
                    "lig_atom_orig_idx": lig_orig,
                    "is_sidechain": True,
                    "subtype": "",
                })

        logger.info(f"PLIP CLI 提取到 {len(contacts)} 个互作原子对")
        return contacts

    except PlipUnavailable:
        raise
    except Exception as e:
        logger.error(f"PLIP CLI 分析失败: {e}", exc_info=True)
        raise PlipFailed(type(e).__name__) from e
    finally:
        if temp_lig_path and os.path.exists(temp_lig_path):
            try:
                os.remove(temp_lig_path)
            except OSError:
                pass


# ─────────────────────────────────────────────────────────────────
# 阶段 2: 配体 2D 坐标系与 3D 原子匹配
# ─────────────────────────────────────────────────────────────────

def _build_ligand_2d_map(
    mol_2d,
    mol_3d,
) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]]]:
    """
    建立两张映射表：
    1. `idx_to_canvas`: {RDKit 2D 分子原子 idx → 画布坐标(px)}
    2. `orig_idx_to_canvas`: {3D 分子原子 orig_idx → 画布坐标(px)}

    策略：
    PLIP 使用 OpenBabel 的 orig_idx，它与 RDKit 的 GetAtomMapNum 或原始
    SDF 中的原子行号对应。我们通过3D坐标最近邻匹配（3D空间中最近的原子）
    将 PLIP 给的配体3D原子坐标映射到 RDKit 2D 分子的2D坐标。
    """
    if not mol_2d or not mol_3d:
        return {}, {}

    # 建立 RDKit idx → 画布坐标
    conf_2d = mol_2d.GetConformer()
    xs, ys = [], []
    for atom in mol_2d.GetAtoms():
        pos = conf_2d.GetAtomPosition(atom.GetIdx())
        xs.append(pos.x)
        ys.append(pos.y)

    if not xs:
        return {}, {}

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xr = max(xmax - xmin, 0.001)
    yr = max(ymax - ymin, 0.001)
    pad = 45.0

    idx2canvas: Dict[int, Tuple[float, float]] = {}
    try:
        # 使用与 _render_ligand_svg 完全一致的 MolDraw2DSVG 投影变换，确保连线端点精准钉死在 2D 原子上
        draw_w = LIG_W - 20
        draw_h = LIG_H - 20
        drawer = rdMolDraw2D.MolDraw2DSVG(draw_w, draw_h)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.bondLineWidth = 1.8
        opts.atomLabelFontSize = 0.42
        drawer.DrawMolecule(mol_2d)
        drawer.FinishDrawing()
        tx, ty = LIG_X + 10, LIG_Y + 18
        for atom in mol_2d.GetAtoms():
            pt = drawer.GetDrawCoords(atom.GetIdx())
            idx2canvas[atom.GetIdx()] = (round(tx + float(pt.x), 2), round(ty + float(pt.y), 2))
    except Exception:
        def to_canvas(nx, ny):
            cx = LIG_X + pad + nx * (LIG_W - 2 * pad)
            cy = LIG_Y + pad + ny * (LIG_H - 2 * pad)
            return round(cx, 2), round(cy, 2)

        for atom in mol_2d.GetAtoms():
            pos = conf_2d.GetAtomPosition(atom.GetIdx())
            nx = (pos.x - xmin) / xr
            ny = 1.0 - (pos.y - ymin) / yr  # 翻转Y轴
            idx2canvas[atom.GetIdx()] = to_canvas(nx, ny)

    # 建立 3D原子坐标 → 最近邻2D坐标（通过 3D confomer 空间匹配）
    conf_3d = mol_3d.GetConformer() if mol_3d.GetNumConformers() > 0 else None
    orig_idx2canvas: Dict[int, Tuple[float, float]] = {}

    if conf_3d:
        import numpy as np
        # 建立 RDKit 2D 分子各原子的 3D 坐标（从原始 mol_3d 获取）
        # mol_2d 与 mol_3d 都是同一分子的 RemoveHs 版本，原子顺序一致
        n_atoms_2d = mol_2d.GetNumAtoms()
        n_atoms_3d = mol_3d.GetNumAtoms()
        # 取最小长度做映射
        for i in range(min(n_atoms_2d, n_atoms_3d)):
            orig_idx2canvas[i] = idx2canvas.get(i, (LIG_X + LIG_W/2, LIG_Y + LIG_H/2))

    return idx2canvas, orig_idx2canvas


def _plip_coord_to_canvas(
    coord_3d: Tuple[float, float, float],
    mol_3d,
    idx_to_canvas: Dict[int, Tuple[float, float]],
    default: Tuple[float, float],
) -> Tuple[float, float]:
    """
    将 PLIP 给出的配体原子3D坐标，通过最近邻匹配找到
    对应的 RDKit 原子（从而得到2D坐标）。
    """
    if mol_3d is None or mol_3d.GetNumConformers() == 0:
        return default

    try:
        import numpy as np
        conf = mol_3d.GetConformer()
        query = np.array(coord_3d)
        best_idx, best_dist = -1, float('inf')
        for atom in mol_3d.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            d = np.linalg.norm(np.array([pos.x, pos.y, pos.z]) - query)
            if d < best_dist:
                best_dist = d
                best_idx = atom.GetIdx()
        if best_idx >= 0 and best_dist < 0.5:  # 0.5Å 匹配阈值
            return idx_to_canvas.get(best_idx, default)
    except Exception:
        pass
    return default


# ─────────────────────────────────────────────────────────────────
# SVG 基础绘制原语
# ─────────────────────────────────────────────────────────────────

def _t(x):
    return round(float(x), 2)


def _line(x1, y1, x2, y2, stroke, sw, dash="", opacity=1.0, rx=None) -> str:
    d = f'stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{_t(x1)}" y1="{_t(y1)}" x2="{_t(x2)}" y2="{_t(y2)}" '
            f'stroke="{stroke}" stroke-width="{sw}" {d} opacity="{opacity}" '
            f'stroke-linecap="round"/>')


def _rect(x, y, w, h, rx, fill, stroke, sw) -> str:
    return (f'<rect x="{_t(x)}" y="{_t(y)}" width="{_t(w)}" height="{_t(h)}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def _text(x, y, txt, size, color, anchor="middle", weight="normal",
          italic=False) -> str:
    style = (f"font-size:{size}px;fill:{color};font-weight:{weight};"
             + ("font-style:italic;" if italic else ""))
    return (f'<text x="{_t(x)}" y="{_t(y)}" text-anchor="{anchor}" '
            f'font-family="Helvetica Neue,Arial,Liberation Sans,sans-serif" '
            f'style="{style}">{txt}</text>')


def _mid(x1, y1, x2, y2):
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _perp_shift(x1, y1, x2, y2, d):
    dx, dy = x2 - x1, y2 - y1
    L = math.sqrt(dx * dx + dy * dy) or 1
    nx, ny = -dy / L * d, dx / L * d
    return x1 + nx, y1 + ny, x2 + nx, y2 + ny


# ─────────────────────────────────────────────────────────────────
# 残基节点布局
# ─────────────────────────────────────────────────────────────────

def _arrange_nodes(
    contacts: List[Dict],
    idx_to_canvas: Dict[int, Tuple[float, float]],
    mol_3d,
    default_center: Tuple[float, float],
) -> List[Dict]:
    """
    为每个 contact 计算残基节点的画布坐标 (node_x, node_y)。
    优先根据配体原子的2D坐标方向放置；否则按圆形均匀分布。
    同时去重：同一残基+同类型互作只保留第一条（合并多余条目）。
    """
    # 去重：key = (residue, itype)，距离/角度取最优
    dedup: Dict[Tuple[str, str], Dict] = {}
    for c in contacts:
        key = (c["residue"], c["itype"])
        # 保留距离最小的那条（最近接触=最强）
        existing = dedup.get(key)
        if existing is None or c["distance"] < existing["distance"]:
            dedup[key] = c

    unique = list(dedup.values())
    n = len(unique)
    if n == 0:
        return []

    cx_lig = LIG_X + LIG_W / 2
    cy_lig = LIG_Y + LIG_H / 2

    # 计算每个 contact 对应的配体原子画布坐标（优先直接索引 2D 原子序号，再退化至 3D 近邻投影）
    atom_canvas_list = []
    for c in unique:
        orig_idx = c.get("lig_atom_orig_idx")
        if orig_idx is not None and isinstance(orig_idx, int) and orig_idx in idx_to_canvas:
            ac = idx_to_canvas[orig_idx]
        else:
            coord_3d = c.get("lig_3d_coords")
            if coord_3d and mol_3d:
                ac = _plip_coord_to_canvas(coord_3d, mol_3d, idx_to_canvas,
                                           (cx_lig, cy_lig))
            else:
                ac = (cx_lig, cy_lig)
        atom_canvas_list.append(ac)

    # 计算初始角度（配体原子→中心的方向角），并作环形均方差松弛以防止节点彼此遮挡
    angle_list = []
    for (ax, ay) in atom_canvas_list:
        angle = math.atan2(ay - cy_lig, ax - cx_lig)
        angle_list.append(angle)

    order = sorted(range(n), key=lambda i: angle_list[i])
    sorted_angles = [angle_list[i] for i in order]
    if n > 1:
        min_gap = max(0.30, (2 * math.pi) / max(n + 2, 10))
        for _pass in range(6):
            for j in range(1, n):
                if sorted_angles[j] - sorted_angles[j - 1] < min_gap:
                    delta = (min_gap - (sorted_angles[j] - sorted_angles[j - 1])) * 0.55
                    sorted_angles[j - 1] -= delta
                    sorted_angles[j] += delta
            wrap_gap = (sorted_angles[0] + 2 * math.pi) - sorted_angles[-1]
            if wrap_gap < min_gap:
                delta = (min_gap - wrap_gap) * 0.5
                sorted_angles[-1] -= delta
                sorted_angles[0] += delta

    result = []
    rx_base = OUTER_RADIUS + 24
    ry_base = OUTER_RADIUS - 16
    for rank, orig_idx in enumerate(order):
        angle = sorted_angles[rank]
        rx = cx_lig + rx_base * math.cos(angle)
        ry = cy_lig + ry_base * math.sin(angle)
        # 右侧留出图例区域保护，顶部/底部留出标题与统计栏保护，避免落入配体边框肩部
        rx = max(76, min(CANVAS_W - 228 if rx > cx_lig + 150 and ry < 290 else CANVAS_W - 76, rx))
        ry = max(96, min(CANVAS_H - 96, ry))
        if (LIG_X - 38 <= rx <= LIG_X + LIG_W + 38) and (LIG_Y - 26 <= ry <= LIG_Y + LIG_H + 26):
            if ry <= cy_lig:
                ry = max(88, LIG_Y - 34)
            else:
                ry = min(CANVAS_H - 94, LIG_Y + LIG_H + 34)
        result.append({
            **unique[orig_idx],
            "node_x": round(rx, 1),
            "node_y": round(ry, 1),
            "atom_canvas_x": atom_canvas_list[orig_idx][0],
            "atom_canvas_y": atom_canvas_list[orig_idx][1],
        })

    return result


# ─────────────────────────────────────────────────────────────────
# 绘制各类互作连线与标准 LigPlot+ 弧形睫毛疏水符号
# ─────────────────────────────────────────────────────────────────

def _clip_to_node(ax: float, ay: float, nx: float, ny: float, pad: float = 48.0) -> Tuple[float, float]:
    """沿射线精确裁剪到残基胶囊矩形外缘（留 4 px 间隙，防止垂直方向连线穿透胶囊边界）。"""
    dx, dy = ax - nx, ay - ny
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return nx, ny
    # 残基节点 W=88, H=38；外扩 4 px 呼吸边距
    hw = max(48.0, float(pad))
    hh = 23.0
    tx = (hw / abs(dx)) if abs(dx) > 1e-6 else float("inf")
    ty = (hh / abs(dy)) if abs(dy) > 1e-6 else float("inf")
    t = min(tx, ty, 1.0)
    return nx + dx * t, ny + dy * t


def _draw_h_bond(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["h_bond"]
    parts = [
        _line(ax, ay, ex, ey, col, 1.9, dash="6,4", opacity=0.92),
    ]
    mx, my = _mid(ax, ay, ex, ey)
    dist = c.get("distance", 0)
    if dist:
        parts.append(_rect(mx - 20, my - 8.5, 40, 15, 4, "#FFFFFF", col, 0.9))
        parts.append(_text(mx, my + 2.5, f"{dist:.2f} Å", 9, col, weight="700"))
    return parts


def _draw_hydrophobic(c: Dict) -> List[str]:
    """疏水：遵循 LigPlot+ 规范的细灰参考线 + 弧形睫毛状放射齿符号 (arc + eyelashes)"""
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    col = COLOR["hydrophobic"]
    theta = math.atan2(ay - ny, ax - nx)
    arc_r = 34.0
    parts: List[str] = [
        _line(ax, ay, nx + arc_r * math.cos(theta), ny + arc_r * math.sin(theta), col, 1.0, dash="2,5", opacity=0.45),
    ]
    a1 = theta - 0.58
    a2 = theta + 0.58
    x1, y1 = nx + arc_r * math.cos(a1), ny + arc_r * math.sin(a1)
    x2, y2 = nx + arc_r * math.cos(a2), ny + arc_r * math.sin(a2)
    parts.append(
        f'<path d="M {_t(x1)},{_t(y1)} A {_t(arc_r)},{_t(arc_r)} 0 0 1 {_t(x2)},{_t(y2)}" '
        f'fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round" opacity="0.9"/>'
    )
    n_spokes = 6
    for k in range(n_spokes):
        ak = a1 + (a2 - a1) * (k / max(1, n_spokes - 1))
        sx1, sy1 = nx + arc_r * math.cos(ak), ny + arc_r * math.sin(ak)
        sx2, sy2 = nx + (arc_r + 7.5) * math.cos(ak), ny + (arc_r + 7.5) * math.sin(ak)
        parts.append(_line(sx1, sy1, sx2, sy2, col, 1.4, opacity=0.9))
    return parts


def _draw_pi_stack(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["pi_stack"]
    subtype = c.get("subtype", "P")
    offset = 2.8
    ax1, ay1, ax2, ay2 = _perp_shift(ax, ay, ex, ey, offset)
    bx1, by1, bx2, by2 = _perp_shift(ax, ay, ex, ey, -offset)
    parts = [
        _line(ax1, ay1, ax2, ay2, col, 1.4, opacity=0.9),
        _line(bx1, by1, bx2, by2, col, 1.4, opacity=0.9),
    ]
    mx, my = _mid(ax, ay, ex, ey)
    label = "π-π" + (" P" if subtype == "P" else " T")
    parts.append(_rect(mx - 16, my - 8.5, 32, 15, 4, "#FFFFFF", col, 0.9))
    parts.append(_text(mx, my + 2.5, label, 9, col, weight="700"))
    return parts


def _draw_salt_bridge(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["salt_bridge"]
    parts = [_line(ax, ay, ex, ey, col, 2.4, opacity=0.95)]
    mx, my = _mid(ax, ay, ex, ey)
    dist = c.get("distance", 0)
    label = f"SB {dist:.2f}Å" if dist else "Salt Br."
    parts.append(_rect(mx - 22, my - 8.5, 44, 15, 4, "#FFFFFF", col, 0.95))
    parts.append(_text(mx, my + 2.5, label, 9, col, weight="700"))
    return parts


def _draw_halogen(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["halogen"]
    parts = [_line(ax, ay, ex, ey, col, 1.8, dash="9,3,3,3", opacity=0.9)]
    mx, my = _mid(ax, ay, ex, ey)
    dist = c.get("distance", 0)
    if dist:
        parts.append(_rect(mx - 20, my - 8.5, 40, 15, 4, "#FFFFFF", col, 0.9))
        parts.append(_text(mx, my + 2.5, f"{dist:.2f} Å", 9, col, weight="700"))
    return parts


def _draw_water_bridge(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["water_bridge"]
    return [_line(ax, ay, ex, ey, col, 1.5, dash="3,4", opacity=0.75)]


def _draw_pi_cation(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["pi_cation"]
    return [_line(ax, ay, ex, ey, col, 1.8, dash="6,3", opacity=0.88)]


def _draw_metal_complex(c: Dict) -> List[str]:
    ax, ay = c["atom_canvas_x"], c["atom_canvas_y"]
    nx, ny = c["node_x"], c["node_y"]
    ex, ey = _clip_to_node(ax, ay, nx, ny, 48.0)
    col = COLOR["metal_complex"]
    parts = [_line(ax, ay, ex, ey, col, 2.3, dash="5,3", opacity=0.95)]
    mx, my = _mid(ax, ay, ex, ey)
    dist = c.get("distance", 0)
    label = f"Metal {dist:.2f}Å" if dist else "Metal Coord"
    parts.append(_rect(mx - 28, my - 8.5, 56, 15, 4, "#FFFFFF", col, 1.0))
    parts.append(_text(mx, my + 2.5, label, 8.8, col, weight="700"))
    return parts


_DRAW_MAP = {
    "h_bond":      _draw_h_bond,
    "hydrophobic": _draw_hydrophobic,
    "pi_stack":    _draw_pi_stack,
    "salt_bridge": _draw_salt_bridge,
    "halogen":     _draw_halogen,
    "water_bridge": _draw_water_bridge,
    "pi_cation":   _draw_pi_cation,
    "metal_complex": _draw_metal_complex,
}


# ─────────────────────────────────────────────────────────────────
# 绘制残基节点（极简扁平学术胶囊，无厚重阴影）
# ─────────────────────────────────────────────────────────────────

def _draw_residue_node(c: Dict) -> List[str]:
    itype = c["itype"]
    col = COLOR.get(itype, COLOR["node_stroke"])
    nx, ny = c["node_x"], c["node_y"]
    label = c["residue"]
    chain = c.get("chain", "")
    dist = c.get("distance", 0)
    is_sc = c.get("is_sidechain", True)

    W, H = 88, 38
    x0, y0 = nx - W / 2, ny - H / 2

    itype_short = {"h_bond": "H-Bond", "hydrophobic": "Hydrophobic", "pi_stack": "π-π",
                   "salt_bridge": "Salt Bridge", "halogen": "Halogen", "water_bridge": "H₂O Bridge",
                   "pi_cation": "Cation-π", "metal_complex": "Metal"}.get(itype, itype[:6])

    chain_label = f"{chain}:" if chain else ""
    sc_badge = "" if is_sc else " [bb]"

    return [
        _rect(x0, y0, W, H, 10, COLOR["node_fill"], col, 1.6),
        _text(nx, ny - 3, f"{chain_label}{label}{sc_badge}", 11.5,
              COLOR["text_dark"], weight="700"),
        _text(nx, ny + 12.5, f"{itype_short} · {dist:.2f} Å" if dist else itype_short,
              8.5, col, weight="600"),
    ]


# ─────────────────────────────────────────────────────────────────
# 图例（简洁专业）
# ─────────────────────────────────────────────────────────────────

def _draw_legend(active_types: list) -> List[str]:
    if not active_types:
        return []
    lx, ly = CANVAS_W - 200, 82
    item_h = 22
    legend_h = len(active_types) * item_h + 30
    parts = [
        _rect(lx - 12, ly - 18, 198, legend_h, 10, "#F8FAFC", "#CBD5E1", 1.0),
        _text(lx + 87, ly - 3, "互作图例 Legend", 10, COLOR["text_muted"], weight="700"),
    ]

    for i, itype in enumerate(active_types):
        col = COLOR.get(itype, "#94A3B8")
        label = ITYPE_LABEL.get(itype, itype)
        ty = ly + i * item_h + 18

        dash_map = {
            "h_bond": "6,4", "halogen": "9,3,3,3",
            "water_bridge": "3,4", "pi_cation": "6,3",
            "metal_complex": "5,3",
        }
        sw = 2.4 if itype in ("salt_bridge", "metal_complex") else 1.8

        if itype == "pi_stack":
            parts.append(_line(lx, ty - 2, lx + 28, ty - 2, col, 1.4))
            parts.append(_line(lx, ty + 2, lx + 28, ty + 2, col, 1.4))
        elif itype == "hydrophobic":
            parts.append(f'<path d="M {_t(lx+4)},{_t(ty+3)} Q {_t(lx+14)},{_t(ty-6)} {_t(lx+24)},{_t(ty+3)}" fill="none" stroke="{col}" stroke-width="1.8"/>')
            for sx in (lx + 7, lx + 14, lx + 21):
                parts.append(_line(sx, ty - 2, sx, ty - 6, col, 1.2))
        else:
            parts.append(_line(lx, ty, lx + 28, ty, col, sw, dash=dash_map.get(itype, "")))

        parts.append(_text(lx + 36, ty + 3.5, label, 10, COLOR["text_dark"], anchor="start"))
    return parts


# ─────────────────────────────────────────────────────────────────
# 底部统计栏
# ─────────────────────────────────────────────────────────────────

def _draw_stats(contacts: List[Dict]) -> List[str]:
    from collections import Counter
    cnts = Counter(c["itype"] for c in contacts)
    total = len(contacts)

    parts = []
    bar_y = CANVAS_H - 52
    parts.append(_rect(18, bar_y, CANVAS_W - 36, 42, 10,
                        "#F8FAFC", "#DEE4EB", 1))
    parts.append(_text(36, bar_y + 16, "互作统计 Interactions:",
                        11, COLOR["text_muted"], anchor="start", weight="600"))

    items = [
        ("金属", cnts.get("metal_complex", 0), COLOR["metal_complex"]),
        ("氢键", cnts.get("h_bond", 0), COLOR["h_bond"]),
        ("疏水", cnts.get("hydrophobic", 0), COLOR["hydrophobic"]),
        ("π-π", cnts.get("pi_stack", 0), COLOR["pi_stack"]),
        ("盐桥", cnts.get("salt_bridge", 0), COLOR["salt_bridge"]),
        ("卤键", cnts.get("halogen", 0), COLOR["halogen"]),
        ("水桥", cnts.get("water_bridge", 0), COLOR["water_bridge"]),
    ]
    x_cur = 190
    for label, cnt, col in items:
        if cnt == 0:
            continue
        parts.append(_rect(x_cur - 4, bar_y + 7, 60, 20, 5,
                            col + "20", col, 1.1))
        parts.append(_text(x_cur + 26, bar_y + 22,
                            f"{label}: {cnt}", 10, col,
                            anchor="middle", weight="700"))
        x_cur += 72

    parts.append(_text(CANVAS_W - 30, bar_y + 24,
                        f"总计: {total} 个互作",
                        11, COLOR["text_muted"],
                        anchor="end", weight="600"))
    return parts


# ─────────────────────────────────────────────────────────────────
# 配体骨架渲染（RDKit SVG 嵌入）
# ─────────────────────────────────────────────────────────────────

def _render_ligand_svg(mol_2d, contacts: List[Dict],
                       idx_to_canvas: Dict) -> str:
    """渲染配体骨架，对互作原子做彩色高亮"""
    try:
        # 收集高亮原子
        highlight_atoms: Dict[int, Tuple[float, float, float]] = {}
        itype_rgb = {
            "h_bond":       (0.08, 0.40, 0.75),
            "hydrophobic":  (0.90, 0.32, 0.0),
            "pi_stack":     (0.42, 0.10, 0.60),
            "salt_bridge":  (0.72, 0.11, 0.11),
            "halogen":      (0.05, 0.41, 0.36),
            "water_bridge": (0.08, 0.40, 0.75),
            "pi_cation":    (0.18, 0.49, 0.20),
            "metal_complex": (0.05, 0.58, 0.53),
        }
        for c in contacts:
            orig_idx = c.get("lig_atom_orig_idx")
            if isinstance(orig_idx, int) and 0 <= orig_idx < mol_2d.GetNumAtoms():
                best_idx = orig_idx
            else:
                coord_3d = c.get("lig_3d_coords")
                ax2d = c.get("atom_canvas_x")
                ay2d = c.get("atom_canvas_y")
                if coord_3d is None or ax2d is None or ay2d is None:
                    continue
                best_idx, best_d = -1, float('inf')
                for idx, (cx, cy) in idx_to_canvas.items():
                    d = (cx - ax2d) ** 2 + (cy - ay2d) ** 2
                    if d < best_d:
                        best_d = d
                        best_idx = idx
            if 0 <= best_idx < mol_2d.GetNumAtoms():
                itype = c["itype"]
                if best_idx not in highlight_atoms:
                    highlight_atoms[best_idx] = itype_rgb.get(itype, (0.5, 0.5, 0.5))

        draw_w = LIG_W - 20
        draw_h = LIG_H - 20
        drawer = rdMolDraw2D.MolDraw2DSVG(draw_w, draw_h)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.bondLineWidth = 1.8
        opts.atomLabelFontSize = 0.42

        if highlight_atoms:
            h_atoms = list(highlight_atoms.keys())
            h_colors = {ai: highlight_atoms[ai] for ai in h_atoms}
            drawer.DrawMolecule(mol_2d,
                                highlightAtoms=h_atoms,
                                highlightAtomColors=h_colors,
                                highlightBonds=[])
        else:
            drawer.DrawMolecule(mol_2d)

        drawer.FinishDrawing()
        raw_svg = drawer.GetDrawingText()

        # 提取 SVG 内容嵌入主图
        start = raw_svg.find("<g ")
        if start == -1:
            start = raw_svg.find("<path")
        end = raw_svg.rfind("</svg>")
        inner = raw_svg[start:end] if end > start else raw_svg[start:]
        tx, ty = LIG_X + 10, LIG_Y + 18
        return f'<g transform="translate({tx},{ty})">\n{inner}\n</g>'

    except Exception as e:
        logger.warning(f"配体骨架渲染失败: {e}")
        cx = LIG_X + LIG_W / 2
        cy = LIG_Y + LIG_H / 2
        return _text(cx, cy, "Ligand", 14, COLOR["text_muted"])


# ─────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────

def generate_interaction_diagram(
    ligand_sdf: str,
    interaction_summary: Any = None,
    receptor_pdb_path: Optional[str] = None,
    title: str = "Protein-Ligand Interaction Diagram",
    interactions: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    生成蛋白-配体二维互作全景图 (SVG, 可发表级)

    Args:
        ligand_sdf:           最佳 pose 的 SDF 字符串
        interaction_summary:  旧版 interaction_summary (保留兼容)
        receptor_pdb_path:    受体 PDB 路径（提供时使用 PLIP 精确分析）
        title:                图题

    Returns:
        SVG 字符串
    """
    if not RDKIT_AVAILABLE:
        return _fallback_svg("RDKit 不可用")

    try:
        # ── 解析配体分子 ──
        mol_3d = None
        if ligand_sdf and ligand_sdf.strip():
            mol_3d = Chem.MolFromMolBlock(ligand_sdf, removeHs=False, sanitize=False)
            if mol_3d:
                try:
                    Chem.SanitizeMol(mol_3d)
                except Exception:
                    pass

        if mol_3d is None:
            return _fallback_svg("配体解析失败")

        mol_2d = Chem.RWMol(Chem.RemoveHs(mol_3d))
        AllChem.Compute2DCoords(mol_2d)

        mol_3d_noh = Chem.RWMol(Chem.RemoveHs(mol_3d))
        if mol_3d_noh.GetNumConformers() > 0:
            pass
        else:
            try:
                conf = mol_3d.GetConformer()
                AllChem.Compute2DCoords(mol_3d_noh)
            except Exception:
                pass

        # ── 建立 2D 坐标映射 ──
        idx_to_canvas, _ = _build_ligand_2d_map(mol_2d, mol_3d_noh)

        # ── PLIP 精确互作分析 ──
        contacts_raw: List[Dict] = []
        if interactions is not None:
            # the caller already ran PLIP once and reuses the exact rows for the
            # table and the 2D diagram, so both show the same atom pairs
            contacts_raw = list(interactions)
            logger.info(f"复用已计算的 {len(contacts_raw)} 个互作原子对")
        elif receptor_pdb_path and PLIP_AVAILABLE:
            contacts_raw = run_plip_for_diagram(receptor_pdb_path, ligand_sdf)
            logger.info(f"从 PLIP 获得 {len(contacts_raw)} 个原子对")

        if not contacts_raw:
            return _fallback_svg("PLIP 未检测到互作，请确认受体路径是否正确且 PLIP 已安装")

        # ── 排布残基节点（含去重与角度均匀分配）──
        cx_lig = LIG_X + LIG_W / 2
        cy_lig = LIG_Y + LIG_H / 2
        contacts_placed = _arrange_nodes(
            contacts_raw, idx_to_canvas, mol_3d_noh, (cx_lig, cy_lig)
        )

        # 回填每条互作的配体原子 canvas 坐标（用于连线起点）
        for c in contacts_placed:
            orig_idx = c.get("lig_atom_orig_idx")
            if orig_idx is not None and isinstance(orig_idx, int) and orig_idx in idx_to_canvas:
                ax, ay = idx_to_canvas[orig_idx]
            else:
                coord_3d = c.get("lig_3d_coords")
                if coord_3d and mol_3d_noh:
                    ax, ay = _plip_coord_to_canvas(
                        coord_3d, mol_3d_noh, idx_to_canvas, (cx_lig, cy_lig))
                else:
                    ax, ay = cx_lig, cy_lig
            c["atom_canvas_x"] = ax
            c["atom_canvas_y"] = ay

        # ── 收集活跃互作类型（用于图例）──
        _type_order = ["metal_complex", "h_bond", "salt_bridge", "pi_stack",
                       "halogen", "pi_cation", "water_bridge", "hydrophobic"]
        active_types = sorted(
            set(c["itype"] for c in contacts_placed),
            key=lambda t: _type_order.index(t) if t in _type_order else 99,
        )

        # ── 开始构建 SVG ──
        parts: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{CANVAS_W}" height="{CANVAS_H}" '
            f'viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
            f'font-family="Helvetica Neue,Arial,sans-serif">',
            _rect(0, 0, CANVAS_W, CANVAS_H, 0, COLOR["canvas_bg"], "none", 0),
        ]

        # 浅网格背景
        parts.append('<g opacity="0.18">')
        for gx in range(0, CANVAS_W, 40):
            parts.append(_line(gx, 0, gx, CANVAS_H, COLOR["grid"], 0.5))
        for gy in range(0, CANVAS_H, 40):
            parts.append(_line(0, gy, CANVAS_W, gy, COLOR["grid"], 0.5))
        parts.append('</g>')

        # 配体区域背景
        parts.append(_rect(LIG_X, LIG_Y, LIG_W, LIG_H, 16,
                            COLOR["lig_area"], COLOR["lig_border"], 1.2))

        # 互作连线（先画，再画节点
        for c in contacts_placed:
            draw_fn = _DRAW_MAP.get(c["itype"])
            if draw_fn:
                parts.extend(draw_fn(c))

        # 配体骨架（在连线之上）
        parts.append(_render_ligand_svg(mol_2d, contacts_placed, idx_to_canvas))

        # 配体区标题胶囊贴于边框顶边中央（绝不与外围残基节点或连线碰撞）
        parts.append(_rect(LIG_X + LIG_W / 2 - 46, LIG_Y - 10, 92, 20, 6,
                           "#F8FAFC", COLOR["lig_border"], 1.0))
        parts.append(_text(LIG_X + LIG_W / 2, LIG_Y + 3.5, "配体 Ligand", 10,
                           COLOR["text_muted"], anchor="middle", weight="700"))

        # 残基节点（最顶层）
        for c in contacts_placed:
            parts.extend(_draw_residue_node(c))

        # 图题
        parts.append(_text(CANVAS_W / 2, 34, title, 17,
                            COLOR["text_dark"], weight="700"))
        parts.append(_text(CANVAS_W / 2, 54,
                            "AgroDock · PLIP Atom-Pair 2D Interaction Map",
                            11, COLOR["text_muted"], italic=False))

        # 图例 + 统计
        parts.extend(_draw_legend(active_types))
        parts.extend(_draw_stats(contacts_placed))

        parts.append("</svg>")
        return "\n".join(parts)

    except Exception as e:
        logger.error(f"生成互作图失败: {e}", exc_info=True)
        return _fallback_svg(f"内部错误: {e}")


def _fallback_svg(msg: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{CANVAS_W}" height="200" '
        f'viewBox="0 0 {CANVAS_W} 200">'
        f'<rect width="{CANVAS_W}" height="200" fill="#F8FAFC" rx="12"/>'
        f'<text x="{CANVAS_W//2}" y="100" text-anchor="middle" '
        f'font-family="Arial" font-size="13" fill="#64748B">'
        f'互作图暂不可用: {msg}</text>'
        f'</svg>'
    )
