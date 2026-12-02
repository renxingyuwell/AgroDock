# -*- coding: utf-8 -*-
"""预测结构 (pLDDT) 置信度、多亚基复合体界面感知与晶体级极性互补分析器。

面向所有缺乏实验晶体结构（依赖 AlphaFold/Boltz/Protenix 等预测模型）、处于 Apo 构象、
或包含多亚基复合体界面及金属/血红素/有机辅因子的通用蛋白质体系，在不依赖参考晶体结构的前提下识别：
1. 受体结构来源（预测模型 pLDDT 置信度图谱 vs 实验/均一 B-factor 结构）及口袋区局部可信度；
2. 多亚基蛋白复合体的跨链接触界面，以及配体是否结合在跨亚基界面口袋；
3. 复合物中配体深埋极性原子的氢键/极性环境满足度与“深埋未满足极性惩罚”；
4. 基于序列基序校验与三维微环境特征的通用口袋功能角色注释。
"""

from __future__ import annotations

from functools import lru_cache
import logging
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "MSE",
}
_AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "CYX": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
    "HID": "H", "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L",
    "LYS": "K", "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
_BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
_PREDICTED_KEYWORDS = (
    "ALPHAFOLD",
    "BOLTZ",
    "PROTENIX",
    "ESMFOLD",
    "COLABFOLD",
    "OMEGAFOLD",
    "PLDDT",
)
_METALS = {
    "FE", "ZN", "MG", "MN", "CU", "NI", "CO", "CD", "CA", "HG", "FE2",
}
_POLAR_ELEMENTS = {"N", "O", "S", "SE"} | _METALS
_WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O"}
_COFACTOR_RESNAMES = {
    "HEM", "HEC", "HEA", "HEB", "FES", "SF4", "F3S", "FAD", "FMN",
    "NAD", "NAP", "NDP", "PLP", "TPP", "COA", "BTN", "SAM", "SAH",
} | _METALS

_CYTB_QOI_MOTIFS: Dict[Tuple[str, int], str] = {
    ("PHE", 129): "细胞色素 bc1 Qo 位点经典功能与耐药性热点 (F129L)",
    ("GLY", 143): "细胞色素 bc1 Qo 位点经典门控与高频耐药性位点 (G143A)",
    ("GLU", 272): "CytB Qo 位点 PEWY 环极性锚定催化残基",
    ("HIS", 181): "Rieske 铁硫蛋白跨亚基氢键门控残基",
    ("LEU", 130): "Qo 口袋疏水核心包埋残基",
    ("ILE", 147): "Qo 口袋疏水核心包埋残基",
    ("PHE", 275): "Qo 口袋疏水核心包埋残基",
    ("LEU", 275): "Qo 口袋疏水核心包埋残基",
}
# 向后兼容旧常量引用
_FUNGICIDE_MOTIFS = _CYTB_QOI_MOTIFS


@lru_cache(maxsize=64)
def _cached_cytb_pewy_check(resolved_path: str, mtime_ns: int, size: int) -> bool:
    """按文件指纹缓存受体序列是否真实包含细胞色素 b 保守 PEWY 基序的判定结果。"""
    path = Path(resolved_path)
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return False

    chain_residues: Dict[str, List[Tuple[Tuple[int, str], str]]] = defaultdict(list)
    seen_res: set[Tuple[str, int, str]] = set()
    for ln in lines:
        if ln.startswith("ENDMDL"):
            break
        if not ln.startswith("ATOM"):
            continue
        resn = ln[17:20].strip().upper()
        aa1 = _AA3_TO_1.get(resn)
        if not aa1:
            continue
        chain = ln[21:22].strip() or "A"
        try:
            resseq = int(ln[22:26].strip())
        except ValueError:
            continue
        icode = ln[26:27].strip()
        key = (chain, resseq, icode)
        if key in seen_res:
            continue
        seen_res.add(key)
        chain_residues[chain].append(((resseq, icode), aa1))

    for res_list in chain_residues.values():
        res_list.sort(key=lambda item: item[0])
        seq = "".join(aa1 for _, aa1 in res_list)
        if "PEWY" in seq:
            return True
    return False


def _receptor_has_cytb_pewy_motif(receptor_pdb_path: Optional[str | Path]) -> bool:
    """仅当提供的受体 PDB 序列真实包含细胞色素 b 保守 PEWY 四肽基序时返回 True。"""
    if not receptor_pdb_path:
        return False
    try:
        p = Path(receptor_pdb_path).resolve()
        if not p.is_file():
            return False
        st = p.stat()
        return _cached_cytb_pewy_check(str(p), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return False


def annotate_functional_pocket_motif(
    residue_id: str,
    resname: str,
    resnr: int,
    contact_role: str = "ligand_binding_only",
    *,
    receptor_pdb_path: Optional[str | Path] = None,
    interaction_types: Optional[Sequence[str]] = None,
    pocket_cofactors: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """为任意蛋白结合口袋残基提供受序列基序约束的特异热点及通用三维结构微环境功能注释。"""
    res_up = str(resname or "").strip().upper()
    key = (res_up, int(resnr))

    # 规则 A：仅当受体序列真实包含 CytB 保守 PEWY 基序时才启用 Qo 位点家族特异注释
    if _receptor_has_cytb_pewy_motif(receptor_pdb_path) and key in _CYTB_QOI_MOTIFS:
        note = _CYTB_QOI_MOTIFS[key]
        if key == ("HIS", 181) and contact_role == "inter_subunit_bridge":
            return f"{note}（跨链桥接）"
        return note

    # 规则 B：跨物种通用的三维微环境功能角色注释
    itype_set = {str(t or "").strip().lower() for t in (interaction_types or []) if t}
    has_polar_or_aromatic = bool(
        itype_set.intersection(
            {"hydrogen_bond", "salt_bridge", "pi_stacking", "pi_cation", "halogen_bond", "metal_complex"}
        )
    )
    if contact_role == "inter_subunit_bridge":
        if has_polar_or_aromatic:
            return "多亚基跨链界面核心桥接与配体协同锚定位点"
        return "多亚基复合体界面接触位点（建议配合组装验证）"

    if pocket_cofactors and res_up in {"HIS", "CYS", "MET", "ASP", "GLU", "TYR", "TRP", "PHE"}:
        if has_polar_or_aromatic:
            return "辅因子/催化微环境邻近关键配位或门控位点"

    if (
        "salt_bridge" in itype_set
        or "metal_complex" in itype_set
        or (
            "hydrogen_bond" in itype_set
            and res_up in {"ARG", "LYS", "ASP", "GLU", "HIS", "HID", "HIE", "HIP", "ASN", "GLN", "TYR", "SER", "THR"}
        )
    ):
        return "结合口袋极性氢键/静电定向锚定核心位点"

    if itype_set.intersection({"pi_stacking", "pi_cation"}) and res_up in {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}:
        return "结合口袋芳香族 π 堆积/构象门控核心位点"

    return None


def annotate_fungicide_target_motif(
    residue_id: str,
    resname: str,
    resnr: int,
    contact_role: str = "ligand_binding_only",
    *,
    receptor_pdb_path: Optional[str | Path] = None,
    interaction_types: Optional[Sequence[str]] = None,
    pocket_cofactors: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """兼容旧导出名：委托至受序列与三维微环境约束的通用口袋功能角色注释器。"""
    return annotate_functional_pocket_motif(
        residue_id,
        resname,
        resnr,
        contact_role=contact_role,
        receptor_pdb_path=receptor_pdb_path,
        interaction_types=interaction_types,
        pocket_cofactors=pocket_cofactors,
    )


def _parse_pdb_heavy_atoms(
    receptor_pdb_path: str | Path,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """解析受体 PDB 中的标准/蛋白重原子与头部模型关键字标记。"""
    path = Path(receptor_pdb_path)
    if not path.is_file():
        return False, []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return False, []

    has_pred_header = False
    atoms: List[Dict[str, Any]] = []
    seen_model = False

    for ln in lines:
        if ln.startswith(("HEADER", "TITLE", "REMARK", "COMPND", "MODEL")):
            upper_ln = ln.upper()
            if any(kw in upper_ln for kw in _PREDICTED_KEYWORDS):
                has_pred_header = True
            if ln.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
            continue
        if ln.startswith("ENDMDL") and seen_model:
            break
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue

        alt = ln[16:17]
        if alt not in (" ", "", "A", "1"):
            continue
        resname = ln[17:20].strip().upper()
        atom_name = ln[12:16].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not elem:
            alpha = "".join(ch for ch in atom_name if ch.isalpha()).upper()
            elem = alpha[:2] if alpha[:2] in _METALS or alpha[:2] in {"CL", "BR"} else alpha[:1]
        if elem == "H" or (not elem and atom_name.startswith("H")):
            continue

        chain = ln[21:22].strip() or "A"
        icode = ln[26:27].strip()
        try:
            resnr = int(ln[22:26].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        bfactor: Optional[float] = None
        if len(ln) >= 66:
            btxt = ln[60:66].strip()
            if btxt:
                try:
                    bfactor = float(btxt)
                except ValueError:
                    bfactor = None

        is_protein = ln.startswith("ATOM  ") and resname in _STANDARD_AA
        rid = f"{chain}:{resname}{resnr}{icode}"
        atoms.append({
            "rid": rid,
            "chain": chain,
            "resname": resname,
            "resnr": resnr,
            "icode": icode,
            "atom_name": atom_name,
            "elem": elem,
            "xyz": (x, y, z),
            "bfactor": bfactor,
            "is_protein": is_protein,
            "is_het": ln.startswith("HETATM"),
        })

    return has_pred_header, atoms


def _extract_ligand_heavy_coords(ligand_sdf_block: Optional[str]) -> Optional[np.ndarray]:
    """从 SDF 文本中提取第一个分子构象的重原子 3D 坐标。"""
    if not ligand_sdf_block:
        return None
    try:
        from rdkit import Chem

        mol = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=True, sanitize=False)
        if mol is None or mol.GetNumConformers() == 0:
            return None
        conf = mol.GetConformer()
        pts = [
            list(conf.GetAtomPosition(i))
            for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ]
        if not pts:
            return None
        return np.asarray(pts, dtype=float)
    except Exception:
        return None


def _compute_interchain_interface(
    protein_atoms: List[Dict[str, Any]],
    interface_cutoff_A: float = 5.0,
) -> Dict[str, Dict[str, Any]]:
    """使用 3D 空间网格在 O(N) 时间内识别多亚基复合体跨链接触残基。"""
    chains = {a["chain"] for a in protein_atoms}
    if len(chains) < 2:
        return {}

    cutoff = float(interface_cutoff_A)
    cutoff_sq = cutoff * cutoff
    cell_size = max(cutoff, 1.0)
    grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)

    for idx, atom in enumerate(protein_atoms):
        x, y, z = atom["xyz"]
        key = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)), int(math.floor(z / cell_size)))
        grid[key].append(idx)

    per_res: Dict[str, Dict[str, Any]] = {}
    for key, indices in grid.items():
        kx, ky, kz = key
        neighbor_indices: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = grid.get((kx + dx, ky + dy, kz + dz))
                    if bucket:
                        neighbor_indices.extend(bucket)

        for i in indices:
            ai = protein_atoms[i]
            xi, yi, zi = ai["xyz"]
            ci = ai["chain"]
            ri = ai["rid"]
            for j in neighbor_indices:
                aj = protein_atoms[j]
                if aj["chain"] == ci:
                    continue
                dx = xi - aj["xyz"][0]
                dy = yi - aj["xyz"][1]
                dz = zi - aj["xyz"][2]
                dsq = dx * dx + dy * dy + dz * dz
                if dsq <= cutoff_sq:
                    dist = math.sqrt(dsq)
                    rec = per_res.setdefault(ri, {
                        "residue_id": ri,
                        "chain": ci,
                        "resname": ai["resname"],
                        "resnr": ai["resnr"],
                        "partner_chains": set(),
                        "partner_residues": set(),
                        "min_interchain_distance_A": dist,
                    })
                    rec["partner_chains"].add(aj["chain"])
                    rec["partner_residues"].add(aj["rid"])
                    if dist < rec["min_interchain_distance_A"]:
                        rec["min_interchain_distance_A"] = dist

    formatted: Dict[str, Dict[str, Any]] = {}
    for rid, rec in sorted(per_res.items()):
        formatted[rid] = {
            "residue_id": rec["residue_id"],
            "chain": rec["chain"],
            "resname": rec["resname"],
            "resnr": rec["resnr"],
            "partner_chains": sorted(rec["partner_chains"]),
            "partner_residues": sorted(rec["partner_residues"])[:8],
            "min_interchain_distance_A": round(float(rec["min_interchain_distance_A"]), 2),
        }
    return formatted


def _classify_plddt(
    protein_atoms: List[Dict[str, Any]],
    has_pred_header: bool,
) -> Tuple[str, str, str, Dict[str, float]]:
    """结合模型头注释、残基内方差及 CA-末端反向梯度识别预测模型 pLDDT。"""
    bfs = [a["bfactor"] for a in protein_atoms if a["bfactor"] is not None]
    if not bfs:
        return "experimental_or_uniform", "none", "none", {}

    bf_min = min(bfs)
    bf_max = max(bfs)
    bf_mean = sum(bfs) / len(bfs)
    bf_range = bf_max - bf_min

    # 判断是否为 0-1 归一化尺度
    is_unit_scale = (bf_max <= 1.05 and bf_mean <= 1.0 and bf_range >= 0.03)
    scale_factor = 100.0 if is_unit_scale else 1.0
    plddt_scale = "0-1_normalized" if is_unit_scale else "0-100"

    by_res_atoms: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for a in protein_atoms:
        if a["bfactor"] is not None:
            by_res_atoms[a["rid"]].append(a)

    stds: List[float] = []
    ca_minus_dist_list: List[float] = []
    for atoms_in_res in by_res_atoms.values():
        vals = [float(a["bfactor"]) * scale_factor for a in atoms_in_res]
        if len(atoms_in_res) >= 3:
            stds.append(statistics.pstdev(vals))
        ca_vals = [float(a["bfactor"]) * scale_factor for a in atoms_in_res if a["atom_name"] == "CA"]
        dist_vals = [
            float(a["bfactor"]) * scale_factor
            for a in atoms_in_res
            if a["atom_name"] not in (_BACKBONE_ATOMS | {"CB"})
        ]
        if ca_vals and dist_vals:
            ca_minus_dist_list.append(ca_vals[0] - max(dist_vals))

    frac_zero_std = (sum(s < 1e-3 for s in stds) / len(stds)) if stds else 0.0
    mean_ca_minus_dist = (sum(ca_minus_dist_list) / len(ca_minus_dist_list)) if ca_minus_dist_list else 0.0
    frac_ca_gt_dist = (sum(d > 0.0 for d in ca_minus_dist_list) / len(ca_minus_dist_list)) if ca_minus_dist_list else 0.0

    # 判定规则（物理+统计双重约束，避免将普通 X-ray 晶体 B-factor 误识别为 pLDDT）：
    in_plddt_bounds = (bf_min >= -0.01) and (bf_max * scale_factor <= 100.5)
    significant_variation = (bf_range * scale_factor) >= 3.0

    granularity = "none"
    is_predicted = False
    if has_pred_header and in_plddt_bounds:
        is_predicted = True
        granularity = "per_residue" if frac_zero_std >= 0.85 else ("per_atom" if stds else "header_only")
    elif in_plddt_bounds and significant_variation and stds and frac_zero_std >= 0.85:
        # 典型 AF2 / ColabFold / ESMFold / Boltz 逐残基 pLDDT
        is_predicted = True
        granularity = "per_residue"
    elif (
        in_plddt_bounds
        and significant_variation
        and len(ca_minus_dist_list) >= 5
        and (bf_mean * scale_factor) >= 50.0
        and frac_ca_gt_dist >= 0.65
        and mean_ca_minus_dist > 0.5
    ):
        # 典型 AF3 / Protenix / 全原子置信度模型：主链 CA 置信度高于远端侧链，均值高且在 0-100 内
        is_predicted = True
        granularity = "per_atom"

    if not is_predicted:
        return "experimental_or_uniform", "none", "none", {}

    per_residue_plddt: Dict[str, float] = {}
    for rid, atoms_in_res in by_res_atoms.items():
        if granularity == "per_atom":
            ca_vals = [float(a["bfactor"]) * scale_factor for a in atoms_in_res if a["atom_name"] == "CA"]
            all_vals = [float(a["bfactor"]) * scale_factor for a in atoms_in_res]
            score = ca_vals[0] if ca_vals else (sum(all_vals) / len(all_vals))
        else:
            all_vals = [float(a["bfactor"]) * scale_factor for a in atoms_in_res]
            score = sum(all_vals) / len(all_vals)
        per_residue_plddt[rid] = round(score, 2)

    return "predicted_model", granularity, plddt_scale, per_residue_plddt


def profile_receptor_structure_and_complex(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: Optional[str] = None,
    pocket_center: Optional[Sequence[float]] = None,
    pocket_radius_A: float = 10.0,
    interface_cutoff_A: float = 5.0,
) -> Dict[str, Any]:
    """诊断受体的预测置信度 (pLDDT)、多亚基复合体特征及跨链结合口袋属性。"""
    has_pred_header, all_atoms = _parse_pdb_heavy_atoms(receptor_pdb_path)
    protein_atoms = [a for a in all_atoms if a["is_protein"]]
    if not protein_atoms:
        # 回退：若部分非标准命名原子未匹配 _STANDARD_AA，仍保留 ATOM 行
        protein_atoms = [a for a in all_atoms if not a["is_het"]]

    chain_ids = sorted({a["chain"] for a in protein_atoms})
    is_multichain = len(chain_ids) >= 2

    src_type, granularity, plddt_scale, per_residue_plddt = _classify_plddt(
        protein_atoms, has_pred_header
    )
    global_mean_plddt: Optional[float] = None
    if per_residue_plddt:
        global_mean_plddt = round(sum(per_residue_plddt.values()) / len(per_residue_plddt), 2)

    inter_chain_interface = (
        _compute_interchain_interface(protein_atoms, interface_cutoff_A=interface_cutoff_A)
        if is_multichain else {}
    )

    # 口袋附近残基定位
    lig_coords = _extract_ligand_heavy_coords(ligand_sdf_block)
    center_arr: Optional[np.ndarray] = None
    if pocket_center is not None and len(pocket_center) == 3:
        try:
            center_arr = np.asarray([float(v) for v in pocket_center], dtype=float)
        except (TypeError, ValueError):
            center_arr = None

    by_res_xyz: Dict[str, Tuple[str, np.ndarray]] = {}
    res_pts: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    res_chain: Dict[str, str] = {}
    for a in protein_atoms:
        res_pts[a["rid"]].append(a["xyz"])
        res_chain[a["rid"]] = a["chain"]
    for rid, pts in res_pts.items():
        by_res_xyz[rid] = (res_chain[rid], np.asarray(pts, dtype=float))

    pocket_plddt_rids: List[str] = []
    contacted_chain_counts: Dict[str, int] = {}
    contact_cutoff_A = 5.0 if lig_coords is not None else 8.0
    plddt_cutoff_A = 8.0 if lig_coords is not None else float(pocket_radius_A)

    for rid, (ch, arr) in by_res_xyz.items():
        if lig_coords is not None:
            diff = arr[:, None, :] - lig_coords[None, :, :]
            d_min = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        elif center_arr is not None:
            diff = arr - center_arr[None, :]
            d_min = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        else:
            continue

        if d_min <= plddt_cutoff_A:
            pocket_plddt_rids.append(rid)
        if d_min <= contact_cutoff_A:
            contacted_chain_counts[ch] = contacted_chain_counts.get(ch, 0) + 1

    pocket_mean_plddt: Optional[float] = None
    low_plddt_pocket_residues: List[str] = []
    if src_type == "predicted_model":
        pocket_scores = [per_residue_plddt[r] for r in pocket_plddt_rids if r in per_residue_plddt]
        if pocket_scores:
            pocket_mean_plddt = round(sum(pocket_scores) / len(pocket_scores), 2)
        elif global_mean_plddt is not None:
            pocket_mean_plddt = global_mean_plddt
        low_plddt_pocket_residues = sorted(
            r for r in pocket_plddt_rids
            if r in per_residue_plddt and per_residue_plddt[r] < 65.0
        )

        ref_score = pocket_mean_plddt if pocket_mean_plddt is not None else (global_mean_plddt or 0.0)
        if ref_score >= 85.0:
            pocket_confidence_tier = "very_high"
        elif ref_score >= 70.0:
            pocket_confidence_tier = "confident"
        elif ref_score >= 50.0:
            pocket_confidence_tier = "low_loop_caution"
        else:
            pocket_confidence_tier = "disordered_unreliable"
    else:
        pocket_confidence_tier = "experimental"

    contacted_chains = sorted(contacted_chain_counts.keys())
    is_interfacial_pocket = is_multichain and len(contacted_chains) >= 2

    # 扫描口袋内的辅因子/金属中心与保留结晶水（覆盖血红素/铁硫簇/金属离子等特殊催化微环境）
    pocket_cofactors_set: set[str] = set()
    preserved_water_rids: set[str] = set()
    has_metal_or_heme = False
    for a in all_atoms:
        if not a["is_het"] and a["elem"] not in _METALS:
            continue
        pt = np.asarray(a["xyz"], dtype=float)
        if lig_coords is not None:
            d_min = float(np.sqrt(np.min(np.sum((lig_coords - pt[None, :]) ** 2, axis=-1))))
        elif center_arr is not None:
            d_min = float(np.sqrt(np.sum((pt - center_arr) ** 2)))
        else:
            continue

        rn = a["resname"]
        if rn in _WATER_RESNAMES:
            if d_min <= 6.0:
                preserved_water_rids.add(a["rid"])
        elif d_min <= 8.5 and (rn in _COFACTOR_RESNAMES or a["elem"] in _METALS):
            pocket_cofactors_set.add(a["rid"])
            if a["elem"] in _METALS or rn in {"HEM", "HEC", "HEA", "HEB", "FES", "SF4", "F3S"}:
                has_metal_or_heme = True

    pocket_cofactors = sorted(pocket_cofactors_set)
    preserved_pocket_waters_count = len(preserved_water_rids)

    if is_interfacial_pocket:
        chains_text = "、".join(contacted_chains)
        complex_interp = (
            f"配体结合于多亚基复合体的跨链界面口袋（涉及链 {chains_text}），"
            "界面残基突变需区分直接配体失活与亚基解聚效应"
        )
    elif is_multichain:
        chains_text = "、".join(contacted_chains or chain_ids[:1])
        complex_interp = (
            f"受体为多亚基复合体（共 {len(chain_ids)} 条链：{', '.join(chain_ids)}），"
            f"当前配体主要结合于单链（{chains_text}）非界面区域，阴性对照已自动避开跨链接触界面"
        )
    else:
        complex_interp = "单体蛋白受体结构，已启用结构来源与口袋局部几何置信度评估"

    return {
        "schema_version": "1.0",
        "structure_source_type": src_type,
        "confidence_granularity": granularity,
        "plddt_scale": plddt_scale,
        "global_mean_plddt": global_mean_plddt,
        "pocket_mean_plddt": pocket_mean_plddt,
        "pocket_confidence_tier": pocket_confidence_tier,
        "low_plddt_pocket_residues": low_plddt_pocket_residues,
        "per_residue_plddt": per_residue_plddt,
        "chain_ids": chain_ids,
        "is_multichain_complex": is_multichain,
        "inter_chain_interface_residues": inter_chain_interface,
        "n_interface_residues": len(inter_chain_interface),
        "contacted_chains": contacted_chains,
        "chain_contact_counts": contacted_chain_counts,
        "is_interfacial_pocket": is_interfacial_pocket,
        "pocket_cofactors": pocket_cofactors,
        "preserved_pocket_waters_count": preserved_pocket_waters_count,
        "has_metal_or_heme_cofactor": has_metal_or_heme,
        "complex_pocket_interpretation": complex_interp,
    }


def _receptor_polar_role(resname: str, atom_name: str, elem: str) -> Tuple[bool, bool]:
    """返回受体极性原子的 (is_donor, is_acceptor) 氢键化学角色。"""
    res = str(resname or "").strip().upper()
    aname = str(atom_name or "").strip().upper()
    el = str(elem or "").strip().upper()
    if el in _METALS:
        return True, False
    if aname in {"O", "OXT"}:
        return False, True
    if aname == "N":
        return (res != "PRO"), False

    table: Dict[Tuple[str, str], Tuple[bool, bool]] = {
        ("ASP", "OD1"): (False, True),
        ("ASP", "OD2"): (False, True),
        ("GLU", "OE1"): (False, True),
        ("GLU", "OE2"): (False, True),
        ("ASN", "OD1"): (False, True),
        ("ASN", "ND2"): (True, False),
        ("GLN", "OE1"): (False, True),
        ("GLN", "NE2"): (True, False),
        ("ARG", "NE"): (True, False),
        ("ARG", "NH1"): (True, False),
        ("ARG", "NH2"): (True, False),
        ("LYS", "NZ"): (True, False),
        ("TRP", "NE1"): (True, False),
        ("SER", "OG"): (True, True),
        ("THR", "OG1"): (True, True),
        ("TYR", "OH"): (True, True),
        ("HIS", "ND1"): (True, True),
        ("HIS", "NE2"): (True, True),
        ("HID", "ND1"): (True, True),
        ("HID", "NE2"): (False, True),
        ("HIE", "ND1"): (False, True),
        ("HIE", "NE2"): (True, True),
        ("HIP", "ND1"): (True, False),
        ("HIP", "NE2"): (True, False),
        ("CYS", "SG"): (True, True),
    }
    if (res, aname) in table:
        return table[(res, aname)]
    if res in _WATER_RESNAMES and el == "O":
        return True, True
    if el == "N":
        return True, False
    if el in {"O", "S"}:
        return False, True
    return True, True


def compute_crystal_interaction_quality(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    plip_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """评估复合物结合态的极性网络满足度（供受体角色互补+方向角校验，异常 fail-closed）。"""
    _unknown_payload = {
        "buried_polar_total": 0,
        "buried_polar_satisfied": 0,
        "unsatisfied_buried_polar_count": 0,
        "satisfied_polar_fraction": 0.0,
        "specific_polar_contacts": 0,
        "potential_water_bridge_residues": [],
        "water_mediated_satisfied_count": 0,
        "metal_coordination_contacts": 0,
        "repulsive_polar_pair_count": 0,
        "crystal_quality_score": 0.0,
        "quality_tier": "unknown",
    }
    _, all_atoms = _parse_pdb_heavy_atoms(receptor_pdb_path)
    if not all_atoms or not ligand_sdf_block:
        return dict(_unknown_payload)

    try:
        from rdkit import Chem

        mol = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=True, sanitize=False)
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError("invalid ligand")
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        conf = mol.GetConformer()
    except Exception:
        return dict(_unknown_payload)

    rec_coords = np.asarray([a["xyz"] for a in all_atoms], dtype=float)
    rec_polar_atoms = [a for a in all_atoms if a["elem"] in _POLAR_ELEMENTS]
    rec_polar_coords = (
        np.asarray([a["xyz"] for a in rec_polar_atoms], dtype=float)
        if rec_polar_atoms else np.zeros((0, 3), dtype=float)
    )
    rec_polar_roles = [
        _receptor_polar_role(a["resname"], a["atom_name"], a["elem"])
        for a in rec_polar_atoms
    ]
    rec_no_atoms = [a for a in all_atoms if a["elem"] in {"N", "O"}]
    rec_no_coords = (
        np.asarray([a["xyz"] for a in rec_no_atoms], dtype=float)
        if rec_no_atoms else np.zeros((0, 3), dtype=float)
    )
    rec_metal_coords = np.asarray(
        [a["xyz"] for a in all_atoms if a["elem"] in _METALS], dtype=float
    ) if any(a["elem"] in _METALS for a in all_atoms) else np.zeros((0, 3), dtype=float)

    lig_coords_all = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ],
        dtype=float,
    ) if mol.GetNumAtoms() > 0 else np.zeros((0, 3), dtype=float)

    buried_polar_total = 0
    buried_polar_satisfied = 0
    unsatisfied_polar = 0
    water_mediated_satisfied = 0
    repulsive_polar_pair_count = 0
    potential_water_bridge_rids: set[str] = set()
    metal_coord_contacts = 0

    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        sym = atom.GetSymbol().upper()
        if sym not in {"N", "O", "S"}:
            continue
        pos = conf.GetAtomPosition(idx)
        pt = np.asarray([pos.x, pos.y, pos.z], dtype=float)

        if len(rec_metal_coords) > 0:
            d_met = np.sqrt(np.sum((rec_metal_coords - pt[None, :]) ** 2, axis=-1))
            metal_coord_contacts += int(np.sum((d_met >= 1.85) & (d_met <= 2.90)))

        if sym not in {"N", "O"}:
            continue

        try:
            lig_is_donor = (atom.GetTotalNumHs(includeNeighbors=True) > 0) or (atom.GetFormalCharge() > 0)
        except Exception:
            lig_is_donor = (sym == "N")
        lig_is_acceptor = (sym == "O") or (sym == "N" and atom.GetFormalCharge() <= 0)

        # 提取重原子邻接键向量用于极性方向角检验
        nbr_pts = []
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() > 1:
                np_pos = conf.GetAtomPosition(nbr.GetIdx())
                nbr_pts.append(np.asarray([np_pos.x, np_pos.y, np_pos.z], dtype=float))

        # 检测隐式桥接水候选位点：N/O 间距 3.95-5.60 Å 且中点 1.6 Å 内无重原子碰撞
        if len(rec_no_coords) > 0:
            d_no = np.sqrt(np.sum((rec_no_coords - pt[None, :]) ** 2, axis=-1))
            cand_indices = np.where((d_no >= 3.95) & (d_no <= 5.60))[0]
            atom_has_water_bridge = False
            for r_idx in cand_indices:
                rec_a = rec_no_atoms[int(r_idx)]
                rec_don, rec_acc = _receptor_polar_role(rec_a["resname"], rec_a["atom_name"], rec_a["elem"])
                if not ((lig_is_donor and rec_acc) or (lig_is_acceptor and rec_don)):
                    continue
                rpt = rec_no_coords[r_idx]
                mid = 0.5 * (pt + rpt)
                d_rec_mid = float(np.min(np.sqrt(np.sum((rec_coords - mid[None, :]) ** 2, axis=-1))))
                if d_rec_mid < 1.6:
                    continue
                if len(lig_coords_all) > 0:
                    d_lig_mid = float(np.min(np.sqrt(np.sum((lig_coords_all - mid[None, :]) ** 2, axis=-1))))
                    if d_lig_mid < 1.6:
                        continue
                potential_water_bridge_rids.add(rec_a["rid"])
                atom_has_water_bridge = True
        else:
            atom_has_water_bridge = False

        d_all = np.sqrt(np.sum((rec_coords - pt[None, :]) ** 2, axis=-1))
        n_neighbors_45 = int(np.sum(d_all <= 4.5))
        if n_neighbors_45 < 6:
            # 溶剂暴露极性原子不计为深埋未满足惩罚
            continue

        buried_polar_total += 1
        has_polar_partner = False
        min_comp_dist = 999.0
        min_noncomp_dist = 999.0
        if len(rec_polar_coords) > 0:
            d_pol = np.sqrt(np.sum((rec_polar_coords - pt[None, :]) ** 2, axis=-1))
            near_indices = np.where(d_pol <= 3.85)[0]
            for r_idx in near_indices:
                dist_r = float(d_pol[r_idx])
                rpt = rec_polar_coords[r_idx]
                rec_a = rec_polar_atoms[int(r_idx)]
                rec_don, rec_acc = rec_polar_roles[r_idx]
                complementary = (lig_is_donor and rec_acc) or (lig_is_acceptor and rec_don)
                if not complementary:
                    # 仅统计刚性同性静电碰撞（排除两性极性基团与水分子）
                    is_rigid_like_charge = (
                        not (rec_don and rec_acc)
                        and (rec_a["resname"] not in _WATER_RESNAMES)
                        and (
                            (lig_is_donor and not lig_is_acceptor and rec_don and not rec_acc)
                            or (lig_is_acceptor and not lig_is_donor and rec_acc and not rec_don)
                        )
                    )
                    if is_rigid_like_charge and dist_r <= 3.15:
                        min_noncomp_dist = min(min_noncomp_dist, dist_r)
                    continue
                # 校验邻接原子–极性原子–受体极性原子方向角
                angle_ok = True
                if nbr_pts:
                    angle_ok = False
                    v2 = rpt - pt
                    n2 = float(np.linalg.norm(v2))
                    if n2 > 1e-6:
                        for npt in nbr_pts:
                            v1 = npt - pt
                            n1 = float(np.linalg.norm(v1))
                            if n1 > 1e-6:
                                cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
                                deg = math.degrees(math.acos(cos_t))
                                if deg >= 90.0 or (dist_r <= 3.25 and deg >= 85.0):
                                    angle_ok = True
                                    break
                if angle_ok:
                    has_polar_partner = True
                    min_comp_dist = min(min_comp_dist, dist_r)
        if has_polar_partner:
            buried_polar_satisfied += 1
        else:
            unsatisfied_polar += 1
            if atom_has_water_bridge:
                water_mediated_satisfied += 1
            # 既无直接互补伙伴、又无水桥补偿，且在 3.15 Å 内存在近距刚性同性排斥才计数
            if (
                not atom_has_water_bridge
                and min_noncomp_dist <= 3.15
                and min_noncomp_dist < min_comp_dist
            ):
                repulsive_polar_pair_count += 1

    ps = plip_summary or {}
    inter_dict = ps.get("interactions") if isinstance(ps.get("interactions"), dict) else ps
    sum_dict = ps.get("summary") if isinstance(ps.get("summary"), dict) else ps
    specific_polar_contacts = int(
        len(inter_dict.get("hydrogen_bonds") or [])
        + len(inter_dict.get("salt_bridges") or [])
        + len(inter_dict.get("pi_cation") or [])
        + len(inter_dict.get("halogen_bonds") or [])
        + len(inter_dict.get("metal_complexes") or [])
        + len(inter_dict.get("water_bridges") or [])
    )
    if specific_polar_contacts == 0:
        specific_polar_contacts = int(
            (sum_dict.get("num_hbonds") or 0)
            + (sum_dict.get("num_salt_bridges") or 0)
            + (sum_dict.get("num_pi_cation") or 0)
            + (sum_dict.get("num_halogen_bonds") or 0)
            + (sum_dict.get("num_metal_complexes") or 0)
            + (sum_dict.get("num_water_bridges") or 0)
        )

    satisfied_frac = (
        buried_polar_satisfied / buried_polar_total
        if buried_polar_total > 0 else 1.0
    )
    has_direct_polar_anchor = (buried_polar_satisfied > 0 or specific_polar_contacts > 0 or metal_coord_contacts > 0)
    water_credit = (0.75 * water_mediated_satisfied) if has_direct_polar_anchor else 0.0
    effective_satisfied_frac = (
        min(1.0, (buried_polar_satisfied + water_credit) / buried_polar_total)
        if buried_polar_total > 0 else 1.0
    )
    uncompensated_unsat = (
        max(0, unsatisfied_polar - water_mediated_satisfied)
        if has_direct_polar_anchor else unsatisfied_polar
    )

    polar_density_term = min(1.0, (specific_polar_contacts + metal_coord_contacts) / 4.0)
    crystal_score = max(0.0, min(1.0, 0.6 * effective_satisfied_frac + 0.4 * polar_density_term))

    if (
        (uncompensated_unsat >= 2 and effective_satisfied_frac < 0.65)
        or (unsatisfied_polar >= 2 and satisfied_frac < 0.60 and repulsive_polar_pair_count >= 1)
        or repulsive_polar_pair_count >= 2
    ):
        tier = "buried_polar_penalty"
    elif effective_satisfied_frac >= 0.75 and repulsive_polar_pair_count == 0 and (specific_polar_contacts + metal_coord_contacts) >= 1:
        tier = "crystal_grade"
    elif effective_satisfied_frac >= 0.75 and (specific_polar_contacts + metal_coord_contacts) == 0:
        tier = "polar_satisfied_hydrophobic"
    else:
        tier = "acceptable"

    return {
        "buried_polar_total": buried_polar_total,
        "buried_polar_satisfied": buried_polar_satisfied,
        "unsatisfied_buried_polar_count": unsatisfied_polar,
        "satisfied_polar_fraction": round(float(satisfied_frac), 3),
        "specific_polar_contacts": specific_polar_contacts,
        "potential_water_bridge_residues": sorted(potential_water_bridge_rids)[:6],
        "water_mediated_satisfied_count": water_mediated_satisfied,
        "metal_coordination_contacts": metal_coord_contacts,
        "repulsive_polar_pair_count": repulsive_polar_pair_count,
        "crystal_quality_score": round(float(crystal_score), 3),
        "quality_tier": tier,
    }
