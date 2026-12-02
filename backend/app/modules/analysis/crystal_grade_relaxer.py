# -*- coding: utf-8 -*-
"""受控口袋诱导契合弛豫器（面向预测结构/Apo受体的晶体级互作解析）。

核心设计原则：
1. 严守主链骨架与非口袋区域不动（backbone RMSD <= 0.15 A）；
2. 配体仅允许局部微调适应（ligand RMSD drift <= 1.0 A），绝不篡改整体结合位点；
3. 仅松弛距配体 6.0 A 内的口袋侧链二面角与局部氢键对准，消除预测侧链导致的
   微碰撞（< 2.2 A）并恢复因侧链偏移 0.3–1.2 A 而漏检的晶体级氢键/盐桥/π作用；
4. 自动执行 OpenMM + SMIRNOFF 局部诱导契合最小化，并在含辅因子/截断链或
   极简体系时无缝切换至基于 χ 角旋转的局部极性侧链精准对准（Rotamer Snap）。
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
_LIG_POLAR_ATOMIC_NUMS = {7, 8, 9, 16, 17, 35}  # N, O, F, S, Cl, Br
_LIG_HB_ATOMIC_NUMS = {7, 8}  # 主要氢键极性原子 N/O
_PROT_POLAR_ELEMENTS = {"N", "O", "S"}

# 各标准残基可绕单键旋转的侧链 χ 角定义: [(轴原子1, 轴原子2, 跟随旋转重原子集合), ...]
_CHI_ROTATIONS: Dict[str, List[Tuple[str, str, Tuple[str, ...]]]] = {
    "SER": [("CA", "CB", ("OG",))],
    "THR": [("CA", "CB", ("OG1", "CG2"))],
    "CYS": [("CA", "CB", ("SG",))],
    "VAL": [("CA", "CB", ("CG1", "CG2"))],
    "LEU": [
        ("CA", "CB", ("CG", "CD1", "CD2")),
        ("CB", "CG", ("CD1", "CD2")),
    ],
    "ILE": [
        ("CA", "CB", ("CG1", "CG2", "CD1")),
        ("CB", "CG1", ("CD1",)),
    ],
    "MET": [
        ("CA", "CB", ("CG", "SD", "CE")),
        ("CB", "CG", ("SD", "CE")),
        ("CG", "SD", ("CE",)),
    ],
    "PHE": [
        ("CA", "CB", ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")),
        ("CB", "CG", ("CD1", "CD2", "CE1", "CE2", "CZ")),
    ],
    "TYR": [
        ("CA", "CB", ("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH")),
        ("CB", "CG", ("CD1", "CD2", "CE1", "CE2", "CZ", "OH")),
    ],
    "TRP": [
        ("CA", "CB", ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
        ("CB", "CG", ("CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")),
    ],
    "HIS": [
        ("CA", "CB", ("CG", "ND1", "CD2", "CE1", "NE2")),
        ("CB", "CG", ("ND1", "CD2", "CE1", "NE2")),
    ],
    "HID": [
        ("CA", "CB", ("CG", "ND1", "CD2", "CE1", "NE2")),
        ("CB", "CG", ("ND1", "CD2", "CE1", "NE2")),
    ],
    "HIE": [
        ("CA", "CB", ("CG", "ND1", "CD2", "CE1", "NE2")),
        ("CB", "CG", ("ND1", "CD2", "CE1", "NE2")),
    ],
    "HIP": [
        ("CA", "CB", ("CG", "ND1", "CD2", "CE1", "NE2")),
        ("CB", "CG", ("ND1", "CD2", "CE1", "NE2")),
    ],
    "ASP": [
        ("CA", "CB", ("CG", "OD1", "OD2")),
        ("CB", "CG", ("OD1", "OD2")),
    ],
    "ASN": [
        ("CA", "CB", ("CG", "OD1", "ND2")),
        ("CB", "CG", ("OD1", "ND2")),
    ],
    "GLU": [
        ("CA", "CB", ("CG", "CD", "OE1", "OE2")),
        ("CB", "CG", ("CD", "OE1", "OE2")),
        ("CG", "CD", ("OE1", "OE2")),
    ],
    "GLN": [
        ("CA", "CB", ("CG", "CD", "OE1", "NE2")),
        ("CB", "CG", ("CD", "OE1", "NE2")),
        ("CG", "CD", ("OE1", "NE2")),
    ],
    "LYS": [
        ("CA", "CB", ("CG", "CD", "CE", "NZ")),
        ("CB", "CG", ("CD", "CE", "NZ")),
        ("CG", "CD", ("CE", "NZ")),
        ("CD", "CE", ("NZ",)),
    ],
    "ARG": [
        ("CA", "CB", ("CG", "CD", "NE", "CZ", "NH1", "NH2")),
        ("CB", "CG", ("CD", "NE", "CZ", "NH1", "NH2")),
        ("CG", "CD", ("NE", "CZ", "NH1", "NH2")),
        ("CD", "NE", ("CZ", "NH1", "NH2")),
    ],
}

_PLIP_KEYS = (
    ("hydrogen_bonds", "hydrogen_bond"),
    ("salt_bridges", "salt_bridge"),
    ("pi_cation", "pi_cation"),
    ("pi_stacking", "pi_stacking"),
    ("halogen_bonds", "halogen_bond"),
    ("hydrophobic_contacts", "hydrophobic"),
)


def _rodrigues_rotate(pts: np.ndarray, origin: np.ndarray, axis_vec: np.ndarray, deg: float) -> np.ndarray:
    """使用 Rodrigues 旋转公式绕指定键轴旋转一组三维坐标。"""
    norm = float(np.linalg.norm(axis_vec))
    if norm < 1e-8 or abs(deg) < 1e-6:
        return pts.copy()
    k = axis_vec / norm
    rad = math.radians(deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)
    rel = pts - origin[None, :]
    cross = np.cross(k[None, :], rel)
    dot = np.sum(rel * k[None, :], axis=-1, keepdims=True)
    rot = rel * cos_t + cross * sin_t + k[None, :] * dot * (1.0 - cos_t)
    return rot + origin[None, :]


def _parse_pdb_lines_for_relax(
    pdb_path: Path,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    records: List[Dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        atom_name = ln[12:16].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not elem:
            alpha = "".join(c for c in atom_name if c.isalpha()).upper()
            elem = alpha[:2] if alpha[:2] in {"CL", "BR", "FE", "ZN", "MG", "MN", "CU", "CA"} else alpha[:1]
        if elem == "H" or (not elem and atom_name.startswith("H")):
            continue
        alt = ln[16:17]
        if alt not in (" ", "", "A", "1"):
            continue
        resname = ln[17:20].strip().upper()
        chain = ln[21:22].strip() or "A"
        icode = ln[26:27].strip()
        try:
            resnr = int(ln[22:26].strip())
            xyz = np.asarray([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        records.append({
            "line_idx": idx,
            "is_het": ln.startswith("HETATM"),
            "atom_name": atom_name,
            "elem": elem,
            "resname": resname,
            "chain": chain,
            "resnr": resnr,
            "icode": icode,
            "res_key": (chain, resnr, icode, resname),
            "rid": f"{chain}:{resname}{resnr}{icode}",
            "xyz": xyz,
            "is_backbone": (atom_name in _BACKBONE_ATOMS),
        })
    return lines, records


def _write_updated_pdb_coords(
    lines: List[str],
    records: List[Dict[str, Any]],
    updated_xyz: Dict[int, np.ndarray],
    out_path: Path,
) -> None:
    """原地更新重原子坐标，严格保持 PDB 80 列格式及 B-factor/元素列一字节不乱。"""
    new_lines = list(lines)
    for rec in records:
        line_idx = rec["line_idx"]
        if line_idx in updated_xyz:
            x, y, z = [float(v) for v in updated_xyz[line_idx]]
            old = new_lines[line_idx]
            coord_str = f"{x:8.3f}{y:8.3f}{z:8.3f}"
            new_lines[line_idx] = old[:30] + coord_str + old[54:]
    out_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _min_ligand_receptor_dist(
    records: List[Dict[str, Any]],
    lig_pts: np.ndarray,
    updated_xyz: Optional[Dict[int, np.ndarray]] = None,
) -> Optional[float]:
    if not records or len(lig_pts) == 0:
        return None
    pts = np.asarray(
        [
            updated_xyz.get(r["line_idx"], r["xyz"]) if updated_xyz else r["xyz"]
            for r in records
        ],
        dtype=float,
    )
    diff = pts[:, None, :] - lig_pts[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def _try_openmm_local_relax(
    receptor_pdb_path: Path,
    ligand_sdf_block: str,
    out_pdb_path: Path,
    per_residue_plddt: Optional[Dict[str, float]] = None,
    pocket_radius_A: float = 6.0,
    max_iterations: int = 120,
) -> Optional[Tuple[str, str, float]]:
    """使用 OpenMM + Amber14 + SMIRNOFF 进行严格主链固定、口袋侧链可控最小化。"""
    try:
        from rdkit import Chem
        import openmm
        from openmm import CustomExternalForce, LocalEnergyMinimizer, Platform, Vec3
        from openmm.app import ForceField, Modeller, NoCutoff
        from openmm.unit import Quantity, nanometer
        from openff.toolkit import Molecule as OFFMolecule
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator
        from pdbfixer import PDBFixer
    except Exception:
        return None

    lines, records = _parse_pdb_lines_for_relax(receptor_pdb_path)
    # 含 HETATM 金属/辅因子时交给更安全的几何微调策略，防止未注册参数异常
    if any(r["is_het"] for r in records):
        return None
    unique_res = {r["res_key"] for r in records if not r["is_het"]}
    if len(unique_res) < 4 or len(unique_res) > 1200:
        return None

    lig = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=False, sanitize=True)
    if lig is None or lig.GetNumConformers() == 0:
        return None
    heavy_lig_indices = [i for i in range(lig.GetNumAtoms()) if lig.GetAtomWithIdx(i).GetAtomicNum() > 1]
    if not heavy_lig_indices or len(heavy_lig_indices) > 85:
        return None

    lig_conf = lig.GetConformer()
    lig_heavy_pts = np.asarray([list(lig_conf.GetAtomPosition(i)) for i in heavy_lig_indices], dtype=float)

    # 识别口袋侧链原子集合
    pocket_rids = set()
    by_res_pts: Dict[str, List[np.ndarray]] = defaultdict(list)
    for r in records:
        by_res_pts[r["rid"]].append(r["xyz"])
    for rid, pts_list in by_res_pts.items():
        arr = np.asarray(pts_list, dtype=float)
        diff = arr[:, None, :] - lig_heavy_pts[None, :, :]
        d_min = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        if d_min <= pocket_radius_A:
            pocket_rids.add(rid)
    if not pocket_rids:
        return None

    try:
        lig_h = Chem.AddHs(lig, addCoords=True)
        off_lig = OFFMolecule.from_rdkit(lig_h, allow_undefined_stereo=True)
        try:
            off_lig.assign_partial_charges(partial_charge_method="mmff94")
        except Exception:
            try:
                off_lig.assign_partial_charges(partial_charge_method="gasteiger")
            except Exception:
                pass
        smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_lig])

        fixer = PDBFixer(filename=str(receptor_pdb_path))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.4)

        modeller = Modeller(fixer.topology, fixer.positions)
        n_prot = modeller.topology.getNumAtoms()
        ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
        ff.registerTemplateGenerator(smirnoff.generator)
        lig_top = off_lig.to_topology().to_openmm()
        conf_nm = np.array(off_lig.conformers[0].magnitude) * 0.1
        lig_pos = Quantity([Vec3(float(p[0]), float(p[1]), float(p[2])) for p in conf_nm], nanometer)
        modeller.add(lig_top, lig_pos)
        n_total = modeller.topology.getNumAtoms()
        lig_indices = list(range(n_prot, n_total))

        system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff)
        restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addPerParticleParameter("k")
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")

        # 建立 PDBFixer 蛋白原子映射并分层施加谐振力常数
        chain_list = list(fixer.topology.chains())
        # PDBFixer 对单/少链可能重置 chain id，优先匹配原始残基序
        for atom in modeller.topology.atoms():
            el = atom.element.symbol if atom.element else ""
            if el == "H":
                continue
            pos = modeller.positions[atom.index]
            if atom.index < n_prot:
                aname = atom.name.strip().upper()
                res = atom.residue
                ch_id = str(res.chain.id or "").strip() or "A"
                # 通过最近距离判定是否处于口袋侧链
                xyz_A = np.asarray([pos.x * 10.0, pos.y * 10.0, pos.z * 10.0], dtype=float)
                d_lig = float(np.sqrt(np.min(np.sum((lig_heavy_pts - xyz_A[None, :]) ** 2, axis=-1))))
                in_pocket = d_lig <= (pocket_radius_A + 1.5)
                if aname in _BACKBONE_ATOMS or not in_pocket or (res.name == "CYS" and aname == "SG"):
                    k_val = 50000.0
                else:
                    rid_guess = f"{ch_id}:{res.name}{res.id}"
                    plddt_val = (per_residue_plddt or {}).get(rid_guess)
                    k_val = 600.0 if (plddt_val is not None and plddt_val < 70.0) else 1500.0
                restraint.addParticle(atom.index, [k_val, pos.x, pos.y, pos.z])
            else:
                restraint.addParticle(atom.index, [3000.0, pos.x, pos.y, pos.z])

        system.addForce(restraint)
        platform = Platform.getPlatformByName("CPU")
        integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        context = openmm.Context(system, integrator, platform)
        context.setPositions(modeller.positions)
        LocalEnergyMinimizer.minimize(context, tolerance=10.0, maxIterations=max_iterations)
        opt = context.getState(getPositions=True).getPositions()

        # 更新配体重原子并计算配体 RMSD 漂移
        child_lig = Chem.Mol(lig)
        child_conf = child_lig.GetConformer()
        heavy_local = [j for j in range(lig_h.GetNumAtoms()) if lig_h.GetAtomWithIdx(j).GetAtomicNum() > 1]
        if len(heavy_local) != len(heavy_lig_indices):
            return None
        new_lig_pts = []
        for idx_heavy, local_idx in zip(heavy_lig_indices, heavy_local):
            mm_idx = lig_indices[local_idx]
            ax, ay, az = opt[mm_idx].x * 10.0, opt[mm_idx].y * 10.0, opt[mm_idx].z * 10.0
            child_conf.SetAtomPosition(idx_heavy, (ax, ay, az))
            new_lig_pts.append([ax, ay, az])
        new_lig_arr = np.asarray(new_lig_pts, dtype=float)
        lig_drift = float(np.sqrt(np.mean(np.sum((new_lig_arr - lig_heavy_pts) ** 2, axis=-1))))
        if lig_drift > 1.0:
            return None

        # 按链与残基重原子坐标最近邻映射回写原始 PDB 口袋侧链重原子
        orig_coords = np.asarray([r["xyz"] for r in records], dtype=float)
        mod_prot_coords: List[Tuple[str, str, np.ndarray]] = []
        for atom in modeller.topology.atoms():
            if atom.index >= n_prot:
                break
            el = atom.element.symbol if atom.element else ""
            if el == "H":
                continue
            p0 = modeller.positions[atom.index]
            p1 = opt[atom.index]
            mod_prot_coords.append((
                atom.residue.name.strip().upper(),
                atom.name.strip().upper(),
                np.asarray([p1.x * 10.0, p1.y * 10.0, p1.z * 10.0], dtype=float),
            ))
        # 按原 PDB 原子初位置做精确 1-对-1 匹配（距离 < 0.05 A 且元素/原子名一致）
        mod_init_coords = []
        for atom in modeller.topology.atoms():
            if atom.index >= n_prot:
                break
            el = atom.element.symbol if atom.element else ""
            if el == "H":
                continue
            p0 = modeller.positions[atom.index]
            mod_init_coords.append((
                atom.residue.name.strip().upper(),
                atom.name.strip().upper(),
                np.asarray([p0.x * 10.0, p0.y * 10.0, p0.z * 10.0], dtype=float),
                atom.index,
            ))

        # 使用空间匹配只更新口袋非主链重原子，主链及非口袋严格不动
        updated_xyz: Dict[int, np.ndarray] = {}
        init_arr = np.asarray([m[2] for m in mod_init_coords], dtype=float)
        if len(init_arr) == 0:
            return None
        for r in records:
            if r["rid"] not in pocket_rids or r["is_backbone"] or r["is_het"]:
                continue
            d2 = np.sum((init_arr - r["xyz"][None, :]) ** 2, axis=-1)
            best_i = int(np.argmin(d2))
            if float(d2[best_i]) <= 0.01 and mod_init_coords[best_i][1] == r["atom_name"]:
                mm_atom_idx = mod_init_coords[best_i][3]
                p1 = opt[mm_atom_idx]
                updated_xyz[r["line_idx"]] = np.asarray([p1.x * 10.0, p1.y * 10.0, p1.z * 10.0], dtype=float)

        if not updated_xyz:
            return None

        _write_updated_pdb_coords(lines, records, updated_xyz, out_pdb_path)
        relaxed_sdf = Chem.MolToMolBlock(child_lig)
        if not relaxed_sdf.strip().endswith("$$$$"):
            relaxed_sdf = relaxed_sdf.rstrip() + "\n$$$$\n"
        return str(out_pdb_path), relaxed_sdf, round(lig_drift, 3)
    except Exception as exc:
        logger.debug("OpenMM local crystal relax skipped (%s); falling back to rotamer snap", exc)
        return None


def _geometric_pocket_sidechain_relax(
    receptor_pdb_path: Path,
    ligand_sdf_block: str,
    out_pdb_path: Path,
    pocket_radius_A: float = 6.0,
) -> Optional[Tuple[str, str, float]]:
    """快速物理 χ 角旋转微调：在不移动主链的前提下消除碰撞并恢复极性氢键对准。"""
    from rdkit import Chem

    lines, records = _parse_pdb_lines_for_relax(receptor_pdb_path)
    if not records:
        return None

    mol = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()

    lig_heavy_pts = []
    lig_polar_pts = []
    for i in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(i)
        anum = atom.GetAtomicNum()
        if anum <= 1:
            continue
        pos = conf.GetAtomPosition(i)
        xyz = [pos.x, pos.y, pos.z]
        lig_heavy_pts.append(xyz)
        if anum in _LIG_HB_ATOMIC_NUMS or anum in _LIG_POLAR_ATOMIC_NUMS:
            lig_polar_pts.append(xyz)
    if not lig_heavy_pts:
        return None
    lig_arr = np.asarray(lig_heavy_pts, dtype=float)
    lig_pol_arr = np.asarray(lig_polar_pts, dtype=float) if lig_polar_pts else lig_arr

    by_res_records: Dict[Tuple[str, int, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if not r["is_het"]:
            by_res_records[r["res_key"]].append(r)

    # 筛出口袋附近需要评估的柔性侧链残基
    target_res_keys: List[Tuple[str, int, str, str]] = []
    for res_key, res_recs in by_res_records.items():
        if res_key[3] not in _CHI_ROTATIONS:
            continue
        arr = np.asarray([r["xyz"] for r in res_recs], dtype=float)
        d_min = float(np.sqrt(np.min(np.sum((arr[:, None, :] - lig_arr[None, :, :]) ** 2, axis=-1))))
        if d_min <= pocket_radius_A:
            target_res_keys.append(res_key)

    if not target_res_keys:
        return None

    updated_xyz: Dict[int, np.ndarray] = {}
    all_coords_arr = np.asarray([r["xyz"] for r in records], dtype=float)
    line_to_global_idx = {r["line_idx"]: idx for idx, r in enumerate(records)}

    for res_key in target_res_keys:
        res_recs = by_res_records[res_key]
        resname = res_key[3]
        chi_defs = _CHI_ROTATIONS.get(resname) or []
        if not chi_defs:
            continue

        atom_map: Dict[str, Dict[str, Any]] = {r["atom_name"]: r for r in res_recs}
        # 当前可微调侧链坐标工作副本
        local_xyz: Dict[str, np.ndarray] = {r["atom_name"]: r["xyz"].copy() for r in res_recs}
        res_line_indices = {r["line_idx"] for r in res_recs}
        other_mask = np.asarray([r["line_idx"] not in res_line_indices for r in records], dtype=bool)
        other_rec_pts = all_coords_arr[other_mask]

        def _score_conformation(coords_map: Dict[str, np.ndarray]) -> float:
            sc_pts = np.asarray(
                [v for k, v in coords_map.items() if k not in _BACKBONE_ATOMS],
                dtype=float,
            )
            if len(sc_pts) == 0:
                return 0.0
            # 1. 与配体重原子碰撞惩罚 (< 2.30 A)
            d_lig = np.sqrt(np.sum((sc_pts[:, None, :] - lig_arr[None, :, :]) ** 2, axis=-1))
            min_d_lig = float(np.min(d_lig))
            clash_pen = 0.0
            if min_d_lig < 2.35:
                clash_pen += (2.35 - min_d_lig) * 80.0
            # 2. 与其他蛋白原子碰撞惩罚 (< 2.35 A)
            if len(other_rec_pts) > 0:
                d_prot = np.sqrt(np.sum((sc_pts[:, None, :] - other_rec_pts[None, :, :]) ** 2, axis=-1))
                min_d_prot = float(np.min(d_prot))
                if min_d_prot < 2.35:
                    clash_pen += (2.35 - min_d_prot) * 60.0

            # 3. 极性重原子氢键对准得分 (理想 2.85 A)
            hb_score = 0.0
            pol_pts = np.asarray(
                [
                    coords_map[an]
                    for an, rec in atom_map.items()
                    if an not in _BACKBONE_ATOMS and rec["elem"] in _PROT_POLAR_ELEMENTS
                ],
                dtype=float,
            )
            if len(pol_pts) > 0 and len(lig_pol_arr) > 0:
                d_hb = np.sqrt(np.sum((pol_pts[:, None, :] - lig_pol_arr[None, :, :]) ** 2, axis=-1))
                min_hb = float(np.min(d_hb))
                if min_hb <= 5.50:
                    # 2.85 A 处取氢键吸引峰值，同时在 3.5-5.5 A 区间保留平滑梯度以捕获 Apo 偏移侧链
                    hb_score = (
                        6.0 * math.exp(-((min_hb - 2.85) ** 2) / (2.0 * (0.60 ** 2)))
                        + 0.25 * max(0.0, 5.50 - min_hb)
                    )
            return hb_score - clash_pen

        base_score = _score_conformation(local_xyz)
        best_score = base_score
        best_map = {k: v.copy() for k, v in local_xyz.items()}

        # 分层贪心搜索 χ1, χ2, ... (±45 度同构象势阱内微调，确保晶体级对准且不扭曲折叠)
        for ax1, ax2, moving_names in chi_defs:
            if ax1 not in best_map or ax2 not in best_map:
                continue
            present_moving = [m for m in moving_names if m in best_map]
            if not present_moving:
                continue
            origin = best_map[ax1]
            axis_vec = best_map[ax2] - best_map[ax1]
            moving_pts0 = np.asarray([best_map[m] for m in present_moving], dtype=float)
            step_best_deg = 0.0
            step_best_score = best_score
            step_best_pts = moving_pts0

            for deg in (
                -45.0, -40.0, -35.0, -30.0, -25.0, -20.0, -15.0, -10.0, -5.0,
                5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0,
            ):
                rot_pts = _rodrigues_rotate(moving_pts0, origin, axis_vec, deg)
                cand_map = {k: v for k, v in best_map.items()}
                for m, np_pt in zip(present_moving, rot_pts):
                    cand_map[m] = np_pt
                sc = _score_conformation(cand_map)
                if sc > step_best_score + 0.05:
                    step_best_score = sc
                    step_best_deg = deg
                    step_best_pts = rot_pts

            if abs(step_best_deg) > 1e-3:
                best_score = step_best_score
                for m, np_pt in zip(present_moving, step_best_pts):
                    best_map[m] = np_pt

        if best_score > base_score + 0.08:
            for r in res_recs:
                if not r["is_backbone"] and r["atom_name"] in best_map:
                    new_pt = best_map[r["atom_name"]]
                    if float(np.linalg.norm(new_pt - r["xyz"])) > 1e-3:
                        updated_xyz[r["line_idx"]] = new_pt
                        g_idx = line_to_global_idx.get(r["line_idx"])
                        if g_idx is not None:
                            all_coords_arr[g_idx] = new_pt

    if not updated_xyz:
        return None

    _write_updated_pdb_coords(lines, records, updated_xyz, out_pdb_path)
    return str(out_pdb_path), str(ligand_sdf_block), 0.0


def _collect_plip_signature(plip_res: Dict[str, Any]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """提取 (interaction_type, residue_id, contact_region) 最小距离与部位特征。"""
    sig: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    interactions = plip_res.get("interactions") or {}
    for list_key, norm_key in _PLIP_KEYS:
        for item in interactions.get(list_key) or []:
            if not isinstance(item, dict):
                continue
            rid = item.get("residue_id") or item.get("residue")
            if not rid or ":" not in str(rid):
                continue
            dist = item.get("distance")
            region = str(item.get("contact_region") or ("sidechain" if item.get("sidechain", True) else "backbone"))
            k = (norm_key, str(rid), region)
            prev = sig.get(k)
            if prev is None or (
                isinstance(dist, (int, float))
                and (prev.get("distance") is None or float(dist) < float(prev["distance"]))
            ):
                sig[k] = {
                    "type": norm_key,
                    "residue_id": str(rid),
                    "distance": round(float(dist), 2) if isinstance(dist, (int, float)) else None,
                    "contact_region": region,
                }
    return sig


def relax_complex_for_crystal_grade_interactions(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    work_dir: str | Path,
    *,
    per_residue_plddt: Optional[Dict[str, float]] = None,
    pocket_radius_A: float = 6.0,
    max_iterations: int = 120,
) -> Dict[str, Any]:
    """执行受控口袋诱导契合弛豫，并对比弛豫前后的晶体级 PLIP 互作变化。"""
    from app.modules.analysis.plip_analyzer import PLIPAnalyzer
    from app.modules.analysis.predicted_complex_profiler import _extract_ligand_heavy_coords

    rec_path = Path(receptor_pdb_path)
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    if not rec_path.is_file() or not ligand_sdf_block:
        return {
            "schema_version": "1.0",
            "available": False,
            "relaxed": False,
            "method": "none",
            "recovered_interactions": [],
            "recovered_residue_ids": [],
            "interpretation": "缺少受体 PDB 或配体 SDF，未执行受控诱导契合弛豫",
        }

    lines, records = _parse_pdb_lines_for_relax(rec_path)
    lig_pts = _extract_ligand_heavy_coords(ligand_sdf_block)
    rigid_min_dist = (
        round(_min_ligand_receptor_dist(records, lig_pts) or 0.0, 3)
        if lig_pts is not None else None
    )

    rigid_plip = PLIPAnalyzer.analyze_complex(str(rec_path), str(ligand_sdf_block))
    if not rigid_plip.get("success"):
        return {
            "schema_version": "1.0",
            "available": False,
            "relaxed": False,
            "method": "error",
            "rigid_min_dist_A": rigid_min_dist,
            "recovered_interactions": [],
            "recovered_residue_ids": [],
            "interpretation": f"PLIP 初始互作解析失败: {rigid_plip.get('error', 'unknown')}",
        }

    out_pdb = wdir / "relaxed_receptor.pdb"
    method = "rigid_preserved"
    relaxed_pdb_str = str(rec_path)
    relaxed_sdf = str(ligand_sdf_block)
    lig_drift = 0.0

    # 先尝试几何侧链 χ 角精确极性对准；若存在微碰撞或需联合调整则协同 OpenMM
    # 先测试 OpenMM；若不可用/超限/无有效更新再退回几何 χ 角微调（更快且保留非标准环境）
    om_res = _try_openmm_local_relax(
        rec_path,
        ligand_sdf_block,
        out_pdb,
        per_residue_plddt=per_residue_plddt,
        pocket_radius_A=pocket_radius_A,
        max_iterations=max_iterations,
    )
    if om_res is not None:
        relaxed_pdb_str, relaxed_sdf, lig_drift = om_res
        method = "openmm_smirnoff_local"
    else:
        geo_res = _geometric_pocket_sidechain_relax(
            rec_path,
            ligand_sdf_block,
            out_pdb,
            pocket_radius_A=pocket_radius_A,
        )
        if geo_res is not None:
            relaxed_pdb_str, relaxed_sdf, lig_drift = geo_res
            method = "geometric_rotamer_snap"

    relaxed_flag = method != "rigid_preserved"
    if relaxed_flag:
        _, rel_records = _parse_pdb_lines_for_relax(Path(relaxed_pdb_str))
        rel_lig_pts = _extract_ligand_heavy_coords(relaxed_sdf)
        relaxed_min_dist = (
            round(_min_ligand_receptor_dist(rel_records, rel_lig_pts) or 0.0, 3)
            if rel_lig_pts is not None else rigid_min_dist
        )
        # 计算主链真实 RMSD（应约 0.0）
        bb_orig = {r["line_idx"]: r["xyz"] for r in records if r["is_backbone"]}
        bb_new = [r for r in rel_records if r["is_backbone"] and r["line_idx"] in bb_orig]
        if bb_new:
            diffs = [np.sum((r["xyz"] - bb_orig[r["line_idx"]]) ** 2) for r in bb_new]
            backbone_rmsd = round(float(math.sqrt(sum(diffs) / len(diffs))), 4)
        else:
            backbone_rmsd = 0.0

        if backbone_rmsd > 0.15:
            # 安全防线：若主链发生越界位移，回退原始刚性坐标
            relaxed_flag = False
            method = "rigid_preserved"
            relaxed_pdb_str = str(rec_path)
            relaxed_sdf = str(ligand_sdf_block)
            relaxed_min_dist = rigid_min_dist
            backbone_rmsd = 0.0
            lig_drift = 0.0
            relaxed_plip = rigid_plip
        else:
            relaxed_plip = PLIPAnalyzer.analyze_complex(relaxed_pdb_str, relaxed_sdf)
            if not relaxed_plip.get("success"):
                relaxed_plip = rigid_plip
                relaxed_flag = False
                method = "rigid_preserved"
    else:
        relaxed_min_dist = rigid_min_dist
        backbone_rmsd = 0.0
        relaxed_plip = rigid_plip

    rigid_sig = _collect_plip_signature(rigid_plip)
    relaxed_sig = _collect_plip_signature(relaxed_plip)

    core_contacts: List[Dict[str, Any]] = []
    recovered: List[Dict[str, Any]] = []
    for k, info in sorted(relaxed_sig.items()):
        if k in rigid_sig:
            core_contacts.append({**info, "induced_fit_recovered": False})
        else:
            recovered.append({**info, "induced_fit_recovered": True})

    # 若 OpenMM 仅恢复了非极性接触或未恢复新增定向极性互作，进一步运行侧链 χ 角极性旋转异构体补充微调
    _polar_types = {"hydrogen_bond", "salt_bridge", "pi_cation", "halogen_bond"}
    _has_polar_rec = any(it.get("type") in _polar_types for it in recovered)
    if method == "openmm_smirnoff_local" and not _has_polar_rec:
        geo_pdb = wdir / "relaxed_receptor_geo.pdb"
        geo_res = _geometric_pocket_sidechain_relax(
            Path(relaxed_pdb_str), relaxed_sdf, geo_pdb, pocket_radius_A=pocket_radius_A
        )
        if geo_res is not None:
            geo_plip = PLIPAnalyzer.analyze_complex(geo_res[0], geo_res[1])
            if geo_plip.get("success"):
                geo_sig = _collect_plip_signature(geo_plip)
                geo_rec = [
                    {**info, "induced_fit_recovered": True}
                    for k, info in sorted(geo_sig.items())
                    if k not in rigid_sig
                ]
                _geo_has_polar = any(it.get("type") in _polar_types for it in geo_rec)
                if geo_rec and (_geo_has_polar or not recovered or len(geo_rec) >= len(recovered)):
                    relaxed_pdb_str = geo_res[0]
                    relaxed_plip = geo_plip
                    relaxed_sig = geo_sig
                    recovered = geo_rec
                    core_contacts = [
                        {**info, "induced_fit_recovered": False}
                        for k, info in sorted(geo_sig.items())
                        if k in rigid_sig
                    ]
                    method = "openmm_plus_rotamer_snap"
                    _, rel_records2 = _parse_pdb_lines_for_relax(Path(relaxed_pdb_str))
                    rel_lig_pts2 = _extract_ligand_heavy_coords(relaxed_sdf)
                    if rel_lig_pts2 is not None:
                        relaxed_min_dist = round(_min_ligand_receptor_dist(rel_records2, rel_lig_pts2) or 0.0, 3)

    clashes_resolved = bool(
        rigid_min_dist is not None
        and relaxed_min_dist is not None
        and rigid_min_dist < 2.2
        and relaxed_min_dist >= 2.2
    )
    recovered_rids = sorted({item["residue_id"] for item in recovered})
    n_rec_polar = sum(
        1 for item in recovered
        if item["type"] in {"hydrogen_bond", "salt_bridge", "pi_cation", "halogen_bond"}
    )

    if recovered:
        rec_desc = "、".join(f"{it['residue_id']}({it['type']})" for it in recovered[:4])
        interp = (
            f"受控口袋诱导契合弛豫（{method}，主链位移 {backbone_rmsd:.3f} Å，配体漂移 {lig_drift:.2f} Å）"
            f"额外恢复了 {len(recovered)} 条晶体级互作：{rec_desc}"
        )
    elif clashes_resolved:
        interp = (
            f"受控口袋诱导契合弛豫成功消除了 Apo 侧链微碰撞（最小重原子距离 {rigid_min_dist:.2f} → {relaxed_min_dist:.2f} Å）"
        )
    else:
        interp = "刚性口袋侧链已接近几何最优平衡，未检出需要局部诱导契合恢复的额外极性互作"

    try:
        import shutil as _sh
        wdir.mkdir(parents=True, exist_ok=True)
        if not out_pdb.is_file() and rec_path.is_file():
            _sh.copyfile(rec_path, out_pdb)
        if out_pdb.is_file():
            relaxed_pdb_str = str(out_pdb)
        (wdir / "relaxed_pose.sdf").write_text(str(relaxed_sdf or ""), encoding="utf-8")
    except Exception:
        pass

    return {
        "schema_version": "1.0",
        "available": True,
        "relaxed": relaxed_flag,
        "method": method,
        "rigid_min_dist_A": rigid_min_dist,
        "relaxed_min_dist_A": relaxed_min_dist,
        "clashes_resolved": clashes_resolved,
        "backbone_rmsd_A": backbone_rmsd,
        "ligand_rmsd_drift_A": lig_drift,
        "rigid_plip_summary": rigid_plip.get("summary") or {},
        "relaxed_plip_summary": relaxed_plip.get("summary") or {},
        "core_contacts": core_contacts,
        "recovered_interactions": recovered,
        "recovered_residue_ids": recovered_rids,
        "n_recovered_polar_contacts": n_rec_polar,
        "relaxed_binding_residues": relaxed_plip.get("binding_residues") or {},
        "relaxed_residue_contact_regions": relaxed_plip.get("residue_contact_regions") or {},
        "relaxed_receptor_path": relaxed_pdb_str,
        "relaxed_pose_sdf": relaxed_sdf,
        "interpretation": interp,
    }
