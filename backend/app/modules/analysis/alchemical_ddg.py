"""轻量 OpenMM 显式水球炼金自由能微扰引擎（Tier-3 Alchemical NES/FEP）。

核心物理设计：
1. 在受体口袋 18.0 A 微球 + PROPKA 质子化 + 腔内预注桥接水 + 14.5 A TIP3P 显式水帽中执行双腿配体解耦；
2. 采用 openmmtools.alchemy.AbsoluteAlchemicalFactory 构建软核（softcore_alpha=0.5）双段 lambda 调度
   （先去静电，再软核湮灭范德华），配体由质心谐波束缚温和锚定于原口袋位置（WT 与 Mutant 参数完全对等，
   标准态校正项在相减中严格抵消）；
3. 单 Context 热启动顺序采样后重评估全状态折合势能矩阵，经 pymbar.MBAR 严格求解
   dG_decouple +/- sigma 与相邻窗口相空间重叠率；
4. 符号规范：ddG_fep = dG_decouple(WT) - dG_decouple(Mutant)，正值表示突变削弱结合（抗性），
   与 MM/GBSA / GFN2-xTB 严格同向；对远端对照（> contact_shell_cutoff_A）执行精确零漂移截断。
"""
from __future__ import annotations

import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from app.modules.analysis.openmm_ifd_refiner import (
    _BACKBONE_ATOMS,
    _WATER_RESNAMES,
    _append_waters_to_modeller,
    _extract_pocket_sphere_pdb,
    _find_bridge_water_sites,
    _parse_pdb_lines_for_relax,
    _resolve_cuda_device_index,
    predict_pocket_propka_states,
)

_AA_FORMAL_CHARGE = {"ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1}

# 对称双拓扑相对炼金 3 段调度: (lam_ele_wt, lam_vdw_wt, lam_ele_mut, lam_vdw_mut)
_DUAL_TOPOLOGY_SCHEDULES: Dict[str, List[Tuple[float, float, float, float]]] = {
    "fast": [
        (1.00, 1.00, 0.00, 0.00),
        (0.67, 1.00, 0.00, 0.00),
        (0.33, 1.00, 0.00, 0.00),
        (0.00, 1.00, 0.00, 0.00),
        (0.00, 0.88, 0.00, 0.12),
        (0.00, 0.75, 0.00, 0.25),
        (0.00, 0.62, 0.00, 0.38),
        (0.00, 0.50, 0.00, 0.50),
        (0.00, 0.38, 0.00, 0.62),
        (0.00, 0.25, 0.00, 0.75),
        (0.00, 0.12, 0.00, 0.88),
        (0.00, 0.00, 0.00, 1.00),
        (0.00, 0.00, 0.33, 1.00),
        (0.00, 0.00, 0.67, 1.00),
        (0.00, 0.00, 1.00, 1.00),
    ],
    "publication": [
        (1.00, 1.00, 0.00, 0.00),
        (0.75, 1.00, 0.00, 0.00),
        (0.50, 1.00, 0.00, 0.00),
        (0.25, 1.00, 0.00, 0.00),
        (0.00, 1.00, 0.00, 0.00),
        (0.00, 0.83, 0.00, 0.17),
        (0.00, 0.67, 0.00, 0.33),
        (0.00, 0.50, 0.00, 0.50),
        (0.00, 0.33, 0.00, 0.67),
        (0.00, 0.17, 0.00, 0.83),
        (0.00, 0.00, 0.00, 1.00),
        (0.00, 0.00, 0.25, 1.00),
        (0.00, 0.00, 0.50, 1.00),
        (0.00, 0.00, 0.75, 1.00),
        (0.00, 0.00, 1.00, 1.00),
    ],
}

_LAMBDA_SCHEDULES: Dict[str, List[Tuple[float, float]]] = {
    # 11-window fast mode: (lambda_electrostatics, lambda_sterics)
    "fast": [
        (1.00, 1.00),
        (0.75, 1.00),
        (0.50, 1.00),
        (0.25, 1.00),
        (0.00, 1.00),
        (0.00, 0.85),
        (0.00, 0.70),
        (0.00, 0.55),
        (0.00, 0.40),
        (0.00, 0.20),
        (0.00, 0.00),
    ],
    # 15-window publication mode
    "publication": [
        (1.00, 1.00),
        (0.80, 1.00),
        (0.60, 1.00),
        (0.40, 1.00),
        (0.20, 1.00),
        (0.00, 1.00),
        (0.00, 0.90),
        (0.00, 0.80),
        (0.00, 0.70),
        (0.00, 0.60),
        (0.00, 0.50),
        (0.00, 0.35),
        (0.00, 0.20),
        (0.00, 0.10),
        (0.00, 0.00),
    ],
}


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算将 mobile 点集刚体对齐到 target 的旋转矩阵与双方质心。"""
    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    if len(mobile) < 3:
        return np.eye(3, dtype=float), c_mob, c_tgt
    P = mobile - c_mob
    Q = target - c_tgt
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, c_mob, c_tgt


def _extract_aligned_mutant_residue_pdb(
    mut_pdb_path: Path,
    chain: str,
    resnum: int,
    wt_bb_pts: Dict[str, np.ndarray],
    out_pdb: Path,
) -> bool:
    """从突变受体提取目标残基及 ACE/NME 肽封端，刚体对齐到 WT 主链后写入标准内肽段三肽 PDB。"""
    lines, records = _parse_pdb_lines_for_relax(mut_pdb_path)
    ch_s = str(chain).strip()
    rn_i = int(resnum)
    res_recs = [
        r for r in records
        if (not r.get("is_het")) and str(r.get("elem") or "") != "H"
        and str(r["res_key"][0]).strip() == ch_s and int(r["res_key"][1]) == rn_i
    ]
    if not res_recs:
        return False
    prev_recs = {
        str(r["atom_name"]).upper(): r for r in records
        if (not r.get("is_het")) and str(r.get("elem") or "") != "H"
        and str(r["res_key"][0]).strip() == ch_s and int(r["res_key"][1]) == rn_i - 1
    }
    next_recs = {
        str(r["atom_name"]).upper(): r for r in records
        if (not r.get("is_het")) and str(r.get("elem") or "") != "H"
        and str(r["res_key"][0]).strip() == ch_s and int(r["res_key"][1]) == rn_i + 1
    }

    by_name = {str(r["atom_name"]).upper(): r["xyz"] for r in res_recs}
    common_bb = [an for an in ("N", "CA", "C", "O") if an in wt_bb_pts and an in by_name]
    if len(common_bb) >= 3:
        mob = np.asarray([by_name[an] for an in common_bb], dtype=float)
        tgt = np.asarray([wt_bb_pts[an] for an in common_bb], dtype=float)
        R, c_mob, c_tgt = _kabsch_align(mob, tgt)
    elif "CA" in wt_bb_pts and "CA" in by_name:
        R = np.eye(3, dtype=float)
        c_mob = by_name["CA"]
        c_tgt = wt_bb_pts["CA"]
    else:
        return False

    def _xform(pt: np.ndarray) -> np.ndarray:
        return (np.asarray(pt, dtype=float) - c_mob) @ R.T + c_tgt

    def _fmt_atom(serial: int, aname: str, resname: str, resseq: int, xyz: np.ndarray, elem: str) -> str:
        an_fmt = f" {aname:<3s}" if len(aname) <= 3 else f"{aname:<4s}"
        return (
            f"ATOM  {serial:5d} {an_fmt} {resname:>3s} M{resseq:4d}    "
            f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
            f"  1.00  0.00          {elem:>2s}"
        )

    out_lines: List[str] = []
    serial = 1

    # 1. ACE N端封端（优先复用前驱残基 CA->CH3, C, O，若无邻位肽键则几何外推）
    n_pos = _xform(by_name["N"]) if "N" in by_name else wt_bb_pts.get("N")
    ca_pos = _xform(by_name["CA"]) if "CA" in by_name else wt_bb_pts.get("CA")
    c_pos = _xform(by_name["C"]) if "C" in by_name else wt_bb_pts.get("C")
    has_prev = (
        "C" in prev_recs and "O" in prev_recs and "CA" in prev_recs and n_pos is not None
        and float(np.linalg.norm(_xform(prev_recs["C"]["xyz"]) - n_pos)) <= 1.85
    )
    if has_prev:
        for orig_an, new_an, el in (("CA", "CH3", "C"), ("C", "C", "C"), ("O", "O", "O")):
            out_lines.append(_fmt_atom(serial, new_an, "ACE", 1, _xform(prev_recs[orig_an]["xyz"]), el))
            serial += 1
    elif n_pos is not None and ca_pos is not None and c_pos is not None:
        v_nca = (n_pos - ca_pos) / max(1e-6, float(np.linalg.norm(n_pos - ca_pos)))
        v_cc = (c_pos - ca_pos) / max(1e-6, float(np.linalg.norm(c_pos - ca_pos)))
        ace_c = n_pos + 1.33 * (0.5 * v_nca - 0.866 * v_cc)
        ace_ch3 = ace_c + 1.50 * v_nca
        ace_o = ace_c + 1.23 * v_cc
        for new_an, xyz_a, el in (("CH3", ace_ch3, "C"), ("C", ace_c, "C"), ("O", ace_o, "O")):
            out_lines.append(_fmt_atom(serial, new_an, "ACE", 1, xyz_a, el))
            serial += 1

    # 2. 目标突变残基主体（序号 2，标准内肽残基）
    for r in res_recs:
        raw = lines[r["line_idx"]]
        if len(raw) > 16 and raw[16] not in (" ", ""):
            raw = raw[:16] + " " + raw[17:]
        xyz = _xform(r["xyz"])
        line_new = (
            f"ATOM  {serial:5d}" + raw[11:21] + "M" + f"{2:>4d}" + raw[26:30]
            + f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
            + (raw[54:] if len(raw) > 54 else "")
        )
        out_lines.append(line_new)
        serial += 1

    # 3. NME C端封端（优先复用后继残基 N, CA->CH3，若无邻位肽键则几何外推）
    has_next = (
        "N" in next_recs and "CA" in next_recs and c_pos is not None
        and float(np.linalg.norm(_xform(next_recs["N"]["xyz"]) - c_pos)) <= 1.85
    )
    if has_next:
        for orig_an, new_an, el in (("N", "N", "N"), ("CA", "CH3", "C")):
            out_lines.append(_fmt_atom(serial, new_an, "NME", 3, _xform(next_recs[orig_an]["xyz"]), el))
            serial += 1
    elif c_pos is not None and ca_pos is not None and n_pos is not None:
        v_cca = (c_pos - ca_pos) / max(1e-6, float(np.linalg.norm(c_pos - ca_pos)))
        v_nn = (n_pos - ca_pos) / max(1e-6, float(np.linalg.norm(n_pos - ca_pos)))
        nme_n = c_pos + 1.33 * (0.5 * v_cca - 0.866 * v_nn)
        nme_ch3 = nme_n + 1.46 * v_cca
        for new_an, xyz_a, el in (("N", nme_n, "N"), ("CH3", nme_ch3, "C")):
            out_lines.append(_fmt_atom(serial, new_an, "NME", 3, xyz_a, el))
            serial += 1

    out_lines.extend(["TER", "END"])
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return True


def _inject_rigid_hem_to_system(
    base_system: Any,
    nb: Any,
    positions_vec: List[Any],
    het_records: List[Dict[str, Any]],
    cap_center_A: np.ndarray,
    nonwater_count: int,
    nonwater_coords_A: np.ndarray,
    *,
    lig_start: Optional[int] = None,
) -> List[int]:
    """向 OpenMM System 注入原位刚性 HEM 辅因子电荷/LJ 场，并与配位键近邻设立安全例外。"""
    from openmm import Vec3
    from collections import defaultdict

    hem_groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in het_records:
        rn = str(r.get("resname") or "").upper()
        if rn in {"HEM", "HEC", "HEA", "HEB"} and str(r.get("elem") or "") != "H":
            hem_groups[(rn, str(r.get("chain") or ""), int(r.get("resnr") or 0))].append(r)

    fixed_q = {
        "O1A": -0.76, "O2A": -0.76, "O1D": -0.76, "O2D": -0.76,
        "CGA": 0.70, "CGD": 0.70, "FE": 0.40,
        "NA": -0.44, "NB": -0.44, "NC": -0.44, "ND": -0.44,
    }
    hem_indices: List[int] = []
    for _, grp in hem_groups.items():
        pts = np.asarray([r["xyz"] for r in grp], dtype=float)
        if float(np.min(np.linalg.norm(pts - cap_center_A[None, :], axis=1))) > 14.5:
            continue
        q_assigned = 0.0
        rest_idx: List[int] = []
        for idx, r in enumerate(grp):
            an = str(r.get("atom_name") or "").upper()
            if an in fixed_q:
                q_assigned += fixed_q[an]
            else:
                rest_idx.append(idx)
        q_rest = (-2.0 - q_assigned) / float(max(1, len(rest_idx)))
        for idx, r in enumerate(grp):
            an = str(r.get("atom_name") or "").upper()
            q = fixed_q[an] if an in fixed_q else q_rest
            pt = np.asarray(r["xyz"], dtype=float)
            p_idx = int(base_system.addParticle(0.0))
            if nb is not None:
                nb.addParticle(float(q), 0.34, 0.35)
                if nonwater_count > 0:
                    d_nw = np.linalg.norm(nonwater_coords_A[:nonwater_count] - pt[None, :], axis=1)
                    for j in np.where(d_nw <= 2.65)[0]:
                        j_int = int(j)
                        if lig_start is not None and j_int >= lig_start:
                            # 仅消除配位中心 FE 与配体直接配位供体 (<=2.45 A) 的硬核 LJ 尖峰，保留丙酸静电作用
                            if an == "FE" and float(d_nw[j_int]) <= 2.45:
                                nb.addException(p_idx, j_int, 0.0, 0.1, 0.0, replace=True)
                        else:
                            nb.addException(p_idx, j_int, 0.0, 0.1, 0.0, replace=True)
            positions_vec.append(Vec3(float(pt[0]) * 0.1, float(pt[1]) * 0.1, float(pt[2]) * 0.1))
            hem_indices.append(p_idx)
    if nb is not None and len(hem_indices) > 1:
        for a_i in range(len(hem_indices)):
            for b_i in range(a_i + 1, len(hem_indices)):
                nb.addException(hem_indices[a_i], hem_indices[b_i], 0.0, 0.1, 0.0, replace=True)
    return hem_indices


def _build_dual_topology_droplet(
    wt_pdb_path: str | Path,
    mut_pdb_path: str | Path,
    mutation_specs: Sequence[Dict[str, Any]],
    ligand_sdf_block: Optional[str],
    ref_lig_pts_A: np.ndarray,
    *,
    sphere_radius_A: float = 18.0,
    water_cap_radius_A: float = 16.0,
    max_waters: int = 140,
    use_propka: bool = True,
) -> Dict[str, Any]:
    """构建同拓扑 Holo / Apo 显式 TIP3P 水球双拓扑模型（WT 侧链与对齐 Mutant 侧链共存）。"""
    from rdkit import Chem
    from openmm import (
        CustomCentroidBondForce,
        CustomExternalForce,
        HarmonicBondForce,
        NonbondedForce,
        Vec3,
    )
    from openmm.app import ForceField, HBonds, Modeller, NoCutoff
    from openmm.unit import Quantity, elementary_charge, kilojoules_per_mole, molar, nanometer
    from openff.toolkit import Molecule as OFFMolecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from pdbfixer import PDBFixer

    wt_path = Path(wt_pdb_path)
    mut_path = Path(mut_pdb_path)
    lines, records = _parse_pdb_lines_for_relax(wt_path)
    prot_records = [r for r in records if not r["is_het"]]
    if len({r["res_key"] for r in prot_records}) < 4:
        return {"ok": False, "reason": "residue_count_too_small"}

    is_holo = ligand_sdf_block is not None and bool(str(ligand_sdf_block).strip())
    lig = None
    off_lig = None
    heavy_lig_indices: List[int] = []
    if is_holo:
        lig = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=False, sanitize=True)
        if lig is None or lig.GetNumConformers() == 0:
            return {"ok": False, "reason": "unparsable_ligand"}
        heavy_lig_indices = [i for i in range(lig.GetNumAtoms()) if lig.GetAtomWithIdx(i).GetAtomicNum() > 1]
        if not heavy_lig_indices or len(heavy_lig_indices) > 95:
            return {"ok": False, "reason": "ligand_size_out_of_range"}

    with tempfile.TemporaryDirectory(prefix="fep_dual_") as td:
        td_p = Path(td)
        sphere_pdb = td_p / "sphere.pdb"
        sel_recs, _ = _extract_pocket_sphere_pdb(
            records, lines, ref_lig_pts_A, sphere_pdb, sphere_radius_A=float(sphere_radius_A),
        )
        if not sel_recs:
            return {"ok": False, "reason": "empty_pocket_sphere"}

        het_recs = [
            r for r in records
            if r.get("is_het") and str(r.get("resname") or "").upper() not in _WATER_RESNAMES
        ]
        het_A_pts = [r["xyz"] for r in het_recs if r.get("elem", "") != "H"]
        het_A_arr = np.asarray(het_A_pts, dtype=float) if het_A_pts else np.zeros((0, 3), dtype=float)
        het_nm = het_A_arr * 0.1 if len(het_A_arr) > 0 else np.zeros((0, 3), dtype=float)

        target_list = [(str(s["chain"]).strip(), int(s["residue_number"])) for s in (mutation_specs or [])]
        t_mut_set = set(target_list)
        mut_pts_A = [
            r["xyz"] for r in sel_recs
            if (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in t_mut_set and str(r.get("elem") or "") != "H"
        ]
        if not mut_pts_A:
            return {"ok": False, "reason": "target_mutation_outside_sphere"}
        cap_pts_A = np.vstack([ref_lig_pts_A, np.asarray(mut_pts_A, dtype=float)])
        cap_center_A = cap_pts_A.mean(axis=0)
        cap_center_nm = cap_center_A * 0.1
        r_cap_nm = float(water_cap_radius_A) * 0.1

        ff = ForceField("amber14-all.xml", "amber14/tip3p.xml")
        if is_holo and lig is not None:
            lig_h = Chem.AddHs(Chem.RemoveHs(lig), addCoords=True)
            off_lig = OFFMolecule.from_rdkit(lig_h, allow_undefined_stereo=True)
            try:
                off_lig.assign_partial_charges(partial_charge_method="mmff94")
            except Exception:
                try:
                    off_lig.assign_partial_charges(partial_charge_method="gasteiger")
                except Exception:
                    pass
            smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_lig])
            ff.registerTemplateGenerator(smirnoff.generator)

        fixer = PDBFixer(filename=str(sphere_pdb))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()

        override_keys: Dict[Tuple[str, int], str] = {}
        if use_propka:
            pka_info = predict_pocket_propka_states(wt_path, pocket_center=cap_center_A.tolist(), radius_A=8.5)
            if pka_info.get("available"):
                override_keys = dict(pka_info.get("override_keys") or {})

        rng_state = random.getstate()
        random.seed(42)
        try:
            if override_keys:
                modeller = Modeller(fixer.topology, fixer.positions)
                variants: List[Optional[str]] = []
                hits = 0
                for res in modeller.topology.residues():
                    try:
                        rn_num = int(str(res.id).strip())
                    except Exception:
                        rn_num = None
                    ch_id = str(res.chain.id or "A").strip() or "A"
                    rname = str(res.name or "").strip().upper()
                    mapped = override_keys.get((ch_id, rn_num)) if rn_num is not None else None
                    valid_mapped = None
                    if mapped == "HIP" and rname in ("HIS", "HID", "HIE", "HIP"):
                        valid_mapped = "HIP"
                    elif mapped == "ASH" and rname in ("ASP", "ASH"):
                        valid_mapped = "ASH"
                    elif mapped == "GLH" and rname in ("GLU", "GLH"):
                        valid_mapped = "GLH"
                    variants.append(valid_mapped)
                    if valid_mapped is not None:
                        hits += 1
                if hits > 0:
                    try:
                        modeller.addHydrogens(ff, pH=7.4, variants=variants)
                    except Exception:
                        fixer.addMissingHydrogens(7.4)
                        modeller = Modeller(fixer.topology, fixer.positions)
                else:
                    fixer.addMissingHydrogens(7.4)
                    modeller = Modeller(fixer.topology, fixer.positions)
            else:
                fixer.addMissingHydrogens(7.4)
                modeller = Modeller(fixer.topology, fixer.positions)
        finally:
            random.setstate(rng_state)

        n_wt_prot = modeller.topology.getNumAtoms()

        # 定位 WT 残基主链坐标并将每个对齐后 Mutant 单残基作为独立 __MUTk__ 链并入 Modeller
        wt_res_by_key: Dict[Tuple[str, int], Any] = {}
        for ch_o in modeller.topology.chains():
            cid = str(ch_o.id or "A").strip() or "A"
            for res_o in ch_o.residues():
                try:
                    wt_res_by_key[(cid, int(str(res_o.id).strip()))] = res_o
                except ValueError:
                    pass

        mut_chain_to_wt_key: Dict[str, Tuple[str, int]] = {}
        for m_idx, (ch_k, rn_k) in enumerate(target_list):
            wt_res_obj = wt_res_by_key.get((ch_k, rn_k))
            if wt_res_obj is None:
                return {"ok": False, "reason": f"wt_res_missing_{ch_k}_{rn_k}"}
            wt_bb: Dict[str, np.ndarray] = {}
            for a in wt_res_obj.atoms():
                an = a.name.strip().upper()
                if an in {"N", "CA", "C", "O"}:
                    xyz_nm = modeller.positions[a.index].value_in_unit(nanometer)
                    wt_bb[an] = np.array([float(xyz_nm.x), float(xyz_nm.y), float(xyz_nm.z)], dtype=float) * 10.0

            mut_single_pdb = td_p / f"mut_single_{m_idx}.pdb"
            if not _extract_aligned_mutant_residue_pdb(mut_path, ch_k, rn_k, wt_bb, mut_single_pdb):
                return {"ok": False, "reason": f"mut_res_extract_failed_{ch_k}_{rn_k}"}

            fmut = PDBFixer(filename=str(mut_single_pdb))
            fmut.findMissingResidues()
            fmut.missingResidues = {}
            fmut.findMissingAtoms()
            fmut.addMissingAtoms()
            rng_s2 = random.getstate()
            random.seed(42)
            try:
                fmut.addMissingHydrogens(7.4)
            finally:
                random.setstate(rng_s2)

            m_chain_id = f"__MUT{m_idx}__"
            for ch_m in fmut.topology.chains():
                ch_m.id = m_chain_id
            modeller.add(fmut.topology, fmut.positions)
            mut_chain_to_wt_key[m_chain_id] = (ch_k, rn_k)

        n_prot_and_mut = modeller.topology.getNumAtoms()
        n_lig_start = n_prot_and_mut
        n_lig_end = n_prot_and_mut
        if is_holo and off_lig is not None and lig is not None:
            lig_top = off_lig.to_topology().to_openmm()
            conf_nm = np.array(off_lig.conformers[0].magnitude) * 0.1
            lig_pos = Quantity([Vec3(float(p[0]), float(p[1]), float(p[2])) for p in conf_nm], nanometer)
            modeller.add(lig_top, lig_pos)
            n_lig_end = modeller.topology.getNumAtoms()

            cand_cw = _find_bridge_water_sites(
                sel_recs, het_A_arr, lig, heavy_lig_indices, max_waters=6, min_pair_A=3.55, max_pair_A=5.85,
            )
            if cand_cw and mut_pts_A:
                marr = np.asarray(mut_pts_A, dtype=float)
                cand_cw.sort(key=lambda wpt: (0 if float(np.min(np.linalg.norm(marr - wpt[None, :], axis=1))) <= 6.0 else 1))
            _append_waters_to_modeller(modeller, cand_cw, chain_id="__CW__")

        modeller.addSolvent(
            ff, model="tip3p", padding=0.75 * nanometer, neutralize=False, ionicStrength=0.0 * molar,
        )
        cw_waters: List[Any] = []
        bulk_dists: List[Tuple[float, Any]] = []
        all_waters: List[Any] = []
        for res in modeller.topology.residues():
            if res.name in _WATER_RESNAMES:
                all_waters.append(res)
                if str(res.chain.id or "") == "__CW__":
                    cw_waters.append(res)
                    continue
                o_atoms = [a for a in res.atoms() if a.element is not None and a.element.atomic_number == 8]
                if not o_atoms:
                    continue
                o_xyz = np.array(modeller.positions[o_atoms[0].index].value_in_unit(nanometer), dtype=float)
                if len(het_nm) > 0 and float(np.min(np.linalg.norm(het_nm - o_xyz[None, :], axis=1))) < 0.26:
                    continue
                bulk_dists.append((float(np.linalg.norm(o_xyz - cap_center_nm)), res))
        bulk_dists.sort(key=lambda x: x[0])

        max_bulk = max(0, int(max_waters) - len(cw_waters))
        kept_bulk = [r for d, r in bulk_dists if d <= r_cap_nm][:max_bulk]
        if len(cw_waters) + len(kept_bulk) < min(40, len(cw_waters) + len(bulk_dists)):
            kept_bulk = [r for _, r in bulk_dists[: max(0, min(40, len(all_waters)) - len(cw_waters))]]
        kept_set = set(cw_waters + kept_bulk)
        to_del = [r for r in all_waters if r not in kept_set]
        if to_del:
            modeller.delete(to_del)

        base_system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
        nb = next((f for f in base_system.getForces() if isinstance(f, NonbondedForce)), None)
        if nb is None:
            return {"ok": False, "reason": "missing_nonbonded_force"}

        atoms_all = list(modeller.topology.atoms())
        positions_vec = [Vec3(float(p.x), float(p.y), float(p.z)) for p in modeller.positions.value_in_unit(nanometer)]
        pos_prot_nm = np.asarray([[p.x, p.y, p.z] for p in positions_vec[:n_prot_and_mut]], dtype=float)
        pos_prot_A = pos_prot_nm * 10.0

        bb_dummy_names = {"N", "H", "H1", "H2", "H3", "C", "O", "OXT"}
        wt_sc_per_key: Dict[Tuple[str, int], List[int]] = {k: [] for k in t_mut_set}
        wt_ca_per_key: Dict[Tuple[str, int], int] = {}
        mut_sc_per_key: Dict[Tuple[str, int], List[int]] = {k: [] for k in t_mut_set}
        mut_ca_per_key: Dict[Tuple[str, int], int] = {}
        mut_bb_dummy_set: Set[int] = set()
        mut_bb_heavy_anchor: List[int] = []
        atom_res_id: Dict[int, int] = {}

        res_counter = 0
        for ch_o in modeller.topology.chains():
            cid = str(ch_o.id or "A").strip() or "A"
            for res_o in ch_o.residues():
                res_counter += 1
                try:
                    rn_num = int(str(res_o.id).strip())
                except ValueError:
                    rn_num = None
                res_name_up = str(res_o.name or "").strip().upper()
                wt_key_match = mut_chain_to_wt_key.get(cid)
                for a in res_o.atoms():
                    atom_res_id[a.index] = res_counter
                    an = a.name.strip().upper()
                    if wt_key_match is not None:
                        if res_name_up in ("ACE", "NME") or an in bb_dummy_names:
                            mut_bb_dummy_set.add(a.index)
                            if a.element is not None and a.element.atomic_number > 1:
                                mut_bb_heavy_anchor.append(a.index)
                        else:
                            mut_sc_per_key[wt_key_match].append(a.index)
                            if an == "CA":
                                mut_ca_per_key[wt_key_match] = a.index
                    elif rn_num is not None and (cid, rn_num) in t_mut_set and a.index < n_wt_prot:
                        if an not in bb_dummy_names:
                            wt_sc_per_key[(cid, rn_num)].append(a.index)
                            if an == "CA":
                                wt_ca_per_key[(cid, rn_num)] = a.index

        wt_sc_atoms: List[int] = []
        mut_sc_atoms: List[int] = []
        ca_pairs: List[Tuple[int, int]] = []
        for k in target_list:
            if not wt_sc_per_key[k] or not mut_sc_per_key[k] or k not in wt_ca_per_key or k not in mut_ca_per_key:
                return {"ok": False, "reason": f"incomplete_dual_topology_atoms_{k[0]}_{k[1]}"}
            q_wt = sum(float(nb.getParticleParameters(i)[0].value_in_unit(elementary_charge)) for i in wt_sc_per_key[k])
            q_mut = sum(float(nb.getParticleParameters(i)[0].value_in_unit(elementary_charge)) for i in mut_sc_per_key[k])
            mut_ca = mut_ca_per_key[k]
            q_ca, sig_ca, eps_ca = nb.getParticleParameters(mut_ca)
            q_ca_new = float(q_ca.value_in_unit(elementary_charge)) + (q_wt - q_mut)
            nb.setParticleParameters(mut_ca, float(q_ca_new), sig_ca, eps_ca)

            wt_sc_atoms.extend(wt_sc_per_key[k])
            mut_sc_atoms.extend(mut_sc_per_key[k])
            ca_pairs.append((wt_ca_per_key[k], mut_ca))

        for dummy_i in mut_bb_dummy_set:
            nb.setParticleParameters(dummy_i, 0.0, 0.1, 0.0)
        for ex_idx in range(nb.getNumExceptions()):
            p1, p2, _, _, _ = nb.getExceptionParameters(ex_idx)
            if p1 in mut_bb_dummy_set or p2 in mut_bb_dummy_set:
                nb.setExceptionParameters(ex_idx, p1, p2, 0.0, 0.1, 0.0)

        # 消除 mut 侧链/哑主链与异残基 WT 主链/邻位肽键 1-2/1-3 假碰撞（仅限不同残基且 < 2.65/3.0 A）
        wt_sc_set = set(wt_sc_atoms)
        for mi in mut_sc_atoms:
            d_wt = np.linalg.norm(pos_prot_A[:n_wt_prot] - pos_prot_A[mi][None, :], axis=1)
            for j in np.where(d_wt <= 2.65)[0]:
                j_int = int(j)
                if j_int not in wt_sc_set and atom_res_id.get(mi) != atom_res_id.get(j_int):
                    nb.addException(mi, j_int, 0.0, 0.1, 0.0, replace=True)
        for di in mut_bb_dummy_set:
            d_all = np.linalg.norm(pos_prot_A - pos_prot_A[di][None, :], axis=1)
            for j in np.where(d_all <= 3.00)[0]:
                j_int = int(j)
                if atom_res_id.get(di) != atom_res_id.get(j_int):
                    nb.addException(di, j_int, 0.0, 0.1, 0.0, replace=True)

        # 注入原位刚性 HEM 辅因子电荷与 LJ 场（mass=0 固定不动；包含配体金属配位范围检验）
        pos_nw_A = np.asarray([[p.x, p.y, p.z] for p in positions_vec[:n_lig_end]], dtype=float) * 10.0
        _inject_rigid_hem_to_system(
            base_system, nb, positions_vec, het_recs, cap_center_A, n_lig_end, pos_nw_A,
            lig_start=n_lig_start if is_holo else None,
        )

        # 构建背景物理约束与 CA-CA 机械锚定键
        prot_restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        prot_restraint.addPerParticleParameter("k")
        prot_restraint.addPerParticleParameter("x0")
        prot_restraint.addPerParticleParameter("y0")
        prot_restraint.addPerParticleParameter("z0")

        evap_force = CustomExternalForce(
            f"200.0*step(d-{r_cap_nm:.4f})*(d-{r_cap_nm:.4f})^2;"
            f"d=sqrt((x-{float(cap_center_nm[0]):.5f})^2+(y-{float(cap_center_nm[1]):.5f})^2+(z-{float(cap_center_nm[2]):.5f})^2)"
        )

        mut_sc_nm = np.asarray(mut_pts_A, dtype=float) * 0.1
        lig_nm = ref_lig_pts_A * 0.1
        mut_bb_anchor_set = set(mut_bb_heavy_anchor)
        water_oxy_indices: List[int] = []
        lig_heavy_openmm_indices: List[int] = []
        for a in atoms_all:
            ai = a.index
            if a.residue.name in _WATER_RESNAMES:
                if a.element is not None and a.element.atomic_number == 8:
                    water_oxy_indices.append(ai)
                    evap_force.addParticle(ai, [])
            elif n_lig_start <= ai < n_lig_end:
                if a.element is not None and a.element.atomic_number > 1:
                    lig_heavy_openmm_indices.append(ai)
            elif ai in mut_bb_anchor_set:
                p = positions_vec[ai]
                prot_restraint.addParticle(ai, [40000.0, float(p.x), float(p.y), float(p.z)])
            elif ai in mut_bb_dummy_set:
                p = positions_vec[ai]
                prot_restraint.addParticle(ai, [1000.0, float(p.x), float(p.y), float(p.z)])
            elif ai < n_wt_prot and a.element is not None and a.element.atomic_number > 1:
                p_arr = pos_prot_nm[ai]
                if a.name.strip().upper() in _BACKBONE_ATOMS:
                    near_site = float(np.min(np.linalg.norm(lig_nm - p_arr[None, :], axis=1))) <= 0.65
                    k_v = 1000.0 if near_site else 3000.0
                else:
                    near_mut = float(np.min(np.linalg.norm(mut_sc_nm - p_arr[None, :], axis=1))) <= 0.55
                    near_lig = float(np.min(np.linalg.norm(lig_nm - p_arr[None, :], axis=1))) <= 0.55
                    k_v = 120.0 if (near_mut or near_lig) else 1000.0
                prot_restraint.addParticle(ai, [k_v, float(p_arr[0]), float(p_arr[1]), float(p_arr[2])])

        anchor_bond = HarmonicBondForce()
        for w_ca, m_ca in ca_pairs:
            anchor_bond.addBond(w_ca, m_ca, 0.0 * nanometer, 40000.0 * kilojoules_per_mole / (nanometer ** 2))

        extra_forces: List[Any] = [prot_restraint, evap_force, anchor_bond]
        if is_holo and lig_heavy_openmm_indices:
            lig_com0 = np.mean([[positions_vec[li].x, positions_vec[li].y, positions_vec[li].z] for li in lig_heavy_openmm_indices], axis=0)
            com_restraint = CustomCentroidBondForce(
                1, f"150.0*((x1-{float(lig_com0[0]):.5f})^2+(y1-{float(lig_com0[1]):.5f})^2+(z1-{float(lig_com0[2]):.5f})^2)"
            )
            g_id = com_restraint.addGroup(lig_heavy_openmm_indices)
            com_restraint.addBond([g_id], [])
            extra_forces.append(com_restraint)

        if len(het_nm) > 0 and water_oxy_indices:
            het_wall = CustomExternalForce("4000.0*step(0.22-d)*(0.22-d)^2; d=sqrt((x-hx)^2+(y-hy)^2+(z-hz)^2)")
            het_wall.addPerParticleParameter("hx")
            het_wall.addPerParticleParameter("hy")
            het_wall.addPerParticleParameter("hz")
            for woi in water_oxy_indices:
                w_arr = np.array([positions_vec[woi].x, positions_vec[woi].y, positions_vec[woi].z], dtype=float)
                d_h = np.linalg.norm(het_nm - w_arr[None, :], axis=1)
                if float(np.min(d_h)) <= 0.55:
                    nh = het_nm[int(np.argmin(d_h))]
                    het_wall.addParticle(woi, [float(nh[0]), float(nh[1]), float(nh[2])])
            extra_forces.append(het_wall)

        return {
            "ok": True,
            "base_system": base_system,
            "extra_forces": extra_forces,
            "positions": Quantity(positions_vec, nanometer),
            "wt_sc_atoms": wt_sc_atoms,
            "mut_sc_atoms": mut_sc_atoms,
            "n_total_atoms": base_system.getNumParticles(),
            "n_waters": len(kept_set),
        }


def _solve_mbar_or_chain_bar(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    kBT_kj: float,
) -> Tuple[float, float, float, str]:
    """优先使用 pymbar.MBAR(solver_protocol='robust') 求解，未收敛时优雅回退至相邻链式 BAR。"""
    import pymbar

    kj_to_kcal = 1.0 / 4.184
    n_states = int(len(n_k))
    col_min = np.min(np.where(np.isfinite(u_kn), u_kn, np.inf), axis=0, keepdims=True)
    col_min = np.where(np.isfinite(col_min), col_min, 0.0)
    u_shift = u_kn - col_min
    u_shift = np.where(np.isfinite(u_shift), np.clip(u_shift, -1.0e5, 1.0e5), 1.0e5)

    try:
        mbar = pymbar.MBAR(u_shift, n_k, solver_protocol="robust")
        res_dict = mbar.compute_free_energy_differences()
        df_0n = float(res_dict["Delta_f"][0, -1])
        ddf_0n = float(res_dict["dDelta_f"][0, -1])
        if not (math.isfinite(df_0n) and math.isfinite(ddf_0n)):
            raise ValueError("nonfinite_mbar_result")
        overlap_min = 1.0 if n_states <= 1 else 0.0
        if n_states > 1:
            try:
                ov = mbar.compute_overlap()["matrix"]
                adj = [float(ov[i, i + 1]) for i in range(n_states - 1)]
                overlap_min = min(adj) if adj else 0.0
            except Exception:
                overlap_min = 0.0
        return (
            round(df_0n * kBT_kj * kj_to_kcal, 3),
            round(ddf_0n * kBT_kj * kj_to_kcal, 3),
            round(overlap_min, 4),
            "mbar",
        )
    except Exception:
        pass

    # 回退至精确逐邻窗链式 BAR（pymbar.other_estimators.bar）
    offsets: List[Tuple[int, int]] = []
    cur = 0
    for cnt in n_k:
        cnt_i = int(cnt)
        offsets.append((cur, cur + cnt_i))
        cur += cnt_i

    total_df = 0.0
    total_var = 0.0
    adj_overlaps: List[float] = []
    for k in range(n_states - 1):
        s_k, e_k = offsets[k]
        s_k1, e_k1 = offsets[k + 1]
        w_f_raw = np.asarray(u_kn[k + 1, s_k:e_k] - u_kn[k, s_k:e_k], dtype=float)
        w_r_raw = np.asarray(u_kn[k, s_k1:e_k1] - u_kn[k + 1, s_k1:e_k1], dtype=float)
        w_f = np.clip(w_f_raw[np.isfinite(w_f_raw)], -1.0e4, 1.0e4)
        w_r = np.clip(w_r_raw[np.isfinite(w_r_raw)], -1.0e4, 1.0e4)
        if len(w_f) == 0 or len(w_r) == 0:
            df_k, ddf_k, ov_k = 0.0, 1.0, 0.0
        else:
            try:
                bar_res = pymbar.other_estimators.bar(w_f, w_r)
                if isinstance(bar_res, dict):
                    df_k = float(bar_res.get("Delta_f", 0.0))
                    ddf_k = float(bar_res.get("dDelta_f", 0.0))
                elif isinstance(bar_res, (tuple, list)) and len(bar_res) >= 2:
                    df_k = float(bar_res[0])
                    ddf_k = float(bar_res[1])
                else:
                    raise ValueError("unexpected_bar_return")
                if not (math.isfinite(df_k) and math.isfinite(ddf_k)):
                    raise ValueError("nonfinite_bar_result")
            except Exception:
                df_k = float(np.clip(0.5 * (np.median(w_f) - np.median(w_r)), -50.0, 50.0))
                ddf_k = float(max(0.2, np.std(np.concatenate([w_f, -w_r])) / math.sqrt(max(1, len(w_f) + len(w_r)))))
            ov_f = float(np.mean(2.0 / (2.0 + np.exp(np.clip(w_f - df_k, -40.0, 40.0)))))
            ov_r = float(np.mean(2.0 / (2.0 + np.exp(np.clip(w_r + df_k, -40.0, 40.0)))))
            ov_k = 0.5 * (ov_f + ov_r)
        total_df += df_k
        total_var += ddf_k ** 2
        adj_overlaps.append(ov_k)

    overlap_min = min(adj_overlaps) if adj_overlaps else (1.0 if n_states <= 1 else 0.0)
    return (
        round(total_df * kBT_kj * kj_to_kcal, 3),
        round(math.sqrt(total_var) * kBT_kj * kj_to_kcal, 3),
        round(overlap_min, 4),
        "chain_bar",
    )


def _run_dual_topology_leg(
    droplet: Dict[str, Any],
    *,
    mode: str = "fast",
    device_index: Optional[str] = "1",
    seed: int = 1701,
) -> Dict[str, Any]:
    """执行三段对称双拓扑相对炼金 FEP 采样与 PyMBAR/链式 BAR 求解（WT -> Mut）。"""
    import openmm
    from openmm import LangevinMiddleIntegrator, LocalEnergyMinimizer, Platform
    from openmm.unit import MOLAR_GAS_CONSTANT_R, kelvin, kilojoules_per_mole, picosecond, picoseconds
    from openmmtools import alchemy

    schedule = _DUAL_TOPOLOGY_SCHEDULES.get(str(mode or "fast").lower(), _DUAL_TOPOLOGY_SCHEDULES["fast"])
    is_pub = str(mode or "fast").lower() == "publication"
    eq_steps = 4000 if is_pub else 1500
    prod_samples = 35 if is_pub else 25
    sample_stride = 400 if is_pub else 200

    t0 = time.monotonic()
    factory = alchemy.AbsoluteAlchemicalFactory(
        consistent_exceptions=False,
        disable_alchemical_dispersion_correction=True,
    )
    region_wt = alchemy.AlchemicalRegion(
        alchemical_atoms=droplet["wt_sc_atoms"],
        softcore_alpha=0.5,
        alchemical_torsions=False,
        annihilate_electrostatics=True,
        annihilate_sterics=False,
        name="wt",
    )
    region_mut = alchemy.AlchemicalRegion(
        alchemical_atoms=droplet["mut_sc_atoms"],
        softcore_alpha=0.5,
        alchemical_torsions=False,
        annihilate_electrostatics=True,
        annihilate_sterics=False,
        name="mut",
    )
    alch_sys = factory.create_alchemical_system(
        droplet["base_system"],
        [region_wt, region_mut],
        alchemical_regions_interactions=frozenset(),
    )
    for ef in droplet["extra_forces"]:
        alch_sys.addForce(ef)

    state_wt = alchemy.AlchemicalState.from_system(alch_sys, parameters_name_suffix="wt")
    state_mut = alchemy.AlchemicalState.from_system(alch_sys, parameters_name_suffix="mut")

    temp_k = 300.0
    kBT_kj = float((MOLAR_GAS_CONSTANT_R * (temp_k * kelvin)).value_in_unit(kilojoules_per_mole))

    integrator = LangevinMiddleIntegrator(temp_k * kelvin, 2.0 / picosecond, 0.002 * picoseconds)
    integrator.setRandomNumberSeed(int(seed))
    resolved_dev = _resolve_cuda_device_index(device_index)
    plat_used = "CPU"
    try:
        plat = Platform.getPlatformByName("CUDA")
        props = {"DeviceIndex": str(resolved_dev), "Precision": "mixed"} if resolved_dev is not None else {"Precision": "mixed"}
        ctx = openmm.Context(alch_sys, integrator, plat, props)
        plat_used = "CUDA"
    except Exception:
        ctx = openmm.Context(alch_sys, integrator, Platform.getPlatformByName("CPU"))
        plat_used = "CPU"

    # 必须先设置至起始窗 (1,1,0,0) 再跑能量最小化，防止 WT 与 Mut 同时全开碰撞
    ctx.setPositions(droplet["positions"])
    state_wt.lambda_electrostatics_wt = 1.0
    state_wt.lambda_sterics_wt = 1.0
    state_mut.lambda_electrostatics_mut = 0.0
    state_mut.lambda_sterics_mut = 0.0
    state_wt.apply_to_context(ctx)
    state_mut.apply_to_context(ctx)

    LocalEnergyMinimizer.minimize(ctx, maxIterations=250)
    ctx.setVelocitiesToTemperature(temp_k * kelvin, int(seed))

    n_states = len(schedule)
    n_k = np.full(n_states, prod_samples, dtype=int)
    saved_positions: List[Any] = []

    for lw_e, lw_v, lm_e, lm_v in schedule:
        state_wt.lambda_electrostatics_wt = float(lw_e)
        state_wt.lambda_sterics_wt = float(lw_v)
        state_mut.lambda_electrostatics_mut = float(lm_e)
        state_mut.lambda_sterics_mut = float(lm_v)
        state_wt.apply_to_context(ctx)
        state_mut.apply_to_context(ctx)
        LocalEnergyMinimizer.minimize(ctx, maxIterations=40)
        integrator.step(eq_steps)
        for _ in range(prod_samples):
            integrator.step(sample_stride)
            saved_positions.append(ctx.getState(getPositions=True).getPositions())

    n_total = len(saved_positions)
    u_kn = np.zeros((n_states, n_total), dtype=float)
    for k_idx, (lw_e, lw_v, lm_e, lm_v) in enumerate(schedule):
        state_wt.lambda_electrostatics_wt = float(lw_e)
        state_wt.lambda_sterics_wt = float(lw_v)
        state_mut.lambda_electrostatics_mut = float(lm_e)
        state_mut.lambda_sterics_mut = float(lm_v)
        state_wt.apply_to_context(ctx)
        state_mut.apply_to_context(ctx)
        for n_idx, pos in enumerate(saved_positions):
            ctx.setPositions(pos)
            e_kj = float(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole))
            if math.isnan(e_kj) or e_kj < -1.0e9:
                del ctx
                return {"ok": False, "reason": "alchemical_nonfinite_energy", "platform": plat_used}
            u_kn[k_idx, n_idx] = (e_kj / kBT_kj) if math.isfinite(e_kj) else np.inf

    col_min = np.min(np.where(np.isfinite(u_kn), u_kn, np.inf), axis=0, keepdims=True)
    if not np.all(np.isfinite(col_min)):
        del ctx
        return {"ok": False, "reason": "alchemical_all_inf_frame", "platform": plat_used}

    dg_kcal, err_kcal, overlap_min, estimator = _solve_mbar_or_chain_bar(u_kn, n_k, kBT_kj)

    del ctx
    return {
        "ok": True,
        "dg_mut_kcal": dg_kcal,
        "dg_mut_err_kcal": err_kcal,
        "overlap_min": overlap_min,
        "estimator": estimator,
        "n_windows": n_states,
        "n_total_samples": n_total,
        "platform": plat_used,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def _build_solvated_droplet_for_alchemy(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    *,
    target_mutation_keys: Optional[Sequence[Tuple[str, int]]] = None,
    sphere_radius_A: float = 18.0,
    water_cap_radius_A: float = 14.5,
    max_waters: int = 180,
    use_propka: bool = True,
) -> Dict[str, Any]:
    """构建带 PROPKA 质子化、腔内桥接水、蒸发球壳墙与质心约束的受体-配体显式 TIP3P 水球模型。"""
    from rdkit import Chem
    from openmm import CustomCentroidBondForce, CustomExternalForce, Vec3
    from openmm.app import ForceField, HBonds, Modeller, NoCutoff
    from openmm.unit import Quantity, molar, nanometer
    from openff.toolkit import Molecule as OFFMolecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from pdbfixer import PDBFixer

    rec_path = Path(receptor_pdb_path)
    lines, records = _parse_pdb_lines_for_relax(rec_path)
    prot_records = [r for r in records if not r["is_het"]]
    if len({r["res_key"] for r in prot_records}) < 4:
        return {"ok": False, "reason": "residue_count_too_small"}

    lig = Chem.MolFromMolBlock(str(ligand_sdf_block).split("$$$$")[0], removeHs=False, sanitize=True)
    if lig is None or lig.GetNumConformers() == 0:
        return {"ok": False, "reason": "unparsable_ligand"}
    heavy_lig_indices = [i for i in range(lig.GetNumAtoms()) if lig.GetAtomWithIdx(i).GetAtomicNum() > 1]
    if not heavy_lig_indices or len(heavy_lig_indices) > 95:
        return {"ok": False, "reason": "ligand_size_out_of_range"}

    lig_conf = lig.GetConformer()
    lig_heavy_pts = np.asarray([list(lig_conf.GetAtomPosition(i)) for i in heavy_lig_indices], dtype=float)

    with tempfile.TemporaryDirectory(prefix="fep_sph_") as td:
        sphere_pdb = Path(td) / "sphere.pdb"
        sel_recs, _ = _extract_pocket_sphere_pdb(
            records, lines, lig_heavy_pts, sphere_pdb, sphere_radius_A=float(sphere_radius_A),
        )
        if not sel_recs:
            return {"ok": False, "reason": "empty_pocket_sphere"}

        het_A_pts = [
            r["xyz"]
            for r in records
            if r.get("is_het") and str(r.get("resname") or "").upper() not in _WATER_RESNAMES and r.get("elem", "") != "H"
        ]
        het_A_arr = np.asarray(het_A_pts, dtype=float) if het_A_pts else np.zeros((0, 3), dtype=float)
        het_nm = het_A_arr * 0.1 if len(het_A_arr) > 0 else np.zeros((0, 3), dtype=float)

        t_mut_set = {(str(ch).strip(), int(rn)) for (ch, rn) in (target_mutation_keys or [])}
        mut_pts_A = [
            r["xyz"] for r in sel_recs
            if (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in t_mut_set and str(r.get("elem") or "") != "H"
        ]
        cap_pts_A = np.vstack([lig_heavy_pts, np.asarray(mut_pts_A, dtype=float)]) if mut_pts_A else lig_heavy_pts
        cap_center_A = cap_pts_A.mean(axis=0)
        cap_center_nm = cap_center_A * 0.1
        r_cap_nm = float(water_cap_radius_A) * 0.1

        lig_h = Chem.AddHs(Chem.RemoveHs(lig), addCoords=True)
        off_lig = OFFMolecule.from_rdkit(lig_h, allow_undefined_stereo=True)
        try:
            off_lig.assign_partial_charges(partial_charge_method="mmff94")
        except Exception:
            try:
                off_lig.assign_partial_charges(partial_charge_method="gasteiger")
            except Exception:
                pass
        smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_lig])

        ff = ForceField("amber14-all.xml", "amber14/tip3p.xml")
        ff.registerTemplateGenerator(smirnoff.generator)

        fixer = PDBFixer(filename=str(sphere_pdb))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()

        override_keys: Dict[Tuple[str, int], str] = {}
        if use_propka:
            pka_info = predict_pocket_propka_states(rec_path, pocket_center=cap_center_A.tolist(), radius_A=8.5)
            if pka_info.get("available"):
                override_keys = dict(pka_info.get("override_keys") or {})

        rng_s_fb = random.getstate()
        random.seed(42)
        try:
            if override_keys:
                modeller = Modeller(fixer.topology, fixer.positions)
                variants: List[Optional[str]] = []
                hits = 0
                for res in modeller.topology.residues():
                    try:
                        rn_num = int(str(res.id).strip())
                    except Exception:
                        rn_num = None
                    ch_id = str(res.chain.id or "A").strip() or "A"
                    rname = str(res.name or "").strip().upper()
                    mapped = override_keys.get((ch_id, rn_num)) if rn_num is not None else None
                    valid_mapped = None
                    if mapped == "HIP" and rname in ("HIS", "HID", "HIE", "HIP"):
                        valid_mapped = "HIP"
                    elif mapped == "ASH" and rname in ("ASP", "ASH"):
                        valid_mapped = "ASH"
                    elif mapped == "GLH" and rname in ("GLU", "GLH"):
                        valid_mapped = "GLH"
                    variants.append(valid_mapped)
                    if valid_mapped is not None:
                        hits += 1
                if hits > 0:
                    try:
                        modeller.addHydrogens(ff, pH=7.4, variants=variants)
                    except Exception:
                        fixer.addMissingHydrogens(7.4)
                        modeller = Modeller(fixer.topology, fixer.positions)
                else:
                    fixer.addMissingHydrogens(7.4)
                    modeller = Modeller(fixer.topology, fixer.positions)
            else:
                fixer.addMissingHydrogens(7.4)
                modeller = Modeller(fixer.topology, fixer.positions)
        finally:
            random.setstate(rng_s_fb)

        n_prot = modeller.topology.getNumAtoms()
        lig_top = off_lig.to_topology().to_openmm()
        conf_nm = np.array(off_lig.conformers[0].magnitude) * 0.1
        lig_pos = Quantity([Vec3(float(p[0]), float(p[1]), float(p[2])) for p in conf_nm], nanometer)
        modeller.add(lig_top, lig_pos)
        n_lig_end = modeller.topology.getNumAtoms()
        ligand_atoms = list(range(n_prot, n_lig_end))

        # 1. 腔内定向桥水（含 Y122F / 水桥缝隙位点）
        cand_cw = _find_bridge_water_sites(
            sel_recs, het_A_arr, lig, heavy_lig_indices, max_waters=6, min_pair_A=3.55, max_pair_A=5.85,
        )
        if cand_cw and mut_pts_A:
            marr = np.asarray(mut_pts_A, dtype=float)
            cand_cw.sort(key=lambda wpt: (0 if float(np.min(np.linalg.norm(marr - wpt[None, :], axis=1))) <= 6.0 else 1))
        _append_waters_to_modeller(modeller, cand_cw, chain_id="__CW__")

        # 2. 外围 TIP3P 填充并裁剪到 14.5 A 水帽（控制总溶剂分子上限保持快速 CUDA 收敛）
        modeller.addSolvent(
            ff, model="tip3p", padding=0.75 * nanometer, neutralize=False, ionicStrength=0.0 * molar,
        )
        cw_waters: List[Any] = []
        bulk_dists: List[Tuple[float, Any]] = []
        all_waters: List[Any] = []
        for res in modeller.topology.residues():
            if res.name in _WATER_RESNAMES:
                all_waters.append(res)
                if str(res.chain.id or "") == "__CW__":
                    cw_waters.append(res)
                    continue
                o_atoms = [a for a in res.atoms() if a.element is not None and a.element.atomic_number == 8]
                if not o_atoms:
                    continue
                o_xyz = np.array(modeller.positions[o_atoms[0].index].value_in_unit(nanometer), dtype=float)
                if len(het_nm) > 0 and float(np.min(np.linalg.norm(het_nm - o_xyz[None, :], axis=1))) < 0.26:
                    continue
                bulk_dists.append((float(np.linalg.norm(o_xyz - cap_center_nm)), res))
        bulk_dists.sort(key=lambda x: x[0])

        max_bulk = max(0, int(max_waters) - len(cw_waters))
        kept_bulk = [r for d, r in bulk_dists if d <= r_cap_nm][:max_bulk]
        if len(cw_waters) + len(kept_bulk) < min(40, len(cw_waters) + len(bulk_dists)):
            kept_bulk = [r for _, r in bulk_dists[: max(0, min(40, len(all_waters)) - len(cw_waters))]]
        kept_set = set(cw_waters + kept_bulk)
        to_del = [r for r in all_waters if r not in kept_set]
        if to_del:
            modeller.delete(to_del)

        base_system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=HBonds)

        atoms_all = list(modeller.topology.atoms())
        pos_nm = np.array([[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(nanometer)], dtype=float)
        mut_sc_nm = np.asarray(mut_pts_A, dtype=float) * 0.1 if mut_pts_A else np.zeros((0, 3), dtype=float)
        lig_nm = lig_heavy_pts * 0.1

        # 构造待追加的背景物理约束力（将在 AbsoluteAlchemicalFactory 构建后叠加）
        prot_restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        prot_restraint.addPerParticleParameter("k")
        prot_restraint.addPerParticleParameter("x0")
        prot_restraint.addPerParticleParameter("y0")
        prot_restraint.addPerParticleParameter("z0")

        evap_force = CustomExternalForce(
            f"200.0*step(d-{r_cap_nm:.4f})*(d-{r_cap_nm:.4f})^2;"
            f"d=sqrt((x-{float(cap_center_nm[0]):.5f})^2+(y-{float(cap_center_nm[1]):.5f})^2+(z-{float(cap_center_nm[2]):.5f})^2)"
        )

        water_oxy_indices: List[int] = []
        lig_heavy_openmm_indices: List[int] = []
        for a in atoms_all:
            ai = a.index
            if a.residue.name in _WATER_RESNAMES:
                if a.element is not None and a.element.atomic_number == 8:
                    water_oxy_indices.append(ai)
                    evap_force.addParticle(ai, [])
            elif n_prot <= ai < n_lig_end:
                if a.element is not None and a.element.atomic_number > 1:
                    lig_heavy_openmm_indices.append(ai)
            elif a.element is not None and a.element.atomic_number > 1:
                if a.name.strip().upper() in _BACKBONE_ATOMS:
                    near_site = float(np.min(np.linalg.norm(lig_nm - pos_nm[ai][None, :], axis=1))) <= 0.65
                    k_v = 1000.0 if near_site else 3000.0
                else:
                    near_mut = (
                        len(mut_sc_nm) > 0
                        and float(np.min(np.linalg.norm(mut_sc_nm - pos_nm[ai][None, :], axis=1))) <= 0.55
                    )
                    near_lig = float(np.min(np.linalg.norm(lig_nm - pos_nm[ai][None, :], axis=1))) <= 0.55
                    k_v = 120.0 if (near_mut or near_lig) else 1000.0
                prot_restraint.addParticle(ai, [k_v, float(pos_nm[ai][0]), float(pos_nm[ai][1]), float(pos_nm[ai][2])])

        extra_forces: List[Any] = [prot_restraint, evap_force]

        # 配体整体质心温和防飘移束缚（WT 与 Mutant 施加完全对等谐波力常数，防止幽灵态漂出球壳）
        if lig_heavy_openmm_indices:
            lig_com0 = np.mean(pos_nm[lig_heavy_openmm_indices], axis=0)
            com_restraint = CustomCentroidBondForce(
                1, f"500.0*((x1-{float(lig_com0[0]):.5f})^2+(y1-{float(lig_com0[1]):.5f})^2+(z1-{float(lig_com0[2]):.5f})^2)"
            )
            g_id = com_restraint.addGroup(lig_heavy_openmm_indices)
            com_restraint.addBond([g_id], [])
            extra_forces.append(com_restraint)

        # 原位辅助金属/血红素原子防显式水侵入软壁
        if len(het_nm) > 0 and water_oxy_indices:
            het_wall = CustomExternalForce("4000.0*step(0.22-d)*(0.22-d)^2; d=sqrt((x-hx)^2+(y-hy)^2+(z-hz)^2)")
            het_wall.addPerParticleParameter("hx")
            het_wall.addPerParticleParameter("hy")
            het_wall.addPerParticleParameter("hz")
            for woi in water_oxy_indices:
                d_h = np.linalg.norm(het_nm - pos_nm[woi][None, :], axis=1)
                if float(np.min(d_h)) <= 0.55:
                    nh = het_nm[int(np.argmin(d_h))]
                    het_wall.addParticle(woi, [float(nh[0]), float(nh[1]), float(nh[2])])
            extra_forces.append(het_wall)

        return {
            "ok": True,
            "base_system": base_system,
            "extra_forces": extra_forces,
            "positions": modeller.positions,
            "ligand_atoms": ligand_atoms,
            "n_total_atoms": modeller.topology.getNumAtoms(),
            "n_waters": len(kept_set),
        }


def _run_leg_alchemical_decoupling(
    droplet: Dict[str, Any],
    *,
    mode: str = "fast",
    device_index: Optional[str] = "1",
    seed: int = 1701,
) -> Dict[str, Any]:
    """用单 Context 热启动推进多 lambda 窗采样并调用 PyMBAR/链式 BAR 计算单腿配体退耦自由能。"""
    import openmm
    from openmm import LangevinMiddleIntegrator, LocalEnergyMinimizer, Platform
    from openmm.unit import MOLAR_GAS_CONSTANT_R, kelvin, kilojoules_per_mole, picosecond, picoseconds
    from openmmtools import alchemy

    schedule = _LAMBDA_SCHEDULES.get(str(mode or "fast").lower(), _LAMBDA_SCHEDULES["fast"])
    is_pub = str(mode or "fast").lower() == "publication"
    eq_steps = 4000 if is_pub else 1500      # 8 ps vs 3 ps @ 2 fs
    prod_samples = 35 if is_pub else 25
    sample_stride = 400 if is_pub else 200   # 0.8 ps vs 0.4 ps per sample -> 10 ps prod in fast mode

    t0 = time.monotonic()
    factory = alchemy.AbsoluteAlchemicalFactory(
        consistent_exceptions=False,
        disable_alchemical_dispersion_correction=True,
    )
    region = alchemy.AlchemicalRegion(
        alchemical_atoms=droplet["ligand_atoms"],
        softcore_alpha=0.5,
        alchemical_torsions=False,
    )
    alch_sys = factory.create_alchemical_system(droplet["base_system"], region)
    for ef in droplet["extra_forces"]:
        alch_sys.addForce(ef)

    alch_state = alchemy.AlchemicalState.from_system(alch_sys)

    temp_k = 300.0
    kBT_kj = float((MOLAR_GAS_CONSTANT_R * (temp_k * kelvin)).value_in_unit(kilojoules_per_mole))

    integrator = LangevinMiddleIntegrator(temp_k * kelvin, 2.0 / picosecond, 0.002 * picoseconds)
    integrator.setRandomNumberSeed(int(seed))
    resolved_dev = _resolve_cuda_device_index(device_index)
    plat_used = "CPU"
    try:
        plat = Platform.getPlatformByName("CUDA")
        props = {"DeviceIndex": str(resolved_dev), "Precision": "mixed"} if resolved_dev is not None else {"Precision": "mixed"}
        ctx = openmm.Context(alch_sys, integrator, plat, props)
        plat_used = "CUDA"
    except Exception:
        ctx = openmm.Context(alch_sys, integrator, Platform.getPlatformByName("CPU"))
        plat_used = "CPU"

    ctx.setPositions(droplet["positions"])
    LocalEnergyMinimizer.minimize(ctx, maxIterations=250)
    ctx.setVelocitiesToTemperature(temp_k * kelvin, int(seed))

    n_states = len(schedule)
    n_k = np.full(n_states, prod_samples, dtype=int)
    saved_positions: List[Any] = []

    for lam_ele, lam_vdw in schedule:
        alch_state.lambda_electrostatics = float(lam_ele)
        alch_state.lambda_sterics = float(lam_vdw)
        alch_state.apply_to_context(ctx)
        integrator.step(eq_steps)
        for _ in range(prod_samples):
            integrator.step(sample_stride)
            st_pos = ctx.getState(getPositions=True).getPositions()
            saved_positions.append(st_pos)

    # 在同一 Context 下按状态重新评估全帧折合势能矩阵 u_kn (K, N_tot)
    n_total = len(saved_positions)
    u_kn = np.zeros((n_states, n_total), dtype=float)
    for k_idx, (lam_ele, lam_vdw) in enumerate(schedule):
        alch_state.lambda_electrostatics = float(lam_ele)
        alch_state.lambda_sterics = float(lam_vdw)
        alch_state.apply_to_context(ctx)
        for n_idx, pos in enumerate(saved_positions):
            ctx.setPositions(pos)
            e_kj = float(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoules_per_mole))
            if math.isnan(e_kj) or e_kj < -1.0e9:
                del ctx
                return {"ok": False, "reason": "alchemical_nonfinite_energy", "platform": plat_used}
            u_kn[k_idx, n_idx] = (e_kj / kBT_kj) if math.isfinite(e_kj) else np.inf

    dg_decouple_kcal, err_decouple_kcal, overlap_min, estimator = _solve_mbar_or_chain_bar(u_kn, n_k, kBT_kj)

    del ctx
    return {
        "ok": True,
        "dg_decouple_kcal": dg_decouple_kcal,
        "dg_decouple_err_kcal": err_decouple_kcal,
        "overlap_min": overlap_min,
        "estimator": estimator,
        "n_windows": n_states,
        "n_total_samples": n_total,
        "platform": plat_used,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def compute_alchemical_mutation_ddg(
    wt_pdb: str | Path,
    mut_pdb: str | Path,
    wt_ligand_sdf: Any,
    mut_ligand_sdf: Any,
    mutation_specs: Sequence[Dict[str, Any]],
    *,
    mode: str = "fast",
    contact_shell_cutoff_A: float = 6.5,
    device_index: Optional[str] = "1",
    use_propka: bool = True,
) -> Dict[str, Any]:
    """计算基于显式 TIP3P 水球双腿退耦 MBAR 的炼金突变相对结合自由能 ΔΔG (kcal/mol)。"""
    from rdkit import Chem
    from app.modules.analysis.virtual_mutation import _heavy_atom_min_distances

    wt_raw = str(wt_ligand_sdf)
    wt_sdf_txt = (
        Path(wt_raw.strip()).read_text(encoding="utf-8", errors="ignore")
        if ("\n" not in wt_raw and len(wt_raw.strip()) < 512 and Path(wt_raw.strip()).is_file())
        else wt_raw
    )
    mut_raw = str(mut_ligand_sdf) if mut_ligand_sdf else ""
    mut_sdf_txt = (
        Path(mut_raw.strip()).read_text(encoding="utf-8", errors="ignore")
        if (mut_raw and "\n" not in mut_raw and len(mut_raw.strip()) < 512 and Path(mut_raw.strip()).is_file())
        else (mut_raw or wt_sdf_txt)
    )

    mol = Chem.MolFromMolBlock(wt_sdf_txt.split("$$$$")[0], removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        return {"ok": False, "reason": "invalid_ligand_sdf"}

    target_keys = {(str(s["chain"]).strip(), int(s["residue_number"])) for s in (mutation_specs or [])}
    abs_dq = sum(
        abs(
            _AA_FORMAL_CHARGE.get(str(s.get("mutant") or "").upper(), 0)
            - _AA_FORMAL_CHARGE.get(str(s.get("wild_type") or "").upper(), 0)
        )
        for s in (mutation_specs or [])
    )
    eff_cutoff = max(float(contact_shell_cutoff_A), 8.5 if abs_dq >= 1 else 6.5)

    lig_pts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    wt_dist, _ = _heavy_atom_min_distances(Path(wt_pdb), lig_pts, target_keys)
    mut_dist, _ = _heavy_atom_min_distances(Path(mut_pdb), lig_pts, target_keys)
    if mut_dist is not None and mut_dist >= eff_cutoff and (wt_dist is None or wt_dist >= eff_cutoff):
        return {
            "ok": True,
            "ddg_fep_kcal": 0.0,
            "ddg_fep_err_kcal": 0.0,
            "wt_dg_decouple_kcal": None,
            "mut_dg_decouple_kcal": None,
            "skipped_distal": True,
            "min_dist_A": mut_dist,
            "effective_cutoff_A": eff_cutoff,
        }

    t0 = time.monotonic()
    target_key_list = list(target_keys)

    # 电荷守恒（abs_dq == 0）单点/多点突变：优先使用对称双拓扑侧链相对炼金（Holo vs Apo 双腿），
    # 让显式水自由占据突变空腔并精准消除双态溶剂化微扰误差
    if abs_dq == 0 and len(target_key_list) >= 1:
        holo_drop = _build_dual_topology_droplet(
            wt_pdb, mut_pdb, mutation_specs, wt_sdf_txt, lig_pts, use_propka=use_propka,
        )
        apo_drop = _build_dual_topology_droplet(
            wt_pdb, mut_pdb, mutation_specs, None, lig_pts, use_propka=use_propka,
        )
        if holo_drop.get("ok") and apo_drop.get("ok"):
            holo_leg = _run_dual_topology_leg(holo_drop, mode=mode, device_index=device_index, seed=1701)
            apo_leg = _run_dual_topology_leg(apo_drop, mode=mode, device_index=device_index, seed=1701)
            if holo_leg.get("ok") and apo_leg.get("ok"):
                ddg_dual = round(float(holo_leg["dg_mut_kcal"]) - float(apo_leg["dg_mut_kcal"]), 3)
                err_dual = round(
                    math.sqrt(float(holo_leg["dg_mut_err_kcal"]) ** 2 + float(apo_leg["dg_mut_err_kcal"]) ** 2),
                    3,
                )
                return {
                    "ok": True,
                    "ddg_fep_kcal": ddg_dual,
                    "ddg_fep_err_kcal": err_dual,
                    "holo_dg_mut_kcal": holo_leg["dg_mut_kcal"],
                    "apo_dg_mut_kcal": apo_leg["dg_mut_kcal"],
                    "wt_dg_decouple_kcal": holo_leg["dg_mut_kcal"],
                    "mut_dg_decouple_kcal": apo_leg["dg_mut_kcal"],
                    "wt_overlap_min": holo_leg["overlap_min"],
                    "mut_overlap_min": apo_leg["overlap_min"],
                    "wt_n_waters": holo_drop["n_waters"],
                    "mut_n_waters": apo_drop["n_waters"],
                    "skipped_distal": False,
                    "mode": mode,
                    "alchemy_protocol": "dual_sidechain_relative_fep",
                    "platform": holo_leg["platform"],
                    "wall_s": round(time.monotonic() - t0, 2),
                }

    # 净电荷改变突变或双拓扑回退：使用配体退耦单区域流程（统一随机种子）
    wt_drop = _build_solvated_droplet_for_alchemy(
        wt_pdb, wt_sdf_txt, target_mutation_keys=target_key_list, use_propka=use_propka,
    )
    if not wt_drop.get("ok"):
        return wt_drop
    mut_drop = _build_solvated_droplet_for_alchemy(
        mut_pdb, mut_sdf_txt, target_mutation_keys=target_key_list, use_propka=use_propka,
    )
    if not mut_drop.get("ok"):
        return mut_drop

    wt_leg = _run_leg_alchemical_decoupling(wt_drop, mode=mode, device_index=device_index, seed=1701)
    if not wt_leg.get("ok"):
        return {"ok": False, "reason": f"wt_leg_{wt_leg.get('reason')}", "wt_leg": wt_leg}
    mut_leg = _run_leg_alchemical_decoupling(mut_drop, mode=mode, device_index=device_index, seed=1701)
    if not mut_leg.get("ok"):
        return {"ok": False, "reason": f"mut_leg_{mut_leg.get('reason')}", "mut_leg": mut_leg}

    # dG_bind = -dG_decouple + dG_solv(cancels) -> ddG(Mut - WT) = dG_decouple(WT) - dG_decouple(Mut)
    ddg = round(float(wt_leg["dg_decouple_kcal"]) - float(mut_leg["dg_decouple_kcal"]), 3)
    err = round(math.sqrt(float(wt_leg["dg_decouple_err_kcal"]) ** 2 + float(mut_leg["dg_decouple_err_kcal"]) ** 2), 3)

    return {
        "ok": True,
        "ddg_fep_kcal": ddg,
        "ddg_fep_err_kcal": err,
        "wt_dg_decouple_kcal": wt_leg["dg_decouple_kcal"],
        "mut_dg_decouple_kcal": mut_leg["dg_decouple_kcal"],
        "wt_overlap_min": wt_leg["overlap_min"],
        "mut_overlap_min": mut_leg["overlap_min"],
        "wt_n_waters": wt_drop["n_waters"],
        "mut_n_waters": mut_drop["n_waters"],
        "skipped_distal": False,
        "mode": mode,
        "alchemy_protocol": "ligand_decoupling_fallback",
        "platform": wt_leg["platform"],
        "wall_s": round(time.monotonic() - t0, 2),
    }
