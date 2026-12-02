"""GFN2-xTB 半经验量子化学口袋簇重打分引擎。

核心设计原则：
1. 严格零晶体配体泄露，CPU 并行执行（控制 OMP_NUM_THREADS），可脱离 GPU 运行；
2. 对 WT vs Mutant 强制使用相同的口袋残基集合（并集），消除簇边界出入残基导致的伪能量跳跃；
3. 自动完成蛋白片段中性端基闭壳封端、金属配位氢冲突清洗（如 CYP51 CYS-Fe、HPPD HIS-Co）、
   血红素 HEM 原卟啉精确补氢以及总电荷与电子奇偶自旋（UHF）强制守恒；
4. 按结构、电荷、自旋与溶剂模型生成 SHA256 磁盘原子缓存（AGRODOCK_CACHE_DIR/xtb），加速跨突变与跨候选池评估。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import resource
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from app.modules.analysis.openmm_ifd_refiner import (
    _BACKBONE_ATOMS,
    _WATER_RESNAMES,
    _extract_pocket_sphere_pdb,
    _find_bridge_water_sites,
    _parse_pdb_lines_for_relax,
    _write_updated_pdb_coords,
)

HARTREE_TO_KCAL = 627.509474

from app.core.runtime_paths import resolve_binary

_XTB_RESOLVED = resolve_binary(["xtb"], env_vars=("AGRODOCK_XTB_BIN",), extra_paths=("/usr/local/bin/xtb",))
_DEFAULT_XTB_CANDIDATES = (
    *([_XTB_RESOLVED] if _XTB_RESOLVED else ()),
    "/usr/local/bin/xtb",
)

_ELEM_Z: Dict[str, int] = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "NA": 11, "MG": 12, "P": 15,
    "S": 16, "CL": 17, "K": 19, "CA": 20, "MN": 25, "FE": 26, "CO": 27,
    "NI": 28, "CU": 29, "ZN": 30, "SE": 34, "BR": 35, "I": 53,
}

_AA_STD_CHARGE: Dict[str, int] = {
    "ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1, "HIP": 1,
    "ASH": 0, "GLH": 0, "LYN": 0, "HID": 0, "HIE": 0, "HIS": 0,
    "CYM": -1, "CYX": 0, "CYS": 0,
}

_METAL_CHARGES: Dict[str, int] = {
    "MG": 2, "ZN": 2, "CA": 2, "MN": 2, "FE": 2, "CO": 2, "NI": 2, "CU": 2, "NA": 1, "K": 1,
}

_METAL_BASE_UHF: Dict[str, int] = {
    "CO": 3, "MN": 5, "FE": 0, "NI": 2, "CU": 1, "ZN": 0, "MG": 0, "CA": 0,
}

_UNSUPPORTED_POLYMETAL_CLUSTERS = frozenset({"FES", "SF4", "F3S", "FS4", "CFM", "CLF", "NFS"})

# 原卟啉 IX 血红素（HEM/HEC/HEA/HEB）标准重原子期望补氢数（去质子双丙酸 Fe(II) 态）
_HEM_EXPECTED_HYD: Dict[str, int] = {
    "FE": 0, "NA": 0, "NB": 0, "NC": 0, "ND": 0,
    "CHA": 1, "CHB": 1, "CHC": 1, "CHD": 1,
    "C1A": 0, "C2A": 0, "C3A": 0, "C4A": 0,
    "C1B": 0, "C2B": 0, "C3B": 0, "C4B": 0,
    "C1C": 0, "C2C": 0, "C3C": 0, "C4C": 0,
    "C1D": 0, "C2D": 0, "C3D": 0, "C4D": 0,
    "CMA": 3, "CMB": 3, "CMC": 3, "CMD": 3,
    "CAA": 2, "CBA": 2, "CAD": 2, "CBD": 2,
    "CGA": 0, "CGD": 0, "O1A": 0, "O2A": 0, "O1D": 0, "O2D": 0,
    "CAB": 1, "CAC": 1, "CBB": 2, "CBC": 2,
}


def resolve_xtb_binary() -> Optional[str]:
    """解析可用的 GFN2-xTB 可执行文件路径（验证附带共享库可执行）。"""
    cands: List[str] = []
    env_bin = str(os.environ.get("AGRODOCK_XTB_BIN") or "").strip()
    if env_bin:
        cands.append(env_bin)
    cands.extend(_DEFAULT_XTB_CANDIDATES)
    which_bin = shutil.which("xtb")
    if which_bin:
        cands.append(which_bin)

    for cand in cands:
        p = Path(cand)
        if not p.is_file() or not os.access(str(p), os.X_OK):
            continue
        try:
            res = subprocess.run([str(p), "--version"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0 or "x T B" in (res.stdout + res.stderr):
                return str(p)
        except Exception:
            continue
    return None


def _xtb_cache_dir() -> Path:
    base = Path(os.environ.get("AGRODOCK_CACHE_DIR") or "/tmp/agrodock_cache") / "xtb"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp_{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / n


def _place_hydrogens_for_center(
    center: np.ndarray,
    neighbors: Sequence[np.ndarray],
    n_h: int,
    bond_len: float = 1.09,
) -> List[np.ndarray]:
    """根据中心重原子与已成键重原子邻居的几何关系，放置 n_h 个无碰撞氢原子。"""
    if n_h <= 0:
        return []
    if not neighbors:
        dirs = [
            np.array([1.0, 0.0, 0.0]),
            np.array([-0.5, 0.8660254, 0.0]),
            np.array([-0.5, -0.8660254, 0.0]),
        ]
        return [center + bond_len * d for d in dirs[:n_h]]

    if len(neighbors) == 1:
        axis = _norm_vec(center - neighbors[0])
        arb = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
        u = _norm_vec(np.cross(axis, arb))
        v = _norm_vec(np.cross(axis, u))
        if n_h == 1:
            # 羟基 / 炔碳等：弯折角 109.5 deg
            d = _norm_vec(0.333 * axis + 0.9428 * u)
            return [center + bond_len * d]
        if n_h == 2:
            # 端烯 =CH2：120 deg 平面分布
            d1 = _norm_vec(0.5 * axis + 0.8660254 * u)
            d2 = _norm_vec(0.5 * axis - 0.8660254 * u)
            return [center + bond_len * d1, center + bond_len * d2]
        # 甲基 -CH3：标准四面体 109.47 deg
        c_ax = 0.333333
        s_ax = 0.942809
        out = []
        for k in range(3):
            ang = 2.0 * math.pi * k / 3.0
            d = _norm_vec(c_ax * axis + s_ax * (math.cos(ang) * u + math.sin(ang) * v))
            out.append(center + bond_len * d)
        return out

    if len(neighbors) == 2:
        v1 = _norm_vec(neighbors[0] - center)
        v2 = _norm_vec(neighbors[1] - center)
        bis = v1 + v2
        out_dir = _norm_vec(-bis) if float(np.linalg.norm(bis)) > 1e-4 else _norm_vec(np.cross(v1, np.array([0.0, 0.0, 1.0])))
        if n_h == 1:
            return [center + bond_len * out_dir]
        # 亚甲基 -CH2-
        perp = _norm_vec(np.cross(v1 - v2, out_dir))
        if float(np.linalg.norm(np.cross(v1 - v2, out_dir))) < 1e-4:
            arb = np.array([0.0, 1.0, 0.0]) if abs(out_dir[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
            perp = _norm_vec(np.cross(out_dir, arb))
        c_ang = math.cos(math.radians(54.735))
        s_ang = math.sin(math.radians(54.735))
        return [
            center + bond_len * _norm_vec(c_ang * out_dir + s_ang * perp),
            center + bond_len * _norm_vec(c_ang * out_dir - s_ang * perp),
        ]

    # 3 个邻居：四面体叔氢
    avg = sum(_norm_vec(nb - center) for nb in neighbors[:3])
    return [center + bond_len * _norm_vec(-avg)]


def _parse_mol_from_sdf(ligand_sdf: Any) -> Optional[Chem.Mol]:
    if ligand_sdf is None:
        return None
    if isinstance(ligand_sdf, Chem.Mol):
        return Chem.Mol(ligand_sdf)
    txt = str(ligand_sdf)
    if "\n" not in txt and len(txt.strip()) < 512 and Path(txt.strip()).is_file():
        txt = Path(txt.strip()).read_text(encoding="utf-8", errors="ignore")
    block = txt.split("$$$$")[0]
    mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
    return mol


def _extract_ligand_atoms(mol: Chem.Mol) -> Tuple[List[Tuple[str, np.ndarray]], np.ndarray, int]:
    """确保配体携带完整三维氢原子并计算准确形式电荷。"""
    m_h = Chem.AddHs(mol, addCoords=True)
    conf = m_h.GetConformer()
    atoms: List[Tuple[str, np.ndarray]] = []
    heavy_pts: List[np.ndarray] = []
    for i in range(m_h.GetNumAtoms()):
        at = m_h.GetAtomWithIdx(i)
        sym = at.GetSymbol().upper()
        p = conf.GetAtomPosition(i)
        pt = np.array([float(p.x), float(p.y), float(p.z)], dtype=float)
        atoms.append((sym, pt))
        if sym != "H":
            heavy_pts.append(pt)
    if not heavy_pts:
        heavy_pts = [pt for _, pt in atoms]
    charge = int(Chem.GetFormalCharge(m_h))
    return atoms, np.asarray(heavy_pts, dtype=float), charge


def _prepare_hem_atoms(
    hem_recs: List[Dict[str, Any]],
) -> Tuple[List[Tuple[str, np.ndarray]], int, int]:
    """对 HEM/HEC/HEA/HEB 辅因子按原卟啉 IX 标准价态几何补氢，并返回总形式电荷与基础 UHF。"""
    coords = np.asarray([r["xyz"] for r in hem_recs], dtype=float)
    by_name = {str(r.get("atom_name") or "").upper(): r for r in hem_recs}
    atoms: List[Tuple[str, np.ndarray]] = []
    for r in hem_recs:
        el = str(r.get("elem") or "C").upper()
        if el == "H":
            continue
        atoms.append((el, np.asarray(r["xyz"], dtype=float)))

    # 根据重原子成键邻居几何（< 1.85 A，FE 排除外）补氢；若末端残缺（< 期望邻居）按闭壳安全削减
    n_heavy = len(hem_recs)
    for i, r in enumerate(hem_recs):
        aname = str(r.get("atom_name") or "").upper()
        el = str(r.get("elem") or "").upper()
        if el in ("H", "FE"):
            continue
        n_exp_h = _HEM_EXPECTED_HYD.get(aname)
        if n_exp_h is None or n_exp_h <= 0:
            continue
        pt_i = np.asarray(r["xyz"], dtype=float)
        nbrs = []
        for j, rj in enumerate(hem_recs):
            if i == j or str(rj.get("elem") or "").upper() in ("H", "FE"):
                continue
            d = float(np.linalg.norm(np.asarray(rj["xyz"], dtype=float) - pt_i))
            if 0.6 <= d <= 1.80:
                nbrs.append(np.asarray(rj["xyz"], dtype=float))
        # 若某原卟啉碳原子在 PDB 中缺失邻居导致孤立，跳过避免自由基
        if not nbrs:
            continue
        for hp in _place_hydrogens_for_center(pt_i, nbrs, n_exp_h, bond_len=1.09):
            atoms.append(("H", hp))

    # 计算实际含有的完整丙酸羧基数以严格核算 HEM 形式电荷：Fe(+2) + porphyrin(-2) + propionates(-1 each)
    n_prop = 0
    if "O1A" in by_name and "O2A" in by_name:
        n_prop += 1
    if "O1D" in by_name and "O2D" in by_name:
        n_prop += 1
    hem_charge = -n_prop
    return atoms, hem_charge, 0


def _collect_protein_cluster_residues(
    prot_recs: List[Dict[str, Any]],
    lig_heavy_pts: np.ndarray,
    metal_pts: np.ndarray,
    *,
    cluster_radius_A: float,
    forced_residue_keys: Optional[Set[Tuple[str, int]]] = None,
) -> Set[Tuple[str, int]]:
    """收集口袋周围残基集合，并强制纳入口袋金属的直接配位蛋白残基（<= 2.65 A）。"""
    by_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in prot_recs:
        if r.get("elem") == "H":
            continue
        rk = (str(r["res_key"][0]).strip(), int(r["res_key"][1]))
        by_res[rk].append(r)

    chosen: Set[Tuple[str, int]] = set(forced_residue_keys or set())
    if forced_residue_keys is None:
        for rk, ats in by_res.items():
            pts = np.asarray([a["xyz"] for a in ats], dtype=float)
            dmin = float(np.min(np.linalg.norm(pts[:, None, :] - lig_heavy_pts[None, :, :], axis=-1)))
            if dmin <= float(cluster_radius_A):
                chosen.add(rk)

    # 强制补齐直接配位金属/血红素的蛋白配体残基（如 CYP51 CYS463、HPPD HIS226/HIS308/GLU394）
    if len(metal_pts) > 0:
        for rk, ats in by_res.items():
            pts = np.asarray([a["xyz"] for a in ats if str(a.get("elem") or "") in {"N", "O", "S"}], dtype=float)
            if len(pts) == 0:
                continue
            dm = float(np.min(np.linalg.norm(pts[:, None, :] - metal_pts[None, :, :], axis=-1)))
            if dm <= 2.65:
                chosen.add(rk)
    return chosen


def _unlimit_stack() -> None:
    """解除子进程栈空间软限制，避免 500+ 原子体系在 GFN2-xTB SCC 后段出现 SIGSEGV (-11)。"""
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_STACK)
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    except Exception:
        pass


def _optimize_pocket_hydrogens_in_field(
    top: Any,
    coords_A: np.ndarray,
    metal_pts: np.ndarray,
    ligand_mol: Optional[Chem.Mol],
    *,
    flexible_h_keys: Optional[Set[Tuple[str, int]]] = None,
) -> np.ndarray:
    """固定重原子并在配体 Gasteiger 与金属外场下执行确定性纯 H 能量最小化（CPU < 0.08 s）。"""
    try:
        from openmm import (
            Context,
            CustomNonbondedForce,
            LocalEnergyMinimizer,
            NonbondedForce,
            Platform,
            Vec3,
            VerletIntegrator,
        )
        from openmm.app import ForceField, NoCutoff
        from openmm.unit import Quantity, elementary_charge, nanometer
    except Exception:
        return coords_A

    mobile_h_indices: List[int] = []
    heavy_or_locked_indices: List[int] = []
    for ch_obj in top.chains():
        ch_id = str(ch_obj.id).strip() or "A"
        for res in ch_obj.residues():
            try:
                rn_int = int(str(res.id).strip())
            except ValueError:
                rn_int = 0
            key = (ch_id, rn_int)
            allow_res_h = flexible_h_keys is None or key in flexible_h_keys
            for a in res.atoms():
                is_h = a.element is not None and a.element.atomic_number == 1
                if is_h and allow_res_h:
                    mobile_h_indices.append(int(a.index))
                else:
                    heavy_or_locked_indices.append(int(a.index))

    if not mobile_h_indices:
        return coords_A

    ext_sites: List[Tuple[np.ndarray, float, float]] = []
    if ligand_mol is not None:
        m_h = Chem.AddHs(Chem.Mol(ligand_mol), addCoords=True)
        try:
            AllChem.ComputeGasteigerCharges(m_h)
        except Exception:
            pass
        if m_h.GetNumConformers() > 0:
            conf = m_h.GetConformer()
            for i in range(m_h.GetNumAtoms()):
                at = m_h.GetAtomWithIdx(i)
                pt = conf.GetAtomPosition(i)
                xyz_nm = np.array([float(pt.x), float(pt.y), float(pt.z)], dtype=float) * 0.1
                r0_nm = 0.17 if at.GetAtomicNum() == 1 else 0.22
                ql = 0.0
                if at.HasProp("_GasteigerCharge"):
                    try:
                        v = float(at.GetDoubleProp("_GasteigerCharge"))
                        if math.isfinite(v):
                            ql = v
                    except Exception:
                        pass
                ext_sites.append((xyz_nm, r0_nm, ql))

    for mpt in metal_pts:
        ext_sites.append((np.asarray(mpt, dtype=float) * 0.1, 0.24, 0.0))

    if not ext_sites:
        return coords_A

    try:
        ff = ForceField("amber14-all.xml")
        system = ff.createSystem(top, nonbondedMethod=NoCutoff, constraints=None)
        for idx in heavy_or_locked_indices:
            system.setParticleMass(idx, 0.0)

        nb = next((f for f in system.getForces() if isinstance(f, NonbondedForce)), None)
        n_prot = int(top.getNumAtoms())
        qh_list = [
            float(nb.getParticleParameters(i)[0].value_in_unit(elementary_charge)) if nb is not None else 0.0
            for i in range(n_prot)
        ]

        ext_nb = CustomNonbondedForce(
            "400.0*step(max(r01,r02)-r)*(max(r01,r02)-r)^2 + 80.0*q1*q2/(r+0.05)*exp(-r/0.4)"
        )
        ext_nb.setNonbondedMethod(CustomNonbondedForce.NoCutoff)
        ext_nb.addPerParticleParameter("q")
        ext_nb.addPerParticleParameter("r0")
        for i in range(n_prot):
            ext_nb.addParticle([qh_list[i], 0.0])

        pos_vec: List[Vec3] = [
            Vec3(float(coords_A[i, 0]) * 0.1, float(coords_A[i, 1]) * 0.1, float(coords_A[i, 2]) * 0.1)
            for i in range(n_prot)
        ]
        ext_indices: Set[int] = set()
        for xyz_nm, r0_nm, ql in ext_sites:
            idx_e = int(system.addParticle(0.0))
            if nb is not None:
                nb.addParticle(0.0, 0.1, 0.0)
            ext_nb.addParticle([float(ql), float(r0_nm)])
            pos_vec.append(Vec3(float(xyz_nm[0]), float(xyz_nm[1]), float(xyz_nm[2])))
            ext_indices.add(idx_e)

        ext_nb.addInteractionGroup(set(mobile_h_indices), ext_indices)
        system.addForce(ext_nb)

        ctx = Context(system, VerletIntegrator(0.001), Platform.getPlatformByName("CPU"), {"Threads": "1"})
        ctx.setPositions(Quantity(pos_vec, nanometer))
        LocalEnergyMinimizer.minimize(ctx, 0.1, 250)
        opt_nm = ctx.getState(getPositions=True).getPositions().value_in_unit(nanometer)
        del ctx
        return np.asarray([[float(opt_nm[i].x), float(opt_nm[i].y), float(opt_nm[i].z)] for i in range(n_prot)], dtype=float) * 10.0
    except Exception:
        return coords_A


def _build_neutral_capped_protein_atoms(
    prot_recs: List[Dict[str, Any]],
    lines: List[str],
    chosen_keys: Set[Tuple[str, int]],
    metal_pts: np.ndarray,
    *,
    ph: float = 7.4,
    propka_overrides: Optional[Dict[str, str]] = None,
    ligand_mol: Optional[Chem.Mol] = None,
    reference_h_map: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None,
    flexible_h_keys: Optional[Set[Tuple[str, int]]] = None,
    h_map_out: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None,
) -> Tuple[List[Tuple[str, np.ndarray]], int]:
    """抽出选中蛋白残基、PDBFixer 补原子并做中性断链封端与金属氢冲突清洗。"""
    from pdbfixer import PDBFixer

    if not chosen_keys:
        return [], 0

    by_res: Dict[Tuple[str, int, str, str], List[Dict[str, Any]]] = defaultdict(list)
    order: List[Tuple[str, int, str, str]] = []
    for r in prot_recs:
        if r.get("elem") == "H":
            continue
        rk2 = (str(r["res_key"][0]).strip(), int(r["res_key"][1]))
        if rk2 not in chosen_keys:
            continue
        rk = r["res_key"]
        if rk not in by_res:
            order.append(rk)
        by_res[rk].append(r)

    if not order:
        return [], 0

    # 判断配位金属的 HIS 应置为 HID（ND1 质子化、NE2 脱质子配位）或 HIE（反之）
    metal_his_state: Dict[Tuple[str, int], str] = {}
    if len(metal_pts) > 0:
        for rk in order:
            if rk[3] not in {"HIS", "HID", "HIE", "HIP"}:
                continue
            d_nd1, d_ne2 = 99.0, 99.0
            for r in by_res[rk]:
                an = str(r.get("atom_name") or "").upper()
                if an == "ND1":
                    d_nd1 = float(np.min(np.linalg.norm(metal_pts - r["xyz"][None, :], axis=1)))
                elif an == "NE2":
                    d_ne2 = float(np.min(np.linalg.norm(metal_pts - r["xyz"][None, :], axis=1)))
            if min(d_nd1, d_ne2) <= 2.65:
                # PDBFixer 会直接读取 HID/HIE 残基名设置质子位置，若 PDBFixer 不识 HID 则后续清洗保障
                metal_his_state[(rk[0], int(rk[1]))] = "HID" if d_ne2 <= d_nd1 else "HIE"

    propka_map = {str(k): str(v).upper() for k, v in (propka_overrides or {}).items()}
    order.sort(key=lambda x: (x[0], int(x[1])))

    pdb_lines: List[str] = []
    prev_ch: Optional[str] = None
    prev_rn: Optional[int] = None
    for rk in order:
        ch, rn, _, resn = rk
        if prev_ch is not None and (ch != prev_ch or (prev_rn is not None and (rn - prev_rn) > 1)):
            pdb_lines.append("TER")
        ov_key = f"{ch}:{rn}"
        eff_resn = metal_his_state.get((ch, int(rn))) or propka_map.get(ov_key) or resn
        if eff_resn in {"HID", "HIE", "HIP"}:
            # PDBFixer 对标准 PDB 三字母名 HIS 最兼容，若传入 HIE/HID 可能报错，质子位置在后处理精确修正
            pdb_resn = "HIS"
        elif eff_resn in {"ASH"}:
            pdb_resn = "ASP"
        elif eff_resn in {"GLH"}:
            pdb_resn = "GLU"
        elif eff_resn in {"LYN"}:
            pdb_resn = "LYS"
        else:
            pdb_resn = eff_resn
        for r in by_res[rk]:
            raw = lines[r["line_idx"]]
            if len(raw) > 16 and raw[16] not in (" ", ""):
                raw = raw[:16] + " " + raw[17:]
            raw = raw[:17] + f"{pdb_resn:>3s}" + raw[20:]
            pdb_lines.append(raw)
        prev_ch = ch
        prev_rn = rn
    pdb_lines.append("TER")
    pdb_lines.append("END")

    with tempfile.TemporaryDirectory(prefix="xtb_prot_") as td:
        tmp_pdb = Path(td) / "cluster_raw.pdb"
        tmp_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
        fixer = PDBFixer(filename=str(tmp_pdb))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        rng_state = random.getstate()
        random.seed(42)
        try:
            fixer.addMissingHydrogens(float(ph))
        finally:
            random.setstate(rng_state)

        top = fixer.topology
        pos_nm = fixer.positions
        from openmm.unit import nanometer

        coords_A = np.asarray(pos_nm.value_in_unit(nanometer), dtype=float) * 10.0

        # 若提供参考 WT 氢映射，仅对重原子未明显移动（<= 0.03 A）的远侧非突变残基复用绝对 H 坐标，
        # 重原子已移动的残基自动释放给配体在场确定性 H 最小化，避免键长撕裂伪势能
        eff_flex_keys = set(flexible_h_keys) if flexible_h_keys is not None else None
        if reference_h_map:
            if eff_flex_keys is None:
                eff_flex_keys = set()
            for ch_obj in top.chains():
                ch_id = str(ch_obj.id).strip() or "A"
                for res in ch_obj.residues():
                    try:
                        rn_int = int(str(res.id).strip())
                    except ValueError:
                        rn_int = 0
                    rk = (ch_id, rn_int)
                    if rk in eff_flex_keys:
                        continue
                    heavy_moved = False
                    for a in res.atoms():
                        if a.element is not None and a.element.atomic_number > 1:
                            ref_hv = reference_h_map.get((ch_id, rn_int, f"HV:{a.name.upper()}"))
                            if ref_hv is not None and float(np.linalg.norm(coords_A[a.index] - np.asarray(ref_hv, dtype=float))) > 0.03:
                                heavy_moved = True
                                break
                    if heavy_moved:
                        eff_flex_keys.add(rk)
                        continue
                    for a in res.atoms():
                        if a.element is not None and a.element.atomic_number == 1:
                            ref_xyz = reference_h_map.get((ch_id, rn_int, a.name.upper()))
                            if ref_xyz is not None:
                                coords_A[a.index] = np.asarray(ref_xyz, dtype=float)

        if ligand_mol is not None or len(metal_pts) > 0:
            coords_A = _optimize_pocket_hydrogens_in_field(
                top, coords_A, metal_pts, ligand_mol, flexible_h_keys=eff_flex_keys,
            )

        if h_map_out is not None:
            for ch_obj in top.chains():
                ch_id = str(ch_obj.id).strip() or "A"
                for res in ch_obj.residues():
                    try:
                        rn_int = int(str(res.id).strip())
                    except ValueError:
                        rn_int = 0
                    for a in res.atoms():
                        if a.element is not None and a.element.atomic_number == 1:
                            h_map_out[(ch_id, rn_int, a.name.upper())] = coords_A[a.index].copy()
                        elif a.element is not None and a.element.atomic_number > 1:
                            h_map_out[(ch_id, rn_int, f"HV:{a.name.upper()}")] = coords_A[a.index].copy()

        # 确定每条链/连续碎片的首尾残基索引以做中性断链封端（-NH2 / -COOH）
        chains = list(top.chains())
        atoms_out: List[Tuple[str, np.ndarray]] = []
        prot_charge = 0

        for ch_obj in chains:
            res_list = list(ch_obj.residues())
            if not res_list:
                continue
            for idx_r, res in enumerate(res_list):
                is_nterm = idx_r == 0
                is_cterm = idx_r == len(res_list) - 1
                ch_id = str(ch_obj.id).strip() or "A"
                try:
                    rn_int = int(str(res.id).strip())
                except ValueError:
                    rn_int = 0
                ov_key = f"{ch_id}:{rn_int}"
                target_state = metal_his_state.get((ch_id, rn_int)) or propka_map.get(ov_key) or res.name.upper()

                res_atoms = list(res.atoms())
                atom_by_name = {a.name.upper(): a for a in res_atoms}

                # 确认是否存在 OXT（C端 -COO-）以及 N 端多余质子（H3 或 PRO H2）
                drop_atom_indices: Set[int] = set()
                extra_h_points: List[np.ndarray] = []

                if is_nterm:
                    if res.name.upper() == "PRO" and "H2" in atom_by_name and "H" in atom_by_name:
                        drop_atom_indices.add(atom_by_name["H2"].index)
                    elif "H3" in atom_by_name:
                        drop_atom_indices.add(atom_by_name["H3"].index)
                if is_cterm and "OXT" in atom_by_name and "C" in atom_by_name:
                    oxt_pt = coords_A[atom_by_name["OXT"].index]
                    c_pt = coords_A[atom_by_name["C"].index]
                    # 给 C-端 OXT 补 1 个羟基氢变为中性 -COOH（消除裸 -COO- 表面电荷干扰）
                    h_list = _place_hydrogens_for_center(oxt_pt, [c_pt], 1, bond_len=0.97)
                    extra_h_points.extend(h_list)

                # PROPKA 与金属配位质子化校正
                res_q = _AA_STD_CHARGE.get(target_state, 0)
                if target_state == "HIS" and "HD1" in atom_by_name and "HE2" in atom_by_name:
                    res_q = 1
                elif target_state == "HID":
                    res_q = 0
                    if "HE2" in atom_by_name:
                        drop_atom_indices.add(atom_by_name["HE2"].index)
                    if "HD1" not in atom_by_name and "ND1" in atom_by_name:
                        nd1_pt = coords_A[atom_by_name["ND1"].index]
                        nbs = [coords_A[atom_by_name[n].index] for n in ("CG", "CE1") if n in atom_by_name]
                        if nbs:
                            extra_h_points.extend(_place_hydrogens_for_center(nd1_pt, nbs, 1, bond_len=1.01))
                elif target_state == "HIE":
                    res_q = 0
                    if "HD1" in atom_by_name:
                        drop_atom_indices.add(atom_by_name["HD1"].index)
                    if "HE2" not in atom_by_name and "NE2" in atom_by_name:
                        ne2_pt = coords_A[atom_by_name["NE2"].index]
                        nbs = [coords_A[atom_by_name[n].index] for n in ("CD2", "CE1") if n in atom_by_name]
                        if nbs:
                            extra_h_points.extend(_place_hydrogens_for_center(ne2_pt, nbs, 1, bond_len=1.01))
                elif target_state == "ASH" and "OD2" in atom_by_name and "CG" in atom_by_name:
                    res_q = 0
                    extra_h_points.extend(_place_hydrogens_for_center(
                        coords_A[atom_by_name["OD2"].index], [coords_A[atom_by_name["CG"].index]], 1, bond_len=0.97,
                    ))
                elif target_state == "GLH" and "OE2" in atom_by_name and "CD" in atom_by_name:
                    res_q = 0
                    extra_h_points.extend(_place_hydrogens_for_center(
                        coords_A[atom_by_name["OE2"].index], [coords_A[atom_by_name["CD"].index]], 1, bond_len=0.97,
                    ))

                # 通用金属近邻极性 H 碰撞清洗（如 CYP51 CYS463 SG-HG 距离 HEM FE < 1.85 A -> 硫醇盐 -1）
                if len(metal_pts) > 0:
                    if res.name.upper() == "CYS" and "SG" in atom_by_name and "HG" in atom_by_name:
                        d_sg_m = float(np.min(np.linalg.norm(metal_pts - coords_A[atom_by_name["SG"].index][None, :], axis=1)))
                        if d_sg_m <= 2.65:
                            drop_atom_indices.add(atom_by_name["HG"].index)
                            res_q = -1
                    elif res.name.upper() == "TYR" and "OH" in atom_by_name and "HH" in atom_by_name:
                        d_oh_m = float(np.min(np.linalg.norm(metal_pts - coords_A[atom_by_name["OH"].index][None, :], axis=1)))
                        if d_oh_m <= 2.40:
                            drop_atom_indices.add(atom_by_name["HH"].index)
                            res_q = -1

                prot_charge += res_q
                for a in res_atoms:
                    if a.index in drop_atom_indices:
                        continue
                    el = (a.element.symbol if a.element is not None else a.name[0]).upper()
                    atoms_out.append((el, coords_A[a.index]))
                for hp in extra_h_points:
                    atoms_out.append(("H", hp))

        return atoms_out, prot_charge


def _select_cluster_bridge_waters(
    prot_recs: List[Dict[str, Any]],
    het_pts: np.ndarray,
    lig_mol: Chem.Mol,
    chosen_keys: Set[Tuple[str, int]],
    *,
    max_waters: int = 2,
) -> List[Tuple[str, np.ndarray]]:
    """选择落在口袋残基簇内且同时桥联配体与受体的保守结构水分子（以中性 HOH 坐标返回）。"""
    if max_waters <= 0:
        return []
    sub_prot = [r for r in prot_recs if (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in chosen_keys]
    heavy_lig_idx = [i for i in range(lig_mol.GetNumAtoms()) if lig_mol.GetAtomWithIdx(i).GetSymbol().upper() != "H"]
    sites = _find_bridge_water_sites(sub_prot, het_pts, lig_mol, heavy_lig_idx, max_waters=max_waters)
    water_atoms: List[Tuple[str, np.ndarray]] = []
    for wpt in sites[:max_waters]:
        water_atoms.append(("O", np.asarray(wpt, dtype=float)))
        water_atoms.append(("H", np.asarray(wpt, dtype=float) + np.array([0.757, 0.586, 0.0], dtype=float)))
        water_atoms.append(("H", np.asarray(wpt, dtype=float) + np.array([-0.757, 0.586, 0.0], dtype=float)))
    return water_atoms


def _build_cluster_components(
    receptor_pdb: str | Path,
    ligand_sdf: Any,
    *,
    cluster_radius_A: float = 5.5,
    forced_residue_keys: Optional[Set[Tuple[str, int]]] = None,
    propka_overrides: Optional[Dict[str, str]] = None,
    include_bridge_waters: bool = False,
    max_bridge_waters: int = 2,
    reference_h_map: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None,
    flexible_h_keys: Optional[Set[Tuple[str, int]]] = None,
) -> Dict[str, Any]:
    """构建同坐标架下的受体口袋簇与配体原子集，保证元素、电荷与奇偶电子精确。"""
    rec_path = Path(receptor_pdb)
    mol = _parse_mol_from_sdf(ligand_sdf)
    if not rec_path.is_file() or mol is None:
        return {"ok": False, "reason": "invalid_input"}

    lig_atoms, lig_heavy_pts, lig_charge = _extract_ligand_atoms(mol)
    lines, records = _parse_pdb_lines_for_relax(rec_path)
    prot_recs = [r for r in records if not r.get("is_het")]
    het_recs = [r for r in records if r.get("is_het") and str(r.get("resname") or "").upper() not in _WATER_RESNAMES]

    # 1. 识别口袋内的金属与支持辅因子
    metal_pts_list: List[np.ndarray] = []
    cofactor_groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in het_recs:
        resn = str(r.get("resname") or "").upper()
        if resn in _UNSUPPORTED_POLYMETAL_CLUSTERS:
            continue
        el = str(r.get("elem") or "").upper()
        if resn in _METAL_CHARGES and el == resn:
            d = float(np.min(np.linalg.norm(lig_heavy_pts - r["xyz"][None, :], axis=1)))
            if d <= float(cluster_radius_A) + 0.5:
                cofactor_groups[(resn, str(r.get("chain") or ""), int(r.get("resnr") or 0))].append(r)
                metal_pts_list.append(r["xyz"])
        elif resn in {"HEM", "HEC", "HEA", "HEB"}:
            cofactor_groups[(resn, str(r.get("chain") or ""), int(r.get("resnr") or 0))].append(r)

    # 筛选确实落入配体邻域的血红素并将 FE 加入金属定位点
    kept_groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for gk, gr in cofactor_groups.items():
        if gk[0] in {"HEM", "HEC", "HEA", "HEB"}:
            gpts = np.asarray([x["xyz"] for x in gr], dtype=float)
            d = float(np.min(np.linalg.norm(gpts[:, None, :] - lig_heavy_pts[None, :, :], axis=-1)))
            if d <= float(cluster_radius_A):
                kept_groups[gk] = gr
                for x in gr:
                    if str(x.get("elem") or "").upper() == "FE":
                        metal_pts_list.append(x["xyz"])
        else:
            kept_groups[gk] = gr

    metal_pts = np.asarray(metal_pts_list, dtype=float) if metal_pts_list else np.zeros((0, 3), dtype=float)
    chosen_keys = _collect_protein_cluster_residues(
        prot_recs, lig_heavy_pts, metal_pts,
        cluster_radius_A=float(cluster_radius_A),
        forced_residue_keys=forced_residue_keys,
    )
    if not chosen_keys:
        return {"ok": False, "reason": "empty_pocket_cluster"}

    h_map_out: Dict[Tuple[str, int, str], np.ndarray] = {}
    prot_atoms, prot_charge = _build_neutral_capped_protein_atoms(
        prot_recs, lines, chosen_keys, metal_pts,
        propka_overrides=propka_overrides,
        ligand_mol=mol,
        reference_h_map=reference_h_map,
        flexible_h_keys=flexible_h_keys,
        h_map_out=h_map_out,
    )

    cof_atoms: List[Tuple[str, np.ndarray]] = []
    cof_charge = 0
    base_uhf = 0
    for gk, gr in kept_groups.items():
        if gk[0] in {"HEM", "HEC", "HEA", "HEB"}:
            h_atoms, h_q, h_uhf = _prepare_hem_atoms(gr)
            cof_atoms.extend(h_atoms)
            cof_charge += h_q
            base_uhf = max(base_uhf, h_uhf)
        elif gk[0] in _METAL_CHARGES:
            cof_atoms.append((gk[0], np.asarray(gr[0]["xyz"], dtype=float)))
            cof_charge += _METAL_CHARGES[gk[0]]
            base_uhf = max(base_uhf, _METAL_BASE_UHF.get(gk[0], 0))

    bridge_atoms: List[Tuple[str, np.ndarray]] = []
    bridge_count = 0
    if include_bridge_waters:
        het_pts = np.asarray([p for _, p in cof_atoms], dtype=float) if cof_atoms else np.zeros((0, 3), dtype=float)
        bridge_atoms = _select_cluster_bridge_waters(
            prot_recs, het_pts, mol, chosen_keys, max_waters=int(max_bridge_waters),
        )
        bridge_count = len(bridge_atoms) // 3

    rec_atoms = prot_atoms + cof_atoms + bridge_atoms
    rec_charge = int(prot_charge + cof_charge)

    return {
        "ok": True,
        "rec_atoms": rec_atoms,
        "rec_charge": rec_charge,
        "lig_atoms": lig_atoms,
        "lig_charge": int(lig_charge),
        "base_uhf": int(base_uhf),
        "used_residue_keys": sorted(chosen_keys),
        "bridge_water_count": int(bridge_count),
        "metal_count": int(len(metal_pts)),
        "has_heme_in_cluster": any(gk[0] in {"HEM", "HEC", "HEA", "HEB"} for gk in kept_groups),
        "metal_pts_list": metal_pts.tolist() if len(metal_pts) > 0 else [],
        "direct_metal_coord": bool(
            len(metal_pts) > 0
            and float(np.min(np.linalg.norm(metal_pts[:, None, :] - lig_heavy_pts[None, :, :], axis=-1))) <= 3.2
        ),
        "h_map": h_map_out,
    }


def _atoms_to_xyz(atoms: Sequence[Tuple[str, np.ndarray]], comment: str = "agrodock_xtb") -> str:
    lines = [str(len(atoms)), comment]
    for el, pt in atoms:
        lines.append(f"{el:<2s} {float(pt[0]):12.6f} {float(pt[1]):12.6f} {float(pt[2]):12.6f}")
    return "\n".join(lines) + "\n"


def _aligned_uhf(atoms: Sequence[Tuple[str, np.ndarray]], charge: int, base_uhf: int) -> int:
    z_sum = sum(_ELEM_Z.get(el.upper(), 6) for el, _ in atoms)
    n_elec = int(z_sum - int(charge))
    uhf = max(0, int(base_uhf))
    if (n_elec % 2) != (uhf % 2):
        uhf = uhf + 1 if uhf == 0 else uhf - 1
    if uhf > max(0, n_elec):
        uhf = n_elec % 2
    return int(uhf)


def _run_xtb_sp(
    atoms: Sequence[Tuple[str, np.ndarray]],
    charge: int,
    base_uhf: int,
    *,
    gfn: str = "2",
    solvent: str = "water",
    etemp: float = 300.0,
    timeout: int = 120,
    xtb_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """执行带电子奇偶对齐、失败重温尝试及磁盘原子缓存的 GFN2-xTB 单点能计算。"""
    bin_path = xtb_bin or resolve_xtb_binary()
    if not bin_path:
        return {"ok": False, "reason": "xtb_binary_missing"}

    xyz_text = _atoms_to_xyz(atoms)
    uhf = _aligned_uhf(atoms, charge, base_uhf)

    q_xyz = "\n".join(f"{el}:{pt[0]:.2f},{pt[1]:.2f},{pt[2]:.2f}" for el, pt in atoms)
    cache_key = hashlib.sha256(
        f"xtb_v2|gfn={gfn}|solv={solvent}|q={charge}|uhf={uhf}|qxyz={q_xyz}".encode("utf-8")
    ).hexdigest()[:32]
    cache_path = _xtb_cache_dir() / f"{cache_key}.json"
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("ok") and cached.get("energy_eh") is not None:
                cached["from_cache"] = True
                return cached
        except Exception:
            pass

    omp_threads = str(os.environ.get("AGRODOCK_XTB_THREADS") or "8")
    env = dict(os.environ, OMP_NUM_THREADS=omp_threads, MKL_NUM_THREADS=omp_threads, OMP_STACKSIZE="2G")

    # 两轮收敛策略：标准 300 K -> 升温电子展宽 1000 K（含开壳金属多态探测）
    attempts: List[Tuple[int, float, int]] = [(uhf, float(etemp), 300), (uhf, 1000.0, 500)]
    if base_uhf > 0 or any(el.upper() in {"FE", "CO", "MN", "NI", "CU"} for el, _ in atoms):
        alt_uhf = max(0, uhf - 2) if uhf >= 2 else uhf + 2
        attempts.append((alt_uhf, 800.0, 500))

    t0 = time.monotonic()
    last_err = ""
    with tempfile.TemporaryDirectory(prefix="xtb_sp_") as td:
        xyz_p = Path(td) / "mol.xyz"
        xyz_p.write_text(xyz_text, encoding="utf-8")
        for u_try, et_try, max_iter in attempts:
            cmd = [
                bin_path, str(xyz_p), "--gfn", str(gfn), "--sp",
                "--chrg", str(int(charge)), "--uhf", str(int(u_try)),
                "--etemp", str(float(et_try)), "--iterations", str(int(max_iter)),
            ]
            if solvent and str(solvent).lower() not in {"none", "vacuum", ""}:
                cmd.extend(["--alpb", str(solvent)])
            try:
                proc = subprocess.run(
                    cmd, cwd=td, env=env, capture_output=True, text=True, timeout=timeout,
                    preexec_fn=_unlimit_stack,
                )
            except subprocess.TimeoutExpired:
                last_err = "xtb_timeout"
                continue
            energy_eh = None
            for ln in proc.stdout.splitlines():
                if "TOTAL ENERGY" in ln:
                    parts = ln.split()
                    for idx, tok in enumerate(parts):
                        if tok == "Eh" and idx > 0:
                            try:
                                energy_eh = float(parts[idx - 1])
                            except ValueError:
                                pass
            if proc.returncode == 0 and energy_eh is not None and math.isfinite(energy_eh):
                out = {
                    "ok": True,
                    "energy_eh": float(energy_eh),
                    "charge": int(charge),
                    "uhf_used": int(u_try),
                    "etemp_used": float(et_try),
                    "n_atoms": len(atoms),
                    "wall_s": round(time.monotonic() - t0, 3),
                    "from_cache": False,
                }
                _atomic_write_json(cache_path, out)
                return out
            last_err = (proc.stderr or proc.stdout or "")[-240:].strip()

    return {"ok": False, "reason": "xtb_scc_failed", "detail": last_err, "wall_s": round(time.monotonic() - t0, 3)}


def compute_xtb_pocket_binding_energy(
    receptor_pdb: str | Path,
    ligand_sdf: Any,
    *,
    cluster_radius_A: float = 5.5,
    forced_residue_keys: Optional[Set[Tuple[str, int]]] = None,
    solvent: str = "water",
    propka_overrides: Optional[Dict[str, str]] = None,
    include_bridge_waters: bool = False,
    reference_h_map: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None,
    flexible_h_keys: Optional[Set[Tuple[str, int]]] = None,
    _h_map_out: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None,
) -> Dict[str, Any]:
    """用 GFN2-xTB 计算口袋簇水平单点结合能 ΔE_bind = E_complex - E_receptor - E_ligand (kcal/mol)。"""
    t0 = time.monotonic()
    xtb_bin = resolve_xtb_binary()
    if not xtb_bin:
        return {"ok": False, "reason": "xtb_binary_missing"}

    comp = _build_cluster_components(
        receptor_pdb, ligand_sdf,
        cluster_radius_A=float(cluster_radius_A),
        forced_residue_keys=forced_residue_keys,
        propka_overrides=propka_overrides,
        include_bridge_waters=include_bridge_waters,
        reference_h_map=reference_h_map,
        flexible_h_keys=flexible_h_keys,
    )
    if not comp.get("ok"):
        return comp
    if _h_map_out is not None and isinstance(comp.get("h_map"), dict):
        _h_map_out.update(comp["h_map"])

    rec_atoms = comp["rec_atoms"]
    lig_atoms = comp["lig_atoms"]
    rec_q = int(comp["rec_charge"])
    lig_q = int(comp["lig_charge"])
    base_uhf = int(comp["base_uhf"])

    e_comp = _run_xtb_sp(rec_atoms + lig_atoms, rec_q + lig_q, base_uhf, solvent=solvent, xtb_bin=xtb_bin)
    if not e_comp.get("ok"):
        return {"ok": False, "reason": f"complex_{e_comp.get('reason')}", "detail": e_comp.get("detail")}

    e_rec = _run_xtb_sp(rec_atoms, rec_q, base_uhf, solvent=solvent, xtb_bin=xtb_bin)
    if not e_rec.get("ok"):
        return {"ok": False, "reason": f"receptor_{e_rec.get('reason')}", "detail": e_rec.get("detail")}

    e_lig = _run_xtb_sp(lig_atoms, lig_q, 0, solvent=solvent, xtb_bin=xtb_bin)
    if not e_lig.get("ok"):
        return {"ok": False, "reason": f"ligand_{e_lig.get('reason')}", "detail": e_lig.get("detail")}

    dg_kcal = (float(e_comp["energy_eh"]) - float(e_rec["energy_eh"]) - float(e_lig["energy_eh"])) * HARTREE_TO_KCAL
    return {
        "ok": True,
        "dg_xtb_kcal": round(dg_kcal, 3),
        "e_complex_eh": float(e_comp["energy_eh"]),
        "e_rec_eh": float(e_rec["energy_eh"]),
        "e_lig_eh": float(e_lig["energy_eh"]),
        "n_cluster_atoms": len(rec_atoms) + len(lig_atoms),
        "cluster_charge": rec_q + lig_q,
        "uhf": int(e_comp["uhf_used"]),
        "used_residue_keys": [(str(c), int(r)) for c, r in comp["used_residue_keys"]],
        "bridge_water_count": int(comp["bridge_water_count"]),
        "metal_count": int(comp["metal_count"]),
        "wall_s": round(time.monotonic() - t0, 3),
    }


def _symmetric_local_relax_for_xtb(
    pdb_path: Path,
    mol_in: Chem.Mol,
    target_keys: Set[Tuple[str, int]],
    out_pdb_path: Path,
    *,
    solvent_dielectric: float = 78.5,
) -> Tuple[Path, Chem.Mol]:
    """对常规非金属口袋微球（12 A）+ 配体执行 WT/Mut 对称轻度 OpenMM CPU 最小化，化解刚性局部冲突。"""
    try:
        from openmm import (
            Context,
            CustomExternalForce,
            LocalEnergyMinimizer,
            NonbondedForce,
            Platform,
            Vec3,
            VerletIntegrator,
        )
        from openmm.app import CutoffNonPeriodic, ForceField, HBonds, Modeller
        from openmm.unit import Quantity, nanometer
        from openff.toolkit import Molecule as OFFMolecule
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator
        from pdbfixer import PDBFixer

        lines, records = _parse_pdb_lines_for_relax(pdb_path)
        mol_noh = Chem.RemoveHs(Chem.Mol(mol_in))
        lig_h = Chem.AddHs(mol_noh, addCoords=True)
        heavy_idx = [i for i in range(lig_h.GetNumAtoms()) if lig_h.GetAtomWithIdx(i).GetAtomicNum() > 1]
        if not heavy_idx or lig_h.GetNumConformers() == 0:
            return pdb_path, mol_in
        conf_h = lig_h.GetConformer()
        lig_heavy_pts = np.asarray(
            [[conf_h.GetAtomPosition(i).x, conf_h.GetAtomPosition(i).y, conf_h.GetAtomPosition(i).z] for i in heavy_idx],
            dtype=float,
        )

        target_pts = np.asarray(
            [
                r["xyz"] for r in records
                if (not r.get("is_het"))
                and str(r.get("elem") or "") != "H"
                and (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in target_keys
            ],
            dtype=float,
        )
        target_nm = target_pts * 0.1 if len(target_pts) > 0 else np.zeros((0, 3), dtype=float)

        with tempfile.TemporaryDirectory(prefix="xtb_rel_") as td:
            sph_pdb = Path(td) / "sphere.pdb"
            sel_recs, _ = _extract_pocket_sphere_pdb(records, lines, lig_heavy_pts, sph_pdb, sphere_radius_A=12.0)
            if not sel_recs:
                return pdb_path, mol_in

            off_lig = OFFMolecule.from_rdkit(lig_h, allow_undefined_stereo=True)
            try:
                off_lig.assign_partial_charges(partial_charge_method="mmff94")
            except Exception:
                try:
                    off_lig.assign_partial_charges(partial_charge_method="gasteiger")
                except Exception:
                    pass
            smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_lig])
            ff = ForceField("amber14-all.xml")
            ff.registerTemplateGenerator(smirnoff.generator)

            fixer = PDBFixer(filename=str(sph_pdb))
            fixer.findMissingResidues()
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()
            rng_state = random.getstate()
            random.seed(42)
            try:
                fixer.addMissingHydrogens(7.4)
            finally:
                random.setstate(rng_state)

            modeller = Modeller(fixer.topology, fixer.positions)
            n_prot = modeller.topology.getNumAtoms()
            conf_nm = np.array(off_lig.conformers[0].magnitude) * 0.1
            lig_pos = Quantity([Vec3(float(p[0]), float(p[1]), float(p[2])) for p in conf_nm], nanometer)
            modeller.add(off_lig.to_topology().to_openmm(), lig_pos)
            n_tot = modeller.topology.getNumAtoms()

            system = ff.createSystem(
                modeller.topology,
                nonbondedMethod=CutoffNonPeriodic,
                nonbondedCutoff=1.0 * nanometer,
                constraints=HBonds,
            )
            nb = next((f for f in system.getForces() if isinstance(f, NonbondedForce)), None)
            if nb is not None:
                nb.setReactionFieldDielectric(float(solvent_dielectric))
            restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            restraint.addPerParticleParameter("k")
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")

            pos_nm = np.asarray([[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(nanometer)], dtype=float)
            atoms_list = list(modeller.topology.atoms())
            for i, a in enumerate(atoms_list):
                if a.element is None or a.element.atomic_number <= 1:
                    continue
                if i >= n_prot:
                    k_v = 2500.0
                elif a.name.strip().upper() in _BACKBONE_ATOMS:
                    k_v = 5000.0
                else:
                    near_mut = (
                        len(target_nm) > 0
                        and float(np.min(np.linalg.norm(target_nm - pos_nm[i][None, :], axis=1))) <= 0.55
                    )
                    if near_mut:
                        continue
                    k_v = 5000.0
                restraint.addParticle(i, [k_v, float(pos_nm[i, 0]), float(pos_nm[i, 1]), float(pos_nm[i, 2])])
            system.addForce(restraint)

            cpu_threads = str(min(8, max(2, int(os.environ.get("AGRODOCK_XTB_THREADS") or 4))))
            ctx = Context(system, VerletIntegrator(0.001), Platform.getPlatformByName("CPU"), {"Threads": cpu_threads})
            ctx.setPositions(modeller.positions)
            LocalEnergyMinimizer.minimize(ctx, maxIterations=150)
            opt_nm = ctx.getState(getPositions=True).getPositions().value_in_unit(nanometer)
            del ctx

            # 回写优化后的配体重原子坐标
            mol_out = Chem.Mol(mol_noh)
            out_conf = mol_out.GetConformer()
            out_heavy = [j for j in range(mol_out.GetNumAtoms()) if mol_out.GetAtomWithIdx(j).GetAtomicNum() > 1]
            if len(out_heavy) == len(heavy_idx):
                for h_i, loc_i in enumerate(heavy_idx):
                    mm_i = n_prot + loc_i
                    p_o = opt_nm[mm_i]
                    out_conf.SetAtomPosition(out_heavy[h_i], (float(p_o.x) * 10.0, float(p_o.y) * 10.0, float(p_o.z) * 10.0))
            else:
                mol_out = mol_in

            # 映射并回写优化后蛋白重原子坐标到完整 PDB
            mod_init: List[Tuple[str, np.ndarray, int]] = []
            for a in atoms_list[:n_prot]:
                if a.element is not None and a.element.atomic_number > 1:
                    p0 = pos_nm[a.index] * 10.0
                    mod_init.append((a.name.strip().upper(), p0, int(a.index)))
            if not mod_init:
                return pdb_path, mol_in
            init_arr = np.asarray([m[1] for m in mod_init], dtype=float)
            updated_xyz: Dict[int, np.ndarray] = {}
            for r in records:
                if r.get("is_het") or r.get("elem", "") == "H":
                    continue
                d2 = np.sum((init_arr - r["xyz"][None, :]) ** 2, axis=-1)
                bi = int(np.argmin(d2))
                if float(d2[bi]) <= 0.05 and mod_init[bi][0] == r["atom_name"]:
                    po = opt_nm[mod_init[bi][2]]
                    updated_xyz[r["line_idx"]] = np.asarray([float(po.x) * 10.0, float(po.y) * 10.0, float(po.z) * 10.0], dtype=float)
            if not updated_xyz:
                return pdb_path, mol_in
            _write_updated_pdb_coords(lines, records, updated_xyz, out_pdb_path)
            return out_pdb_path, mol_out
    except Exception:
        return pdb_path, mol_in


def _collect_flexible_keys_near_mutation(
    pdb_path: Path,
    target_keys: Set[Tuple[str, int]],
    *,
    radius_A: float = 4.5,
) -> Set[Tuple[str, int]]:
    """收集突变残基本身及重原子距突变残基 <= radius_A 的近邻残基集合。"""
    _, records = _parse_pdb_lines_for_relax(pdb_path)
    prot_heavy = [r for r in records if (not r.get("is_het")) and str(r.get("elem") or "") != "H"]
    mut_pts = np.asarray(
        [r["xyz"] for r in prot_heavy if (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in target_keys],
        dtype=float,
    )
    out: Set[Tuple[str, int]] = set(target_keys)
    if len(mut_pts) == 0:
        return out
    for r in prot_heavy:
        rk = (str(r["res_key"][0]).strip(), int(r["res_key"][1]))
        if rk in out:
            continue
        if float(np.min(np.linalg.norm(mut_pts - r["xyz"][None, :], axis=1))) <= float(radius_A):
            out.add(rk)
    return out


def _evaluate_xtb_electronic_reliability(
    charge_delta_consistent: bool,
    has_heme_cluster: bool,
    mut_min_metal_dist: Optional[float],
    wt_dist: Optional[float],
    expected_dq: int,
    *,
    actual_dq: Optional[int] = None,
) -> Tuple[bool, str]:
    """统一评估突变簇 GFN2-xTB 能量增量的严格电子适用域（避免变电荷 Born 偏差与远距截簇噪声）。"""
    if not charge_delta_consistent:
        if actual_dq is not None:
            return False, f"cluster_charge_delta_mismatch(expected={expected_dq},actual={actual_dq})"
        return False, f"cluster_charge_delta_mismatch(expected={expected_dq})"
    if has_heme_cluster:
        # 血红素卟啉 Fe 开壳簇：仅对直接配位 Fe 残基或距离 Fe <= 5.0 A / 配体 <= 4.2 A 紧密核心界面信任 xTB 极化增量
        is_direct_heme_interface = bool(
            (mut_min_metal_dist is not None and mut_min_metal_dist <= 5.0)
            and (wt_dist is not None and wt_dist <= 4.2)
        )
        if not is_direct_heme_interface:
            return False, "non_coordinating_heme_cluster_polarization_guard"
        if expected_dq != 0:
            return False, f"charge_changing_cluster_born_divergence_guard(dq={expected_dq})"
    if expected_dq != 0:
        return False, f"charge_changing_cluster_born_divergence_guard(dq={expected_dq})"
    if wt_dist is not None and float(wt_dist) > 4.2:
        return False, f"non_direct_contact_cluster_noise_guard(wt_dist={float(wt_dist):.2f}A)"
    return True, "reliable"


def compute_mutation_xtb_ddg(
    wt_pdb: str | Path,
    mut_pdb: str | Path,
    wt_ligand_sdf: Any,
    mut_ligand_sdf: Any,
    mutation_specs: Sequence[Dict[str, Any]],
    *,
    cluster_radius_A: float = 5.5,
    contact_shell_cutoff_A: float = 6.5,
    solvent: str = "water",
    propka_overrides: Optional[Dict[str, str]] = None,
    include_bridge_waters: bool = False,
    relax_complex_before_xtb: bool = True,
    solvent_dielectric: float = 78.5,
) -> Dict[str, Any]:
    """采用强制统一的残基并集边界计算 WT vs Mutant 的 GFN2-xTB ΔΔG（含远端零漂移门控与对称局部弛豫）。"""
    mol_wt = _parse_mol_from_sdf(wt_ligand_sdf)
    mol_mut = _parse_mol_from_sdf(mut_ligand_sdf or wt_ligand_sdf)
    if mol_wt is None or mol_mut is None:
        return {"ok": False, "reason": "invalid_ligand_sdf"}

    target_keys = {(str(s["chain"]).strip(), int(s["residue_number"])) for s in (mutation_specs or [])}
    expected_dq = sum(
        _AA_STD_CHARGE.get(str(s.get("mutant") or "").upper(), 0)
        - _AA_STD_CHARGE.get(str(s.get("wild_type") or "").upper(), 0)
        for s in (mutation_specs or [])
    )
    abs_dq = sum(
        abs(
            _AA_STD_CHARGE.get(str(s.get("mutant") or "").upper(), 0)
            - _AA_STD_CHARGE.get(str(s.get("wild_type") or "").upper(), 0)
        )
        for s in (mutation_specs or [])
    )
    eff_cutoff = max(float(contact_shell_cutoff_A), 8.5 if abs_dq >= 1 else 6.5)

    from app.modules.analysis.virtual_mutation import _heavy_atom_min_distances

    lig_pts = np.asarray(mol_wt.GetConformer().GetPositions(), dtype=float)
    wt_dist, _ = _heavy_atom_min_distances(Path(wt_pdb), lig_pts, target_keys)
    mut_dist, _ = _heavy_atom_min_distances(Path(mut_pdb), lig_pts, target_keys)
    if mut_dist is not None and mut_dist >= eff_cutoff and (wt_dist is None or wt_dist >= eff_cutoff):
        return {
            "ok": True,
            "ddg_xtb_kcal": 0.0,
            "wt_dg_xtb_kcal": None,
            "mut_dg_xtb_kcal": None,
            "skipped_distal": True,
            "min_dist_A": mut_dist,
            "effective_cutoff_A": eff_cutoff,
        }

    wt_p_obj, mut_p_obj = Path(wt_pdb), Path(mut_pdb)
    if not wt_p_obj.is_file() or not mut_p_obj.is_file():
        return {"ok": False, "reason": "invalid_input"}

    wt_sha = hashlib.sha256(wt_p_obj.read_bytes()).hexdigest()
    mut_sha = hashlib.sha256(mut_p_obj.read_bytes()).hexdigest()
    lig_wt_sha = hashlib.sha256(Chem.MolToMolBlock(mol_wt).encode("utf-8")).hexdigest()
    lig_mut_sha = hashlib.sha256(Chem.MolToMolBlock(mol_mut).encode("utf-8")).hexdigest()
    spec_norm = sorted(
        (
            str(s["chain"]).strip(),
            int(s["residue_number"]),
            str(s.get("wild_type") or "").upper(),
            str(s.get("mutant") or "").upper(),
        )
        for s in (mutation_specs or [])
    )
    propka_norm = sorted((str(k), str(v)) for k, v in (propka_overrides or {}).items())
    mut_payload = json.dumps(
        {
            "v": "xtb_mut_v1",
            "wt_sha": wt_sha,
            "mut_sha": mut_sha,
            "lig_wt_sha": lig_wt_sha,
            "lig_mut_sha": lig_mut_sha,
            "specs": spec_norm,
            "cluster_radius_A": round(float(cluster_radius_A), 4),
            "eff_cutoff": round(float(eff_cutoff), 4),
            "solvent": str(solvent),
            "propka": propka_norm,
            "include_bridge_waters": bool(include_bridge_waters),
            "relax_complex_before_xtb": bool(relax_complex_before_xtb),
            "solvent_dielectric": round(float(solvent_dielectric), 3),
        },
        sort_keys=True,
    )
    mut_key = hashlib.sha256(mut_payload.encode("utf-8")).hexdigest()[:32]
    mut_cache_path = _xtb_cache_dir() / f"mut_{mut_key}.json"
    if mut_cache_path.is_file():
        try:
            cached = json.loads(mut_cache_path.read_text(encoding="utf-8"))
            if cached.get("ok") and cached.get("ddg_xtb_kcal") is not None:
                cached["from_mut_cache"] = True
                cached_wt_q = cached.get("wt_charge")
                cached_mut_q = cached.get("mut_charge")
                actual_dq_c = (
                    int(cached_mut_q) - int(cached_wt_q)
                    if (cached_wt_q is not None and cached_mut_q is not None)
                    else None
                )
                cdc = (
                    bool(cached.get("charge_delta_consistent", True))
                    if actual_dq_c is None
                    else bool(actual_dq_c == expected_dq)
                )
                eff_wt_dist = wt_dist if wt_dist is not None else cached.get("wt_target_min_dist_A")
                rel_ok, rel_note = _evaluate_xtb_electronic_reliability(
                    cdc,
                    bool(cached.get("has_heme_in_cluster")),
                    cached.get("mutation_min_metal_dist_A"),
                    float(eff_wt_dist) if eff_wt_dist is not None else None,
                    int(expected_dq),
                    actual_dq=actual_dq_c,
                )
                cached["charge_delta_consistent"] = cdc
                cached["electronic_reliable"] = rel_ok
                cached["reliability_note"] = rel_note
                cached["wt_target_min_dist_A"] = (
                    round(float(eff_wt_dist), 3) if eff_wt_dist is not None else None
                )
                cached["expected_charge_delta"] = int(expected_dq)
                return cached
        except Exception:
            pass

    # 构建 WT 与 Mutant 的统一残基并集，确保对比两态具有 100% 一致的口袋拓扑边界
    wt_comp = _build_cluster_components(
        wt_pdb, mol_wt, cluster_radius_A=float(cluster_radius_A),
        propka_overrides=propka_overrides, include_bridge_waters=False,
    )
    mut_comp = _build_cluster_components(
        mut_pdb, mol_mut, cluster_radius_A=float(cluster_radius_A),
        propka_overrides=propka_overrides, include_bridge_waters=False,
    )
    if not wt_comp.get("ok") or not mut_comp.get("ok"):
        return {"ok": False, "reason": wt_comp.get("reason") or mut_comp.get("reason")}

    shared_keys: Set[Tuple[str, int]] = set(wt_comp["used_residue_keys"]) | set(mut_comp["used_residue_keys"]) | target_keys
    has_direct_metal = bool(wt_comp.get("direct_metal_coord") or mut_comp.get("direct_metal_coord"))

    if (not has_direct_metal) and relax_complex_before_xtb:
        with tempfile.TemporaryDirectory(prefix="xtb_symrel_") as rel_td:
            wt_rel_pdb, mol_wt_rel = _symmetric_local_relax_for_xtb(
                Path(wt_pdb), mol_wt, target_keys, Path(rel_td) / "wt_rel.pdb",
                solvent_dielectric=float(solvent_dielectric),
            )
            mut_rel_pdb, mol_mut_rel = _symmetric_local_relax_for_xtb(
                Path(mut_pdb), mol_mut, target_keys, Path(rel_td) / "mut_rel.pdb",
                solvent_dielectric=float(solvent_dielectric),
            )
            wt_res = compute_xtb_pocket_binding_energy(
                wt_rel_pdb, mol_wt_rel, cluster_radius_A=float(cluster_radius_A),
                forced_residue_keys=shared_keys, solvent=solvent,
                propka_overrides=propka_overrides, include_bridge_waters=include_bridge_waters,
            )
            mut_res = compute_xtb_pocket_binding_energy(
                mut_rel_pdb, mol_mut_rel, cluster_radius_A=float(cluster_radius_A),
                forced_residue_keys=shared_keys, solvent=solvent,
                propka_overrides=propka_overrides, include_bridge_waters=include_bridge_waters,
            )
    else:
        # 金属/HEM 口袋固定重原子与配位几何，通过参考氢映射锁定非突变区氢网并仅开放突变 4.5 A 局域氢响应
        wt_h_map: Dict[Tuple[str, int, str], np.ndarray] = {}
        wt_res = compute_xtb_pocket_binding_energy(
            wt_pdb, mol_wt, cluster_radius_A=float(cluster_radius_A),
            forced_residue_keys=shared_keys, solvent=solvent,
            propka_overrides=propka_overrides, include_bridge_waters=include_bridge_waters,
            _h_map_out=wt_h_map,
        )
        flex_keys = _collect_flexible_keys_near_mutation(Path(wt_pdb), target_keys, radius_A=4.5)
        mut_res = compute_xtb_pocket_binding_energy(
            mut_pdb, mol_mut, cluster_radius_A=float(cluster_radius_A),
            forced_residue_keys=shared_keys, solvent=solvent,
            propka_overrides=propka_overrides, include_bridge_waters=include_bridge_waters,
            reference_h_map=wt_h_map, flexible_h_keys=flex_keys,
        )

    if not wt_res.get("ok") or not mut_res.get("ok"):
        return {"ok": False, "reason": wt_res.get("reason") or mut_res.get("reason"), "wt": wt_res, "mut": mut_res}

    has_heme_cluster = bool(wt_comp.get("has_heme_in_cluster") or mut_comp.get("has_heme_in_cluster"))
    m_pts_raw = wt_comp.get("metal_pts_list") or mut_comp.get("metal_pts_list") or []
    mut_min_metal_dist: Optional[float] = None
    if m_pts_raw:
        _, wt_records_m = _parse_pdb_lines_for_relax(wt_p_obj)
        m_arr = np.asarray(m_pts_raw, dtype=float)
        t_pts = [
            r["xyz"] for r in wt_records_m
            if (not r.get("is_het")) and str(r.get("elem") or "") != "H"
            and (str(r["res_key"][0]).strip(), int(r["res_key"][1])) in target_keys
        ]
        if t_pts:
            t_arr = np.asarray(t_pts, dtype=float)
            mut_min_metal_dist = round(float(np.min(np.linalg.norm(t_arr[:, None, :] - m_arr[None, :, :], axis=-1))), 3)

    actual_dq = int(mut_res["cluster_charge"]) - int(wt_res["cluster_charge"])
    charge_delta_consistent = bool(actual_dq == expected_dq)
    electronic_reliable, reliability_note = _evaluate_xtb_electronic_reliability(
        charge_delta_consistent,
        has_heme_cluster,
        mut_min_metal_dist,
        float(wt_dist) if wt_dist is not None else None,
        int(expected_dq),
        actual_dq=actual_dq,
    )

    ddg = round(float(mut_res["dg_xtb_kcal"]) - float(wt_res["dg_xtb_kcal"]), 3)
    out_dict = {
        "ok": True,
        "ddg_xtb_kcal": ddg,
        "wt_dg_xtb_kcal": wt_res["dg_xtb_kcal"],
        "mut_dg_xtb_kcal": mut_res["dg_xtb_kcal"],
        "skipped_distal": False,
        "n_shared_residues": len(shared_keys),
        "wt_atoms": wt_res["n_cluster_atoms"],
        "mut_atoms": mut_res["n_cluster_atoms"],
        "wt_charge": wt_res["cluster_charge"],
        "mut_charge": mut_res["cluster_charge"],
        "has_heme_in_cluster": has_heme_cluster,
        "mutation_min_metal_dist_A": mut_min_metal_dist,
        "wt_target_min_dist_A": round(float(wt_dist), 3) if wt_dist is not None else None,
        "expected_charge_delta": int(expected_dq),
        "charge_delta_consistent": charge_delta_consistent,
        "electronic_reliable": electronic_reliable,
        "reliability_note": reliability_note,
        "wt_bridge_waters": wt_res["bridge_water_count"],
        "mut_bridge_waters": mut_res["bridge_water_count"],
        "relaxed_symmetric": bool((not has_direct_metal) and relax_complex_before_xtb),
        "wall_s": round(float(wt_res["wall_s"]) + float(mut_res["wall_s"]), 3),
        "from_mut_cache": False,
    }
    _atomic_write_json(mut_cache_path, out_dict)
    return out_dict


def rescore_pose_pool_with_xtb(
    receptor_pdb: str | Path,
    pose_sdfs: Sequence[Any],
    *,
    max_poses: int = 5,
    cluster_radius_A: float = 5.0,
    solvent: str = "water",
) -> List[Dict[str, Any]]:
    """使用严格统一的口袋残基并集对同受体下多个候选结合姿态进行 GFN2-xTB 电子级重排。"""
    parsed = [(_idx, _parse_mol_from_sdf(sdf)) for _idx, sdf in enumerate(pose_sdfs[:max_poses])]
    valid = [(i, m) for i, m in parsed if m is not None]
    if not valid:
        return []

    rec_path = Path(receptor_pdb)
    _, records = _parse_pdb_lines_for_relax(rec_path)
    prot_recs = [r for r in records if not r.get("is_het")]
    het_recs = [r for r in records if r.get("is_het") and str(r.get("resname") or "").upper() not in _WATER_RESNAMES]
    metal_pts = np.asarray(
        [r["xyz"] for r in het_recs if str(r.get("elem") or "").upper() in {"FE", "CO", "ZN", "MG", "MN", "CU", "NI"}],
        dtype=float,
    ) if het_recs else np.zeros((0, 3), dtype=float)

    union_keys: Set[Tuple[str, int]] = set()
    for _, mol in valid:
        _, hpts, _ = _extract_ligand_atoms(mol)
        union_keys |= _collect_protein_cluster_residues(
            prot_recs, hpts, metal_pts, cluster_radius_A=float(cluster_radius_A),
        )

    results: List[Dict[str, Any]] = []
    for i, mol in valid:
        r = compute_xtb_pocket_binding_energy(
            rec_path, mol, cluster_radius_A=float(cluster_radius_A),
            forced_residue_keys=union_keys, solvent=solvent,
        )
        r["pose_index"] = i
        results.append(r)
    return results
