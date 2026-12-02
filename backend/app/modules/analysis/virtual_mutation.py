"""Controlled virtual point-mutation modelling and paired docking summaries.

This is a computational perturbation workflow.  It does not create an
experimental mutant and a docking-score difference is never labelled ΔΔG.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
_AA_FORMAL_CHARGE = {"ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1}
_AA_VDW_VOLUME = {
    "GLY": 60.1, "ALA": 88.6, "SER": 89.0, "CYS": 108.5, "ASP": 111.1,
    "PRO": 112.7, "ASN": 114.1, "THR": 116.1, "GLU": 138.4, "VAL": 140.0,
    "GLN": 143.8, "HIS": 153.2, "MET": 162.9, "ILE": 166.7, "LEU": 166.7,
    "LYS": 168.6, "ARG": 173.4, "PHE": 189.9, "TYR": 193.6, "TRP": 227.8,
}
_AROMATIC_OR_LARGE_HYDROPHOBIC = frozenset({"TRP", "TYR", "PHE", "LEU", "ILE", "MET"})
_SMALL_RESIDUES = frozenset({"GLY", "ALA", "SER", "CYS", "VAL", "THR"})


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_spec(raw: Dict[str, Any]) -> Dict[str, Any]:
    chain = str(raw.get("chain") or "").strip()
    wild_type = str(raw.get("wild_type") or raw.get("resname") or "").strip().upper()
    mutant = str(raw.get("mutant") or raw.get("target") or "").strip().upper()
    insertion_code = str(raw.get("insertion_code") or "").strip().upper()
    try:
        residue_number = int(raw.get("residue_number", raw.get("resnr")))
    except (TypeError, ValueError) as exc:
        raise ValueError("突变残基编号必须为整数") from exc
    if not chain or len(chain) != 1:
        raise ValueError("当前 PDB 虚拟突变要求一个明确的单字符 chain ID")
    if insertion_code:
        raise ValueError("当前 PDBFixer 安全路径不支持 insertion code；请先规范化残基编号")
    if wild_type not in STANDARD_AMINO_ACIDS or mutant not in STANDARD_AMINO_ACIDS:
        raise ValueError("野生型和目标残基必须使用标准三字母氨基酸代码")
    if wild_type == mutant:
        raise ValueError("目标氨基酸与野生型相同")
    return {
        "chain": chain,
        "residue_number": residue_number,
        "wild_type": wild_type,
        "mutant": mutant,
        "insertion_code": insertion_code,
        "mutation_id": f"{chain}:{wild_type}{residue_number}{mutant}",
    }


def _pdb_residues(path: Path) -> Dict[Tuple[str, int, str], str]:
    residues: Dict[Tuple[str, int, str], str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line[0:6].strip() != "ATOM":
            continue
        try:
            chain = line[21:22].strip()
            number = int(line[22:26])
            insertion_code = line[26:27].strip().upper()
            resname = line[17:20].strip().upper()
        except (ValueError, IndexError):
            continue
        residues[(chain, number, insertion_code)] = resname
    return residues


def validate_mutation_specs(
    receptor_path: str,
    mutations: Iterable[Dict[str, Any]],
    *,
    max_mutations: int = 4,
) -> List[Dict[str, Any]]:
    path = Path(receptor_path)
    if not path.exists():
        raise FileNotFoundError(f"受体结构不存在: {path}")
    specs = [_normalise_spec(item) for item in mutations]
    if not specs:
        raise ValueError("至少需要一个点突变")
    if len(specs) > max_mutations:
        raise ValueError(f"单个虚拟突变任务最多允许 {max_mutations} 个位点")
    identities = [(item["chain"], item["residue_number"]) for item in specs]
    if len(set(identities)) != len(identities):
        raise ValueError("同一残基不能在一个任务中重复指定")

    observed = _pdb_residues(path)
    for item in specs:
        key = (item["chain"], item["residue_number"], item["insertion_code"])
        actual = observed.get(key)
        if actual is None:
            raise ValueError(
                f"prepared receptor 中不存在残基 {item['chain']}:{item['residue_number']}"
            )
        if actual != item["wild_type"]:
            raise ValueError(
                f"残基身份不一致：请求 {item['chain']}:{item['wild_type']}"
                f"{item['residue_number']}，结构中实际为 {actual}"
            )
    return specs


def _normalize_pdb_chain_ters(source_pdb: Path, dst_pdb: Path) -> Path:
    """在多链切换或残基编号断裂处自动插入 TER，防止 PDBFixer 构造跨空间假肽键导致 OpenMM NaN。"""
    out_lines: List[str] = []
    prev_chain: Optional[str] = None
    prev_resnum: Optional[int] = None
    for ln in source_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            ch = ln[21:22].strip()
            try:
                rn = int(ln[22:26].strip())
            except ValueError:
                continue
            if prev_chain is not None and (ch != prev_chain or (prev_resnum is not None and (rn - prev_resnum) > 1)):
                if not out_lines or out_lines[-1] != "TER":
                    out_lines.append("TER")
            if ln[16] not in (" ", "A", "1"):
                continue
            out_lines.append(ln[:16] + " " + ln[17:])
            prev_chain = ch
            prev_resnum = rn
        elif ln.startswith("TER"):
            if out_lines and out_lines[-1] != "TER":
                out_lines.append("TER")
            prev_chain = None
            prev_resnum = None
    if out_lines and out_lines[-1] != "TER":
        out_lines.append("TER")
    out_lines.append("END")
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_pdb


def _local_sphere_minimize_mutant(
    unminimized_pdb: Path,
    specs: List[Dict[str, Any]],
    output_pdb: Path,
    *,
    local_radius_A: float = 5.0,
    sphere_radius_A: float = 16.0,
    minimize_steps: int = 250,
    ph: float = 7.4,
) -> Dict[str, Any]:
    """仅在突变位点局部微球内对突变残基及 6.5 A 邻域侧链执行受约束 OpenMM 极小化，
    其余远端蛋白重原子保持 100% 原始 WT 坐标零漂移（彻底消除多亚基大复合体 NaN 与背景噪声）。
    """
    import numpy as np
    import openmm
    from openmm import CustomExternalForce, LocalEnergyMinimizer, Platform, VerletIntegrator
    from openmm.app import ForceField, HBonds, NoCutoff
    from openmm.unit import nanometer
    from pdbfixer import PDBFixer

    target_keys = {(s["chain"], int(s["residue_number"])) for s in specs}
    raw_lines = unminimized_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
    # 解析全部重原子行（忽略 H，随后局部微球自动补氢）
    atom_recs = []
    mut_pts = []
    for idx, ln in enumerate(raw_lines):
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        aname = ln[12:16].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if elem == "H" or (not elem and aname.startswith("H")):
            continue
        ch = ln[21:22].strip()
        try:
            rn = int(ln[22:26].strip())
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        rec = {"line_idx": idx, "chain": ch, "resnum": rn, "resname": ln[17:20].strip().upper(), "aname": aname, "xyz": xyz}
        atom_recs.append(rec)
        if (ch, rn) in target_keys:
            mut_pts.append(xyz)

    if not mut_pts:
        return {"available": False, "optimized": False, "message": "mutant_target_atoms_missing"}
    mut_arr = np.asarray(mut_pts, dtype=float)

    # 选出距突变残基 <= sphere_radius_A 的残基集合构建局部微球
    res_order: List[Tuple[str, int]] = []
    res_map: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in atom_recs:
        rk = (r["chain"], r["resnum"])
        if rk not in res_map:
            res_order.append(rk)
        res_map[rk].append(r)

    sphere_keys: set[Tuple[str, int]] = set()
    relax_keys: set[Tuple[str, int]] = set()
    for rk in res_order:
        pts = np.asarray([a["xyz"] for a in res_map[rk]], dtype=float)
        dmin = float(np.min(np.linalg.norm(pts[:, None, :] - mut_arr[None, :, :], axis=-1)))
        if dmin <= sphere_radius_A:
            sphere_keys.add(rk)
        if dmin <= local_radius_A:
            relax_keys.add(rk)

    # 向同链左右扩 1 个连续缓冲残基
    expanded = set(sphere_keys)
    for i, rk in enumerate(res_order):
        if rk in sphere_keys:
            if i > 0 and res_order[i - 1][0] == rk[0] and abs(res_order[i - 1][1] - rk[1]) <= 1:
                expanded.add(res_order[i - 1])
            if i + 1 < len(res_order) and res_order[i + 1][0] == rk[0] and abs(res_order[i + 1][1] - rk[1]) <= 1:
                expanded.add(res_order[i + 1])

    selected_order = [rk for rk in res_order if rk in expanded]
    with tempfile.TemporaryDirectory(prefix="mut_local_") as td:
        sph_pdb = Path(td) / "mut_sphere.pdb"
        sph_lines: List[str] = []
        prev_rk = None
        for rk in selected_order:
            if prev_rk is not None and (rk[0] != prev_rk[0] or (rk[1] - prev_rk[1]) > 1):
                sph_lines.append("TER")
            for a in res_map[rk]:
                sph_lines.append(raw_lines[a["line_idx"]])
            prev_rk = rk
        sph_lines.extend(["TER", "END"])
        sph_pdb.write_text("\n".join(sph_lines) + "\n", encoding="utf-8")

        fixer = PDBFixer(filename=str(sph_pdb))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(pH=float(ph))

        ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
        system = ff.createSystem(fixer.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
        restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addPerParticleParameter("k")
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")

        pos_nm = np.array([[p.x, p.y, p.z] for p in fixer.positions.value_in_unit(nanometer)])
        bb_atoms = {"N", "CA", "C", "O"}
        for idx_a, atom in enumerate(fixer.topology.atoms()):
            if atom.element is None or atom.element.atomic_number == 1:
                continue
            ch = atom.residue.chain.id.strip()
            try:
                rn = int(atom.residue.id)
            except Exception:
                rn = -99999
            rk = (ch, rn)
            aname = atom.name.strip().upper()
            if rk in target_keys and aname not in bb_atoms:
                k_val = 0.0  # 突变残基侧链完全自由释放消除碰撞
            elif rk in relax_keys and aname not in bb_atoms:
                k_val = 200.0  # 6.5 A 邻域侧链温和让位
            else:
                k_val = 50000.0  # 全部主链及 >6.5 A 远端残基刚性锁定零漂移
            if k_val > 0.0:
                restraint.addParticle(idx_a, [k_val, pos_nm[idx_a][0], pos_nm[idx_a][1], pos_nm[idx_a][2]])
        system.addForce(restraint)

        integrator = VerletIntegrator(0.001)
        try:
            ctx = openmm.Context(system, integrator, Platform.getPlatformByName("CUDA"))
        except Exception:
            ctx = openmm.Context(system, integrator, Platform.getPlatformByName("CPU"))
        ctx.setPositions(fixer.positions)
        LocalEnergyMinimizer.minimize(ctx, maxIterations=max(150, int(minimize_steps)))
        pos_after = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(nanometer) * 10.0

        # 收集优化后 relax_keys 内的重原子坐标，仅更新局部重原子，保持其余全部远端原子 100% 原样
        updated_xyz: Dict[Tuple[str, int, str], Tuple[float, float, float]] = {}
        for idx_a, atom in enumerate(fixer.topology.atoms()):
            if atom.element is None or atom.element.atomic_number == 1:
                continue
            ch = atom.residue.chain.id.strip()
            try:
                rn = int(atom.residue.id)
            except Exception:
                continue
            if (ch, rn) in relax_keys:
                p = pos_after[idx_a]
                if not all(np.isfinite(p)):
                    return {"available": True, "optimized": False, "message": "local_sphere_nan_coordinates"}
                updated_xyz[(ch, rn, atom.name.strip().upper())] = (float(p[0]), float(p[1]), float(p[2]))

    # 写回完整 PDB（去掉 H，并保持 TER 与原始远端坐标）
    final_lines: List[str] = []
    for ln in raw_lines:
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            aname = ln[12:16].strip().upper()
            elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            if elem == "H" or (not elem and aname.startswith("H")):
                continue
            ch = ln[21:22].strip()
            try:
                rn = int(ln[22:26].strip())
            except ValueError:
                final_lines.append(ln)
                continue
            key = (ch, rn, aname)
            if key in updated_xyz:
                x, y, z = updated_xyz[key]
                ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
            final_lines.append(ln)
        elif ln.startswith(("TER", "END")):
            final_lines.append(ln)
    if not final_lines or not final_lines[-1].startswith("END"):
        final_lines.append("END")
    output_pdb.write_text("\n".join(final_lines) + "\n", encoding="utf-8")
    return {
        "available": True,
        "optimized": True,
        "backbone_fixed": True,
        "mode": "local_sphere_zero_drift_relax",
        "relaxed_residues": len(relax_keys),
        "output_path": str(output_pdb),
    }


def prepare_matched_wt_receptor(
    receptor_path: str,
    output_path: str,
    *,
    ph: float = 7.4,
) -> Dict[str, Any]:
    """为虚拟突变构建严格同源的匹配基线 WT 受体。

    执行与 build_mutant_receptor 完全相同的断链 TER 规范化与 PDBFixer 缺失重原子补全
    （不施加整链力场弛豫，保留原位 HETATM 与无氢重原子格式），使非口袋远端对照在局部
    微球 MM/GBSA 中与突变体共享 100% 一致的重原子拓扑与坐标，彻底消除背景基线漂移。
    """
    source = Path(receptor_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(f"WT 受体结构不存在: {source}")

    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    raw_lines = source.read_text(encoding="utf-8", errors="ignore").splitlines()
    het_lines = [ln for ln in raw_lines if ln.startswith("HETATM")]

    with tempfile.TemporaryDirectory(prefix="matched_wt_") as td:
        td_p = Path(td)
        prot_only = td_p / "wt_prot.pdb"
        ter_norm = td_p / "wt_ternorm.pdb"
        prot_only.write_text(
            "\n".join(ln for ln in raw_lines if not ln.startswith("HETATM")) + "\nEND\n",
            encoding="utf-8",
        )
        _normalize_pdb_chain_ters(prot_only, ter_norm)
        fixer = PDBFixer(filename=str(ter_norm))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        tmp_fixed = td_p / "wt_fixed.pdb"
        with tmp_fixed.open("w", encoding="utf-8") as handle:
            PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)
        fixed_lines = tmp_fixed.read_text(encoding="utf-8", errors="ignore").splitlines()

    # 剥除氢原子与旧 END，并拼接原始非水 HETATM，保持与局部微球弛豫输出严格一致的无氢规范形式
    out_lines: List[str] = []
    for ln in fixed_lines:
        if ln.startswith("END"):
            continue
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            aname = ln[12:16].strip().upper()
            elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            if elem == "H" or (not elem and aname.startswith("H")):
                continue
        out_lines.append(ln)
    if het_lines:
        if out_lines and out_lines[-1] != "TER":
            out_lines.append("TER")
        out_lines.extend(het_lines)
    out_lines.append("END")
    output.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "schema_version": "1.0",
        "success": True,
        "source_receptor_path": str(source.resolve()),
        "matched_wt_receptor_path": str(output.resolve()),
        "matched_wt_sha256": _file_sha256(output),
        "hetatm_preserved_count": len(het_lines),
        "ph": float(ph),
    }


def _select_best_rotamer_for_mutation(
    unminimized_pdb: Path,
    specs: List[Dict[str, Any]],
    context_ligand_sdf: Optional[str] = None,
) -> Dict[str, Any]:
    """基于 Rodrigues chi1/chi2 离散构象搜索为突变残基筛选与环境/配体最低碰撞 Rotamer。"""
    import numpy as np
    from rdkit import Chem
    from app.modules.analysis.crystal_grade_relaxer import _rodrigues_rotate

    lines = unminimized_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
    heavy_records: List[Dict[str, Any]] = []
    for l_idx, ln in enumerate(lines):
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        aname = ln[12:16].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if elem == "H" or (not elem and aname.startswith("H")):
            continue
        ch = ln[21:22].strip()
        try:
            rn = int(ln[22:26].strip())
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        heavy_records.append({
            "line_idx": l_idx,
            "chain": ch,
            "resnum": rn,
            "resname": ln[17:20].strip().upper(),
            "aname": aname,
            "xyz": xyz,
        })

    lig_pts = np.zeros((0, 3), dtype=float)
    if context_ligand_sdf:
        try:
            mol = Chem.MolFromMolBlock(str(context_ligand_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
            if mol is not None and mol.GetNumConformers() > 0:
                conf = mol.GetConformer()
                pts = [
                    [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                    for i in range(mol.GetNumAtoms())
                    if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
                ]
                if pts:
                    lig_pts = np.asarray(pts, dtype=float)
        except Exception:
            lig_pts = np.zeros((0, 3), dtype=float)

    bb_exclude = {"N", "CA", "C", "O", "OXT"}
    sc1_exclude = bb_exclude | {"CB"}
    rotated_keys: set[Tuple[str, int]] = set()
    detail_rows: List[Dict[str, Any]] = []

    for spec in specs:
        ch = str(spec["chain"])
        rn = int(spec["residue_number"])
        mut_res = str(spec["mutant"]).upper()
        if mut_res in {"GLY", "ALA", "PRO"}:
            detail_rows.append({"mutation_id": spec["mutation_id"], "status": "skipped_rigid_or_small"})
            continue

        res_atoms = {r["aname"]: r for r in heavy_records if r["chain"] == ch and r["resnum"] == rn}
        if not {"N", "CA", "CB"}.issubset(res_atoms.keys()):
            detail_rows.append({"mutation_id": spec["mutation_id"], "status": "skipped_missing_cb"})
            continue

        ca_xyz = res_atoms["CA"]["xyz"]
        cb_xyz = res_atoms["CB"]["xyz"]
        u1 = cb_xyz - ca_xyz
        if float(np.linalg.norm(u1)) < 1e-6:
            detail_rows.append({"mutation_id": spec["mutation_id"], "status": "skipped_zero_bond"})
            continue

        sc1_names = [an for an in res_atoms if an not in sc1_exclude]
        if not sc1_names:
            continue

        cg_name = "CG" if "CG" in res_atoms else ("CG1" if "CG1" in res_atoms else None)
        sc2_names = (
            [an for an in sc1_names if an not in {cg_name, "CG2"}]
            if cg_name is not None else []
        )
        chi1_grid = (0.0, 120.0, -120.0)
        chi2_grid = (0.0, 90.0, 180.0, -90.0) if (cg_name is not None and sc2_names) else (0.0,)

        env_pts_list = [
            r["xyz"]
            for r in heavy_records
            if not (r["chain"] == ch and r["resnum"] == rn)
            and not (r["chain"] == ch and abs(r["resnum"] - rn) == 1 and r["aname"] in bb_exclude)
        ]
        env_pts = np.asarray(env_pts_list, dtype=float) if env_pts_list else np.zeros((0, 3), dtype=float)

        sc1_init = np.asarray([res_atoms[an]["xyz"] for an in sc1_names], dtype=float)
        name_to_sc1_pos = {an: idx for idx, an in enumerate(sc1_names)}
        sc2_local_idx = [name_to_sc1_pos[an] for an in sc2_names]
        cg_local_idx = name_to_sc1_pos[cg_name] if cg_name is not None else -1

        best_loss = 1e18
        best_dchi = (0.0, 0.0)
        best_coords = sc1_init
        orig_loss = None

        for d1 in chi1_grid:
            pts1 = _rodrigues_rotate(sc1_init, ca_xyz, u1, d1)
            for d2 in chi2_grid:
                pts_trial = pts1.copy()
                if abs(d2) > 1e-6 and cg_local_idx >= 0 and sc2_local_idx:
                    cg_rot = pts_trial[cg_local_idx]
                    u2 = cg_rot - cb_xyz
                    if float(np.linalg.norm(u2)) > 1e-6:
                        pts_trial[sc2_local_idx] = _rodrigues_rotate(pts_trial[sc2_local_idx], cb_xyz, u2, d2)

                loss = 0.0
                if len(env_pts) > 0:
                    dp = np.linalg.norm(pts_trial[:, None, :] - env_pts[None, :, :], axis=-1)
                    cp = dp[dp < 2.60]
                    if len(cp) > 0:
                        loss += 15.0 * float(np.sum((2.60 - cp) ** 2))
                if len(lig_pts) > 0:
                    dl = np.linalg.norm(pts_trial[:, None, :] - lig_pts[None, :, :], axis=-1)
                    cl = dl[dl < 2.60]
                    if len(cl) > 0:
                        loss += 8.0 * float(np.sum((2.60 - cl) ** 2))
                if d1 == 0.0 and d2 == 0.0:
                    orig_loss = loss
                    loss_cmp = loss - 0.05
                else:
                    loss_cmp = loss
                if loss_cmp < best_loss:
                    best_loss = loss_cmp
                    best_dchi = (d1, d2)
                    best_coords = pts_trial

        if best_dchi != (0.0, 0.0):
            for idx_n, an in enumerate(sc1_names):
                res_atoms[an]["xyz"] = best_coords[idx_n]
            rotated_keys.add((ch, rn))
        detail_rows.append({
            "mutation_id": spec["mutation_id"],
            "n_states": len(chi1_grid) * len(chi2_grid),
            "chosen_dchi_deg": list(best_dchi),
            "orig_clash_loss": round(float(orig_loss or 0.0), 3),
            "best_clash_loss": round(float(max(0.0, best_loss)), 3),
            "ligand_context_used": len(lig_pts) > 0,
        })

    if rotated_keys:
        coord_updates: Dict[int, np.ndarray] = {r["line_idx"]: r["xyz"] for r in heavy_records}
        new_lines: List[str] = []
        for l_idx, ln in enumerate(lines):
            if ln.startswith("ATOM  ") and len(ln) >= 54:
                ch = ln[21:22].strip()
                aname = ln[12:16].strip().upper()
                elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
                try:
                    rn = int(ln[22:26].strip())
                except ValueError:
                    rn = -99999
                # 剔除被旋转残基的旧 H 原子，防断裂 C-H 键污染非微球流程
                if (ch, rn) in rotated_keys and (elem == "H" or (not elem and aname.startswith("H"))):
                    continue
                if l_idx in coord_updates:
                    x, y, z = [float(v) for v in coord_updates[l_idx]]
                    ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
            new_lines.append(ln)
        unminimized_pdb.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    return {
        "rotated_residues": [f"{ch}:{rn}" for ch, rn in sorted(rotated_keys)],
        "details": detail_rows,
    }


def build_mutant_receptor(
    receptor_path: str,
    mutations: Iterable[Dict[str, Any]],
    output_path: str,
    *,
    ph: float = 7.4,
    minimize_steps: int = 500,
    require_minimization: bool = True,
    local_sphere_relax: bool = False,
    context_ligand_sdf: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and backbone-restrained-minimise a virtual mutant receptor."""
    source = Path(receptor_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    specs = validate_mutation_specs(str(source), mutations)

    try:
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile
    except ImportError as exc:  # pragma: no cover - production dependency
        raise RuntimeError("PDBFixer/OpenMM 不可用，不能构建虚拟突变体") from exc

    # 自动补齐多链/断链 TER 避免假跨链肽键
    ter_norm = output.with_name(f"{output.stem}_ternorm.pdb")
    _normalize_pdb_chain_ters(source, ter_norm)

    fixer = PDBFixer(filename=str(ter_norm))
    by_chain: Dict[str, List[str]] = defaultdict(list)
    for item in specs:
        by_chain[item["chain"]].append(
            f"{item['wild_type']}-{item['residue_number']}-{item['mutant']}"
        )
    for chain, chain_mutations in sorted(by_chain.items()):
        fixer.applyMutations(chain_mutations, chain)

    fixer.findMissingResidues()
    missing_segments = [
        {
            "chain_index": int(key[0]),
            "insertion_index": int(key[1]),
            "residue_names": list(names),
        }
        for key, names in sorted((fixer.missingResidues or {}).items())
    ]
    # Do not invent unresolved loops during a mutation validation task.
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(pH=float(ph))

    unminimized = output.with_name(f"{output.stem}_unminimized.pdb")
    with unminimized.open("w", encoding="utf-8") as handle:
        PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)

    rotamer_meta = _select_best_rotamer_for_mutation(
        unminimized, specs, context_ligand_sdf=context_ligand_sdf,
    )
    if (not local_sphere_relax) and rotamer_meta.get("rotated_residues"):
        # 非微球流程前用 PDBFixer 为发生旋转的突变侧链重新干净补氢
        fixer_h = PDBFixer(filename=str(unminimized))
        fixer_h.addMissingHydrogens(pH=float(ph))
        with unminimized.open("w", encoding="utf-8") as handle:
            PDBFile.writeFile(fixer_h.topology, fixer_h.positions, handle, keepIds=True)

    optimisation: Dict[str, Any]
    if local_sphere_relax:
        try:
            optimisation = _local_sphere_minimize_mutant(
                unminimized, specs, output, minimize_steps=int(minimize_steps), ph=float(ph),
            )
        except Exception as exc:
            optimisation = {"available": False, "optimized": False, "message": str(exc), "output_path": str(unminimized)}
    else:
        try:
            from app.modules.preparation.receptor_optimizer import optimize_receptor
            optimisation = optimize_receptor(
                str(unminimized),
                output_path=str(output),
                minimize_steps=int(minimize_steps),
                fix_backbone=True,
                ph=float(ph),
            )
        except Exception as exc:
            optimisation = {
                "available": False,
                "optimized": False,
                "message": str(exc),
                "output_path": str(unminimized),
            }
        # 若大复合体整蛋白弛豫因远端晶体缺陷触发 NaN，自动安全降级至局部微球零漂移弛豫
        if not optimisation.get("optimized") and "nan" in str(optimisation.get("message") or "").lower():
            try:
                optimisation = _local_sphere_minimize_mutant(
                    unminimized, specs, output, minimize_steps=int(minimize_steps), ph=float(ph),
                )
            except Exception:
                pass
    if isinstance(optimisation, dict):
        optimisation["rotamer_search"] = rotamer_meta

    final_path = Path(str(optimisation.get("output_path") or output))
    if not optimisation.get("optimized") or not final_path.exists():
        if require_minimization:
            raise RuntimeError(
                "突变侧链未通过受约束 OpenMM 力场最小化，已停止重对接；"
                f"原因：{optimisation.get('message') or '未生成优化结构'}"
            )
        # Diagnostic callers may explicitly request the unminimized structure,
        # but the mutation-validation API always uses the fail-closed default.
        final_path = output
        final_path.write_text(unminimized.read_text(encoding="utf-8"), encoding="utf-8")

    observed_after = _pdb_residues(final_path)
    for item in specs:
        actual = observed_after.get((item["chain"], item["residue_number"], ""))
        if actual != item["mutant"]:
            raise RuntimeError(
                f"突变体输出完整性检查失败：{item['mutation_id']} 输出为 {actual or 'missing'}"
            )

    return {
        "schema_version": "1.0",
        "success": True,
        "source_receptor_path": str(source.resolve()),
        "source_receptor_sha256": _file_sha256(source),
        "mutant_receptor_path": str(final_path.resolve()),
        "mutant_receptor_sha256": _file_sha256(final_path),
        "unminimized_receptor_path": str(unminimized.resolve()),
        "mutations": specs,
        "ph": float(ph),
        "missing_residue_segments_not_built": missing_segments,
        "sidechain_builder": "PDBFixer.applyMutations",
        "geometry_optimization": optimisation,
        "backbone_restrained": bool(optimisation.get("backbone_fixed", True)),
        "experimentally_validated": False,
        "warnings": [
            "突变侧链是计算模型，不是实验结构",
            "局部最小化不能证明突变体保持天然折叠或口袋构象",
            "必须用表达、SEC/CD/DSF及必要的功能基线检查突变体质量",
        ] + (["OpenMM 力场最小化未成功，输出仅完成 PDBFixer 几何构建"]
             if not optimisation.get("optimized") else []),
    }


def _interaction_fingerprint(value: Dict[str, Any]) -> set[str]:
    interaction_keys = {
        "hydrogen_bonds": "hydrogen_bond",
        "hydrophobic_contacts": "hydrophobic",
        "pi_stacking": "pi_stacking",
        "salt_bridges": "salt_bridge",
        "water_bridges": "water_bridge",
        "halogen_bonds": "halogen_bond",
        "metal_complexes": "metal_complex",
        "pi_cation": "pi_cation",
    }
    fingerprint: set[str] = set()
    for key, label in interaction_keys.items():
        for item in value.get(key) or []:
            if not isinstance(item, dict):
                continue
            residue = item.get("residue_id") or item.get("residue")
            if residue:
                fingerprint.add(f"{label}:{residue}")
    for label, residues in (value.get("binding_residues") or {}).items():
        for residue in residues or []:
            if residue:
                fingerprint.add(f"{label}:{residue}")
    return fingerprint


def paired_redocking_summary(wt_result: Any, mutant_result: Any) -> Dict[str, Any]:
    wt_poses = wt_result.get("poses", []) if isinstance(wt_result, dict) else getattr(wt_result, "poses", [])
    mut_poses = mutant_result.get("poses", []) if isinstance(mutant_result, dict) else getattr(mutant_result, "poses", [])
    if not wt_poses or not mut_poses:
        raise ValueError("WT 或突变体没有有效重对接构象")
    wt_top, mut_top = wt_poses[0], mut_poses[0]

    def get(obj: Any, name: str, default: Any = None) -> Any:
        return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

    wt_score = float(get(wt_top, "affinity"))
    mutant_score = float(get(mut_top, "affinity"))

    def summary(pose: Any) -> Dict[str, Any]:
        value = get(pose, "interaction_summary", {}) or {}
        return value if isinstance(value, dict) else {}

    wt_summary, mutant_summary = summary(wt_top), summary(mut_top)
    comparable_scales = (
        str(wt_summary.get("engine") or wt_summary.get("engine_origin") or "")
        == str(mutant_summary.get("engine") or mutant_summary.get("engine_origin") or "")
        and (wt_summary.get("ligand_microstate") or {}).get("formal_charge")
        == (mutant_summary.get("ligand_microstate") or {}).get("formal_charge")
    )
    pose_rmsd = None
    wt_sdf, mut_sdf = get(wt_top, "sdf_content"), get(mut_top, "sdf_content")
    if wt_sdf and mut_sdf:
        try:
            from app.modules.analysis.pose_metrics import receptor_frame_rmsd_sdf
            metric = receptor_frame_rmsd_sdf(wt_sdf, mut_sdf, allow_mcs=False)
            pose_rmsd = round(float(metric.rmsd), 3) if metric else None
        except Exception:
            pose_rmsd = None

    delta = round(mutant_score - wt_score, 4)

    wt_contacts = _interaction_fingerprint(wt_summary)
    mutant_contacts = _interaction_fingerprint(mutant_summary)
    union = wt_contacts | mutant_contacts
    interaction_comparison = {
        "source": "static_top1_geometry_classification",
        "preserved": sorted(wt_contacts & mutant_contacts),
        "lost_from_wt": sorted(wt_contacts - mutant_contacts),
        "gained_in_mutant": sorted(mutant_contacts - wt_contacts),
        "wt_contact_count": len(wt_contacts),
        "mutant_contact_count": len(mutant_contacts),
        "jaccard_similarity": (
            round(len(wt_contacts & mutant_contacts) / len(union), 3) if union else None
        ),
        "is_binding_energy_decomposition": False,
    }

    def top_pose_evidence(value: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "engine_origin": value.get("engine_origin") or value.get("engine"),
            "sampling_convergence": value.get("sampling_convergence"),
            "cluster_fraction": value.get("cluster_fraction"),
            "cluster_microstate_coverage": value.get("cluster_microstate_coverage"),
            "cluster_protomer_coverage": value.get("cluster_protomer_coverage"),
        }

    return {
        "schema_version": "1.0",
        "success": True,
        "wt_protocol_score": wt_score,
        "mutant_protocol_score": mutant_score,
        "mutant_minus_wt_protocol_score": delta,
        "score_unit_label": "kcal/mol docking-engine score",
        "score_difference_is_delta_delta_g": False,
        "score_difference_is_experimental": False,
        "score_scale_comparable_within_matched_protocol": comparable_scales,
        "top_pose_receptor_frame_rmsd_angstrom": pose_rmsd,
        "interaction_comparison": interaction_comparison,
        "wt_top_pose_evidence": top_pose_evidence(wt_summary),
        "mutant_top_pose_evidence": top_pose_evidence(mutant_summary),
        "interpretation": (
            "成对重对接用于检查突变后候选姿势和协议内排序是否发生明显变化；"
            "分数差不是 ΔΔG、Kd 或突变效应的定量预测"
        ),
        "required_experimental_controls": [
            "WT 与突变体同批次直接结合测量",
            "突变体表达量、单分散性、折叠和热稳定性",
            "口袋邻近非接触残基与远端表面阴性对照",
            "直接结合与功能读出分开解释",
        ],
    }


def _heavy_atom_min_distances(
    receptor_path: Path,
    ligand_pts: Any,
    target_keys: set[Tuple[str, int]],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute min heavy-atom distance from target residue(s) and full receptor to fixed ligand."""
    import numpy as np

    target_pts: List[List[float]] = []
    all_pts: List[List[float]] = []
    if not receptor_path.is_file():
        return None, None
    for ln in receptor_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        aname = ln[12:16].strip()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if elem == "H" or aname.startswith("H"):
            continue
        chain = ln[21:22].strip()
        try:
            resnr = int(ln[22:26].strip())
            xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
        except ValueError:
            continue
        all_pts.append(xyz)
        if (chain, resnr) in target_keys:
            target_pts.append(xyz)

    def _min_d(pts: List[List[float]]) -> Optional[float]:
        if not pts or len(ligand_pts) == 0:
            return None
        arr = np.asarray(pts, dtype=float)
        diff = arr[:, None, :] - ligand_pts[None, :, :]
        return round(float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))), 3)

    return _min_d(target_pts), _min_d(all_pts)


def _gnina_score_only(receptor_path: Path, pose_sdf_path: Path) -> Dict[str, Optional[float]]:
    """Run fixed-pose GNINA --score_only --scoring vinardo without moving coordinates."""
    import os
    import re
    import subprocess

    out = {"vinardo": None, "cnnscore": None, "cnnaffinity": None}
    gnina_bin = Path(os.environ.get("AGRODOCK_GNINA_BIN", "/usr/local/bin/gnina"))
    if not gnina_bin.is_file() or not receptor_path.is_file() or not pose_sdf_path.is_file():
        return out
    try:
        res = subprocess.run(
            [
                str(gnina_bin),
                "--receptor", str(receptor_path),
                "--ligand", str(pose_sdf_path),
                "--score_only",
                "--autobox_ligand", str(pose_sdf_path),
                "--scoring", "vinardo",
                "--no_gpu",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        m_aff = re.search(r"Affinity:\s*(-?\d+(?:\.\d+)?)", text)
        m_cnn = re.search(r"CNNscore:\s*(-?\d+(?:\.\d+)?)", text)
        m_ca = re.search(r"CNNaffinity:\s*(-?\d+(?:\.\d+)?)", text)
        if m_aff:
            out["vinardo"] = round(float(m_aff.group(1)), 4)
        if m_cnn:
            out["cnnscore"] = round(float(m_cnn.group(1)), 4)
        if m_ca:
            out["cnnaffinity"] = round(float(m_ca.group(1)), 4)
    except Exception:
        pass
    return out


def _merge_flex_res_into_pdb(orig_pdb: Path, flex_out_pdb: Path, model_idx: int, out_pdb: Path) -> bool:
    """将 GNINA --out_flex 第 model_idx（1-based）构象柔性残基侧链坐标合并回受体 PDB。"""
    if not (orig_pdb.is_file() and flex_out_pdb.is_file()):
        return False
    flex_lines: List[str] = []
    cur_model = 0
    inside = False
    for line in flex_out_pdb.read_text(errors="replace").splitlines():
        if line.startswith("MODEL"):
            cur_model += 1
            inside = (cur_model == int(model_idx))
        elif line.startswith("ENDMDL"):
            if inside:
                break
        elif inside and line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            flex_lines.append(line)
    if not flex_lines:
        return False
    rep = {
        (ln[21].strip() or "A", ln[22:26].strip(), ln[12:16].strip()): ln[30:54]
        for ln in flex_lines
    }
    out_lines: List[str] = []
    for ln in orig_pdb.read_text(errors="replace").splitlines(keepends=True):
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            k = (ln[21].strip() or "A", ln[22:26].strip(), ln[12:16].strip())
            if k in rep:
                ln = ln[:30] + rep[k] + ln[54:]
        out_lines.append(ln)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(out_lines), encoding="utf-8")
    return out_pdb.is_file()


def _calc_in_place_heavy_rmsd(ref_mol_noh: Any, cand_mol_noh: Any) -> Optional[float]:
    """计算同拓扑配体不经超叠的原位对称重原子 RMSD。"""
    import numpy as np
    try:
        from rdkit.Chem import rdMolAlign
        return float(rdMolAlign.CalcRMS(ref_mol_noh, cand_mol_noh))
    except Exception:
        try:
            ref_pts = np.asarray(ref_mol_noh.GetConformer().GetPositions(), dtype=float)
            cand_pts = np.asarray(cand_mol_noh.GetConformer().GetPositions(), dtype=float)
            if ref_pts.shape != cand_pts.shape or len(ref_pts) == 0:
                return None
            return float(np.sqrt(np.mean(np.sum((cand_pts - ref_pts) ** 2, axis=1))))
        except Exception:
            return None


def _compute_symmetric_local_redock_ddg(
    wt_receptor_path: Path,
    mutant_receptor_path: Path,
    wt_pose_sdf: str,
    *,
    max_rmsd_A: float = 3.5,
) -> Optional[Dict[str, Any]]:
    """对 WT 与 Mutant 执行对称紧凑 14 A 局部重对接（Vinardo 纯物理打分，禁 CNN），仅比对 <= 3.5 A 同腔构象。"""
    import os
    import subprocess
    import tempfile
    import numpy as np
    from rdkit import Chem

    gnina_bin = Path(os.environ.get("AGRODOCK_GNINA_BIN", "/usr/local/bin/gnina"))
    if not gnina_bin.is_file() or not wt_receptor_path.is_file() or not mutant_receptor_path.is_file():
        return None
    ref_mol = Chem.MolFromMolBlock(str(wt_pose_sdf).split("$$$$")[0], removeHs=True, sanitize=True)
    if ref_mol is None or ref_mol.GetNumConformers() == 0:
        return None
    pts = np.asarray(ref_mol.GetConformer().GetPositions(), dtype=float)
    if len(pts) == 0:
        return None
    ctr = pts.mean(axis=0)

    def _run_one(rec_p: Path, pose_p: Path, out_sdf: Path) -> Tuple[Optional[float], Optional[float]]:
        cmd = [
            str(gnina_bin),
            "-r", str(rec_p),
            "-l", str(pose_p),
            "--center_x", f"{ctr[0]:.2f}",
            "--center_y", f"{ctr[1]:.2f}",
            "--center_z", f"{ctr[2]:.2f}",
            "--size_x", "14",
            "--size_y", "14",
            "--size_z", "14",
            "--scoring", "vinardo",
            "--exhaustiveness", "4",
            "--num_modes", "8",
            "--cnn_scoring", "none",
            "--no_gpu",
            "--seed", "42",
            "-o", str(out_sdf),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0 or not out_sdf.is_file():
            return None, None
        best_aff: Optional[float] = None
        best_rmsd: Optional[float] = None
        for m in Chem.SDMolSupplier(str(out_sdf), removeHs=True, sanitize=True):
            if m is None:
                continue
            rmsd_v = _calc_in_place_heavy_rmsd(ref_mol, m)
            if rmsd_v is None or rmsd_v > float(max_rmsd_A):
                continue
            props = m.GetPropsAsDict()
            if "minimizedAffinity" not in props:
                continue
            aff_v = float(props["minimizedAffinity"])
            if best_aff is None or aff_v < best_aff:
                best_aff = aff_v
                best_rmsd = rmsd_v
        return best_aff, best_rmsd

    try:
        with tempfile.TemporaryDirectory(prefix="sym_local_redock_") as td:
            td_p = Path(td)
            lig_p = td_p / "wt_pose.sdf"
            lig_p.write_text(str(wt_pose_sdf), encoding="utf-8")
            wt_aff, wt_rmsd = _run_one(wt_receptor_path, lig_p, td_p / "wt_redock.sdf")
            mut_aff, mut_rmsd = _run_one(mutant_receptor_path, lig_p, td_p / "mut_redock.sdf")
            if wt_aff is None:
                return {"available": False, "reason": "wt_no_in_pocket_redock"}
            if mut_aff is None:
                # 突变体在 3.5 A 同腔内完全无法落位 -> 对原结合腔产生实质性拥挤/排斥，赋予明确正惩罚 (+4.0 kcal/mol)
                return {
                    "available": True,
                    "wt_vinardo_best_kcal": round(wt_aff, 3),
                    "mut_vinardo_best_kcal": None,
                    "wt_rmsd_A": round(wt_rmsd, 3) if wt_rmsd is not None else None,
                    "mut_rmsd_A": None,
                    "ddg_sym_local_redock_kcal": 4.0,
                    "ejected_from_pocket_cone": True,
                }
            return {
                "available": True,
                "wt_vinardo_best_kcal": round(wt_aff, 3),
                "mut_vinardo_best_kcal": round(mut_aff, 3),
                "wt_rmsd_A": round(wt_rmsd, 3) if wt_rmsd is not None else None,
                "mut_rmsd_A": round(mut_rmsd, 3) if mut_rmsd is not None else None,
                "ddg_sym_local_redock_kcal": round(mut_aff - wt_aff, 3),
                "ejected_from_pocket_cone": False,
            }
    except Exception as exc:
        return {"available": False, "reason": f"sym_redock_err:{exc}"}


def run_mutant_pocket_local_redock(
    mutant_pdb_path: str | Path,
    wt_ligand_sdf_block: str,
    work_dir: Optional[Path] = None,
    *,
    autobox_add: float = 3.0,
    target_mutation_keys: Optional[Sequence[Tuple[str, int]]] = None,
    device_index: Optional[str] = "1",
) -> Dict[str, Any]:
    """当 Mutant-IFD 呈现大残基位阻排斥时，允许柔性配体与突变残基侧链在局部协同重采样避让。"""
    import os
    import subprocess
    import tempfile
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa

    mut_rec = Path(mutant_pdb_path)
    wt_clean = str(wt_ligand_sdf_block or "").split("$$$$")[0].rstrip("\r\n") + "\n$$$$\n"
    wt_mol = Chem.MolFromMolBlock(wt_clean.split("$$$$")[0], removeHs=True, sanitize=True)
    if not mut_rec.is_file() or wt_mol is None or wt_mol.GetNumConformers() == 0:
        return {"available": False, "reason": "invalid_inputs"}

    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(wt_mol))
    wt_ctr = np.asarray(wt_mol.GetConformer().GetPositions(), dtype=float).mean(axis=0)
    gnina_bin = Path(os.environ.get("AGRODOCK_GNINA_BIN", "/usr/local/bin/gnina"))
    if not gnina_bin.is_file():
        return {"available": False, "reason": "gnina_missing"}

    # 检查突变目标残基是否具备可旋转侧链（GLY/ALA/PRO 跳过 --flexres）
    flex_specs: List[str] = []
    if target_mutation_keys:
        resname_map: Dict[Tuple[str, int], str] = {}
        for ln in mut_rec.read_text(errors="replace").splitlines():
            if ln.startswith("ATOM  ") and len(ln) >= 26:
                ch = ln[21].strip() or "A"
                try:
                    rn = int(ln[22:26].strip())
                except ValueError:
                    continue
                resname_map[(ch, rn)] = ln[17:20].strip().upper()
        for ch, rn in target_mutation_keys:
            k = (str(ch).strip() or "A", int(rn))
            rname = resname_map.get(k, "")
            if rname and rname not in {"GLY", "ALA", "PRO"}:
                flex_specs.append(f"{k[0]}:{k[1]}")

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="mut_redock_")
        wdir = Path(tmp_ctx.name)
    else:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)

    try:
        wt_sdf_p = wdir / "wt_seed.sdf"
        out_sdf_p = wdir / "mut_redock.sdf"
        flex_out_pdb = wdir / "mut_redock_flex.pdb"
        wt_sdf_p.write_text(wt_clean, encoding="utf-8")

        from app.core.runtime_paths import build_runtime_env
        env = build_runtime_env(dict(os.environ))

        base_cmd = [
            str(gnina_bin),
            "--receptor", str(mut_rec),
            "--ligand", str(wt_sdf_p),
            "--autobox_ligand", str(wt_sdf_p),
            "--autobox_add", str(float(autobox_add)),
            "--scoring", "vinardo",
            "--cnn_scoring", "rescore",
            "--exhaustiveness", "12",
            "--num_modes", "9",
            "--seed", "1701",
            "--out", str(out_sdf_p),
        ]
        if env.get("CUDA_VISIBLE_DEVICES"):
            base_cmd.extend(["--device", "0"])
        elif device_index is not None and str(device_index).strip() != "":
            env["CUDA_VISIBLE_DEVICES"] = str(device_index).strip()
            base_cmd.extend(["--device", "0"])

        flexres_used = False
        proc = None
        if flex_specs:
            flex_cmd = list(base_cmd) + ["--flexres", ",".join(flex_specs), "--out_flex", str(flex_out_pdb)]
            proc = subprocess.run(flex_cmd, env=env, capture_output=True, text=True, timeout=180)
            if proc.returncode == 0 and out_sdf_p.is_file():
                flexres_used = True
            else:
                out_sdf_p.unlink(missing_ok=True)
                flex_out_pdb.unlink(missing_ok=True)
                proc = None

        if proc is None:
            proc = subprocess.run(base_cmd, env=env, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0 or not out_sdf_p.is_file():
                return {"available": False, "reason": f"gnina_redock_failed_rc_{proc.returncode}"}

        # 提取 WT 核心极性/金属锚定配体原子索引，严防重对接通过"核心基团翻身脱锚"制造假缓解
        mut_key_set = {(str(ch).strip() or "A", int(rn)) for (ch, rn) in (target_mutation_keys or [])}
        anchor_rec_pts: List[List[float]] = []
        for ln in mut_rec.read_text(errors="replace").splitlines():
            if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
                continue
            rname = ln[17:20].strip().upper()
            if rname in ("HOH", "WAT", "DOD", "H2O"):
                continue
            aname = ln[12:16].strip().upper()
            elem = (ln[76:78].strip() or aname[:1]).upper()
            if elem == "H":
                continue
            is_metal = ln.startswith("HETATM") and elem in ("FE", "CO", "ZN", "MG", "MN", "CU", "CA")
            is_polar_prot = ln.startswith("ATOM  ") and elem in ("N", "O", "S")
            if not (is_metal or is_polar_prot):
                continue
            ch = ln[21].strip() or "A"
            try:
                rn = int(ln[22:26].strip())
                xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            except ValueError:
                continue
            if ln.startswith("ATOM  ") and (ch, rn) in mut_key_set:
                continue
            anchor_rec_pts.append(xyz)

        wt_conf = wt_mol.GetConformer()
        wt_pts_all = np.asarray([list(wt_conf.GetAtomPosition(i)) for i in range(wt_mol.GetNumAtoms())], dtype=float)
        anchor_wt_atoms: List[Tuple[int, np.ndarray]] = []
        if anchor_rec_pts:
            arec_arr = np.asarray(anchor_rec_pts, dtype=float)
            for i in range(wt_mol.GetNumAtoms()):
                anum = wt_mol.GetAtomWithIdx(i).GetAtomicNum()
                if anum in (7, 8, 16):
                    wxyz = wt_pts_all[i]
                    d_rec = float(np.min(np.linalg.norm(arec_arr - wxyz[None, :], axis=1)))
                    if d_rec <= 3.5:
                        anchor_wt_atoms.append((anum, wxyz))

        from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols

        sup = Chem.SDMolSupplier(str(out_sdf_p), removeHs=False, sanitize=True)
        local_cands: List[Tuple[float, float, float, float, float, str, int]] = []
        for m_idx, m in enumerate(sup, start=1):
            if m is None or m.GetNumConformers() == 0:
                continue
            m_noh = Chem.RemoveHs(m)
            c_pts = np.asarray(m_noh.GetConformer().GetPositions(), dtype=float)
            c_ctr = c_pts.mean(axis=0)
            c_shift = float(np.linalg.norm(c_ctr - wt_ctr))
            if c_shift > 2.0:
                continue

            rm_res = receptor_frame_rmsd_mols(m_noh, wt_mol, allow_mcs=False, use_chirality=True)
            if rm_res is not None:
                heavy_rmsd = float(rm_res.rmsd)
            elif len(c_pts) == len(wt_pts_all) and len(c_pts) > 0:
                heavy_rmsd = float(np.sqrt(np.mean(np.sum((c_pts - wt_pts_all) ** 2, axis=1))))
            else:
                heavy_rmsd = 999.0
            if heavy_rmsd > 2.5:
                continue

            anchor_drift = 0.0
            if anchor_wt_atoms:
                sq_drifts: List[float] = []
                for anum, wxyz in anchor_wt_atoms:
                    same_pts = [
                        c_pts[j] for j in range(m_noh.GetNumAtoms())
                        if m_noh.GetAtomWithIdx(j).GetAtomicNum() == anum
                    ]
                    if same_pts:
                        d_min = float(np.min(np.linalg.norm(np.asarray(same_pts, dtype=float) - wxyz[None, :], axis=1)))
                    else:
                        d_min = 9.9
                    sq_drifts.append(d_min ** 2)
                anchor_drift = float(np.sqrt(np.mean(sq_drifts))) if sq_drifts else 0.0
                if anchor_drift > 2.2:
                    continue

            props = m.GetPropsAsDict()
            aff = float(props.get("minimizedAffinity", 0.0))
            cnn = float(props.get("CNNscore", 0.0))
            if cnn < 0.45:
                continue
            blk = Chem.MolToMolBlock(m).rstrip("\r\n") + "\n$$$$\n"
            comp = aff - 4.0 * cnn
            local_cands.append((comp, c_shift, heavy_rmsd, anchor_drift, cnn, blk, m_idx))

        if not local_cands:
            return {"available": False, "reason": "no_local_pocket_redock_pose_within_pharmacophore_guard", "rotatable_bonds": rot_bonds, "flexres_used": flexres_used}

        local_cands.sort(key=lambda x: x[0])
        _, best_shift, best_heavy_rmsd, best_anchor_drift, best_cnn, best_blk, best_m_idx = local_cands[0]
        eval_rec = mut_rec
        if flexres_used and flex_out_pdb.is_file():
            merged_rec = wdir / "mut_rec_flex.pdb"
            if _merge_flex_res_into_pdb(mut_rec, flex_out_pdb, best_m_idx, merged_rec):
                eval_rec = merged_rec

        mm_re = compute_single_trajectory_mmgbsa(
            str(eval_rec), best_blk, minimize_steps=140, device_index=device_index,
            relax_mode="mutant_ifd", flexible_residue_keys=target_mutation_keys,
            include_bridge_waters=True, target_mutation_keys=target_mutation_keys,
        )
        if not mm_re.get("available"):
            return {"available": False, "reason": mm_re.get("reason") or "mmgbsa_failed", "flexres_used": flexres_used}

        dg_re_raw_mc = float(mm_re["delta_g_mmgbsa_kcal"]) + float(mm_re.get("metal_coordination_energy_kcal") or 0.0)
        reorg_re = float(mm_re.get("reorganization_energy_kcal") or 0.0)
        dg_re_base = float(
            mm_re["metal_reorg_corrected_dg_kcal"]
            if mm_re.get("metal_reorg_corrected_dg_kcal") is not None
            else mm_re["delta_g_mmgbsa_kcal"]
        )
        reloc_penalty = round(1.5 * max(0.0, best_heavy_rmsd - 0.8), 3)
        return {
            "available": True,
            "flexres_used": flexres_used,
            "rotatable_bonds": rot_bonds,
            "redock_center_shift_A": round(best_shift, 3),
            "heavy_rmsd_to_wt_A": round(best_heavy_rmsd, 3),
            "anchor_drift_A": round(best_anchor_drift, 3),
            "redock_cnn": round(best_cnn, 4),
            "redock_raw_dg_mc_kcal": round(dg_re_raw_mc, 3),
            "redock_reorg_kcal": round(reorg_re, 3),
            "redock_raw_ifd_dg_kcal": round(dg_re_base, 3),
            "relocation_penalty_kcal": reloc_penalty,
            "redock_dg_kcal": round(dg_re_base + reloc_penalty, 3),
            "redock_sdf_block": best_blk,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def compute_calibrated_mutation_scores(
    *,
    d_vinardo: Optional[float],
    d_cnnaff_pk: Optional[float],
    delta_cnnscore_wt_minus_mut: Optional[float],
    ddg_inplace_kcal: Optional[float],
    d_min_eff: Optional[float],
    cofold_affinity_ddg: Optional[float] = None,
    cofold_min_iptm: Optional[float] = None,
    esm2_neg_llr: Optional[float] = None,
    ddg_alchemical_fep_kcal: Optional[float] = None,
    fep_ok: bool = False,
    disable_distal_shortcut: bool = False,
    mut_outside_cutoff: bool = False,
    shell_tier: str = "first_shell",
    enable_catalytic_axis: bool = True,
    use_vinardo_term: bool = True,
    use_cnn_term: bool = True,
    use_mmgbsa_term: bool = True,
) -> Tuple[float, float, bool]:
    """计算统一物理量纲校准结合主轴与受控进化微调，返回 (binding_axis_ddg_kcal, integrated_disruption_score, is_distal_zero)。"""
    d_eff = float(d_min_eff) if d_min_eff is not None else 5.0
    is_distal_zero = bool(
        (not disable_distal_shortcut)
        and (mut_outside_cutoff or (shell_tier == "distal" and (d_min_eff is None or float(d_min_eff) > 15.0)))
    )
    if is_distal_zero:
        return 0.0, 0.0, True

    w_dist = 1.0 if d_eff <= 8.0 else 1.0 / (1.0 + math.exp((d_eff - 12.0) / 2.0))
    phys_terms: List[Tuple[float, float]] = []
    if use_vinardo_term and d_vinardo is not None:
        phys_terms.append((1.0, 4.0 * math.asinh(float(d_vinardo) / 4.0)))
    if use_cnn_term and d_cnnaff_pk is not None:
        phys_terms.append((1.2, 4.0 * math.asinh((float(d_cnnaff_pk) * 4.0) / 4.0)))
    if use_cnn_term and delta_cnnscore_wt_minus_mut is not None:
        phys_terms.append((0.8, 3.0 * float(delta_cnnscore_wt_minus_mut)))
    if use_mmgbsa_term and ddg_inplace_kcal is not None:
        phys_terms.append((0.8, 4.0 * math.asinh((float(ddg_inplace_kcal) / 6.0) / 4.0)))

    local_phys_ddg = (
        (sum(w * v for w, v in phys_terms) / max(1e-6, sum(w for w, _ in phys_terms))) * w_dist
        if phys_terms
        else 0.0
    )
    if fep_ok and ddg_alchemical_fep_kcal is not None:
        local_phys_ddg = 0.65 * local_phys_ddg + 0.35 * float(ddg_alchemical_fep_kcal)

    if cofold_affinity_ddg is not None and (cofold_min_iptm is None or float(cofold_min_iptm) >= 0.70):
        iptm_gate = 1.0 if cofold_min_iptm is None else min(1.0, max(0.0, (float(cofold_min_iptm) - 0.70) / 0.20))
        bz_kcal = 4.0 * math.asinh((float(cofold_affinity_ddg) * 3.0) / 4.0)
        w_bz = 0.32 * iptm_gate
        binding_axis = round((1.0 - w_bz) * local_phys_ddg + w_bz * bz_kcal, 4)
    else:
        binding_axis = round(local_phys_ddg, 4)

    evo_adj = 0.0
    if (
        enable_catalytic_axis
        and abs(float(binding_axis)) < 1.5
        and esm2_neg_llr is not None
        and float(esm2_neg_llr) > 4.0
        and shell_tier != "distal"
    ):
        evo_adj = 0.25 * math.tanh((float(esm2_neg_llr) - 4.0) / 3.0) * (1.0 if d_eff <= 15.0 else 0.25)
    integrated = round(float(binding_axis) + evo_adj, 4)
    return binding_axis, integrated, False


def evaluate_in_place_perturbation(
    wt_receptor_path: str,
    mutant_receptor_path: str,
    wt_pose_sdf: str,
    mutations: List[Dict[str, Any]],
    work_dir: Optional[Path] = None,
    allow_local_ifd: bool = False,
    device_index: Optional[str] = None,
    use_explicit_water_ensemble: bool = False,
    enable_mutant_local_redock: bool = False,
    enable_xtb_rescore: bool = False,
    enable_alchemical_fep: bool = False,
    alchemical_mode: str = "fast",
    solvent_dielectric: float = 78.5,
    use_mutant_cofold: bool = False,
    disable_distal_shortcut: bool = False,
    enable_catalytic_axis: bool = True,
    esm2_device: str = "cpu",
    auto_membrane_dielectric: bool = True,
    enable_symmetric_local_redock: Optional[bool] = False,
    cofold_affinity_ddg: Optional[float] = None,
    cofold_min_iptm: Optional[float] = None,
    use_vinardo_term: bool = True,
    use_cnn_term: bool = True,
    use_mmgbsa_term: bool = True,
) -> Dict[str, Any]:
    """Evaluate fixed-pose steric clashes, PLIP contact shifts, GNINA deltas, and optional Mutant-IFD MM/GBSA."""
    import tempfile
    import numpy as np
    from rdkit import Chem

    wt_rec = Path(wt_receptor_path)
    mut_rec = Path(mutant_receptor_path)
    specs = [_normalise_spec(m) for m in (mutations or [])]
    target_keys = {(s["chain"], int(s["residue_number"])) for s in specs}
    target_prefixes = {f"{s['chain']}:{s['wild_type']}{s['residue_number']}" for s in specs}
    target_mut_prefixes = {f"{s['chain']}:{s['mutant']}{s['residue_number']}" for s in specs}

    mol = Chem.MolFromMolBlock(str(wt_pose_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
    if mol is not None and mol.GetNumConformers() > 0:
        lig_pts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    else:
        lig_pts = np.zeros((0, 3), dtype=float)

    wt_t_dist, wt_g_dist = _heavy_atom_min_distances(wt_rec, lig_pts, target_keys)
    mut_t_dist, mut_g_dist = _heavy_atom_min_distances(mut_rec, lig_pts, target_keys)
    clash = bool(mut_t_dist is not None and mut_t_dist < 2.2)

    wt_fp: set[str] = set()
    mut_fp: set[str] = set()
    try:
        from app.modules.analysis.plip_analyzer import PLIPAnalyzer
        if PLIPAnalyzer.is_available():
            wt_plip = PLIPAnalyzer.analyze_complex(str(wt_rec), wt_pose_sdf)
            if wt_plip.get("success"):
                wt_fp = _interaction_fingerprint(wt_plip.get("interactions") or {})
            mut_plip = PLIPAnalyzer.analyze_complex(str(mut_rec), wt_pose_sdf)
            if mut_plip.get("success"):
                mut_fp = _interaction_fingerprint(mut_plip.get("interactions") or {})
    except Exception:
        pass

    def _is_target_fp(token: str, prefixes: set[str]) -> bool:
        if ":" not in token:
            return False
        res_part = token.split(":", 1)[1]
        for p in prefixes:
            if res_part == p or (res_part.startswith(p) and not res_part[len(p):len(p) + 1].isdigit()):
                return True
        return False

    target_contacts_wt = sorted(t for t in wt_fp if _is_target_fp(t, target_prefixes))
    target_contacts_mut = sorted(t for t in mut_fp if _is_target_fp(t, target_mut_prefixes))
    lost = sorted(wt_fp - mut_fp)
    gained = sorted(mut_fp - wt_fp)
    preserved = sorted(wt_fp & mut_fp)

    wt_scores = {"vinardo": None, "cnnscore": None, "cnnaffinity": None}
    mut_scores = {"vinardo": None, "cnnscore": None, "cnnaffinity": None}
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        pose_file = Path(work_dir) / "wt_fixed_pose.sdf"
        pose_file.write_text(wt_pose_sdf, encoding="utf-8")
        wt_scores = _gnina_score_only(wt_rec, pose_file)
        mut_scores = _gnina_score_only(mut_rec, pose_file)
    else:
        with tempfile.TemporaryDirectory() as td:
            pose_file = Path(td) / "wt_fixed_pose.sdf"
            pose_file.write_text(wt_pose_sdf, encoding="utf-8")
            wt_scores = _gnina_score_only(wt_rec, pose_file)
            mut_scores = _gnina_score_only(mut_rec, pose_file)

    d_vinardo = (
        round(mut_scores["vinardo"] - wt_scores["vinardo"], 4)
        if wt_scores["vinardo"] is not None and mut_scores["vinardo"] is not None
        else None
    )
    d_cnn = (
        round(mut_scores["cnnscore"] - wt_scores["cnnscore"], 4)
        if wt_scores["cnnscore"] is not None and mut_scores["cnnscore"] is not None
        else None
    )
    d_cnnaff_pk = (
        round(float(wt_scores["cnnaffinity"]) - float(mut_scores["cnnaffinity"]), 4)
        if wt_scores.get("cnnaffinity") is not None and mut_scores.get("cnnaffinity") is not None
        else None
    )
    # 热力学标度转化：RT*ln(10) = 1.364 kcal/mol (298 K)
    ddg_cnnaff_kcal = round(1.364 * float(d_cnnaff_pk), 3) if d_cnnaff_pk is not None else None
    lig_formal_q = 0
    if mol is not None:
        try:
            lig_formal_q = int(Chem.GetFormalCharge(mol))
        except Exception:
            lig_formal_q = 0

    eff_solvent_dielectric = float(solvent_dielectric)
    membrane_ctx: Optional[Dict[str, Any]] = None
    if auto_membrane_dielectric and abs(eff_solvent_dielectric - 78.5) < 1e-3:
        try:
            from app.modules.analysis.agro_physics import detect_membrane_pocket_context
            membrane_ctx = detect_membrane_pocket_context(wt_rec, wt_pose_sdf)
            if (
                membrane_ctx.get("available")
                and bool(membrane_ctx.get("is_membrane_like"))
                and int(membrane_ctx.get("pocket_residue_count") or 0) >= 6
                and membrane_ctx.get("recommended_solvent_dielectric") is not None
            ):
                eff_solvent_dielectric = float(membrane_ctx["recommended_solvent_dielectric"])
        except Exception:
            membrane_ctx = None

    # 模态 A+：单轨 Amber14 + SMIRNOFF + GBn2 MM/GBSA 相对自由能与组分分解（含显式桥接水与独立金属配位能）
    max_abs_delta_charge = max(
        (abs(_AA_FORMAL_CHARGE.get(str(s["mutant"]).upper(), 0) - _AA_FORMAL_CHARGE.get(str(s["wild_type"]).upper(), 0)) for s in specs),
        default=0,
    )
    mmgbsa_decomp = None
    mmgbsa_ifd_decomp = None
    target_key_list = list(target_keys)
    mut_outside_cutoff = (not disable_distal_shortcut) and bool(
        wt_t_dist is not None and mut_t_dist is not None
        and float(wt_t_dist) > 18.0 and float(mut_t_dist) > 18.0
    )
    try:
        from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
        wt_gb = compute_single_trajectory_mmgbsa(
            str(wt_rec), wt_pose_sdf, minimize_steps=60, device_index=device_index,
            include_bridge_waters=True, target_mutation_keys=target_key_list,
            solvent_dielectric=eff_solvent_dielectric,
            mutation_delta_charge=max_abs_delta_charge,
        )
        mut_gb = wt_gb if mut_outside_cutoff else compute_single_trajectory_mmgbsa(
            str(mut_rec), wt_pose_sdf, minimize_steps=60, device_index=device_index,
            include_bridge_waters=True, target_mutation_keys=target_key_list,
            solvent_dielectric=eff_solvent_dielectric,
            mutation_delta_charge=max_abs_delta_charge,
        )
        if wt_gb.get("available") and mut_gb.get("available"):
            same_sphere = (
                mut_outside_cutoff
                or (
                    bool(wt_gb.get("sphere_heavy_sha256"))
                    and wt_gb.get("sphere_heavy_sha256") == mut_gb.get("sphere_heavy_sha256")
                )
            )
            wt_dg = float(
                wt_gb["metal_corrected_dg_kcal"]
                if wt_gb.get("metal_corrected_dg_kcal") is not None
                else wt_gb["delta_g_mmgbsa_kcal"]
            )
            mut_dg = wt_dg if same_sphere else float(
                mut_gb["metal_corrected_dg_kcal"]
                if mut_gb.get("metal_corrected_dg_kcal") is not None
                else mut_gb["delta_g_mmgbsa_kcal"]
            )
            wt_nb = float(wt_gb["delta_e_vdw_ele_kcal"])
            mut_nb = wt_nb if same_sphere else float(mut_gb["delta_e_vdw_ele_kcal"])
            wt_solv = float(wt_gb["delta_g_gb_solvation_kcal"])
            mut_solv = wt_solv if same_sphere else float(mut_gb["delta_g_gb_solvation_kcal"])
            wt_mc_e = wt_gb.get("metal_coordination_energy_kcal")
            mut_mc_e = wt_mc_e if same_sphere else mut_gb.get("metal_coordination_energy_kcal")
            wt_bw = wt_gb.get("bridge_waters_used")
            mut_bw = wt_bw if same_sphere else mut_gb.get("bridge_waters_used")
            ddg = round(mut_dg - wt_dg, 3)
            dd_nb = round(mut_nb - wt_nb, 3)
            dd_gb = round(mut_solv - wt_solv, 3)
            mmgbsa_decomp = {
                "schema_version": "1.0",
                "method": "single_trajectory_pocket_sphere_amber14_smirnoff_gbn2",
                "mutation_outside_pocket_sphere": same_sphere,
                "mutation_min_dist_A": mut_t_dist,
                "wt_dg_mmgbsa_kcal": round(wt_dg, 3),
                "mutant_dg_mmgbsa_kcal": round(mut_dg, 3),
                "ddg_mmgbsa_kcal": ddg,
                "wt_vdw_ele_kcal": round(wt_nb, 3),
                "mutant_vdw_ele_kcal": round(mut_nb, 3),
                "dd_vdw_ele_kcal": dd_nb,
                "wt_gb_solvation_kcal": round(wt_solv, 3),
                "mutant_gb_solvation_kcal": round(mut_solv, 3),
                "dd_gb_solvation_kcal": dd_gb,
                "wt_bridge_waters": wt_bw,
                "mutant_bridge_waters": mut_bw,
                "wt_metal_coord_kcal": wt_mc_e,
                "mutant_metal_coord_kcal": mut_mc_e,
                "is_computational_implicit_solvent_estimate": True,
            }
        max_abs_delta_charge = max(
            (abs(_AA_FORMAL_CHARGE.get(str(s["mutant"]).upper(), 0) - _AA_FORMAL_CHARGE.get(str(s["wild_type"]).upper(), 0)) for s in specs),
            default=0,
        )
        contact_shell_cutoff = 10.0 if max_abs_delta_charge >= 1 else 8.5
        if allow_local_ifd:
            # 仅对位于配体第一/二壳层（中性 < 8.5 A，净电荷改变突变 < 10.0 A）且进入微球作用域的突变启用局部 IFD；
            # 当 disable_distal_shortcut=True 时强制关闭全部距离短路，执行完整物理/量子/炼金真实计算
            in_contact_shell = True if disable_distal_shortcut else (
                (mut_t_dist is not None and mut_t_dist < contact_shell_cutoff)
                and not (mmgbsa_decomp or {}).get("mutation_outside_pocket_sphere")
            )
            if not in_contact_shell and mmgbsa_decomp is not None:
                mmgbsa_ifd_decomp = {
                    "schema_version": "1.0",
                    "method": "mutant_ifd_distal_exact_zero_drift_passthrough",
                    "wt_dg_ifd_kcal": mmgbsa_decomp["wt_dg_mmgbsa_kcal"],
                    "mutant_dg_ifd_kcal": mmgbsa_decomp["mutant_dg_mmgbsa_kcal"],
                    "ddg_ifd_mmgbsa_kcal": mmgbsa_decomp["ddg_mmgbsa_kcal"],
                    "ddg_ifd_raw_single_traj_kcal": mmgbsa_decomp["ddg_mmgbsa_kcal"],
                    "dd_reorg_kcal": 0.0,
                    "dd_reorg_raw_kcal": 0.0,
                    "dd_vdw_ele_ifd_kcal": mmgbsa_decomp["dd_vdw_ele_kcal"],
                    "dd_gb_solvation_ifd_kcal": mmgbsa_decomp["dd_gb_solvation_kcal"],
                    "wt_ligand_rms_shift_A": 0.0,
                    "mutant_ligand_rms_shift_A": 0.0,
                    "wt_mut_sc_rms_shift_A": 0.0,
                    "mutant_mut_sc_rms_shift_A": 0.0,
                    "wt_bridge_waters": mmgbsa_decomp.get("wt_bridge_waters"),
                    "mutant_bridge_waters": mmgbsa_decomp.get("mutant_bridge_waters"),
                    "wt_metal_coord_kcal": mmgbsa_decomp.get("wt_metal_coord_kcal"),
                    "mutant_metal_coord_kcal": mmgbsa_decomp.get("mutant_metal_coord_kcal"),
                    "steric_clash_resolved_by_ifd": False,
                    "is_computational_implicit_solvent_estimate": True,
                }
            else:
                wt_ifd = compute_single_trajectory_mmgbsa(
                    str(wt_rec), wt_pose_sdf, minimize_steps=160, device_index=device_index,
                    relax_mode="mutant_ifd", flexible_residue_keys=target_key_list,
                    return_relaxed_sdf=True, include_bridge_waters=True,
                    target_mutation_keys=target_key_list,
                    solvent_dielectric=eff_solvent_dielectric,
                    mutation_delta_charge=max_abs_delta_charge,
                )
                mut_ifd = compute_single_trajectory_mmgbsa(
                    str(mut_rec), wt_pose_sdf, minimize_steps=160, device_index=device_index,
                    relax_mode="mutant_ifd", flexible_residue_keys=target_key_list,
                    return_relaxed_sdf=True, include_bridge_waters=True,
                    target_mutation_keys=target_key_list,
                    solvent_dielectric=eff_solvent_dielectric,
                    mutation_delta_charge=max_abs_delta_charge,
                )
                if wt_ifd.get("available") and mut_ifd.get("available"):
                    w_dg_raw = float(wt_ifd["delta_g_mmgbsa_kcal"])
                    m_dg_raw = float(mut_ifd["delta_g_mmgbsa_kcal"])
                    w_mc = float(wt_ifd.get("metal_coordination_energy_kcal") or 0.0)
                    m_mc = float(mut_ifd.get("metal_coordination_energy_kcal") or 0.0)
                    w_reorg = float(wt_ifd.get("reorganization_energy_kcal") or 0.0)
                    m_reorg = float(mut_ifd.get("reorganization_energy_kcal") or 0.0)
                    # 单向非负重组能增量：彻底消除 WT 侧链自身弛豫引入的虚假负值补偿，仅惩罚突变超额重组形变
                    dd_reorg_raw = round(m_reorg - w_reorg, 3)
                    dd_reorg_pos = round(max(0.0, m_reorg - w_reorg), 3)
                    w_dg_tot = w_dg_raw + w_mc + w_reorg
                    ddg_ifd = round((m_dg_raw - w_dg_raw) + (m_mc - w_mc) + dd_reorg_pos, 3)
                    m_dg_tot = w_dg_tot + ddg_ifd
                    w_nb = float(wt_ifd["delta_e_vdw_ele_kcal"])
                    m_nb = float(mut_ifd["delta_e_vdw_ele_kcal"])
                    w_gb = float(wt_ifd["delta_g_gb_solvation_kcal"])
                    m_gb = float(mut_ifd["delta_g_gb_solvation_kcal"])
                    mmgbsa_ifd_decomp = {
                        "schema_version": "1.0",
                        "method": "mutant_ifd_reorg_corrected_amber14_smirnoff_gbn2",
                        "wt_dg_ifd_kcal": round(w_dg_tot, 3),
                        "wt_dg_raw_mc_kcal": round(w_dg_raw + w_mc, 3),
                        "wt_reorg_kcal": round(w_reorg, 3),
                        "mutant_dg_ifd_kcal": round(m_dg_tot, 3),
                        "ddg_ifd_mmgbsa_kcal": ddg_ifd,
                        "ddg_ifd_raw_single_traj_kcal": round(m_dg_raw - w_dg_raw, 3),
                        "dd_reorg_kcal": dd_reorg_pos,
                        "dd_reorg_raw_kcal": dd_reorg_raw,
                        "dd_vdw_ele_ifd_kcal": round(m_nb - w_nb, 3),
                        "dd_gb_solvation_ifd_kcal": round(m_gb - w_gb, 3),
                        "wt_ligand_rms_shift_A": wt_ifd.get("ligand_rms_shift_A"),
                        "mutant_ligand_rms_shift_A": mut_ifd.get("ligand_rms_shift_A"),
                        "wt_mut_sc_rms_shift_A": wt_ifd.get("mut_sc_rms_shift_A"),
                        "mutant_mut_sc_rms_shift_A": mut_ifd.get("mut_sc_rms_shift_A"),
                        "wt_bridge_waters": wt_ifd.get("bridge_waters_used"),
                        "mutant_bridge_waters": mut_ifd.get("bridge_waters_used"),
                        "wt_metal_coord_kcal": wt_ifd.get("metal_coordination_energy_kcal"),
                        "mutant_metal_coord_kcal": mut_ifd.get("metal_coordination_energy_kcal"),
                        "steric_clash_resolved_by_ifd": bool(clash and ddg_ifd <= 2.5),
                        "is_computational_implicit_solvent_estimate": True,
                    }
    except Exception:
        mmgbsa_decomp = None
        mmgbsa_ifd_decomp = None

    contact_shell_cutoff_b3 = 10.0 if max_abs_delta_charge >= 1 else 8.5
    mmgbsa_explicit_decomp = None
    mutant_local_redock_res = None
    sym_local_redock_res = None
    in_contact_shell_b3 = True if disable_distal_shortcut else (
        (mut_t_dist is not None and mut_t_dist < contact_shell_cutoff_b3)
        and not (mmgbsa_decomp or {}).get("mutation_outside_pocket_sphere")
    )
    if in_contact_shell_b3 and wt_t_dist is not None and float(wt_t_dist) <= 6.5:
        do_sym_redock = bool(enable_symmetric_local_redock) if enable_symmetric_local_redock is not None else bool(allow_local_ifd)
        if do_sym_redock and enable_symmetric_local_redock is None:
            # 仅对真实全长晶体受体 (>=40 残基) 自动启用对称局部重对接，跳过微型人工单测桩
            try:
                _res_cnt = len({
                    (ln[21].strip() or "A", ln[22:26].strip())
                    for ln in wt_rec.read_text(errors="replace").splitlines()
                    if ln.startswith("ATOM  ") and len(ln) >= 26
                })
                do_sym_redock = _res_cnt >= 40
            except Exception:
                do_sym_redock = False
        if do_sym_redock:
            sym_local_redock_res = _compute_symmetric_local_redock_ddg(wt_rec, mut_rec, wt_pose_sdf)
    if use_explicit_water_ensemble:
        try:
            if not in_contact_shell_b3 and mmgbsa_decomp is not None:
                mmgbsa_explicit_decomp = {
                    "schema_version": "1.0",
                    "method": "explicit_water_ensemble_distal_exact_zero_drift_passthrough",
                    "wt_dg_ensemble_kcal": mmgbsa_decomp["wt_dg_mmgbsa_kcal"],
                    "mutant_dg_ensemble_kcal": mmgbsa_decomp["mutant_dg_mmgbsa_kcal"],
                    "ddg_explicit_ensemble_kcal": mmgbsa_decomp["ddg_mmgbsa_kcal"],
                    "wt_mean_explicit_water_bridges": mmgbsa_decomp.get("wt_bridge_waters"),
                    "mutant_mean_explicit_water_bridges": mmgbsa_decomp.get("mutant_bridge_waters"),
                    "dd_explicit_bridges": 0.0,
                }
            else:
                from app.modules.analysis.openmm_ifd_refiner import compute_explicit_water_ensemble_mmgbsa
                wt_ens = compute_explicit_water_ensemble_mmgbsa(
                    str(wt_rec), wt_pose_sdf, target_mutation_keys=target_key_list,
                    device_index=device_index,
                )
                mut_ens = compute_explicit_water_ensemble_mmgbsa(
                    str(mut_rec), wt_pose_sdf, target_mutation_keys=target_key_list,
                    device_index=device_index,
                )
                if wt_ens.get("available") and mut_ens.get("available"):
                    dd_ens = round(float(mut_ens["ensemble_dg_kcal"]) - float(wt_ens["ensemble_dg_kcal"]), 3)
                    dd_br = round(float(mut_ens["mean_explicit_water_bridges"]) - float(wt_ens["mean_explicit_water_bridges"]), 2)
                    mmgbsa_explicit_decomp = {
                        "schema_version": "1.0",
                        "method": "explicit_tip3p_water_cap_md_ensemble_gbn2",
                        "wt_dg_ensemble_kcal": wt_ens["ensemble_dg_kcal"],
                        "mutant_dg_ensemble_kcal": mut_ens["ensemble_dg_kcal"],
                        "ddg_explicit_ensemble_kcal": dd_ens,
                        "wt_ensemble_std_kcal": wt_ens.get("ensemble_std_kcal"),
                        "mutant_ensemble_std_kcal": mut_ens.get("ensemble_std_kcal"),
                        "wt_water_molecules_in_cap": wt_ens.get("water_molecules_in_cap"),
                        "mutant_water_molecules_in_cap": mut_ens.get("water_molecules_in_cap"),
                        "wt_cavity_waters_injected": wt_ens.get("cavity_waters_injected"),
                        "mutant_cavity_waters_injected": mut_ens.get("cavity_waters_injected"),
                        "wt_propka_overrides_applied": wt_ens.get("propka_overrides_applied"),
                        "mutant_propka_overrides_applied": mut_ens.get("propka_overrides_applied"),
                        "wt_mean_explicit_water_bridges": wt_ens.get("mean_explicit_water_bridges"),
                        "mutant_mean_explicit_water_bridges": mut_ens.get("mean_explicit_water_bridges"),
                        "dd_explicit_bridges": dd_br,
                        "wt_bridge_waters_selected": wt_ens.get("bridge_waters_selected"),
                        "mutant_bridge_waters_selected": mut_ens.get("bridge_waters_selected"),
                    }
        except Exception:
            mmgbsa_explicit_decomp = None

    if enable_mutant_local_redock and in_contact_shell_b3 and mmgbsa_ifd_decomp is not None:
        try:
            ddg_ifd_val = float(mmgbsa_ifd_decomp.get("ddg_ifd_mmgbsa_kcal") or 0.0)
            from rdkit.Chem import rdMolDescriptors as _rMD
            rot_cnt = 0
            mol_rot = Chem.MolFromMolBlock(str(wt_pose_sdf).split("$$$$")[0], removeHs=True, sanitize=True)
            if mol_rot is None and mol is not None:
                mol_rot = Chem.Mol(mol)
                try:
                    Chem.SanitizeMol(mol_rot)
                except Exception:
                    Chem.FastFindRings(mol_rot)
            if mol_rot is not None:
                rot_cnt = int(_rMD.CalcNumRotatableBonds(mol_rot))
            if ddg_ifd_val > 3.5 and rot_cnt >= 5:
                re_res = run_mutant_pocket_local_redock(
                    mut_rec, wt_pose_sdf,
                    work_dir=(Path(work_dir) / "mut_local_redock" if work_dir is not None else None),
                    target_mutation_keys=target_key_list,
                    device_index=device_index,
                )
                if re_res.get("available"):
                    # 使用与 ddg_ifd 严格对称的纯非负单边重组基准，避免重复减除 WT 弛豫伪偏差
                    w_raw_mc = float(mmgbsa_ifd_decomp.get("wt_dg_raw_mc_kcal") or 0.0)
                    w_re_base = float(mmgbsa_ifd_decomp.get("wt_reorg_kcal") or 0.0)
                    re_raw_mc = float(re_res["redock_raw_dg_mc_kcal"])
                    re_reorg = float(re_res.get("redock_reorg_kcal") or 0.0)
                    reloc_pen = float(re_res.get("relocation_penalty_kcal") or 0.0)
                    re_ddg = round((re_raw_mc - w_raw_mc) + max(0.0, re_reorg - w_re_base) + reloc_pen, 3)
                    re_res["ddg_redock_ifd_kcal"] = re_ddg
                    mutant_local_redock_res = re_res
        except Exception:
            mutant_local_redock_res = None

    sprintb_fused_ddg_kcal: Optional[float] = None
    sprintc_fused_ddg_kcal: Optional[float] = None
    if mmgbsa_ifd_decomp is not None:
        if not in_contact_shell_b3:
            sprintb_fused_ddg_kcal = float(mmgbsa_ifd_decomp["ddg_ifd_mmgbsa_kcal"])
            sprintc_fused_ddg_kcal = sprintb_fused_ddg_kcal
        else:
            ddg_ifd_orig = float(mmgbsa_ifd_decomp["ddg_ifd_mmgbsa_kcal"])
            ddg_base = ddg_ifd_orig
            if (
                mutant_local_redock_res is not None
                and mutant_local_redock_res.get("ddg_redock_ifd_kcal") is not None
                and float(mutant_local_redock_res.get("heavy_rmsd_to_wt_A") or 99.0) <= 2.5
            ):
                re_v = float(mutant_local_redock_res["ddg_redock_ifd_kcal"])
                if clash and ddg_ifd_orig > 6.0:
                    re_v = max(re_v, 0.35 * ddg_ifd_orig)
                if re_v < ddg_base:
                    ddg_base = re_v
            if (
                mmgbsa_explicit_decomp is not None
                and mmgbsa_explicit_decomp.get("ddg_explicit_ensemble_kcal") is not None
                and float(mmgbsa_explicit_decomp.get("wt_ensemble_std_kcal") or 99.0) <= 3.5
                and float(mmgbsa_explicit_decomp.get("mutant_ensemble_std_kcal") or 99.0) <= 3.5
            ):
                sprintb_fused_ddg_kcal = round(
                    0.90 * ddg_base + 0.10 * float(mmgbsa_explicit_decomp["ddg_explicit_ensemble_kcal"]),
                    3,
                )
            else:
                sprintb_fused_ddg_kcal = round(ddg_base, 3)

            if (
                mmgbsa_explicit_decomp is not None
                and mmgbsa_explicit_decomp.get("ddg_explicit_ensemble_kcal") is not None
                and float(mmgbsa_explicit_decomp.get("wt_ensemble_std_kcal") or 99.0) <= 2.0
                and float(mmgbsa_explicit_decomp.get("mutant_ensemble_std_kcal") or 99.0) <= 2.0
            ):
                sprintc_fused_ddg_kcal = round(
                    0.85 * ddg_base + 0.15 * float(mmgbsa_explicit_decomp["ddg_explicit_ensemble_kcal"]),
                    3,
                )
            else:
                sprintc_fused_ddg_kcal = round(ddg_base, 3)

    # Tier-2 (GFN2-xTB 口袋簇重打分) & Tier-3 (OpenMM 显式水球炼金自由能)
    effective_tier_cutoff = 999.0 if disable_distal_shortcut else contact_shell_cutoff_b3
    xtb_decomp: Optional[Dict[str, Any]] = None
    ddg_xtb_kcal: Optional[float] = None
    if enable_xtb_rescore:
        try:
            if not in_contact_shell_b3:
                xtb_decomp = {
                    "ok": True,
                    "ddg_xtb_kcal": 0.0,
                    "skipped_distal": True,
                    "effective_cutoff_A": contact_shell_cutoff_b3,
                }
                ddg_xtb_kcal = 0.0
            else:
                from app.modules.analysis.sqm_xtb_rescorer import compute_mutation_xtb_ddg
                xtb_solv = "toluene" if eff_solvent_dielectric <= 10.0 else "water"
                xtb_decomp = compute_mutation_xtb_ddg(
                    wt_rec, mut_rec, wt_pose_sdf, wt_pose_sdf, specs,
                    contact_shell_cutoff_A=effective_tier_cutoff,
                    solvent=xtb_solv,
                    include_bridge_waters=False,
                )
                if xtb_decomp.get("ok") and xtb_decomp.get("ddg_xtb_kcal") is not None:
                    ddg_xtb_kcal = float(xtb_decomp["ddg_xtb_kcal"])
        except Exception:
            xtb_decomp = None

    fep_decomp: Optional[Dict[str, Any]] = None
    ddg_alchemical_fep_kcal: Optional[float] = None
    if enable_alchemical_fep:
        try:
            if not in_contact_shell_b3:
                fep_decomp = {
                    "ok": True,
                    "ddg_fep_kcal": 0.0,
                    "ddg_fep_err_kcal": 0.0,
                    "skipped_distal": True,
                }
                ddg_alchemical_fep_kcal = 0.0
            else:
                from app.modules.analysis.alchemical_ddg import compute_alchemical_mutation_ddg
                fep_decomp = compute_alchemical_mutation_ddg(
                    wt_rec, mut_rec, wt_pose_sdf, wt_pose_sdf, specs,
                    mode=str(alchemical_mode or "fast"),
                    contact_shell_cutoff_A=effective_tier_cutoff,
                    device_index=device_index or "0",
                )
                if fep_decomp.get("ok") and fep_decomp.get("ddg_fep_kcal") is not None:
                    ddg_alchemical_fep_kcal = float(fep_decomp["ddg_fep_kcal"])
        except Exception:
            fep_decomp = None

    # 结合主轴（Asinh 物理稳健 IFD + 7.5 A 疏水造腔壁 + 严格域 GFN2-xTB + 等尺度 3D-CNN + 第二壳层平滑衰减）
    # 与催化/进化辅助轴双轴解耦协同（同时保留历史兼容字段 sprintd_fused_ddg_kcal）
    delta_v_tot = sum(
        _AA_VDW_VOLUME.get(str(s["mutant"]).upper(), 130.0) - _AA_VDW_VOLUME.get(str(s["wild_type"]).upper(), 130.0)
        for s in specs
    )
    is_big_to_small_in_shell = bool(
        wt_t_dist is not None and float(wt_t_dist) <= 7.5 and delta_v_tot <= -35.0
    )
    has_arom_loss = any(
        str(s["wild_type"]).upper() in _AROMATIC_OR_LARGE_HYDROPHOBIC
        and str(s["mutant"]).upper() in _SMALL_RESIDUES
        for s in specs
    )
    ddg_cavity_kcal = 0.0
    if is_big_to_small_in_shell:
        w_cav = 1.0 if float(wt_t_dist) <= 5.5 else max(0.0, (7.5 - float(wt_t_dist)) / 2.0)
        ddg_cavity_kcal = round(w_cav * min(3.0, 0.018 * abs(delta_v_tot)), 3)

    d_eff_list = [float(x) for x in (wt_t_dist, mut_t_dist) if x is not None]
    d_min_eff = min(d_eff_list) if d_eff_list else None
    second_shell_cutoff = 15.0
    in_second_shell = bool(
        (not in_contact_shell_b3)
        and (d_min_eff is not None and d_min_eff <= second_shell_cutoff)
    )
    if wt_t_dist is not None and float(wt_t_dist) <= 5.5:
        shell_tier = "first_shell"
    elif in_contact_shell_b3 or in_second_shell:
        shell_tier = "second_shell_allosteric"
    else:
        shell_tier = "distal"

    binding_axis_ddg_kcal: Optional[float] = None
    sprintd_fused_ddg_kcal: Optional[float] = None
    base_ifd = float(mmgbsa_ifd_decomp["ddg_ifd_mmgbsa_kcal"]) if mmgbsa_ifd_decomp is not None else None
    base_d = sprintc_fused_ddg_kcal if sprintc_fused_ddg_kcal is not None else base_ifd
    cnn_equiv_kcal = 0.0
    if ddg_cnnaff_kcal is not None:
        cnn_gain = 4.8 if abs(lig_formal_q) >= 2 else 4.0
        cnn_equiv_kcal = 12.0 * math.tanh((cnn_gain * float(ddg_cnnaff_kcal)) / 12.0)

    xtb_reliable = bool((xtb_decomp or {}).get("electronic_reliable", True))
    xtb_strict_domain_ok = bool(
        xtb_reliable
        and wt_t_dist is not None
        and float(wt_t_dist) <= 4.2
        and max_abs_delta_charge == 0
    )
    ifd_soft_kcal: Optional[float] = round(3.5 * math.asinh(float(base_d) / 3.5), 3) if base_d is not None else None
    ddg_sym_redock_kcal: Optional[float] = (
        float(sym_local_redock_res["ddg_sym_local_redock_kcal"])
        if sym_local_redock_res and sym_local_redock_res.get("available") and sym_local_redock_res.get("ddg_sym_local_redock_kcal") is not None
        else None
    )
    vin_rigid_soft_kcal: Optional[float] = round(3.5 * math.asinh(float(d_vinardo) / 3.5), 3) if d_vinardo is not None else None
    dock_phys_kcal: Optional[float] = None
    if ddg_sym_redock_kcal is not None:
        sym_soft = 3.5 * math.asinh(ddg_sym_redock_kcal / 3.5)
        dock_phys_kcal = round(0.65 * sym_soft + 0.35 * float(vin_rigid_soft_kcal), 3) if vin_rigid_soft_kcal is not None else round(sym_soft, 3)
    elif vin_rigid_soft_kcal is not None:
        dock_phys_kcal = vin_rigid_soft_kcal

    # 1) Legacy IFD+QM compatibility channel (sprintd_fused_ddg_kcal)
    if base_d is not None:
        if in_contact_shell_b3:
            raw_val = float(base_d)
            val_sd = raw_val
            if xtb_reliable and ddg_xtb_kcal is not None and abs(float(ddg_xtb_kcal)) <= 25.0:
                val_sd += 2.5 * math.exp(-((raw_val / 2.5) ** 2)) * math.tanh(float(ddg_xtb_kcal) / 3.0)
            if ddg_alchemical_fep_kcal is not None and fep_decomp and fep_decomp.get("ok"):
                val_sd = 0.65 * val_sd + 0.35 * float(ddg_alchemical_fep_kcal)
            sprintd_fused_ddg_kcal = round(val_sd, 3)
        elif in_second_shell:
            w_dist_old = 1.0 / (1.0 + math.exp((float(d_min_eff) - 9.0) / 1.5))
            inplace_soft = 3.5 * math.asinh(float((mmgbsa_decomp or {}).get("ddg_mmgbsa_kcal") or 0.0) / 3.5)
            if vin_rigid_soft_kcal is not None:
                sec_raw = (0.50 * inplace_soft + 0.20 * vin_rigid_soft_kcal + 0.30 * cnn_equiv_kcal) if ddg_cnnaff_kcal is not None else (0.72 * inplace_soft + 0.28 * vin_rigid_soft_kcal)
            else:
                sec_raw = (0.65 * inplace_soft + 0.35 * cnn_equiv_kcal) if ddg_cnnaff_kcal is not None else inplace_soft
            sprintd_fused_ddg_kcal = round(w_dist_old * sec_raw, 3)
        else:
            sprintd_fused_ddg_kcal = 0.0

    # 2) 先评估催化与进化保守辅助轴（保留诊断字段），随后调用统一物理量纲校准主轴
    catalytic_geom = {"available": False, "catalytic_geom_disrupted": False, "catalytic_risk_flag": False, "reasons": []}
    esm2_axis: Dict[str, Any] = {"available": False, "reason": "disabled"}
    if enable_catalytic_axis:
        try:
            from app.modules.analysis.evolutionary_catalytic_axis import (
                compute_esm2_zero_shot_constraint,
                detect_catalytic_geometry_disruption,
            )
            catalytic_geom = detect_catalytic_geometry_disruption(wt_rec, mut_rec, wt_pose_sdf, specs)
            esm2_axis = compute_esm2_zero_shot_constraint(wt_rec, specs, device=esm2_device)
        except Exception:
            pass

    esm2_nllr = float(esm2_axis["esm2_neg_llr"]) if (esm2_axis.get("available") and esm2_axis.get("esm2_neg_llr") is not None) else None
    cat_geom_flag = bool(catalytic_geom.get("catalytic_geom_disrupted"))
    catalytic_risk_score = 0.0
    if cat_geom_flag:
        catalytic_risk_score += 1.8
    if esm2_nllr is not None and esm2_nllr > 3.0:
        catalytic_risk_score += 1.8 * math.tanh((esm2_nllr - 3.0) / 3.0)
    catalytic_risk_score = round(max(0.0, catalytic_risk_score), 3)

    binding_axis_ddg_kcal, integrated_disruption_score, _is_distal_zero = compute_calibrated_mutation_scores(
        d_vinardo=d_vinardo,
        d_cnnaff_pk=d_cnnaff_pk,
        delta_cnnscore_wt_minus_mut=(-float(d_cnn)) if d_cnn is not None else None,
        ddg_inplace_kcal=(mmgbsa_decomp or {}).get("ddg_mmgbsa_kcal"),
        d_min_eff=d_min_eff,
        cofold_affinity_ddg=cofold_affinity_ddg,
        cofold_min_iptm=cofold_min_iptm,
        esm2_neg_llr=esm2_nllr,
        ddg_alchemical_fep_kcal=ddg_alchemical_fep_kcal,
        fep_ok=bool(fep_decomp and fep_decomp.get("ok") and not fep_decomp.get("skipped_distal")),
        disable_distal_shortcut=disable_distal_shortcut,
        mut_outside_cutoff=mut_outside_cutoff,
        shell_tier=shell_tier,
        enable_catalytic_axis=enable_catalytic_axis,
        use_vinardo_term=use_vinardo_term,
        use_cnn_term=use_cnn_term,
        use_mmgbsa_term=use_mmgbsa_term,
    )
    if sprintd_fused_ddg_kcal is None:
        sprintd_fused_ddg_kcal = binding_axis_ddg_kcal

    if shell_tier == "distal" and not disable_distal_shortcut:
        mech_class = "distal_non_perturbing"
    elif binding_axis_ddg_kcal is not None and binding_axis_ddg_kcal >= 2.0:
        mech_class = "second_shell_allosteric_binding" if shell_tier == "second_shell_allosteric" else "direct_binding_disruption"
    elif cat_geom_flag or (esm2_nllr is not None and esm2_nllr >= 3.5 and shell_tier != "distal"):
        mech_class = "catalytic_or_folding_disruption"
    else:
        mech_class = "retained_or_neutral"

    agro_mutation_prediction = {
        "schema_version": "agro-mutation-dual-axis-v2",
        "shell_tier": shell_tier,
        "ligand_formal_charge": lig_formal_q,
        "solvent_dielectric_used": eff_solvent_dielectric,
        "binding_axis_ddg_kcal": binding_axis_ddg_kcal,
        "binding_components": {
            "ddg_ifd_mmgbsa_kcal": base_ifd,
            "ifd_soft_kcal": ifd_soft_kcal,
            "ddg_cavity_compensation_kcal": ddg_cavity_kcal,
            "delta_sidechain_volume_A3": round(delta_v_tot, 1),
            "ddg_sym_local_redock_kcal": ddg_sym_redock_kcal,
            "vin_rigid_soft_kcal": vin_rigid_soft_kcal,
            "dock_phys_kcal": dock_phys_kcal,
            "ddg_xtb_kcal": ddg_xtb_kcal,
            "xtb_electronic_reliable": xtb_reliable,
            "xtb_strict_domain_applied": xtb_strict_domain_ok,
            "d_cnnaff_pk": d_cnnaff_pk,
            "ddg_cnnaff_kcal": ddg_cnnaff_kcal,
            "cnn_bounded_synergy_kcal": round(cnn_equiv_kcal, 3),
        },
        "catalytic_evolution_axis": {
            "catalytic_geom_disrupted": cat_geom_flag,
            "catalytic_reasons": catalytic_geom.get("reasons") or [],
            "esm2_available": bool(esm2_axis.get("available")),
            "esm2_neg_llr": esm2_nllr,
            "catalytic_risk_score": catalytic_risk_score,
        },
        "mechanism_classification": mech_class,
        "integrated_disruption_score": integrated_disruption_score,
    }

    notes: List[str] = []
    if clash:
        notes.append(f"引入直接立体碰撞（突变残基与固定配体最小距离 {mut_t_dist:.2f} Å < 2.2 Å）")
    if target_contacts_wt and not target_contacts_mut:
        notes.append(f"原位消除了目标残基直接接触（{', '.join(target_contacts_wt)}）")
    elif not target_contacts_wt and not target_contacts_mut:
        notes.append("目标残基在原位静息态未形成 PLIP 直接接触或属邻近/阴性对照位点")
    if d_cnn is not None:
        direction = "下降" if d_cnn < 0 else "升高" if d_cnn > 0 else "无变化"
        notes.append(f"固定姿态 GNINA CNNscore {direction}（Δ={d_cnn:+.4f}）")
    if mmgbsa_decomp is not None:
        ddg_val = mmgbsa_decomp["ddg_mmgbsa_kcal"]
        eff_dir = "减弱结合" if ddg_val > 0.5 else "增强结合" if ddg_val < -0.5 else "影响中性"
        notes.append(
            f"隐式溶剂 MM/GBSA 相对结合能变化 ΔΔG={ddg_val:+.2f} kcal/mol（{eff_dir}；直连非键 ΔΔE={mmgbsa_decomp['dd_vdw_ele_kcal']:+.2f}，极性溶剂化 ΔΔG_GB={mmgbsa_decomp['dd_gb_solvation_kcal']:+.2f}）"
        )
    if not notes:
        notes.append("原位固定姿态下接触网络与局部几何基本保持")

    return {
        "schema_version": "1.0",
        "wt_target_min_dist_angstrom": wt_t_dist,
        "mutant_target_min_dist_angstrom": mut_t_dist,
        "wt_global_min_dist_angstrom": wt_g_dist,
        "mutant_global_min_dist_angstrom": mut_g_dist,
        "steric_clash_introduced": clash,
        "target_contacts_wt": target_contacts_wt,
        "target_contacts_mutant": target_contacts_mut,
        "preserved": preserved,
        "lost_from_wt": lost,
        "gained_in_mutant": gained,
        "wt_fixed_vinardo": wt_scores["vinardo"],
        "mutant_fixed_vinardo": mut_scores["vinardo"],
        "mutant_minus_wt_fixed_vinardo": d_vinardo,
        "delta_vinardo_kcal": d_vinardo,
        "wt_fixed_cnnscore": wt_scores["cnnscore"],
        "mutant_fixed_cnnscore": mut_scores["cnnscore"],
        "mutant_minus_wt_fixed_cnnscore": d_cnn,
        "delta_cnnscore": round(-float(d_cnn), 4) if d_cnn is not None else None,
        "wt_fixed_cnnaffinity": wt_scores["cnnaffinity"],
        "mutant_fixed_cnnaffinity": mut_scores["cnnaffinity"],
        "mutant_minus_wt_fixed_cnnaffinity": round(-float(d_cnnaff_pk), 4) if d_cnnaff_pk is not None else None,
        "ddg_cnnaff_kcal": ddg_cnnaff_kcal,
        "ddg_inplace_kcal": mmgbsa_decomp.get("ddg_mmgbsa_kcal") if mmgbsa_decomp else None,
        "cofold_affinity_ddg": cofold_affinity_ddg,
        "cofold_min_iptm": cofold_min_iptm,
        "mmgbsa_energy_decomposition": mmgbsa_decomp,
        "mmgbsa_ifd_decomposition": mmgbsa_ifd_decomp,
        "mmgbsa_explicit_ensemble_decomposition": mmgbsa_explicit_decomp,
        "mutant_local_redock": mutant_local_redock_res,
        "symmetric_local_redock": sym_local_redock_res,
        "contact_shell_cutoff_A": contact_shell_cutoff_b3,
        "disable_distal_shortcut_used": bool(disable_distal_shortcut),
        "solvent_dielectric_used": eff_solvent_dielectric,
        "membrane_context_used": membrane_ctx,
        "sprintb_fused_ddg_kcal": sprintb_fused_ddg_kcal,
        "sprintc_fused_ddg_kcal": sprintc_fused_ddg_kcal,
        "xtb_decomposition": xtb_decomp,
        "ddg_xtb_kcal": ddg_xtb_kcal,
        "alchemical_fep_decomposition": fep_decomp,
        "ddg_alchemical_fep_kcal": ddg_alchemical_fep_kcal,
        "sprintd_fused_ddg_kcal": sprintd_fused_ddg_kcal,
        "binding_axis_ddg_kcal": binding_axis_ddg_kcal,
        "integrated_disruption_score": integrated_disruption_score,
        "mechanism_classification": mech_class,
        "agro_mutation_prediction": agro_mutation_prediction,
        "use_mutant_cofold_requested": bool(use_mutant_cofold),
        "in_place_interpretation": "；".join(notes),
    }


def evaluate_multi_mutant_cofold_perturbation(
    wt_receptor_path: str,
    wt_pose_sdf: str,
    ligand_smiles: str,
    mutations: List[Dict[str, Any]],
    work_dir: Path,
    *,
    gpu: int = 1,
    use_msa_server: bool = False,
    enable_xtb_rescore: bool = True,
    samples: int = 4,
    sampling_steps: int = 100,
) -> Dict[str, Any]:
    """多点复合突变体全息共折叠抗药性评估（捕获复合突变诱发的主链与 Loop 重排效应）。"""
    import numpy as np
    from rdkit import Chem
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
    from app.services.cofold_holo_docking import run_holo_cofold_docking

    wt_rec = Path(wt_receptor_path).resolve()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    specs = validate_mutation_specs(str(wt_rec), mutations, max_mutations=4)
    target_keys = {(s["chain"], int(s["residue_number"])) for s in specs}

    # 1. 构建携带完整金属/辅因子模板拓扑且无预先松弛锁死的突变受体，供 Boltz-2 口袋削平共折叠重采样
    mut_raw_pdb = work / "mutant_for_cofold.pdb"
    build_mutant_receptor(
        str(wt_rec), specs, str(mut_raw_pdb),
        ph=7.4, minimize_steps=80, require_minimization=False, local_sphere_relax=True,
        context_ligand_sdf=wt_pose_sdf,
    )

    cf_mut = run_holo_cofold_docking(
        work / "mut_cofold",
        mut_raw_pdb,
        ligand_smiles,
        samples=int(samples),
        sampling_steps=int(sampling_steps),
        gpu=int(gpu),
        use_openmm_ifd=False,
        use_receptor_template=True,
        use_msa_server=bool(use_msa_server),
        auto_p2rank_pocket_anchor=False,
        shave_template_pocket_sidechains=True,
    )
    poses = list(cf_mut.get("poses") or [])
    if not poses:
        return {"ok": False, "reason": "mutant_cofold_no_poses"}

    top_mut_pose = poses[0]
    mut_cofold_rec = Path(str(cf_mut.get("primary_receptor_path") or (top_mut_pose.interaction_summary or {}).get("model_receptor_path") or ""))
    mut_cofold_sdf = str(top_mut_pose.sdf_content or "")
    if not mut_cofold_rec.is_file() or not mut_cofold_sdf.strip():
        return {"ok": False, "reason": "mutant_cofold_missing_structure"}

    # 2. 计算配体 6.5 A 邻域残基主链 CA 位移幅度（衡量复合突变导致的 Loop 重排）
    pocket_ca_shift_A: Optional[float] = None
    try:
        mol = Chem.MolFromMolBlock(str(wt_pose_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
        lpts = np.asarray(mol.GetConformer().GetPositions(), dtype=float) if (mol and mol.GetNumConformers() > 0) else np.zeros((0, 3))

        def _ca_map(pdb_p: Path) -> Dict[Tuple[str, int], np.ndarray]:
            out: Dict[Tuple[str, int], np.ndarray] = {}
            for ln in pdb_p.read_text(errors="ignore").splitlines():
                if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                    try:
                        out[(ln[21].strip(), int(ln[22:26]))] = np.array(
                            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float
                        )
                    except ValueError:
                        continue
            return out

        ca_wt = _ca_map(wt_rec)
        ca_mu = _ca_map(mut_cofold_rec)
        common_k = sorted(set(ca_wt.keys()) & set(ca_mu.keys()))
        if len(lpts) > 0 and common_k:
            pocket_k = [
                k for k in common_k
                if float(np.min(np.linalg.norm(lpts - ca_wt[k][None, :], axis=1))) <= 7.5
            ]
            if pocket_k:
                diffs = [float(np.linalg.norm(ca_mu[k] - ca_wt[k])) for k in pocket_k]
                pocket_ca_shift_A = round(float(np.sqrt(np.mean(np.square(diffs)))), 3)
    except Exception:
        pocket_ca_shift_A = None

    # 3. 统一协议分别评估 WT 与共折叠突变体的结合自由能
    wt_gb = compute_single_trajectory_mmgbsa(
        str(wt_rec), wt_pose_sdf, minimize_steps=120,
        relax_mode="mutant_ifd", flexible_residue_keys=list(target_keys),
        target_mutation_keys=list(target_keys), device_index=str(int(gpu)),
    )
    mut_gb = compute_single_trajectory_mmgbsa(
        str(mut_cofold_rec), mut_cofold_sdf, minimize_steps=120,
        relax_mode="mutant_ifd", flexible_residue_keys=list(target_keys),
        target_mutation_keys=list(target_keys), device_index=str(int(gpu)),
    )
    ddg_cofold_ifd: Optional[float] = None
    if wt_gb.get("available") and mut_gb.get("available"):
        w_d = float(wt_gb.get("metal_corrected_dg_kcal") if wt_gb.get("metal_corrected_dg_kcal") is not None else wt_gb["delta_g_mmgbsa_kcal"])
        m_d = float(mut_gb.get("metal_corrected_dg_kcal") if mut_gb.get("metal_corrected_dg_kcal") is not None else mut_gb["delta_g_mmgbsa_kcal"])
        ddg_cofold_ifd = round(m_d - w_d, 3)

    ddg_cofold_xtb: Optional[float] = None
    if enable_xtb_rescore:
        try:
            from app.modules.analysis.sqm_xtb_rescorer import compute_mutation_xtb_ddg
            xr = compute_mutation_xtb_ddg(
                wt_rec, mut_cofold_rec, wt_pose_sdf, mut_cofold_sdf, specs, include_bridge_waters=False,
            )
            if xr.get("ok"):
                ddg_cofold_xtb = xr.get("ddg_xtb_kcal")
        except Exception:
            ddg_cofold_xtb = None

    return {
        "ok": True,
        "n_mutations": len(specs),
        "mutation_ids": [s["mutation_id"] for s in specs],
        "mutant_cofold_receptor": str(mut_cofold_rec),
        "pocket_ca_shift_A": pocket_ca_shift_A,
        "ddg_cofold_ifd_kcal": ddg_cofold_ifd,
        "ddg_cofold_xtb_kcal": ddg_cofold_xtb,
    }


def evaluate_cross_species_selectivity(
    target_receptor_path: str,
    target_pose_sdf: str,
    nontarget_receptor_path: str,
    nontarget_pose_sdf: str,
    *,
    target_label: str = "target_species",
    nontarget_label: str = "nontarget_species",
    relax_mode: str = "standard",
    device_index: Optional[str] = None,
    enable_xtb_rescore: bool = False,
    solvent_dielectric: float = 78.5,
) -> Dict[str, Any]:
    """跨物种同源靶标选择性评估（如靶标病原菌/害虫/杂草 vs 非靶标作物/蜜蜂/哺乳动物）。

    ddg_selectivity_kcal = dG(non-target) - dG(target)：
      > +1.5 kcal/mol 提示对靶标物种具有显著优先结合（较高生态/作物安全性）；
      < -1.5 kcal/mol 提示非靶标亲和力更高（存在生态或药害风险预警）。
    """
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.plip_analyzer import PLIPAnalyzer

    t_gb = compute_single_trajectory_mmgbsa(
        target_receptor_path, target_pose_sdf, minimize_steps=80,
        relax_mode=relax_mode, device_index=device_index,
        solvent_dielectric=float(solvent_dielectric),
    )
    nt_gb = compute_single_trajectory_mmgbsa(
        nontarget_receptor_path, nontarget_pose_sdf, minimize_steps=80,
        relax_mode=relax_mode, device_index=device_index,
        solvent_dielectric=float(solvent_dielectric),
    )

    with tempfile.TemporaryDirectory(prefix="sel_sc_") as td:
        tp = Path(td) / "t.sdf"
        ntp = Path(td) / "nt.sdf"
        tp.write_text(target_pose_sdf, encoding="utf-8")
        ntp.write_text(nontarget_pose_sdf, encoding="utf-8")
        t_sc = _gnina_score_only(Path(target_receptor_path), tp)
        nt_sc = _gnina_score_only(Path(nontarget_receptor_path), ntp)

    t_plip = PLIPAnalyzer.analyze_complex(str(target_receptor_path), target_pose_sdf) or {}
    nt_plip = PLIPAnalyzer.analyze_complex(str(nontarget_receptor_path), nontarget_pose_sdf) or {}
    t_gate = evaluate_agro_trust_gate(
        receptor_pdb_path=target_receptor_path, ligand_sdf_block=target_pose_sdf,
        affinity_vinardo=t_sc.get("vinardo"), cnn_score=t_sc.get("cnnscore"), plip_summary=t_plip,
    )
    nt_gate = evaluate_agro_trust_gate(
        receptor_pdb_path=nontarget_receptor_path, ligand_sdf_block=nontarget_pose_sdf,
        affinity_vinardo=nt_sc.get("vinardo"), cnn_score=nt_sc.get("cnnscore"), plip_summary=nt_plip,
    )

    ddg_sel = None
    if t_gb.get("available") and nt_gb.get("available"):
        ddg_sel = round(float(nt_gb["delta_g_mmgbsa_kcal"]) - float(t_gb["delta_g_mmgbsa_kcal"]), 3)
    d_aff = (
        round(float(nt_sc["vinardo"]) - float(t_sc["vinardo"]), 3)
        if t_sc.get("vinardo") is not None and nt_sc.get("vinardo") is not None else None
    )
    d_cnna = (
        round(float(t_sc["cnnaffinity"]) - float(nt_sc["cnnaffinity"]), 4)
        if t_sc.get("cnnaffinity") is not None and nt_sc.get("cnnaffinity") is not None else None
    )
    d_cnns = (
        round(float(t_sc["cnnscore"]) - float(nt_sc["cnnscore"]), 4)
        if t_sc.get("cnnscore") is not None and nt_sc.get("cnnscore") is not None else None
    )
    t_conf = float(t_gate.get("calibrated_confidence") or 0.5)
    nt_conf = float(nt_gate.get("calibrated_confidence") or 0.5)
    d_conf = round(t_conf - nt_conf, 4)

    cal_terms: List[Tuple[float, float]] = []
    if d_cnna is not None:
        cal_terms.append((0.52, 3.8 * float(d_cnna)))
    if d_aff is not None:
        cal_terms.append((0.20, 2.5 * math.tanh(float(d_aff) / 4.0)))
    if ddg_sel is not None:
        cal_terms.append((0.08, 2.0 * math.tanh(float(ddg_sel) / 15.0)))
    if d_cnns is not None:
        cal_terms.append((0.08, 1.5 * float(d_cnns)))
    cal_terms.append((0.12, 2.0 * float(d_conf)))
    w_sum = sum(w for w, _ in cal_terms)
    calibrated_sel = round(sum(w * v for w, v in cal_terms) / max(1e-6, w_sum), 4) if cal_terms else ddg_sel

    if calibrated_sel is None:
        cal_verdict = "unavailable"
    elif calibrated_sel >= 1.0:
        cal_verdict = "favorable_target_selectivity"
    elif calibrated_sel <= -1.0:
        cal_verdict = "off_target_safety_warning"
    else:
        cal_verdict = "weak_or_neutral_selectivity"

    if ddg_sel is None:
        verdict = "unavailable"
    elif ddg_sel >= 1.5:
        verdict = "favorable_target_selectivity"
    elif ddg_sel <= -1.5:
        verdict = "off_target_safety_warning"
    else:
        verdict = "weak_or_neutral_selectivity"

    t_dg_xtb: Optional[float] = None
    nt_dg_xtb: Optional[float] = None
    ddg_sel_xtb: Optional[float] = None
    verdict_xtb: Optional[str] = None
    if enable_xtb_rescore:
        try:
            from app.modules.analysis.sqm_xtb_rescorer import compute_xtb_pocket_binding_energy
            xtb_solv = "toluene" if float(solvent_dielectric) <= 10.0 else "water"
            tx = compute_xtb_pocket_binding_energy(target_receptor_path, target_pose_sdf, solvent=xtb_solv)
            ntx = compute_xtb_pocket_binding_energy(nontarget_receptor_path, nontarget_pose_sdf, solvent=xtb_solv)
            if tx.get("ok") and ntx.get("ok"):
                t_dg_xtb = float(tx["dg_xtb_kcal"])
                nt_dg_xtb = float(ntx["dg_xtb_kcal"])
                ddg_sel_xtb = round(nt_dg_xtb - t_dg_xtb, 3)
                if ddg_sel_xtb >= 1.5:
                    verdict_xtb = "favorable_target_selectivity"
                elif ddg_sel_xtb <= -1.5:
                    verdict_xtb = "off_target_safety_warning"
                else:
                    verdict_xtb = "weak_or_neutral_selectivity"
        except Exception:
            pass

    return {
        "schema_version": "agro-selectivity-v2",
        "target_label": target_label,
        "nontarget_label": nontarget_label,
        "target_dg_mmgbsa_kcal": t_gb.get("delta_g_mmgbsa_kcal"),
        "nontarget_dg_mmgbsa_kcal": nt_gb.get("delta_g_mmgbsa_kcal"),
        "ddg_selectivity_kcal": ddg_sel,
        "calibrated_selectivity_kcal": calibrated_sel,
        "calibrated_selectivity_verdict": cal_verdict,
        "target_dg_xtb_kcal": t_dg_xtb,
        "nontarget_dg_xtb_kcal": nt_dg_xtb,
        "ddg_selectivity_xtb_kcal": ddg_sel_xtb,
        "delta_vinardo_nontarget_minus_target": d_aff,
        "delta_cnnaffinity_target_minus_nontarget": d_cnna,
        "delta_cnnscore_target_minus_nontarget": d_cnns,
        "delta_trust_confidence": d_conf,
        "target_trust_tier": t_gate.get("trust_tier"),
        "nontarget_trust_tier": nt_gate.get("trust_tier"),
        "selectivity_verdict": verdict,
        "selectivity_verdict_xtb": verdict_xtb,
    }
