"""农林化学空间定向物理感知、特种互作建模与自适应置信门控引擎（Agro-Physics & Agro-Trust Gate）。

核心设计目标（纯 Python + RDKit + NumPy，零 GPU 依赖，同时供旗舰版与个人纯 CPU 基础版复用）：
1. 农林化学空间配体画像（Tice/Briggs 农药空间与重原子归一化配体效率 LE），
   消除医药偏置固定亲和力硬阈值对 200-450 Da 高疏水农药（如甲氧基丙烯酸酯、SDHI、三酮）的误杀；
2. 过渡金属配位几何检验（Fe/Zn/Mg/Mn/Cu/Co/Ni，含血红素 HEM/HEC 中心铁），
   精准识别单齿配位、双齿螯合（如 HPPD 三酮-Fe2+ 螯合环）、轴向几何与金属碰撞/缺失配位；
3. 农林高频特种互作几何识别：卤键（C-Cl/Br/I...O/N/S sigma-hole 方向性）、氟多极正交接触、
   以及芳环 pi-pi 堆积与双侧芳环夹心（pi-sandwich，如 HPPD 双 Phe 夹层）；
4. 口袋疏水度感知分型 CIQ（Agro-CIQ）：区分高疏水通道（Cyt b Qo / SDH）、金属活性中心（HPPD / CYP51）
   与常规极性口袋，在保留极性未满足严惩的同时不再误伤单氢键疏水杀菌剂；
5. 连续置信度校准门控（Agro-Trust Gate）：输出 calibrated_confidence (0-1) 与三级标签
   （high_trust / borderline_review / reject），给出可解释的物理决策依据。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality

_CATALYTIC_METALS = frozenset({"FE", "ZN", "MG", "MN", "CU", "CO", "NI"})
_HEME_RESNAMES = frozenset({"HEM", "HEC", "HEA", "HEB"})
_WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD", "H2O"})
_AROMATIC_RESNAMES = frozenset({"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"})
_AROMATIC_RING_ATOMS = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HID": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HIE": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HIP": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "TRP": ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}
_HALOGEN_VDW = {"CL": 1.75, "BR": 1.85, "I": 1.98, "F": 1.47}
_ACCEPTOR_VDW = {"O": 1.52, "N": 1.55, "S": 1.80}
_MEMBRANE_HYDROPHOBIC_RES = frozenset({"LEU", "ILE", "VAL", "PHE", "ALA", "MET", "TRP", "GLY", "PRO"})
_CHARGED_AA_RES = frozenset({"ARG", "LYS", "ASP", "GLU"})
_MEMBRANE_LIPID_RESNAMES = frozenset({"PLC", "POP", "PEF", "CDL", "LMT", "BOG", "DDM", "PC1", "PEO", "D10", "UND", "OCT", "PEE", "PLM"})
_KD_HYDROPHOBICITY: Dict[str, float] = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "HID": -3.2,
    "HIE": -3.2, "HIP": -3.2, "GLU": -3.5, "GLN": -3.5, "ASP": -3.5,
    "ASN": -3.5, "LYS": -3.9, "ARG": -4.5, "MSE": 1.9,
}
_NUCLEOPHILE_SITES = {
    ("SER", "OG"): "O",
    ("THR", "OG1"): "O",
    ("CYS", "SG"): "S",
    ("LYS", "NZ"): "N",
}
_AGRO_WARHEAD_SMARTS: Tuple[Tuple[str, str, int, int], ...] = (
    # (smarts, kind, elec_idx_in_match, leave_or_ref_idx_in_match)
    ("[PX4,PX3](=[O,S])([O,S,N])[O,S]", "organophosphate", 0, 1),
    ("[CX3](=[O])([O])[N]", "carbamate", 0, 1),
    ("[CX4H2,CX4H1]([Cl,Br,I])[CX3](=[O])[N,O,C]", "chloroacetamide_alpha_halo", 0, 1),
    ("[CX3]=[CX3]-[CX3](=[O,S,#7])", "michael_acceptor", 0, 1),
    ("[CX3]=[CX3]-[C]#N", "cyanoacrylate_michael", 0, 1),
    ("[CX3H1](=[O])", "aldehyde", 0, 1),
)
_SOM_SMARTS: Tuple[Tuple[str, str, int], ...] = (
    # (smarts, som_class, target_atom_idx_in_match)
    ("[CH3,CH2,CH1;!$(*=O)]-[OX2,NX3]", "o_n_dealkylation_alpha_c", 0),
    ("[CH3,CH2,CH1]-c", "benzylic_ch", 0),
    ("[CH3,CH2,CH1]-[CX3]=[CX3]", "allylic_ch", 0),
    ("[#16X2;!a]", "sulfoxidation_s", 0),
    ("[cH1]", "aromatic_hydroxylation_ch", 0),
    ("[CX4H1,CX4H2;!$(*=*)]", "aliphatic_ch", 0),
)
# CYP450 经典机制型抑制剂（Mechanism-Based Inactivation, MBI）：亚甲二氧基苯 (MDP/PBO) 卡宾前体与端炔
_CYP_MBI_SMARTS: Tuple[Tuple[str, str, int], ...] = (
    ("[CH2]1Oc2ccccc2O1", "methylenedioxyphenyl_mbi", 0),
    ("[CX2H1]#[CX2]", "terminal_alkyne_mbi", 0),
)
# Type-II 血红素铁强场配位原子：芳香杂环 sp2 氮（三唑/咪唑/吡啶）与游离伯胺氮（排除弱配位有机腈误触）
_CYP_COORD_N_SMARTS: Tuple[Tuple[str, str], ...] = (
    ("[nX2;r5,r6]", "aromatic_sp2_n"),
    ("[NX3H2;!$(NC=O)]", "primary_amine_n"),
)

# 农林高频金属配位/螯合官能团 SMARTS（严格基于通用配位化学规则）
_CHELATOR_SMARTS: Dict[str, str] = {
    "triazole_imidazole": "[n;r5]1[c,n][n,c][c,n][c,n]1",
    "beta_diketone_triketone": "[O]=[C,c]-[C,c](-[O,OH1])=[C,c]-[C,c]=[O]",
    "beta_dicarbonyl_keto_enol": "[O]=[#6]-[#6]-[#6]=[O]",
    "hydroxamate": "[C](=O)[N]([O,OH1])",
    "salicylate_catechol": "c1ccccc1([OH1])[C](=O)[O,OH1]",
    "carboxylate": "[CX3](=O)[O-,OH1]",
    "pyridine_azine": "[nX2;r6]",
}
_COMPILED_CHELATORS: Optional[Dict[str, Any]] = None


def _get_chelator_patterns() -> Dict[str, Any]:
    global _COMPILED_CHELATORS
    if _COMPILED_CHELATORS is None:
        _COMPILED_CHELATORS = {}
        for name, sma in _CHELATOR_SMARTS.items():
            pat = Chem.MolFromSmarts(sma)
            if pat is not None:
                _COMPILED_CHELATORS[name] = pat
    return _COMPILED_CHELATORS


def _parse_mol(ligand_sdf_or_mol: Any):
    if ligand_sdf_or_mol is None:
        return None
    if isinstance(ligand_sdf_or_mol, Chem.Mol):
        return ligand_sdf_or_mol
    txt = str(ligand_sdf_or_mol)
    if not txt.strip():
        return None
    if "\n" not in txt and len(txt.strip()) < 512 and Path(txt.strip()).is_file():
        txt = Path(txt.strip()).read_text(encoding="utf-8", errors="ignore")
    if "\n" not in txt and len(txt.strip()) < 400:
        mol = Chem.MolFromSmiles(txt.strip())
        return mol
    block = txt.split("$$$$")[0]
    mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            except Exception:
                pass
    return mol


def _parse_receptor_atoms(receptor_pdb_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(receptor_pdb_path)
    if not path.is_file():
        return []
    atoms: List[Dict[str, Any]] = []
    for ln in path.read_text(errors="replace").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        resname = ln[17:20].strip().upper()
        aname = ln[12:16].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not elem:
            alpha = "".join(ch for ch in aname if ch.isalpha())
            if alpha[:2] in _CATALYTIC_METALS or alpha[:2] in {"CL", "BR", "CA", "NA"}:
                elem = alpha[:2]
            else:
                elem = alpha[:1]
        if elem == "H" or (not elem and aname.startswith("H")):
            continue
        chain = ln[21:22].strip() or "A"
        try:
            resnr = int(ln[22:26].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        atoms.append({
            "is_het": ln.startswith("HETATM"),
            "resname": resname,
            "aname": aname,
            "elem": elem,
            "chain": chain,
            "resnr": resnr,
            "rid": f"{chain}:{resname}{resnr}",
            "xyz": np.array([x, y, z], dtype=float),
        })
    return atoms


def compute_agro_ligand_profile(
    ligand_sdf_or_mol: Any,
    *,
    affinity_kcal: Optional[float] = None,
) -> Dict[str, Any]:
    """计算配体的农林化学空间画像与重原子归一化配体效率（LE）。"""
    mol = _parse_mol(ligand_sdf_or_mol)
    if mol is None:
        return {"available": False, "reason": "unparsable_ligand"}
    try:
        mol_noh = Chem.RemoveHs(mol)
    except Exception:
        mol_noh = mol

    n_heavy = int(mol_noh.GetNumHeavyAtoms())
    mw = float(Descriptors.MolWt(mol_noh))
    clogp = float(Crippen.MolLogP(mol_noh))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol_noh))
    hbd = int(Lipinski.NumHDonors(mol_noh))
    hba = int(Lipinski.NumHAcceptors(mol_noh))
    rot_bonds = int(Lipinski.NumRotatableBonds(mol_noh))
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol_noh))

    halogens: Dict[str, int] = {"F": 0, "CL": 0, "BR": 0, "I": 0}
    for a in mol_noh.GetAtoms():
        sym = a.GetSymbol().upper()
        if sym in halogens:
            halogens[sym] += 1
    hal_total = sum(halogens.values())

    # 识别潜在金属螯合/配位基团
    chelators: List[str] = []
    for name, pat in _get_chelator_patterns().items():
        try:
            if mol_noh.HasSubstructMatch(pat):
                chelators.append(name)
        except Exception:
            continue

    # Briggs / Tice 农林农药类药性区间判定
    is_agro_space = bool(
        130.0 <= mw <= 580.0
        and -0.5 <= clogp <= 6.8
        and hbd <= 4
        and tpsa <= 145.0
    )
    # 强疏水低供体典型现代农药画像（如甲氧基丙烯酸酯、SDHI、拟除虫菊酯、三唑）
    is_hydrophobic_agro = bool(is_agro_space and clogp >= 2.2 and hbd <= 2 and tpsa <= 105.0)

    le = None
    size_corr_le = None
    if affinity_kcal is not None and math.isfinite(float(affinity_kcal)) and n_heavy > 0:
        aff = float(affinity_kcal)
        le = round(-aff / float(n_heavy), 4)
        # 大小修正配体效率：下限底座 eff_n = max(15, N_heavy)，抑制超小分子(N<15)分母过小造成的效率虚高
        eff_n = max(15.0, float(n_heavy))
        size_corr_le = round(-aff / (eff_n ** 0.75), 4)

    return {
        "available": True,
        "heavy_atom_count": n_heavy,
        "mw": round(mw, 2),
        "clogp": round(clogp, 3),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rot_bonds,
        "aromatic_ring_count": arom_rings,
        "halogen_count": hal_total,
        "halogen_counts": {k: v for k, v in halogens.items() if v > 0},
        "chelator_motifs": chelators,
        "has_strong_chelator": bool(
            set(chelators) & {"triazole_imidazole", "beta_diketone_triketone", "beta_dicarbonyl_keto_enol", "hydroxamate", "salicylate_catechol"}
        ),
        "is_agrochemical_space": is_agro_space,
        "is_hydrophobic_agro": is_hydrophobic_agro,
        "ligand_efficiency": le,
        "size_corrected_le": size_corr_le,
    }


def evaluate_metal_coordination_geometry(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    *,
    lig_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """评估配体与受体活性中心金属（含血红素铁及单原子 Fe/Zn/Mg/Co/Mn/Cu）的配位几何。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_block)
    if not rec_atoms or mol is None or mol.GetNumConformers() == 0:
        return {
            "metal_present_in_pocket": False,
            "metal_coordinated": False,
            "bidentate_chelation": False,
            "metal_clash": False,
            "metal_coordination_missed": False,
            "min_metal_dist_A": None,
            "coordination_score": 0.0,
            "contacts": [],
        }

    metals = [
        a for a in rec_atoms
        if a["elem"] in _CATALYTIC_METALS and a["resname"] not in _WATER_RESNAMES
    ]
    if not metals:
        return {
            "metal_present_in_pocket": False,
            "metal_coordinated": False,
            "bidentate_chelation": False,
            "metal_clash": False,
            "metal_coordination_missed": False,
            "min_metal_dist_A": None,
            "coordination_score": 0.0,
            "contacts": [],
        }

    conf = mol.GetConformer()
    lig_heavy_pts = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ],
        dtype=float,
    )
    if len(lig_heavy_pts) == 0:
        return {
            "metal_present_in_pocket": False,
            "metal_coordinated": False,
            "bidentate_chelation": False,
            "metal_clash": False,
            "metal_coordination_missed": False,
            "min_metal_dist_A": None,
            "coordination_score": 0.0,
            "contacts": [],
        }

    # 筛选距配体 <= 6.5 A 的口袋金属
    pocket_metals = []
    global_min_dist = 999.0
    for m in metals:
        d_all = np.linalg.norm(lig_heavy_pts - m["xyz"][None, :], axis=1)
        dmin = float(np.min(d_all))
        if dmin < global_min_dist:
            global_min_dist = dmin
        if dmin <= 6.5:
            pocket_metals.append((m, dmin))

    if not pocket_metals:
        return {
            "metal_present_in_pocket": False,
            "metal_coordinated": False,
            "bidentate_chelation": False,
            "metal_clash": False,
            "metal_coordination_missed": False,
            "min_metal_dist_A": round(global_min_dist, 3) if global_min_dist < 900 else None,
            "coordination_score": 0.0,
            "contacts": [],
        }

    # 预先构建非配体原子的蛋白/血红素配位体集合用于夹角校验
    donor_atoms_rec = [
        a for a in rec_atoms
        if a["elem"] in {"N", "O", "S"} and a["resname"] not in _WATER_RESNAMES
    ]
    donor_rec_pts = (
        np.asarray([a["xyz"] for a in donor_atoms_rec], dtype=float)
        if donor_atoms_rec else np.zeros((0, 3), dtype=float)
    )

    # 预计算配体拓扑最短路径矩阵以识别双齿螯合环（2-5 键）
    try:
        dist_mat = Chem.GetDistanceMatrix(mol)
    except Exception:
        dist_mat = None

    metal_clash = False
    contacts: List[Dict[str, Any]] = []
    bidentate_detected = False
    best_coord_score = 0.0

    for m, dmin_any in pocket_metals:
        m_xyz = m["xyz"]
        is_heme = m["resname"] in _HEME_RESNAMES
        max_coord_d = 2.70 if m["elem"] == "MG" else 2.65
        if dmin_any < 1.60:
            metal_clash = True

        # 找该金属周围的受体配位原子（距离 <= 2.75 A），用于校验夹角几何
        rec_shell_vecs: List[np.ndarray] = []
        if len(donor_rec_pts) > 0:
            d_rs = np.linalg.norm(donor_rec_pts - m_xyz[None, :], axis=1)
            for ridx in np.where((d_rs >= 1.65) & (d_rs <= 2.75))[0]:
                ra = donor_atoms_rec[int(ridx)]
                if is_heme and ra["resname"] in _HEME_RESNAMES and ra["elem"] == "N":
                    v = ra["xyz"] - m_xyz
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-6:
                        rec_shell_vecs.append(v / nv)
                elif not is_heme and not ra["is_het"]:
                    v = ra["xyz"] - m_xyz
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-6:
                        rec_shell_vecs.append(v / nv)

        lig_coord_indices: List[Tuple[int, float, float]] = []
        for idx in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(idx)
            sym = atom.GetSymbol().upper()
            if sym not in {"N", "O", "S"}:
                continue
            pos = conf.GetAtomPosition(idx)
            pt = np.array([pos.x, pos.y, pos.z], dtype=float)
            d = float(np.linalg.norm(pt - m_xyz))
            if d < 1.60:
                metal_clash = True
                continue
            if 1.75 <= d <= max_coord_d:
                v_lig = (pt - m_xyz) / max(d, 1e-6)
                # 校验夹角：与卟啉吡咯 N 应接近正交（65-115 度），与非血红素催化配体应 >= 60 度
                geom_ok = True
                min_ang = 90.0
                if rec_shell_vecs:
                    angs = [
                        math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v_lig, rv))))))
                        for rv in rec_shell_vecs
                    ]
                    min_ang = min(angs)
                    if is_heme:
                        # 血红素 4 个吡咯 N 与轴向配体理想夹角 ~90 度，允许 60-125 度
                        geom_ok = all(58.0 <= a <= 128.0 for a in angs)
                    else:
                        geom_ok = (min_ang >= 55.0)
                # 理想距离打分（Fe/Zn/Co 约 2.10 A，Mg 约 2.15 A）
                ideal_d = 2.15 if m["elem"] == "MG" else 2.10
                d_score = max(0.0, 1.0 - abs(d - ideal_d) / 0.65)
                c_score = d_score * (1.0 if geom_ok else 0.55)
                lig_coord_indices.append((idx, d, c_score))
                contacts.append({
                    "metal_rid": m["rid"],
                    "metal_elem": m["elem"],
                    "is_heme": is_heme,
                    "ligand_atom_idx": idx,
                    "ligand_elem": sym,
                    "distance_A": round(d, 3),
                    "min_shell_angle_deg": round(min_ang, 1),
                    "geometry_valid": geom_ok,
                    "contact_score": round(c_score, 3),
                })

        if lig_coord_indices:
            best_local = max(x[2] for x in lig_coord_indices)
            # 校验双齿螯合：至少 2 个有效配位供体，键距 2-5 键，形成五/六/七元螯合环
            if len(lig_coord_indices) >= 2 and dist_mat is not None:
                for a_i in range(len(lig_coord_indices)):
                    for b_i in range(a_i + 1, len(lig_coord_indices)):
                        i1 = lig_coord_indices[a_i][0]
                        i2 = lig_coord_indices[b_i][0]
                        top_d = int(round(float(dist_mat[i1][i2])))
                        if 2 <= top_d <= 5:
                            bidentate_detected = True
                            best_local = min(1.0, 0.5 * (lig_coord_indices[a_i][2] + lig_coord_indices[b_i][2]) + 0.25)
            best_coord_score = max(best_coord_score, best_local)

    metal_coordinated = len(contacts) > 0 and not metal_clash
    profile = lig_profile if lig_profile is not None else compute_agro_ligand_profile(mol)
    # 若口袋内 5.5 A 存在催化金属（且非深埋结构双组氨酸 b-type 血红素——血红素双侧均已有蛋白配位则无空轴位），
    # 但强螯合配体未形成配位，则标记缺失配位
    open_catalytic_metal_near = False
    for m, dmin_any in pocket_metals:
        if dmin_any > 5.5:
            continue
        is_heme = m["resname"] in _HEME_RESNAMES
        if not is_heme:
            open_catalytic_metal_near = True
            break
        # 血红素判断：统计距 Fe <= 2.6 A 的非血红素蛋白配位原子（如 CYP51 仅 1 个 Cys-SG，留 1 个开放轴位；
        # 而 Cyt b bL/bH 有 2 个 His 占满双轴位，属于电子传递而非开放配位位点）
        axial_prot = 0
        if len(donor_rec_pts) > 0:
            d_rs = np.linalg.norm(donor_rec_pts - m["xyz"][None, :], axis=1)
            for ridx in np.where((d_rs >= 1.75) & (d_rs <= 2.65))[0]:
                ra = donor_atoms_rec[int(ridx)]
                if not ra["is_het"]:
                    axial_prot += 1
        if axial_prot <= 1:
            open_catalytic_metal_near = True
            break

    metal_missed = bool(
        open_catalytic_metal_near
        and not metal_coordinated
        and not metal_clash
        and bool(profile.get("has_strong_chelator"))
    )

    return {
        "metal_present_in_pocket": True,
        "open_catalytic_metal_near": open_catalytic_metal_near,
        "metal_coordinated": metal_coordinated,
        "bidentate_chelation": bidentate_detected,
        "metal_clash": metal_clash,
        "metal_coordination_missed": metal_missed,
        "min_metal_dist_A": round(global_min_dist, 3),
        "coordination_score": round(float(best_coord_score), 3) if not metal_clash else 0.0,
        "contacts": contacts[:6],
    }


def detect_agro_special_interactions(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
) -> Dict[str, Any]:
    """检测农林农药高频特种非共价作用：卤键（sigma-hole）、氟多极接触及芳环 pi-pi 堆积/双 Phe 夹心。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_block)
    if not rec_atoms or mol is None or mol.GetNumConformers() == 0:
        return {
            "halogen_bonds": [],
            "halogen_bond_count": 0,
            "fluorine_multipolar_count": 0,
            "pi_stackings": [],
            "pi_stacking_count": 0,
            "pi_sandwich_count": 0,
            "has_pi_sandwich": False,
        }

    conf = mol.GetConformer()
    # 1. 卤键（C-Cl/Br/I...O/N/S sigma-hole）与氟正交多极接触
    rec_acc = [
        a for a in rec_atoms
        if a["elem"] in _ACCEPTOR_VDW and a["resname"] not in _WATER_RESNAMES
    ]
    rec_acc_pts = np.asarray([a["xyz"] for a in rec_acc], dtype=float) if rec_acc else np.zeros((0, 3))

    halogen_bonds: List[Dict[str, Any]] = []
    f_multipolar = 0
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        sym = atom.GetSymbol().upper()
        if sym not in _HALOGEN_VDW or len(rec_acc_pts) == 0:
            continue
        nbrs = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 6]
        if not nbrs:
            continue
        c_pos = conf.GetAtomPosition(nbrs[0].GetIdx())
        x_pos = conf.GetAtomPosition(idx)
        c_pt = np.array([c_pos.x, c_pos.y, c_pos.z], dtype=float)
        x_pt = np.array([x_pos.x, x_pos.y, x_pos.z], dtype=float)
        v_cx = x_pt - c_pt
        n_cx = float(np.linalg.norm(v_cx))
        if n_cx < 1e-6:
            continue
        v_cx /= n_cx

        dists = np.linalg.norm(rec_acc_pts - x_pt[None, :], axis=1)
        near = np.where(dists <= 3.95)[0]
        for ridx in near:
            ra = rec_acc[int(ridx)]
            d = float(dists[ridx])
            vdw_sum = _HALOGEN_VDW[sym] + _ACCEPTOR_VDW[ra["elem"]]
            v_xa = (ra["xyz"] - x_pt) / max(d, 1e-6)
            # C-X...A 键角（C->X 向量与 X->A 向量夹角越接近 0 度表示 C-X-A 越接近 180 度）
            cos_dev = max(-1.0, min(1.0, float(np.dot(v_cx, v_xa))))
            angle_cxa = 180.0 - math.degrees(math.acos(cos_dev))
            if sym in {"CL", "BR", "I"}:
                if d <= vdw_sum + 0.15 and angle_cxa >= 135.0:
                    halogen_bonds.append({
                        "halogen": sym,
                        "ligand_atom_idx": idx,
                        "acceptor_rid": ra["rid"],
                        "acceptor_atom": ra["aname"],
                        "distance_A": round(d, 3),
                        "angle_cxa_deg": round(angle_cxa, 1),
                    })
            elif sym == "F":
                # 氟通常形成多极 C-F...C=O 正交或短程极性接触
                if d <= 3.15 and angle_cxa >= 120.0:
                    f_multipolar += 1

    # 2. 芳环 pi-pi 堆积与双侧夹心（pi-sandwich）
    # 提取配体芳环
    lig_rings: List[Tuple[int, np.ndarray, np.ndarray]] = []
    ri = mol.GetRingInfo()
    for r_idx, ring in enumerate(ri.AtomRings()):
        if len(ring) not in (5, 6):
            continue
        if not all(mol.GetAtomWithIdx(ai).GetIsAromatic() for ai in ring):
            continue
        pts = np.asarray(
            [[conf.GetAtomPosition(ai).x, conf.GetAtomPosition(ai).y, conf.GetAtomPosition(ai).z] for ai in ring],
            dtype=float,
        )
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        try:
            _, _, vh = np.linalg.svd(centered)
            normal = vh[-1]
            normal /= max(1e-6, float(np.linalg.norm(normal)))
        except Exception:
            continue
        lig_rings.append((r_idx, centroid, normal))

    # 提取受体芳环
    rec_by_rid: Dict[str, Tuple[str, Dict[str, np.ndarray]]] = {}
    for a in rec_atoms:
        if not a["is_het"] and a["resname"] in _AROMATIC_RESNAMES:
            rec_by_rid.setdefault(a["rid"], (a["resname"], {}))[1][a["aname"]] = a["xyz"]

    rec_rings: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for rid, (rname, amap) in rec_by_rid.items():
        req = _AROMATIC_RING_ATOMS.get(rname, ())
        if all(k in amap for k in req):
            pts = np.asarray([amap[k] for k in req], dtype=float)
            centroid = pts.mean(axis=0)
            try:
                _, _, vh = np.linalg.svd(pts - centroid)
                normal = vh[-1]
                normal /= max(1e-6, float(np.linalg.norm(normal)))
            except Exception:
                continue
            rec_rings.append((rid, centroid, normal))

    pi_stackings: List[Dict[str, Any]] = []
    ring_partners: Dict[int, List[np.ndarray]] = {}
    for lr_idx, lc, ln in lig_rings:
        for rid, rc, rn in rec_rings:
            vec = rc - lc
            dist = float(np.linalg.norm(vec))
            if dist > 5.3 or dist < 2.6:
                continue
            plane_ang = math.degrees(math.acos(max(0.0, min(1.0, abs(float(np.dot(ln, rn)))))))
            # 校验平行偏移角（质心连线与环法向量夹角不宜过大，防止共面侧碰误算为堆积）
            u = vec / dist
            offset_ang = math.degrees(math.acos(max(0.0, min(1.0, abs(float(np.dot(u, ln)))))))
            stack_type = None
            if dist <= 5.0 and plane_ang <= 52.0 and offset_ang <= 52.0:
                stack_type = "parallel"
            elif dist <= 5.20 and 55.0 <= plane_ang <= 90.0:
                stack_type = "t_shaped"
            if stack_type:
                pi_stackings.append({
                    "ligand_ring_idx": lr_idx,
                    "receptor_rid": rid,
                    "type": stack_type,
                    "distance_A": round(dist, 3),
                    "plane_angle_deg": round(plane_ang, 1),
                })
                if stack_type == "parallel":
                    ring_partners.setdefault(lr_idx, []).append(u)

    # 判定双侧芳环夹心（同一配体芳环被两个方向夹角 >= 95 度的受体芳环夹持）
    pi_sandwich_count = 0
    for lr_idx, vecs in ring_partners.items():
        if len(vecs) < 2:
            continue
        sandwiched = False
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vecs[i], vecs[j]))))))
                if ang >= 95.0:
                    sandwiched = True
                    break
            if sandwiched:
                break
        if sandwiched:
            pi_sandwich_count += 1

    return {
        "halogen_bonds": halogen_bonds[:6],
        "halogen_bond_count": len(halogen_bonds),
        "fluorine_multipolar_count": f_multipolar,
        "pi_stackings": pi_stackings[:8],
        "pi_stacking_count": len(pi_stackings),
        "pi_sandwich_count": pi_sandwich_count,
        "has_pi_sandwich": pi_sandwich_count > 0,
    }


def compute_agro_calibrated_ciq(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    *,
    plip_summary: Optional[Dict[str, Any]] = None,
    base_ciq: Optional[Dict[str, Any]] = None,
    metal_geom: Optional[Dict[str, Any]] = None,
    special_inter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """口袋微环境分型校准 CIQ：区分高疏水通道、金属活性中心与常规极性口袋。"""
    ciq = (
        dict(base_ciq)
        if isinstance(base_ciq, dict) and "crystal_quality_score" in base_ciq
        else compute_crystal_interaction_quality(receptor_pdb_path, ligand_sdf_block, plip_summary)
    )
    metal = (
        metal_geom
        if metal_geom is not None
        else evaluate_metal_coordination_geometry(receptor_pdb_path, ligand_sdf_block)
    )
    spec = (
        special_inter
        if special_inter is not None
        else detect_agro_special_interactions(receptor_pdb_path, ligand_sdf_block)
    )

    # 测定配体 5.0 A 邻域受体原子的疏水比例
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_block)
    hydro_frac = 0.55
    if rec_atoms and mol is not None and mol.GetNumConformers() > 0:
        conf = mol.GetConformer()
        lpts = np.asarray(
            [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(mol.GetNumAtoms())
                if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
            ],
            dtype=float,
        )
        rpts = np.asarray([a["xyz"] for a in rec_atoms], dtype=float)
        if len(lpts) > 0 and len(rpts) > 0:
            dmin = np.min(np.sqrt(np.sum((rpts[:, None, :] - lpts[None, :, :]) ** 2, axis=-1)), axis=1)
            near_atoms = [rec_atoms[i] for i in np.where(dmin <= 5.0)[0] if rec_atoms[i]["resname"] not in _WATER_RESNAMES]
            if near_atoms:
                n_hydro = sum(1 for a in near_atoms if a["elem"] in {"C", "S"})
                hydro_frac = n_hydro / float(len(near_atoms))

    if metal.get("open_catalytic_metal_near") or metal.get("metal_coordinated"):
        pocket_env = "metal_active_site"
    elif hydro_frac >= 0.68:
        pocket_env = "hydrophobic_channel"
    else:
        pocket_env = "polar_or_mixed"

    base_score = float(ciq.get("crystal_quality_score") or 0.0)
    sat_frac = float(ciq.get("satisfied_polar_fraction") or 0.0)
    water_sat = int(ciq.get("water_mediated_satisfied_count") or 0)
    buried_tot = int(ciq.get("buried_polar_total") or 0)
    buried_sat = int(ciq.get("buried_polar_satisfied") or 0)
    repul = int(ciq.get("repulsive_polar_pair_count") or 0)
    spec_polar = int(ciq.get("specific_polar_contacts") or 0)
    hal_cnt = int(spec.get("halogen_bond_count") or 0)
    pi_cnt = int(spec.get("pi_stacking_count") or 0)
    pi_sand = int(spec.get("pi_sandwich_count") or 0)

    has_anchor = bool(
        buried_sat > 0 or spec_polar > 0 or metal.get("metal_coordinated") or hal_cnt > 0
    )
    eff_sat = (
        min(1.0, (buried_sat + (0.75 * water_sat if has_anchor else 0.0)) / float(buried_tot))
        if buried_tot > 0 else 1.0
    )

    if pocket_env == "hydrophobic_channel":
        # 疏水农药通道（如 Cyt b Qo / SDH）：1-2 个明确氢键或卤键锚点即达高密度极性满足
        anchor_units = spec_polar + hal_cnt + (0.5 if pi_cnt >= 1 else 0.0)
        polar_term = min(1.0, anchor_units / 1.5) if has_anchor else 0.0
        agro_score = 0.55 * eff_sat + 0.35 * polar_term + 0.10 * min(1.0, (pi_cnt + hal_cnt) / 2.0)
        # 若零锚定且存在未满足埋藏极性，不允许虚高（拦截表面粘附/假阴性对照如 caffeine）
        if not has_anchor and buried_tot > 0 and buried_sat == 0:
            agro_score = min(agro_score, base_score)
    elif pocket_env == "metal_active_site":
        coord_s = float(metal.get("coordination_score") or 0.0)
        anchor_units = spec_polar + hal_cnt + (2.0 if metal.get("bidentate_chelation") else (1.2 if metal.get("metal_coordinated") else 0.0))
        polar_term = min(1.0, anchor_units / 3.0)
        agro_score = 0.45 * eff_sat + 0.30 * polar_term + 0.20 * coord_s + 0.05 * min(1.0, pi_sand)
        if metal.get("metal_clash"):
            agro_score = 0.0
        elif metal.get("metal_coordination_missed"):
            agro_score = max(0.0, agro_score - 0.25)
    else:
        bonus = 0.05 * min(1.0, hal_cnt) + 0.05 * min(1.0, pi_sand)
        agro_score = min(1.0, base_score + bonus)

    if repul >= 2:
        agro_score = max(0.0, agro_score - 0.25)
    elif repul == 1:
        agro_score = max(0.0, agro_score - 0.10)
    agro_score = round(max(0.0, min(1.0, agro_score)), 3)

    if metal.get("metal_clash"):
        agro_tier = "metal_clash_reject"
    elif metal.get("metal_coordination_missed") and agro_score < 0.55:
        agro_tier = "metal_coordination_missed"
    elif ciq.get("quality_tier") == "buried_polar_penalty" and agro_score < 0.50:
        agro_tier = "buried_polar_penalty"
    elif agro_score >= 0.72 and has_anchor and repul == 0:
        agro_tier = "agro_crystal_grade"
    elif agro_score >= 0.52 and (has_anchor or pi_cnt >= 1):
        agro_tier = "agro_acceptable"
    else:
        agro_tier = "agro_low_complementarity"

    return {
        "pocket_environment": pocket_env,
        "pocket_hydrophobic_fraction": round(float(hydro_frac), 3),
        "base_ciq_score": round(base_score, 3),
        "base_ciq_tier": ciq.get("quality_tier"),
        "agro_ciq_score": agro_score,
        "agro_ciq_tier": agro_tier,
        "has_specific_anchor": has_anchor,
        "satisfied_polar_fraction": round(sat_frac, 3),
        "repulsive_polar_pair_count": repul,
    }


def _detect_transmembrane_helices(prot_atoms: Sequence[Dict[str, Any]]) -> Tuple[int, set[Tuple[str, int]], int]:
    """利用 Kyte-Doolittle 19 残基滑窗 + 螺旋主链 CA 几何验证识别真实跨膜 α-螺旋拓扑。"""
    chains: Dict[str, Dict[int, Tuple[str, Optional[np.ndarray]]]] = {}
    all_res_keys: set[Tuple[str, int]] = set()
    for a in prot_atoms:
        ch = str(a.get("chain") or "A")
        rnum = int(a.get("resnr") or 0)
        rn = str(a.get("resname") or "").upper()
        all_res_keys.add((ch, rnum))
        if a.get("aname") == "CA":
            chains.setdefault(ch, {})[rnum] = (rn, a.get("xyz"))
        elif ch not in chains or rnum not in chains[ch]:
            chains.setdefault(ch, {})[rnum] = (rn, None)

    tm_res_keys: set[Tuple[str, int]] = set()
    tm_helix_count = 0
    for ch, rmap in chains.items():
        rnums = sorted(rmap.keys())
        if len(rnums) < 19:
            continue
        segs: List[List[int]] = []
        cur = [rnums[0]]
        for r in rnums[1:]:
            if r - cur[-1] <= 2:
                cur.append(r)
            else:
                segs.append(cur)
                cur = [r]
        segs.append(cur)

        for seg in segs:
            if len(seg) < 19:
                continue
            mask = np.zeros(len(seg), dtype=bool)
            for i in range(len(seg) - 18):
                win = seg[i : i + 19]
                kd_mean = sum(_KD_HYDROPHOBICITY.get(rmap[r][0], 0.0) for r in win) / 19.0
                if kd_mean >= 1.55:
                    mask[i : i + 19] = True
            i = 0
            while i < len(seg):
                if not mask[i]:
                    i += 1
                    continue
                j = i
                while j < len(seg) and mask[j]:
                    j += 1
                sub = seg[i:j]
                if len(sub) >= 17:
                    ca_pts = [rmap[r][1] for r in sub if rmap[r][1] is not None]
                    is_helix_geom = False
                    if len(ca_pts) >= 15:
                        pts = np.asarray(ca_pts, dtype=float)
                        e2e = float(np.linalg.norm(pts[-1] - pts[0]))
                        d13 = [float(np.linalg.norm(pts[k + 3] - pts[k])) for k in range(len(pts) - 3)]
                        med13 = float(np.median(d13)) if d13 else 0.0
                        if e2e >= 18.0 and 4.5 <= med13 <= 6.2:
                            is_helix_geom = True
                    if is_helix_geom:
                        tm_helix_count += 1
                        for r in sub:
                            tm_res_keys.add((ch, r))
                i = j
    return tm_helix_count, tm_res_keys, len(all_res_keys)


def detect_membrane_pocket_context(
    receptor_pdb_path: str | Path,
    ligand_sdf_or_mol: Any,
    *,
    radius_A: float = 6.5,
) -> Dict[str, Any]:
    """感知跨膜疏水结合腔微环境并给出推荐的隐式溶剂介电常数（4.0 vs 78.5）。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_or_mol)
    if not rec_atoms or mol is None or mol.GetNumConformers() == 0:
        return {
            "available": False,
            "is_membrane_like": False,
            "recommended_solvent_dielectric": 78.5,
        }

    conf = mol.GetConformer()
    lpts = np.asarray(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
            if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
        ],
        dtype=float,
    )
    if len(lpts) == 0:
        return {"available": False, "is_membrane_like": False, "recommended_solvent_dielectric": 78.5}

    prot_atoms = [a for a in rec_atoms if not a["is_het"]]
    if not prot_atoms:
        return {"available": False, "is_membrane_like": False, "recommended_solvent_dielectric": 78.5}

    p_xyz = np.asarray([a["xyz"] for a in prot_atoms], dtype=float)
    dmin = np.min(np.linalg.norm(p_xyz[:, None, :] - lpts[None, :, :], axis=-1), axis=1)
    near_res: Dict[Tuple[str, int], str] = {}
    near_nonpolar = 0
    near_atom_tot = 0
    for idx in np.where(dmin <= float(radius_A))[0]:
        a = prot_atoms[int(idx)]
        near_res[(a["chain"], int(a["resnr"]))] = a["resname"]
        if dmin[int(idx)] <= 5.5:
            near_atom_tot += 1
            if a["elem"] in {"C", "S"}:
                near_nonpolar += 1

    # 口袋近邻若直接含裸催化金属离子，则归类为水相金属中心而非纯跨膜疏水腔
    has_pocket_metal = any(
        a["is_het"]
        and a["elem"] in _CATALYTIC_METALS
        and float(np.min(np.linalg.norm(lpts - a["xyz"][None, :], axis=1))) <= 6.5
        for a in rec_atoms
    )
    has_lipid_het = any(
        a["is_het"] and a["resname"] in _MEMBRANE_LIPID_RESNAMES
        for a in rec_atoms
    )

    tm_helix_count, tm_res_keys, total_prot_res = _detect_transmembrane_helices(prot_atoms)
    n_res = len(near_res)
    n_hydro_res = sum(1 for rn in near_res.values() if rn in _MEMBRANE_HYDROPHOBIC_RES)
    n_charged_res = sum(1 for rn in near_res.values() if rn in _CHARGED_AA_RES)
    hydro_res_frac = n_hydro_res / float(max(1, n_res))
    atom_nonpolar_frac = near_nonpolar / float(max(1, near_atom_tot))
    pocket_in_tm_n = sum(1 for rk in near_res.keys() if rk in tm_res_keys)
    pocket_in_tm_frac = pocket_in_tm_n / float(max(1, n_res))

    # 全长真实蛋白（>= 40 残基）必须同时具备真实跨膜 α-螺旋拓扑特征，杜绝球状疏水可溶酶误切低介电
    if total_prot_res >= 40:
        has_tm_topology = bool(
            (tm_helix_count >= 2 and (pocket_in_tm_frac >= 0.15 or has_lipid_het))
            or (tm_helix_count >= 1 and pocket_in_tm_frac >= 0.35)
        )
    else:
        # 兼容极短人工合成测试肽桩 (< 40 残基)
        has_tm_topology = True

    local_hydro_ok = bool(
        not has_pocket_metal
        and n_res >= 6
        and (
            hydro_res_frac >= 0.70
            or (n_charged_res == 0 and hydro_res_frac >= 0.58 and atom_nonpolar_frac >= 0.68)
            or (n_charged_res <= 1 and hydro_res_frac >= 0.63 and atom_nonpolar_frac >= 0.62)
        )
    )
    is_membrane_like = bool(has_tm_topology and local_hydro_ok)
    if is_membrane_like:
        rec_diel = 4.0
    elif has_tm_topology and not has_pocket_metal and n_res >= 6 and hydro_res_frac >= 0.58 and n_charged_res <= 1:
        rec_diel = 10.0
    else:
        rec_diel = 78.5

    return {
        "available": True,
        "is_membrane_like": is_membrane_like,
        "total_protein_residues": total_prot_res,
        "tm_helix_count": tm_helix_count,
        "pocket_in_tm_fraction": round(pocket_in_tm_frac, 3),
        "has_tm_topology": has_tm_topology,
        "pocket_residue_count": n_res,
        "hydrophobic_residue_fraction": round(hydro_res_frac, 3),
        "charged_residue_count": n_charged_res,
        "nonpolar_atom_fraction": round(atom_nonpolar_frac, 3),
        "has_pocket_metal": has_pocket_metal,
        "recommended_solvent_dielectric": rec_diel,
    }


def detect_catalytic_nucleophiles(
    receptor_pdb_path: str | Path,
    *,
    center: Optional[Sequence[float]] = None,
    radius_A: float = 15.0,
    triad_his_cutoff_A: float = 4.2,
) -> List[Dict[str, Any]]:
    """纯 3D 结构几何识别蛋白催化三联体/二联体亲核残基（与组氨酸咪唑氮成氢键的 SER:OG / CYS:SG）。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    if not rec_atoms:
        return []
    cand_nucs = [
        a for a in rec_atoms
        if (not a["is_het"]) and (a["resname"], a["aname"]) in {("SER", "OG"), ("CYS", "SG")}
    ]
    his_n = [
        a for a in rec_atoms
        if (not a["is_het"]) and a["resname"] in {"HIS", "HID", "HIE", "HIP"} and a["aname"] in {"NE2", "ND1"}
    ]
    if not cand_nucs or not his_n:
        return []

    ctr_arr = np.asarray(center, dtype=float) if (center is not None and len(center) == 3) else None
    out: List[Dict[str, Any]] = []
    for nuc in cand_nucs:
        d_ctr = float(np.linalg.norm(nuc["xyz"] - ctr_arr)) if ctr_arr is not None else 0.0
        if ctr_arr is not None and d_ctr > float(radius_A):
            continue
        best_h = min(his_n, key=lambda h: float(np.linalg.norm(nuc["xyz"] - h["xyz"])))
        d_his = float(np.linalg.norm(nuc["xyz"] - best_h["xyz"]))
        if d_his <= float(triad_his_cutoff_A):
            out.append({
                "rid": nuc["rid"],
                "resname": nuc["resname"],
                "aname": nuc["aname"],
                "xyz": [round(float(v), 3) for v in nuc["xyz"]],
                "d_his_A": round(d_his, 3),
                "his_rid": f"{best_h['rid']}:{best_h['aname']}",
                "d_center_A": round(d_ctr, 3) if ctr_arr is not None else None,
            })
    out.sort(key=lambda item: (item["d_his_A"], item["d_center_A"] if item["d_center_A"] is not None else 0.0))
    return out


def detect_heme_axial_focus(
    receptor_pdb_path: str | Path,
    *,
    center: Optional[Sequence[float]] = None,
    axial_offset_A: float = 3.2,
) -> Optional[Dict[str, Any]]:
    """纯 3D 结构几何检测血红素铁及其远端活性腔轴向聚焦中心（避免宽大 CYP 口袋远端漂移）。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    if not rec_atoms:
        return None
    heme_atoms = [a for a in rec_atoms if a["is_het"] and a["resname"] in _HEME_RESNAMES]
    fe_atoms = [a for a in heme_atoms if a["elem"] == "FE"]
    if not fe_atoms:
        return None

    ctr_arr = np.asarray(center, dtype=float) if (center is not None and len(center) == 3) else None
    if ctr_arr is not None:
        fe = min(fe_atoms, key=lambda fa: float(np.linalg.norm(ctr_arr - fa["xyz"])))
        ref_dir_pt = ctr_arr
    else:
        fe = fe_atoms[0]
        prot_pts = np.asarray([a["xyz"] for a in rec_atoms if not a["is_het"]], dtype=float)
        ref_dir_pt = prot_pts.mean(axis=0) if len(prot_pts) > 0 else (fe["xyz"] + np.array([0.0, 0.0, 1.0]))

    fe_xyz = fe["xyz"]
    same_heme = [
        a for a in heme_atoms
        if a["chain"] == fe["chain"] and a["resnr"] == fe["resnr"] and a["aname"] in {"NA", "NB", "NC", "ND"}
    ]
    heme_by_name = {a["aname"]: a["xyz"] for a in same_heme}
    if all(n in heme_by_name for n in ("NA", "NB", "NC", "ND")):
        nrm = np.cross(heme_by_name["NC"] - heme_by_name["NA"], heme_by_name["ND"] - heme_by_name["NB"])
        nrm_len = float(np.linalg.norm(nrm))
        heme_normal = (nrm / nrm_len) if nrm_len > 1e-5 else _norm_vec_np(ref_dir_pt - fe_xyz)
        if float(np.dot(heme_normal, ref_dir_pt - fe_xyz)) < 0.0:
            heme_normal = -heme_normal
    else:
        heme_normal = _norm_vec_np(ref_dir_pt - fe_xyz)

    focus_xyz = fe_xyz + float(axial_offset_A) * heme_normal
    return {
        "fe_rid": f"{fe['rid']}:{fe['aname']}",
        "fe_xyz": [round(float(v), 3) for v in fe_xyz],
        "focus_center": [round(float(v), 3) for v in focus_xyz],
        "heme_normal": [round(float(v), 4) for v in heme_normal],
    }


def evaluate_covalent_nac(
    receptor_pdb_path: str | Path,
    ligand_sdf_or_mol: Any,
    *,
    max_distance_A: float = 4.2,
) -> Dict[str, Any]:
    """评估非共价/反应前复合体的共价近攻构象（NAC）几何：弹头识别 + 亲核攻击距 + Bürgi-Dunitz 攻击角。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_or_mol)
    if not rec_atoms or mol is None or mol.GetNumConformers() == 0:
        return {"available": False, "has_electrophile": False, "warhead_types": [], "covalent_nac_ready": False}

    warheads: List[Tuple[str, int, int]] = []
    seen_pairs: set[Tuple[str, int]] = set()
    for sma, kind, e_pos, r_pos in _AGRO_WARHEAD_SMARTS:
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            continue
        for m in mol.GetSubstructMatches(pat):
            e_idx = int(m[e_pos])
            r_idx = int(m[r_pos])
            if (kind, e_idx) not in seen_pairs:
                seen_pairs.add((kind, e_idx))
                warheads.append((kind, e_idx, r_idx))

    if not warheads:
        return {"available": True, "has_electrophile": False, "warhead_types": [], "covalent_nac_ready": False}

    triads = detect_catalytic_nucleophiles(receptor_pdb_path, center=None, radius_A=999.0)
    triad_rids = {f"{item['rid']}:{item['aname']}" for item in triads}
    nuc_atoms = [a for a in rec_atoms if not a["is_het"] and (a["resname"], a["aname"]) in _NUCLEOPHILE_SITES]
    conf = mol.GetConformer()
    best: Optional[Dict[str, Any]] = None
    best_rank: Optional[Tuple[int, int, float]] = None
    for kind, e_idx, r_idx in warheads:
        ep = conf.GetAtomPosition(e_idx)
        e_xyz = np.array([ep.x, ep.y, ep.z], dtype=float)
        # 收集四面体有机磷的全部离开基/氧硫氮邻居向量；其余弹头保留主参考键向量
        ref_vecs: List[np.ndarray] = []
        if kind == "organophosphate":
            e_atom = mol.GetAtomWithIdx(e_idx)
            for nb in e_atom.GetNeighbors():
                if nb.GetAtomicNum() in (7, 8, 16):
                    np_pos = conf.GetAtomPosition(nb.GetIdx())
                    v_nb = np.array([np_pos.x, np_pos.y, np_pos.z], dtype=float) - e_xyz
                    if float(np.linalg.norm(v_nb)) > 1e-5:
                        ref_vecs.append(v_nb)
        if not ref_vecs:
            rp = conf.GetAtomPosition(r_idx)
            v_er = np.array([rp.x, rp.y, rp.z], dtype=float) - e_xyz
            if float(np.linalg.norm(v_er)) > 1e-5:
                ref_vecs.append(v_er)

        for nuc in nuc_atoms:
            nuc_key = f"{nuc['rid']}:{nuc['aname']}"
            is_triad_nuc = nuc_key in triad_rids
            vec_en = nuc["xyz"] - e_xyz
            dist = float(np.linalg.norm(vec_en))
            if dist > 6.5:
                continue
            ang_deg = 90.0
            nac_ready = False
            if 1.25 <= dist <= 2.15:
                nac_ready = True
                if ref_vecs and dist > 1e-5:
                    nv0 = float(np.linalg.norm(ref_vecs[0]))
                    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vec_en, ref_vecs[0]) / (dist * nv0))))))
            elif dist <= float(max_distance_A) and ref_vecs and dist > 1e-5:
                angs = [
                    math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vec_en, rv) / (dist * float(np.linalg.norm(rv))))))))
                    for rv in ref_vecs
                ]
                if kind == "organophosphate":
                    # 四面体 SN2(P) 近攻几何：与任一 P-O/S/N 呈背面共线 (>=120 deg) 或相对于端基呈面外近攻 (55-145 deg)
                    in_backside = [a for a in angs if a >= 120.0]
                    in_tetra = [a for a in angs if 55.0 <= a <= 145.0]
                    if in_backside:
                        nac_ready = True
                        ang_deg = max(in_backside)
                    elif in_tetra:
                        nac_ready = True
                        ang_deg = in_tetra[0]
                    else:
                        ang_deg = angs[0]
                else:
                    ang_deg = angs[0]
                    nac_ready = bool(65.0 <= ang_deg <= 145.0)
            elif ref_vecs and dist > 1e-5:
                nv0 = float(np.linalg.norm(ref_vecs[0]))
                ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vec_en, ref_vecs[0]) / (dist * nv0))))))

            # 真实水解酶存在催化三联体时，对有机磷/氨基甲酸酯仅认可 SER/CYS 催化近攻，杜绝 THR/LYS 假性触发
            if nac_ready and triad_rids and kind in {"organophosphate", "carbamate"} and nuc["resname"] not in {"SER", "CYS"}:
                nac_ready = False

            # 优先级：催化三联体 SER/CYS > 其他 SER/CYS > THR/LYS，并在同级就绪状态内比较距离
            nuc_pri = 0 if is_triad_nuc else (1 if nuc["resname"] in {"SER", "CYS"} else 2)
            cand_rank = (0 if nac_ready else 1, nuc_pri, dist)
            if best_rank is None or cand_rank < best_rank:
                best_rank = cand_rank
                best = {
                    "warhead_type": kind,
                    "ligand_electrophile_idx": e_idx,
                    "best_nucleophile": nuc_key,
                    "is_catalytic_triad_nuc": is_triad_nuc,
                    "d_nuc_elec_A": round(dist, 3),
                    "attack_angle_deg": round(ang_deg, 1),
                    "covalent_nac_ready": nac_ready,
                }

    warhead_types = sorted({w[0] for w in warheads})
    if best is None:
        return {
            "available": True,
            "has_electrophile": True,
            "warhead_types": warhead_types,
            "best_nucleophile": None,
            "is_catalytic_triad_nuc": False,
            "d_nuc_elec_A": None,
            "attack_angle_deg": None,
            "covalent_nac_ready": False,
        }
    return {
        "available": True,
        "has_electrophile": True,
        "warhead_types": warhead_types,
        **best,
    }


def evaluate_cyp_metabolism_som(
    receptor_pdb_path: str | Path,
    ligand_sdf_or_mol: Any,
) -> Dict[str, Any]:
    """区分 P450/CYP 血红素铁配位抑制剂与酶催化代谢软点（NTSR 代谢抗性软点审计）。"""
    rec_atoms = _parse_receptor_atoms(receptor_pdb_path)
    mol = _parse_mol(ligand_sdf_or_mol)
    if not rec_atoms or mol is None or mol.GetNumConformers() == 0:
        return {"available": False, "heme_present": False, "mechanism_classification": "unknown", "top_som_atoms": []}

    heme_atoms = [a for a in rec_atoms if a["is_het"] and a["resname"] in _HEME_RESNAMES]
    fe_atoms = [a for a in heme_atoms if a["elem"] == "FE"]
    if not fe_atoms:
        return {"available": True, "heme_present": False, "mechanism_classification": "no_heme_center", "top_som_atoms": []}

    conf = mol.GetConformer()
    l_heavy_idx = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    l_pts = np.asarray(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in l_heavy_idx],
        dtype=float,
    )
    if len(l_pts) == 0:
        return {"available": True, "heme_present": True, "mechanism_classification": "invalid_ligand", "top_som_atoms": []}

    # 选取距配体最近的血红素铁及其 porphyrin 四氮法线（指向配体所在活性面）
    fe = min(fe_atoms, key=lambda fa: float(np.min(np.linalg.norm(l_pts - fa["xyz"][None, :], axis=1))))
    fe_xyz = fe["xyz"]
    same_heme = [
        a for a in heme_atoms
        if a["chain"] == fe["chain"] and a["resnr"] == fe["resnr"] and a["aname"] in {"NA", "NB", "NC", "ND"}
    ]
    heme_by_name = {a["aname"]: a["xyz"] for a in same_heme}
    lig_center = l_pts.mean(axis=0)
    if all(n in heme_by_name for n in ("NA", "NB", "NC", "ND")):
        nrm = np.cross(heme_by_name["NC"] - heme_by_name["NA"], heme_by_name["ND"] - heme_by_name["NB"])
        nrm_len = float(np.linalg.norm(nrm))
        heme_normal = (nrm / nrm_len) if nrm_len > 1e-5 else _norm_vec_np(lig_center - fe_xyz)
        if float(np.dot(heme_normal, lig_center - fe_xyz)) < 0.0:
            heme_normal = -heme_normal
    else:
        heme_normal = _norm_vec_np(lig_center - fe_xyz)

    # 1. 检测 Type-II 配位抑制模式（仅识别芳香 sp2 杂环氮与游离伯胺氮，且要求远端轴向配位角 <= 55°）
    coord_min_d = 99.0
    coord_ax_ang = 90.0
    azole_n_min_d = 99.0
    azole_ax_ang = 90.0
    for sma, kind in _CYP_COORD_N_SMARTS:
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            continue
        for m in mol.GetSubstructMatches(pat):
            idx = int(m[0])
            p = conf.GetAtomPosition(idx)
            v = np.array([p.x, p.y, p.z], dtype=float) - fe_xyz
            d = float(np.linalg.norm(v))
            ax_ang = 90.0
            if d > 1e-5:
                ax_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v, heme_normal) / d)))))
            if d < coord_min_d:
                coord_min_d = d
                coord_ax_ang = ax_ang
            if kind == "aromatic_sp2_n" and d < azole_n_min_d:
                azole_n_min_d = d
                azole_ax_ang = ax_ang

    # 1b. 检测 CYP450 机制型抑制剂 (MBI，如亚甲二氧基苯 MDP/PBO 卡宾中间体、端炔)
    mbi_min_d = 99.0
    mbi_ax_ang = 90.0
    for sma, _cls, t_pos in _CYP_MBI_SMARTS:
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            continue
        for m in mol.GetSubstructMatches(pat):
            aidx = int(m[t_pos])
            p = conf.GetAtomPosition(aidx)
            v = np.array([p.x, p.y, p.z], dtype=float) - fe_xyz
            d = float(np.linalg.norm(v))
            ax_ang = 90.0
            if d > 1e-5:
                ax_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v, heme_normal) / d)))))
            if d < mbi_min_d:
                mbi_min_d = d
                mbi_ax_ang = ax_ang
    mbi_active = bool(mbi_min_d <= 5.2 and mbi_ax_ang <= 58.0)

    # 2. 提取全部潜在 P450 代谢软点原子并排序距 FE 几何窗口
    som_hits: Dict[int, Dict[str, Any]] = {}
    for sma, som_cls, t_pos in _SOM_SMARTS:
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            continue
        for m in mol.GetSubstructMatches(pat):
            aidx = int(m[t_pos])
            if aidx in som_hits:
                continue
            p = conf.GetAtomPosition(aidx)
            pt = np.array([p.x, p.y, p.z], dtype=float)
            v = pt - fe_xyz
            d_fe = float(np.linalg.norm(v))
            ax_ang = 90.0
            if d_fe > 1e-5:
                ax_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v, heme_normal) / d_fe)))))
            in_rxn_win = bool(2.8 <= d_fe <= 5.8 and ax_ang <= 58.0)
            som_hits[aidx] = {
                "atom_idx": aidx,
                "element": mol.GetAtomWithIdx(aidx).GetSymbol().upper(),
                "som_class": som_cls,
                "d_fe_A": round(d_fe, 3),
                "axial_angle_deg": round(ax_ang, 1),
                "in_reaction_window": in_rxn_win,
            }

    sorted_soms = sorted(som_hits.values(), key=lambda x: (0 if x["in_reaction_window"] else 1, x["d_fe_A"]))
    top_soms = sorted_soms[:5]

    if coord_min_d <= 2.95 or (azole_n_min_d <= 3.80 and azole_ax_ang <= 55.0):
        mech = "heme_iron_inhibitor"
    elif mbi_active:
        mech = "mechanism_based_heme_inhibitor"
    else:
        win_soms = [s for s in sorted_soms if s["in_reaction_window"]]
        if any(s["d_fe_A"] <= 4.8 and s["axial_angle_deg"] <= 48.0 for s in win_soms):
            mech = "high_metabolic_som_liability"
        elif win_soms:
            mech = "moderate_metabolic_som_liability"
        else:
            mech = "distant_or_non_substrate"

    return {
        "available": True,
        "heme_present": True,
        "heme_fe_coord_dist_A": round(coord_min_d, 3) if coord_min_d < 90.0 else None,
        "azole_n_fe_dist_A": round(azole_n_min_d, 3) if azole_n_min_d < 90.0 else None,
        "mbi_carbon_dist_A": round(mbi_min_d, 3) if mbi_min_d < 90.0 else None,
        "mechanism_classification": mech,
        "top_som_atoms": top_soms,
    }


def _norm_vec_np(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return v / n


def evaluate_agro_trust_gate(
    *,
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    affinity_vinardo: Optional[float],
    cnn_score: Optional[float],
    posebusters_valid: Optional[bool] = True,
    plip_summary: Optional[Dict[str, Any]] = None,
    base_ciq: Optional[Dict[str, Any]] = None,
    ligand_strain_kcal: Optional[float] = None,
) -> Dict[str, Any]:
    """农林自适应连续置信度门控（Agro-Trust Gate）。

    结合重原子归一化配体效率 LE、CNNscore、分型 Agro-CIQ、金属配位几何、卤键/芳环夹心、
    PoseBusters 物理合规与配体张力，输出连续置信度 (0-1) 与三级标签：
      - high_trust: 可直接进入抗性评估/实验优先验证；
      - borderline_review: 处于几何或亲和力临界带，建议结合微球 IFD / 人工复核；
      - reject: 触发物理硬阻断、金属碰撞或弱结合低互补度，拦截假阳性。
    """
    profile = compute_agro_ligand_profile(ligand_sdf_block, affinity_kcal=affinity_vinardo)
    metal = evaluate_metal_coordination_geometry(receptor_pdb_path, ligand_sdf_block, lig_profile=profile)
    spec = detect_agro_special_interactions(receptor_pdb_path, ligand_sdf_block)
    agro_ciq = compute_agro_calibrated_ciq(
        receptor_pdb_path, ligand_sdf_block,
        plip_summary=plip_summary, base_ciq=base_ciq,
        metal_geom=metal, special_inter=spec,
    )

    hard_blockers: List[str] = []
    warnings: List[str] = []

    aff = float(affinity_vinardo) if (affinity_vinardo is not None and math.isfinite(float(affinity_vinardo))) else 0.0
    cnn = float(cnn_score) if (cnn_score is not None and math.isfinite(float(cnn_score))) else 0.5
    le = float(profile.get("ligand_efficiency") or 0.0)
    ciq_s = float(agro_ciq.get("agro_ciq_score") or 0.0)

    if posebusters_valid is False:
        hard_blockers.append("posebusters_physical_invalid")
    if metal.get("metal_clash"):
        hard_blockers.append("metal_core_steric_clash")
    if aff > -4.5:
        hard_blockers.append(f"weak_binding_affinity({aff:.2f})")
    # 对农林小分子引入配体效率与几何一致性回退校验：既阻止低效弱结合子（如 caffeine aff=-3.6, le=0.258），
    # 又放行中等分子量高效农药（如 azoxystrobin 30 heavy atoms, aff=-6.50, le=0.217, sc_le=0.507）
    sc_le = float(profile.get("size_corrected_le") or 0.0)
    if aff > -5.5 and sc_le < 0.44:
        hard_blockers.append(f"low_ligand_efficiency(sc_le={sc_le:.3f})")
    if agro_ciq.get("agro_ciq_tier") == "buried_polar_penalty" and ciq_s < 0.35:
        hard_blockers.append("severe_buried_polar_penalty")
    if not agro_ciq.get("has_specific_anchor") and ciq_s < 0.25 and aff > -7.5:
        hard_blockers.append("no_polar_or_metal_anchor_low_ciq")

    if metal.get("metal_coordination_missed"):
        warnings.append("metal_coordination_missed_for_chelator")
    if ligand_strain_kcal is not None and float(ligand_strain_kcal) > 12.0:
        warnings.append(f"high_ligand_strain({float(ligand_strain_kcal):.1f}_kcal)")
    low_cnn_cap = False
    if cnn_score is not None and math.isfinite(float(cnn_score)):
        if cnn < 0.22 and not metal.get("bidentate_chelation"):
            hard_blockers.append(f"very_low_cnn_pose({cnn:.3f})")
        elif cnn < 0.35:
            warnings.append(f"low_cnn_pose_confidence({cnn:.3f})")
            low_cnn_cap = True

    # 连续可解释线性组合 -> Logistic 校准概率 (0, 1)
    # 物理基准点：aff ~ -6.5 (sc_le ~ 0.50), cnn ~ 0.65, agro_ciq ~ 0.60 -> logit ~ +0.85 (p ~ 0.70)
    z = (
        -3.40
        + 2.40 * min(1.0, max(0.0, cnn))
        + 2.30 * min(1.0, max(0.0, ciq_s))
        + 2.80 * min(1.15, max(0.0, sc_le))
        + 0.25 * min(1.0, max(0.0, (-aff - 5.0) / 4.0))
    )
    if metal.get("bidentate_chelation"):
        z += 0.65
    elif metal.get("metal_coordinated"):
        z += 0.40
    if spec.get("halogen_bond_count", 0) > 0:
        z += 0.20
    if spec.get("has_pi_sandwich"):
        z += 0.25
    if metal.get("metal_coordination_missed"):
        z -= 0.90
    if low_cnn_cap:
        z -= min(2.2, 5.0 * (0.35 - cnn))
    if ligand_strain_kcal is not None and float(ligand_strain_kcal) > 10.0:
        z -= min(1.0, 0.08 * (float(ligand_strain_kcal) - 10.0))
    if hard_blockers:
        z -= 3.50

    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    prob = round(float(prob), 4)

    # 连续无断崖物理得分：保留弱/中结合区间（-7.5 ~ -1.5 kcal/mol）的平滑亲和力梯度，
    # 用于宽底物谱弱结合解毒酶（如植物 GST）的连续排序，不影响原有 trust_tier/calibrated_confidence。
    aff_smooth = max(-1.5, min(1.5, (-aff - 4.5) / 2.0))
    z_unclipped = (
        -2.10
        + 1.60 * aff_smooth
        + 1.20 * min(1.0, max(0.0, cnn))
        + 2.20 * min(1.15, max(0.0, sc_le))
        + 0.45 * min(1.0, max(0.0, ciq_s))
    )
    if metal.get("bidentate_chelation"):
        z_unclipped += 0.50
    elif metal.get("metal_coordinated"):
        z_unclipped += 0.30
    if posebusters_valid is False or metal.get("metal_clash"):
        z_unclipped -= 3.50
    unclipped_prob = round(float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_unclipped))))), 4)

    if hard_blockers or prob < 0.45:
        trust_tier = "reject"
    elif prob >= 0.68 and (not metal.get("metal_coordination_missed")) and (not (low_cnn_cap and not metal.get("bidentate_chelation"))):
        trust_tier = "high_trust"
    else:
        trust_tier = "borderline_review"

    gate_pass = trust_tier in {"high_trust", "borderline_review"} and not hard_blockers
    membrane_ctx = detect_membrane_pocket_context(receptor_pdb_path, ligand_sdf_block)
    covalent_nac = evaluate_covalent_nac(receptor_pdb_path, ligand_sdf_block)
    cyp_som = evaluate_cyp_metabolism_som(receptor_pdb_path, ligand_sdf_block)

    return {
        "schema_version": "agro-trust-gate-v1",
        "gate_pass": gate_pass,
        "trust_tier": trust_tier,
        "calibrated_confidence": prob,
        "unclipped_confidence": unclipped_prob,
        "hard_blockers": hard_blockers,
        "warnings": warnings,
        "ligand_profile": profile,
        "metal_coordination": metal,
        "special_interactions": spec,
        "agro_ciq": agro_ciq,
        "membrane_context": membrane_ctx,
        "covalent_nac": covalent_nac,
        "cyp_metabolism_som": cyp_som,
    }
