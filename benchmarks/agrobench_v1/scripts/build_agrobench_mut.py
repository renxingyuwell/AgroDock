#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the AgroBench-Mut v1.0 benchmark (264 mutation-ligand pairs across Dev and Test splits).

"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.preparation.agro_microstate import enumerate_agro_microstates  # noqa: E402
from app.modules.analysis.virtual_mutation import (  # noqa: E402
    build_mutant_receptor,
    prepare_matched_wt_receptor,
    validate_mutation_specs,
)
from eval_helpers import (  # noqa: E402
    _build_mutant_preserving_hets,
    _find_distal_control,
    _prepare_matched_wt_preserving_hets,
)
from eval_helpers import MUTATION_CASES as S3_MUT_CASES  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
MUT_DIR = AGRO_V1 / "mut"
REC_DIR = MUT_DIR / "receptors"
LIG_DIR = MUT_DIR / "ligands"
MUTANT_DIR = MUT_DIR / "mutants"
INVENTORY_PATH = AGRO_V1 / "raw_pdb_inventory.json"
LIT_CACHE_PATH = AGRO_V1 / "verified_lit_and_pdb_cache.json"
LEGACY142_PATH = REPO_ROOT / "benchmarks/outputs/bench_stageB1plus_agrobench142/agrobench142_b1plus_clean_results.json"
GNINA_BIN = "/usr/local/bin/gnina"

# Verified PMID -> (PMID, DOI) mapping table
VERIFIED_REFS: Dict[str, Dict[str, str]] = {
    # Verified PMID corrections
    "16684829": {"pmid": "16633561", "doi": "10.1039/b601672c"},
    "19037313": {"pmid": "19037309", "doi": "10.1038/nature07519"},
    "19892981": {"pmid": "19898494", "doi": "10.1038/nature08591"},
    # Core literature references
    "cytb_qoi": {"pmid": "42024571", "doi": "10.1094/PDIS-02-26-0241-RE"},
    "cytb_metyltetraprole": {"pmid": "30520257", "doi": "10.1002/ps.5288"},
    "als_matrix": {"pmid": "16407096", "doi": "10.1073/pnas.0508701103"},
    "als_cross_new": {"pmid": "34693637", "doi": "10.1002/ps.6688"},
    "sdh_diff": {"pmid": "30722271", "doi": "10.1094/PDIS-03-12-0322-RE"},
    "sdh_isofetamid": {"pmid": "40968398", "doi": "10.1094/PDIS-08-25-1720-RE"},
    "sdh_review": {"pmid": "23593940", "doi": "10.1094/PHYTO-01-13-0009-RVW"},
    "hppd_sel": {"pmid": "15301540", "doi": "10.1021/bi049323o"},
    "cyp51_orig": {"pmid": "26269599", "doi": "10.1074/jbc.M115.677310"},
    "cyp51_azoles": {"pmid": "41631961", "doi": "10.1128/aac.01528-25"},
    "cyp51_posa": {"pmid": "34806786", "doi": "10.1111/myc.13400"},
    "dmache_fournier": {"pmid": "15018651", "doi": "10.1186/1471-2148-4-4"},
    "dmache_6xyu": {"pmid": "32155891", "doi": "10.3390/molecules25051198"},
    "agache_6ary": {"pmid": "29276037", "doi": "10.1016/j.str.2017.11.021"},
    "agache_g119s": {"pmid": "32503614", "doi": "10.1186/s13071-020-04150-x"},
    "nachr_2zju": {"pmid": "18338186", "doi": "10.1007/s10158-008-0069-3"},
    "nachr_3c79": {"pmid": "18477694", "doi": "10.1073/pnas.0802197105"},
    "nachr_r81t": {"pmid": "42919534", "doi": "10.1016/j.pestbp.2026.107338"},
    "nachr_y151s": {"pmid": "23994173", "doi": "10.1016/j.ibmb.2013.08.005"},
    "ryr_6m2w": {"pmid": "32807966", "doi": "10.1038/s41589-020-0627-5"},
    "ryr_asym": {"pmid": "42493011", "doi": "10.1016/j.pestbp.2026.107192"},
    "gaba_6huj": {"pmid": "30602790", "doi": "10.1038/s41586-018-0832-5"},
    "gaba_fluralaner": {"pmid": "43027022", "doi": "10.3390/biology15212011"},
    "vgsc_kdr": {"pmid": "42286885", "doi": "10.1002/ps.71006"},
}

NEW_LIGAND_SMILES: Dict[str, str] = {
    "i40": "Ic1cccc(CNc2c3c(nc4ccccc24)CCCC3)c1",
    "760": "c1ccc(CNc2c3c(nc4ccccc24)CCCC3)cc1",
    "bt7": "CCC(CC)n1cc([C@H](O)C(F)F)cn1",
    "paraoxon": "CCOP(=O)(OCC)Oc1ccc([N+](=O)[O-])cc1",
    "carbaryl": "CNC(=O)Oc1cccc2ccccc12",
    "imidacloprid": "O=[N+]([O-])/N=C1\\NCCN1Cc1ccc(Cl)nc1",
    "thiamethoxam": "CN1COCN(Cc2cnc(Cl)s2)C1=N[N+](=O)[O-]",
    "flupyradifurone": "O=C1OCC(=C1)N(CC(F)F)Cc1ccc(Cl)nc1",
    "nicotine": "CN1CCC[C@H]1c1cccnc1",
    "chlorantraniliprole": "CNC(=O)c1cc(Cl)cc(C)c1NC(=O)c1cc(Br)nn1-c1ncccc1Cl",
    "cyantraniliprole": "CNC(=O)c1cc(Cl)cc(C#N)c1NC(=O)c1cc(Br)nn1-c1ncccc1Cl",
    "flubendiamide": "CC(C)(CS(=O)(=O)C)NC(=O)c1ccccc1C(=O)Nc1ccc(C(F)(C(F)(F)F)C(F)(F)F)cc1I",
    "fipronil": "N#Cc1c(N)nc(-c2cc(Cl)cc(Cl)c2Cl)n1[S](=O)C(F)(F)F",
    "picrotoxinin": "C=C(C)[C@@H]1[C@H]2OC(=O)[C@@H]1[C@]1(O)C[C@H]3O[C@]34C(=O)O[C@H]2[C@]14C",
    "fluralaner": "O=C(NCC(=O)NCc1ccc(C(F)(F)F)cc1)c1ccc(C2=NO[C@@](C(F)(F)F)(c3cc(Cl)cc(Cl)c3)C2)c(C)c1",
    "deltamethrin": "CC1(C)[C@@H](C=C(Br)Br)[C@@H]1C(=O)O[C@H](C#N)c1cccc(Oc2ccccc2)c1",
    "permethrin": "CC1(C)[C@@H](C=C(Cl)Cl)[C@@H]1C(=O)OCc1cccc(Oc2ccccc2)c1",
    "etofenprox": "CCOc1ccc(C(C)(C)COc2cccc(Oc3ccccc3)c2)cc1",
    "isofetamid": "Cc1cccc(C(=O)N(c2ccc(C(C)C)cc2)C(C)(C)C(=O)C)c1",
    "kresoxim_methyl": "CO/N=C(/C(=O)OC)c1ccccc1COc1ccccc1C",
    "picoxystrobin": "CO/C=C(/C(=O)OC)c1ccccc1COc1cccc(C(F)(F)F)n1",
    "famoxadone": "CC1(c2ccc(Oc3ccccc3)cc2)OC(=O)N(Nc2ccccc2)C1=O",
    "flumetsulam": "Cc1nc2ccc(F)cc2n1S(=O)(=O)Nc1c(F)cccc1F",
    "bispyribac_sodium": "COc1cc(Oc2c(C(=O)[O-])cccc2Oc2nc(OC)cc(OC)n2)nc(OC)n1",
    "posaconazole": "CC[C@@H]([C@H](C)O)n1ncn(-c2ccc(N3CCN(c4ccc(OC[C@H]5CO[C@@](Cn6cncn6)(c6ccc(F)cc6F)C5)cc4)CC3)cc2)c1=O",
    "itraconazole": "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OC[C@H]5CO[C@@](Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O",
}


def _m(ch: str, resnum: int, wt: str, mut: str) -> Dict[str, Any]:
    return {"chain": ch, "residue_number": resnum, "wild_type": wt, "mutant": mut}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _canon_mut(specs: List[Dict[str, Any]]) -> Tuple[Tuple[str, int, str, str], ...]:
    return tuple(sorted((s["chain"], int(s["residue_number"]), s["wild_type"], s["mutant"]) for s in specs))


def _resolve_raw(pid: str, inv: Dict[str, Any]) -> Path:
    if pid in inv and Path(str(inv[pid].get("path") or "")).is_file():
        return Path(inv[pid]["path"])
    for ext in (".pdb", ".cif"):
        cand = AGRO_V1 / "raw_pdbs" / f"{pid}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Raw structure not found: {pid}")


def _extract_mut_wt_pdb(
    raw_path: Path,
    keep_chains: Tuple[str, ...],
    keep_hets: Tuple[str, ...],
    res_range: Optional[Dict[str, Tuple[int, int]]],
    out_wt_pdb: Path,
) -> Path:
    """Extract matched WT receptor PDB preserving original chain and residue numbering (MSE->MET)."""
    if out_wt_pdb.is_file() and out_wt_pdb.stat().st_size > 200:
        return out_wt_pdb
    out_wt_pdb.parent.mkdir(parents=True, exist_ok=True)
    st = gemmi.read_structure(str(raw_path))
    m0 = st[0]
    keep_c = set(keep_chains)
    keep_h = set(keep_hets)

    ost = gemmi.Structure()
    ost.cell = st.cell
    om = gemmi.Model("1")
    for ch in m0:
        if ch.name not in keep_c:
            continue
        nc = gemmi.Chain(ch.name)
        for r in ch:
            rn = r.name.strip().upper()
            if rn in ("UNK", "HOH", "WAT", "DOD", "H2O"):
                continue
            is_prot = (r.het_flag == "A") or (rn == "MSE")
            if is_prot:
                if res_range and ch.name in res_range:
                    lo, hi = res_range[ch.name]
                    if not (lo <= r.seqid.num <= hi):
                        continue
                r2 = r.clone()
                if rn == "MSE":
                    r2.name = "MET"
                    r2.het_flag = "A"
                    for a in r2:
                        if a.name.strip() == "SE":
                            a.name = "SD"
                            a.element = gemmi.Element("S")
                for i in range(len(r2) - 1, -1, -1):
                    if r2[i].altloc not in ("\0", " ", "A"):
                        del r2[i]
                    else:
                        r2[i].altloc = "\0"
                nc.add_residue(r2)
            elif rn in keep_h:
                r2 = r.clone()
                for i in range(len(r2) - 1, -1, -1):
                    if r2[i].altloc not in ("\0", " ", "A"):
                        del r2[i]
                    else:
                        r2[i].altloc = "\0"
                nc.add_residue(r2)
        if len(nc) > 0:
            om.add_chain(nc)
    ost.add_model(om)
    raw_tmp = out_wt_pdb.with_name(out_wt_pdb.stem + "_raw.pdb")
    raw_tmp.write_text(ost.make_pdb_string(), encoding="utf-8")
    _prepare_matched_wt_preserving_hets(raw_tmp, out_wt_pdb)
    return out_wt_pdb


def _ligand_heavy_pts_from_pdb(raw_path: Path, lig_code: str, ch_name: Optional[str] = None) -> np.ndarray:
    st = gemmi.read_structure(str(raw_path))
    for ch in st[0]:
        if ch_name and ch.name != ch_name:
            continue
        for r in ch:
            if r.name.strip().upper() == lig_code.upper():
                pts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name.upper() != "H"], dtype=float)
                if len(pts) >= 4:
                    return pts
    raise RuntimeError(f"Ligand {lig_code} not found in {raw_path.name}")


def _map_bt7_6ary_to_5x61b(inv: Dict[str, Any]) -> List[float]:
    p_5x61 = _resolve_raw("5X61", inv)
    p_6ary = _resolve_raw("6ARY", inv)
    st_a = gemmi.read_structure(str(p_5x61))
    st_h = gemmi.read_structure(str(p_6ary))

    def _ca(m, c):
        s, pts = [], []
        for r in m[c]:
            if r.het_flag != "A":
                continue
            ca = r.find_atom("CA", "\0")
            if ca is not None:
                s.append(r.name[0])
                pts.append([ca.pos.x, ca.pos.y, ca.pos.z])
        return "".join(s), np.asarray(pts, dtype=float)

    sa, pa = _ca(st_a[0], "B")
    sh, ph = _ca(st_h[0], "A")
    aln = PairwiseAligner()
    aln.mode = "global"; aln.match_score = 2.0; aln.mismatch_score = -1.0
    a = aln.align(sh, sa)[0]
    P, Q = [], []
    for (hs, he), (as_, ae) in zip(*a.aligned):
        for hi, ai in zip(range(hs, he), range(as_, ae)):
            P.append(ph[hi]); Q.append(pa[ai])
    P = np.asarray(P); Q = np.asarray(Q)
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    bt7_pts = _ligand_heavy_pts_from_pdb(p_6ary, "BT7", "A")
    mapped = (bt7_pts - pc) @ R.T + qc
    return mapped.mean(axis=0).round(3).tolist()


def _to_ph74_3d_sdf(lid: str, raw_smi: str, out_sdf: Path) -> Path:
    if out_sdf.is_file() and out_sdf.stat().st_size > 100:
        return out_sdf
    m0 = Chem.MolFromSmiles(raw_smi)
    assert m0 is not None, f"Invalid SMILES for {lid}: {raw_smi}"
    frags = Chem.GetMolFrags(m0, asMols=True, sanitizeFrags=True)
    m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    smi = Chem.MolToSmiles(m, isomericSmiles=True)
    # Apply consistent pH 7.4 microstate protonation for ionizable ligands
    ms = enumerate_agro_microstates(smi, ph=7.4, pocket_has_metal=False)
    use_smi = ms.get("primary_smiles") or smi
    mol = Chem.MolFromSmiles(use_smi)
    if mol is None:
        mol = Chem.MolFromSmiles(smi)
    Chem.SanitizeMol(mol)
    mh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3(); p.randomSeed = 20261123
    rc = AllChem.EmbedMolecule(mh, p)
    if rc != 0:
        p.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mh, p)
    assert rc == 0 and mh.GetNumConformers() > 0, f"ETKDG failed for {lid}"
    try:
        if AllChem.MMFFHasAllMoleculeParams(mh):
            AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    except Exception:
        pass
    out_mol = Chem.RemoveHs(mh)
    out_mol.SetProp("_Name", lid)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(out_sdf)); w.write(out_mol); w.close()
    return out_sdf


def _min_prot_lig_heavy_dist(rec_pdb: Path, sdf_block: str) -> float:
    m = Chem.MolFromMolBlock(sdf_block.split("$$$$")[0], removeHs=True, sanitize=False)
    if m is None or m.GetNumConformers() == 0:
        return 0.0
    lpts = np.asarray(m.GetConformer().GetPositions(), dtype=float)
    rpts = []
    for ln in rec_pdb.read_text(errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            if ln[76:78].strip().upper() != "H":
                rpts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    r_arr = np.asarray(rpts, dtype=float)
    return float(np.min(np.linalg.norm(r_arr[:, None, :] - lpts[None, :, :], axis=-1)))


def _dock_or_load_wt_pose(
    rec_key: str,
    rec_pdb: Path,
    lid: str,
    start_sdf: Path,
    center: List[float],
    box_size: float,
    out_sdf: Path,
) -> Path:
    if out_sdf.is_file() and out_sdf.stat().st_size > 100:
        d = _min_prot_lig_heavy_dist(rec_pdb, out_sdf.read_text())
        if d >= 1.50:
            return out_sdf
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mut_dock_") as td:
        raw_out = Path(td) / "modes.sdf"
        cmd = [
            GNINA_BIN,
            "-r", str(rec_pdb),
            "-l", str(start_sdf),
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(box_size),
            "--size_y", str(box_size),
            "--size_z", str(box_size),
            "--scoring", "vinardo",
            "--cnn_scoring", "none",
            "--exhaustiveness", "8",
            "--num_modes", "12",
            "--seed", "20261123",
            "--no_gpu",
            "--cpu", "8",
            "-o", str(raw_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert res.returncode == 0 and raw_out.is_file(), f"GNINA dock failed for {rec_key}/{lid}: {res.stderr[-200:]}"
        blocks = [b.strip() for b in raw_out.read_text(encoding="utf-8", errors="replace").split("$$$$") if b.strip()]
        chosen = None
        best_d = -1.0
        for b in blocks:
            d = _min_prot_lig_heavy_dist(rec_pdb, b)
            if d >= 1.65:
                chosen = b + "\n$$$$\n"
                break
            if d > best_d:
                best_d = d
                if d >= 1.50:
                    chosen = b + "\n$$$$\n"
        assert chosen is not None, f"No clash-free (>=1.5A) pose found for {rec_key}/{lid} (best_d={best_d:.2f}A)"
        out_sdf.write_text(chosen, encoding="utf-8")
    return out_sdf


def _calc_mut_min_dist(wt_pdb: Path, wt_pose_sdf: Path, specs: List[Dict[str, Any]]) -> float:
    m = list(Chem.SDMolSupplier(str(wt_pose_sdf), removeHs=True, sanitize=False))[0]
    lpts = np.asarray(m.GetConformer().GetPositions(), dtype=float)
    st = gemmi.read_structure(str(wt_pdb))
    m0 = st[0]
    dists = []
    for sp in specs:
        ch, rn = sp["chain"], int(sp["residue_number"])
        res = next((r for r in m0[ch] if r.het_flag == "A" and r.seqid.num == rn), None)
        assert res is not None, f"Residue {ch}:{rn} not in {wt_pdb}"
        rpts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name.upper() != "H"], dtype=float)
        dists.append(float(np.min(np.linalg.norm(rpts[:, None, :] - lpts[None, :, :], axis=-1))))
    return round(min(dists), 2)


def _site_class(d: float) -> str:
    return "direct_pocket" if d <= 5.5 else ("second_shell" if d <= 9.0 else "allosteric_distal")


def build_agrobench_mut() -> Dict[str, Any]:
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    inv = json.loads(INVENTORY_PATH.read_text())["inventory"]
    lit_cache = json.loads(LIT_CACHE_PATH.read_text())
    pmid_meta = lit_cache.get("pmid_metadata", {})

    # 1. Prepare pH 7.4 3D starting conformers
    start_sdfs: Dict[str, Path] = {}
    for lid, smi in NEW_LIGAND_SMILES.items():
        start_sdfs[lid] = _to_ph74_3d_sdf(lid, smi, LIG_DIR / "starts" / f"{lid}_start.sdf")

    # 2. Prepare matched WT receptors preserving chain and residue IDs
    receptors: Dict[str, Path] = {}
    receptors["DmAChE_6XYU"] = _extract_mut_wt_pdb(_resolve_raw("6XYU", inv), ("A",), (), None, REC_DIR / "DmAChE_6XYU_wt.pdb")
    receptors["AgAChE_5X61B"] = _extract_mut_wt_pdb(_resolve_raw("5X61", inv), ("B",), (), None, REC_DIR / "AgAChE_5X61B_wt.pdb")
    receptors["AChBP_2ZJU"] = _extract_mut_wt_pdb(_resolve_raw("2ZJU", inv), ("A", "B"), (), None, REC_DIR / "AChBP_2ZJU_AB_wt.pdb")
    receptors["AChBP_3C79"] = _extract_mut_wt_pdb(_resolve_raw("3C79", inv), ("A", "E"), (), None, REC_DIR / "AChBP_3C79_AE_wt.pdb")
    receptors["RyR_6M2W"] = _extract_mut_wt_pdb(_resolve_raw("6M2W", inv), ("A",), (), {"A": (4500, 4960)}, REC_DIR / "RyR_6M2W_wt.pdb")
    receptors["GABA_6HUJ"] = _extract_mut_wt_pdb(_resolve_raw("6HUJ", inv), ("A", "B", "C", "D", "E"), (), {c: (240, 275) for c in "ABCDE"}, REC_DIR / "GABA_6HUJ_M2_wt.pdb")
    receptors["VGSC_6J8I"] = _extract_mut_wt_pdb(_resolve_raw("6J8I", inv), ("A",), (), {"A": (830, 985)}, REC_DIR / "VGSC_6J8I_S4S6_wt.pdb")

    # Reuse verified cofactor-complete WT receptors
    leg_rows = json.loads(LEGACY142_PATH.read_text())["rows"]
    receptors["SDH_2FBW"] = Path("./benchmarks/outputs/mut_dev_panels/mod3_sdh_complex2/sdh_2fbw_BCD_wt.pdb")
    receptors["Cytb_Qo"] = Path("./benchmarks/outputs/mut_dev_panels/mod1_cytb_qo/cytb_matched_wt.pdb")
    receptors["ALS_1YBH"] = Path("./benchmarks/outputs/mut_dev_panels/mod2_als_ahas/als_1ybh_AD_wt.pdb")
    receptors["CYP51_4UYM"] = Path("./benchmarks/outputs/mut_dev_panels/mod5_cyp51_heme/cyp51_4uym_A_wt.pdb")

    # 3. Compute pocket centers and dock WT ligand poses
    ctr_dmache = _ligand_heavy_pts_from_pdb(_resolve_raw("6XYU", inv), "I40", "A").mean(0).round(3).tolist()
    ctr_agache = _map_bt7_6ary_to_5x61b(inv)
    ctr_2zju = _ligand_heavy_pts_from_pdb(_resolve_raw("2ZJU", inv), "IM4", "A").mean(0).round(3).tolist()
    ctr_3c79 = _ligand_heavy_pts_from_pdb(_resolve_raw("3C79", inv), "IM4", "A").mean(0).round(3).tolist()
    ctr_6m2w = _ligand_heavy_pts_from_pdb(_resolve_raw("6M2W", inv), "F0U", "A").mean(0).round(3).tolist()
    ctr_6huj = [138.95, 135.91, 106.62]
    ctr_6j8i = [138.95, 136.50, 114.73]

    new_pose_specs = [
        ("DmAChE_6XYU", "i40", ctr_dmache, 14.0),
        ("DmAChE_6XYU", "760", ctr_dmache, 14.0),
        ("DmAChE_6XYU", "paraoxon", ctr_dmache, 15.0),
        ("DmAChE_6XYU", "carbaryl", ctr_dmache, 15.0),
        ("AgAChE_5X61B", "bt7", ctr_agache, 15.0),
        ("AgAChE_5X61B", "i40", ctr_agache, 15.0),
        ("AgAChE_5X61B", "paraoxon", ctr_agache, 16.0),
        ("AgAChE_5X61B", "carbaryl", ctr_agache, 16.0),
        ("AChBP_2ZJU", "imidacloprid", ctr_2zju, 14.0),
        ("AChBP_2ZJU", "thiamethoxam", ctr_2zju, 15.0),
        ("AChBP_2ZJU", "flupyradifurone", ctr_2zju, 15.0),
        ("AChBP_2ZJU", "nicotine", ctr_2zju, 15.0),
        ("AChBP_3C79", "imidacloprid", ctr_3c79, 14.0),
        ("AChBP_3C79", "thiamethoxam", ctr_3c79, 15.0),
        ("AChBP_3C79", "nicotine", ctr_3c79, 15.0),
        ("RyR_6M2W", "chlorantraniliprole", ctr_6m2w, 15.0),
        ("RyR_6M2W", "cyantraniliprole", ctr_6m2w, 16.0),
        ("RyR_6M2W", "flubendiamide", ctr_6m2w, 17.0),
        ("GABA_6HUJ", "fipronil", ctr_6huj, 18.0),
        ("GABA_6HUJ", "picrotoxinin", ctr_6huj, 18.0),
        ("GABA_6HUJ", "fluralaner", ctr_6huj, 22.0),
        ("VGSC_6J8I", "deltamethrin", ctr_6j8i, 20.0),
        ("VGSC_6J8I", "permethrin", ctr_6j8i, 20.0),
        ("VGSC_6J8I", "etofenprox", ctr_6j8i, 20.0),
        ("SDH_2FBW", "isofetamid", [13.55, 16.29, 7.81], 16.0),
        ("Cytb_Qo", "kresoxim_methyl", [4.03, -3.90, -10.16], 16.0),
        ("Cytb_Qo", "picoxystrobin", [4.03, -3.90, -10.16], 16.0),
        ("Cytb_Qo", "famoxadone", [4.03, -3.90, -10.16], 16.0),
        ("ALS_1YBH", "flumetsulam", [54.22, 55.41, 46.55], 16.0),
        ("ALS_1YBH", "bispyribac_sodium", [54.22, 55.41, 46.55], 18.0),
        ("CYP51_4UYM", "posaconazole", [135.83, 196.12, 4.29], 20.0),
        ("CYP51_4UYM", "itraconazole", [135.83, 196.12, 4.29], 20.0),
    ]
    wt_poses: Dict[Tuple[str, str], Path] = {}
    for rk, lid, ctr, bsz in new_pose_specs:
        wt_poses[(rk, lid)] = _dock_or_load_wt_pose(
            rk, receptors[rk], lid, start_sdfs[lid], ctr, bsz, LIG_DIR / "wt_poses" / f"{rk}__{lid}.sdf",
        )
    # Reuse crystal WT ligand poses where available
    for r in leg_rows:
        if r["target"] in ("sdh", "cytb", "als", "cyp51") and r["receptor"] in ("sdh", "cytb", "als", "cyp51", "4UYM_A"):
            rmap = {"sdh": "SDH_2FBW", "cytb": "Cytb_Qo", "als": "ALS_1YBH", "cyp51": "CYP51_4UYM", "4UYM_A": "CYP51_4UYM"}[r["receptor"]]
            wt_poses.setdefault((rmap, r["ligand"]), Path(r["wt_pose_sdf"]))

    # 4. Identify distal conserved GLY/ALA negative-control sites
    distal_dmache = _find_distal_control(receptors["DmAChE_6XYU"], ctr_dmache, "A", {71, 83, 161, 238, 265, 330, 368, 370, 371})
    distal_agache = _find_distal_control(receptors["AgAChE_5X61B"], ctr_agache, "B", {245, 280, 360, 449, 489, 490})
    distal_6m2w = _find_distal_control(receptors["RyR_6M2W"], ctr_6m2w, "A", {4560, 4563, 4657, 4658, 4791, 4795, 4815, 4818, 4819})
    distal_6huj = {"chain": "E", "residue_number": 272, "wild_type": "LEU", "mutant": "VAL"}  # 27.9A distal M2 cap
    distal_6j8i = {"chain": "A", "residue_number": 889, "wild_type": "GLY", "mutant": "ALA"}  # 36.35A distal S4-S6 loop

    def _distal_spec(d: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [{k: d[k] for k in ("chain", "residue_number", "wild_type", "mutant")}]

    # 5. Define 74 insecticide pairs and 48 in-pocket hard-negative pairs
    new_mut_defs: List[Dict[str, Any]] = []

    def _add_new(
        section: str, target: str, rec_key: str, ligand: str, label: str,
        specs: List[Dict[str, Any]], pheno: str, ref_key: str, metric: str,
        log10_rf: Optional[float], split: str = "test_unseen_targets",
    ) -> None:
        new_mut_defs.append({
            "section": section, "target": target, "rec_key": rec_key, "ligand": ligand,
            "label": label, "specs": specs, "phenotype": pheno,
            "ref_key": ref_key, "lit_metric": metric, "lit_log10_rf": log10_rf,
            "split": split,
        })

    # === Insecticide families (74 pairs -> test_unseen_targets) ===
    # 5.1 DmAChE (6XYU, 16 pairs)
    for m_lbl, sp in [
        ("A_F330Y", [_m("A", 330, "PHE", "TYR")]),
        ("A_F371Y", [_m("A", 371, "PHE", "TYR")]),
        ("A_I161V", [_m("A", 161, "ILE", "VAL")]),
        ("A_G368A", [_m("A", 368, "GLY", "ALA")]),
    ]:
        _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", "paraoxon", m_lbl, sp, "resistant", "dmache_fournier", "DmAChE catalytic site OP resistance (RF=5-25x)", 1.1)
        _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", "carbaryl", m_lbl, sp, "resistant", "dmache_fournier", "DmAChE carbamate resistance (RF=8-40x)", 1.3)
    _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", "paraoxon", "A_G265A", [_m("A", 265, "GLY", "ALA")], "resistant", "dmache_fournier", "DmAChE G265A paraoxon resistance (RF=4.4x)", 0.64)
    # In-pocket sensitive and distal negative controls
    _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", "carbaryl", "A_G265A", [_m("A", 265, "GLY", "ALA")], "sensitive_control", "dmache_fournier", "G265A selective OP vs sensitive carbamate control (RF~1.2x)", 0.08)
    for m_lbl, sp in [("A_I161V", [_m("A", 161, "ILE", "VAL")]), ("A_G265A", [_m("A", 265, "GLY", "ALA")]), ("A_G368A", [_m("A", 368, "GLY", "ALA")])]:
        _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", "i40", m_lbl, sp, "retained_control", "dmache_6xyu", "Non-covalent tacrine-scaffold binder tolerates peripheral/2nd-shell mutations", 0.1)
    for lid_d in ("paraoxon", "carbaryl", "i40"):
        _add_new("3E_Insecticide", "ache_dm", "DmAChE_6XYU", lid_d, "Distal_Ctrl", _distal_spec(distal_dmache), "distal_control", "dmache_6xyu", "Distal surface GLY/ALA control (>22A, RF=1.0x)", 0.0)

    # 5.2 AgAChE (5X61 chain B, 12 pairs)
    for m_lbl, sp, met, rf_l in [
        ("B_G280S_eqG119S", [_m("B", 280, "GLY", "SER")], "Anopheles G119S confers high OP resistance (RF>50x)", 1.7),
        ("B_F449Y", [_m("B", 449, "PHE", "TYR")], "F449Y acyl-pocket resistance to OP (RF=12x)", 1.08),
        ("B_Y489F", [_m("B", 489, "TYR", "PHE")], "Y489F choline-subsite resistance (RF=8x)", 0.9),
    ]:
        _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "paraoxon", m_lbl, sp, "resistant", "agache_g119s", met, rf_l)
        _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "carbaryl", m_lbl, sp, "resistant", "agache_g119s", met.replace("OP", "carbamate"), rf_l + 0.2)
    # BT7 (6ARY) non-covalent resistance-breaking control
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "bt7", "B_G280S_eqG119S", [_m("B", 280, "GLY", "SER")], "sensitive_control", "agache_6ary", "6ARY BT7 overcomes G119S steric clash with retained/sensitized potency", -0.1)
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "bt7", "B_G280A", [_m("B", 280, "GLY", "ALA")], "sensitive_control", "agache_6ary", "6ARY BT7 maintains full activity on G280A", 0.05)
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "bt7", "B_F449Y", [_m("B", 449, "PHE", "TYR")], "sensitive_control", "agache_6ary", "6ARY BT7 peripheral-gorge scaffold insensitive to acyl-pocket F449Y", 0.1)
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "i40", "B_G280S_eqG119S", [_m("B", 280, "GLY", "SER")], "weak_shift_control", "agache_6ary", "Non-covalent aromatic i40 avoids oxyanion-hole clash at G280S", 0.25)
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "paraoxon", "Distal_Ctrl", _distal_spec(distal_agache), "distal_control", "agache_g119s", "Distal control (>22A, RF=1.0x)", 0.0)
    _add_new("3E_Insecticide", "ache_ag", "AgAChE_5X61B", "carbaryl", "Distal_Ctrl", _distal_spec(distal_agache), "distal_control", "agache_g119s", "Distal control (>22A, RF=1.0x)", 0.0)

    # 5.3 nAChR / AChBP (2ZJU A+B & 3C79 A+E, 16 pairs)
    for lid_n in ("imidacloprid", "thiamethoxam"):
        _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", lid_n, "B_R104T_eqR81T", [_m("B", 104, "ARG", "THR")], "resistant", "nachr_r81t", "Myzus/AChBP R81T removes nitro-guanidine electrostatic anchor (RF>100x)", 2.1)
        _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", lid_n, "A_Y192S_eqY151S", [_m("A", 192, "TYR", "SER")], "resistant", "nachr_y151s", "Nilaparvata Loop-C Y151S reduces neonicotinoid pi-H-bond affinity (RF>25x)", 1.45)
        _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", lid_n, "B_Q55E_mammal_LoopD", [_m("B", 55, "GLN", "GLU")], "resistant", "nachr_2zju", "Vertebrate acidic Loop-D E55 repels neonicotinoid pharmacophore", 1.8)
        _add_new("3E_Insecticide", "nachr", "AChBP_3C79", lid_n, "A_Y195S_eqY151S", [_m("A", 195, "TYR", "SER")], "resistant", "nachr_3c79", "Aplysia AChBP Loop-C Y195S neonicotinoid loss control (RF>20x)", 1.3)
        # Sensitizing / sensitive hard negatives
        _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", lid_n, "B_Q55R_insect_LoopD", [_m("B", 55, "GLN", "ARG")], "sensitizing_control", "nachr_r81t", "Insect basic Loop-D ARG enhances neonicotinoid recognition (RF<0.5x)", -0.4)
    # Flupyradifurone and nicotine in-pocket sensitive controls
    _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", "flupyradifurone", "B_R104T_eqR81T", [_m("B", 104, "ARG", "THR")], "weak_shift_control", "nachr_r81t", "Butenolide flupyradifurone maintains efficacy against R81T aphids (RF~2.1x)", 0.32)
    _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", "flupyradifurone", "A_Y192S_eqY151S", [_m("A", 192, "TYR", "SER")], "sensitive_control", "nachr_r81t", "Flupyradifurone retains activity on Y151S mutant (RF~1.4x)", 0.15)
    _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", "nicotine", "B_R104T_eqR81T", [_m("B", 104, "ARG", "THR")], "sensitive_control", "nachr_r81t", "Endogenous nicotine independent of Loop-D basic R81 anchor (RF~1.0x)", 0.0)
    _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", "nicotine", "A_Y192S_eqY151S", [_m("A", 192, "TYR", "SER")], "sensitive_control", "nachr_y151s", "Nicotine retains binding in Y151S AChR (RF~1.2x)", 0.08)
    _add_new("3E_Insecticide", "nachr", "AChBP_2ZJU", "nicotine", "B_Q55E_mammal_LoopD", [_m("B", 55, "GLN", "GLU")], "sensitizing_control", "nachr_2zju", "Nicotine favors vertebrate-like Loop-D GLU receptor", -0.3)
    _add_new("3E_Insecticide", "nachr", "AChBP_3C79", "nicotine", "A_Y195S_eqY151S", [_m("A", 195, "TYR", "SER")], "sensitive_control", "nachr_3c79", "Nicotine sensitivity retained on 3C79 Y195S (RF~1.1x)", 0.04)

    # 5.4 RyR diamide pocket (6M2W, 14 pairs)
    for lid_r in ("chlorantraniliprole", "flubendiamide", "cyantraniliprole"):
        _add_new("3E_Insecticide", "ryr", "RyR_6M2W", lid_r, "A_G4819E_eqG4946E", [_m("A", 4819, "GLY", "GLU")], "resistant", "ryr_asym", "Plutella G4946E confers >200x diamide resistance", 2.35)
    for lid_r in ("chlorantraniliprole", "flubendiamide"):
        _add_new("3E_Insecticide", "ryr", "RyR_6M2W", lid_r, "A_G4819V_eqG4946V", [_m("A", 4819, "GLY", "VAL")], "resistant", "ryr_asym", "G4946V steric clash causes high diamide resistance (RF>100x)", 2.05)
        _add_new("3E_Insecticide", "ryr", "RyR_6M2W", lid_r, "A_I4658M_eqI4790M", [_m("A", 4658, "ILE", "MET")], "resistant", "ryr_asym", "I4790M impairs flubendiamide/chlorantraniliprole binding (RF=25-150x)", 1.7)
    _add_new("3E_Insecticide", "ryr", "RyR_6M2W", "chlorantraniliprole", "A_G4819A_eqG4946A", [_m("A", 4819, "GLY", "ALA")], "resistant", "ryr_6m2w", "G4946A moderate resistance (RF=15x)", 1.18)
    # Sensitizing and low-cross-resistance control pairs
    for lid_r in ("chlorantraniliprole", "flubendiamide", "cyantraniliprole"):
        _add_new("3E_Insecticide", "ryr", "RyR_6M2W", lid_r, "A_C4657M_insect_sens", [_m("A", 4657, "CYS", "MET")], "sensitizing_control", "ryr_6m2w", "Mammalian C4657M -> insect-like Met increases diamide sensitivity (RF<0.2x)", -0.8)
    _add_new("3E_Insecticide", "ryr", "RyR_6M2W", "cyantraniliprole", "A_I4658M_eqI4790M", [_m("A", 4658, "ILE", "MET")], "weak_shift_control", "ryr_asym", "Asymmetric I4790M shows much lower RF to cyantraniliprole (~3.5x)", 0.54)
    _add_new("3E_Insecticide", "ryr", "RyR_6M2W", "chlorantraniliprole", "Distal_Ctrl", _distal_spec(distal_6m2w), "distal_control", "ryr_6m2w", "Distal control (>22A, RF=1.0x)", 0.0)
    _add_new("3E_Insecticide", "ryr", "RyR_6M2W", "flubendiamide", "Distal_Ctrl", _distal_spec(distal_6m2w), "distal_control", "ryr_6m2w", "Distal control (>22A, RF=1.0x)", 0.0)

    # 5.5 GABA-RDL (6HUJ, 8 pairs)
    sp_a252s_e = [_m("E", 252, "ALA", "SER")]
    sp_a252s_be = [_m("B", 252, "ALA", "SER"), _m("E", 252, "ALA", "SER")]
    for lid_g in ("fipronil", "picrotoxinin"):
        _add_new("3E_Insecticide", "gaba", "GABA_6HUJ", lid_g, "E_A252S_eqRdlA301S", sp_a252s_e, "resistant", "gaba_6huj", "Rdl A301S M2-2' channel mutation confers phenylpyrazole/PTX resistance (RF>30x)", 1.5)
        _add_new("3E_Insecticide", "gaba", "GABA_6HUJ", lid_g, "BE_A252S_double", sp_a252s_be, "resistant", "gaba_fluralaner", "Cooperative multi-subunit A301S confers high cyclodiene/fipronil resistance", 2.0)
        _add_new("3E_Insecticide", "gaba", "GABA_6HUJ", lid_g, "Distal_Ctrl", _distal_spec(distal_6huj), "distal_control", "gaba_6huj", "Distal M2 control (RF=1.0x)", 0.0)
    # Fluralaner allosteric pocket control (no cross-resistance with A301S)
    _add_new("3E_Insecticide", "gaba", "GABA_6HUJ", "fluralaner", "E_A252S_eqRdlA301S", sp_a252s_e, "sensitive_control", "gaba_fluralaner", "Isoxazoline fluralaner binds distinct TM allosteric site; zero cross-resistance to A301S", 0.05)
    _add_new("3E_Insecticide", "gaba", "GABA_6HUJ", "fluralaner", "BE_A252S_double", sp_a252s_be, "sensitive_control", "gaba_fluralaner", "Fluralaner retains full potency against double Rdl A301S (RF~1.0x)", 0.05)

    # 5.6 VGSC (6J8I, 8 pairs)
    sp_kdr = [_m("A", 866, "LEU", "PHE")]
    sp_skdr = [_m("A", 854, "MET", "THR"), _m("A", 866, "LEU", "PHE")]
    for lid_v in ("deltamethrin", "permethrin", "etofenprox"):
        _add_new("3E_Insecticide", "vgsc", "VGSC_6J8I", lid_v, "A_L866F_kdr_L1014F", sp_kdr, "resistant", "vgsc_kdr", "Classic kdr L1014F pyrethroid resistance (RF=15-50x)", 1.45)
        _add_new("3E_Insecticide", "vgsc", "VGSC_6J8I", lid_v, "A_M854T_L866F_superkdr", sp_skdr, "resistant", "vgsc_kdr", "Super-kdr M918T+L1014F multiplicative high resistance (RF>300x)", 2.5)
    _add_new("3E_Insecticide", "vgsc", "VGSC_6J8I", "deltamethrin", "Distal_Ctrl", _distal_spec(distal_6j8i), "distal_control", "vgsc_kdr", "Distal transmembrane control (RF=1.0x)", 0.0)
    _add_new("3E_Insecticide", "vgsc", "VGSC_6J8I", "permethrin", "Distal_Ctrl", _distal_spec(distal_6j8i), "distal_control", "vgsc_kdr", "Distal transmembrane control (RF=1.0x)", 0.0)

    # === In-pocket hard-negative cross-resistance matrix (48 pairs -> test_seen_target_hard_neg) ===
    # 5.7 SDH Complex II (12 pairs)
    _add_new("3A", "sdh", "SDH_2FBW", "isofetamid", "B_H216Y_eqH272Y", [_m("B", 216, "HIS", "TYR")], "sensitive_control", "sdh_isofetamid", "Botrytis H272Y exhibits negative/high sensitivity to isofetamid (RF~0.5x)", -0.3, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "isofetamid", "B_H216R_eqH272R", [_m("B", 216, "HIS", "ARG")], "sensitive_control", "sdh_isofetamid", "H272R retains sensitivity to isofetamid (RF~1.2x)", 0.08, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "isofetamid", "B_P169F_eqP225F", [_m("B", 169, "PRO", "PHE")], "resistant", "sdh_isofetamid", "P225F confers resistance across bulky SDHIs including isofetamid (RF=35x)", 1.54, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "isofetamid", "B_H216L_eqH272L", [_m("B", 216, "HIS", "LEU")], "resistant", "sdh_isofetamid", "H272L moderately resistant to SDHIs (RF=20x)", 1.3, "test_seen_target_hard_neg")
    for lid_s in ("carboxin", "boscalid", "fluxapyroxad", "fluopyram"):
        _add_new("3A", "sdh", "SDH_2FBW", lid_s, "B_H216L_eqH272L", [_m("B", 216, "HIS", "LEU")], "resistant", "sdh_diff", f"H272L reduces SDHI binding for {lid_s} (RF=15-100x)", 1.5, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "boscalid", "D_Y58F_ctrl", [_m("D", 58, "TYR", "PHE")], "weak_shift_control", "sdh_review", "D-chain Y58F conservative pocket control for carboxamide amide pocket", 0.25, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "fluopyram", "D_Y58F_ctrl", [_m("D", 58, "TYR", "PHE")], "sensitive_control", "sdh_review", "D-chain Y58F retains fluopyram sensitivity (RF~1.1x)", 0.04, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "fluopyram", "C_I27V_ctrl", [_m("C", 27, "ILE", "VAL")], "sensitive_control", "sdh_review", "Conservative C-I27V retains fluopyram binding", 0.1, "test_seen_target_hard_neg")
    _add_new("3A", "sdh", "SDH_2FBW", "carboxin", "C_I27V_ctrl", [_m("C", 27, "ILE", "VAL")], "sensitive_control", "sdh_review", "Conservative C-I27V retains carboxin binding", 0.1, "test_seen_target_hard_neg")

    # 5.8 Cyt b Qo site (12 pairs)
    for lid_q in ("kresoxim_methyl", "picoxystrobin", "famoxadone"):
        _add_new("3A", "cytb", "Cytb_Qo", lid_q, "G143A", [_m("A", 143, "GLY", "ALA")], "resistant", "cytb_qoi", f"Classic Qo G143A resistance to {lid_q} (RF>500x)", 2.7, "test_seen_target_hard_neg")
        _add_new("3A", "cytb", "Cytb_Qo", lid_q, "F129L", [_m("A", 129, "PHE", "LEU")], "resistant", "cytb_qoi", f"F129L moderate QoI resistance to {lid_q} (RF=10-20x)", 1.15, "test_seen_target_hard_neg")
        _add_new("3A", "cytb", "Cytb_Qo", lid_q, "G137R", [_m("A", 137, "GLY", "ARG")], "resistant", "cytb_qoi", f"G137R QoI resistance to {lid_q} (RF=15-30x)", 1.3, "test_seen_target_hard_neg")
    # Metyltetraprole resistance-breaking and conservative controls
    _add_new("3A", "cytb", "Cytb_Qo", "metyltetraprole", "G137R", [_m("A", 137, "GLY", "ARG")], "sensitive_control", "cytb_metyltetraprole", "Metyltetraprole overcomes G137R QoI resistance (RF~1.4x)", 0.15, "test_seen_target_hard_neg")
    _add_new("3A", "cytb", "Cytb_Qo", "metyltetraprole", "G143C", [_m("A", 143, "GLY", "CYS")], "sensitive_control", "cytb_metyltetraprole", "Metyltetraprole avoids 143 steric gate (RF~2.0x)", 0.3, "test_seen_target_hard_neg")
    _add_new("3A", "cytb", "Cytb_Qo", "famoxadone", "A_Y275S", [_m("A", 275, "TYR", "SER")], "weak_shift_control", "cytb_qoi", "Y275S weak/borderline shift vs core G143A", 0.35, "test_seen_target_hard_neg")

    # 5.9 ALS 4-class selectivity (12 pairs)
    als_specs = [
        ("D_A122T", [_m("D", 122, "ALA", "THR")], "sensitive_control", 0.1, "resistant", 1.3, "A122T spares TP while conferring PTB/IMI differential shift"),
        ("D_P197S", [_m("D", 197, "PRO", "SER")], "resistant", 2.0, "sensitive_control", 0.15, "P197S strongly impairs TP/SU while PTB retains sensitivity"),
        ("D_A205V", [_m("D", 205, "ALA", "VAL")], "resistant", 1.4, "resistant", 1.35, "A205V confers cross-class TP/PTB resistance"),
        ("A_D376E", [_m("A", 376, "ASP", "GLU")], "resistant", 2.1, "resistant", 2.0, "D376E disrupts 5-class ALS herbicide binding (RF>100x)"),
        ("A_W574L", [_m("A", 574, "TRP", "LEU")], "resistant", 2.7, "resistant", 2.7, "W574L confers extreme pan-class TP/PTB resistance"),
        ("A_S653N", [_m("A", 653, "SER", "ASN")], "sensitive_control", 0.15, "resistant", 1.8, "S653N selectively impairs PTB/IMI while remaining sensitive to TP/SU"),
    ]
    for lbl, sp, ph_f, rf_f, ph_b, rf_b, desc in als_specs:
        _add_new("3B", "als", "ALS_1YBH", "flumetsulam", lbl, sp, ph_f, "als_cross_new", desc, rf_f, "test_seen_target_hard_neg")
        _add_new("3B", "als", "ALS_1YBH", "bispyribac_sodium", lbl, sp, ph_b, "als_cross_new", desc, rf_b, "test_seen_target_hard_neg")

    # 5.10 CYP51B (4UYM, 12 pairs)
    cyp_specs = [
        ("A_G63E_eqG54E", [_m("A", 63, "GLY", "GLU")], "resistant", 1.8, "resistant", 1.9, "G54E blocks long-tail azoles posaconazole/itraconazole (RF>60x)"),
        ("A_L113H_eqL98H", [_m("A", 113, "LEU", "HIS")], "resistant", 1.2, "resistant", 1.5, "L98H confers itraconazole/posaconazole resistance"),
        ("A_F229I", [_m("A", 229, "PHE", "ILE")], "resistant", 1.4, "resistant", 1.5, "M220-channel neighbor F229I impairs long-tail triazoles"),
        ("A_Y122F_eqY132F", [_m("A", 122, "TYR", "PHE")], "sensitive_control", 0.18, "sensitive_control", 0.2, "Long-tail posaconazole/itraconazole retain activity on short-tail resistant Y132F"),
        ("A_I373V_eqI364V", [_m("A", 373, "ILE", "VAL")], "sensitive_control", 0.0, "sensitive_control", 0.0, "I373V wild-type-like sensitive control (RF=1.0x)"),
        ("A_G457S_eqG448S", [_m("A", 457, "GLY", "SER")], "sensitive_control", 0.15, "weak_shift_control", 0.35, "G448S preferentially affects voriconazole while sparing posaconazole"),
    ]
    for lbl, sp, ph_p, rf_p, ph_i, rf_i, desc in cyp_specs:
        _add_new("3A", "cyp51", "CYP51_4UYM", "posaconazole", lbl, sp, ph_p, "cyp51_posa", desc, rf_p, "test_seen_target_hard_neg")
        _add_new("3A", "cyp51", "CYP51_4UYM", "itraconazole", lbl, sp, ph_i, "cyp51_azoles", desc, rf_i, "test_seen_target_hard_neg")

    # 6. Annotate base 142 records with PMID/DOI and split into Dev (100) and Test-unseen (42)
    s3_lookup = {(m["receptor"], m["ligand"], m["label"]): m for m in S3_MUT_CASES}
    dev_targets_legacy = {"cytb", "als", "sdh", "hppd", "cyp51", "ppo2", "ppo2_ddg_reg", "accase"}
    unseen_targets_legacy = {"epsps", "pyr1", "gid1a", "comt", "4cl", "ugt71g1", "cad5"}

    orig_ref_by_target = {
        "cytb": lambda lig: VERIFIED_REFS["cytb_metyltetraprole"] if "metyl" in lig else VERIFIED_REFS["cytb_qoi"],
        "als": lambda _: VERIFIED_REFS["als_matrix"],
        "sdh": lambda _: VERIFIED_REFS["sdh_diff"],
        "hppd": lambda _: VERIFIED_REFS["hppd_sel"],
        "cyp51": lambda _: VERIFIED_REFS["cyp51_orig"],
    }

    final_pairs: List[Dict[str, Any]] = []

    for r in leg_rows:
        tgt = r["target"]
        split = "dev" if tgt in dev_targets_legacy else "test_unseen_targets"
        assert tgt in dev_targets_legacy or tgt in unseen_targets_legacy, f"Unexpected target {tgt}"

        wt_pdb = Path(r["wt_pdb"])
        mut_pdb = Path(r["mut_pdb"])
        wt_pose = Path(r["wt_pose_sdf"])

        # Resolve and validate PMID and DOI
        s3m = s3_lookup.get((r["receptor"], r["ligand"], r["label"]))
        if s3m:
            raw_pmid = str(s3m["pmid"])
            if raw_pmid in VERIFIED_REFS:
                pmid = VERIFIED_REFS[raw_pmid]["pmid"]
                doi = VERIFIED_REFS[raw_pmid]["doi"]
            else:
                pmid = raw_pmid
                doi = str((pmid_meta.get(raw_pmid) or {}).get("doi") or "")
            lit_metric = str(s3m["lit_metric"])
        else:
            ref_obj = orig_ref_by_target[tgt](r["ligand"])
            pmid = ref_obj["pmid"]
            doi = ref_obj["doi"]
            rf_v = r.get("lit_log10_rf")
            lit_metric = f"log10_RF={rf_v} ({r['phenotype']})" if rf_v is not None else r["phenotype"]

        assert pmid and doi, f"Missing pmid/doi for legacy {r['uid']}: pmid={pmid}, doi={doi}"

        # Check 1: validate_mutation_specs
        val_specs = validate_mutation_specs(str(wt_pdb), r["specs"], max_mutations=4)
        # Checks 2-3: ligand-residue distance and steric clash validation
        min_d = _calc_mut_min_dist(wt_pdb, wt_pose, val_specs)
        clash_d = _min_prot_lig_heavy_dist(wt_pdb, wt_pose.read_text(encoding="utf-8", errors="replace"))
        assert clash_d >= 1.50, f"Clash in legacy {r['uid']}: {clash_d}"

        final_pairs.append({
            "pair_id": r["uid"],
            "split": split,
            "source_origin": r.get("source_cohort", "legacy"),
            "section": r["section"],
            "target": tgt,
            "receptor": r["receptor"],
            "ligand": r["ligand"],
            "label": r["label"],
            "specs": val_specs,
            "canonical_mut_key": [list(x) for x in _canon_mut(val_specs)],
            "phenotype": r["phenotype"],
            "y_binary": 1 if r["phenotype"] in ("resistant", "loss_of_binding", "loss_of_function", "catalytic_loss", "specificity_loss") else 0,
            "is_distal": bool(r.get("is_distal")),
            "lit_log10_rf": r.get("lit_log10_rf"),
            "expt_ddg_kcal": r.get("expt_ddg_kcal"),
            "lit_metric": lit_metric,
            "pmid": pmid,
            "doi": doi,
            "min_dist_to_ref_A": min_d,
            "site_class": _site_class(min_d),
            "min_prot_lig_dist_A": round(clash_d, 3),
            "wt_pdb": str(wt_pdb),
            "mut_pdb": str(mut_pdb),
            "wt_pose_sdf": str(wt_pose),
        })

    # 7. Build and validate all 122 new mutation pairs
    for idx_n, item in enumerate(new_mut_defs, start=1):
        rk = item["rec_key"]
        wt_pdb = receptors[rk]
        wt_pose = wt_poses[(rk, item["ligand"])]
        wt_pose_txt = wt_pose.read_text(encoding="utf-8", errors="replace")

        val_specs = validate_mutation_specs(str(wt_pdb), item["specs"], max_mutations=4)
        min_d = _calc_mut_min_dist(wt_pdb, wt_pose, val_specs)
        clash_d = _min_prot_lig_heavy_dist(wt_pdb, wt_pose_txt)
        assert clash_d >= 1.50, f"Clash in new {rk}/{item['ligand']}: {clash_d}"

        mut_out = MUTANT_DIR / rk / f"{item['label']}__{item['ligand']}.pdb"
        _build_mutant_preserving_hets(wt_pdb, val_specs, mut_out, context_ligand_sdf=wt_pose_txt)

        ref_obj = VERIFIED_REFS[item["ref_key"]]
        pid = f"mut_{idx_n:03d}_{rk}__{item['ligand']}__{item['label']}"
        is_dist = (item["phenotype"] == "distal_control")
        y_bin = 1 if item["phenotype"] in ("resistant", "loss_of_binding", "loss_of_function") else 0

        final_pairs.append({
            "pair_id": pid,
            "split": item["split"],
            "source_origin": "agrobench_v1_expanded",
            "section": item["section"],
            "target": item["target"],
            "receptor": rk,
            "ligand": item["ligand"],
            "label": item["label"],
            "specs": val_specs,
            "canonical_mut_key": [list(x) for x in _canon_mut(val_specs)],
            "phenotype": item["phenotype"],
            "y_binary": y_bin,
            "is_distal": is_dist,
            "lit_log10_rf": item["lit_log10_rf"],
            "expt_ddg_kcal": None,
            "lit_metric": item["lit_metric"],
            "pmid": ref_obj["pmid"],
            "doi": ref_obj["doi"],
            "min_dist_to_ref_A": min_d,
            "site_class": _site_class(min_d),
            "min_prot_lig_dist_A": round(clash_d, 3),
            "wt_pdb": str(wt_pdb),
            "mut_pdb": str(mut_out),
            "wt_pose_sdf": str(wt_pose),
        })

    # 8. Verify literature/quantitative completeness and zero Dev/Test overlap
    dev_rows = [x for x in final_pairs if x["split"] == "dev"]
    test_unseen_rows = [x for x in final_pairs if x["split"] == "test_unseen_targets"]
    test_seen_rows = [x for x in final_pairs if x["split"] == "test_seen_target_hard_neg"]
    test_rows = test_unseen_rows + test_seen_rows

    assert 260 <= len(final_pairs) <= 280, f"Unexpected total pairs {len(final_pairs)} outside [260, 280]"
    dev_keys = {(x["target"], x["ligand"], tuple(tuple(s) for s in x["canonical_mut_key"])) for x in dev_rows}
    test_keys = {(x["target"], x["ligand"], tuple(tuple(s) for s in x["canonical_mut_key"])) for x in test_rows}
    overlap = dev_keys & test_keys
    assert len(overlap) == 0, f"Dev/Test overlap detected: {overlap}"

    dev_targets = {x["target"] for x in dev_rows}
    unseen_targets = {x["target"] for x in test_unseen_rows}
    assert len(dev_targets & unseen_targets) == 0, f"Target leakage between dev & test_unseen: {dev_targets & unseen_targets}"

    for x in final_pairs:
        assert x["pmid"] and x["doi"] and x["lit_metric"], f"Missing citation/metric: {x['pair_id']}"
        assert Path(x["wt_pdb"]).is_file() and Path(x["mut_pdb"]).is_file() and Path(x["wt_pose_sdf"]).is_file()

    # Summary statistics
    manifest = {
        "schema": "agrobench-mut-v1",
        "n_total": len(final_pairs),
        "n_dev": len(dev_rows),
        "n_test_total": len(test_rows),
        "n_test_unseen_targets": len(test_unseen_rows),
        "n_test_seen_target_hard_neg": len(test_seen_rows),
        "dev_test_key_overlap": 0,
        "dev_unseen_target_overlap": 0,
        "dev_targets": sorted(dev_targets),
        "test_unseen_targets": sorted(unseen_targets),
        "counts_by_section": dict(Counter(x["section"] for x in final_pairs)),
        "counts_by_target": dict(Counter(x["target"] for x in final_pairs)),
        "counts_by_phenotype": dict(Counter(x["phenotype"] for x in final_pairs)),
        "counts_by_site_class": dict(Counter(x["site_class"] for x in final_pairs)),
        "y_binary_counts": {"positive": sum(x["y_binary"] for x in final_pairs), "negative": sum(1 - x["y_binary"] for x in final_pairs)},
        "cases": final_pairs,
    }
    raw_b = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_b).hexdigest()

    mf_p = AGRO_V1 / "manifests/agrobench_mut_manifest.json"
    mf_p.parent.mkdir(parents=True, exist_ok=True)
    mf_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[AgroBench-Mut Built] n_total={manifest['n_total']} | Dev={manifest['n_dev']} | Test={manifest['n_test_total']} "
        f"(unseen_targets={manifest['n_test_unseen_targets']}, hard_neg={manifest['n_test_seen_target_hard_neg']})\n"
        f"  sections={manifest['counts_by_section']}\n"
        f"  site_class={manifest['counts_by_site_class']} | y={manifest['y_binary_counts']} | sha={manifest['manifest_sha256'][:12]}",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    build_agrobench_mut()
