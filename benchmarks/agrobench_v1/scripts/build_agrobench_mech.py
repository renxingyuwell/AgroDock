#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the AgroBench-Mech v1.0 benchmark (68 mechanistic test cases across four pillars)."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.preparation.agro_microstate import (  # noqa: E402
    audit_and_enumerate_stereoisomers,
    enumerate_agro_microstates,
)
from eval_helpers import _prepare_matched_wt_preserving_hets  # noqa: E402

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
MECH_DIR = AGRO_V1 / "mech"
REC_DIR = MECH_DIR / "receptors"
LIG_DIR = MECH_DIR / "ligands"
INVENTORY_PATH = AGRO_V1 / "raw_pdb_inventory.json"
CACHE_PATH = AGRO_V1 / "verified_lit_and_pdb_cache.json"

MECH_REFS: Dict[str, Dict[str, str]] = {
    "nachr_sel": {"pmid": "18338186", "doi": "10.1007/s10158-008-0069-3"},
    "nachr_loopd": {"pmid": "19053239", "doi": "10.1021/ar800131p"},
    "varenicline_sel": {"pmid": "22553201", "doi": "10.1074/jbc.M112.360347"},
    "ache_4ey7": {"pmid": "23035744", "doi": "10.1021/jm300871x"},
    "ache_6ary": {"pmid": "29276037", "doi": "10.1016/j.str.2017.11.021"},
    "ache_6xyu": {"pmid": "32155891", "doi": "10.3390/molecules25051198"},
    "cyp51_hum": {"pmid": "20149798", "doi": "10.1016/j.jmb.2010.01.075"},
    "hppd_sel": {"pmid": "15301540", "doi": "10.1021/bi049323o"},
    "hppd_hum": {"pmid": "43021140", "doi": "10.1186/s12887-026-07436-8"},
    "gaba_6huj": {"pmid": "30602790", "doi": "10.1038/s41586-018-0832-5"},
    "accase_rs": {"pmid": "43044561", "doi": "10.1016/j.chroma.2026.467613"},
    "als_imazaquin": {"pmid": "16407096", "doi": "10.1073/pnas.0508701103"},
    "tebu_chiral": {"pmid": "42805083", "doi": "10.1016/j.jhazmat.2026.143729"},
    "aba_chiral": {"pmid": "19898494", "doi": "10.1038/nature08591"},
    "op_cov": {"pmid": "42628861", "doi": "10.1016/j.cbpc.2026.110657"},
    "jhe_2fj0": {"pmid": "16526094", "doi": "10.1021/bi0521644"},
    "est6_5thm": {"pmid": "28393888", "doi": "10.1038/srep46188"},
    "gst_1bye": {"pmid": "9417936", "doi": "10.1006/jmbi.1997.1401"},
    "cyp_pyreth": {"pmid": "29779438", "doi": "10.1080/00498254.2018.1474283"},
    "prochloraz_cyp": {"pmid": "26784738", "doi": "10.1016/j.aquatox.2015.12.007"},
    "cyp51_af": {"pmid": "26269599", "doi": "10.1074/jbc.M115.677310"},
}

MECH_SMILES: Dict[str, str] = {
    "imidacloprid": "O=[N+]([O-])/N=C1\\NCCN1Cc1ccc(Cl)nc1",
    "thiamethoxam": "CN1COCN(Cc2cnc(Cl)s2)C1=N[N+](=O)[O-]",
    "flupyradifurone": "O=C1OCC(=C1)N(CC(F)F)Cc1ccc(Cl)nc1",
    "thiacloprid": "N#C/N=C1\\SCCN1Cc1ccc(Cl)nc1",
    "nicotine": "CN1CCC[C@H]1c1cccnc1",
    "varenicline": "c1ccc2nc3c(nc2c1)C[C@@H]1CNC[C@H]3C1",
    "i40": "Ic1cccc(CNc2c3c(nc4ccccc24)CCCC3)c1",
    "760": "c1ccc(CNc2c3c(nc4ccccc24)CCCC3)cc1",
    "bt7": "CCC(CC)n1cc([C@H](O)C(F)F)cn1",
    "donepezil": "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",
    "galantamine": "COc1ccc2c3c1O[C@H]1C[C@@H](O)C=C[C@@]31CCN(C)C2",
    "paraoxon": "CCOP(=O)(OCC)Oc1ccc([N+](=O)[O-])cc1",
    "dichlorvos": "COP(=O)(OC)OC=C(Cl)Cl",
    "malaoxon": "CCOC(=O)CC(SP(=O)(OC)OC)C(=O)OC",
    "carbaryl": "CNC(=O)Oc1cccc2ccccc12",
    "carbofuran": "CNC(=O)Oc1cccc2c1OC(C)(C)C2",
    "methomyl": "CNC(=O)O/N=C(\\C)SC",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "voriconazole": "C[C@@H](c1ncncc1F)[C@](O)(Cn1cncn1)c1ccc(F)cc1F",
    "voriconazole_enantiomer": "C[C@H](c1ncncc1F)[C@@](O)(Cn1cncn1)c1ccc(F)cc1F",
    "tebuconazole_R": "CC(C)(C)[C@](O)(CCc1ccc(Cl)cc1)Cn1cncn1",
    "tebuconazole_S": "CC(C)(C)[C@@](O)(CCc1ccc(Cl)cc1)Cn1cncn1",
    "prothioconazole_desthio_R": "O[C@](Cc1ccccc1Cl)(Cn1cncn1)C1(Cl)CC1",
    "prothioconazole_desthio_S": "O[C@@](Cc1ccccc1Cl)(Cn1cncn1)C1(Cl)CC1",
    "epoxiconazole": "Fc1ccc([C@]2(Cn3cncn3)O[C@H]2c2ccccc2Cl)cc1",
    "ketoconazole": "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1",
    "prochloraz": "CCCN(CCOc1c(Cl)cc(Cl)cc1Cl)C(=O)n1ccnc1",
    "propiconazole": "CCC[C@H]1CO[C@@](Cn2cncn2)(c2ccc(Cl)cc2Cl)O1",
    "mesotrione": "CS(=O)(=O)c1ccc(C(=O)C2C(=O)CCCC2=O)c([N+](=O)[O-])c1",
    "sulcotrione": "CS(=O)(=O)c1ccc(C(=O)C2C(=O)CCCC2=O)c(Cl)c1",
    "tembotrione": "CS(=O)(=O)c1c(C(=O)C2C(=O)CCCC2=O)ccc(Cl)c1COCC(F)(F)F",
    "nitisinone": "O=C1CCCC(=O)C1C(=O)c1ccc(C(F)(F)F)cc1[N+](=O)[O-]",
    "fipronil": "N#Cc1c(N)nc(-c2cc(Cl)cc(Cl)c2Cl)n1[S](=O)C(F)(F)F",
    "diclofop_acid_R": "C[C@@H](Oc1ccc(Oc2ccc(Cl)cc2Cl)cc1)C(=O)O",
    "diclofop_acid_S": "C[C@H](Oc1ccc(Oc2ccc(Cl)cc2Cl)cc1)C(=O)O",
    "haloxyfop_acid_R": "C[C@@H](Oc1ccc(Oc2ncc(C(F)(F)F)cc2Cl)cc1)C(=O)O",
    "haloxyfop_acid_S": "C[C@H](Oc1ccc(Oc2ncc(C(F)(F)F)cc2Cl)cc1)C(=O)O",
    "imazaquin_R": "CC(C)[C@@]1(C)N=C(c2cc3ccccc3nc2C(=O)O)NC1=O",
    "imazaquin_S": "CC(C)[C@]1(C)N=C(c2cc3ccccc3nc2C(=O)O)NC1=O",
    "tepraloxydim": "CC/C(=N\\OC/C=C/Cl)C1=C(O)CC(C2CCOCC2)CC1=O",
    "pinoxaden": "CCc1cc(C)cc(C=C)c1C1=C(O)N2CCOCCN2C1=O",
    "glyphosate": "O=C(O)CNC[P](=O)(O)O",
    "glufosinate": "C[P](=O)(O)CC[C@H](N)C(=O)O",
    "aba_S_active": "CC1=CC(=O)CC(C)(C)[C@@]1(O)/C=C/C(C)=C\\C(=O)O",
    "aba_R_inactive": "CC1=CC(=O)CC(C)(C)[C@]1(O)/C=C/C(C)=C\\C(=O)O",
    "ja_ile_active": "CC/C=C\\C[C@H]1[C@@H](CC(=O)N[C@@H]([C@@H](C)CC)C(=O)O)CCC1=O",
    "ja_ile_epimer": "CC/C=C\\C[C@@H]1[C@H](CC(=O)N[C@@H]([C@@H](C)CC)C(=O)O)CCC1=O",
    "deltamethrin_active": "CC1(C)[C@@H](C=C(Br)Br)[C@H]1C(=O)O[C@H](C#N)c1cccc(Oc2ccccc2)c1",
    "deltamethrin_inactive": "CC1(C)[C@H](C=C(Br)Br)[C@@H]1C(=O)O[C@@H](C#N)c1cccc(Oc2ccccc2)c1",
    "permethrin_active": "CC1(C)[C@@H](C=C(Cl)Cl)[C@H]1C(=O)OCc1cccc(Oc2ccccc2)c1",
    "permethrin_inactive": "CC1(C)[C@H](C=C(Cl)Cl)[C@@H]1C(=O)OCc1cccc(Oc2ccccc2)c1",
    "chlortoluron": "Cc1ccc(NC(=O)N(C)C)cc1Cl",
    "piperonyl_butoxide": "CCCCOCCOCCOCc1cc2c(cc1CCC)OCO2",
    "diclofenac": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "atrazine": "CCNc1nc(NC(C)C)nc(Cl)n1",
    "acetochlor": "CCc1cccc(C)c1N(COCC)C(=O)CCl",
    "metolachlor": "CCc1cccc(C)c1N(C(C)COC)C(=O)CCl",
    "cdnb": "O=[N+]([O-])c1ccc(Cl)c([N+](=O)[O-])c1",
}


def _assert_cip(name: str, smi: str, expected_rs: List[Tuple[int, str]]) -> None:
    m = Chem.MolFromSmiles(smi)
    assert m is not None, f"Invalid SMILES for {name}: {smi}"
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    got = Chem.FindMolChiralCenters(m, includeUnassigned=True)
    assert got == expected_rs, f"CIP mismatch for {name}: expected {expected_rs}, got {got}"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _resolve_raw(pid: str, inv: Dict[str, Any]) -> Path:
    if pid in inv and Path(str(inv[pid].get("path") or "")).is_file():
        return Path(inv[pid]["path"])
    for ext in (".pdb", ".cif"):
        c = AGRO_V1 / "raw_pdbs" / f"{pid}{ext}"
        if c.is_file():
            return c
    raise FileNotFoundError(pid)


def _extract_clean_rec(
    raw_p: Path,
    keep_chains: Tuple[str, ...],
    keep_hets: Tuple[str, ...],
    res_range: Optional[Dict[str, Tuple[int, int]]],
    out_pdb: Path,
    *,
    allow_covalent_res: Optional[Tuple[str, ...]] = None,
) -> Path:
    if out_pdb.is_file() and out_pdb.stat().st_size > 200:
        return out_pdb
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    st = gemmi.read_structure(str(raw_p))
    ost = gemmi.Structure(); ost.cell = st.cell
    om = gemmi.Model("1")
    keep_c = set(keep_chains); keep_h = set(keep_hets)
    cov_set = set(allow_covalent_res or ())
    for ch in st[0]:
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
                    r2.name = "MET"; r2.het_flag = "A"
                    for a in r2:
                        if a.name.strip() == "SE":
                            a.name = "SD"; a.element = gemmi.Element("S")
                for i in range(len(r2) - 1, -1, -1):
                    if r2[i].altloc not in ("\0", " ", "A"):
                        del r2[i]
                    else:
                        r2[i].altloc = "\0"
                nc.add_residue(r2)
            elif rn in keep_h or rn in cov_set:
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
    if cov_set:
        out_pdb.write_text(ost.make_pdb_string(), encoding="utf-8")
    else:
        raw_tmp = out_pdb.with_name(out_pdb.stem + "_raw.pdb")
        raw_tmp.write_text(ost.make_pdb_string(), encoding="utf-8")
        _prepare_matched_wt_preserving_hets(raw_tmp, out_pdb)
    return out_pdb


def _lig_center(raw_p: Path, lig_code: str, ch_name: Optional[str] = None) -> List[float]:
    st = gemmi.read_structure(str(raw_p))
    for ch in st[0]:
        if ch_name and ch.name != ch_name:
            continue
        for r in ch:
            if r.name.strip().upper() == lig_code.upper():
                pts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name.upper() != "H"], dtype=float)
                if len(pts) >= (1 if lig_code.upper() in ("CO", "FE", "ZN", "MN", "MG") else 4):
                    return pts.mean(0).round(3).tolist()
    raise RuntimeError(f"Center ligand {lig_code} missing in {raw_p.name}")


def _write_3d_sdf(tag: str, smiles: str, out_sdf: Path) -> Path:
    if out_sdf.is_file() and out_sdf.stat().st_size > 80:
        return out_sdf
    m = Chem.MolFromSmiles(smiles)
    assert m is not None, f"Invalid SMILES for {tag}: {smiles}"
    Chem.SanitizeMol(m)
    mh = Chem.AddHs(m)
    p = AllChem.ETKDGv3(); p.randomSeed = 20261123
    rc = AllChem.EmbedMolecule(mh, p)
    if rc != 0:
        p.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mh, p)
    assert rc == 0 and mh.GetNumConformers() > 0, f"ETKDG failed for {tag}"
    try:
        if AllChem.MMFFHasAllMoleculeParams(mh):
            AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    except Exception:
        pass
    out_m = Chem.RemoveHs(mh)
    out_m.SetProp("_Name", tag)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    w = Chem.SDWriter(str(out_sdf)); w.write(out_m); w.close()
    return out_sdf


def _verify_residue_exists(pdb_p: Path, ch: str, resnum: int, expected_name: str) -> None:
    st = gemmi.read_structure(str(pdb_p))
    r = next((x for x in st[0][ch] if x.seqid.num == resnum), None)
    assert r is not None and r.name.strip().upper() == expected_name.upper(), (
        f"Missing anchor residue {ch}:{resnum} {expected_name} in {pdb_p.name}: got {r.name if r else None}"
    )


def build_agrobench_mech() -> Dict[str, Any]:
    MECH_DIR.mkdir(parents=True, exist_ok=True)
    inv = json.loads(INVENTORY_PATH.read_text())["inventory"]

    # 1. Prepare canonical receptors preserving residue numbering and cofactors
    rec_specs = {
        "achbp_2zju": ("2ZJU", ("A", "B"), (), None),
        "achbp_3c79": ("3C79", ("A", "E"), (), None),
        "nachr_5kxi": ("5KXI", ("A", "B"), (), {"A": (8, 215), "B": (1, 215)}),
        "dmache_6xyu": ("6XYU", ("A",), (), None),
        "agache_5x61B": ("5X61", ("B",), (), None),
        "huache_4ey7": ("4EY7", ("A",), (), None),
        "cyp51_4uym": ("4UYM", ("A",), ("HEM",), None),
        "hucyp51_3ld6": ("3LD6", ("A",), ("HEM",), None),
        "hppd_5ywg": ("5YWG", ("A",), ("CO",), None),
        "huhppd_3isq": ("3ISQ", ("A",), ("CO",), None),
        "gaba_6huj": ("6HUJ", ("A", "B", "C", "D", "E"), (), {c: (240, 275) for c in "ABCDE"}),
        "gaba_6hup": ("6HUP", ("A", "B", "C", "D", "E"), (), {c: (240, 275) for c in "ABCDE"}),
        "accase_1uyr": ("1UYR", ("A", "B"), (), None),
        "accase_1uys": ("1UYS", ("B", "C"), (), None),
        "accase_3k8x": ("3K8X", ("B", "C"), (), None),
        "accase_3pgq": ("3PGQ", ("B", "C"), (), None),
        "epsps_1g6s": ("1G6S", ("A",), ("S3P",), None),
        "vgsc_6j8i": ("6J8I", ("A",), (), {"A": (830, 985)}),
        "pyr1_3qn1": ("3QN1", ("A", "B"), ("MN",), None),
        "coi1_3ogm": ("3OGM", ("B", "Q"), ("IHP",), None),
        "cyp3a4_1tqn": ("1TQN", ("A",), ("HEM",), None),
        "cyp2c9_1og5": ("1OG5", ("A",), ("HEC",), None),
        "zmgst1_1bye": ("1BYE", ("A",), (), None),
        "atgstf2_1gnw": ("1GNW", ("A",), ("GTX",), None),
        "als_1z8n": ("1Z8N", ("A",), ("MG", "FAD", "TPP"), None),
        "jhe_2fj0": ("2FJ0", ("A",), (), None),
        "est6_5thm": ("5THM", ("A",), (), None),
    }
    receptors: Dict[str, Path] = {}
    for rk, (pid, chs, hets, rr) in rec_specs.items():
        receptors[rk] = _extract_clean_rec(_resolve_raw(pid, inv), chs, hets, rr, REC_DIR / f"{rk}.pdb")
    # 5YDJ covalent crystal reference preserving residue A:360 SEB
    receptors["agache_5ydj_cov"] = _extract_clean_rec(
        _resolve_raw("5YDJ", inv), ("A",), (), None, REC_DIR / "agache_5ydj_cov.pdb", allow_covalent_res=("SEB",),
    )

    centers: Dict[str, List[float]] = {
        "achbp_2zju": _lig_center(_resolve_raw("2ZJU", inv), "IM4", "A"),
        "achbp_3c79": _lig_center(_resolve_raw("3C79", inv), "IM4", "A"),
        "nachr_5kxi": _lig_center(_resolve_raw("5KXI", inv), "NCT", "A"),
        "dmache_6xyu": _lig_center(_resolve_raw("6XYU", inv), "I40", "A"),
        "agache_5x61B": _lig_center(_resolve_raw("5YDJ", inv), "SEB", "A"),  # 5X61/5YDJ AgAChE active site
        "huache_4ey7": _lig_center(_resolve_raw("4EY7", inv), "E20", "A"),
        "cyp51_4uym": _lig_center(_resolve_raw("4UYM", inv), "VOR", "A"),
        "hucyp51_3ld6": _lig_center(_resolve_raw("3LD6", inv), "KKK", "A"),
        "hppd_5ywg": _lig_center(_resolve_raw("5YWG", inv), "92L", "A"),
        "huhppd_3isq": _lig_center(_resolve_raw("3ISQ", inv), "CO", "A"),
        "gaba_6huj": [138.95, 135.91, 106.62],
        "gaba_6hup": [134.259, 135.757, 158.352],  # 6HUP mammalian M2 pentamer pore center
        "accase_1uyr": _lig_center(_resolve_raw("1UYR", inv), "D1L", "A"),
        "accase_1uys": _lig_center(_resolve_raw("1UYS", inv), "H1L", "B"),
        "accase_3k8x": _lig_center(_resolve_raw("3K8X", inv), "B89", "B"),
        "accase_3pgq": _lig_center(_resolve_raw("3PGQ", inv), "GY3", "B"),
        "epsps_1g6s": _lig_center(_resolve_raw("1G6S", inv), "GPJ", "A"),
        "vgsc_6j8i": [138.95, 136.50, 114.73],
        "pyr1_3qn1": _lig_center(_resolve_raw("3QN1", inv), "A8S", "A"),
        "coi1_3ogm": _lig_center(_resolve_raw("3OGM", inv), "OGK", "B"),
        "cyp3a4_1tqn": [-20.16, -21.93, -10.62],
        "cyp2c9_1og5": _lig_center(_resolve_raw("1OG5", inv), "SWF", "A"),
        "zmgst1_1bye": _lig_center(_resolve_raw("1BYE", inv), "ATA", "A"),
        "atgstf2_1gnw": _lig_center(_resolve_raw("1GNW", inv), "GTX", "A"),
        "als_1z8n": _lig_center(_resolve_raw("1Z8N", inv), "1IQ", "A"),
        "jhe_2fj0": _lig_center(_resolve_raw("2FJ0", inv), "TFC", "A"),
        "est6_5thm": [17.148, 30.843, 21.064],
        "agache_5ydj_cov": _lig_center(_resolve_raw("5YDJ", inv), "SEB", "A"),
    }
    # Align 6ARY onto AgAChE 5X61B to determine the pocket center
    if str(AGRO_V1 / "scripts") not in sys.path:
        sys.path.insert(0, str(AGRO_V1 / "scripts"))
    from build_agrobench_mut import _map_bt7_6ary_to_5x61b
    centers["agache_5x61B"] = _map_bt7_6ary_to_5x61b(inv)

    # Verify key catalytic and covalent anchor residues
    _verify_residue_exists(receptors["dmache_6xyu"], "A", 238, "SER")
    _verify_residue_exists(receptors["huache_4ey7"], "A", 203, "SER")
    _verify_residue_exists(receptors["agache_5x61B"], "B", 360, "SER")
    _verify_residue_exists(receptors["agache_5ydj_cov"], "A", 360, "SEB")
    _verify_residue_exists(receptors["jhe_2fj0"], "A", 226, "SER")
    _verify_residue_exists(receptors["est6_5thm"], "A", 188, "SER")

    # Verify CIP stereochemistry of all chiral ligands
    cip_checks = {
        "diclofop_acid_R": [(1, "R")],
        "diclofop_acid_S": [(1, "S")],
        "haloxyfop_acid_R": [(1, "R")],
        "haloxyfop_acid_S": [(1, "S")],
        "tebuconazole_R": [(4, "R")],
        "tebuconazole_S": [(4, "S")],
        "prothioconazole_desthio_R": [(1, "R")],
        "prothioconazole_desthio_S": [(1, "S")],
        "imazaquin_R": [(3, "R")],
        "imazaquin_S": [(3, "S")],
        "aba_S_active": [(9, "S")],
        "aba_R_inactive": [(9, "R")],
        "voriconazole": [(1, "S"), (9, "R")],
        "voriconazole_enantiomer": [(1, "R"), (9, "S")],
        "deltamethrin_active": [(3, "R"), (8, "R"), (12, "S")],
        "deltamethrin_inactive": [(3, "S"), (8, "S"), (12, "R")],
        "permethrin_active": [(3, "R"), (8, "R")],
        "permethrin_inactive": [(3, "S"), (8, "S")],
        "ja_ile_active": [(5, "S"), (6, "R"), (11, "S"), (12, "S")],
        "ja_ile_epimer": [(5, "R"), (6, "S"), (11, "S"), (12, "S")],
    }
    for cname, exp_rs in cip_checks.items():
        _assert_cip(cname, MECH_SMILES[cname], exp_rs)

    cases: List[Dict[str, Any]] = []

    def _emit_start(tag: str, smi: str) -> Path:
        return _write_3d_sdf(tag, smi, LIG_DIR / f"{tag}.sdf")

    # ==========================================================================
    # Pillar 1: Mech-1 Selectivity (18 cross-species pairs: 12 target-selective + 6 negative controls)
    # ==========================================================================
    m1_defs = [
        ("m1_01_achbp2zju_vs_5kxi_imidacloprid", "achbp_2zju", "nachr_5kxi", "imidacloprid", "target_preferred", "nachr_sel", "Neonicotinoid >100x selective for insect nAChR over human a4b2"),
        ("m1_02_achbp2zju_vs_5kxi_thiamethoxam", "achbp_2zju", "nachr_5kxi", "thiamethoxam", "target_preferred", "nachr_loopd", "Thiamethoxam selective for insect Loop-D cationic pocket"),
        ("m1_03_achbp2zju_vs_5kxi_flupyradifurone", "achbp_2zju", "nachr_5kxi", "flupyradifurone", "target_preferred", "nachr_loopd", "Butenolide flupyradifurone exhibits high bee/mammal safety ratio"),
        ("m1_04_achbp2zju_vs_5kxi_thiacloprid", "achbp_2zju", "nachr_5kxi", "thiacloprid", "target_preferred", "nachr_loopd", "Cyanoamidine thiacloprid selective over mammalian nAChR"),
        ("m1_05_dmache_vs_4ey7_i40", "dmache_6xyu", "huache_4ey7", "i40", "target_preferred", "ache_6xyu", "Insect AChE peripheral-site binder vs human AChE"),
        ("m1_06_agache_vs_4ey7_carbaryl", "agache_5x61B", "huache_4ey7", "carbaryl", "target_preferred", "ache_6ary", "Carbamate insecticide preference AgAChE vs Hs AChE"),
        ("m1_07_cyp51_vs_3ld6_tebuconazole", "cyp51_4uym", "hucyp51_3ld6", "tebuconazole_R", "target_preferred", "cyp51_hum", "Agricultural triazole (R)-tebuconazole selective for fungal CYP51"),
        ("m1_08_cyp51_vs_3ld6_prothio_desthio", "cyp51_4uym", "hucyp51_3ld6", "prothioconazole_desthio_R", "target_preferred", "cyp51_hum", "Prothioconazole active (R)-desthio metabolite fungal selectivity"),
        ("m1_09_cyp51_vs_3ld6_epoxiconazole", "cyp51_4uym", "hucyp51_3ld6", "epoxiconazole", "target_preferred", "cyp51_hum", "Agricultural azole epoxiconazole selective for fungal CYP51"),
        ("m1_10_hppd_vs_3isq_mesotrione", "hppd_5ywg", "huhppd_3isq", "mesotrione", "target_preferred", "hppd_sel", "Plant HPPD triketone selectivity vs human HPPD"),
        ("m1_11_hppd_vs_3isq_sulcotrione", "hppd_5ywg", "huhppd_3isq", "sulcotrione", "target_preferred", "hppd_hum", "Plant HPPD sulcotrione differential selectivity"),
        ("m1_12_gaba_vs_6hup_fipronil", "gaba_6huj", "gaba_6hup", "fipronil", "target_preferred", "gaba_6huj", "Fipronil preference for insect Rdl vs mammalian a1b3g2 GABA-R"),
        # 6 negative/non-selective control pairs across four target families
        ("m1_13_achbp2zju_vs_5kxi_nicotine_ctrl", "achbp_2zju", "nachr_5kxi", "nicotine", "nontarget_or_nonselective", "nachr_loopd", "Mammal control: nicotine binds human a4b2 strongly"),
        ("m1_14_achbp2zju_vs_5kxi_varenicline_ctrl", "achbp_2zju", "nachr_5kxi", "varenicline", "nontarget_or_nonselective", "varenicline_sel", "Mammal control: varenicline partial agonist selective for human a4b2"),
        ("m1_15_dmache_vs_4ey7_donepezil_ctrl", "dmache_6xyu", "huache_4ey7", "donepezil", "nontarget_or_nonselective", "ache_4ey7", "Mammal control: Alzheimer drug donepezil prefers human AChE 4EY7"),
        ("m1_16_agache_vs_4ey7_galantamine_ctrl", "agache_5x61B", "huache_4ey7", "galantamine", "nontarget_or_nonselective", "ache_4ey7", "Mammal control: human AChE inhibitor galantamine"),
        ("m1_17_cyp51_vs_3ld6_ketoconazole_ctrl", "cyp51_4uym", "hucyp51_3ld6", "ketoconazole", "nontarget_or_nonselective", "cyp51_hum", "Mammal off-target control: ketoconazole inhibits human CYP51/CYPs"),
        ("m1_18_hppd_vs_3isq_nitisinone_ctrl", "hppd_5ywg", "huhppd_3isq", "nitisinone", "nontarget_or_nonselective", "hppd_hum", "Mammal control: clinical human HPPD inhibitor NTBC/nitisinone"),
    ]
    for cid, rt, rn, lid, exp, rk_ref, desc in m1_defs:
        smi = MECH_SMILES[lid]
        ms = enumerate_agro_microstates(smi, ph=7.4, pocket_has_metal=("hppd" in rt or "cyp51" in rt))
        use_smi = ms.get("primary_smiles") or smi
        sdf_p = _emit_start(f"{cid}__{lid}", use_smi)
        ref = MECH_REFS[rk_ref]
        cases.append({
            "case_id": cid, "pillar": "Mech-1_Selectivity", "subtype": "cross_species_pair",
            "target_receptor": str(receptors[rt]), "target_center": centers[rt],
            "nontarget_receptor": str(receptors[rn]), "nontarget_center": centers[rn],
            "ligand_id": lid, "smiles": use_smi, "start_sdf": str(sdf_p),
            "expected_outcome": exp, "rationale": desc, "pmid": ref["pmid"], "doi": ref["doi"],
        })

    # ==========================================================================
    # Pillar 2: Mech-2 Microstate & Stereoselectivity (8 microstate + 10 chiral pairs)
    # ==========================================================================
    m2_micro_defs = [
        ("m2_01_hppd_mesotrione_enolate_vs_neutral", "hppd_5ywg", "mesotrione", True, "hppd_sel", "Triketone enolate anion enables bidentate Co2+/Fe2+ chelation"),
        ("m2_02_hppd_sulcotrione_enolate_vs_neutral", "hppd_5ywg", "sulcotrione", True, "hppd_sel", "Sulcotrione enolate state required for HPPD metal lock"),
        ("m2_03_hppd_tembotrione_enolate_vs_neutral", "hppd_5ywg", "tembotrione", True, "hppd_sel", "Tembotrione pH 7.4 enolate tautomer drives bidentate coordination"),
        ("m2_04_accase_diclofop_carboxylate_vs_neutral", "accase_1uyr", "diclofop_acid_R", False, "accase_rs", "Active (R)-diclofop carboxylate salt-bridges ACCase dimer interface"),
        ("m2_05_accase_tepraloxydim_enolate_vs_neutral", "accase_3k8x", "tepraloxydim", False, "accase_rs", "CHD enolate forms critical ACCase backbone H-bonds"),
        ("m2_06_accase_pinoxaden_enolate_vs_neutral", "accase_3pgq", "pinoxaden", False, "accase_rs", "Phenylpyrazoline DEN enolate mimics acyl-CoA transition state"),
        ("m2_07_epsps_glyphosate_anion_vs_neutral", "epsps_1g6s", "glyphosate", False, "nachr_loopd", "pH 7.4 poly-anionic glyphosate engages K22/R124/K340"),
        ("m2_08_nachr_nicotine_cation_vs_neutral", "achbp_2zju", "nicotine", False, "nachr_loopd", "Protonated pyrrolidinium cation engages aromatic cation-pi box"),
    ]
    for cid, rec_k, lid, has_m, rk_ref, desc in m2_micro_defs:
        neut_smi = MECH_SMILES[lid]
        ms = enumerate_agro_microstates(neut_smi, ph=7.4, pocket_has_metal=has_m)
        act_smi = ms.get("primary_smiles") or neut_smi
        sdf_act = _emit_start(f"{cid}__active", act_smi)
        sdf_neu = _emit_start(f"{cid}__neutral", neut_smi)
        ref = MECH_REFS[rk_ref]
        cases.append({
            "case_id": cid, "pillar": "Mech-2_Microstate_Stereo", "subtype": "microstate_protonation",
            "receptor": str(receptors[rec_k]), "center": centers[rec_k], "ligand_id": lid,
            "active_smiles": act_smi, "control_smiles": neut_smi,
            "active_start_sdf": str(sdf_act), "control_start_sdf": str(sdf_neu),
            "active_mechanism": ms.get("primary_mechanism"), "n_enumerated_states": ms.get("n_states"),
            "expected_outcome": "active_microstate_preferred", "rationale": desc, "pmid": ref["pmid"], "doi": ref["doi"],
        })

    # 2B: 10 CIP-verified stereoisomer pairs (eutomer vs. distomer)
    m2_stereo_defs = [
        ("m2_09_accase_diclofop_R_vs_S", "accase_1uyr", MECH_SMILES["diclofop_acid_R"], MECH_SMILES["diclofop_acid_S"], "accase_rs", "(R)-diclofop is herbicidally active eutomer vs (S)-distomer"),
        ("m2_10_accase_haloxyfop_R_vs_S", "accase_1uys", MECH_SMILES["haloxyfop_acid_R"], MECH_SMILES["haloxyfop_acid_S"], "accase_rs", "(R)-haloxyfop eutomer (>100x active) vs inactive (S)-enantiomer"),
        ("m2_11_als_imazaquin_R_vs_S", "als_1z8n", MECH_SMILES["imazaquin_R"], MECH_SMILES["imazaquin_S"], "als_imazaquin", "(R)-imazaquin ALS herbicide eutomer vs (S)-distomer"),
        ("m2_12_cyp51_voriconazole_2R3S_vs_2S3R", "cyp51_4uym", MECH_SMILES["voriconazole"], MECH_SMILES["voriconazole_enantiomer"], "tebu_chiral", "(2R,3S)-voriconazole vs mirror (2S,3R)-enantiomer"),
        ("m2_13_cyp51_tebuconazole_R_vs_S", "cyp51_4uym", MECH_SMILES["tebuconazole_R"], MECH_SMILES["tebuconazole_S"], "tebu_chiral", "Active (R)-tebuconazole vs less active (S)-enantiomer in CYP51B"),
        ("m2_14_cyp51_prothioconazole_R_vs_S", "cyp51_4uym", MECH_SMILES["prothioconazole_desthio_R"], MECH_SMILES["prothioconazole_desthio_S"], "tebu_chiral", "Active (R)-prothioconazole-desthio vs (S)-enantiomer in CYP51B"),
        ("m2_15_vgsc_deltamethrin_1R3RaS_vs_1S3SaR", "vgsc_6j8i", MECH_SMILES["deltamethrin_active"], MECH_SMILES["deltamethrin_inactive"], "cyp_pyreth", "(1R,3R,aS)-deltamethrin active insecticidal isomer vs (1S,3S,aR)"),
        ("m2_16_vgsc_permethrin_1Rcis_vs_1Scis", "vgsc_6j8i", MECH_SMILES["permethrin_active"], MECH_SMILES["permethrin_inactive"], "cyp_pyreth", "(1R,3R)-cis-permethrin active vs (1S,3S)-cis-permethrin inactive"),
        ("m2_17_pyr1_S_ABA_vs_R_ABA", "pyr1_3qn1", MECH_SMILES["aba_S_active"], MECH_SMILES["aba_R_inactive"], "aba_chiral", "Natural (+)-S-ABA vs synthetic (-)-R-ABA in PYR1 pocket"),
        ("m2_18_coi1_JAIle_3R7S_vs_3S7R", "coi1_3ogm", MECH_SMILES["ja_ile_active"], MECH_SMILES["ja_ile_epimer"], "aba_chiral", "(+)-7-iso-(3R,7S)-JA-Ile bioactive hormone vs (3S,7R)-epimer"),
    ]
    for cid, rec_k, smi_act, smi_inact, rk_ref, desc in m2_stereo_defs:
        ms_a = enumerate_agro_microstates(smi_act, ph=7.4)
        ms_i = enumerate_agro_microstates(smi_inact, ph=7.4)
        sa = ms_a.get("primary_smiles") or smi_act
        si = ms_i.get("primary_smiles") or smi_inact
        sdf_a = _emit_start(f"{cid}__eutomer", sa)
        sdf_i = _emit_start(f"{cid}__distomer", si)
        ref = MECH_REFS[rk_ref]
        cases.append({
            "case_id": cid, "pillar": "Mech-2_Microstate_Stereo", "subtype": "stereoisomer_pair",
            "receptor": str(receptors[rec_k]), "center": centers[rec_k],
            "active_smiles": sa, "control_smiles": si,
            "active_start_sdf": str(sdf_a), "control_start_sdf": str(sdf_i),
            "expected_outcome": "eutomer_preferred", "rationale": desc, "pmid": ref["pmid"], "doi": ref["doi"],
        })

    # ==========================================================================
    # Pillar 3: Mech-3 Covalent NAC (10 covalent warheads + 6 non-covalent controls across insect serine hydrolases)
    # ==========================================================================
    m3_defs = [
        ("m3_01_dmache_paraoxon_cov", "dmache_6xyu", "paraoxon", True, "A:238 SER", "op_cov", "Organophosphate P=O electrophile targeting DmAChE Ser238"),
        ("m3_02_dmache_dichlorvos_cov", "dmache_6xyu", "dichlorvos", True, "A:238 SER", "op_cov", "Dimethyl organophosphate DmAChE Ser238 phosphorylation warhead"),
        ("m3_03_dmache_malaoxon_cov", "dmache_6xyu", "malaoxon", True, "A:238 SER", "op_cov", "Activated malaoxon OP phosphorylating DmAChE Ser238"),
        ("m3_04_dmache_carbaryl_cov", "dmache_6xyu", "carbaryl", True, "A:238 SER", "op_cov", "N-methyl carbamate acylating DmAChE Ser238"),
        ("m3_05_dmache_methomyl_cov", "dmache_6xyu", "methomyl", True, "A:238 SER", "op_cov", "Oxime carbamate methomyl covalent Ser238 inhibitor"),
        ("m3_06_agache_paraoxon_cov", "agache_5x61B", "paraoxon", True, "B:360 SER", "ache_6ary", "Mosquito AgAChE Ser360 covalent OP target"),
        ("m3_07_jhe2fj0_paraoxon_cov", "jhe_2fj0", "paraoxon", True, "A:226 SER", "jhe_2fj0", "Insect juvenile hormone esterase Ser226 OP phosphorylation"),
        ("m3_08_jhe2fj0_dichlorvos_cov", "jhe_2fj0", "dichlorvos", True, "A:226 SER", "jhe_2fj0", "Insect JHE Ser226 covalent OP warhead"),
        ("m3_09_est65thm_paraoxon_cov", "est6_5thm", "paraoxon", True, "A:188 SER", "est6_5thm", "Drosophila Esterase-6 Ser188 organophosphate phosphorylation"),
        ("m3_10_est65thm_carbaryl_cov", "est6_5thm", "carbaryl", True, "A:188 SER", "est6_5thm", "Drosophila Esterase-6 Ser188 carbamate acylation"),
        ("m3_11_dmache_i40_noncov", "dmache_6xyu", "i40", False, "A:238 SER", "ache_6xyu", "Reversible non-covalent tacrine-iodo ligand negative control"),
        ("m3_12_dmache_caffeine_noncov", "dmache_6xyu", "caffeine", False, "A:238 SER", "op_cov", "Inert alkaloid non-covalent control"),
        ("m3_13_agache_bt7_noncov", "agache_5x61B", "bt7", False, "B:360 SER", "ache_6ary", "Non-covalent anti-G119S crystal inhibitor BT7"),
        ("m3_14_huache_donepezil_noncov", "huache_4ey7", "donepezil", False, "A:203 SER", "ache_4ey7", "Reversible human AChE inhibitor donepezil control"),
        ("m3_15_jhe2fj0_caffeine_noncov", "jhe_2fj0", "caffeine", False, "A:226 SER", "jhe_2fj0", "Non-covalent control docked to Manduca JHE pocket"),
        ("m3_16_est65thm_imidacloprid_noncov", "est6_5thm", "imidacloprid", False, "A:188 SER", "est6_5thm", "Non-covalent agrochemical negative control on Esterase-6"),
    ]
    for cid, rec_k, lid, exp_cov, nuc_res, rk_ref, desc in m3_defs:
        sdf_p = _emit_start(f"{cid}__{lid}", MECH_SMILES[lid])
        ref = MECH_REFS[rk_ref]
        cases.append({
            "case_id": cid, "pillar": "Mech-3_Covalent_NAC",
            "subtype": "covalent_warhead" if exp_cov else "noncovalent_control",
            "receptor": str(receptors[rec_k]), "center": centers[rec_k], "nucleophile_anchor": nuc_res,
            "ligand_id": lid, "smiles": MECH_SMILES[lid], "start_sdf": str(sdf_p),
            "expected_covalent": exp_cov, "rationale": desc, "pmid": ref["pmid"], "doi": ref["doi"],
        })

    # ==========================================================================
    # Pillar 4: Mech-4 Metabolic Resistance & Detox (10 CYP450 + 6 plant GST cases)
    # ==========================================================================
    m4_defs = [
        ("m4_01_cyp3a4_deltamethrin_som", "cyp3a4_1tqn", "deltamethrin_active", "cyp_substrate_som", "cyp_pyreth", "CYP3A4 oxidative ester/aryl SOM hydroxylation of deltamethrin"),
        ("m4_02_cyp3a4_permethrin_som", "cyp3a4_1tqn", "permethrin_active", "cyp_substrate_som", "cyp_pyreth", "CYP3A4 metabolic clearance of cis-permethrin"),
        ("m4_03_cyp3a4_carbaryl_som", "cyp3a4_1tqn", "carbaryl", "cyp_substrate_som", "cyp_pyreth", "CYP oxidative N-demethylation / naphthyl hydroxylation"),
        ("m4_04_cyp3a4_chlortoluron_som", "cyp3a4_1tqn", "chlortoluron", "cyp_substrate_som", "cyp_pyreth", "Phenylurea herbicide ring-methyl hydroxylation / N-dealkylation SOM"),
        ("m4_05_cyp3a4_fipronil_som", "cyp3a4_1tqn", "fipronil", "cyp_substrate_som", "cyp_pyreth", "CYP sulfoxidation to bioactive fipronil sulfone"),
        ("m4_06_cyp3a4_pbo_inhibitor", "cyp3a4_1tqn", "piperonyl_butoxide", "cyp_inhibitor", "cyp_pyreth", "Metabolic synergist PBO blocks P450 heme catalytic turnover"),
        ("m4_07_cyp3a4_prochloraz_inhibitor", "cyp3a4_1tqn", "prochloraz", "cyp_heme_fe_inhibitor", "prochloraz_cyp", "Imidazole fungicide synergist prochloraz coordinates CYP3A4 heme Fe"),
        ("m4_08_cyp3a4_tebuconazole_inhibitor", "cyp3a4_1tqn", "tebuconazole_R", "cyp_heme_fe_inhibitor", "prochloraz_cyp", "Triazole fungicide (R)-tebuconazole axial heme Fe inhibition"),
        ("m4_09_cyp3a4_propiconazole_inhibitor", "cyp3a4_1tqn", "propiconazole", "cyp_heme_fe_inhibitor", "prochloraz_cyp", "Triazole fungicide propiconazole CYP3A4 heme inhibition"),
        ("m4_10_cyp51_prothio_inhibitor", "cyp51_4uym", "prothioconazole_desthio_R", "cyp_heme_fe_inhibitor", "cyp51_af", "Fungal CYP51B direct Fe-N axial coordination inhibitor (R)-prothioconazole-desthio"),
        ("m4_11_zmgst1_atrazine_detox", "zmgst1_1bye", "atrazine", "gst_detox_substrate", "gst_1bye", "Maize GST1 nucleophilic glutathione conjugation of atrazine"),
        ("m4_12_zmgst1_acetochlor_detox", "zmgst1_1bye", "acetochlor", "gst_detox_substrate", "gst_1bye", "Chloroacetamide herbicide acetochlor GSH SN2 detoxification"),
        ("m4_13_zmgst1_metolachlor_detox", "zmgst1_1bye", "metolachlor", "gst_detox_substrate", "gst_1bye", "Herbicide safener-induced GST detoxification of metolachlor"),
        ("m4_14_atgstf2_acetochlor_detox", "atgstf2_1gnw", "acetochlor", "gst_detox_substrate", "gst_1bye", "Arabidopsis GSTF2 ternary GTX pocket herbicide conjugation"),
        ("m4_15_zmgst1_glyphosate_negctrl", "zmgst1_1bye", "glyphosate", "gst_non_substrate_ctrl", "gst_1bye", "Negative control: highly polar phosphonate glyphosate is non-GST detox substrate"),
        ("m4_16_atgstf2_glufosinate_negctrl", "atgstf2_1gnw", "glufosinate", "gst_non_substrate_ctrl", "gst_1bye", "Negative control: polar amino-phosphinate glufosinate is non-GST substrate"),
    ]
    for cid, rec_k, lid, exp_role, rk_ref, desc in m4_defs:
        ms = enumerate_agro_microstates(MECH_SMILES[lid], ph=7.4, pocket_has_metal=("cyp" in rec_k))
        use_smi = ms.get("primary_smiles") or MECH_SMILES[lid]
        sdf_p = _emit_start(f"{cid}__{lid}", use_smi)
        ref = MECH_REFS[rk_ref]
        cases.append({
            "case_id": cid, "pillar": "Mech-4_Metabolic_Resistance", "subtype": exp_role,
            "receptor": str(receptors[rec_k]), "center": centers[rec_k],
            "ligand_id": lid, "smiles": use_smi, "start_sdf": str(sdf_p),
            "expected_role": exp_role, "rationale": desc, "pmid": ref["pmid"], "doi": ref["doi"],
        })

    # Validate all generated structure files, RDKit molecules, and pillar counts
    for c in cases:
        assert c["pmid"] and c["doi"], f"Missing citation for {c['case_id']}"
        for k in ("target_receptor", "nontarget_receptor", "receptor", "start_sdf", "active_start_sdf", "control_start_sdf"):
            if k in c:
                assert Path(c[k]).is_file(), f"Missing file {c[k]} for {c['case_id']}"

    pillar_counts = Counter(c["pillar"] for c in cases)
    assert 60 <= len(cases) <= 72, f"Mech total {len(cases)} outside [60, 72]"
    assert pillar_counts["Mech-1_Selectivity"] >= 16
    assert pillar_counts["Mech-2_Microstate_Stereo"] >= 16
    assert pillar_counts["Mech-3_Covalent_NAC"] >= 14
    assert pillar_counts["Mech-4_Metabolic_Resistance"] >= 14

    manifest = {
        "schema": "agrobench-mech-v1",
        "n_total": len(cases),
        "pillar_counts": dict(pillar_counts),
        "cases": cases,
    }
    raw_b = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_b).hexdigest()
    mf_p = AGRO_V1 / "manifests/agrobench_mech_manifest.json"
    mf_p.parent.mkdir(parents=True, exist_ok=True)
    mf_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AgroBench-Mech Built] n_total={manifest['n_total']} | pillars={manifest['pillar_counts']} | sha={manifest['manifest_sha256'][:12]}", flush=True)
    return manifest


if __name__ == "__main__":
    build_agrobench_mech()
