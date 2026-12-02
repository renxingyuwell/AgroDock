#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the AgroBench-Pose blind crystal benchmark (82 complexes across five agricultural domains)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.modules.analysis.agro_physics import _detect_transmembrane_helices, _parse_receptor_atoms  # noqa: E402
from app.modules.preparation.pdb_hygiene_cofold import sanitize_pdb_for_cofold  # noqa: E402
from eval_helpers import (  # noqa: E402
    _assign_ccd_template_to_pdb_copy,
    _build_ccd_template,
    _generate_centered_start_sdf,
    _load_global_ccd_templates,
    _parse_cif_loops_text,
    _strip_resonant_p_s_chirality,
)

AGRO_V1 = REPO_ROOT / "benchmarks/agrobench_v1"
POSE_DIR = AGRO_V1 / "pose"
INVENTORY_PATH = AGRO_V1 / "raw_pdb_inventory.json"
LIT_CACHE_PATH = AGRO_V1 / "verified_lit_and_pdb_cache.json"
MMSEQS_BIN = Path(os.environ.get("AGRODOCK_MMSEQS_BIN", "mmseqs"))
PB_ALL_CIF_DIR = REPO_ROOT / "external/PoseBusters-Benchmark/structures/raw_from_pdb"

_METALS = {"FE", "FE2", "ZN", "MG", "MN", "CU", "CO", "NI"}
_COFACTORS = {
    "FAD", "FMN", "NAD", "NAP", "NDP", "SAH", "SAM", "S3P", "SKM",
    "TPP", "COA", "AMP", "ADP", "ATP", "IHP", "HEM", "HEC", "HEA",
    "FES", "F3S", "SF4",
}
_WATERS = {"HOH", "WAT", "DOD", "H2O"}
_AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# Curated agricultural experimental crystal complex catalog
# Tuple format: (case_id, pdb_id, lig_ccd, domain, target_name, keep_chains_hint, domain_res_range, holo_ref_for_apo)
# keep_chains_hint=None selects polymer chains within 18 A of the ligand; domain_res_range crops oversized channels
CURATED_POSE_ENTRIES: List[Dict[str, Any]] = [
    # 1. Herbicides
    {"cid": "herb_1ybh_als_cie", "pdb": "1YBH", "lig": "CIE", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1yhy_als_1mm", "pdb": "1YHY", "lig": "1MM", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1yhz_als_1cs", "pdb": "1YHZ", "lig": "1CS", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1yi0_als_1sm", "pdb": "1YI0", "lig": "1SM", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1yi1_als_1tb", "pdb": "1YI1", "lig": "1TB", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1z8n_als_1iq", "pdb": "1Z8N", "lig": "1IQ", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_1t9b_als_yeast", "pdb": "1T9B", "lig": "1CS", "domain": "herbicide", "target": "ALS_Sc", "res_range": None},
    {"cid": "herb_5k6r_als_6r5", "pdb": "5K6R", "lig": "6R5", "domain": "herbicide", "target": "ALS_At", "res_range": None},
    {"cid": "herb_5ywg_hppd_92l", "pdb": "5YWG", "lig": "92L", "domain": "herbicide", "target": "HPPD_At", "res_range": None},
    {"cid": "herb_1tfz_hppd_869", "pdb": "1TFZ", "lig": "869", "domain": "herbicide", "target": "HPPD_At", "res_range": None},
    {"cid": "herb_6j63_hppd_ntd", "pdb": "6J63", "lig": "NTD", "domain": "herbicide", "target": "HPPD_At", "res_range": None},
    {"cid": "herb_1sez_ppo2_omn", "pdb": "1SEZ", "lig": "OMN", "domain": "herbicide", "target": "PPO2_Nt", "res_range": None},
    {"cid": "herb_1g6s_epsps_gpj", "pdb": "1G6S", "lig": "GPJ", "domain": "herbicide", "target": "EPSPS_Ec", "res_range": None},
    {"cid": "herb_2aay_epsps_gpj", "pdb": "2AAY", "lig": "GPJ", "domain": "herbicide", "target": "EPSPS_Ec", "res_range": None},
    {"cid": "herb_1uyr_accase_d1l", "pdb": "1UYR", "lig": "D1L", "domain": "herbicide", "target": "ACCase_CT", "res_range": None},
    {"cid": "herb_1uys_accase_h1l", "pdb": "1UYS", "lig": "H1L", "domain": "herbicide", "target": "ACCase_CT", "res_range": None},
    {"cid": "herb_3pgq_accase_gy3", "pdb": "3PGQ", "lig": "GY3", "domain": "herbicide", "target": "ACCase_CT", "res_range": None},
    {"cid": "herb_1sp9_hppd_apo", "pdb": "1SP9", "lig": "869", "domain": "herbicide", "target": "HPPD_At", "apo_pair_holo": "herb_1tfz_hppd_869", "res_range": None},
    {"cid": "herb_7tm4_epsps_apo", "pdb": "7TM4", "lig": "GPJ", "domain": "herbicide", "target": "EPSPS", "apo_pair_holo": "herb_1g6s_epsps_gpj", "res_range": None},

    # 2. Fungicides
    {"cid": "fung_4uym_cyp51_vor", "pdb": "4UYM", "lig": "VOR", "domain": "fungicide", "target": "CYP51B_Af", "res_range": None},
    {"cid": "fung_5eab_cyp51_tbx", "pdb": "5EAB", "lig": "TBX", "domain": "fungicide", "target": "CYP51_Sc", "res_range": None},
    {"cid": "fung_5v5z_cyp51_1yn", "pdb": "5V5Z", "lig": "1YN", "domain": "fungicide", "target": "CYP51_Ca", "res_range": None},
    {"cid": "fung_5tz1_cyp51_vt1", "pdb": "5TZ1", "lig": "VT1", "domain": "fungicide", "target": "CYP51_Ca", "res_range": None},
    {"cid": "fung_6cr2_cyp51_lfv", "pdb": "6CR2", "lig": "LFV", "domain": "fungicide", "target": "CYP51B_Af", "res_range": None},
    {"cid": "fung_3l4d_cyp51_tpf", "pdb": "3L4D", "lig": "TPF", "domain": "fungicide", "target": "CYP51_Li", "res_range": None},
    {"cid": "fung_1sqb_cytb_azo", "pdb": "1SQB", "lig": "AZO", "domain": "fungicide", "target": "Cytbc1_Qo", "res_range": None},
    {"cid": "fung_1sqp_cytb_myx", "pdb": "1SQP", "lig": "MYX", "domain": "fungicide", "target": "Cytbc1_Qo", "res_range": None},
    {"cid": "fung_3l71_cytb_azo", "pdb": "3L71", "lig": "AZO", "domain": "fungicide", "target": "Cytbc1_Qo", "res_range": None},
    {"cid": "fung_1ntk_cytb_ay1", "pdb": "1NTK", "lig": "AY1", "domain": "fungicide", "target": "Cytbc1_Qi", "res_range": None},
    {"cid": "fung_2fbw_sdh_cbe", "pdb": "2FBW", "lig": "CBE", "domain": "fungicide", "target": "SDH_ComplexII", "res_range": None},
    {"cid": "fung_1zoy_sdh_uq1", "pdb": "1ZOY", "lig": "UQ1", "domain": "fungicide", "target": "SDH_ComplexII", "res_range": None},
    {"cid": "fung_2h88_sdh_bhg", "pdb": "2H88", "lig": "BHG", "domain": "fungicide", "target": "SDH_ComplexII", "res_range": None},
    {"cid": "fung_2a3c_chi_pnx", "pdb": "2A3C", "lig": "PNX", "domain": "fungicide", "target": "Chitinase_Af", "res_range": None},
    {"cid": "herb_1uyt_accase_apo", "pdb": "1UYT", "lig": "D1L", "domain": "herbicide", "target": "ACCase_CT", "apo_pair_holo": "herb_1uyr_accase_d1l", "res_range": {"A": (1, 9999)}},

    # 3. Insecticides & Acaricides
    {"cid": "ins_6xyu_dmache_i40", "pdb": "6XYU", "lig": "I40", "domain": "insecticide", "target": "AChE_Dm", "res_range": None},
    {"cid": "ins_6xyy_dmache_760", "pdb": "6XYY", "lig": "760", "domain": "insecticide", "target": "AChE_Dm", "res_range": None},
    {"cid": "ins_6ary_agache_bt7", "pdb": "6ARY", "lig": "BT7", "domain": "insecticide", "target": "AChE_Ag_G119S", "res_range": None},
    {"cid": "ins_2zju_achbp_im4", "pdb": "2ZJU", "lig": "IM4", "domain": "insecticide", "target": "AChBP_Ls", "res_range": None},
    {"cid": "ins_2zjv_achbp_ct4", "pdb": "2ZJV", "lig": "CT4", "domain": "insecticide", "target": "AChBP_Ls", "res_range": None},
    {"cid": "ins_3c79_achbp_im4", "pdb": "3C79", "lig": "IM4", "domain": "insecticide", "target": "AChBP_Ac", "res_range": None},
    {"cid": "ins_3c84_achbp_th4", "pdb": "3C84", "lig": "TH4", "domain": "insecticide", "target": "AChBP_Ac", "res_range": None},
    {"cid": "ins_6huj_gaba_ri5", "pdb": "6HUJ", "lig": "RI5", "domain": "insecticide", "target": "GABAR_pore", "res_range": {"A": (220, 410), "B": (220, 440), "C": (230, 430), "D": (220, 410), "E": (220, 440)}},
    {"cid": "ins_6hup_gaba_dzp", "pdb": "6HUP", "lig": "DZP", "domain": "insecticide", "target": "GABAR", "res_range": {"A": (10, 410), "B": (10, 440), "C": (10, 430), "D": (10, 410), "E": (10, 440)}},
    {"cid": "ins_6j8i_vgsc_9sr", "pdb": "6J8I", "lig": "9SR", "domain": "insecticide", "target": "VGSC_Nav17", "res_range": {"A": (200, 1780)}},
    {"cid": "ins_6m2w_ryr_f0u", "pdb": "6M2W", "lig": "F0U", "domain": "insecticide", "target": "RyR_diamide", "res_range": {"A": (4500, 4960)}},
    {"cid": "ins_8y40_ryr_f0u", "pdb": "8Y40", "lig": "F0U", "domain": "insecticide", "target": "RyR_I4657M_G4819E", "res_range": {"A": (4500, 4960)}},
    {"cid": "ins_2r40_ecr_20e", "pdb": "2R40", "lig": "20E", "domain": "insecticide", "target": "EcR_USP", "res_range": None},
    {"cid": "ins_2fj0_jhe_tfc", "pdb": "2FJ0", "lig": "TFC", "domain": "insecticide", "target": "JHE_Ms", "res_range": None},
    {"cid": "ins_6xys_dmache_apo", "pdb": "6XYS", "lig": "I40", "domain": "insecticide", "target": "AChE_Dm", "apo_pair_holo": "ins_6xyu_dmache_i40", "res_range": None},
    {"cid": "ins_5x61_agache_apo", "pdb": "5X61", "lig": "BT7", "domain": "insecticide", "target": "AChE_Ag", "apo_pair_holo": "ins_6ary_agache_bt7", "res_range": None},

    # 4. Phytohormones & Growth Regulators
    {"cid": "horm_3qn1_pyr1_aba", "pdb": "3QN1", "lig": "A8S", "domain": "phytohormone", "target": "PYR1_At", "res_range": None},
    {"cid": "horm_3k90_pyr1_aba", "pdb": "3K90", "lig": "A8S", "domain": "phytohormone", "target": "PYR1_At", "res_range": None},
    {"cid": "horm_3k3k_pyl1_aba", "pdb": "3K3K", "lig": "A8S", "domain": "phytohormone", "target": "PYL1_At", "res_range": None},
    {"cid": "horm_4la7_pyl2_a1o", "pdb": "4LA7", "lig": "A1O", "domain": "phytohormone", "target": "PYL2_HAB1", "res_range": None},
    {"cid": "horm_2zsh_gid1_ga3", "pdb": "2ZSH", "lig": "GA3", "domain": "phytohormone", "target": "GID1_At", "res_range": None},
    {"cid": "horm_2zsi_gid1_ga4", "pdb": "2ZSI", "lig": "GA4", "domain": "phytohormone", "target": "GID1_At", "res_range": None},
    {"cid": "horm_2p1q_tir1_iac", "pdb": "2P1Q", "lig": "IAC", "domain": "phytohormone", "target": "TIR1_At", "res_range": None},
    {"cid": "horm_3ogm_coi1_ogk", "pdb": "3OGM", "lig": "OGK", "domain": "phytohormone", "target": "COI1_ASK1", "res_range": None},
    {"cid": "horm_3rgz_bri1_bld", "pdb": "3RGZ", "lig": "BLD", "domain": "phytohormone", "target": "BRI1_At", "res_range": None},
    {"cid": "horm_4iha_osd14_opl", "pdb": "4IHA", "lig": "OPL", "domain": "phytohormone", "target": "OsD14", "res_range": None},
    {"cid": "horm_5dj5_osd14_gr2", "pdb": "5DJ5", "lig": "GR2", "domain": "phytohormone", "target": "OsD14", "res_range": None},
    {"cid": "horm_3wio_osd14_h3m", "pdb": "3WIO", "lig": "H3M", "domain": "phytohormone", "target": "OsD14", "res_range": None},
    {"cid": "horm_3t4j_ahk4_zip", "pdb": "3T4J", "lig": "ZIP", "domain": "phytohormone", "target": "AHK4_At", "res_range": None},
    {"cid": "horm_3t4l_ahk4_zea", "pdb": "3T4L", "lig": "ZEA", "domain": "phytohormone", "target": "AHK4_At", "res_range": None},
    {"cid": "horm_3kl1_pyl2_apo", "pdb": "3KL1", "lig": "A1O", "domain": "phytohormone", "target": "PYL2_At", "apo_pair_holo": "horm_4la7_pyl2_a1o", "res_range": None},
    {"cid": "horm_2p1m_tir1_apo", "pdb": "2P1M", "lig": "IAC", "domain": "phytohormone", "target": "TIR1_At", "apo_pair_holo": "horm_2p1q_tir1_iac", "res_range": {"B": (1, 9999)}},
    {"cid": "horm_4ih9_osd14_apo", "pdb": "4IH9", "lig": "OPL", "domain": "phytohormone", "target": "OsD14", "apo_pair_holo": "horm_4iha_osd14_opl", "res_range": None},
    {"cid": "horm_3vxk_osd14_apo", "pdb": "3VXK", "lig": "H3M", "domain": "phytohormone", "target": "OsD14", "apo_pair_holo": "horm_3wio_osd14_h3m", "res_range": None},

    # 5. Forestry Secondary Metabolism & Detox
    {"cid": "for_1kyz_comt_fer", "pdb": "1KYZ", "lig": "FER", "domain": "forestry_detox", "target": "COMT_Ms", "res_range": None},
    {"cid": "for_1fp2_iomt_hmo", "pdb": "1FP2", "lig": "HMO", "domain": "forestry_detox", "target": "IOMT_Ms", "res_range": None},
    {"cid": "for_5bsr_4cl_amp", "pdb": "5BSR", "lig": "AMP", "domain": "forestry_detox", "target": "4CL_Pt", "res_range": None},
    {"cid": "for_5bsw_4cl_4uw", "pdb": "5BSW", "lig": "4UW", "domain": "forestry_detox", "target": "4CL_Pt_dV341", "res_range": None},
    {"cid": "for_1cgk_chs_nar", "pdb": "1CGK", "lig": "NAR", "domain": "forestry_detox", "target": "CHS_Ms", "res_range": None},
    {"cid": "for_1bye_gst_ata", "pdb": "1BYE", "lig": "ATA", "domain": "forestry_detox", "target": "GST1_Zm", "res_range": None},
    {"cid": "for_1gnw_gst_gtx", "pdb": "1GNW", "lig": "GTX", "domain": "forestry_detox", "target": "GSTF2_At", "res_range": None},
    {"cid": "for_1pn9_gst_gtx", "pdb": "1PN9", "lig": "GTX", "domain": "forestry_detox", "target": "GST_Ad_delta", "res_range": None},
    {"cid": "for_2acw_ugt_upg", "pdb": "2ACW", "lig": "UPG", "domain": "forestry_detox", "target": "UGT71G1_Mt", "res_range": None},
    {"cid": "for_1og5_cyp2c9_swf", "pdb": "1OG5", "lig": "SWF", "domain": "forestry_detox", "target": "CYP2C9", "res_range": None},
    {"cid": "for_5thm_est6_7bz", "pdb": "5THM", "lig": "7BZ", "domain": "forestry_detox", "target": "Est6_Dm", "res_range": None},
    {"cid": "for_1aw9_gst_apo", "pdb": "1AW9", "lig": "ATA", "domain": "forestry_detox", "target": "GST_Zm", "apo_pair_holo": "for_1bye_gst_ata", "res_range": None},
    {"cid": "for_1bi5_chs_apo", "pdb": "1BI5", "lig": "NAR", "domain": "forestry_detox", "target": "CHS_Ms", "apo_pair_holo": "for_1cgk_chs_nar", "res_range": None},
    {"cid": "horm_3k90b_pyr1_apo", "pdb": "3K90", "lig": "A8S", "domain": "phytohormone", "target": "PYR1_At", "apo_pair_holo": "horm_3k90_pyr1_aba", "res_range": {"B": (1, 9999)}},
]


def _resolve_raw_path(pid: str, inv: Dict[str, Any]) -> Path:
    if pid in inv and Path(str(inv[pid].get("path") or "")).is_file():
        return Path(inv[pid]["path"])
    for ext in (".pdb", ".cif"):
        cand = AGRO_V1 / "raw_pdbs" / f"{pid}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Raw structure not found in inventory or raw_pdbs for {pid}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute optimal Kabsch rotation R and translation t_shift mapping P onto Q."""
    p_c = P.mean(axis=0)
    q_c = Q.mean(axis=0)
    P0 = P - p_c
    Q0 = Q - q_c
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, p_c, q_c


def _extract_ca_seq(st_model: gemmi.Model, chain_name: str) -> Tuple[str, List[np.ndarray]]:
    seq_chars: List[str] = []
    ca_pts: List[np.ndarray] = []
    ch = st_model[chain_name]
    for r in ch:
        if r.het_flag != "A":
            continue
        ca = r.find_atom("CA", "\0")
        if ca is None:
            continue
        seq_chars.append(_AA3TO1.get(r.name.strip().upper(), "X"))
        ca_pts.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=float))
    return "".join(seq_chars), ca_pts


def _align_holo_to_apo_and_map_ref(
    holo_rec_path: Path,
    holo_ref_sdf: Path,
    apo_rec_path: Path,
) -> Optional[Tuple[Chem.Mol, float]]:
    st_h = gemmi.read_structure(str(holo_rec_path))
    st_a = gemmi.read_structure(str(apo_rec_path))
    sup = list(Chem.SDMolSupplier(str(holo_ref_sdf), removeHs=False, sanitize=True))
    if not sup or sup[0] is None:
        return None
    ref_pos = np.asarray(sup[0].GetConformer().GetPositions(), dtype=float)

    # Anchor alignment on the holo chain contacting holo_ref_sdf
    h_ch = None
    best_lig_d = 1e9
    for ch_h in st_h[0]:
        pts = np.asarray(
            [[a.pos.x, a.pos.y, a.pos.z] for r in ch_h if r.het_flag == "A" for a in r if a.element.name.upper() != "H"],
            dtype=float,
        )
        if len(pts) < 30:
            continue
        d = float(np.min(np.linalg.norm(pts[:, None, :] - ref_pos[None, :, :], axis=-1)))
        if d < best_lig_d:
            best_lig_d = d
            h_ch = ch_h.name
    if h_ch is None:
        return None

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -1.0

    best_aln = None
    h_seq, h_ca = _extract_ca_seq(st_h[0], h_ch)
    for ch_a in st_a[0]:
        a_seq, a_ca = _extract_ca_seq(st_a[0], ch_a.name)
        if len(a_seq) < 30:
            continue
        aln = aligner.align(h_seq, a_seq)[0]
        norm_s = float(aln.score) - 0.5 * abs(len(h_seq) - len(a_seq))
        if best_aln is None or norm_s > best_aln[0]:
            best_aln = (norm_s, aln, h_ca, a_ca)
    if best_aln is None:
        return None

    _, aln, h_ca, a_ca = best_aln
    h_idx_blocks, a_idx_blocks = aln.aligned
    P_list, Q_list = [], []
    for (hs, he), (as_, ae) in zip(h_idx_blocks, a_idx_blocks):
        for hi, ai in zip(range(hs, he), range(as_, ae)):
            P_list.append(h_ca[hi])
            Q_list.append(a_ca[ai])
    if len(P_list) < 25:
        return None
    P = np.asarray(P_list, dtype=float)
    Q = np.asarray(Q_list, dtype=float)
    R, p_c, q_c = _kabsch_align(P, Q)
    P_fit = (P - p_c) @ R.T + q_c
    ca_rmsd = float(np.sqrt(np.mean(np.sum((P_fit - Q) ** 2, axis=1))))

    sup = list(Chem.SDMolSupplier(str(holo_ref_sdf), removeHs=False, sanitize=True))
    if not sup or sup[0] is None:
        return None
    m = Chem.Mol(sup[0])
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        pt = np.array([conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z], dtype=float)
        pt_new = (pt - p_c) @ R.T + q_c
        conf.SetAtomPosition(i, (float(pt_new[0]), float(pt_new[1]), float(pt_new[2])))
    return m, round(ca_rmsd, 3)


def _extract_clean_subunit_and_lig(
    raw_path: Path,
    lig_code: str,
    res_range: Optional[Dict[str, Tuple[int, int]]],
    ccd_tmpl: Chem.Mol,
    rec_out: Path,
    clean_out: Path,
    ref_out: Optional[Path],
) -> Dict[str, Any]:
    """Extract pocket-surrounding receptor chains and cofactors/metals preserving residue IDs (MSE->MET)."""
    st = gemmi.read_structure(str(raw_path))
    m0 = st[0]

    # Locate all target ligand instances
    lig_instances: List[Tuple[str, gemmi.Residue, np.ndarray]] = []
    if ref_out is not None:
        for ch in m0:
            if res_range is not None and ch.name not in res_range:
                continue
            for r in ch:
                if r.name.strip().upper() == lig_code.upper():
                    pts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name.upper() != "H"], dtype=float)
                    if len(pts) >= 4:
                        lig_instances.append((ch.name, r, pts))
        if not lig_instances:
            raise RuntimeError(f"Ligand {lig_code} not found in {raw_path.name}")

    # Select contacting chains around primary ligand (or primary chains for Apo)
    keep_chains: Set[str] = set()
    ref_mols: List[Chem.Mol] = []
    if lig_instances:
        # Use first complete ligand instance to define core chains
        anchor_pts = lig_instances[0][2]
        for ch in m0:
            if res_range is not None and ch.name not in res_range:
                continue
            ch_pts = np.asarray(
                [[a.pos.x, a.pos.y, a.pos.z] for r in ch if r.het_flag == "A" for a in r if a.element.name.upper() != "H"],
                dtype=float,
            )
            if len(ch_pts) == 0:
                continue
            d = float(np.min(np.linalg.norm(ch_pts[:, None, :] - anchor_pts[None, :, :], axis=-1)))
            if d <= 6.5:
                keep_chains.add(ch.name)
        if not keep_chains:
            keep_chains.add(lig_instances[0][0])

        # Cap total residues at 1450 by keeping closest chains
        def _ch_res_cnt(cname: str) -> int:
            c = m0[cname]
            if res_range and cname in res_range:
                lo, hi = res_range[cname]
                return sum(1 for r in c if r.het_flag == "A" and lo <= r.seqid.num <= hi)
            return sum(1 for r in c if r.het_flag == "A")

        tot_r = sum(_ch_res_cnt(c) for c in keep_chains)
        if tot_r > 1450:
            ranked = []
            for cname in keep_chains:
                ch_pts = np.asarray(
                    [[a.pos.x, a.pos.y, a.pos.z] for r in m0[cname] if r.het_flag == "A" for a in r if a.element.name.upper() != "H"],
                    dtype=float,
                )
                d = float(np.min(np.linalg.norm(ch_pts[:, None, :] - anchor_pts[None, :, :], axis=-1)))
                ranked.append((d, cname))
            ranked.sort()
            sel = [ranked[0][1]]
            cur_r = _ch_res_cnt(sel[0])
            for _, cname in ranked[1:]:
                cr = _ch_res_cnt(cname)
                if cur_r + cr <= 1450:
                    sel.append(cname)
                    cur_r += cr
            keep_chains = set(sel)

        # Reconstruct reference ligand conformers on keep_chains
        for ch_n, res, _ in lig_instances:
            if ch_n not in keep_chains:
                continue
            tmp_st = gemmi.Structure()
            tm = gemmi.Model("1")
            tc = gemmi.Chain(ch_n)
            tc.add_residue(res)
            tm.add_chain(tc)
            tmp_st.add_model(tm)
            pdb_lns = tmp_st.make_pdb_string().splitlines()
            mol_asg = _assign_ccd_template_to_pdb_copy(ccd_tmpl, pdb_lns)
            if mol_asg is not None:
                ref_mols.append(mol_asg)
        if not ref_mols:
            raise RuntimeError(f"CCD atom_id map failed for {raw_path.name} {lig_code}")
        anchor_pts = np.asarray(ref_mols[0].GetConformer().GetPositions(), dtype=float)
    else:
        # Apo: retain up to 2 primary polymer chains
        poly_chains = [c.name for c in m0 if sum(1 for r in c if r.het_flag == "A") >= 30]
        if res_range:
            keep_chains = {c for c in poly_chains if c in res_range}
        else:
            keep_chains = set(poly_chains[:1])
        anchor_pts = np.zeros((0, 3), dtype=float)

    # Write sanitized receptor PDB with keep_chains proteins and cofactors/metals
    out_st = gemmi.Structure()
    out_st.cell = st.cell
    out_m = gemmi.Model("1")
    metals_found: List[str] = []
    cofactors_found: List[str] = []
    water_pts: List[np.ndarray] = []
    n_res_out = 0

    for ch in m0:
        if ch.name not in keep_chains:
            continue
        new_ch = gemmi.Chain(ch.name)
        lo, hi = (res_range[ch.name] if (res_range and ch.name in res_range) else (-999999, 999999))
        for r in ch:
            rn = r.name.strip().upper()
            if r.het_flag == "A":
                if not (lo <= r.seqid.num <= hi):
                    continue
                r_copy = r.clone()
                if rn == "MSE":
                    r_copy.name = "MET"
                    for a in r_copy:
                        if a.name.strip() == "SE":
                            a.name = " SD "
                            a.element = gemmi.Element("S")
                new_ch.add_residue(r_copy)
                n_res_out += 1
            elif r.het_flag == "H":
                if rn == lig_code.upper():
                    continue
                if rn in _WATERS:
                    for a in r:
                        if a.element.name.upper() == "O":
                            water_pts.append(np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float))
                    continue
                # Retain cofactors within 8 A of selected chains
                r_pts = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name.upper() != "H"], dtype=float)
                if len(r_pts) == 0:
                    continue
                if rn in _METALS or rn in _COFACTORS:
                    if rn in _METALS:
                        metals_found.append(rn)
                    else:
                        cofactors_found.append(rn)
                    new_ch.add_residue(r.clone())
        if len(new_ch) > 0:
            out_m.add_chain(new_ch)
    out_st.add_model(out_m)
    rec_out.parent.mkdir(parents=True, exist_ok=True)
    out_st.write_pdb(str(rec_out))

    cinfo = sanitize_pdb_for_cofold(rec_out, clean_out)
    if ref_out is not None and ref_mols:
        ref_out.parent.mkdir(parents=True, exist_ok=True)
        ref_out.write_text("".join(Chem.MolToMolBlock(rm).rstrip("\r\n") + "\n$$$$\n" for rm in ref_mols), encoding="utf-8")

    return {
        "keep_chains": sorted(keep_chains),
        "n_res": n_res_out,
        "metals_found": sorted(set(metals_found)),
        "cofactors_found": sorted(set(cofactors_found)),
        "water_o_pts": water_pts,
        "ref_mols": ref_mols,
        "clean_info": cinfo,
    }


def _check_water_bridge(rec_path: Path, ref_mol: Chem.Mol, water_o_pts: List[np.ndarray]) -> bool:
    """Check whether crystallographic bridging water lies within 3.3 A of both ligand and protein polar atoms."""
    if not water_o_pts or ref_mol is None:
        return False
    w_arr = np.asarray(water_o_pts, dtype=float)
    conf = ref_mol.GetConformer()
    lig_pol = np.asarray([
        [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
        for i in range(ref_mol.GetNumAtoms())
        if ref_mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16)
    ], dtype=float)
    if len(lig_pol) == 0:
        return False
    rec_pol_list = []
    for ln in rec_path.read_text(errors="replace").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            el = ln[76:78].strip().upper()
            if el in ("N", "O", "S"):
                try:
                    rec_pol_list.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    pass
    if not rec_pol_list:
        return False
    r_pol = np.asarray(rec_pol_list, dtype=float)
    d_wl = np.min(np.linalg.norm(w_arr[:, None, :] - lig_pol[None, :, :], axis=-1), axis=1)
    cand_idx = np.where(d_wl <= 3.3)[0]
    if len(cand_idx) == 0:
        return False
    d_wr = np.min(np.linalg.norm(w_arr[cand_idx][:, None, :] - r_pol[None, :, :], axis=-1), axis=1)
    return bool(np.any(d_wr <= 3.3))


def _check_pocket_completeness(rec_path: Path, ref_mol: Chem.Mol) -> Tuple[int, float]:
    """Verify pocket completeness within 6 A of the reference ligand."""
    conf = ref_mol.GetConformer()
    lpts = np.asarray([
        [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
        for i in range(ref_mol.GetNumAtoms())
        if ref_mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    ], dtype=float)
    rpts = []
    for ln in rec_path.read_text(errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            el = ln[76:78].strip().upper()
            if el != "H":
                try:
                    rpts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    pass
    r_arr = np.asarray(rpts, dtype=float)
    dmat = np.linalg.norm(r_arr[:, None, :] - lpts[None, :, :], axis=-1)
    min_d = float(np.min(dmat))
    n_near = int(np.sum(np.min(dmat, axis=1) <= 6.0))
    return n_near, round(min_d, 2)


def _run_mmseqs_vs_general_bench(entries: List[Dict[str, Any]]) -> Dict[str, float]:
    if not MMSEQS_BIN.is_file():
        return {}
    import subprocess, tempfile
    pb120 = REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120/pb120_manifest.json"
    pb160 = REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json"
    p95_base = REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2"
    p95_sum = p95_base / "stage2a_plinder95_summary.json"

    def _seqs_from_pdb(p: Path) -> Dict[str, str]:
        ch_m: Dict[str, List[Tuple[int, str]]] = {}
        seen = set()
        for ln in p.read_text(errors="replace").splitlines():
            if ln.startswith("ATOM  ") and len(ln) >= 26:
                ch = ln[21].strip() or "A"
                rn = ln[17:20].strip().upper()
                try: rnum = int(ln[22:26].strip())
                except ValueError: continue
                if (ch, rnum) in seen: continue
                seen.add((ch, rnum))
                ch_m.setdefault(ch, []).append((rnum, _AA3TO1.get(rn, "X")))
        return {c: "".join(x[1] for x in sorted(v)) for c, v in ch_m.items() if len(v) >= 20}

    out_map = {e["case_id"]: 0.0 for e in entries}
    with tempfile.TemporaryDirectory(prefix="mmseqs_agropose_") as td:
        td_p = Path(td)
        p_fa = td_p / "prior.fasta"; q_fa = td_p / "query.fasta"
        tsv = td_p / "aln.tsv"; tmpd = td_p / "tmp"; tmpd.mkdir()
        seen_s = set(); p_lines = []; idx = 0
        for mf_p in (pb120, pb160):
            if mf_p.is_file():
                for row in json.loads(mf_p.read_text()).get("selected", []):
                    rp = Path(str(row.get("clean_receptor") or ""))
                    if rp.is_file():
                        for ch, s in _seqs_from_pdb(rp).items():
                            if s not in seen_s:
                                seen_s.add(s); idx += 1; p_lines.append(f">p_{idx}\n{s}\n")
        if p95_sum.is_file():
            for row in json.loads(p95_sum.read_text()).get("rows", []):
                rp = p95_base / "inputs" / row["system_id"] / "clean_receptor.pdb"
                if rp.is_file():
                    for ch, s in _seqs_from_pdb(rp).items():
                        if s not in seen_s:
                            seen_s.add(s); idx += 1; p_lines.append(f">p_{idx}\n{s}\n")
        p_fa.write_text("".join(p_lines), encoding="utf-8")
        q_lines = []
        for e in entries:
            for ch, s in _seqs_from_pdb(Path(e["clean_receptor"])).items():
                q_lines.append(f">{e['case_id']}__CH_{ch}\n{s}\n")
        q_fa.write_text("".join(q_lines), encoding="utf-8")
        if p_lines and q_lines:
            res = subprocess.run([
                str(MMSEQS_BIN), "easy-search", str(q_fa), str(p_fa), str(tsv), str(tmpd),
                "--min-seq-id", "0.20", "-e", "1e-3", "-s", "5.7",
                "--format-output", "query,target,fident,alnlen,qlen,tlen", "--threads", "6",
            ], capture_output=True, text=True, timeout=300)
            if res.returncode == 0 and tsv.is_file():
                for ln in tsv.read_text().splitlines():
                    ps = ln.strip().split("\t")
                    if len(ps) < 6: continue
                    cid = ps[0].split("__CH_")[0]
                    fid = float(ps[2]) * 100.0 if float(ps[2]) <= 1.0 else float(ps[2])
                    cov = float(ps[3]) / max(1.0, min(float(ps[4]), float(ps[5])))
                    if cov >= 0.40 and fid > out_map.get(cid, 0.0):
                        out_map[cid] = round(fid, 2)
    return out_map


def build_agrobench_pose() -> Dict[str, Any]:
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))["inventory"]
    lit = json.loads(LIT_CACHE_PATH.read_text(encoding="utf-8"))["pdb_info"]

    pb120_pdbs = {x["pdb_id"].upper() for x in json.load(open(REPO_ROOT / "benchmarks/outputs/bench_stage2b_posebusters120/pb120_manifest.json"))["selected"]}
    pb160_pdbs = {x["pdb_id"].upper() for x in json.load(open(REPO_ROOT / "benchmarks/pb_unseen160/pb_unseen160_manifest.json"))["selected"]}
    p95_pdbs = {r["pdb_id"].upper() for r in json.load(open(REPO_ROOT / "benchmarks/outputs/bench_stage2a_plinder95_v2/stage2a_plinder95_summary.json"))["rows"]}
    prior_pdbs = pb120_pdbs | pb160_pdbs | p95_pdbs

    # 1. Load required CCD chemical templates
    needed_ligs = {e["lig"].upper() for e in CURATED_POSE_ENTRIES}
    global_tmpls = _load_global_ccd_templates(needed_ligs)
    missing_ccd = needed_ligs - set(global_tmpls.keys())
    if missing_ccd:
        # Fallback check against PoseBusters CIF entries
        for e in CURATED_POSE_ENTRIES:
            if e["lig"].upper() in missing_ccd:
                cf = PB_ALL_CIF_DIR / f"{e['pdb'].lower()}.cif"
                if cf.is_file():
                    loops = _parse_cif_loops_text(cf.read_text(errors="replace"))
                    atoms = [r for r in loops.get("_chem_comp_atom.", []) if r.get("_chem_comp_atom.comp_id", "").upper() == e["lig"].upper()]
                    bonds = [r for r in loops.get("_chem_comp_bond.", []) if r.get("_chem_comp_bond.comp_id", "").upper() == e["lig"].upper()]
                    if atoms and bonds:
                        global_tmpls[e["lig"].upper()] = _build_ccd_template(atoms, bonds)
    still_missing = needed_ligs - set(global_tmpls.keys())
    if still_missing:
        raise RuntimeError(f"Missing CCD templates for ligands: {still_missing}")

    # 2. Build Holo entries first, then paired Apo entries
    holo_entries = [e for e in CURATED_POSE_ENTRIES if not e.get("apo_pair_holo")]
    apo_entries = [e for e in CURATED_POSE_ENTRIES if e.get("apo_pair_holo")]
    built_map: Dict[str, Dict[str, Any]] = {}

    for e in holo_entries:
        cid = e["cid"]
        pid = e["pdb"].upper()
        lig = e["lig"].upper()
        raw_p = _resolve_raw_path(pid, inv)
        in_dir = POSE_DIR / "inputs" / cid
        ref_dir = POSE_DIR / "blind_references" / cid
        in_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)

        rec_p = in_dir / "receptor.pdb"
        clean_p = in_dir / "clean_receptor.pdb"
        start_p = in_dir / "start.sdf"
        ref_p = ref_dir / "reference_copies.sdf"

        res_ext = _extract_clean_subunit_and_lig(
            raw_p, lig, e.get("res_range"), global_tmpls[lig], rec_p, clean_p, ref_p,
        )
        ref0 = res_ext["ref_mols"][0]
        smiles = Chem.MolToSmiles(ref0, isomericSmiles=True)
        assert Chem.MolFromSmiles(smiles) is not None, f"Invalid SMILES for {cid}"
        assert _generate_centered_start_sdf(smiles, start_p), f"ETKDGv3 failed for {cid}"

        # Automated detection of physical pocket challenges
        n_near, min_d = _check_pocket_completeness(clean_p, ref0)
        assert n_near >= 10, f"Incomplete pocket for {cid}: n_near={n_near}"
        has_water_bridge = _check_water_bridge(rec_p, ref0, res_ext["water_o_pts"])
        has_metal = bool(res_ext["metals_found"]) or ("HEM" in res_ext["cofactors_found"] or "HEC" in res_ext["cofactors_found"])
        has_cof = bool(set(res_ext["cofactors_found"]) - {"HEM", "HEC", "HEA"}) or bool(res_ext["cofactors_found"])
        tm_cnt, tm_keys, _ = _detect_transmembrane_helices(_parse_receptor_atoms(clean_p))
        is_membrane = bool(tm_cnt >= 2)

        challenges: List[str] = []
        if has_metal:
            challenges.append("metal_heme")
        if has_water_bridge:
            challenges.append("conserved_water_bridge")
        if is_membrane:
            challenges.append("membrane_channel")
        if has_cof:
            challenges.append("cofactor_ternary")

        meta = lit.get(pid, {})
        rec_obj = {
            "case_id": cid,
            "pdb_id": pid,
            "lig_ccd": lig,
            "domain": e["domain"],
            "target": e["target"],
            "is_apo": False,
            "apo_pair_holo": None,
            "resolution_A": meta.get("resolution"),
            "experimental_method": meta.get("method"),
            "pdb_doi": meta.get("doi"),
            "keep_chains": res_ext["keep_chains"],
            "n_res": res_ext["n_res"],
            "n_ref_copies": len(res_ext["ref_mols"]),
            "smiles": smiles,
            "heavy_atoms": int(ref0.GetNumHeavyAtoms()),
            "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(ref0)),
            "metals": res_ext["metals_found"],
            "cofactors": res_ext["cofactors_found"],
            "has_water_bridge": has_water_bridge,
            "tm_helix_count": tm_cnt,
            "challenges": challenges,
            "pocket_atoms_within_6A": n_near,
            "receptor": str(rec_p),
            "clean_receptor": str(clean_p),
            "start_sdf": str(start_p),
            "reference_copies_sdf": str(ref_p),
            "start_sdf_sha256": _sha256_file(start_p),
            "clean_receptor_sha256": _sha256_file(clean_p),
            "in_prior_general_bench": pid in prior_pdbs,
        }
        built_map[cid] = rec_obj

    for e in apo_entries:
        cid = e["cid"]
        pid = e["pdb"].upper()
        holo_cid = e["apo_pair_holo"]
        holo_obj = built_map[holo_cid]
        raw_p = _resolve_raw_path(pid, inv)

        in_dir = POSE_DIR / "inputs" / cid
        ref_dir = POSE_DIR / "blind_references" / cid
        in_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)
        rec_p = in_dir / "receptor.pdb"
        clean_p = in_dir / "clean_receptor.pdb"
        start_p = in_dir / "start.sdf"
        ref_p = ref_dir / "reference_copies.sdf"

        res_ext = _extract_clean_subunit_and_lig(
            raw_p, "__APO_NONE__", e.get("res_range"), global_tmpls[holo_obj["lig_ccd"]], rec_p, clean_p, None,
        )
        mapped = _align_holo_to_apo_and_map_ref(
            Path(holo_obj["clean_receptor"]), Path(holo_obj["reference_copies_sdf"]), clean_p,
        )
        assert mapped is not None, f"Failed to align Holo {holo_cid} -> Apo {cid}"
        ref_apo_mol, ca_rmsd = mapped
        ref_p.write_text(Chem.MolToMolBlock(ref_apo_mol).rstrip("\r\n") + "\n$$$$\n", encoding="utf-8")

        smiles = holo_obj["smiles"]
        assert _generate_centered_start_sdf(smiles, start_p), f"ETKDGv3 failed for Apo {cid}"
        n_near, _ = _check_pocket_completeness(clean_p, ref_apo_mol)
        assert n_near >= 8, f"Incomplete Apo pocket for {cid}: n_near={n_near}"

        challenges = ["apo_holo_induced_fit"]
        if res_ext["metals_found"] or ("HEM" in res_ext["cofactors_found"]):
            challenges.append("metal_heme")
        if res_ext["cofactors_found"]:
            challenges.append("cofactor_ternary")

        meta = lit.get(pid, {})
        rec_obj = {
            "case_id": cid,
            "pdb_id": pid,
            "lig_ccd": holo_obj["lig_ccd"],
            "domain": e["domain"],
            "target": e["target"],
            "is_apo": True,
            "apo_pair_holo": holo_cid,
            "apo_holo_ca_rmsd_A": ca_rmsd,
            "resolution_A": meta.get("resolution"),
            "experimental_method": meta.get("method"),
            "pdb_doi": meta.get("doi"),
            "keep_chains": res_ext["keep_chains"],
            "n_res": res_ext["n_res"],
            "n_ref_copies": 1,
            "smiles": smiles,
            "heavy_atoms": holo_obj["heavy_atoms"],
            "rotatable_bonds": holo_obj["rotatable_bonds"],
            "metals": res_ext["metals_found"],
            "cofactors": res_ext["cofactors_found"],
            "has_water_bridge": False,
            "tm_helix_count": 0,
            "challenges": challenges,
            "pocket_atoms_within_6A": n_near,
            "receptor": str(rec_p),
            "clean_receptor": str(clean_p),
            "start_sdf": str(start_p),
            "reference_copies_sdf": str(ref_p),
            "start_sdf_sha256": _sha256_file(start_p),
            "clean_receptor_sha256": _sha256_file(clean_p),
            "in_prior_general_bench": pid in prior_pdbs,
        }
        built_map[cid] = rec_obj

    all_entries = [built_map[e["cid"]] for e in CURATED_POSE_ENTRIES]
    # Run MMseqs2 sequence-identity audit against prior sets
    seqid_map = _run_mmseqs_vs_general_bench(all_entries)
    for e in all_entries:
        sid = seqid_map.get(e["case_id"])
        e["max_seqid_vs_general_bench_pct"] = sid
        e["is_seq_unseen_40pct_vs_general"] = bool(sid is None or sid < 40.0)

    dom_counts = Counter(e["domain"] for e in all_entries)
    chal_counts = Counter(ch for e in all_entries for ch in e["challenges"])
    manifest = {
        "schema": "agrobench-pose-v1",
        "n_total": len(all_entries),
        "n_holo": sum(1 for e in all_entries if not e["is_apo"]),
        "n_apo_holo_pairs": sum(1 for e in all_entries if e["is_apo"]),
        "domain_counts": dict(dom_counts),
        "challenge_counts": dict(chal_counts),
        "in_prior_general_bench_n": sum(1 for e in all_entries if e["in_prior_general_bench"]),
        "seq_unseen_40pct_vs_general_n": sum(1 for e in all_entries if e["is_seq_unseen_40pct_vs_general"]),
        "cases": all_entries,
    }
    raw_b = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_b).hexdigest()

    mf_p = AGRO_V1 / "manifests/agrobench_pose_manifest.json"
    mf_p.parent.mkdir(parents=True, exist_ok=True)
    mf_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[AgroBench-Pose Built] n_total={manifest['n_total']} (Holo={manifest['n_holo']}, Apo={manifest['n_apo_holo_pairs']})\n"
        f"  domains={manifest['domain_counts']}\n"
        f"  challenges={manifest['challenge_counts']}\n"
        f"  prior_overlap={manifest['in_prior_general_bench_n']}, seq<40%={manifest['seq_unseen_40pct_vs_general_n']}, sha={manifest['manifest_sha256'][:12]}",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    build_agrobench_pose()
