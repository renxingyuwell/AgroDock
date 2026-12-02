#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained evaluation and baseline helper utilities for AgroBench v1.0."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from Bio.PDB import PDBParser

REPO_ROOT = Path(os.environ.get("AGRODOCK_REPO_ROOT") or Path(__file__).resolve().parents[3]).resolve()
DATA_ROOT = Path(os.environ.get("AGROBENCH_DATA_DIR") or (REPO_ROOT / "benchmarks" / "agrobench_v1")).resolve()

OBABEL_BIN = os.environ.get("AGRODOCK_OBABEL_BIN") or shutil.which("obabel") or "/usr/bin/obabel"
VINA_BIN = os.environ.get("AGRODOCK_VINA_BIN") or shutil.which("vina") or "/usr/bin/vina"
GNINA_BIN = os.environ.get("AGRODOCK_GNINA_BIN") or shutil.which("gnina") or "/usr/local/bin/gnina"
BOLTZ_PYTHON = os.environ.get("AGRODOCK_BOLTZ_PYTHON") or "boltz"
BOLTZ_BIN = os.environ.get("AGRODOCK_BOLTZ_BIN") or shutil.which("boltz") or "boltz"
BOLTZ_CACHE = os.environ.get("AGRODOCK_BOLTZ_CACHE") or str(Path.home() / ".cache" / "boltz")
INTERFORMER_PY = Path(os.environ.get("INTERFORMER_PYTHON") or "python3")
INTERFORMER_REPO = Path(os.environ.get("INTERFORMER_REPO") or (REPO_ROOT / "external" / "Interformer"))
GLOBAL_CCD_CIF = Path(os.environ.get("AGRODOCK_LOCAL_CCD_CIF") or (DATA_ROOT / "cache" / "components.cif"))



# --- Consensus & ligand descriptors ---

def _calc_rotatable_bonds(sdf_blk: str) -> int:
    m = mol_from_sdf(sdf_blk)
    if m is None:
        return 0
    try:
        ms = Chem.Mol(m)
        Chem.SanitizeMol(ms)
        return int(rdMolDescriptors.CalcNumRotatableBonds(ms))
    except Exception:
        return 0


def _dict_to_pose_ns(p: dict) -> SimpleNamespace:
    return SimpleNamespace(
        mode=p.get("mode"),
        affinity=p.get("affinity"),
        rmsd_lb=p.get("rmsd_lb", 0.0),
        rmsd_ub=p.get("rmsd_ub", 0.0),
        pdbqt_content=p.get("pdbqt_content", ""),
        sdf_content=p.get("sdf_content", ""),
        interaction_summary=dict(p.get("interaction_summary") or {}),
    )



# --- MSA batch retrieval helpers ---

def _batch_fetch_mmseqs2_msas(seq_items: List[Tuple[str, str]], cache_root: Path) -> Dict[str, Path]:
    """Fetch and clean MSAs via ColabFold MMseqs2 API, returning {sid: cleaned_a3m_path}."""
    missing: List[Tuple[str, str]] = []
    ready: Dict[str, Path] = {}
    for sid, seq in seq_items:
        cleaned_p = cache_root / sid / "cleaned_input.a3m"
        if cleaned_p.is_file() and cleaned_p.stat().st_size > 100:
            ready[sid] = cleaned_p
        elif seq:
            missing.append((sid, seq))
    if not missing:
        return ready

    unique_seqs: List[str] = []
    for _, sq in missing:
        if sq not in unique_seqs:
            unique_seqs.append(sq)

    with tempfile.TemporaryDirectory(prefix="b1_msa_") as td:
        td_p = Path(td)
        seq_json = td_p / "seqs.json"
        out_json = td_p / "a3ms.json"
        seq_json.write_text(json.dumps(unique_seqs), encoding="utf-8")
        helper = (
            "import json; from pathlib import Path; from boltz.data.msa.mmseqs2 import run_mmseqs2; "
            f"seqs=json.loads(Path('{seq_json}').read_text()); "
            f"res=run_mmseqs2(seqs, prefix='{td_p}/mmseqs', use_env=True); "
            f"Path('{out_json}').write_text(json.dumps({{s: a for s, a in zip(seqs, res)}}))"
        )
        print(f"[MSA Batch] Fetching MMseqs2 alignments for {len(unique_seqs)} unique sequences...", flush=True)
        proc = subprocess.run([str(BOLTZ_PYTHON), "-c", helper], capture_output=True, text=True, timeout=600)
        if proc.returncode != 0 or not out_json.is_file():
            print(f"[MSA Batch] Warning: MMseqs2 failed ({proc.stderr[-300:]})", flush=True)
            return ready
        a3m_map = json.loads(out_json.read_text(encoding="utf-8"))
        for sid, sq in missing:
            raw_txt = a3m_map.get(sq)
            if not raw_txt:
                continue
            sdir = cache_root / sid
            sdir.mkdir(parents=True, exist_ok=True)
            raw_p = sdir / "raw_uniref.a3m"
            raw_p.write_text(raw_txt, encoding="utf-8")
            cl = clean_a3m_for_protenix(raw_p, sq, sdir / "cleaned_input.a3m", max_seqs=1024)
            if cl is not None:
                ready[sid] = cl
    return ready



# --- Mutation & agricultural physics helpers ---

_AGRODOCK_WT_CAL = False

def _build_mutant_preserving_hets(
    wt_rec: Path,
    mut_spec: List[Dict[str, Any]],
    out_pdb: Path,
    *,
    context_ligand_sdf: Optional[str] = None,
) -> Path:
    """Apply PDBFixer point mutation, rotamer selection, and local OpenMM relaxation while preserving HETATMs."""
    if out_pdb.is_file() and out_pdb.stat().st_size > 200:
        return out_pdb
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    lines = wt_rec.read_text(errors="replace").splitlines()
    prot_lines = [ln for ln in lines if not ln.startswith("HETATM")]
    het_lines = [ln for ln in lines if ln.startswith("HETATM")]
    prot_only = out_pdb.parent / (out_pdb.stem + "_prot_only.pdb")
    prot_mut_only = out_pdb.parent / (out_pdb.stem + "_prot_mut_only.pdb")
    prot_only.write_text("\n".join(prot_lines) + "\nEND\n", encoding="utf-8")
    res = build_mutant_receptor(
        str(prot_only), mut_spec, str(prot_mut_only),
        minimize_steps=250, local_sphere_relax=True,
        context_ligand_sdf=context_ligand_sdf,
    )
    mut_prot_lines = [
        ln for ln in Path(res["mutant_receptor_path"]).read_text(errors="replace").splitlines()
        if not ln.startswith("END")
    ]
    out_pdb.write_text("\n".join(mut_prot_lines + het_lines + ["END"]) + "\n", encoding="utf-8")
    return out_pdb


def _find_distal_control(wt_pdb: Path, center: List[float], target_chain: str, avoid_resnums: set[int]) -> Dict[str, Any]:
    """Select a neutral surface GLY/ALA residue 22-35 A from the pocket as a distal negative control."""
    for ln in wt_pdb.read_text(errors="replace").splitlines():
        if not ln.startswith("ATOM  ") or ln[12:16].strip() != "CA":
            continue
        ch = ln[21].strip()
        if ch != target_chain:
            continue
        rname = ln[17:20].strip()
        rnum = int(ln[22:26].strip())
        if rname not in ("GLY", "ALA") or any(abs(rnum - a) < 18 for a in avoid_resnums):
            continue
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        dist = float(np.linalg.norm(xyz - np.asarray(center)))
        if 22.0 <= dist <= 36.0:
            return {
                "chain": ch, "residue_number": rnum, "wild_type": rname,
                "mutant": "VAL" if rname == "ALA" else "ALA",
                "dist_to_pocket_A": round(dist, 2),
            }
    raise RuntimeError(f"Cannot find distal control residue in {wt_pdb} chain {target_chain}")


def _gnina_dock_modes(
    rec_pdb: Path,
    lig_sdf: Path,
    center: List[float],
    out_sdf: Path,
    *,
    box_size: float = 18.0,
    num_modes: int = 20,
    exhaustiveness: int = 10,
    gpu: int = 0,
) -> List[Dict[str, Any]]:
    if not (out_sdf.is_file() and out_sdf.stat().st_size > 100):
        cmd = [
            GNINA_BIN,
            "-r", str(rec_pdb),
            "-l", str(lig_sdf),
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(box_size),
            "--size_y", str(box_size),
            "--size_z", str(box_size),
            "--num_modes", str(num_modes),
            "--exhaustiveness", str(exhaustiveness),
            "--seed", "42",
            "--cpu", "4",
            "--scoring", "vinardo",
            "--cnn_scoring", "rescore",
            "-o", str(out_sdf),
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
    sup = Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=False)
    rows = []
    for i, m in enumerate(sup, start=1):
        if m is None:
            continue
        props = m.GetPropsAsDict()
        blk = Chem.MolToMolBlock(m) + "\n$$$$\n"
        rows.append({
            "index": i,
            "affinity": float(props.get("minimizedAffinity", 0.0)),
            "cnn_score": float(props.get("CNNscore", 0.0)),
            "cnn_affinity": float(props.get("CNNaffinity", 0.0)),
            "sdf": blk,
        })
    return rows


def _prepare_matched_wt_preserving_hets(raw_wt: Path, out_matched_wt: Path) -> Path:
    """Prepare matched WT receptor preserving all HETATM cofactors and heavy atoms."""
    if out_matched_wt.is_file() and out_matched_wt.stat().st_size > 200:
        return out_matched_wt
    prepare_matched_wt_receptor(str(raw_wt), str(out_matched_wt))
    return out_matched_wt


def _select_pose_with_agro_physics(
    rec_pdb: Path,
    poses: List[Dict[str, Any]],
    *,
    enable_metal_refine: bool = True,
    gpu: int = 0,
    use_mmgbsa_calibration: Optional[bool] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Return Native GNINA Top-1 pose, AgroDock physics-gated Top-1 pose, and gating metadata."""
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa

    if use_mmgbsa_calibration is None:
        use_mmgbsa_calibration = bool(_AGRODOCK_WT_CAL)
    use_cal = bool(use_mmgbsa_calibration)

    native_top1 = poses[0]
    eval_pool = poses
    if enable_metal_refine and poses:
        eval_pool = refine_metal_coordination_pool(rec_pdb, poses, top_k=3, device_index=str(gpu))

    mm_cache: Dict[int, float] = {}
    if use_cal and eval_pool:
        # Rescore top-6 physical candidates with fast local-sphere MM/GBSA
        pre_sorted = sorted(
            enumerate(eval_pool),
            key=lambda kv: float(kv[1].get("affinity") or 0.0) - 4.0 * float(kv[1].get("cnn_score") or 0.0),
        )[:6]
        for idx_p, p in pre_sorted:
            mm_res = compute_single_trajectory_mmgbsa(
                rec_pdb, p["sdf"], minimize_steps=80, device_index=str(gpu),
            )
            if mm_res.get("available") and mm_res.get("strain_adjusted_score_kcal") is not None:
                mm_cache[idx_p] = float(mm_res["strain_adjusted_score_kcal"])

    scored = []
    for idx_p, p in enumerate(eval_pool):
        plip = PLIPAnalyzer.analyze_complex(str(rec_pdb), p["sdf"]) or {}
        gate = evaluate_agro_trust_gate(
            receptor_pdb_path=rec_pdb,
            ligand_sdf_block=p["sdf"],
            affinity_vinardo=p["affinity"],
            cnn_score=p["cnn_score"],
            posebusters_valid=True,
            plip_summary=plip,
        )
        mg = gate.get("metal_coordination") or {}
        sp = gate.get("special_interactions") or {}
        ciq_s = float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0)
        # Interpretable physical composite selection score
        aff_w = 1.5 if use_cal else 1.0
        cnn_w = 6.5 if use_cal else 8.0
        ciq_w = 4.0 if use_cal else 6.0
        score = (
            cnn_w * float(p["cnn_score"])
            + (-aff_w) * float(p["affinity"])
            + ciq_w * ciq_s
            + 4.0 * float(gate.get("calibrated_confidence") or 0.0)
        )
        if use_cal and idx_p in mm_cache and not mg.get("metal_present_in_pocket"):
            score += 0.18 * (-max(-60.0, float(mm_cache[idx_p])))
        if mg.get("metal_clash"):
            score -= 50.0
        elif mg.get("bidentate_chelation"):
            score += 8.0
        elif mg.get("metal_coordinated"):
            score += 5.5
        elif mg.get("metal_coordination_missed"):
            score -= 6.0
        if sp.get("has_pi_sandwich"):
            score += 2.5
        score += min(2.0, 1.0 * float(sp.get("halogen_bond_count") or 0))
        scored.append((score, p, gate))

    scored.sort(key=lambda x: x[0], reverse=True)
    _, agro_top1, agro_gate = scored[0]
    return native_top1, agro_top1, agro_gate



# --- Pose classification & confirmation helpers ---

def _classify_subset_zero_leak(rec_pdb: Path) -> str:
    txt = rec_pdb.read_text(encoding="utf-8", errors="ignore")
    chains = {ln[21] for ln in txt.splitlines() if ln.startswith("ATOM  ") and len(ln) > 21}
    hets = {
        ln[17:20].strip()
        for ln in txt.splitlines()
        if ln.startswith("HETATM") and ln[17:20].strip() not in ("HOH", "WAT")
    }
    if len(chains) > 1 or hets:
        return "cofactor_or_multichain"
    return "single_chain_apo_or_holo"


def _pick_holdout_top1_boltz_pose(bz_sdir: Path, rec_pdb: Path) -> Tuple[str, Dict[str, Any]]:
    """Select holo Top-1 candidate from Boltz confidence and GNINA --score_only."""
    bdir = bz_sdir / "work" / "boltz_cofold"
    pred_dir = bdir / "output" / "boltz_results_study" / "predictions" / "study"
    cands: List[Dict[str, Any]] = []
    for m_idx in range(5):
        mdir = bdir / f"study_model_{m_idx}"
        sdf_p = mdir / "ligand_local_min.sdf"
        if not sdf_p.is_file():
            sdf_p = mdir / "ligand_aligned.sdf"
        if not sdf_p.is_file():
            continue
        conf_p = pred_dir / f"confidence_study_model_{m_idx}.json"
        conf = json.loads(conf_p.read_text(encoding="utf-8")) if conf_p.is_file() else {}
        sc = _gnina_score_only(rec_pdb, sdf_p)
        cands.append({
            "idx": m_idx,
            "sdf": sdf_p.read_text(errors="replace"),
            "conf_score": float(conf.get("confidence_score") or 0.0),
            "lig_iptm": float(conf.get("ligand_iptm") or conf.get("iptm") or 0.0),
            "vinardo": sc.get("vinardo"),
            "cnn": sc.get("cnnscore"),
        })
    if not cands:
        fb = bz_sdir / "fallback_pose0.sdf"
        if fb.is_file():
            sc = _gnina_score_only(rec_pdb, fb)
            return fb.read_text(errors="replace"), {"idx": 0, "vinardo": sc.get("vinardo"), "cnn": sc.get("cnnscore"), "lig_iptm": 0.0}
        return "", {}
    cands.sort(key=lambda x: (float(x["cnn"] or 0.0) >= 0.70, float(x["cnn"] or 0.0), float(x["lig_iptm"] or 0.0)), reverse=True)
    return cands[0]["sdf"], cands[0]



# --- External docking baseline helpers ---

def _first_sdf_block(sdf_path: Path) -> str:
    if not sdf_path.is_file():
        return ""
    txt = sdf_path.read_text(encoding="utf-8", errors="replace")
    sup = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    for m in sup:
        if m is not None:
            return Chem.MolToMolBlock(m) + "\n$$$$\n"
    if "$$$$" in txt:
        return txt.split("$$$$", 1)[0] + "\n$$$$\n"
    return txt


def _filter_vina_pdbqt(src_pdbqt: Path, dst_pdbqt: Path) -> Path:
    """Strip unsupported transition-metal HETATMs as an AutoDock Vina retry fallback."""
    valid_ad4 = {"H", "HD", "HS", "C", "A", "N", "NA", "NS", "OA", "OS", "F", "MG", "P", "SA", "S", "CL", "CA", "MN", "FE", "ZN", "BR", "I"}
    kept = []
    for ln in src_pdbqt.read_text(errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            parts = ln.split()
            atype = parts[-1].upper() if parts else ""
            if atype not in valid_ad4:
                continue
        kept.append(ln)
    dst_pdbqt.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return dst_pdbqt


def _lig_to_pdbqt_meeko(start_sdf: Path, lig_pdbqt: Path) -> bool:
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore

        mol = Chem.MolFromMolFile(str(start_sdf), removeHs=False, sanitize=True)
        if mol is None:
            return False
        if mol.GetNumAtoms() == Chem.RemoveHs(mol).GetNumAtoms():
            mol = Chem.AddHs(mol, addCoords=True)
        else:
            # Ensure explicit 3D coordinates for all hydrogens
            mol = Chem.AddHs(Chem.RemoveHs(mol), addCoords=True)
        prep = MoleculePreparation()
        setups = prep.prepare(mol)
        if not setups:
            return False
        pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setups[0])
        if is_ok and pdbqt_str:
            lig_pdbqt.write_text(pdbqt_str, encoding="utf-8")
            return True
    except Exception:
        pass
    return False


def _pdbqt_top1_to_sdf_meeko(out_pdbqt: Path, start_sdf: Path) -> str:
    txt = out_pdbqt.read_text(errors="replace")
    models = txt.split("ENDMDL")
    top1_pdbqt = models[0] + ("ENDMDL\n" if len(models) > 1 else "")
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate  # type: ignore

        pmol = PDBQTMolecule(top1_pdbqt)
        rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
        if rdmols and rdmols[0] is not None:
            m = Chem.RemoveHs(rdmols[0])
            return Chem.MolToMolBlock(m) + "\n$$$$\n"
    except Exception:
        pass
    # Fallback: obabel conversion with template bond-order assignment
    try:
        from rdkit.Chem import AllChem

        with tempfile.TemporaryDirectory(prefix="vina_fb_") as td:
            p1 = Path(td) / "top1.pdbqt"
            s1 = Path(td) / "top1.sdf"
            p1.write_text(top1_pdbqt, encoding="utf-8")
            subprocess.run([OBABEL_BIN, str(p1), "-O", str(s1)], check=False, capture_output=True, text=True, timeout=30)
            ref = Chem.MolFromMolFile(str(start_sdf), removeHs=True, sanitize=True)
            back = Chem.MolFromMolFile(str(s1), sanitize=False, removeHs=False)
            if ref is not None and back is not None:
                back_noh = Chem.RemoveHs(back, sanitize=False)
                assigned = AllChem.AssignBondOrdersFromTemplate(ref, back_noh)
                return Chem.MolToMolBlock(assigned) + "\n$$$$\n"
    except Exception:
        pass
    return ""


def _run_autodock_vina(rec_pdb: Path, start_sdf: Path, center: List[float], work_dir: Path, cpu: int = 8) -> Tuple[str, str]:
    """Run AutoDock Vina v1.2.5 blind pocket docking with Meeko preparation."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = work_dir / "vina_top1.sdf"
    meta_p = work_dir / "vina_meta.json"
    if meta_p.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        return (out_sdf.read_text(errors="replace") if out_sdf.is_file() else ""), str(m.get("status") or "cached")

    with tempfile.TemporaryDirectory(prefix="vina_95_") as td:
        tdir = Path(td)
        lig_pdbqt = tdir / "lig.pdbqt"
        rec_pdbqt = tdir / "rec.pdbqt"
        out_pdbqt = tdir / "out.pdbqt"

        used_meeko = _lig_to_pdbqt_meeko(start_sdf, lig_pdbqt)
        if not used_meeko:
            subprocess.run([OBABEL_BIN, str(start_sdf), "-O", str(lig_pdbqt)], check=False, capture_output=True, text=True, timeout=60)
        if not lig_pdbqt.is_file() or lig_pdbqt.stat().st_size == 0:
            meta_p.write_text(json.dumps({"status": "lig_pdbqt_failed"}), encoding="utf-8")
            return "", "lig_pdbqt_failed"

        subprocess.run([OBABEL_BIN, str(rec_pdb), "-xr", "-O", str(rec_pdbqt)], check=False, capture_output=True, text=True, timeout=120)
        if not rec_pdbqt.is_file() or rec_pdbqt.stat().st_size == 0:
            rec_prot = _sanitize_pdb_protein_only(rec_pdb, tdir / "rec_prot.pdb")
            subprocess.run([OBABEL_BIN, str(rec_prot), "-xr", "-O", str(rec_pdbqt)], check=False, capture_output=True, text=True, timeout=120)
        if not rec_pdbqt.is_file() or rec_pdbqt.stat().st_size == 0:
            meta_p.write_text(json.dumps({"status": "obabel_rec_failed"}), encoding="utf-8")
            return "", "obabel_rec_failed"

        def _invoke_vina(rp: Path) -> subprocess.CompletedProcess:
            cmd = [
                VINA_BIN,
                "--receptor", str(rp),
                "--ligand", str(lig_pdbqt),
                "--center_x", f"{center[0]:.3f}",
                "--center_y", f"{center[1]:.3f}",
                "--center_z", f"{center[2]:.3f}",
                "--size_x", "26", "--size_y", "26", "--size_z", "26",
                "--exhaustiveness", "8",
                "--num_modes", "9",
                "--seed", "42",
                "--cpu", str(cpu),
                "--out", str(out_pdbqt),
            ]
            return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)

        res = _invoke_vina(rec_pdbqt)
        status = "ok"
        if res.returncode != 0 or not out_pdbqt.is_file():
            rec_flt = _filter_vina_pdbqt(rec_pdbqt, tdir / "rec_flt.pdbqt")
            res2 = _invoke_vina(rec_flt)
            if res2.returncode == 0 and out_pdbqt.is_file():
                status = "ok_filtered_het"
            else:
                rec_prot = _sanitize_pdb_protein_only(rec_pdb, tdir / "rec_prot.pdb")
                rec_prot_pq = tdir / "rec_prot.pdbqt"
                subprocess.run([OBABEL_BIN, str(rec_prot), "-xr", "-O", str(rec_prot_pq)], check=False, capture_output=True, text=True, timeout=120)
                res3 = _invoke_vina(rec_prot_pq) if rec_prot_pq.is_file() else res2
                status = "ok_protein_only" if (res3.returncode == 0 and out_pdbqt.is_file()) else f"vina_err:{(res3.stderr or '')[:80]}"

        sdf_txt = ""
        if out_pdbqt.is_file() and out_pdbqt.stat().st_size > 0:
            sdf_txt = _pdbqt_top1_to_sdf_meeko(out_pdbqt, start_sdf)
            if sdf_txt:
                out_sdf.write_text(sdf_txt, encoding="utf-8")
            else:
                status = "sdf_restore_failed"
        meta_p.write_text(json.dumps({"status": status}), encoding="utf-8")
        return sdf_txt, status


def _run_standalone_gnina(rec_pdb: Path, start_sdf: Path, center: List[float], work_dir: Path, gpu: int) -> Tuple[str, str]:
    """Run Standalone GNINA v1.3.2 (--cnn_scoring rescore, --exhaustiveness 8)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = work_dir / "gnina_top1.sdf"
    meta_p = work_dir / "gnina_meta.json"
    if meta_p.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        return (out_sdf.read_text(errors="replace") if out_sdf.is_file() else ""), str(m.get("status") or "cached")

    with tempfile.TemporaryDirectory(prefix="gnina_95_") as td:
        raw_out = Path(td) / "raw_out.sdf"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu))
        cmd = [
            GNINA_BIN,
            "-r", str(rec_pdb),
            "-l", str(start_sdf),
            "--center_x", f"{center[0]:.3f}",
            "--center_y", f"{center[1]:.3f}",
            "--center_z", f"{center[2]:.3f}",
            "--size_x", "26", "--size_y", "26", "--size_z", "26",
            "--exhaustiveness", "8",
            "--num_modes", "9",
            "--seed", "42",
            "--cnn_scoring", "rescore",
            "--device", "0",
            "-o", str(raw_out),
        ]
        res = subprocess.run(cmd, env=env, check=False, capture_output=True, text=True, timeout=360)
        sdf_txt = _first_sdf_block(raw_out)
        status = "ok" if (res.returncode == 0 and sdf_txt) else f"gnina_err:{res.returncode}"
        if sdf_txt:
            out_sdf.write_text(sdf_txt, encoding="utf-8")
        meta_p.write_text(json.dumps({"status": status}), encoding="utf-8")
        return sdf_txt, status


def _sanitize_pdb_protein_only(src_pdb: Path, dst_pdb: Path) -> Path:
    lines = [ln for ln in src_pdb.read_text(errors="replace").splitlines() if ln.startswith("ATOM  ")]
    dst_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return dst_pdb



# --- Boltz-2 affinity baseline helpers ---

def _extract_boltz_entities(pdb_path: Path, lig_smiles: str) -> Dict[str, Any]:
    """Extract unique protein chains and non-water cofactor CCDs for Boltz-2 YAML generation."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("rec", str(pdb_path))
    model = struct[0]
    used_ids: set[str] = set()
    proteins: List[Dict[str, str]] = []
    cofactors: List[Dict[str, str]] = []

    for ch in model:
        aa_chars: List[str] = []
        for res in ch:
            if res.id[0] == " " and res.resname.strip() in AA3TO1:
                aa_chars.append(AA3TO1[res.resname.strip()])
        if aa_chars:
            cid = ch.id.strip() or "A"
            if cid in used_ids:
                for cand in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
                    if cand not in used_ids:
                        cid = cand
                        break
            used_ids.add(cid)
            proteins.append({"id": cid, "sequence": "".join(aa_chars)})

    # Collect non-water HETATM CCD codes
    pool_ids = [c for c in "EFGHIJKLMNOPQRSTUVWXYZ0123456789ABCD" if c != "L"]
    for ch in model:
        for res in ch:
            if res.id[0].startswith("H_"):
                ccd = res.resname.strip()
                if not ccd or ccd in ("HOH", "WAT", "DOD"):
                    continue
                cid = None
                for cand in pool_ids:
                    if cand not in used_ids:
                        cid = cand
                        used_ids.add(cand)
                        break
                if cid:
                    cofactors.append({"id": cid, "ccd": ccd})

    return {"proteins": proteins, "cofactors": cofactors, "ligand_smiles": lig_smiles}


def _build_boltz2_aff_yaml(pdb_path: Path, lig_sdf: Path, yml_path: Path) -> None:
    lig_mol = Chem.MolFromMolFile(str(lig_sdf), removeHs=True, sanitize=True)
    smi = Chem.MolToSmiles(lig_mol)
    ent = _extract_boltz_entities(pdb_path, smi)
    lines = ["version: 1", "sequences:"]
    for pr in ent["proteins"]:
        lines.extend(["  - protein:", f"      id: {pr['id']}", f"      sequence: {pr['sequence']}"])
    for cf in ent["cofactors"]:
        lines.extend(["  - ligand:", f"      id: {cf['id']}", f"      ccd: {cf['ccd']}"])
    lines.extend([
        "  - ligand:",
        "      id: L",
        f"      smiles: {json.dumps(smi)}",
        "properties:",
        "  - affinity:",
        "      binder: L",
    ])
    yml_path.parent.mkdir(parents=True, exist_ok=True)
    yml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ligand_centroid(sdf_path: Path) -> List[float]:
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Cannot parse ligand coords from {sdf_path}")
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    cx = sum(conf.GetAtomPosition(i).x for i in range(n)) / n
    cy = sum(conf.GetAtomPosition(i).y for i in range(n)) / n
    cz = sum(conf.GetAtomPosition(i).z for i in range(n)) / n
    return [cx, cy, cz]


def _parse_boltz2_out_to_meta(out_root: Path, key: str, rc: int, wall_s: float, stderr_txt: str = "") -> Dict[str, Any]:
    out_data: Dict[str, Any] = {"ok": False, "rc": rc, "wall_s": round(wall_s, 2)}
    pred_dir = out_root / key
    if not pred_dir.is_dir():
        cands = list(out_root.rglob(f"affinity_{key}.json"))
        pred_dir = cands[0].parent if cands else out_root
    aff_p = pred_dir / f"affinity_{key}.json"
    conf_p = pred_dir / f"confidence_{key}_model_0.json"
    if not aff_p.is_file():
        affs = list(pred_dir.glob("affinity_*.json"))
        aff_p = affs[0] if affs else aff_p
    if not conf_p.is_file():
        confs = list(pred_dir.glob("confidence_*_model_0.json"))
        conf_p = confs[0] if confs else conf_p
    if aff_p.is_file():
        aj = json.loads(aff_p.read_text(encoding="utf-8"))
        out_data["affinity_pred_value"] = aj.get("affinity_pred_value")
        out_data["affinity_probability_binary"] = aj.get("affinity_probability_binary")
        out_data["ok"] = out_data["affinity_pred_value"] is not None
    if conf_p.is_file():
        cj = json.loads(conf_p.read_text(encoding="utf-8"))
        out_data["ligand_iptm"] = cj.get("ligand_iptm")
        out_data["confidence_score"] = cj.get("confidence_score")
    if (not out_data["ok"]) and stderr_txt:
        out_data["stderr"] = stderr_txt[-300:]
    return out_data



# --- Interformer baseline helpers ---

def _extract_first_sdf(sdf_txt: str) -> str:
    if not sdf_txt or not sdf_txt.strip():
        return ""
    try:
        sup = Chem.SDMolSupplier()
        sup.SetData(sdf_txt, removeHs=False, sanitize=False)
        for m in sup:
            if m is not None:
                return Chem.MolToMolBlock(m) + "\n$$$$\n"
    except Exception:
        pass
    if "$$$$" in sdf_txt:
        return sdf_txt.split("$$$$", 1)[0].rstrip() + "\n$$$$\n"
    return sdf_txt


def _crop_pocket_by_center(clean_pdb: Path, center: Tuple[float, float, float], out_pocket: Path, radius_A: float = 14.0) -> int:
    ctr = np.asarray(center, dtype=float)
    res_lines: Dict[Tuple[str, str], List[str]] = {}
    res_hit: set[Tuple[str, str]] = set()
    for ln in clean_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        rname = ln[17:20].strip().upper()
        if rname in ("HOH", "WAT", "DOD"):
            continue
        ch = ln[21].strip() or "A"
        rkey = ln[22:27]
        res_lines.setdefault((ch, rkey), []).append(ln)
        try:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            if float(np.linalg.norm(xyz - ctr)) <= float(radius_A):
                res_hit.add((ch, rkey))
        except Exception:
            continue
    kept: List[str] = []
    for k, lns in res_lines.items():
        if k in res_hit:
            kept.extend(lns)
    out_pocket.parent.mkdir(parents=True, exist_ok=True)
    out_pocket.write_text("\n".join(kept + ["END"]) + "\n", encoding="utf-8")
    return len(res_hit)


def _translate_mol_to_center(mol: Chem.Mol, center: Tuple[float, float, float]) -> Chem.Mol:
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    pts = np.asarray([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())], dtype=float)
    shift = np.asarray(center, dtype=float) - pts.mean(axis=0)
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts[i, 0] + shift[0]), float(pts[i, 1] + shift[1]), float(pts[i, 2] + shift[2])))
    return m


def _pick_proximal_protein_chain(rec_pdb: Path, pred_sdf_txt: str = "") -> Tuple[str, int, str]:
    """Select nearest receptor chain to predicted ligand SDF without using crystal references."""
    ch0, total_n_res, seq0 = _extract_receptor_chain_and_count(rec_pdb)
    chain_order: List[str] = []
    chain_res: Dict[str, set[str]] = {}
    chain_coords: Dict[str, List[List[float]]] = {}
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        ch = ln[21].strip() or "A"
        if ch not in chain_res:
            chain_order.append(ch)
            chain_res[ch] = set()
            chain_coords[ch] = []
        chain_res[ch].add(ln[22:27].strip())
        try:
            chain_coords[ch].append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        except Exception:
            continue

    if len(chain_order) <= 1 and seq0:
        return ch0, total_n_res, seq0

    prot_chains = [c for c in chain_order if len(chain_res.get(c) or ()) >= 20] or list(chain_order)
    lig_xyz = None
    if pred_sdf_txt and pred_sdf_txt.strip():
        pm = mol_from_sdf(_extract_first_sdf(pred_sdf_txt))
        if pm is not None and pm.GetNumConformers() > 0:
            conf = pm.GetConformer()
            pts = [
                [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                for i in range(pm.GetNumAtoms())
                if pm.GetAtomWithIdx(i).GetAtomicNum() > 1
            ]
            if not pts:
                pts = [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(pm.GetNumAtoms())]
            if pts:
                lig_xyz = np.asarray(pts, dtype=float)

    if lig_xyz is not None:
        scored_chains: List[Tuple[float, int, str]] = []
        for idx_c, c in enumerate(prot_chains):
            pts = chain_coords.get(c) or []
            if not pts:
                min_d = 9999.0
            else:
                arr = np.asarray(pts, dtype=float)
                dists = np.linalg.norm(arr[:, None, :] - lig_xyz[None, :, :], axis=2)
                min_d = float(dists.min())
            scored_chains.append((min_d, idx_c, c))
        scored_chains.sort()
        ordered_chains = [c for _, _, c in scored_chains]
    else:
        ordered_chains = sorted(
            prot_chains,
            key=lambda c: (0 if len(chain_res.get(c) or ()) <= 800 else 1, -len(chain_res.get(c) or ())),
        )

    for c in ordered_chains:
        try:
            c_seq, _ = protein_input(str(rec_pdb), c)
        except Exception:
            c_seq = ""
        if c_seq:
            n_ch_res = len(chain_res.get(c) or ())
            eff_n_res = total_n_res if (len(chain_order) > 1 and total_n_res <= 800 and c == ch0 and seq0) else n_ch_res
            return c, eff_n_res, c_seq

    return ch0, total_n_res, seq0


def _run_interformer_group(
    group_items: List[Tuple[str, Dict[str, Any], List[float]]],
    clean_map: Dict[str, Dict[str, Any]],
    group_dir: Path,
    group_name: str,
    top1_dir: Path,
    gpu: int,
) -> None:
    """Run blind InterFormer docking and affinity reranking in batch with single-case fallback."""
    work = group_dir / "work"
    for d in ("pocket", "uff", "ligand", "infer"):
        (work / d).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "tmp_beta", ignore_errors=True)

    prepared: List[Tuple[str, str, Path]] = []
    for tag, item, p1_ctr in group_items:
        sid = item["system_id"]
        clean_rec = Path(clean_map[sid]["clean_pdb"])
        pkt_p = work / "pocket" / f"{tag}_pocket.pdb"
        n_res = _crop_pocket_by_center(clean_rec, (p1_ctr[0], p1_ctr[1], p1_ctr[2]), pkt_p, radius_A=14.0)
        if n_res < 5:
            _crop_pocket_by_center(clean_rec, (p1_ctr[0], p1_ctr[1], p1_ctr[2]), pkt_p, radius_A=18.0)

        mol_src = Chem.MolFromSmiles(item["smiles"]) if item["smiles"] else None
        if mol_src is None:
            mol_src = Chem.SDMolSupplier(str(item["start_sdf"]), removeHs=True, sanitize=True)[0]
        if mol_src is None:
            continue
        m_emb = Chem.AddHs(Chem.Mol(mol_src))
        rc_emb = AllChem.EmbedMolecule(m_emb, AllChem.ETKDGv3())
        if rc_emb != 0:
            AllChem.EmbedMolecule(m_emb, randomSeed=2026, useRandomCoords=True)
        m_emb = Chem.RemoveHs(m_emb)
        m_ctr = _translate_mol_to_center(m_emb, (p1_ctr[0], p1_ctr[1], p1_ctr[2]))
        Chem.MolToMolFile(m_ctr, str(work / "uff" / f"{tag}_uff.sdf"))
        Chem.MolToMolFile(m_ctr, str(work / "ligand" / f"{tag}_docked.sdf"))
        prepared.append((tag, sid, clean_rec))

    if not prepared:
        return

    dock_csv = work / f"{group_name}_dock.csv"
    with dock_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Target", "Molecule ID"])
        for tag, _, _ in prepared:
            w.writerow([tag, tag])

    energy_dir = group_dir / "energy_out"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)), PYTHONPATH=str(INTERFORMER_REPO / "interformer"), OMP_NUM_THREADS="4,4")
    p_inf = subprocess.run([
        str(INTERFORMER_PY), "inference.py",
        "-test_csv", str(dock_csv),
        "-work_path", str(work),
        "-ensemble", "checkpoints/v0.2_energy_model",
        "-gpus", "1",
        "-batch_size", "1",
        "-posfix", "*val_loss*",
        "-energy_output_folder", str(energy_dir),
        "-reload", "-debug",
    ], cwd=INTERFORMER_REPO, env=env, capture_output=True, text=True, timeout=1800)

    if p_inf.returncode != 0:
        if len(group_items) > 1:
            print(f"[Phase 4 Interformer] {group_name} inference rc={p_inf.returncode}, retrying singletons...", flush=True)
            for sub_i, sub_item in enumerate(group_items):
                _run_interformer_group([sub_item], clean_map, group_dir / f"solo_{sub_i}", f"{group_name}_s{sub_i}", top1_dir, gpu)
            return
        for tag, sid, _ in prepared:
            (top1_dir / f"{sid}.meta.json").write_text(json.dumps({"ok": False, "stage": "energy_inference", "stderr": p_inf.stderr[-600:]}), encoding="utf-8")
        return

    # Reconstruct ligands in isolated subdirectories to avoid shared-directory rmtree collisions
    aff_rows: List[Tuple[str, int]] = []
    rec_poses_by_tag: Dict[str, List[Chem.Mol]] = {}
    for tag, sid, _ in prepared:
        out_sub = f"reconstruct_{tag}"
        subprocess.run([
            str(INTERFORMER_PY), "docking/reconstruct_ligands.py",
            "-y", "--cwd", str(energy_dir),
            "--pdb_id", tag,
            "--output_folder", out_sub,
            "find",
        ], cwd=INTERFORMER_REPO, env=env, capture_output=True, text=True, timeout=600)
        rec_sdf = energy_dir / out_sub / f"{tag}_docked.sdf"
        if not rec_sdf.is_file():
            (top1_dir / f"{sid}.meta.json").write_text(json.dumps({"ok": False, "stage": "reconstruct_missing"}), encoding="utf-8")
            continue
        sup = Chem.SDMolSupplier(str(rec_sdf), removeHs=False, sanitize=True)
        valid_poses = [m for idx_m, m in enumerate(sup, 1) if idx_m != 21 and m is not None]
        if not valid_poses:
            (top1_dir / f"{sid}.meta.json").write_text(json.dumps({"ok": False, "stage": "reconstruct_empty"}), encoding="utf-8")
            continue
        rec_poses_by_tag[tag] = valid_poses
        out_infer_sdf = work / "infer" / f"{tag}_docked.sdf"
        wr = Chem.SDWriter(str(out_infer_sdf))
        for pr, pm in enumerate(valid_poses):
            pm_c = Chem.Mol(pm)
            pm_c.SetProp("_Name", tag)
            wr.write(pm_c)
            aff_rows.append((tag, pr))
        wr.close()

    if not aff_rows:
        return

    aff_csv = work / f"{group_name}_aff.csv"
    with aff_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Target", "pIC50", "Molecule ID", "pose_rank"])
        for tag, pr in aff_rows:
            w.writerow([tag, "6.0", tag, str(pr)])

    p_aff = subprocess.run([
        str(INTERFORMER_PY), "inference.py",
        "-test_csv", str(aff_csv),
        "-work_path", str(work),
        "-ligand_folder", "infer/",
        "-ensemble",
        "checkpoints/v0.2_affinity_model/model0",
        "checkpoints/v0.2_affinity_model/model1",
        "checkpoints/v0.2_affinity_model/model2",
        "checkpoints/v0.2_affinity_model/model3",
        "-use_ff_ligands", "",
        "-use_mid",
        "-gpus", "1",
        "-batch_size", "16",
        "-posfix", "*val_loss*",
        "--pose_sel", "True",
        "-debug",
    ], cwd=INTERFORMER_REPO, env=env, capture_output=True, text=True, timeout=1200)

    ens_csv = INTERFORMER_REPO / "result" / f"{group_name}_aff_ensemble.csv"
    best_rank_by_tag: Dict[str, Tuple[int, Optional[float], Optional[float]]] = {}
    if p_aff.returncode == 0 and ens_csv.is_file():
        with ens_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                t = row.get("Target", "")
                pr = int(float(row.get("pose_rank") or 0))
                ps = float(row["pred_pose"]) if row.get("pred_pose") not in (None, "", "nan") else -1.0
                pi = float(row["pred_pIC50"]) if row.get("pred_pIC50") not in (None, "", "nan") else None
                prev = best_rank_by_tag.get(t)
                if prev is None or ps > (prev[1] if prev[1] is not None else -2.0):
                    best_rank_by_tag[t] = (pr, ps, pi)

    for tag, sid, _ in prepared:
        poses = rec_poses_by_tag.get(tag)
        if not poses:
            continue
        best_pr, best_ps, best_pi = best_rank_by_tag.get(tag, (0, None, None))
        if not (0 <= best_pr < len(poses)):
            best_pr = 0
        chosen = poses[best_pr]
        sdf_blk = Chem.MolToMolBlock(chosen) + "\n$$$$\n"
        (top1_dir / f"{sid}.sdf").write_text(sdf_blk, encoding="utf-8")
        (top1_dir / f"{sid}.meta.json").write_text(json.dumps({
            "ok": True,
            "tag": tag,
            "n_poses": len(poses),
            "selected_pose_rank": best_pr,
            "pred_pose": best_ps,
            "pred_pIC50": best_pi,
            "affinity_fallback_energy_rank0": best_ps is None,
        }, indent=2), encoding="utf-8")



# --- CCD template & pose utility helpers ---

_CCD_BOND_ORDER_MAP = {
    'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE, 'TRIP': Chem.BondType.TRIPLE,
    'AROM': Chem.BondType.AROMATIC, '1': Chem.BondType.SINGLE, '2': Chem.BondType.DOUBLE, '3': Chem.BondType.TRIPLE,
}

def _strip_resonant_p_s_chirality(mol: Chem.Mol) -> None:
    """Clear pseudo-chiral tetrahedral flags on symmetric P/S centers while preserving C/N chirality."""
    for at in mol.GetAtoms():
        if at.GetAtomicNum() in (15, 16) and at.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            term_o = [nb for nb in at.GetNeighbors() if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1]
            if len(term_o) >= 2:
                at.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)


def _parse_cif_loops_text(
    text: str,
    target_cats: Tuple[str, ...] = ("_chem_comp_atom.", "_chem_comp_bond."),
) -> Dict[str, List[Dict[str, str]]]:
    """Parse target mmCIF loop_ category tables handling quoted tokens and multiline fields."""
    lines = text.splitlines()
    out: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    idx, n_lines = 0, len(lines)
    while idx < n_lines:
        if lines[idx].strip() == "loop_":
            idx += 1
            cols: List[str] = []
            while idx < n_lines:
                s = lines[idx].strip()
                if s.startswith("_"):
                    cols.append(s)
                    idx += 1
                elif s == "" or s.startswith("#"):
                    idx += 1
                else:
                    break
            if not cols or not any(c.startswith(target_cats) for c in cols):
                continue
            cat = cols[0].split(".")[0] + "."
            ncols = len(cols)
            tokens: List[str] = []
            while idx < n_lines:
                raw = lines[idx]
                s = raw.strip()
                if s.startswith("#") or s.startswith("data_") or s == "loop_" or s.startswith("_"):
                    break
                if raw.startswith(";"):
                    ml = [raw[1:]]
                    idx += 1
                    while idx < n_lines and not lines[idx].startswith(";"):
                        ml.append(lines[idx])
                        idx += 1
                    tokens.append("\n".join(ml))
                    idx += 1
                    continue
                if s:
                    i, n = 0, len(s)
                    while i < n:
                        while i < n and s[i].isspace():
                            i += 1
                        if i >= n:
                            break
                        if s[i] in ("'", '"'):
                            q = s[i]
                            i += 1
                            start = i
                            while i < n and not (s[i] == q and (i + 1 == n or s[i + 1].isspace())):
                                i += 1
                            tokens.append(s[start:i])
                            i += 1
                        else:
                            start = i
                            while i < n and not s[i].isspace():
                                i += 1
                            tokens.append(s[start:i])
                idx += 1
            for k in range(0, len(tokens) - (len(tokens) % ncols), ncols):
                out[cat].append(dict(zip(cols, tokens[k:k + ncols])))
        else:
            idx += 1
    return out


def _build_ccd_template(atoms: List[Dict[str, str]], bonds: List[Dict[str, str]]) -> Chem.Mol:
    """Build an RDKit template molecule from _chem_comp_atom and _chem_comp_bond records."""
    rw = Chem.RWMol()
    id_to_idx: Dict[str, int] = {}
    for row in atoms:
        elem = row.get("_chem_comp_atom.type_symbol", "C").strip()
        if elem.upper() in ("H", "D", "T"):
            continue
        atom_id = row.get("_chem_comp_atom.atom_id", "").strip()
        chg_s = row.get("_chem_comp_atom.pdbx_formal_charge", "").strip()
        if not chg_s or chg_s in (".", "?"):
            chg_s = row.get("_chem_comp_atom.charge", "0").strip()
        try:
            chg = int(float(chg_s)) if chg_s not in (".", "?") else 0
        except Exception:
            chg = 0
        elem_norm = elem[0].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
        a = Chem.Atom(elem_norm)
        a.SetFormalCharge(chg)
        a.SetProp("atom_id", atom_id)
        id_to_idx[atom_id] = rw.AddAtom(a)
    for row in bonds:
        a1 = row.get("_chem_comp_bond.atom_id_1", "").strip()
        a2 = row.get("_chem_comp_bond.atom_id_2", "").strip()
        if a1 not in id_to_idx or a2 not in id_to_idx:
            continue
        order_s = row.get("_chem_comp_bond.value_order", "SING").strip().upper()
        arom_s = row.get("_chem_comp_bond.pdbx_aromatic_flag", "N").strip().upper()
        i1, i2 = id_to_idx[a1], id_to_idx[a2]
        if rw.GetBondBetweenAtoms(i1, i2) is not None:
            continue
        rw.AddBond(i1, i2, _CCD_BOND_ORDER_MAP.get(order_s, Chem.BondType.SINGLE))
        if arom_s == "Y":
            rw.GetBondBetweenAtoms(i1, i2).SetIsAromatic(True)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def _load_global_ccd_templates(needed_codes: Set[str]) -> Dict[str, Chem.Mol]:
    """Stream local components.cif to extract non-standard CCD templates on demand."""
    if not needed_codes or not GLOBAL_CCD_CIF.is_file():
        return {}
    targets = {c.strip().upper() for c in needed_codes if c.strip()}
    raw_blocks: Dict[str, str] = {}
    cur_code: Optional[str] = None
    cur_lines: List[str] = []
    with GLOBAL_CCD_CIF.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("data_"):
                if cur_code is not None:
                    raw_blocks[cur_code] = "".join(cur_lines)
                    if len(raw_blocks) == len(targets):
                        break
                code = ln[5:].strip().upper()
                cur_code = code if code in targets else None
                cur_lines = [ln] if cur_code else []
            elif cur_code is not None:
                cur_lines.append(ln)
        if cur_code is not None and cur_code not in raw_blocks:
            raw_blocks[cur_code] = "".join(cur_lines)

    out: Dict[str, Chem.Mol] = {}
    for code, blk in raw_blocks.items():
        loops = _parse_cif_loops_text(blk)
        atoms = loops.get("_chem_comp_atom.", [])
        bonds = loops.get("_chem_comp_bond.", [])
        if atoms and bonds:
            try:
                out[code] = _build_ccd_template(atoms, bonds)
            except Exception:
                continue
    return out


def _assign_ccd_template_to_pdb_copy(tmpl: Chem.Mol, pdb_lines: List[str]) -> Optional[Chem.Mol]:
    """Map CCD 2D topology onto single-copy PDB 3D coordinates and assign stereochemistry."""
    name_to_pos: Dict[str, Tuple[float, float, float]] = {}
    for ln in pdb_lines:
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if elem in ("H", "D", "T"):
            continue
        aname = ln[12:16].strip()
        if aname and aname not in name_to_pos:
            name_to_pos[aname] = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    mol = Chem.Mol(tmpl)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        at = mol.GetAtomWithIdx(i)
        aid = at.GetProp("atom_id") if at.HasProp("atom_id") else ""
        if aid not in name_to_pos:
            return None
        conf.SetAtomPosition(i, name_to_pos[aid])
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    _strip_resonant_p_s_chirality(mol)
    return mol


def _generate_centered_start_sdf(smiles: str, out_sdf: Path) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    m_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    rc = AllChem.EmbedMolecule(m_h, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(m_h, randomSeed=2026, useRandomCoords=True)
    if rc != 0 or m_h.GetNumConformers() == 0:
        return False
    try:
        AllChem.UFFOptimizeMolecule(m_h, maxIters=100)
    except Exception:
        pass
    m_noh = Chem.RemoveHs(m_h)
    conf = m_noh.GetConformer()
    pts = np.asarray(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m_noh.GetNumAtoms())],
        dtype=float,
    )
    ctr = pts.mean(axis=0)
    for i in range(m_noh.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts[i, 0] - ctr[0]), float(pts[i, 1] - ctr[1]), float(pts[i, 2] - ctr[2])))
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    out_sdf.write_text(Chem.MolToMolBlock(m_noh) + "\n$$$$\n", encoding="utf-8")
    return True


def _select_shard(items: List[Dict[str, Any]], shard_spec: str, mode: str = "even_odd") -> List[Dict[str, Any]]:
    """Deterministically shard items into disjoint subsets."""
    spec = str(shard_spec or "").strip()
    if not spec:
        return list(items)
    idx_s, tot_s = spec.split("/", 1)
    idx, total = int(idx_s), int(tot_s)
    if total <= 1:
        return list(items)
    if not (0 <= idx < total):
        raise ValueError(f"Invalid shard spec: {shard_spec}")
    if mode == "boltz_vram_safe" and total == 2:
        big = [x for x in items if int(x.get("n_res") or 0) > 800]
        small = [x for x in items if int(x.get("n_res") or 0) <= 800]
        pad_0 = min(len(small), len(big))
        shard0 = list(small[:pad_0])
        shard1 = list(big)
        for j, it in enumerate(small[pad_0:]):
            if j % 2 == 0:
                shard0.append(it)
            else:
                shard1.append(it)
        return shard0 if idx == 0 else shard1
    return [it for i, it in enumerate(items) if i % total == idx]



# --- Mutation panel definitions ---

MUTATION_CASES = [{'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'voriconazole', 'label': 'A_G457S_eqG448S', 'specs': [{'chain': 'A', 'residue_number': 457, 'wild_type': 'GLY', 'mutant': 'SER'}], 'phenotype': 'resistant', 'lit_metric': 'MIC 8 vs 0.5 mg/L (RF=16x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'tebuconazole', 'label': 'A_G457S_eqG448S', 'specs': [{'chain': 'A', 'residue_number': 457, 'wild_type': 'GLY', 'mutant': 'SER'}], 'phenotype': 'resistant', 'lit_metric': 'MIC 2 vs 0.5 mg/L (RF=4x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'prothioconazole_desthio', 'label': 'A_G457S_eqG448S', 'specs': [{'chain': 'A', 'residue_number': 457, 'wild_type': 'GLY', 'mutant': 'SER'}], 'phenotype': 'sensitive_control', 'lit_metric': 'MIC 0.06 vs 0.06 mg/L (RF=1.0x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'difenoconazole', 'label': 'A_G457S_eqG448S', 'specs': [{'chain': 'A', 'residue_number': 457, 'wild_type': 'GLY', 'mutant': 'SER'}], 'phenotype': 'sensitive_control', 'lit_metric': 'MIC 0.12 vs 1.0 mg/L (RF=0.12x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'voriconazole', 'label': 'A_I373V_eqI364V', 'specs': [{'chain': 'A', 'residue_number': 373, 'wild_type': 'ILE', 'mutant': 'VAL'}], 'phenotype': 'sensitive_control', 'lit_metric': 'MIC 0.5 vs 0.5 mg/L (RF=1.0x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'tebuconazole', 'label': 'A_I373V_eqI364V', 'specs': [{'chain': 'A', 'residue_number': 373, 'wild_type': 'ILE', 'mutant': 'VAL'}], 'phenotype': 'sensitive_control', 'lit_metric': 'MIC 0.5 vs 0.5 mg/L (RF=1.0x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'difenoconazole', 'label': 'A_L113H_eqL98H', 'specs': [{'chain': 'A', 'residue_number': 113, 'wild_type': 'LEU', 'mutant': 'HIS'}], 'phenotype': 'resistant', 'lit_metric': 'MIC 8 vs 1.0 mg/L (RF=8x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'tebuconazole', 'label': 'A_L113H_eqL98H', 'specs': [{'chain': 'A', 'residue_number': 113, 'wild_type': 'LEU', 'mutant': 'HIS'}], 'phenotype': 'resistant', 'lit_metric': 'MIC 2 vs 0.5 mg/L (RF=4x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'cyp51', 'receptor': '4UYM_A', 'ligand': 'prothioconazole_desthio', 'label': 'A_L113H_eqL98H', 'specs': [{'chain': 'A', 'residue_number': 113, 'wild_type': 'LEU', 'mutant': 'HIS'}], 'phenotype': 'resistant', 'lit_metric': 'MIC 0.25 vs 0.06 mg/L (RF=4.2x)', 'pmid': '41631961'}, {'section': '3A', 'target': 'hppd', 'receptor': '5YWG_A', 'ligand': 'mesotrione', 'label': 'A_G418A_eqTaG419A', 'specs': [{'chain': 'A', 'residue_number': 418, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'resistant', 'lit_metric': 'RI=12.6, activity ~110% WT', 'pmid': '42995649'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'glyphosate', 'label': 'A_G96A', 'specs': [{'chain': 'A', 'residue_number': 96, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 >10 mM vs 10 uM (>1000x)', 'pmid': '35422967'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'glyphosate', 'label': 'A_T97I_P101S_TIPS', 'specs': [{'chain': 'A', 'residue_number': 97, 'wild_type': 'THR', 'mutant': 'ILE'}, {'chain': 'A', 'residue_number': 101, 'wild_type': 'PRO', 'mutant': 'SER'}], 'phenotype': 'resistant', 'lit_metric': 'Ki=2.4 mM (>480x)', 'pmid': '19211556'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'glyphosate', 'label': 'A_T97I', 'specs': [{'chain': 'A', 'residue_number': 97, 'wild_type': 'THR', 'mutant': 'ILE'}], 'phenotype': 'resistant', 'lit_metric': 'class I glyphosate-tolerant single', 'pmid': '19211556'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'glyphosate', 'label': 'A_P101S', 'specs': [{'chain': 'A', 'residue_number': 101, 'wild_type': 'PRO', 'mutant': 'SER'}], 'phenotype': 'resistant', 'lit_metric': 'moderate glyphosate resistance', 'pmid': '19211556'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'pep', 'label': 'A_G96A', 'specs': [{'chain': 'A', 'residue_number': 96, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'catalytic_loss', 'lit_metric': 'severe PEP Km impairment', 'pmid': '19211556'}, {'section': '3B', 'target': 'epsps', 'receptor': '1G6S_A', 'ligand': 'pep', 'label': 'A_T97I_P101S_TIPS', 'specs': [{'chain': 'A', 'residue_number': 97, 'wild_type': 'THR', 'mutant': 'ILE'}, {'chain': 'A', 'residue_number': 101, 'wild_type': 'PRO', 'mutant': 'SER'}], 'phenotype': 'retained_control', 'lit_metric': 'retains PEP affinity Km=0.1 mM', 'pmid': '19211556'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'saflufenacil', 'label': 'A_G370A_eqG399A', 'specs': [{'chain': 'A', 'residue_number': 370, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 6.27e-7 vs 1.89e-9 M (RF=332x)', 'pmid': '36178376'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'lactofen', 'label': 'A_G370A_eqG399A', 'specs': [{'chain': 'A', 'residue_number': 370, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 1.58e-6 vs 4.15e-10 M (RF=3807x)', 'pmid': '36178376'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'fomesafen', 'label': 'A_G370A_eqG399A', 'specs': [{'chain': 'A', 'residue_number': 370, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 >1e-5 vs 7.13e-9 M (RF>1403x)', 'pmid': '36178376'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'trifludimoxazin', 'label': 'A_G370A_eqG399A', 'specs': [{'chain': 'A', 'residue_number': 370, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'weak_shift_control', 'lit_metric': 'IC50 1.17e-9 vs 2.45e-10 M (RF=4.8x)', 'pmid': '36178376'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'saflufenacil', 'label': 'A_F392V_eqBsF454V', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'VAL'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 1.97e-5 vs 8.60e-7 M (RF=23x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'carfentrazone', 'label': 'A_F392V_eqBsF454V', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'VAL'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 2.88e-5 vs 5.20e-7 M (RF=55x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'fomesafen', 'label': 'A_F392V_eqBsF454V', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'VAL'}], 'phenotype': 'sensitive_control', 'lit_metric': 'IC50 3.49e-8 vs 8.06e-8 M (RF=0.4x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'carfentrazone', 'label': 'A_F392L_eqBsF454L', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'LEU'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 1.17e-5 vs 5.20e-7 M (RF=23x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'fomesafen', 'label': 'A_F392L_eqBsF454L', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'LEU'}], 'phenotype': 'sensitive_control', 'lit_metric': 'IC50 1.22e-8 vs 8.06e-8 M (RF=0.2x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'carfentrazone', 'label': 'A_F392I_eqBsF454I', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'ILE'}], 'phenotype': 'resistant', 'lit_metric': 'IC50 1.34e-5 vs 5.20e-7 M (RF=26x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2', 'receptor': '1SEZ_A', 'ligand': 'fomesafen', 'label': 'A_F392I_eqBsF454I', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'ILE'}], 'phenotype': 'sensitive_control', 'lit_metric': 'IC50 3.67e-8 vs 8.06e-8 M (RF=0.5x)', 'pmid': '42798471'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_F392E', 'specs': [{'chain': 'A', 'residue_number': 392, 'wild_type': 'PHE', 'mutant': 'GLU'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.34, 'lit_metric': 'expt_ddG=+1.34 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_L356N', 'specs': [{'chain': 'A', 'residue_number': 356, 'wild_type': 'LEU', 'mutant': 'ASN'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.33, 'lit_metric': 'expt_ddG=+1.33 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_L356V', 'specs': [{'chain': 'A', 'residue_number': 356, 'wild_type': 'LEU', 'mutant': 'VAL'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.09, 'lit_metric': 'expt_ddG=+1.09 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_L372N', 'specs': [{'chain': 'A', 'residue_number': 372, 'wild_type': 'LEU', 'mutant': 'ASN'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.57, 'lit_metric': 'expt_ddG=+1.57 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_L372V', 'specs': [{'chain': 'A', 'residue_number': 372, 'wild_type': 'LEU', 'mutant': 'VAL'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 2.66, 'lit_metric': 'expt_ddG=+2.66 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_R98E', 'specs': [{'chain': 'A', 'residue_number': 98, 'wild_type': 'ARG', 'mutant': 'GLU'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.41, 'lit_metric': 'expt_ddG=+1.41 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_R98A', 'specs': [{'chain': 'A', 'residue_number': 98, 'wild_type': 'ARG', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'expt_ddg_kcal': 1.16, 'lit_metric': 'expt_ddG=+1.16 kcal/mol', 'pmid': '23935953'}, {'section': '3B', 'target': 'ppo2_ddg_reg', 'receptor': '1SEZ_A', 'ligand': 'protoporphyrinogen_IX', 'label': 'A_R98K', 'specs': [{'chain': 'A', 'residue_number': 98, 'wild_type': 'ARG', 'mutant': 'LYS'}], 'phenotype': 'weak_shift_control', 'expt_ddg_kcal': 0.47, 'lit_metric': 'expt_ddG=+0.47 kcal/mol (weak shift control)', 'pmid': '23935953'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYR_AB', 'ligand': 'diclofop', 'label': 'B_W1924C_eqW1999C', 'specs': [{'chain': 'B', 'residue_number': 1924, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'resistant', 'lit_metric': 'FOP resistance', 'pmid': '39967816'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYR_AB', 'ligand': 'diclofop', 'label': 'B_W1953C_eqW2027C', 'specs': [{'chain': 'B', 'residue_number': 1953, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'resistant', 'lit_metric': 'FOP high resistance', 'pmid': '39967816'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYR_AB', 'ligand': 'diclofop', 'label': 'B_D2004G_eqD2078G', 'specs': [{'chain': 'B', 'residue_number': 2004, 'wild_type': 'ASP', 'mutant': 'GLY'}], 'phenotype': 'resistant', 'lit_metric': 'broad FOP/CHD/DEN resistance', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYR_AB', 'ligand': 'diclofop', 'label': 'A_L1705I_eqL1781I_sens', 'specs': [{'chain': 'A', 'residue_number': 1705, 'wild_type': 'LEU', 'mutant': 'ILE'}], 'phenotype': 'sensitizing_control', 'lit_metric': 'reverse L1781->I sensitive WT allele', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYS_BC', 'ligand': 'haloxyfop', 'label': 'C_W1924C_eqW1999C', 'specs': [{'chain': 'C', 'residue_number': 1924, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'resistant', 'lit_metric': 'FOP resistance', 'pmid': '39967816'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYS_BC', 'ligand': 'haloxyfop', 'label': 'C_W1953C_eqW2027C', 'specs': [{'chain': 'C', 'residue_number': 1953, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'resistant', 'lit_metric': 'FOP high resistance', 'pmid': '39967816'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYS_BC', 'ligand': 'haloxyfop', 'label': 'C_W1953L_eqW2027L', 'specs': [{'chain': 'C', 'residue_number': 1953, 'wild_type': 'TRP', 'mutant': 'LEU'}], 'phenotype': 'resistant', 'lit_metric': 'FOP resistance (PMC11832499 Table 3)', 'pmid': '39967816'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYS_BC', 'ligand': 'haloxyfop', 'label': 'C_D2004G_eqD2078G', 'specs': [{'chain': 'C', 'residue_number': 2004, 'wild_type': 'ASP', 'mutant': 'GLY'}], 'phenotype': 'resistant', 'lit_metric': 'broad FOP/CHD/DEN resistance', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '1UYS_BC', 'ligand': 'haloxyfop', 'label': 'B_L1705I_eqL1781I_sens', 'specs': [{'chain': 'B', 'residue_number': 1705, 'wild_type': 'LEU', 'mutant': 'ILE'}], 'phenotype': 'sensitizing_control', 'lit_metric': 'reverse L1781->I sensitive WT allele', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3K8X_BC', 'ligand': 'tepraloxydim', 'label': 'C_D2004G_eqD2078G', 'specs': [{'chain': 'C', 'residue_number': 2004, 'wild_type': 'ASP', 'mutant': 'GLY'}], 'phenotype': 'resistant', 'lit_metric': 'CHD resistant (PMC11981983 Table 1 cycloxydim)', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3K8X_BC', 'ligand': 'tepraloxydim', 'label': 'C_W1953C_eqW2027C', 'specs': [{'chain': 'C', 'residue_number': 1953, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'sensitive_control', 'lit_metric': 'sensitive to CHD (cycloxydim +++/++++)', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3K8X_BC', 'ligand': 'tepraloxydim', 'label': 'B_L1705I_eqL1781I_sens', 'specs': [{'chain': 'B', 'residue_number': 1705, 'wild_type': 'LEU', 'mutant': 'ILE'}], 'phenotype': 'sensitizing_control', 'lit_metric': 'reverse L1781->I sensitive WT allele', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3PGQ_BC', 'ligand': 'pinoxaden', 'label': 'C_D2004G_eqD2078G', 'specs': [{'chain': 'C', 'residue_number': 2004, 'wild_type': 'ASP', 'mutant': 'GLY'}], 'phenotype': 'resistant', 'lit_metric': 'pinoxaden resistant (PMC11981983 Table 1)', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3PGQ_BC', 'ligand': 'pinoxaden', 'label': 'C_W1953C_eqW2027C', 'specs': [{'chain': 'C', 'residue_number': 1953, 'wild_type': 'TRP', 'mutant': 'CYS'}], 'phenotype': 'resistant', 'lit_metric': 'ALOMY W2027C pinoxaden resistant (Table 1)', 'pmid': '39394802'}, {'section': '3B', 'target': 'accase', 'receptor': '3PGQ_BC', 'ligand': 'pinoxaden', 'label': 'B_L1705I_eqL1781I_sens', 'specs': [{'chain': 'B', 'residue_number': 1705, 'wild_type': 'LEU', 'mutant': 'ILE'}], 'phenotype': 'sensitizing_control', 'lit_metric': 'reverse L1781->I sensitive WT allele', 'pmid': '39394802'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_H60P', 'specs': [{'chain': 'A', 'residue_number': 60, 'wild_type': 'HIS', 'mutant': 'PRO'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes ABA response (ABAleon2.11)', 'pmid': '24737861'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_V83H', 'specs': [{'chain': 'A', 'residue_number': 83, 'wild_type': 'VAL', 'mutant': 'HIS'}], 'phenotype': 'loss_of_binding', 'lit_metric': "Kd' 8600 vs 79 nM (109x loss)", 'pmid': '24737861'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_L87F', 'specs': [{'chain': 'A', 'residue_number': 87, 'wild_type': 'LEU', 'mutant': 'PHE'}], 'phenotype': 'loss_of_binding', 'lit_metric': "Kd' 1200 vs 79 nM (15.2x loss)", 'pmid': '24737861'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_H115A', 'specs': [{'chain': 'A', 'residue_number': 115, 'wild_type': 'HIS', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'lit_metric': "Kd' 488 vs 79 nM (6.2x loss)", 'pmid': '24737861'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_K59Q', 'specs': [{'chain': 'A', 'residue_number': 59, 'wild_type': 'LYS', 'mutant': 'GLN'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes carboxylate salt bridge / ABA binding', 'pmid': '19892981'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_P88S', 'specs': [{'chain': 'A', 'residue_number': 88, 'wild_type': 'PRO', 'mutant': 'SER'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'HAB1 IC50 50 uM vs 125 nM (400x)', 'pmid': '19407142'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_F61L', 'specs': [{'chain': 'A', 'residue_number': 61, 'wild_type': 'PHE', 'mutant': 'LEU'}], 'phenotype': 'retained_control', 'lit_metric': "Kd' 87 vs 79 nM (1.1x retained pocket ctrl)", 'pmid': '24737861'}, {'section': '3C', 'target': 'pyr1', 'receptor': '3QN1_AB', 'ligand': 'aba', 'label': 'A_E141Q', 'specs': [{'chain': 'A', 'residue_number': 141, 'wild_type': 'GLU', 'mutant': 'GLN'}], 'phenotype': 'weak_shift_control', 'lit_metric': "Kd' 194 vs 79 nM (2.5x weak shift)", 'pmid': '24737861'}, {'section': '3C', 'target': 'gid1a', 'receptor': '2ZSI_AB', 'ligand': 'ga4', 'label': 'A_S116A', 'specs': [{'chain': 'A', 'residue_number': 116, 'wild_type': 'SER', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes C3-OH H-bond / GA4 binding', 'pmid': '19037313'}, {'section': '3C', 'target': 'gid1a', 'receptor': '2ZSI_AB', 'ligand': 'ga4', 'label': 'A_Y127F', 'specs': [{'chain': 'A', 'residue_number': 127, 'wild_type': 'TYR', 'mutant': 'PHE'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes pocket OH H-bond / GA4 binding', 'pmid': '19037313'}, {'section': '3C', 'target': 'gid1a', 'receptor': '2ZSI_AB', 'ligand': 'ga4', 'label': 'A_R244A', 'specs': [{'chain': 'A', 'residue_number': 244, 'wild_type': 'ARG', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes carboxylate salt bridge / GA4 binding', 'pmid': '19037313'}, {'section': '3C', 'target': 'gid1a', 'receptor': '2ZSI_AB', 'ligand': 'ga4', 'label': 'A_S191A', 'specs': [{'chain': 'A', 'residue_number': 191, 'wild_type': 'SER', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'abolishes GA4 C6-carboxylate H-bond', 'pmid': '19037313'}, {'section': '3C', 'target': 'gid1a', 'receptor': '2ZSI_AB', 'ligand': 'ga4', 'label': 'A_F27A', 'specs': [{'chain': 'A', 'residue_number': 27, 'wild_type': 'PHE', 'mutant': 'ALA'}], 'phenotype': 'loss_of_binding', 'lit_metric': 'lid-pocket core destabilizing loss', 'pmid': '19037313'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_D270I_eqTaD263I', 'specs': [{'chain': 'A', 'residue_number': 270, 'wild_type': 'ASP', 'mutant': 'ILE'}], 'phenotype': 'loss_of_function', 'lit_metric': '0.08% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_D270E_eqTaD263E', 'specs': [{'chain': 'A', 'residue_number': 270, 'wild_type': 'ASP', 'mutant': 'GLU'}], 'phenotype': 'loss_of_function', 'lit_metric': '4.01% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_N131I_eqTaN124I', 'specs': [{'chain': 'A', 'residue_number': 131, 'wild_type': 'ASN', 'mutant': 'ILE'}], 'phenotype': 'loss_of_function', 'lit_metric': '1.8% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_N131Q_eqTaN124Q', 'specs': [{'chain': 'A', 'residue_number': 131, 'wild_type': 'ASN', 'mutant': 'GLN'}], 'phenotype': 'loss_of_function', 'lit_metric': '4.1% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_H269L_eqTaH262L', 'specs': [{'chain': 'A', 'residue_number': 269, 'wild_type': 'HIS', 'mutant': 'LEU'}], 'phenotype': 'loss_of_function', 'lit_metric': '0.96% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_H269F_eqTaH262F', 'specs': [{'chain': 'A', 'residue_number': 269, 'wild_type': 'HIS', 'mutant': 'PHE'}], 'phenotype': 'loss_of_function', 'lit_metric': '1.06% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_E297I_eqTaE290I', 'specs': [{'chain': 'A', 'residue_number': 297, 'wild_type': 'GLU', 'mutant': 'ILE'}], 'phenotype': 'loss_of_function', 'lit_metric': '1.7% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_E297Q_eqTaE290Q', 'specs': [{'chain': 'A', 'residue_number': 297, 'wild_type': 'GLU', 'mutant': 'GLN'}], 'phenotype': 'loss_of_function', 'lit_metric': '0.06% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_G312A_eqTaG305A', 'specs': [{'chain': 'A', 'residue_number': 312, 'wild_type': 'GLY', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': '0.14% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_D270N_eqTaD263N', 'specs': [{'chain': 'A', 'residue_number': 270, 'wild_type': 'ASP', 'mutant': 'ASN'}], 'phenotype': 'retained_control', 'lit_metric': '84.33% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_W266A_eqTaW259A', 'specs': [{'chain': 'A', 'residue_number': 266, 'wild_type': 'TRP', 'mutant': 'ALA'}], 'phenotype': 'retained_control', 'lit_metric': '79.23% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': 'tricetin', 'label': 'A_G312S_eqTaG305S', 'specs': [{'chain': 'A', 'residue_number': 312, 'wild_type': 'GLY', 'mutant': 'SER'}], 'phenotype': 'retained_control', 'lit_metric': '63.33% WT activity', 'pmid': '20670441'}, {'section': '3D', 'target': 'comt', 'receptor': '1KYZ_AE', 'ligand': '5hfa', 'label': 'A_I316V_eqTaV309I_rev', 'specs': [{'chain': 'A', 'residue_number': 316, 'wild_type': 'ILE', 'mutant': 'VAL'}], 'phenotype': 'specificity_loss', 'lit_metric': 'reverse TaOMT2 V309I (5HFA Km 18.2 vs 271 uM)', 'pmid': '20670441'}, {'section': '3D', 'target': '4cl', 'receptor': '5BSW_A', 'ligand': '4_coumaroyl_amp', 'label': 'A_I238V_Y239F_eqPsIY263VF', 'specs': [{'chain': 'A', 'residue_number': 238, 'wild_type': 'ILE', 'mutant': 'VAL'}, {'chain': 'A', 'residue_number': 239, 'wild_type': 'TYR', 'mutant': 'PHE'}], 'phenotype': 'loss_of_function', 'lit_metric': '4-coumaric Km 86.25 vs 11.19 uM (7.7x worse)', 'pmid': '41709713'}, {'section': '3D', 'target': '4cl', 'receptor': '5BSW_A', 'ligand': 'feruloyl_amp', 'label': 'A_I238V_Y239F_eqPsIY263VF', 'specs': [{'chain': 'A', 'residue_number': 238, 'wild_type': 'ILE', 'mutant': 'VAL'}, {'chain': 'A', 'residue_number': 239, 'wild_type': 'TYR', 'mutant': 'PHE'}], 'phenotype': 'loss_of_function', 'lit_metric': 'cinnamic Km 512.7 vs 89.0 uM (5.8x worse)', 'pmid': '41709713'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_donor_free', 'ligand': 'udp_glucose', 'label': 'A_E381A', 'specs': [{'chain': 'A', 'residue_number': 381, 'wild_type': 'GLU', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'no detectable activity (sugar donor H-bond loss)', 'pmid': '16214900'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_donor_free', 'ligand': 'udp_glucose', 'label': 'A_Q382A', 'specs': [{'chain': 'A', 'residue_number': 382, 'wild_type': 'GLN', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'PSPG sugar-donor coordination loss', 'pmid': '16214900'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_holo_UPG', 'ligand': 'quercetin', 'label': 'A_H22A', 'specs': [{'chain': 'A', 'residue_number': 22, 'wild_type': 'HIS', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'complete catalytic base loss', 'pmid': '16214900'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_holo_UPG', 'ligand': 'genistein', 'label': 'A_D121A', 'specs': [{'chain': 'A', 'residue_number': 121, 'wild_type': 'ASP', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'no detectable activity (charge-relay triad loss)', 'pmid': '16214900'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_holo_UPG', 'ligand': 'quercetin', 'label': 'A_F148V', 'specs': [{'chain': 'A', 'residue_number': 148, 'wild_type': 'PHE', 'mutant': 'VAL'}], 'phenotype': 'retained_control', 'lit_metric': 'retains 29.8% regioselective quercetin 3-O-glc', 'pmid': '18568307'}, {'section': '3D', 'target': 'ugt71g1', 'receptor': '2ACW_A_holo_UPG', 'ligand': 'quercetin', 'label': 'A_Y202A', 'specs': [{'chain': 'A', 'residue_number': 202, 'wild_type': 'TYR', 'mutant': 'ALA'}], 'phenotype': 'retained_control', 'lit_metric': 'retains 34.2% regioselective quercetin 3-O-glc', 'pmid': '18568307'}, {'section': '3D', 'target': 'cad5', 'receptor': '2CF6_A', 'ligand': 'coniferaldehyde', 'label': 'A_E70A', 'specs': [{'chain': 'A', 'residue_number': 70, 'wild_type': 'GLU', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'catalytic Zn2+ ligand loss -> inactive', 'pmid': '16684829'}, {'section': '3D', 'target': 'cad5', 'receptor': '2CF6_A', 'ligand': 'sinapaldehyde', 'label': 'A_E70A', 'specs': [{'chain': 'A', 'residue_number': 70, 'wild_type': 'GLU', 'mutant': 'ALA'}], 'phenotype': 'loss_of_function', 'lit_metric': 'catalytic Zn2+ ligand loss -> inactive', 'pmid': '16684829'}]


# --- Interformer pocket cropping helpers ---

AA3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'MSE': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}

def _crop_pocket_for_interformer(pdb_path: Path, ctr: List[float], out_pocket: Path, radius_A: float = 12.0, strip_het: bool = False) -> None:
    import numpy as np
    c = np.asarray(ctr, dtype=float)
    res_lines: Dict[Tuple[str, str], List[str]] = {}
    res_hit: set[Tuple[str, str]] = set()
    for ln in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        if strip_het and ln.startswith("HETATM"):
            continue
        rname = ln[17:20].strip().upper()
        if rname in ("HOH", "WAT", "DOD"):
            continue
        ch = ln[21].strip() or "A"
        rkey = ln[22:27]
        res_lines.setdefault((ch, rkey), []).append(ln)
        try:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            if float(np.linalg.norm(xyz - c)) <= float(radius_A):
                res_hit.add((ch, rkey))
        except Exception:
            continue
    kept = []
    for k, lns in res_lines.items():
        if k in res_hit:
            kept.extend(lns)
    out_pocket.parent.mkdir(parents=True, exist_ok=True)
    out_pocket.write_text("\n".join(kept + ["END"]) + "\n", encoding="utf-8")



# --- Phenotype & quantitative assay helpers ---

NEG_PHENOTYPES = {'weak_shift_control', 'sensitive', 'distal_control', 'sensitive_control', 'retained_control', 'sensitizing_control'}

POS_PHENOTYPES = {'resistant', 'specificity_loss', 'loss_of_function', 'loss_of_binding', 'catalytic_loss'}

PYR1_QUANT_NM = {'A_V83H': 8600.0, 'A_L87F': 1200.0, 'A_H115A': 488.0, 'A_E141Q': 194.0, 'A_F61L': 87.0}

def _y_label(ph: str) -> int:
    if ph in POS_PHENOTYPES:
        return 1
    if ph in NEG_PHENOTYPES:
        return 0
    raise ValueError(f"Unknown phenotype: {ph}")



# --- Score-only CPU helpers ---

def _score_gnina_so_cpu(rec_pdb: Path, lig_sdf: Path) -> Dict[str, Optional[float]]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    res_so = subprocess.run(
        [GNINA_BIN, "-r", str(rec_pdb), "-l", str(lig_sdf), "--score_only", "--no_gpu"],
        env=env, check=False, capture_output=True, text=True, timeout=120,
    )
    so_out = res_so.stdout + "\n" + res_so.stderr

    def _rx(pat: str, txt: str) -> Optional[float]:
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    return {
        "gnina_so_aff": _rx(r"Affinity:\s*(-?\d+(?:\.\d+)?)", so_out),
        "gnina_so_cnn": _rx(r"CNNscore:\s*(-?\d+(?:\.\d+)?)", so_out),
        "gnina_so_pk": _rx(r"CNNaffinity:\s*(-?\d+(?:\.\d+)?)", so_out),
    }


def _score_vina_cpu(rec_pdb: Path, lig_sdf: Path, ctr: List[float], *, cpu: int = 6, with_redock: bool = True) -> Dict[str, Optional[float]]:
    with tempfile.TemporaryDirectory(prefix="vina_clean_") as td:
        tdir = Path(td)
        lpq = tdir / "lig.pdbqt"
        rpq = tdir / "rec.pdbqt"
        if not _lig_to_pdbqt_meeko(lig_sdf, lpq):
            subprocess.run([OBABEL_BIN, str(lig_sdf), "-O", str(lpq)], check=False, capture_output=True, text=True, timeout=60)
        subprocess.run([OBABEL_BIN, str(rec_pdb), "-xr", "-O", str(rpq)], check=False, capture_output=True, text=True, timeout=90)

        def _run_cmd(rp: Path, score_only: bool) -> subprocess.CompletedProcess:
            cmd = [
                VINA_BIN,
                "--receptor", str(rp),
                "--ligand", str(lpq),
                "--center_x", f"{ctr[0]:.3f}",
                "--center_y", f"{ctr[1]:.3f}",
                "--center_z", f"{ctr[2]:.3f}",
                "--size_x", "16", "--size_y", "16", "--size_z", "16",
                "--cpu", str(cpu),
            ]
            if score_only:
                cmd.append("--score_only")
            else:
                cmd.extend(["--exhaustiveness", "8", "--num_modes", "5", "--seed", "42", "--out", str(tdir / "out.pdbqt")])
            return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=180)

        rp_use = rpq
        res_so = _run_cmd(rp_use, score_only=True)
        if res_so.returncode != 0:
            rp_use = _filter_vina_pdbqt(rpq, tdir / "rec_flt.pdbqt")
            res_so = _run_cmd(rp_use, score_only=True)

        so_val = None
        m = re.search(r"Estimated Free Energy of Binding\s*:\s*(-?\d+(?:\.\d+)?)", res_so.stdout)
        if m:
            so_val = float(m.group(1))

        rd_val = None
        if with_redock:
            res_rd = _run_cmd(rp_use, score_only=False)
            m2 = re.search(r"^\s*1\s+(-?\d+(?:\.\d+)?)\s+", res_rd.stdout, flags=re.MULTILINE)
            if m2:
                rd_val = float(m2.group(1))
        return {"vina_score_only": so_val, "vina_redock": rd_val}


S3_MUT_CASES = MUTATION_CASES
