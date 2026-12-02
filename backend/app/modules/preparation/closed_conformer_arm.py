"""Closed-conformer generation arm () for macrocycle/glue routes.

ETKDGv3 (small-ring torsions) generates closed conformers of the prepared
ligand; each conformer is docked with the SAME engine/box/scoring as the main
glue60 run; resulting poses are re-linked to the authority chemical graph via
``closed_pool_export`` (coordinates preserved) and returned as extra
DockingPoses appended to the main pool.  The selector treats them like any
other candidate of the prepared state; the engine-native ranking of this arm
is the source energy (GNINA minimizedAffinity) recorded per pose.

No reference/native coordinates are read: input is the prepared ligand SDF
plus the receptor file.
"""
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("agrodock.preparation.closed_conformer_arm")


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

GNINA = "/usr/local/bin/gnina"


def generate_closed_conformers(sdf_path: str, n_embed: int = 192,
                               n_keep: int = 12, seed: int = 20261101,
                               min_rmsd: float = 1.2) -> Optional[List[str]]:
    """ETKDGv3 closed conformers; diversity-filtered; returns SDF paths."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        return None
    mol = next(iter(Chem.SDMolSupplier(sdf_path, removeHs=False)), None)
    if mol is None:
        return None
    try:
        mol_h = Chem.AddHs(Chem.RemoveHs(Chem.Mol(mol)))
    except Exception:
        return None
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.enforceChirality = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_embed, params=params))
    if not cids:
        return None
    props = AllChem.MMFFGetMoleculeProperties(mol_h)
    scored = []
    for cid in cids:
        try:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            scored.append((ff.CalcEnergy(), cid))
        except Exception:
            continue
    scored.sort()
    kept: List[int] = []
    for _e, cid in scored:
        ok = True
        for k in kept:
            try:
                if AllChem.GetConformerRMS(mol_h, cid, k) < min_rmsd:
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            kept.append(cid)
        if len(kept) >= n_keep:
            break
    out_dir = os.path.join(os.path.dirname(sdf_path), "closed_conformers")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, cid in enumerate(kept, start=1):
        p = os.path.join(out_dir, f"conf_{i:02d}.sdf")
        w = Chem.SDWriter(p)
        w.write(mol_h, confId=cid)
        w.close()
        paths.append(p)
    logger.info("[closed-conf-arm] embedded=%d kept=%d", len(cids), len(kept))
    return paths or None


def run_closed_conformer_arm(receptor_pdbqt: str, prepared_sdf: str,
                             work_dir: str, box: Dict[str, float],
                             *, scoring: str = "vinardo", exhaustiveness: int = 8,
                             num_modes: int = 20, n_conformers: int = 8,
                             seed: int = 20261101, cpu: int = 2,
                             timeout_s: int = 2400,
                             on_conformer_ready=None) -> Optional[List[Dict[str, Any]]]:
    """Generate conformers and dock each; returns rows with pose SDF text,
    engine-native affinity/CNN, and source labels.  Failures are typed and
    non-fatal (the main glue60 arm is unaffected)."""
    import re
    confs = generate_closed_conformers(prepared_sdf, n_keep=n_conformers, seed=seed)
    if not confs:
        logger.warning("[closed-conf-arm] conformer generation failed")
        return None
    out_rows: List[Dict[str, Any]] = []
    dock_dir = os.path.join(work_dir, "closed_conformer_docked")
    os.makedirs(dock_dir, exist_ok=True)
    for i, conf in enumerate(confs, start=1):
        outp = os.path.join(dock_dir, f"conf_{i:02d}_docked.pdbqt")
        # The scoring function MUST reach the actual command: without it gnina
        # silently used its default potential while the caller claimed the same
        # function as arm A, so the two arms' raw affinities were not comparable.
        cmd = [GNINA, "--receptor", receptor_pdbqt, "--ligand", conf,
               "--out", outp,
               "--center_x", str(box["cx"]), "--center_y", str(box["cy"]),
               "--center_z", str(box["cz"]),
               "--size_x", str(box["sx"]), "--size_y", str(box["sy"]),
               "--size_z", str(box["sz"]),
               "--exhaustiveness", str(exhaustiveness), "--num_modes", str(num_modes),
               "--scoring", str(scoring),
               "--cnn_scoring", "rescore", "--cpu", str(cpu), "--seed", str(seed)]
        # The run must be REGISTERED before the engine starts, so the candidate
        # can name the ligand object that actually produced it (N3).  A failure
        # here aborts the arm instead of producing unregisterable candidates.
        if on_conformer_ready is not None:
            try:
                on_conformer_ready(index=i, conformer_sdf=conf, out_pdbqt=outp, cmd=list(cmd))
            except Exception as exc:
                logger.error("[closed-conf-arm] pre-search registration failed for conf %d: %s", i, exc)
                return None
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:
            logger.warning("[closed-conf-arm] conf %d docking failed: %s", i, exc)
            continue
        if p.returncode != 0 or not os.path.isfile(outp):
            continue
        # parse per-model REMARK scores
        idx = 0
        aff = cnn = None
        model_scores: List[Dict[str, Any]] = []
        for line in open(outp, errors="ignore"):
            if line.startswith("MODEL"):
                idx += 1
                aff = cnn = None
            elif "minimizedAffinity" in line:
                try:
                    aff = float(line.split()[-1])
                except (IndexError, ValueError):
                    aff = None
            elif "CNNscore" in line:
                try:
                    cnn = float(line.split()[-1])
                except (IndexError, ValueError):
                    cnn = None
            elif line.startswith("ENDMDL"):
                model_scores.append({"model": idx, "affinity": aff, "cnn": cnn})
        for ms in model_scores:
            out_rows.append({"conf": i, "model": ms["model"],
                             "affinity": ms["affinity"], "cnn": ms["cnn"],
                             "pdbqt": outp, "scoring": scoring,
                             "engine": GNINA, "argv": cmd,
                             "engine_out_sha256": _sha256(outp)})
    logger.info("[closed-conf-arm] docked rows: %d", len(out_rows))
    return out_rows or None
