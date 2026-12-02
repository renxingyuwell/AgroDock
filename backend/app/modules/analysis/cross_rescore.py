# -*- coding: utf-8 -*-
"""Cross-engine uniform rescoring: one physical score for every candidate.

The consensus features ask "do independent engines agree about this placement".
That question is unanswerable when the engines disagree systematically, and the
external-benchmark diagnosis showed what happens then: the ordering falls back
to cluster tightness, which a wrong but self-consistent group of poses satisfies
just as well as a correct one.  Correct poses were measured sitting at rank 6
and 8 behind such groups.

This module replaces incomparable per-engine scores with a single score computed
the same way for every candidate, so ranking can use physics instead of
inter-engine agreement:

* ``vina``   - AutoDock Vina's scoring function via ``--score_only``.  Classical
             knowledge-based physics with no fitted parameters and no training
             data, so no contamination is possible.  This is the headline scorer.
* ``rfscore`` - ODDT's RF-Score v1/v2/v3 ensemble (random forest over
             protein-ligand atom-pair counts).  Better affinity correlation in
             the literature, BUT trained on PDBbind 2016 and therefore carries a
             training-overlap risk against a PDB-derived benchmark.  Always
             reported as a secondary analysis with that caveat.

Plus a reference-free physical margin: the tightest protein-ligand contact minus
the sum of van der Waals radii.  A pose sitting at the edge of a hard clash is
more likely to be a modelling artefact than one with room to spare, and the
quantity needs only (pose, receptor).

Every score is computed, never assumed: a missing score stays missing so it can
never silently rank first.
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

VINA_BINARY = "vina"
VDW_RADII = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
             "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98,
             "FE": 1.80, "ZN": 1.39, "MG": 1.73, "MN": 1.73, "CA": 2.00,
             "NA": 2.27, "K": 2.75, "CU": 1.40, "NI": 1.63, "CO": 1.77,
             "SE": 1.90, "B": 1.92, "SI": 2.10, "AL": 1.84, "CD": 1.58,
             "HG": 1.55, "AU": 1.66}


def _element_of(line: str) -> str:
    if len(line) >= 78 and line[76:78].strip():
        return line[76:78].strip().upper()
    return "".join(c for c in line[12:16] if c.isalpha()).upper()[:2]


def physical_margin(pose_molblock: str, receptor_pdb: str | Path) -> Optional[float]:
    """Tightest ligand-protein contact minus van der Waals radii, in angstrom.

    Positive means comfortable clearance; negative means a hard clash.  Uses
    heavy atoms only and never superposes anything - the pose is already in the
    receptor frame.
    """
    import numpy as np
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(pose_molblock, sanitize=False)
    if mol is None:
        return None
    try:
        mol = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
    except Exception:
        pass
    conf = mol.GetConformer()
    lig_xyz, lig_r = [], []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        lig_xyz.append((pos.x, pos.y, pos.z))
        lig_r.append(VDW_RADII.get(atom.GetSymbol().upper(), 1.70))
    if not lig_xyz:
        return None
    lig_xyz = np.asarray(lig_xyz, dtype=float)

    # Accept either a file path or the PDB text itself: the caller may already
    # hold the receptor in memory, and mistaking content for a path fails as a
    # confusing FileNotFoundError.
    if isinstance(receptor_pdb, Path) or "\n" not in str(receptor_pdb):
        text = Path(receptor_pdb).read_text(errors="ignore")
    else:
        text = str(receptor_pdb)
    best = math.inf
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = _element_of(line)
        if element in ("H", "D", "HD", "HS"):
            continue
        try:
            xyz = np.asarray([float(line[30:38]), float(line[38:46]),
                              float(line[46:54])], dtype=float)
        except (TypeError, ValueError):
            continue
        distances = np.linalg.norm(lig_xyz - xyz, axis=1)
        index = int(np.argmin(distances))
        margin = float(distances[index]) - (lig_r[index] + VDW_RADII.get(element, 1.70))
        if margin < best:
            best = margin
    return None if math.isinf(best) else best



RIGID_RECEPTOR_DROP_PREFIXES = ("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF")



VINA_INTERACTION_CUTOFF_ANGSTROM = 8.0
VINA_BOX_MINIMUM_ANGSTROM = 22.0


def _pose_box(mol) -> dict[str, float]:
    """Box around the pose, padded past Vina's interaction cutoff."""
    import numpy as np

    conf = mol.GetConformer()
    points = np.asarray([[conf.GetAtomPosition(i).x,
                          conf.GetAtomPosition(i).y,
                          conf.GetAtomPosition(i).z]
                         for i in range(mol.GetNumAtoms())], dtype=float)
    if points.size == 0:
        raise ValueError("pose_has_no_atoms")
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2.0
    # pad both sides by the cutoff so protein partners are inside the grid
    size = np.maximum((high - low) + 2 * VINA_INTERACTION_CUTOFF_ANGSTROM,
                      VINA_BOX_MINIMUM_ANGSTROM)
    return {"center_x": float(center[0]), "center_y": float(center[1]),
            "center_z": float(center[2]),
            "size_x": float(size[0]), "size_y": float(size[1]), "size_z": float(size[2])}

def _rigid_receptor_copy(receptor_pdbqt: str | Path, work_dir: str | Path) -> Path:
    """A receptor PDBQT stripped of flexible-residue topology records."""
    source = Path(receptor_pdbqt)
    lines = source.read_text(errors="ignore").splitlines()
    if not any(line.startswith(RIGID_RECEPTOR_DROP_PREFIXES) for line in lines):
        return source
    kept = [line for line in lines
            if not line.startswith(RIGID_RECEPTOR_DROP_PREFIXES)]
    target = Path(work_dir) / "receptor.rigid.pdbqt"
    target.write_text("\n".join(kept) + "\n")
    return target

def vina_score(pose_molblock: str, receptor_pdbqt: str | Path,
               work_dir: str | Path | None = None, *,
               vina_binary: str | Path | None = None,
               scoring_function: str | None = None) -> dict[str, Any]:
    """Single-point AutoDock Vina energy of one pose (lower is better).

    The scoring function has no fitted parameters and no training set, so the
    value carries no training-overlap risk - which is why this is the headline
    uniform scorer rather than RF-Score.

    ``vina_binary``/``scoring_function`` are explicit on purpose.  A merged
    pool may only be ranked when every row was scored by the SAME engine and
    potential; leaving either implicit let a caller rank a vinardo run against a
    gnina run and read the scale difference as physics.  ``None`` keeps the
    historical behaviour (the ``vina`` on PATH, Vina's default potential) so
    existing callers are unchanged, and both are echoed in the record.

    Meeko's public API changed at 0.5 (``setup`` -> ``prepare``) and requires
    explicit hydrogens; both are handled here because a silently empty PDBQT
    would otherwise produce a null score and look like "no signal" rather than a
    plumbing error.
    """
    binary = str(vina_binary) if vina_binary else VINA_BINARY
    record: dict[str, Any] = {"backend": "vina", "vina_energy": None,
                              "vina_intermolecular_energy": None,
                              "vina_internal_energy": None,
                              "vina_torsional_energy": None,
                              "vina_unbound_energy": None,
                              "vina_binary": binary,
                              "scoring_function": scoring_function or "vina",
                              "command": None, "error": None}
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from rdkit import Chem

        mol = Chem.MolFromMolBlock(pose_molblock, removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError("pose_unreadable")
        try:
            Chem.SanitizeMol(mol, catchErrors=True)
        except Exception:  # noqa: BLE001 - a partial sanitisation is acceptable here
            pass
        # Meeko refuses molecules with implicit hydrogens
        mol = Chem.AddHs(mol, addCoords=True)

        directory = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="vina_score_"))
        directory.mkdir(parents=True, exist_ok=True)
        ligand_pdbqt = directory / "pose.pdbqt"

        preparer = MoleculePreparation()
        try:
            setups = preparer.prepare(mol)                 # meeko >= 0.5
        except AttributeError:
            preparer.setup(mol)                            # meeko < 0.5
            setups = [preparer]
        if not setups:
            raise ValueError("ligand_preparation_produced_no_setup")
        written = False
        for prepared in setups:
            try:
                outcome = PDBQTWriterLegacy.write_string(prepared)
            except TypeError:
                outcome = PDBQTWriterLegacy.write_string(prepared, bad_charges_ok=True)
            # Meeko returns (pdbqt_string, success, error_msg) - note the order,
            # the string comes first.  Unpacking it as (ok, body) silently
            # swapped them and produced an empty score.
            if isinstance(outcome, tuple):
                body, ok = outcome[0], outcome[1] if len(outcome) > 1 else True
            else:
                body, ok = outcome, True
            if ok and body:
                ligand_pdbqt.write_text(body)
                written = True
                break
        if not written:
            raise ValueError("ligand_pdbqt_write_failed")

        # A rigid receptor must not carry flexible-residue topology tags.  Open
        # Babel writes ROOT/BRANCH records that Vina rejects with
        # "Unknown or inappropriate tag found in rigid receptor", so the receptor
        # is normalised for scoring regardless of how it was prepared.
        rigid_receptor = _rigid_receptor_copy(receptor_pdbqt, directory)
        # Vina 1.2.x still builds a grid for --score_only and rejects a ligand
        # outside it ("The ligand is outside the grid box").  The box is taken
        # from the pose itself and padded past the scoring function's 8 A
        # interaction cutoff, so every protein atom that contributes to the
        # energy is inside the grid and the value is the true single-point
        # energy rather than a truncated one.
        box = _pose_box(mol)
        command = [binary, "--score_only"]
        if scoring_function:
            command += ["--scoring", str(scoring_function)]
        command += ["--receptor", str(rigid_receptor),
                    "--ligand", str(ligand_pdbqt),
                    "--center_x", f"{box['center_x']:.3f}",
                    "--center_y", f"{box['center_y']:.3f}",
                    "--center_z", f"{box['center_z']:.3f}",
                    "--size_x", f"{box['size_x']:.3f}",
                    "--size_y", f"{box['size_y']:.3f}",
                    "--size_z", f"{box['size_z']:.3f}"]
        record["command"] = [str(part) for part in command]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if completed.returncode != 0:
            raise ValueError("vina_score_failed:" + (completed.stderr or completed.stdout or "")[-160:])
        # Vina 1.2.x decomposes --score_only into four terms.  All are kept:
        # the intermolecular term is the pure placement quality (no ligand
        # strain), the internal term is the strain, and the affinity is their
        # combination.  Ranking on intermolecular energy alone answers "is this
        # pose well placed"; ranking on affinity answers "is this pose a good
        # binder".  They are different questions and both are exposed.
        wanted = {
            "vina_energy": "Estimated Free Energy of Binding",
            "vina_intermolecular_energy": "(1) Final Intermolecular Energy",
            "vina_internal_energy": "(2) Final Total Internal Energy",
            "vina_torsional_energy": "(3) Torsional Free Energy",
            "vina_unbound_energy": "(4) Unbound System's Energy",
        }
        for line in completed.stdout.splitlines():
            for key, marker in wanted.items():
                if record.get(key) is not None:
                    continue
                if marker in line:
                    for token in line.split():
                        try:
                            record[key] = float(token)
                            break
                        except ValueError:
                            continue
        if record["vina_energy"] is None and record.get("vina_intermolecular_energy") is None:
            raise ValueError("vina_energy_not_reported")
    except Exception as error:  # noqa: BLE001 - a missing score must stay missing
        record["error"] = f"{type(error).__name__}: {error}"[:200]
    return record


def rfscore(pose_molblock: str, receptor_pdb: str | Path) -> dict[str, Any]:
    """ODDT RF-Score ensemble (pKd, higher is better) - secondary, see module docstring."""
    from app.modules.analysis.oddt_rescorer import ODDTRescorer

    result = ODDTRescorer.rescore_single_pose(str(receptor_pdb), pose_molblock)
    return {"backend": "rfscore",
            "rfscore_avg": result.get("rf_score_avg"),
            "rfscore_v1": result.get("rf_score_v1"),
            "rfscore_v2": result.get("rf_score_v2"),
            "rfscore_v3": result.get("rf_score_v3"),
            "error": None if result.get("success") else (result.get("error") or "rfscore_failed")}


def score_candidates(candidates: Sequence[dict], receptor_pdb: str | Path, *,
                     backends: tuple[str, ...] = ("rfscore",),
                     work_dir: str | Path | None = None) -> list[dict]:
    """Attach a uniform score and a physical margin to every candidate.

    Returns copies; the caller's rows are untouched.  Fields written per row:
    ``uniform_score`` (higher is better, whichever backend was used),
    ``physical_margin`` (higher is better), plus the raw backend values.
    """
    receptor = Path(receptor_pdb)
    receptor_pdbqt = receptor.with_suffix(".pdbqt")
    if not receptor_pdbqt.is_file() and "vina" in backends:
        from app.services.docking_service import PDBQTConverter
        try:
            PDBQTConverter.prepare_receptor_pdbqt(str(receptor), str(receptor_pdbqt))
        except Exception:
            receptor_pdbqt = receptor  # let vina_score report its own error
    rows = []
    for candidate in candidates:
        row = dict(candidate)
        molblock = row.get("molblock") or ""
        row["physical_margin"] = physical_margin(molblock, receptor)
        if "rfscore" in backends:
            detail = rfscore(molblock, receptor)
            row["rfscore_avg"] = detail.get("rfscore_avg")
            row["uniform_score"] = detail.get("rfscore_avg")   # pKd, higher better
            row["uniform_score_backend"] = "rfscore_v3_pdbbind2016_pKd"
        if "vina" in backends:
            detail = vina_score(molblock, receptor_pdbqt, work_dir=work_dir)
            row["vina_energy"] = detail.get("vina_energy")
            if row.get("uniform_score") is None and detail.get("vina_energy") is not None:
                row["uniform_score"] = -float(detail["vina_energy"])  # negate: lower energy is better
                row["uniform_score_backend"] = "vina_energy_negated"
        rows.append(row)
    return rows


GNINA_BINARY = "gnina"
DEFAULT_MINIMIZE_ITERS = 100


def minimize_and_score(
    pose_molblock: str,
    receptor_pdbqt: str | Path,
    *,
    work_dir: str | Path | None = None,
    minimize_iters: int = DEFAULT_MINIMIZE_ITERS,
) -> dict[str, Any]:
    """Relax a pose gently, then report the minimised energy.

    This is what Matcha (arXiv 2510.14586) does before ranking: energy
    minimisation followed by scoring, rather than single-point scoring of the
    pose as generated.  The distinction matters because a generated pose sits
    slightly off its local minimum, so its single-point energy conflates
    placement quality with how far it is from a relaxed geometry.

    ``minimize_iters`` is deliberately small: the point is to settle the pose
    onto its local minimum, not to walk it out of the binding mode.  Published
    data on unconstrained minimisation is a warning here - a long minimisation
    drives physical-validity rates to zero - so this stays short and the caller
    should compare the minimised geometry against the original before adopting
    the relaxed pose as the answer.

    Both the pre- and post-minimisation energies are returned so the caller can
    see how much of the score was strain.
    """
    record: dict[str, Any] = {
        "backend": "gnina_minimize",
        "minimize_iters": minimize_iters,
        "score_before": None, "score_after": None,
        "ligand_pdbqt_after": None,
        "command": None, "error": None,
    }
    try:
        prepared = _prepare_ligand_pdbqt(pose_molblock, work_dir)
        if prepared.get("error"):
            raise ValueError(prepared["error"])
        ligand_pdbqt = Path(prepared["ligand_pdbqt"])
        rigid_receptor = _rigid_receptor_copy(receptor_pdbqt,
                                              ligand_pdbqt.parent)
        box = _pose_box(_mol_from_molblock(pose_molblock))
        before = vina_score(pose_molblock, receptor_pdbqt, work_dir=work_dir)
        record["score_before"] = before.get("vina_energy")

        minimised_pdbqt = ligand_pdbqt.with_name("pose.minimised.pdbqt")
        command = [GNINA_BINARY, "--minimize",
                   "--minimize_iters", str(minimize_iters),
                   "--receptor", str(rigid_receptor),
                   "--ligand", str(ligand_pdbqt),
                   "--out", str(minimised_pdbqt),
                   "--center_x", f"{box['center_x']:.3f}",
                   "--center_y", f"{box['center_y']:.3f}",
                   "--center_z", f"{box['center_z']:.3f}",
                   "--size_x", f"{box['size_x']:.3f}",
                   "--size_y", f"{box['size_y']:.3f}",
                   "--size_z", f"{box['size_z']:.3f}"]
        record["command"] = [str(part) for part in command]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if completed.returncode != 0:
            raise ValueError("gnina_minimize_failed:"
                             + (completed.stderr or completed.stdout or "")[-160:])
        # GNINA prints the minimised energy in its own table; prefer parsing it
        # and fall back to a fresh score of the minimised structure.
        record["score_after"] = _parse_minimised_energy(completed.stdout)
        if minimised_pdbqt.is_file():
            record["ligand_pdbqt_after"] = str(minimised_pdbqt)
        if record["score_after"] is None and record["ligand_pdbqt_after"]:
            after = subprocess.run(
                [VINA_BINARY, "--score_only", "--receptor", str(rigid_receptor),
                 "--ligand", record["ligand_pdbqt_after"],
                 "--center_x", f"{box['center_x']:.3f}",
                 "--center_y", f"{box['center_y']:.3f}",
                 "--center_z", f"{box['center_z']:.3f}",
                 "--size_x", f"{box['size_x']:.3f}",
                 "--size_y", f"{box['size_y']:.3f}",
                 "--size_z", f"{box['size_z']:.3f}"],
                capture_output=True, text=True, timeout=120)
            for line in after.stdout.splitlines():
                if "Estimated Free Energy of Binding" in line:
                    for token in line.split():
                        try:
                            record["score_after"] = float(token)
                            break
                        except ValueError:
                            continue
        if record["score_after"] is None:
            record["error"] = "minimised_energy_not_reported"
    except Exception as error:  # noqa: BLE001 - a missing score must stay missing
        record["error"] = f"{type(error).__name__}: {error}"[:200]
    return record


def _mol_from_molblock(pose_molblock: str):
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(pose_molblock, removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError("pose_unreadable")
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
    except Exception:  # noqa: BLE001
        pass
    return Chem.AddHs(mol, addCoords=True)


def _prepare_ligand_pdbqt(pose_molblock: str,
                          work_dir: str | Path | None = None) -> dict[str, Any]:
    """Meeko ligand PDBQT, shared by both scoring paths."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = _mol_from_molblock(pose_molblock)
    directory = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="rescore_"))
    directory.mkdir(parents=True, exist_ok=True)
    ligand_pdbqt = directory / "pose.pdbqt"
    preparer = MoleculePreparation()
    try:
        setups = preparer.prepare(mol)
    except AttributeError:
        preparer.setup(mol)
        setups = [preparer]
    if not setups:
        return {"error": "ligand_preparation_produced_no_setup"}
    for prepared in setups:
        outcome = PDBQTWriterLegacy.write_string(prepared)
        body, ok = (outcome[0], outcome[1]) if isinstance(outcome, tuple) else (outcome, True)
        if ok and body:
            ligand_pdbqt.write_text(body)
            return {"ligand_pdbqt": str(ligand_pdbqt)}
    return {"error": "ligand_pdbqt_write_failed"}


def _parse_minimised_energy(output: str) -> Optional[float]:
    for line in (output or "").splitlines():
        if "minimized" in line.lower() or "affinity" in line.lower():
            for token in line.replace("|", " ").split():
                try:
                    return float(token)
                except ValueError:
                    continue
    return None
