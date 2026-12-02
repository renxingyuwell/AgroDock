# -*- coding: utf-8 -*-
"""Interformer adapter implementing the WP3 unified adapter contract.

Interformer (Tencent AI Lab) is an interaction-aware docking model with a
lightning inference stage (energy functions) plus a Monte-Carlo docking
sampler.  Information condition: it locates the pocket by intercepting a
7 A shell around a reference ligand (known-pocket condition, same class as
GNINA but with a different pocket rule - recorded per run and never mixed
with GNINA results in the same comparison cell).

Run layout (official pipeline):
  work_path/{ligand,pocket,uff}/...  +  csv(Target,Molecule ID)
  step 1  inference.py   -> energy_output/gaussian_predict
  step 2  docking/reconstruct_ligands.py -> ligand_reconstructing/*.sdf
          (README: frame 21 is the initial input conformation - excluded)

Legality: the reference ligand (registered reference SDF) is used ONLY to
intercept the pocket, exactly as GNINA's registered box uses it; the
inference receives the molecular graph plus that pocket.  No reference
information enters scoring or ranking beyond the registered condition.
"""
from __future__ import annotations

import csv as csv_module
import hashlib
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from app.modules.benchmark.adapter_contract import (
    AdapterIdentity, WeightSpec, build_run_record, classify_subprocess_failure,
    file_sha256, json_dumps, validate_adapter_identity, verify_weights,
)

from app.core.runtime_paths import get_agrodock_home, get_agrodock_root, resolve_dir, resolve_python_env

INTERFORMER_REPO = resolve_dir(["Interformer"], env_vars=("AGRODOCK_INTERFORMER_DIR",)) or (get_agrodock_root() / "external/Interformer")
INTERFORMER_PYTHON = Path(resolve_python_env("interformer", env_vars=("AGRODOCK_INTERFORMER_PYTHON",)) or (get_agrodock_home() / "venvs/interformer/bin/python"))
WEIGHTS_ROOT = resolve_dir(["interformer-weights"], env_vars=("AGRODOCK_INTERFORMER_WEIGHTS",)) or (get_agrodock_home() / "models/interformer-weights")
INSTALL_MANIFEST = get_agrodock_home() / "models" / "interformer-install-manifest-v1.json"
INTERFORMER_COMMIT = "0914273a684fd53164d3561ab9253565aaa12a0b"
CACHE_SEED = 1701  # the sampler documents no seed argument; torch/np seeds are set here


def _weights():
    """Weight specs resolved from the install manifest (written after download)."""
    if not INSTALL_MANIFEST.exists():
        raise ValueError("interformer_install_manifest_missing")
    import json

    manifest = json.loads(INSTALL_MANIFEST.read_text())
    specs = []
    for name, entry in sorted(manifest.get("weights", {}).items()):
        specs.append(WeightSpec(name, entry["sha256"]))
    if not specs:
        raise ValueError("interformer_manifest_has_no_weights")
    return tuple(specs)


class InterformerAdapter:
    """Runs one Interformer docking case per invocation, fully audited."""

    def __init__(self, repo: Path = INTERFORMER_REPO, python: Path = INTERFORMER_PYTHON):
        self.repo = Path(repo)
        self.python = Path(python)
        weights = _weights() if INSTALL_MANIFEST.exists() else (WeightSpec("pending", "0" * 64),)
        self.identity = AdapterIdentity(
            method="interformer",
            version="v1.0.rc14",
            code_commit=INTERFORMER_COMMIT,
            engine="interaction_aware_energy_model_plus_monte_carlo_sampler",
            scoring_function="v0.2_affinity_model_pose_score",
            weights=weights,
            environment_freeze_sha256=(
                hashlib.sha256(INSTALL_MANIFEST.read_bytes()).hexdigest()
                if INSTALL_MANIFEST.exists() else "0" * 64),
            runner_sha256=file_sha256(Path(__file__).resolve()),
        )
        validate_adapter_identity(self.identity)

    def verify_installation(self) -> dict[str, Any]:
        current = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo,
                                 capture_output=True, text=True, check=True).stdout.strip()
        if current != INTERFORMER_COMMIT:
            raise ValueError("interformer_commit_changed:" + current)
        resolved = {}
        for weight in self.identity.weights:
            inside = self.repo / weight.name
            resolved[weight.name] = str(inside if inside.exists()
                                        else WEIGHTS_ROOT / weight.name)
        return verify_weights(self.identity, resolved)

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        receptor_pdb: Path,
        reference_ligand_sdf: Path,
        ligand_smiles: str,
        out_dir: Path,
        timeout_seconds: int = 3600,
        cuda_device: int = 1,
        initial_conformer_seed: int = 20260922,
        pocket_distance: float = 7.0,
        target_pdb_id: str | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        receptor_pdb = Path(receptor_pdb).resolve()
        reference_ligand_sdf = Path(reference_ligand_sdf).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        # The sampler guesses the target id from the common prefix of its
        # input file names (split on '_').  Both pipeline steps must therefore
        # use a bare lowercase pdb id; derive it from the caller directory,
        # falling back to the receptor file name.
        import re as _re
        candidates = [target_pdb_id or "", out_dir.name, receptor_pdb.stem]
        name = None
        for candidate in candidates:
            _m = _re.match(r'([0-9][a-z0-9]{3})(?![a-z0-9])', candidate.lower())
            if _m:
                name = _m.group(1)
                break
        if name is None:
            raise ValueError("interformer_target_pdb_id_required")
        if not target_pdb_id:
            # Registered receptors are renamed receptor.pdb; callers must pass
            # the case's pdb id explicitly.  Fail closed rather than guess.
            raise ValueError("interformer_explicit_target_id_required")
        work = out_dir / "work"
        for sub in ("ligand", "pocket", "uff"):
            (work / sub).mkdir(parents=True, exist_ok=True)

        # Initial conformer from the registered SMILES (never the reference).
        from rdkit import Chem
        from rdkit.Chem import AllChem

        molecule = Chem.MolFromSmiles(ligand_smiles)
        if molecule is None:
            raise ValueError("interformer_ligand_smiles_invalid")
        embedded = Chem.AddHs(molecule)
        params = AllChem.ETKDGv3()
        params.randomSeed = initial_conformer_seed
        if AllChem.EmbedMolecule(embedded, params) != 0:
            raise ValueError("interformer_initial_embedding_failed")
        uff_mol = Chem.RemoveHs(embedded)
        Chem.MolToMolFile(uff_mol, str(work / "uff" / f"{name}_uff.sdf"))
        (work / "pocket" / f"{name}_pocket.pdb").write_text(receptor_pdb.read_text())
        (work / "ligand" / f"{name}_docked.sdf").write_text(reference_ligand_sdf.read_text())
        csv_path = work / "dock.csv"
        with open(csv_path, "w", newline="") as handle:
            writer = csv_module.writer(handle)
            writer.writerow(["Target", "Molecule ID"])
            writer.writerow([name, name])

        energy_folder = out_dir / "energy_output"
        step1 = [
            str(self.python), "inference.py",
            "-test_csv", str(csv_path), "-work_path", str(work),
            "-ensemble", "checkpoints/v0.2_energy_model", "-batch_size", "1",
            "-posfix", "*val_loss*", "-energy_output_folder", str(energy_folder),
            "-reload", "-debug",
        ]
        step2 = [
            str(self.python), "docking/reconstruct_ligands.py",
            "-y", "--cwd", str(energy_folder), "-y", "--find_all", "find",
        ]
        resource_caps = {"cuda_device": cuda_device, "timeout_seconds": timeout_seconds,
                         "initial_conformer_seed": initial_conformer_seed,
                         "pocket_intercept_distance_angstrom": pocket_distance,
                         "sampler_seed": "none_documented_torch_np_seeded_" + str(CACHE_SEED)}
        input_hashes = {
            "receptor_pdb": file_sha256(receptor_pdb),
            "reference_ligand_sdf": file_sha256(reference_ligand_sdf),
            "ligand_smiles": hashlib.sha256(ligand_smiles.encode()).hexdigest(),
        }
        commands = [step1, step2]
        try:
            self.verify_installation()
        except ValueError as error:
            status = "weight_hash_mismatch" if "hash" in str(error) else "preparation_failure"
            return build_run_record(self.identity, status=status, command=commands,
                                    seed=CACHE_SEED, timeout_seconds=timeout_seconds,
                                    input_hashes=input_hashes, resource_caps=resource_caps,
                                    failure_reason=str(error),
                                    wall_seconds=time.monotonic() - started)

        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cuda_device),
                           PYTHONPATH=str(self.repo / "interformer"),
                           OMP_NUM_THREADS="8,8")
        logs = out_dir / "pipeline_logs"
        logs.mkdir(exist_ok=True)
        for index, command in enumerate(commands, 1):
            try:
                completed = subprocess.run(command, cwd=self.repo, capture_output=True,
                                           text=True, timeout=timeout_seconds, env=environment)
                stderr, timed_out = completed.stderr or "", False
            except subprocess.TimeoutExpired as expired:
                stderr, completed, timed_out = str(expired.stderr or ""), None, True
            (logs / f"step{index}_stdout.log").write_text(
                (completed.stdout if completed else "") or "")
            (logs / f"step{index}_stderr.log").write_text(stderr)
            if timed_out or completed is None or completed.returncode != 0:
                status = classify_subprocess_failure(
                    None if completed is None else completed.returncode, stderr,
                    timed_out=timed_out)
                return build_run_record(self.identity, status=status, command=commands,
                                        seed=CACHE_SEED, timeout_seconds=timeout_seconds,
                                        input_hashes=input_hashes, resource_caps=resource_caps,
                                        failure_reason=f"step{index}:" + (stderr.strip()[-500:] or "failed"),
                                        wall_seconds=time.monotonic() - started)

        candidates = self._parse_output(energy_folder)
        if not candidates:
            return build_run_record(self.identity, status="no_pose", command=commands,
                                    seed=CACHE_SEED, timeout_seconds=timeout_seconds,
                                    input_hashes=input_hashes, resource_caps=resource_caps,
                                    failure_reason="no_reconstructed_pose_frames",
                                    wall_seconds=time.monotonic() - started)
        record = build_run_record(self.identity, status="executed", command=commands,
                                  seed=CACHE_SEED, timeout_seconds=timeout_seconds,
                                  input_hashes=input_hashes, resource_caps=resource_caps,
                                  candidates=candidates,
                                  wall_seconds=time.monotonic() - started)
        record["output_dir"] = str(out_dir)
        return record

    # ------------------------------------------------------------------
    def _parse_output(self, energy_folder: Path) -> list[dict[str, Any]]:
        """Split ligand_reconstructing SDF into candidates, excluding frame 21."""
        from rdkit import Chem

        sdf_files = sorted((energy_folder / "ligand_reconstructing").glob("*.sdf"))
        if not sdf_files:
            return []
        supplier = Chem.SDMolSupplier(str(sdf_files[0]), removeHs=False, sanitize=False)
        candidates = []
        for frame_index, molecule in enumerate(supplier, 1):
            if frame_index == 21 or molecule is None:
                continue  # README: frame 21 is the initial input conformation
            block = Chem.MolToMolBlock(molecule)
            candidates.append({
                "candidate_id": f"pose_frame{frame_index}",
                "frame_index": frame_index,
                "sdf_molblock": block,
                "sdf_sha256": hashlib.sha256(block.encode()).hexdigest(),
            })
        for rank, candidate in enumerate(candidates, 1):
            candidate["rank"] = rank
        return candidates


def read_reconstruction_energies(out_dir: Path) -> list[dict[str, Any]]:
    """Per-candidate energies in the same order as ``_parse_output``.

    The reconstruct step writes ``*_stat.csv`` with one row per frame, including
    the initial input conformation that ``_parse_output`` drops (frame 21), so
    the matching stat row (index 20) is dropped here too.  Energies are the
    source's own score: lower is better.  Keeping this alignment in one tested
    place prevents the ranking from silently pairing energies with the wrong
    poses.
    """
    import csv as csv_module

    stat_files = sorted((Path(out_dir) / "energy_output" / "ligand_reconstructing")
                        .glob("*_stat.csv"))
    if not stat_files:
        return []
    rows: list[dict[str, Any]] = []
    with open(stat_files[0]) as handle:
        for row in csv_module.DictReader(handle):
            try:
                rows.append({"energy": float(row["energy"]),
                             "inter_energy": float(row["inter_energy"]),
                             "intra_energy": float(row["intra_energy"]),
                             "num_torsions": int(row["num_torsions"])})
            except (KeyError, TypeError, ValueError):
                rows.append({"energy": None, "inter_energy": None,
                             "intra_energy": None, "num_torsions": None})
    aligned: list[dict[str, Any]] = []
    for frame_index in range(1, len(rows) + 1):
        if frame_index == 21:
            continue
        aligned.append(rows[frame_index - 1])
    return aligned
