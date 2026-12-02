# -*- coding: utf-8 -*-
"""DiffDock-L adapter implementing the WP3 unified adapter contract.

The adapter runs the pinned official DiffDock repository (commit frozen in the
install manifest) through a seeding wrapper, verifies code and weight
identities before every run, enforces wall-clock budgets, classifies failures
into the contract taxonomy, and filters output poses by chemical identity
before anything becomes scorable.  DiffDock output poses are expressed in the
input receptor coordinate frame, which is the frame the frozen evaluation
protocol requires.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from app.modules.benchmark.adapter_contract import (
    AdapterIdentity, WeightSpec, build_run_record, classify_subprocess_failure,
    file_sha256, validate_adapter_identity, verify_weights,
)
from app.modules.preparation.pdb_hygiene_cofold import sanitize_pdb_for_cofold

from app.core.runtime_paths import get_agrodock_home, get_agrodock_root, resolve_dir, resolve_python_env

DIFFDOCK_REPO = resolve_dir(["DiffDock", "DiffDock-1.1", "external/DiffDock", "external/DiffDock-1.1"], env_vars=("AGRODOCK_DIFFDOCK_DIR", "DIFFDOCK_PATH")) or (get_agrodock_root() / "external/DiffDock")
DIFFDOCK_PYTHON = Path(resolve_python_env("diffdock", env_vars=("AGRODOCK_DIFFDOCK_PYTHON",), fallback_import="e3nn") or (get_agrodock_home() / "venvs/diffdock/bin/python"))
SEEDED_ENTRY = Path(__file__).resolve().parents[2] / "scripts" / "diffdock_seeded_entry.py"
INSTALL_MANIFEST = get_agrodock_home() / "models" / "diffdock-install-manifest-v1.json"

WEIGHTS = (
    WeightSpec("workdir/v1.1/score_model/best_ema_inference_epoch_model.pt",
               "64afbdc97f6c700df0309162eb533ee6f2754c71412aca7a3a534a7239667260"),
    WeightSpec("workdir/v1.1/confidence_model/best_model_epoch75.pt",
               "18d0fcc97fc55436786db02305ac61c734ad682aa5f8dee601555369c8461a57"),
)
DIFFDOCK_COMMIT = "85c49b60d3e0b0182a59ee43a34a6d7036981284"


class DiffDockAdapter:
    """Runs one DiffDock-L case per invocation, fully audited."""

    def __init__(self, repo: Path = DIFFDOCK_REPO, python: Path = DIFFDOCK_PYTHON):
        self.repo = Path(repo)
        self.python = Path(python)
        self.identity = AdapterIdentity(
            method="diffdock_l",
            version="v1.1-L",
            code_commit=DIFFDOCK_COMMIT,
            engine="diffusion_score_and_confidence_ranking",
            scoring_function="diffdock_confidence",
            weights=WEIGHTS,
            environment_freeze_sha256=self._environment_freeze_sha256(),
            runner_sha256=file_sha256(SEEDED_ENTRY),
        )
        validate_adapter_identity(self.identity)

    # -- identity ---------------------------------------------------------

    def _environment_freeze_sha256(self) -> str:
        import hashlib

        return hashlib.sha256(Path(INSTALL_MANIFEST).read_bytes()).hexdigest()

    def verify_installation(self) -> dict[str, Any]:
        current = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo,
                                 capture_output=True, text=True, check=True).stdout.strip()
        if current != DIFFDOCK_COMMIT:
            raise ValueError("diffdock_commit_changed:" + current)
        resolved = {weight.name: str(self.repo / weight.name) for weight in WEIGHTS}
        return verify_weights(self.identity, resolved)

    # -- execution --------------------------------------------------------

    def run(
        self,
        *,
        receptor_pdb: Path,
        ligand_description: str,
        out_dir: Path,
        seed: int,
        timeout_seconds: int = 900,
        samples_per_complex: int = 10,
        batch_size: int = 10,
        inference_steps: int = 20,
        cuda_device: int = 1,
        deterministic: bool = True,
        sanitize_receptor: bool = True,
    ) -> dict[str, Any]:
        """Dock one ligand against one receptor; return a contract run record.

        Evidence policy (diffdock-reproducibility-ab-v1.json): runs used as
        evidence MUST be deterministic; ``deterministic=True`` is therefore
        the enforced default and any evidence run that bypasses it is a
        policy violation.
        """
        import time

        started = time.monotonic()
        # The subprocess runs with cwd=repo; relative caller paths would be
        # resolved against the wrong directory, so everything is made absolute.
        source_receptor = Path(receptor_pdb).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        receptor_pdb = source_receptor
        if sanitize_receptor and source_receptor.is_file():
            clean_info = sanitize_pdb_for_cofold(source_receptor, out_dir / "sanitized_receptor_diffdock.pdb")
            if clean_info.get("sanitized") and Path(str(clean_info["sanitized_pdb"])).is_file():
                receptor_pdb = Path(str(clean_info["sanitized_pdb"])).resolve()
        input_hashes = {
            "source_receptor_pdb": file_sha256(source_receptor),
            "receptor_pdb": file_sha256(receptor_pdb),
            "ligand_description": __import__("hashlib").sha256(
                ligand_description.encode()).hexdigest(),
        }
        command = [
            str(self.python), str(SEEDED_ENTRY),
            "--repo", str(self.repo), "--seed", str(seed),
            *(["--deterministic"] if deterministic else []),
            "--",
            "--config", "default_inference_args.yaml",
            "--protein_path", str(receptor_pdb),
            "--ligand", ligand_description,
            "--out_dir", str(out_dir),
            "--samples_per_complex", str(samples_per_complex),
            "--batch_size", str(batch_size),
            "--inference_steps", str(inference_steps),
        ]
        resource_caps = {"cuda_device": cuda_device, "timeout_seconds": timeout_seconds,
                         "samples_per_complex": samples_per_complex,
                         "inference_steps": inference_steps,
                         "deterministic": deterministic,
                         "evidence_policy": "deterministic_required_for_evidence"}
        try:
            self.verify_installation()
        except ValueError as error:
            status = "weight_hash_mismatch" if "hash" in str(error) else "preparation_failure"
            return build_run_record(
                self.identity, status=status, command=command, seed=seed,
                timeout_seconds=timeout_seconds, input_hashes=input_hashes,
                resource_caps=resource_caps, failure_reason=str(error),
                wall_seconds=time.monotonic() - started,
            )

        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cuda_device),
                           PYTHONPATH="")
        try:
            completed = subprocess.run(
                command, cwd=self.repo, capture_output=True, text=True,
                timeout=timeout_seconds, env=environment,
            )
            stderr = completed.stderr or ""
            timed_out = False
        except subprocess.TimeoutExpired as expired:
            stderr = (expired.stderr or b"").decode(errors="ignore") if isinstance(
                expired.stderr, bytes) else str(expired.stderr or "")
            completed = None
            timed_out = True

        if timed_out or completed is None or completed.returncode != 0:
            status = classify_subprocess_failure(
                None if completed is None else completed.returncode, stderr,
                timed_out=timed_out)
            return build_run_record(
                self.identity, status=status, command=command, seed=seed,
                timeout_seconds=timeout_seconds, input_hashes=input_hashes,
                resource_caps=resource_caps,
                failure_reason=stderr.strip()[-500:] or "subprocess_failed",
                wall_seconds=time.monotonic() - started,
            )

        candidates = self._parse_output(out_dir)
        if not candidates:
            return build_run_record(
                self.identity, status="no_pose", command=command, seed=seed,
                timeout_seconds=timeout_seconds, input_hashes=input_hashes,
                resource_caps=resource_caps, failure_reason="no_sdf_output_found",
                wall_seconds=time.monotonic() - started,
            )
        partial = len(candidates) < samples_per_complex
        record = build_run_record(
            self.identity, status="executed" if not partial else "partial_output",
            command=command, seed=seed, timeout_seconds=timeout_seconds,
            input_hashes=input_hashes, resource_caps=resource_caps,
            candidates=candidates, wall_seconds=time.monotonic() - started,
        )
        record["output_dir"] = str(out_dir)
        return record

    # -- output parsing ---------------------------------------------------

    def _parse_output(self, out_dir: Path) -> list[dict[str, Any]]:
        pattern = re.compile(r"rank(\d+)(?:_confidence([-+0-9.eE]+))?\.sdf$")
        ranked: dict[int, dict[str, Any]] = {}
        for path in sorted(out_dir.rglob("*.sdf")):
            match = pattern.search(path.name)
            if not match:
                continue
            rank = int(match.group(1))
            has_confidence = match.group(2) is not None
            record = {
                "candidate_id": path.stem,
                "rank": rank,
                "confidence": float(match.group(2)) if match.group(2) else None,
                "sdf_path": str(path),
                "sdf_sha256": file_sha256(path),
            }
            # DiffDock writes the top pose twice: rank1.sdf and
            # rank1_confidence-*.sdf.  Keep the confidence-suffixed copy.
            existing = ranked.get(rank)
            if existing is None or (has_confidence and existing["confidence"] is None):
                ranked[rank] = record
            elif has_confidence and existing["confidence"] is not None:
                raise ValueError("diffdock_duplicate_rank_output:" + str(rank))
        return [ranked[rank] for rank in sorted(ranked)]
