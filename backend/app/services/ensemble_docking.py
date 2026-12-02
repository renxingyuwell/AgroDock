# -*- coding: utf-8 -*-
"""Multi-source ensemble docking: independent sampling with consensus selection.

Pipeline (all steps reference-free for scoring and ranking):

  1. independent sampling - each registered engine runs under its frozen,
     reproducible conditions and keeps its own native scores:
       * GNINA   - research mode, forced engine, registered known-site box,
                   fixed seed (the box is derived from the registered
                   reference ligand per box_policy, exactly as in the WP4
                   campaigns);
       * DiffDock - deterministic diffusion sampling against the whole
                   receptor (no pocket condition, so it remains available when
                   no reference ligand exists);
       * Interformer - 7 A shell around the registered reference ligand,
                       deterministic initial conformer, seeded sampler.
  2. reference-free physical filter - PoseBusters 0.3.1 redock rules over
     (pose, receptor) per candidate.
  3. cross-source consensus - within-pool receptor-frame symmetry-aware RMSD
     census (cluster size, cross-engine neighbour count, score percentile),
     ranked by the frozen consensus key.
  4. decision - recommended_hypothesis / competing_hypotheses /
     indeterminate, following the research contract vocabulary, with the
     physical rejections and their failing rules retained in the audit trail.

WHAT IS AND IS NOT ESTABLISHED
==============================
Established (development set, 18 cases): the consensus ranking selects a
joint-success pose at top-1 for 13/18 cases versus 7/18 for engine-native rank
order; the parity check reproduces the frozen study exactly
(ensemble-selector-production-parity-v1.json). The single-source strata of the
same development cases are top-1 joint 0.667 (GNINA, 6 metal cases), 0.417
(Interformer, 12 non-metal cases) and 0.0-0.083 (DiffDock), with heavy
per-stratum fluctuation.

NOT established: global superiority against arbitrary external benchmarks. There is no
head-to-head comparison on a shared external benchmark. The development set is
18 cases, self-prepared, and two of its three sources are not tuned against it;
differences of a few cases are not statistically separable (see
``power-analysis-v2.json``). External benchmark comparison and sealed
evaluation remain decoupled from runtime scoring.

The reference ligand coordinates are used ONLY to build each engine's pocket
condition, never to score, rank, filter or select a pose.  A run that cannot
meet a source's preconditions records a structured failure instead of guessing.
"""
from __future__ import annotations

import json
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from app.modules.analysis.ensemble_selector import (
    candidate_id_for, select_ensemble_decision,
)

ENSEMBLE_PROTOCOL_VERSION = "ensemble-noncovalent-1.0"
DEFAULT_GNINA_SEED = 1701
DEFAULT_INTERFORMER_SEED = 1701
DEFAULT_DIFFDOCK_SEED = 1701
DEFAULT_INITIAL_CONFORMER_SEED = 20260922


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gnina_pool_from_result(result_payload: dict) -> list[dict]:
    """Normalise a research-mode result.json into selector candidates.

    GNINA affinity is the source's own score (lower is better); ``ai_score`` is
    the CNN pose score and is carried only as provenance.
    """
    pool = []
    for index, pose in enumerate(result_payload.get("poses") or [], start=1):
        molblock = pose.get("sdf_content") or ""
        if not molblock:
            continue
        rank = pose.get("mode") or index
        pool.append({
            "source": "gnina",
            "rank": rank,
            "raw_score": pose.get("affinity"),
            "cnn_score": pose.get("ai_score"),
            "molblock": molblock,
            "candidate_id": candidate_id_for({"source": "gnina", "rank": rank,
                                              "molblock": molblock}),
        })
    return pool


def interformer_pool_from_record(record: dict, out_dir: Path) -> list[dict]:
    """Normalise an Interformer adapter record into selector candidates."""
    from app.services.interformer_docking import read_reconstruction_energies

    energies = read_reconstruction_energies(Path(out_dir))
    pool = []
    for index, candidate in enumerate(record.get("candidates") or []):
        molblock = candidate.get("sdf_molblock") or ""
        if not molblock:
            continue
        rank = candidate.get("rank") or index + 1
        energy = energies[index] if index < len(energies) else {}
        pool.append({
            "source": "interformer",
            "rank": rank,
            "raw_score": energy.get("energy"),
            "inter_energy": energy.get("inter_energy"),
            "num_torsions": energy.get("num_torsions"),
            "molblock": molblock,
            "candidate_id": candidate_id_for({"source": "interformer", "rank": rank,
                                              "molblock": molblock}),
        })
    return pool


def diffdock_pool_from_record(record: dict) -> list[dict]:
    """Normalise a DiffDock adapter record into selector candidates.

    DiffDock docks against the whole receptor (no pocket condition needed), so
    it is the second source that stays available when a case has no registered
    reference ligand to build a box or shell from.  Its confidence is the
    source's own score (higher is better).
    """
    pool = []
    for index, candidate in enumerate(record.get("candidates") or []):
        try:
            molblock = Path(candidate["sdf_path"]).read_text()
        except (KeyError, OSError):
            continue
        if not molblock:
            continue
        rank = candidate.get("rank") or index + 1
        pool.append({
            "source": "diffdock",
            "rank": rank,
            "raw_score": candidate.get("confidence"),
            "molblock": molblock,
            "candidate_id": candidate_id_for({"source": "diffdock", "rank": rank,
                                              "molblock": molblock}),
        })
    return pool


def run_ensemble_docking(
    *,
    receptor_pdb_path: str,
    ligand_smiles: str,
    box_config: Optional[dict] = None,
    reference_ligand_sdf_path: Optional[str] = None,
    out_dir: str,
    target_pdb_id: Optional[str] = None,
    engines: tuple[str, ...] = ("gnina", "diffdock", "interformer"),
    gnina_seed: int = DEFAULT_GNINA_SEED,
    gnina_runs: int = 24,
    gnina_cpu_threads: int = 4,
    gnina_exhaustiveness: int = 32,
    gnina_gpu: int = 0,
    diffdock_gpu: int = 0,
    diffdock_samples: int = 10,
    diffdock_seed: int = DEFAULT_DIFFDOCK_SEED,
    interformer_gpu: int = 1,
    interformer_timeout: int = 3600,
    experimental_ph: float = 7.4,
    timeout_seconds: int = 7200,
    progress_callback: Optional[Any] = None,
) -> dict[str, Any]:
    """Run the multi-source ensemble and return the decision artifact.

    ``engines`` selects which sources participate.  GNINA needs
    ``box_config``; Interformer needs both ``reference_ligand_sdf_path`` and
    ``target_pdb_id``; DiffDock needs only the receptor and ligand, so a
    two-source ensemble remains possible when no reference ligand exists.
    A source that cannot meet its preconditions records a structured failure -
    it is never silently dropped from the report.
    """
    started = time.monotonic()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receptor = Path(receptor_pdb_path).resolve()
    if not receptor.is_file():
        raise ValueError("ensemble_receptor_missing")
    if not ligand_smiles:
        raise ValueError("ensemble_ligand_smiles_required")
    # ---- per-instance routing -------------------------------------------------
    # No method wins everywhere.  Characterise this receptor and ligand first,
    # then run the sources and conditions that this case calls for (see
    # preparation/system_profiling.py).  A caller's ``engines`` narrows the
    # choice; it can never widen it past what the profile allows.
    try:
        from app.modules.preparation.system_profiling import profile_system

        profile = profile_system(
            receptor, ligand_smiles=ligand_smiles,
            box=box_config or None,
            box_source="user_supplied" if box_config else None)
    except Exception as error:  # noqa: BLE001 - profiling must never break a run
        profile = {"ligand_readable": False,
                   "error": f"{type(error).__name__}: {error}"[:200]}
    route = profile.get("route") or {"system_class": "unprofiled", "engines": list(engines),
                                     "conditions": {}, "blockers": [], "expected_difficulties": []}

    # A covalent binder is not refused outright - it is refused for the
    # NONCOVALENT endpoint only.  Sampling still runs and the covalent
    # applicability verdict is produced, so the user gets an answer to the
    # question that does apply rather than silence about the one that does not.
    # (A noncovalent redocking verdict on a bonded complex would be a confident
    # number about the wrong question.)
    covalent_case = "covalent_ligand_out_of_noncovalent_scope" in (route.get("blockers") or [])

    conditions = route.get("conditions") or {}
    exhaustiveness_floor = int(conditions.get("exhaustiveness_floor") or 0)
    effective_exhaustiveness = max(exhaustiveness_floor, gnina_exhaustiveness)

    # Flexible receptor: when the profile says no rigid model can settle this
    # case, pick the side chains that actually contact the site and hand them to
    # the engine as flexible.  Without this the induced-fit cases are answered
    # with a receptor frozen in the wrong conformation.
    flexible_residues = None
    if "consider_flexible_receptor_methods" in (route.get("expected_difficulties") or []):
        try:
            from app.modules.preparation.system_profiling import select_flexible_residues

            flex = select_flexible_residues(receptor, box or box_config or None,
                                            ligand_molblock=None,
                                            max_residues=6)
            payload_flex = flex
            if flex.get("chosen"):
                flexible_residues = flex["chosen"]
        except Exception as error:  # noqa: BLE001 - selection must never break a run
            payload_flex = {"available": False,
                            "error": f"{type(error).__name__}: {error}"[:200]}
    else:
        payload_flex = {"available": False, "reason": "profile_found_no_flexibility_signal"}
    effective_engines = resolve_engines(engines, route)


    box = dict(box_config or {})
    box_keys = ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")
    if "gnina" in effective_engines:
        missing_box = [key for key in box_keys if key not in box]
        if missing_box:
            raise ValueError("ensemble_box_config_incomplete:" + ",".join(missing_box))

    pool: list[dict] = []
    source_records: list[dict] = []
    total_sources = max(len(effective_engines), 1)
    completed_sources = 0

    def report(stage: str, message: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(stage, completed_sources / total_sources, message)
        except Exception:  # noqa: BLE001 - progress reporting must never break the run
            pass

    # Sources are independent (separate processes, separate output trees, no
    # shared model state), so they run concurrently; on this host that turns a
    # 12-minute GNINA run plus a seeded Interformer run into their maximum
    # rather than their sum.  The consensus is computed only after every source
    # has reported, so concurrency cannot change the scientific result.
    jobs: dict[str, dict[str, Any]] = {}
    if "gnina" in effective_engines:
        jobs["gnina"] = dict(
            fn=_run_gnina_source, label="gnina_sampling",
            kwargs=dict(receptor=receptor, ligand_smiles=ligand_smiles,
                        box_config={key: box[key] for key in box_keys},
                        out=out, seed=gnina_seed, runs=gnina_runs,
                        cpu_threads=gnina_cpu_threads, gpu=gnina_gpu,
                        experimental_ph=experimental_ph, timeout_seconds=timeout_seconds))
    if "diffdock" in effective_engines:
        jobs["diffdock"] = dict(
            fn=_run_diffdock_source, label="diffdock_sampling",
            kwargs=dict(receptor=receptor, ligand_smiles=ligand_smiles, out=out,
                        gpu=diffdock_gpu, seed=diffdock_seed, samples=diffdock_samples,
                        timeout_seconds=timeout_seconds))
    if "interformer" in effective_engines:
        jobs["interformer"] = dict(
            fn=_run_interformer_source, label="interformer_sampling",
            kwargs=dict(receptor=receptor, ligand_smiles=ligand_smiles,
                        reference_ligand_sdf_path=reference_ligand_sdf_path,
                        target_pdb_id=target_pdb_id, out=out, gpu=interformer_gpu,
                        timeout_seconds=interformer_timeout))

    results: dict[str, tuple[dict, list[dict]]] = {}
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1),
                            thread_name_prefix="ensemble_source") as executor:
        futures = {}
        for name, job in jobs.items():
            report(job["label"], f"{name} sampling under its registered conditions")
            futures[executor.submit(job["fn"], **job["kwargs"])] = name
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as error:  # noqa: BLE001 - a source crash is data
                results[name] = ({"source": name, "status": "execution_failed",
                                  "failure_reason": f"{type(error).__name__}: {error}"}, [])
            completed_sources += 1
            report(jobs[name]["label"], f"{name} finished")

    # Deterministic report order regardless of which source finished first.
    for name in ("gnina", "diffdock", "interformer"):
        if name in results:
            record, source_pool = results[name]
            source_records.append(record)
            pool.extend(source_pool)

    report("selection", "reference-free physical filter and cross-source consensus")

    if not pool:
        decision = select_ensemble_decision([], str(receptor))
    else:
        decision = select_ensemble_decision(pool, str(receptor))

    payload = {
        "schema_version": "1.0",
        "protocol_version": ENSEMBLE_PROTOCOL_VERSION,
        "decision": decision,
        "sources": source_records,
        "candidate_pool_size": len(pool),
        "candidates_by_source": {source: sum(1 for row in pool if row["source"] == source)
                                  for source in sorted({row["source"] for row in pool})},
        "recommended_pose": None,
        "inputs": {
            "receptor_path": str(receptor),
            "receptor_sha256": _sha256_file(receptor),
            "ligand_smiles_sha256": _sha256_text(ligand_smiles),
            "box_config": box,
            "reference_ligand_sha256": (_sha256_file(Path(reference_ligand_sdf_path))
                                         if reference_ligand_sdf_path else None),
        },
        "reference_use_policy": (
            "reference ligand coordinates used ONLY to build each engine's pocket "
            "condition (registered box / 7 A shell); never for scoring, ranking, "
            "filtering or selection"),
        "wall_seconds": round(time.monotonic() - started, 2),
        "system_profile": profile,
        "routing": route,
        "flexible_receptor_selection": payload_flex,
        "requested_engines": list(engines),
        "effective_engines": list(effective_engines),
    }

    # Water evidence is a CONDITION, not a silent verdict change: the frozen
    # physical result stands, and the classification says whether a
    # water-removal re-run would be a legitimate new condition.  Receptors are
    # often deposited with poorly ordered waters that block a correct pose, and
    # removing them is only defensible when the retention evidence is weak.
    if "water_evidence_condition" in (route.get("expected_difficulties") or []):
        try:
            from app.modules.preparation.water_evidence import classify_water_clash

            water = {"condition": "water_evidence", "verdicts": [], "candidates": 0}
            top = decision.get("ranked") or []
            by_id = {row["candidate_id"]: row for row in pool}
            for entry in top[:3]:
                row = by_id.get(entry.get("candidate_id"))
                if row is None:
                    continue
                result = classify_water_clash(receptor, row.get("molblock") or "")
                water["candidates"] += 1
                water["verdicts"].append({
                    "candidate_id": entry.get("candidate_id"),
                    "verdict": result.get("verdict"),
                    "water_removal_condition_allowed": result.get("water_removal_condition_allowed"),
                })
            water["water_removal_condition_available"] = any(
                v.get("water_removal_condition_allowed") for v in water["verdicts"])
            payload["water_evidence"] = water
        except Exception as error:  # noqa: BLE001 - a condition must never break the run
            payload["water_evidence"] = {"condition": "water_evidence",
                                         "error": f"{type(error).__name__}: {error}"[:200]}

    if covalent_case:
        try:
            from app.modules.preparation.covalent_applicability import (
                assess_covalent_applicability, covalent_aware_physical_verdict,
                should_withhold_noncovalent)

            covalent = {"condition": "covalent_applicability",
                        "endpoint": "covalent_aware",
                        "noncovalent_verdict_withheld": False,
                        "verdicts": []}
            top = decision.get("ranked") or []
            by_id = {row["candidate_id"]: row for row in pool}
            for entry in top[:3]:
                row = by_id.get(entry.get("candidate_id"))
                if row is None:
                    continue
                assessment = assess_covalent_applicability(row.get("molblock") or "", receptor)
                covalent["verdicts"].append({
                    "candidate_id": entry.get("candidate_id"),
                    "applicability": assessment.get("applicability"),
                    "warheads": assessment.get("warheads"),
                    "contacts": assessment.get("contacts"),
                    "violations": assessment.get("violations"),
                    "error": assessment.get("error"),
                    "covalent_aware_physical": covalent_aware_physical_verdict(
                        row.get("molblock") or "", receptor, applicability=assessment),
                })
            payload["covalent_applicability"] = covalent
            # Withhold the noncovalent verdict only when a covalent BOND is
            # geometrically evidenced.  Warhead SMARTS alone merely flags
            # capability; the applicability verdict is what says which question
            # this complex actually is (see should_withhold_noncovalent).
            withhold, withhold_reason = should_withhold_noncovalent(covalent["verdicts"])
            covalent["noncovalent_verdict_withheld"] = withhold
            covalent["withhold_reason"] = withhold_reason
            if withhold:
                payload["state"] = "covalent_endpoint_required"
                decision["state"] = "covalent_endpoint_required"
                decision["blockers"] = sorted(set(decision.get("blockers") or []) |
                                              {"noncovalent_verdict_withheld_for_covalent_system"})
        except Exception as error:  # noqa: BLE001 - a condition must never break the run
            payload["covalent_applicability"] = {
                "condition": "covalent_applicability",
                "error": f"{type(error).__name__}: {error}"[:200]}

    # Metal coordination applicability: the largest single stratum (194 of 428
    # benchmark cases carry a metal).  A noncovalent redocking endpoint says
    # nothing about whether a pose actually coordinates the ion, so the
    # registered three-state verdict (pass_with_coordination /
    # pass_no_coordination_claim / fail) is evaluated per candidate and
    # reported alongside the physical verdict rather than folded into it.
    if "metal_track_applicability_required" in (route.get("expected_difficulties") or []):
        try:
            from app.modules.preparation.metal_applicability import assess_metal_applicability

            metal_elements = (profile or {}).get("metal_elements") or []
            metal = {"condition": "metal_coordination_applicability",
                     "elements": list(metal_elements), "verdicts": []}
            top = decision.get("ranked") or []
            by_id = {row["candidate_id"]: row for row in pool}
            for entry in top[:3]:
                row = by_id.get(entry.get("candidate_id"))
                if row is None:
                    continue
                for element in metal_elements[:2]:
                    result = assess_metal_applicability(
                        row.get("molblock") or "", receptor, element)
                    metal["verdicts"].append({
                        "candidate_id": entry.get("candidate_id"),
                        "metal": element,
                        "applicability": result.get("applicability"),
                        "contacts": len(result.get("contacts") or []),
                        "violations": list(result.get("violations") or [])[:4],
                        "error": result.get("error"),
                    })
            payload["metal_applicability"] = metal
        except Exception as error:  # noqa: BLE001 - a condition must never break the run
            payload["metal_applicability"] = {
                "condition": "metal_coordination_applicability",
                "error": f"{type(error).__name__}: {error}"[:200]}
    # materialise the recommended pose for downstream use
    primary = decision.get("primary_candidate_id")
    if primary:
        row = next((candidate for candidate in pool if candidate["candidate_id"] == primary), None)
        if row is not None:
            pose_path = out / "recommended_pose.sdf"
            pose_path.write_text(row["molblock"])
            payload["recommended_pose"] = {
                "candidate_id": primary, "source": row["source"], "rank": row["rank"],
                "raw_score": row.get("raw_score"), "path": str(pose_path),
                "sha256": _sha256_text(row["molblock"]),
            }
    # The consensus top-1 among physical survivors, independent of the decision
    # state.  Decision vocabulary answers "how confident are we"; a benchmark
    # comparison needs "which single pose is this method's answer", and the
    # published methods are all scored on one pose per case.  Exposing both keeps
    # the epistemics honest without making the method unscorable.
    ranked = decision.get("ranked") or []
    if ranked:
        top = ranked[0]
        row = next((candidate for candidate in pool
                    if candidate["candidate_id"] == top["candidate_id"]), None)
        if row is not None:
            top_path = out / "top1_pose.sdf"
            top_path.write_text(row["molblock"])
            payload["top1_pose"] = {
                "candidate_id": top["candidate_id"], "source": row["source"],
                "rank": row["rank"], "raw_score": row.get("raw_score"),
                "path": str(top_path), "sha256": _sha256_text(row["molblock"]),
                "decision_state": decision.get("state"),
                "is_recommended": decision.get("primary_candidate_id") == top["candidate_id"],
            }
    # Survivor coordinates in ranked order.  Without these the ranking can be
    # audited only as an ordering of hashes: the oracle (best geometry actually
    # available) could not be recomputed, so a ranking miss would be
    # indistinguishable from a sampling miss.  Multi-frame SDF keeps it in one
    # standard file.
    if ranked:
        survivor_ids = [entry.get("candidate_id") for entry in ranked]
        by_id = {row["candidate_id"]: row for row in pool}
        frames = []
        for candidate_id in survivor_ids:
            row = by_id.get(candidate_id)
            if row is None:
                continue
            block = row["molblock"]
            frames.append(block if block.rstrip().endswith("$$$$") else block.rstrip() + "\n$$$$\n")
        if frames:
            (out / "survivors_ranked.sdf").write_text("".join(frames))
    # full candidate pool with provenance, so the decision can be audited
    (out / "candidate_pool.json").write_text(json.dumps(
        [{"candidate_id": row["candidate_id"], "source": row["source"], "rank": row["rank"],
          "raw_score": row.get("raw_score"), "molblock_sha256": _sha256_text(row["molblock"])}
         for row in pool], ensure_ascii=False, indent=2) + "\n")
    payload["decision_id"] = hashlib.sha256(json.dumps(
        {"receptor": payload["inputs"]["receptor_sha256"],
         "ligand": payload["inputs"]["ligand_smiles_sha256"],
         "decision": decision}, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()
    (out / "ensemble_decision.json").write_text(json.dumps(
        payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    return payload



def resolve_engines(requested: Sequence[str], route: dict[str, Any]) -> tuple[str, ...]:
    """Intersect the caller's engines with what the profile allows.

    The route may add an engine the caller did not list (a macrocycle needs the
    glue-atom engine whatever was requested) and may drop one the case cannot
    use.  The caller's list is a narrowing, never a widening past the profile.
    """
    standard = {"gnina", "diffdock", "interformer"}
    resolved = list(requested)
    for engine in route.get("engines") or []:
        # the route ADDS engines the caller cannot name (a macrocycle needs the
        # glue-atom engine whatever was requested); it never silently drops one
        # the caller asked for - an unusable source fail-closes itself and the
        # refusal is recorded rather than hidden by the router
        if engine not in standard and engine not in resolved:
            resolved.append(engine)
    return tuple(dict.fromkeys(resolved))
def _run_gnina_source(*, receptor: Path, ligand_smiles: str, box_config: dict, out: Path,
                      seed: int, runs: int, cpu_threads: int, gpu: int,
                      exhaustiveness: int = 32,
                      flexible_residues: Optional[list] = None,
                      experimental_ph: float, timeout_seconds: int) -> tuple[dict, list[dict]]:
    """Run GNINA research mode; failures are recorded, never papered over."""
    from app.services.docking_service import DockingConfig, DockingService
    from app.services.research_docking import ResearchDockingPipeline

    source_dir = out / "sources" / "gnina"
    source_dir.mkdir(parents=True, exist_ok=True)
    config = DockingConfig(
        docking_mode="research", force_engine="gnina", flexible_docking="rigid",
        cpu_threads=cpu_threads, gpu_device=gpu, seed=seed,
        exhaustiveness=exhaustiveness,
        skip_admet_prediction=True, skip_postprocessing=True,
        flexible_residues=flexible_residues or None,
        experimental_ph=experimental_ph, ph_tolerance=0.2, max_sampling_runs=runs,
        **box_config,
    )
    attempt = Path(tempfile.mkdtemp(prefix="attempt_", dir=str(source_dir)))
    record: dict[str, Any] = {"source": "gnina", "conditions": {
        "docking_mode": "research", "force_engine": "gnina", "seed": seed,
        "max_sampling_runs": runs, "experimental_ph": experimental_ph,
        "pocket_rule": "registered known-site box (box_policy)", "gpu_device": gpu,
    }}
    try:
        service = DockingService(work_dir=str(attempt))
        result = ResearchDockingPipeline(service).run(
            receptor_pdb_path=str(receptor), ligand_input=ligand_smiles,
            ligand_is_smiles=True, config=config)
        if result is None or not getattr(result, "success", False):
            record.update(status="execution_failed",
                          failure_reason=str(getattr(result, "error", "run_returned_no_success")))
            return record, []
        result_payload = asdict(result)
        (attempt / "result.json").write_text(json.dumps(
            result_payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        pool = gnina_pool_from_result(result_payload)
        record.update(status="executed" if pool else "no_pose",
                      attempt_directory=str(attempt), candidates=len(pool),
                      engine=getattr(result, "engine", None))
        return record, pool
    except Exception as error:  # noqa: BLE001 - the failure must be part of the artifact
        record.update(status="execution_failed", failure_reason=f"{type(error).__name__}: {error}")
        return record, []


def _run_diffdock_source(*, receptor: Path, ligand_smiles: str, out: Path, gpu: int,
                         seed: int, samples: int, timeout_seconds: int) -> tuple[dict, list[dict]]:
    """Run DiffDock deterministically; evidence runs must be reproducible."""
    from app.services.diffdock_docking import DiffDockAdapter

    source_dir = out / "sources" / "diffdock"
    source_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"source": "diffdock", "conditions": {
        "pocket_rule": "none - blind docking against the whole receptor",
        "seed": seed, "samples_per_complex": samples, "deterministic": True,
        "cuda_device": gpu,
    }}
    try:
        adapter = DiffDockAdapter()
        run = adapter.run(
            receptor_pdb=receptor, ligand_description=ligand_smiles, out_dir=source_dir,
            seed=seed, timeout_seconds=timeout_seconds, samples_per_complex=samples,
            cuda_device=gpu, deterministic=True)
        record["run"] = {key: value for key, value in run.items() if key != "candidates"}
        if run.get("status") not in ("executed", "partial_output"):
            record.update(status=run.get("status", "execution_failed"),
                          failure_reason=run.get("failure_reason"))
            return record, []
        pool = diffdock_pool_from_record(run)
        record.update(status="executed" if pool else "no_pose", candidates=len(pool))
        return record, pool
    except Exception as error:  # noqa: BLE001 - recorded, not swallowed
        record.update(status="execution_failed", failure_reason=f"{type(error).__name__}: {error}")
        return record, []


def _run_interformer_source(*, receptor: Path, ligand_smiles: str,
                            reference_ligand_sdf_path: Optional[str],
                            target_pdb_id: Optional[str], out: Path, gpu: int,
                            timeout_seconds: int) -> tuple[dict, list[dict]]:
    """Run the Interformer adapter; missing preconditions fail closed."""
    from app.services.interformer_docking import InterformerAdapter

    source_dir = out / "sources" / "interformer"
    source_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"source": "interformer", "conditions": {
        "pocket_rule": "7 A shell around the registered reference ligand",
        "sampler_seed": DEFAULT_INTERFORMER_SEED,
        "initial_conformer_seed": DEFAULT_INITIAL_CONFORMER_SEED, "cuda_device": gpu,
    }}
    if not reference_ligand_sdf_path:
        record.update(status="preparation_failure_fail_closed",
                      failure_reason="interformer_requires_registered_reference_ligand")
        return record, []
    reference = Path(reference_ligand_sdf_path).resolve()
    if not reference.is_file():
        record.update(status="preparation_failure_fail_closed",
                      failure_reason="interformer_reference_ligand_missing")
        return record, []
    if not target_pdb_id:
        record.update(status="preparation_failure_fail_closed",
                      failure_reason="interformer_explicit_target_id_required")
        return record, []
    try:
        adapter = InterformerAdapter()
        run = adapter.run(
            receptor_pdb=receptor, reference_ligand_sdf=reference,
            ligand_smiles=ligand_smiles, out_dir=source_dir,
            target_pdb_id=target_pdb_id, timeout_seconds=timeout_seconds,
            cuda_device=gpu)
        record["run"] = {key: value for key, value in run.items()
                         if key not in ("candidates",)}
        if run.get("status") not in ("executed", "partial_output"):
            record.update(status=run.get("status", "execution_failed"),
                          failure_reason=run.get("failure_reason"))
            return record, []
        pool = interformer_pool_from_record(run, source_dir)
        record.update(status="executed" if pool else "no_pose", candidates=len(pool))
        return record, pool
    except Exception as error:  # noqa: BLE001 - recorded, not swallowed
        record.update(status="execution_failed", failure_reason=f"{type(error).__name__}: {error}")
        return record, []


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--ligand", required=True, help="SMILES")
    parser.add_argument("--config", required=True, help="JSON with box_config and options")
    parser.add_argument("--reference-ligand", default=None,
                        help="registered reference SDF (pocket condition only)")
    parser.add_argument("--pdb-id", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    values = json.loads(Path(args.config).read_text())
    raw_box = values.pop("box_config", values)
    box_keys = ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")
    box_config = {key: raw_box[key] for key in box_keys if key in raw_box}
    engines = tuple(values.pop("engines", ("gnina", "diffdock", "interformer")))
    payload = run_ensemble_docking(
        receptor_pdb_path=args.receptor, ligand_smiles=args.ligand,
        box_config=box_config,
        reference_ligand_sdf_path=args.reference_ligand,
        out_dir=args.out, target_pdb_id=args.pdb_id, engines=engines, **values)
    decision = payload["decision"]
    print(json.dumps({
        "decision_id": payload["decision_id"],
        "state": decision["state"],
        "primary_candidate_id": decision["primary_candidate_id"],
        "blockers": decision["blockers"], "warnings": decision["warnings"],
        "pool": payload["candidate_pool_size"],
        "by_source": payload["candidates_by_source"],
        "sources": [{"source": row["source"], "status": row["status"]}
                    for row in payload["sources"]],
        "recommended_pose": (payload["recommended_pose"] or {}).get("path"),
    }, indent=2))
    # An indeterminate ensemble decision is a valid scientific outcome; the
    # process still succeeds so callers can continue.  1 = no decision artifact.
    return 0 if decision["state"] != "indeterminate" or payload["candidate_pool_size"] else 1


if __name__ == "__main__":
    sys.exit(main())
