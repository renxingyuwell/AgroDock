"""Mode-specific scientific protocols for single-ligand docking.

The three UI modes represent increasing evidence depth, not three interchangeable
buttons.  This module is intentionally deterministic: scientific search depth must
not silently change with the workstation on which a task happens to run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class ModeProtocol:
    mode: str
    purpose: str
    min_exhaustiveness: int
    min_modes: int
    min_conformers: int
    min_replicates: int
    max_microstates: int
    enumerate_microstates: bool
    correlated_scorer_consensus: bool
    independent_method_required: bool
    md_instability_screen: bool
    maximum_claim: str


PROTOCOLS: Dict[str, ModeProtocol] = {
    "research": ModeProtocol(
        mode="research", purpose="统一分子互作研究流程",
        min_exhaustiveness=32, min_modes=20, min_conformers=2, min_replicates=3,
        max_microstates=8, enumerate_microstates=True, correlated_scorer_consensus=False,
        independent_method_required=False, md_instability_screen=False,
        maximum_claim="validated_replicated_computational_hypothesis"),
    "standard": ModeProtocol(
        mode="standard",
        purpose="快速、可重复的结合模式假说生成",
        min_exhaustiveness=24,
        min_modes=12,
        min_conformers=1,
        min_replicates=1,
        max_microstates=1,
        enumerate_microstates=False,
        correlated_scorer_consensus=False,
        independent_method_required=False,
        md_instability_screen=False,
        maximum_claim="exploratory_pose_hypothesis",
    ),
    "precise": ModeProtocol(
        mode="precise",
        purpose="多微状态、多构象、多重复的稳健构象簇",
        min_exhaustiveness=48,
        min_modes=24,
        min_conformers=3,
        min_replicates=3,
        max_microstates=8,
        enumerate_microstates=True,
        correlated_scorer_consensus=True,
        independent_method_required=False,
        md_instability_screen=False,
        maximum_claim="replicated_computational_pose_hypothesis",
    ),
    "crossval": ModeProtocol(
        mode="crossval",
        purpose="精准协议加独立扩散模型和短程物理排雷",
        min_exhaustiveness=48,
        min_modes=24,
        min_conformers=3,
        min_replicates=3,
        max_microstates=8,
        enumerate_microstates=True,
        correlated_scorer_consensus=True,
        independent_method_required=True,
        md_instability_screen=True,
        maximum_claim="prioritized_mutagenesis_candidate_hypothesis",
    ),
}


def normalize_mode(value: Any) -> str:
    mode = str(value or "standard").strip().lower()
    if mode == "consensus":  # backward-compatible API value
        return "precise"
    if mode not in PROTOCOLS:
        raise ValueError(f"unsupported docking_mode: {mode}")
    return mode


# --- Versioned frozen profiles (R5.1 D00) -----------------------------------
#
# A frozen profile pins preparation/site/search/scoring/selector explicitly.
# When ``config.protocol_id`` is set, ``apply_mode_protocol`` must not raise the
# profile's numbers to the legacy mode minimums afterwards: the profile IS the
# audited search configuration, not a starting point for silent tightening.

FROZEN_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "r4-compat-v1": {
        "protocol_id": "r4-compat-v1",
        "purpose": ("replay and migration verification of the R4 fixed-pool "
                    "configuration; not a claimed-better preparation"),
        "fixed_ligand_states": True,
        "receptor_preparation": "b01_materialized_holo_v1",
        "site_policy": {"S0": "p2rank_top3_boxes_26A", "S2": "p2rank_top1_plus_puresnet_26A"},
        "search": {"engine": "gnina", "exhaustiveness": 8, "num_modes": 60,
                   "seeds_per_site": 2, "size_a": 26},
        "scoring": {"post_scoring": "gnina_score_only_cnn_rescore", "changes_coordinates": False},
        "selector": {"id": "r4_cnn_v1", "version": "1.0"},
        "claim_scope": "fixed_pool_replay_only",
    },
    "research-prepared-v1": {
        "protocol_id": "research-prepared-v1",
        "purpose": ("full preparation on actual inputs with explicit budget; "
                    "every substantive change gets a new protocol_id"),
        "fixed_ligand_states": False,
        "receptor_preparation": "research_receptor_states_v1",
        "site_policy": {"sites": "input_receptor_p2rank", "top_k": 3, "box_a": 26},
        "search": {"engine": "gnina", "exhaustiveness": 8, "num_modes": 20,
                   "seeds_per_site": 3, "size_a": 26},
        "scoring": {"post_scoring": "gnina_score_only_cnn_rescore", "changes_coordinates": False},
        "selector": {"id": "r4_cnn_v1", "version": "1.0"},
        "claim_scope": "actual_input_full_workflow",
    },
    "research-prepared-v1-metal": {
        "protocol_id": "research-prepared-v1-metal",
        "purpose": ("declared support boundary for metal/dative cofactors: one fixed "
                    "ligand state, no pH/tautomer enumeration; reported separately"),
        "fixed_ligand_states": True,
        "metal_single_state": True,
        "receptor_preparation": "research_receptor_states_v1",
        "site_policy": {"sites": "input_receptor_p2rank", "top_k": 3, "box_a": 26},
        "search": {"engine": "gnina", "exhaustiveness": 8, "num_modes": 20,
                   "seeds_per_site": 3, "size_a": 26},
        "scoring": {"post_scoring": "gnina_score_only_cnn_rescore", "changes_coordinates": False},
        "selector": {"id": "r4_cnn_v1", "version": "1.0"},
        "claim_scope": "actual_input_metal_single_state",
    },
    "research-prepared-v2": {
        "protocol_id": "research-prepared-v2",
        "purpose": ("N00/S00 explicit-identity + full-candidate passing: complete "
                    "annotated pool reaches finalize, preparation-state identity is "
                    "explicitly checked (unknown does not pass); inherits all v1 search/scoring"),
        "fixed_ligand_states": False,
        "full_candidate_passing": True,
        "explicit_preparation_state_identity": True,
        "receptor_preparation": "research_receptor_states_v1",
        "site_policy": {"sites": "input_receptor_p2rank", "top_k": 3, "box_a": 26},
        "search": {"engine": "gnina", "exhaustiveness": 8, "num_modes": 20,
                   "seeds_per_site": 3, "size_a": 26},
        "scoring": {"post_scoring": "gnina_score_only_cnn_rescore", "changes_coordinates": False},
        "selector": {"id": "r4_cnn_v1", "version": "1.0"},
        "claim_scope": "actual_input_full_workflow",
    },
    "research-prepared-v3": {
        "protocol_id": "research-prepared-v3",
        "purpose": ("C00/C01 capability-matched production route: ordinary ligands keep "
                    "GNINA-Vina + r4_cnn_v1; Meeko glue/macrocycle ligands use the native "
                    "Vina 1.2+ route and vina_energy_v1.  The choice is made from the final "
                    "prepared representation before search and recorded."),
        "fixed_ligand_states": False,
        "full_candidate_passing": True,
        "explicit_preparation_state_identity": True,
        "engine_policy": "auto_glue_vina",
        "receptor_preparation": "research_receptor_states_v1",
        "site_policy": {"sites": "input_receptor_p2rank", "top_k": 3, "box_a": 26},
        "search": {"engine": "auto", "exhaustiveness": 8, "num_modes": 20,
                   "seeds_per_site": 3, "size_a": 26},
        "scoring": {"post_scoring": "engine_native; vina_energy_v1 for glue route",
                    "changes_coordinates": False},
        "selector": {"id": "auto", "version": "1.0",
                     "by_engine": {"gnina": "r4_cnn_v1", "vina_glue": "vina_energy_v1"}},
        "claim_scope": "actual_input_full_workflow_capability_matched",
    },
}


def resolve_frozen_protocol(protocol_id: Any) -> Dict[str, Any]:
    pid = str(protocol_id or "").strip()
    if not pid:
        return {}
    if pid not in FROZEN_PROTOCOLS:
        raise ValueError(f"unknown frozen protocol_id: {pid}")
    return dict(FROZEN_PROTOCOLS[pid])


def effective_protocol(config: Any) -> Dict[str, Any]:
    """Resolve the protocol for a config: frozen profile wins over mode minimums.

    With a frozen ``protocol_id`` the legacy ``apply_mode_protocol`` minimums are
    not applied at all, so they can never overwrite the audited profile.
    """
    frozen = resolve_frozen_protocol(getattr(config, "protocol_id", None))
    if not frozen:
        return {"protocol_id": None, **apply_mode_protocol(config)}
    search = frozen["search"]
    before = {f: getattr(config, f, None) for f in
              ("exhaustiveness", "num_modes", "num_conformers", "num_replicates")}
    config.docking_mode = getattr(config, "docking_mode", None) or "standard"
    config.protocol_version = frozen["protocol_id"]
    config.selector_id = frozen["selector"]["id"]
    config.exhaustiveness = search["exhaustiveness"]
    config.num_modes = search["num_modes"]
    config.num_conformers = 1
    config.num_replicates = search["seeds_per_site"]
    config.enumerate_tautomers = not frozen["fixed_ligand_states"]
    config.max_ligand_microstates = 1 if frozen["fixed_ligand_states"] else 8
    if frozen.get("metal_single_state"):
        # Metal/dative cofactors are a declared support boundary: skip
        # Dimorphite enumeration and pH microstates entirely.
        config.ph_protonate = False
        config.enumerate_tautomers = False
        config.max_ligand_microstates = 1
    return {"protocol_id": frozen["protocol_id"], "frozen": frozen,
            "mode_minimums_applied": False,
            "before": before,
            "effective": {"exhaustiveness": config.exhaustiveness,
                          "num_modes": config.num_modes,
                          "num_conformers": config.num_conformers,
                          "num_replicates": config.num_replicates,
                          "enumerate_tautomers": config.enumerate_tautomers,
                          "max_ligand_microstates": config.max_ligand_microstates,
                          "selector_id": config.selector_id}}


def apply_mode_protocol(config: Any) -> Dict[str, Any]:
    """Apply auditable minimums without reducing stricter user settings."""
    mode = normalize_mode(getattr(config, "docking_mode", "standard"))
    protocol = PROTOCOLS[mode]
    before = {
        "docking_mode": getattr(config, "docking_mode", None),
        "exhaustiveness": getattr(config, "exhaustiveness", None),
        "num_modes": getattr(config, "num_modes", None),
        "num_conformers": getattr(config, "num_conformers", None),
        "num_replicates": getattr(config, "num_replicates", None),
        "enumerate_tautomers": getattr(config, "enumerate_tautomers", None),
        "max_ligand_microstates": getattr(config, "max_ligand_microstates", None),
        "consensus_mode": getattr(config, "consensus_mode", None),
        "protonation_policy": getattr(config, "protonation_policy", None),
    }

    if mode == "research":
        import math
        if not math.isfinite(config.experimental_ph) or not 0 <= config.experimental_ph <= 14:
            raise ValueError("experimental_ph must be finite and in [0,14]")
        if not math.isfinite(config.ph_tolerance) or config.ph_tolerance < 0 or not (
            0 <= config.experimental_ph - config.ph_tolerance <= config.experimental_ph + config.ph_tolerance <= 14):
            raise ValueError("invalid experimental pH interval")
        config.force_engine = config.force_engine or "gnina"
        config.scoring_function = "vina"
        config.exhaustiveness_mode = "custom"
        config.seed = config.seed if config.seed is not None and config.seed > 0 else 42
    config.protocol_version = "research-noncovalent-1.0" if mode == "research" else f"legacy-{mode}-scientific1.3"
    config.require_physical_validation = True
    config.docking_mode = mode
    config.exhaustiveness = max(protocol.min_exhaustiveness, int(config.exhaustiveness or 0))
    config.num_modes = max(protocol.min_modes, int(config.num_modes or 0))
    config.num_conformers = max(protocol.min_conformers, int(config.num_conformers or 0))
    config.num_replicates = max(protocol.min_replicates, int(config.num_replicates or 0))
    config.enumerate_tautomers = bool(
        protocol.enumerate_microstates or getattr(config, "enumerate_tautomers", False)
    )
    # 上限属于协议计算预算，而不是“越多越可信”。所有保留状态均有独立溯源标识。
    config.max_ligand_microstates = protocol.max_microstates
    config.ph_protonate = True
    config.consensus_mode = protocol.correlated_scorer_consensus
    # A mutation-oriented interpretation requires site-aware receptor ionisation.
    # Failure of the requested method is recorded by receptor preparation and is a
    # hard evidence blocker; silently falling back must never look equivalent.
    if mode in {"precise", "crossval", "research"} and hasattr(config, "protonation_policy"):
        config.protonation_policy = "site_sensitive"

    after = {
        "docking_mode": config.docking_mode,
        "exhaustiveness": config.exhaustiveness,
        "num_modes": config.num_modes,
        "num_conformers": config.num_conformers,
        "num_replicates": config.num_replicates,
        "enumerate_tautomers": config.enumerate_tautomers,
        "max_ligand_microstates": config.max_ligand_microstates,
        "consensus_mode": config.consensus_mode,
        "protonation_policy": getattr(config, "protonation_policy", None),
    }
    return {
        "schema_version": "1.0",
        "protocol": asdict(protocol),
        "before": before,
        "effective": after,
        "adjusted_fields": [key for key in after if before.get(key) != after.get(key)],
        "scorer_independence_note": (
            "Vina/Vinardo are correlated scoring functions in the Vina/GNINA family; "
            "only crossval adds a distinct DiffDock sampling method."
        ),
    }


def assess_evidence_readiness(
    *,
    mode: str,
    poses: List[Any],
    receptor_manifest: Dict[str, Any] | None = None,
    cross_validation: Dict[str, Any] | None = None,
    md_validation: Dict[str, Any] | None = None,
    constraints: List[str] | None = None,
) -> Dict[str, Any]:
    """Conservative, rule-based evidence tier; never an empirical probability.

    Preparation records and explicit pose failures participate in eligibility.
    Agreement and short MD describe internal consistency; they do not validate
    the receptor structure independently.
    """
    mode = normalize_mode(mode)
    blockers: List[str] = []
    supports: List[str] = []
    informational: List[str] = []
    manifest = receptor_manifest or {}

    if not poses:
        blockers.append("no_valid_pose")
    if not manifest.get("status"):
        blockers.append("receptor_preparation_manifest_missing")
    elif manifest.get("status") != "ready":
        blockers.append("receptor_preparation_integrity_failed")
    if manifest.get("missing_preserved_heterogens_in_pdbqt"):
        blockers.append("preserved_heterogen_missing_from_docking_model")
    if manifest.get("pdbqt_conversion_method") == "openbabel_fallback":
        blockers.append("receptor_pdbqt_openbabel_fallback_requires_professional_repreparation")
    if mode in {"precise", "crossval", "research"} and manifest.get(
        "pdbfixer_missing_residue_segments_not_built"
    ):
        blockers.append("receptor_contains_unmodelled_missing_residue_segments")
    state_selection = manifest.get("receptor_state_selection") or {}
    automatic_site_altlocs_without_sensitivity = [
        decision for decision in state_selection.get("altloc_decisions", [])
        if str(decision.get("selection_basis") or "").startswith("automatic_")
        and decision.get("within_binding_site") is True
        and decision.get("sensitivity_evaluated") is not True
    ]
    if mode in {"precise", "crossval", "research"} and automatic_site_altlocs_without_sensitivity:
        blockers.append("binding_site_altloc_ensemble_sensitivity_not_evaluated")
    structure_quality = manifest.get("prepared_input_structure_quality") or manifest.get("input_structure_quality") or {}
    if mode in {"precise", "crossval", "research"} and not structure_quality:
        blockers.append("receptor_structure_provenance_not_documented")
    if mode in {"precise", "crossval", "research"} and structure_quality:
        method = str(structure_quality.get("method") or "unknown").upper()
        resolution = structure_quality.get("resolution_angstrom")
        if method == "UNKNOWN":
            blockers.append("receptor_structure_provenance_not_documented")
        if structure_quality.get("predicted_structure"):
            informational.append("predicted_receptor_structure_used")
            blockers.append("predicted_receptor_requires_independent_structural_validation")
        if int(structure_quality.get("model_count") or 0) > 1:
            blockers.append("multi_model_receptor_state_not_explicitly_selected")
        if resolution is not None and float(resolution) > 3.0:
            blockers.append("receptor_global_resolution_above_3_angstrom_requires_review")
        if any(token in method for token in ("X-RAY", "ELECTRON", "CRYO")) and resolution is None:
            blockers.append("experimental_receptor_resolution_not_documented")
        if int(structure_quality.get("binding_site_altloc_atom_count") or 0) > 0:
            blockers.append("binding_site_alternate_locations_not_resolved")
        if int(structure_quality.get("binding_site_partial_occupancy_atom_count") or 0) > 0:
            blockers.append("binding_site_partial_occupancy_not_resolved")
    removed_nonwater = {
        name: count
        for name, count in (manifest.get("removed_heterogen_atom_counts") or {}).items()
        if name not in {"HOH", "WAT", "SOL", "TIP3", "TP3"} and count
    }
    if removed_nonwater and manifest.get("heterogen_policy") == "auto_safe":
        blockers.append("removed_heterogens_require_user_confirmation")
    metal_protection_skip = bool(manifest.get("protonation_metal_protection_skip"))
    if (
        manifest.get("site_specific_protonation_requested")
        and not manifest.get("site_specific_protonation_applied")
        and not metal_protection_skip
    ):
        blockers.append("requested_site_specific_protonation_not_applied")
    if (
        manifest.get("site_specific_protonation_requested")
        and manifest.get("site_specific_protonation_transferred_to_pdbqt") is not True
        and not metal_protection_skip
    ):
        blockers.append("site_specific_protonation_not_preserved_in_docking_model")
    if constraints:
        blockers.append("user_constraints_bias_pose_selection")

    water_names = {"HOH", "WAT", "SOL", "TIP3", "TP3"}
    metal_and_ion_names = {
        "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
        "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG",
        "AL", "GA", "CL", "BR", "IOD", "I",
    }
    kept_organic = {
        name: count
        for name, count in (manifest.get("kept_heterogen_atom_counts") or {}).items()
        if name not in water_names | metal_and_ion_names and count
    }
    if kept_organic and manifest.get("heterogen_policy") == "preserve_all":
        blockers.append("preserve_all_kept_organic_heterogens_without_role_selection")

    top = poses[0] if poses else None
    if top is not None:
        from app.modules.analysis.pose_selection import pose_validity_blockers
        blockers.extend(pose_validity_blockers(top))
        from app.modules.analysis.physical_validation import validation_blockers
        blockers.extend(b for b in validation_blockers(top) if b not in blockers)
    summary = getattr(top, "interaction_summary", None) or {}
    convergence = float(summary.get("sampling_convergence") or 0.0)
    num_reps = int(summary["completed_replicate_count"]) if "completed_replicate_count" in summary else int(
        summary.get("replicate_count") or (summary.get("replicate_stats") or {}).get("n") or 0
    )
    if mode in {"precise", "crossval", "research"}:
        if summary.get("sampling_budget_exhausted"):
            blockers.append("sampling_budget_exhausted_before_protocol_completed")
        if num_reps < 3:
            blockers.append("fewer_than_three_completed_replicates")
        if convergence < (2.0 / 3.0):
            blockers.append("dominant_pose_not_reproduced_in_two_thirds_of_replicates")
        else:
            supports.append("replicate_pose_cluster_convergence")
        if bool(summary.get("ligand_state_space_truncated")):
            blockers.append("ligand_microstate_space_truncated")
        state_review = summary.get("ligand_state_manual_review_reasons") or []
        if state_review:
            blockers.append("ligand_microstate_requires_manual_review")
        protomer_coverage = float(summary.get("cluster_protomer_coverage") or 0.0)
        microstate_coverage = float(summary.get("cluster_microstate_coverage") or 0.0)
        if protomer_coverage < (2.0 / 3.0):
            blockers.append("dominant_pose_not_reproduced_across_candidate_protomers")
        else:
            supports.append("candidate_protomer_pose_consistency")
        if microstate_coverage < (2.0 / 3.0):
            blockers.append("dominant_pose_not_reproduced_across_retained_microstates")
        else:
            supports.append("retained_microstate_pose_consistency")

    # Any requested dynamics participates in the final decision, in every mode.
    md_required = mode == "crossval" or md_validation is not None
    if md_required or summary.get("md_stability"):
        from app.modules.analysis.md_evidence import md_evidence_blockers
        md_blockers = md_evidence_blockers(top,required=md_required)
        blockers.extend(md_blockers)
        if md_required and not (md_validation or {}).get("available"):
            blockers.append("short_md_instability_screen_not_passed")
        if not md_blockers and (not md_required or (md_validation or {}).get("available")):
            supports.append("short_md_instability_screen_passed")

    if mode == "crossval":
        cv = cross_validation or {}
        cv_overall = cv.get("overall_consensus")
        if not cv.get("success") or cv_overall in {None, "not_validated"}:
            blockers.append("independent_diffdock_consensus_not_established")
        elif cv_overall == "inconclusive_low_confidence":
            # DiffDock 构象全部低于置信度门槛：独立方法对此受体/配体组合
            # 不可用。交叉验证既不能支持也不能否决 Vina 构象。
            blockers.append("diffdock_low_confidence_inconclusive")
        elif cv_overall not in {"high", "medium"}:
            blockers.append("independent_diffdock_consensus_not_established")
        else:
            supports.append("distinct_sampler_consensus")
        if not cv.get("ligand_microstate_matched"):
            blockers.append("cross_validation_ligand_microstate_not_matched")
        if cv.get("selected_pose_coordinates_reused") is not False:
            blockers.append("independent_sampler_coordinate_independence_not_established")

        # Overall consensus may belong to another pose.  Mutation gating follows
        # the finally selected Top-1 object only.
        top_cv_level = summary.get("crossval_consensus_level")
        top_cv_rmsd = summary.get("crossval_receptor_frame_rmsd_angstrom")
        if top_cv_level not in {"high", "medium"} or top_cv_rmsd is None:
            blockers.append("selected_pose_not_supported_by_diffdock")
        else:
            supports.append("selected_pose_distinct_sampler_consensus")

        if int(manifest.get("removed_binding_site_water_atom_count") or 0) > 0:
            blockers.append("binding_site_waters_removed_without_sensitivity_analysis")

        # A pose can be geometrically stable yet provide no reproducible residue
        # hypothesis.  Only direct, chain-resolved contacts reproduced across the
        # cluster, replicate, protomer and retained-state axes qualify.
        direct_types = {
            "hydrogen_bond", "hydrophobic", "pi_stacking", "pi_cation",
            "salt_bridge", "halogen_bond",
        }
        reproducible_contacts = []
        for contact in summary.get("cluster_interaction_consensus") or []:
            residue_id = str(contact.get("residue_id") or "")
            contact_types = set((contact.get("interaction_types") or {}).keys())
            if ":" not in residue_id or not contact_types.intersection(direct_types):
                continue
            occupancy_key = "run_occupancy" if "run_occupancy" in contact else "pose_occupancy"
            if all(float(contact.get(key) or 0.0) >= (2.0 / 3.0) for key in (
                occupancy_key, "replicate_coverage",
                "protomer_coverage", "microstate_coverage",
            )):
                reproducible_contacts.append(residue_id)
        if not reproducible_contacts:
            blockers.append("no_reproducible_chain_resolved_direct_contact")
        else:
            supports.append("reproducible_chain_resolved_direct_contacts")

    if mode == "standard":
        tier = "exploratory"
    elif mode in {"precise", "research"}:
        tier = "robust_hypothesis" if not blockers else "insufficient"
    else:
        tier = "mutation_candidate" if not blockers else "insufficient"

    interpretation = (
        "可用于优先选择定点突变候选；仍必须进行蛋白折叠、直接结合和功能对照实验"
        if tier == "mutation_candidate"
        else "当前结果仅作为构象/互作假说，不应单独决定定点突变"
    )
    if "predicted_receptor_structure_used" in informational:
        interpretation += (
            "；受体为预测结构，其侧链和口袋构象需结合独立结构证据评估"
        )

    return {
        "schema_version": "1.3",
        "mode": mode,
        "evidence_tier": tier,
        "mutation_candidate_ready": tier == "mutation_candidate",
        "experimentally_validated": False,
        "is_calibrated_probability": False,
        "supports": supports,
        "blockers": blockers,
        "informational": informational,
        "interpretation": interpretation,
    }


# --- R54/C00: business preset + shared API/CLI site resolution ------------
#
# One resolution path for every entry point (web/worker/API/CLI):
# profile: explicit frozen protocol > business preset (research mode)
# > legacy mode minimums
# site:    box_source='p2rank' resolves from the ACTUAL input receptor;
# Form center/size fields are declared placeholders and never
# drive a p2rank-sourced box.  Cache keys bind the input receptor
# hash + the site policy so a stale box can never be reused.

import hashlib as _hashlib
import json as _json
from pathlib import Path as _Path

BUSINESS_PRESET: Dict[str, Any] = {
    # E02: default entry migrated to research-prepared-v3 after separate
    # acceptance of the v3 search route (macrocycle panel + 20-case + 40-case
    # validation rounds) and of the conservative delivery default (v1
    # semantics; v2 arbitration stays a disabled conditional hypothesis).
    "preset_id": "research-standard-v2",
    "protocol_id": "research-prepared-v3",
    "selector_id": "auto",
    "purpose": ("ordinary research entry binds to the accepted workflow; "
                "users never type internal protocol/selector ids; 'auto' "
                "resolves the selector from the final prepared representation "
                "(r4_cnn_v1 for ordinary ligands, vina_energy_v1 for the "
                "glue route)"),
}

SITE_POLICY: Dict[str, Any] = {
    "predictor": "p2rank",
    "top_k": 3,
    "box_a": 26.0,
    "match_tolerance_a": 1.0e-2,
}


def resolve_profile(config: Any) -> Dict[str, Any]:
    """Resolve protocol+selector with one clear priority and record it.

    1. explicit ``protocol_id``  -> frozen profile (explicit selector must
       agree with the profile's selector; contradiction is rejected)
    2. docking_mode == 'research' with no explicit protocol
       -> BUSINESS_PRESET binds research-prepared-v3 + selector auto (E02)
    3. any other legacy mode -> legacy mode minimums (unchanged history)

    Explicit old-protocol requests keep their frozen behavior; a missing
    profile can never silently switch the selector.
    """
    explicit_pid = getattr(config, "protocol_id", None) or None
    explicit_sel = getattr(config, "selector_id", None) or None
    mode = getattr(config, "docking_mode", None) or "standard"

    def _reject_bad_selector(bound_sel: str, source: str):
        if bound_sel == "auto":
            if explicit_sel and explicit_sel not in (None, "auto", "r4_cnn_v1", "vina_energy_v1"):
                raise ValueError(
                    f"selector_id {explicit_sel!r} is not compatible with auto capability routing")
            return
        if explicit_sel and explicit_sel != bound_sel:
            raise ValueError(
                f"selector_id contradiction: request {explicit_sel!r} vs "
                f"{source} {bound_sel!r}; refusing silent selector change")

    def _profile_engine_pins(frozen: Dict[str, Any]):
        # the frozen profile pins the engine and base scoring function; a
        # request cannot drift to another engine/scorer silently
        if (frozen.get("search") or {}).get("engine") == "gnina":
            config.force_engine = "gnina"
            config.scoring_function = "vina"
        config.require_physical_validation = True
        if not frozen.get("fixed_ligand_states"):
            config.ph_protonate = True
        if not getattr(config, "seed", None):
            config.seed = 42

    if explicit_pid:
        frozen = resolve_frozen_protocol(explicit_pid)
        _reject_bad_selector(frozen["selector"]["id"], f"frozen protocol {explicit_pid!r}")
        _profile_engine_pins(frozen)
        report = effective_protocol(config)
        report["resolution_source"] = "explicit_frozen"
        report["preset_id"] = None
        report["profile_bound"] = {"protocol_id": frozen["protocol_id"],
                                   "selector_id": frozen["selector"]["id"]}
        return report

    if str(mode).lower() == "research":
        _reject_bad_selector(BUSINESS_PRESET["selector_id"], "business preset")
        config.protocol_id = BUSINESS_PRESET["protocol_id"]
        config.selector_id = BUSINESS_PRESET["selector_id"]
        _profile_engine_pins(resolve_frozen_protocol(BUSINESS_PRESET["protocol_id"]))
        report = effective_protocol(config)
        report["resolution_source"] = "business_preset"
        report["preset_id"] = BUSINESS_PRESET["preset_id"]
        report["profile_bound"] = {"protocol_id": BUSINESS_PRESET["protocol_id"],
                                   "selector_id": BUSINESS_PRESET["selector_id"]}
        return report

    report = apply_mode_protocol(config)
    report["resolution_source"] = "legacy_mode"
    report["preset_id"] = None
    report["profile_bound"] = {"protocol_id": None,
                               "selector_id": getattr(config, "selector_id", None)}
    return report


def _site_cache_path(receptor_path: str, cache_root: str) -> _Path:
    sha = _hashlib.sha256(_Path(receptor_path).read_bytes()).hexdigest()[:16]
    policy_key = _hashlib.sha256(
        _json.dumps(SITE_POLICY, sort_keys=True).encode()).hexdigest()[:16]
    return _Path(cache_root) / f"receptor_{sha}" / f"policy_{policy_key}" / "site.json"


def resolve_site_box(config: Any, receptor_path: str,
                     *, cache_root: str | None = None) -> Dict[str, Any]:
    """Shared blind-site resolver for API and CLI (single implementation).

    ``box_source='p2rank'`` is a DECLARATION that the box comes from the
    actual input receptor.  The ``site_policy`` attribute selects the intent
    explicitly - user intent is NEVER inferred from coordinates matching:
      * 'auto' (default): the standard automatic flow binds P2Rank Top1 on
        the actual input receptor; the request's center/size fields are
        display placeholders and cannot change the resolved box.
      * 'user_selected': an explicit pocket choice; the provided center must
        match one of the input receptor's P2Rank top-k predictions within
        1e-2 A or the request is rejected (explicit selections must be real
        pockets, never reference/stale coordinates).
      * P2Rank failure (after the one-shot PUResNet fallback) is an explicit
        ``no_site_declared`` outcome - never a silent whole-protein box or
        reference coordinates.
    ``box_source='manual'``/unset keeps the explicit user box untouched.
    """
    box_source = (getattr(config, "box_source", None) or "manual").strip().lower()
    site_policy = str(getattr(config, "site_policy", "") or "auto").strip().lower()
    provided = [float(getattr(config, f"center_{a}", 0.0) or 0.0) for a in "xyz"]
    provided_size = [float(getattr(config, f"size_{a}", 20.0) or 20.0) for a in "xyz"]
    record: Dict[str, Any] = {
        "schema": "c00-site-resolution-v1",
        "requested_box_source": box_source,
        "site_policy": site_policy,
        "input_receptor": str(receptor_path),
        "input_sha256": _hashlib.sha256(_Path(receptor_path).read_bytes()).hexdigest(),
        "site_policy": dict(SITE_POLICY),
        "provided_center": provided,
        "provided_size": provided_size,
    }
    if box_source != "p2rank":
        record.update({"source": "manual", "ok": True,
                       "box": {"center": provided, "size": provided_size},
                       "placeholder_ignored": False,
                       "note": "explicit user box kept as-is"})
        return record

    # T3: the site cache must live in a TASK-WRITABLE location.  The old default
    # (<src>/docking_engine/site_cache) sits inside the read-only frozen version
    # tree on release builds, so every automatic-site run died with
    # p2rank_exception: Errno 13 before any prediction (r46 confirm queue).
    # Order: explicit caller argument -> AGRODOCK_SITE_CACHE_DIR -> system temp.
    if cache_root is None:
        import os as _os
        import tempfile as _tempfile
        cache_root = (_os.environ.get("AGRODOCK_SITE_CACHE_DIR")
                                    or str(Path(_tempfile.gettempdir()) / "agrodock_site_cache"))
    cache_file = _site_cache_path(str(receptor_path), cache_root)
    record["cache_key"] = str(cache_file)
    record["cache_root"] = str(cache_root)
    def _pocket_center(p):
        if isinstance(p.get("center"), (list, tuple)):
            return [float(p["center"][j]) for j in range(3)]
        if p.get("center_x") is not None:
            return [float(p["center_x"]), float(p["center_y"]), float(p["center_z"])]
        return None

    def _match_and_source(pocket_centers):
        """Policy-aware site intent; coordinates never infer user intent.

        auto          -> resolve Top1 (provided center ignored);
        user_selected -> provided center must match a real top-k prediction
                         or the request is rejected.
        """
        tol = SITE_POLICY["match_tolerance_a"]
        if site_policy != "user_selected":
            return 0, "p2rank_automatic_top1", True
        for i, c in enumerate(pocket_centers[:SITE_POLICY["top_k"]]):
            if c and all(abs(c[j] - provided[j]) <= tol for j in range(3)):
                return i, f"p2rank_user_selected_pocket_{i + 1}", False
        return -1, "user_selected_not_in_predictions", True

    if cache_file.is_file():
        try:
            cached = _json.loads(cache_file.read_text())
            if cached.get("input_sha256") == record["input_sha256"] and \
                    cached.get("site_policy") == record["site_policy"]:
                record.update(cached)
                record["ok"] = True
                record["cache_hit"] = True
                centers = [p.get("center") for p in (cached.get("pockets_considered") or [])]
                match_idx, source, ignored = _match_and_source(centers)
                if match_idx < 0:
                    record.update({"source": "user_selected_not_in_predictions", "ok": False,
                                   "error": "explicit pocket selection does not match any real "
                                            "P2Rank prediction on the input receptor",
                                   "box": None})
                    return record
                record["source"] = source
                record["site_selection"] = "user_selected" if site_policy == "user_selected" else "automatic"
                record["pocket_id"] = match_idx + 1
                record["placeholder_ignored"] = ignored
                # the box must be the MATCHED pocket's box (a provided pick of
                # pocket N is honored even when the cache holds top1); only a
                # blind/ignored request uses the cached top1 box.
                if ignored:
                    box = cached["box"]
                else:
                    c = centers[match_idx]
                    box = {"center": [round(float(x), 3) for x in c],
                           "size": [SITE_POLICY["box_a"]] * 3}
                record["box"] = box
                record["selected_pocket"] = {"rank": match_idx + 1, "score": None}
                config.center_x, config.center_y, config.center_z = box["center"]
                config.size_x, config.size_y, config.size_z = box["size"]
                config.box_source = "p2rank"
                config.pocket_predictor = "p2rank"
                return record
        except Exception:
            pass  # corrupt cache -> recompute

    from app.services.p2rank_service import P2RankService
    out_dir = cache_file.parent / "p2rank_out"
    try:
        pred = P2RankService.predict_pockets(str(receptor_path), output_dir=str(out_dir), threads=1)
    except Exception as exc:
        record.update({"source": "no_site_declared", "ok": False,
                       "error": f"p2rank_exception: {exc}"[:200],
                       "fallback": "not_reached", "placeholder_ignored": True, "box": None})
        return record
    pockets = pred.get("pockets") or []
    record["cache_hit"] = False
    record["pockets_considered"] = [
        {"rank": i + 1, "center": ([round(c, 3) for c in _pocket_center(p)]
                                   if _pocket_center(p) else None),
         "score": p.get("score")}
        for i, p in enumerate(pockets[:SITE_POLICY["top_k"]])]

    if not pockets:
        record.update({"source": "no_site_declared", "ok": False,
                       "error": pred.get("error", "p2rank empty"),
                       "fallback": pred.get("fallback"),
                       "placeholder_ignored": True,
                       "box": None})
        return record

    centers = [_pocket_center(p) for p in pockets[:SITE_POLICY["top_k"]]]
    match_idx, source, ignored = _match_and_source(centers)
    if match_idx < 0:
        record.update({"source": "user_selected_not_in_predictions", "ok": False,
                       "error": "explicit pocket selection does not match any real "
                                "P2Rank prediction on the input receptor",
                       "box": None})
        return record
    pick = pockets[match_idx]

    center = [round(c, 3) for c in _pocket_center(pick)]
    size = [SITE_POLICY["box_a"]] * 3
    record.update({"source": source, "ok": True,
                   "site_selection": "user_selected" if site_policy == "user_selected" else "automatic",
                   "pocket_id": match_idx + 1,
                   "box": {"center": center, "size": size},
                   "selected_pocket": {"rank": match_idx + 1,
                                       "score": pick.get("score")},
                   "placeholder_ignored": ignored,
                   "fallback": pred.get("fallback")})
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(_json.dumps(
        {k: record[k] for k in ("input_sha256", "site_policy", "box", "source",
                                "selected_pocket", "pockets_considered", "fallback")},
        ensure_ascii=False, indent=1))
    config.center_x, config.center_y, config.center_z = center
    config.size_x, config.size_y, config.size_z = size
    config.box_source = "p2rank"
    config.pocket_predictor = "p2rank"
    return record


def verify_entry_consistency(*, profile: Dict[str, Any], site: Dict[str, Any],
                             engine_box: Any = None,
                             expect_selector: str = "r4_cnn_v1") -> Dict[str, Any]:
    """Acceptance gate used by C00 tests and the release check.

    Fails when: a bound profile's selector != expect_selector; a p2rank-sourced
    site record's box differs from the engine's actual box (the
    'whole-protein box while recording P2Rank' case); a placeholder-driven box
    is used despite ``placeholder_ignored``.
    """
    problems: List[str] = []
    bound = profile.get("profile_bound") or {}
    if bound.get("selector_id") not in (None, expect_selector):
        problems.append(f"selector_not_bound: {bound.get('selector_id')!r}")
    if profile.get("resolution_source") == "business_preset":
        if bound.get("protocol_id") != BUSINESS_PRESET["protocol_id"]:
            problems.append("preset_protocol_mismatch")
        if bound.get("selector_id") != BUSINESS_PRESET["selector_id"]:
            problems.append("preset_selector_mismatch")
    if site.get("source", "").startswith("p2rank"):
        if not site.get("ok"):
            problems.append("p2rank_source_without_resolved_box")
        else:
            src = site.get("source", "")
            if src.startswith(("p2rank_provided_pocket_", "p2rank_user_selected_pocket_")):
                n = int(src.rsplit("_", 1)[1])
                considered = site.get("pockets_considered") or []
                want = considered[n - 1]["center"] if n - 1 < len(considered) else None
                got = site["box"]["center"]
                if want and any(abs(got[j] - want[j]) > 1e-2 for j in range(3)):
                    problems.append(
                        f"source_box_inconsistency: source={src} but box {got} != pocket {n} {want}")
            if engine_box is not None:
                want = site["box"]
                got_center = [float(engine_box[0]), float(engine_box[1]), float(engine_box[2])]
                got_size = [float(engine_box[3]), float(engine_box[4]), float(engine_box[5])]
                if any(abs(got_center[j] - want["center"][j]) > 1e-2 for j in range(3)) or \
                        any(abs(got_size[j] - want["size"][j]) > 1e-2 for j in range(3)):
                    problems.append(
                        f"engine_box_mismatch: engine {got_center}x{got_size} vs "
                        f"resolved {want['center']}x{want['size']}")
                if site.get("placeholder_ignored") and \
                        all(abs(got_center[j] - site.get("provided_center", [1e9] * 3)[j]) <= 1e-2 for j in range(3)):
                    problems.append("box_followed_placeholder_despite_resolution")
    return {"pass": not problems, "problems": problems}


def resolve_user_site_clue(receptor_path: str, residues, *, source_note: str = "",
                           source_category: str = "experimental", box_a: float = 26.0,
                           explicit_size=None) -> dict:
    """optional site-clue entry (research value from existing site
    information).  Accepts a chain/resid/icode residue set on the CURRENT
    receptor and derives the bounding-box center of the selected heavy atoms
    with the standard box; every specified atom must be covered, else an
    explicit size is required (a recorded bounded extension is the only
    alternative).  Invalid residues, wrong chains, NaN or non-positive sizes
    are explicit rejections.  The clue only documents site evidence - it never
    asserts binding - and recorded source categories are
    experimental / user_declared / predicted."""
    import math as _math
    rec = {"schema": "user-site-clue-v1", "receptor": str(receptor_path),
           "source_category": source_category, "source_note": source_note,
           "requested_residues": list(residues or []), "box_a": box_a}
    if source_category not in ("experimental", "user_declared", "predicted"):
        raise ValueError("site_clue_bad_source_category:" + str(source_category))
    if source_category == "experimental" and not (source_note or "").strip():
        raise ValueError("site_clue_experimental_source_requires_note")
    if explicit_size is not None:
        try:
            sz = [float(v) for v in explicit_size]
        except Exception:
            raise ValueError("site_clue_bad_explicit_size")
        if len(sz) != 3 or any((not _math.isfinite(v)) or v <= 0 for v in sz):
            raise ValueError("site_clue_bad_explicit_size")
    else:
        if (not _math.isfinite(float(box_a))) or float(box_a) <= 0:
            raise ValueError("site_clue_bad_box")
        sz = [float(box_a)] * 3
    want = {}
    for r in residues or []:
        if isinstance(r, str):
            parts = r.split(":")
            chain, resid = parts[0], parts[1]
            icode = parts[2] if len(parts) > 2 else ""
        else:
            chain, resid, icode = str(r.get("chain", "")), str(r.get("resid", "")), str(r.get("icode", "") or "")
        key = (chain.strip(), str(resid).strip(), icode.strip())
        if not chain.strip() or not str(resid).strip():
            raise ValueError("site_clue_bad_residue_entry:" + str(r))
        if key in want:
            raise ValueError("site_clue_duplicate_residue_id:" + f"{key[0]}:{key[1]}:{key[2]}")
        want[key] = []
    atoms = []
    for ln in _Path(receptor_path).read_text(errors="ignore").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        key = (ln[21:22].strip(), ln[22:26].strip(), ln[26:27].strip())
        if key not in want:
            continue
        elem = ln[76:78].strip().upper() or ln[12:16].strip()[:1].upper()
        if elem in ("H", "D"):
            continue
        xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        atoms.append((key, ln[12:16].strip(), xyz))
        want[key].append(ln[12:16].strip())
    missing = sorted(f"{k[0]}:{k[1]}:{k[2]}" for k, v in want.items() if not v)
    if not want:
        raise ValueError("site_clue_empty_residue_set")
    if missing:
        raise ValueError("site_clue_residues_not_found:" + ",".join(missing))
    if not atoms:
        raise ValueError("site_clue_no_heavy_atoms")
    import numpy as _np
    arr = _np.array([a[2] for a in atoms])
    # the center is the bounding-box center (AABB (min+max)/2),
    # matching the stated semantics; the earlier mean-of-atoms was wrong.
    center = [round(float(v), 4) for v in (arr.min(axis=0) + arr.max(axis=0)) / 2.0]
    rec['center_semantics'] = 'AABB bounding-box center of selected heavy atoms ((min+max)/2)'
    half = _np.array(sz) / 2.0
    covered = bool((( _np.abs(arr - _np.array(center)) <= half).all(axis=1)).all())
    rec.update({
        "selected_residues": {f"{k[0]}:{k[1]}:{k[2]}": v for k, v in want.items()},
        "n_selected_heavy_atoms": len(atoms),
        "atom_ids": [f"{k[0]}:{k[1]}:{k[2]}:{n}" for k, n, _ in atoms],
        "box": {"center": center, "size": sz},
        "all_specified_atoms_covered": covered,
    })
    if not covered:
        if explicit_size is None:
            # bounded adaptive extension is NOT applied silently: the caller
            # must supply an explicit size; record the minimum requirement.
            need = [round(float(2 * _np.abs(arr - _np.array(center)).max(axis=0)[i]) + 0.5, 2)
                    for i in range(3)]
            rec["required_explicit_size"] = need
            raise ValueError("site_clue_atoms_not_covered_by_standard_box:provide_explicit_size")
        rec["extension"] = "explicit_user_size"
    rec["ok"] = True
    rec["interpretation_guard"] = ("the clue documents site evidence only; it does not assert binding and "
                                   "never merges into blind-site win rates")
    return rec
