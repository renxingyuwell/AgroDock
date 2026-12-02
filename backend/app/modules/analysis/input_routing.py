"""Predictive input routing: decide the workflow BEFORE any engine runs.

The product used to always run the classical core and then optionally append a
joint prediction, with the route decided by the user's flags.  This module turns the
task's own inputs (receptor, ligand, declared site, components, research question)
into three sealed objects written before the first docking or model call:

    system_profile   what the inputs actually are (unknown stays unknown)
    method_plan      which recipes are applicable and which one is primary
    routing_decision the rule that chose it, with the features it used

Nothing here reads a reference ligand, an RMSD or a historical outcome, and no rule
is keyed on a case id.  The executor consumes the decision; a recipe that is not
selected is not started.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

RULE_VERSION = "input-routing-v1"
SCHEMA_VERSION = "1.0"

#: recipes that exist as wired capabilities today
RECIPES = {
    "classical_core": "current validated core: receptor/ligand preparation, classical docking, r4 selection",
    "structural_template": "joint prediction conditioned on a legal protein-only template of the same receptor",
    "structural_single_sequence": "joint prediction without a template (applicable, not the general default)",
    "prepare_then_decide": "stop and report a typed boundary before any engine call",
}


def _sha(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def build_system_profile(*, receptor_pdb: str, ligand_smiles: Optional[str],
                         box: Optional[dict], box_source: Optional[str],
                         research_question: str, ligand_molblock: Optional[str] = None,
                         config: Any = None,
                         heterogeneity: Optional[dict] = None) -> Dict[str, Any]:
    """Characterise the instance using the existing profiling module, then add the
    axes this router actually consumes."""
    from app.modules.preparation.system_profiling import profile_system
    from app.services.boltz_docking import classify_omitted_components, omitted_prediction_components
    from app.services.docking_service import DockingConfig

    base = profile_system(receptor_pdb, ligand_smiles=ligand_smiles,
                          ligand_molblock=ligand_molblock, box=box, box_source=box_source)
    profile: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "rule_version": RULE_VERSION,
        "input_hashes": {"receptor_pdb": _sha(receptor_pdb)},
        "research_question": research_question,
        "profiling": base,
        "unknowns": [],
    }
    # component inventory: essential / removable / unknown, by the product policy
    try:
        omitted = omitted_prediction_components(Path(receptor_pdb))
        # the SAME policy the executor will use; a fresh default config here would make
        # the plan and the run disagree about which components are essential
        policy_config = config if config is not None else DockingConfig()
        essential, removable = classify_omitted_components(omitted, policy_config)
        profile["components"] = {
            "essential": [{"name": r["residue_name"], "chain": r["chain"], "number": r["number"],
                           "role": "metal_or_ion_or_explicitly_kept"} for r in essential],
            "policy_removable": [{"name": r["residue_name"], "chain": r["chain"], "number": r["number"]}
                                 for r in removable],
            "policy": "auto_safe (metals/inorganic ions and explicitly kept entities are essential)",
        }
    except Exception as exc:  # noqa: BLE001
        profile["components"] = {"unknown": f"{type(exc).__name__}: {exc}"[:160]}
        profile["unknowns"].append("components")
    # declared site provenance
    profile["site"] = {
        "declared": bool(box),
        "source": box_source,
        "known_site_evaluation": str(box_source or "").lower() not in ("", "blind_receptor_bbox"),
        "box": box,
    }
    if not box:
        profile["unknowns"].append("declared_site")
    # modification / assembly axes come from the same receptor file.  The set is the
    # adapter's lossless table: a residue reported as "present" here must be one the
    # structural recipe can actually represent, or the profile would promise a
    # chemistry the executor then refuses.
    from app.services.boltz_docking import POLYMER_MODIFICATION_PARENTS
    text = Path(receptor_pdb).read_text(errors="ignore")
    modified = sorted({line[17:20].strip() for line in text.splitlines()
                       if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip().upper()
                       in POLYMER_MODIFICATION_PARENTS})
    profile["modifications"] = {"present": bool(modified), "residues": modified,
                               "policy": "preserve_modified_residue_chemistry"}
    chains = sorted({line[21] for line in text.splitlines() if line.startswith("ATOM") and line[21].strip()})
    profile["assembly"] = {"protein_chains": chains, "n_chains": len(chains)}
    # ligand axes: state declared by the caller, flexibility from the profile
    profile["ligand_state"] = {
        "smiles_declared": bool(ligand_smiles),
        "microstates_declared": 1 if ligand_smiles else 0,
        "note": "the executor takes states from the pre-engine ligand registry, not from sampling_runs",
    }
    return profile


def _ccd_available(name: str, cache_dir: Optional[str] = None) -> bool:
    """Is a CCD component representable by the joint predictor on this host?"""
    from app.core.runtime_paths import resolve_boltz_cache
    base = Path(cache_dir) if cache_dir else resolve_boltz_cache()
    return (base / "mols" / f"{name.upper()}.pkl").is_file()


def plan_methods(profile: Dict[str, Any], *, ccd_cache: Optional[str] = None) -> Dict[str, Any]:
    """List the applicable recipes and the conditions each one needs."""
    classical, structural_t, structural_s = [], [], []
    classical_blockers, structural_blockers = [], []
    if not profile.get("profiling", {}).get("ligand_readable", False):
        classical_blockers.append("ligand_unreadable")
        structural_blockers.append("ligand_unreadable")
    if not profile.get("site", {}).get("declared"):
        classical_blockers.append("declared_site_required")
        structural_blockers.append("declared_site_required_for_delivery_validation")
    if profile.get("research_question") not in ("binding_mode", "pose_prediction", "receptor_adaptation"):
        classical_blockers.append("unsupported_research_question")
        structural_blockers.append("unsupported_research_question")
    if profile.get("assembly", {}).get("n_chains", 1) > 1:
        structural_s.append("multichain_is_representable_but_not_the_default")
    if not classical_blockers:
        classical.append("classical_core")
    # a structural prediction is only applicable when the system is complete enough to
    # be validated: a declared site is required for delivery, and an unresolved
    # component inventory is not "usable"
    # an essential component the predictor cannot represent makes the structural
    # recipe inapplicable, not "unknown": the complex would be a different system
    essential = [c["name"] for c in profile.get("components", {}).get("essential", [])]
    missing = [name for name in essential if not _ccd_available(name, ccd_cache)]
    profile.setdefault("components", {})["not_representable"] = missing
    if missing:
        structural_blockers.append("essential_component_not_representable:" + ",".join(sorted(set(missing))))
    # the joint adapter accepts at most 16 context entities; an essential set beyond
    # that is reported as a boundary instead of being silently truncated
    if len(essential) > 16:
        structural_blockers.append(f"essential_components_exceed_context_limit:{len(essential)}")
    if profile.get("components", {}).get("unknown"):
        structural_blockers.append("component_inventory_unknown")
    if "ligand_unreadable" not in structural_blockers and "unsupported_research_question" not in structural_blockers \
            and not missing and len(essential) <= 16 \
            and "component_inventory_unknown" not in structural_blockers \
            and "declared_site_required_for_delivery_validation" not in structural_blockers:
        structural_t.append("structural_template")
        structural_s.append("structural_single_sequence")
    return {
        "schema_version": SCHEMA_VERSION, "rule_version": RULE_VERSION,
        "recipes": RECIPES,
        "applicable": {"classical": classical, "structural": structural_t + [
            r for r in structural_s if r not in structural_t]},
        "blockers": {"classical": sorted(set(classical_blockers)),
                     "structural": sorted(set(structural_blockers))},
        "prediction_budget": {"samples": 5, "sampling_steps": 200, "seed": 20261105,
                              "template_policy": "provided_receptor_structure",
                              "frozen_in_plan": True},
        "required_preparation": {
            "essential_components": [c["name"] for c in profile.get("components", {}).get("essential", [])],
            "modifications": profile.get("modifications", {}).get("residues", []),
            "ligand_states_source": "prepared_state_registry (never sampling_runs.json)",
        },
        "fallbacks": [
            "structural selected but an essential component has no representable CCD -> classical_core",
            "structural selected but the joint runtime/model is unavailable -> classical_core",
            "classical selected and it fails validation -> typed boundary (no silent switch)",
        ],
    }


def decide_route(profile: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """Small, explainable v1 rules.

    The only feature that can make the structural recipe primary is a research
    question that explicitly allows receptor adaptation.  Everything else keeps the
    validated classical default; a structural append is not silently added.
    """
    features: Dict[str, Any] = {}
    excluded: List[Dict[str, str]] = []
    chosen: Optional[str] = None
    reason = ""

    question = profile.get("research_question")
    features["research_question"] = question
    features["site_declared"] = profile.get("site", {}).get("declared")
    features["ligand_readable"] = profile.get("profiling", {}).get("ligand_readable")
    features["n_chains"] = profile.get("assembly", {}).get("n_chains")
    features["essential_components"] = [c["name"] for c in profile.get("components", {}).get("essential", [])]
    features["modifications"] = profile.get("modifications", {}).get("residues", [])

    classical_ok = "classical_core" in plan["applicable"]["classical"]
    structural_ok = "structural_template" in plan["applicable"]["structural"]

    if question == "receptor_adaptation":
        if structural_ok:
            chosen, reason = "structural_template", "research question allows receptor adaptation"
        else:
            excluded.append({"recipe": "structural_template", "why": ",".join(plan["blockers"]["structural"])})
            if classical_ok:
                chosen, reason = "classical_core", "structural not applicable; classical fallback before execution"
            else:
                chosen, reason = "prepare_then_decide", "neither recipe applicable"
    else:
        features["note"] = ("a fixed experimental conformation is the declared question, so the validated "
                            "classical default is chosen; the structural recipe is NOT started")
        if classical_ok:
            chosen, reason = "classical_core", "declared question targets a fixed receptor conformation"
        elif structural_ok:
            chosen, reason = "structural_template", "classical not applicable; structural is the only legal recipe"
        else:
            chosen, reason = "prepare_then_decide", "no applicable recipe"
        excluded.append({"recipe": "structural_template",
                         "why": "not selected: the question fixes the receptor conformation"})

    return {
        "schema_version": SCHEMA_VERSION, "rule_version": RULE_VERSION,
        "selected_recipe": chosen, "reason": reason, "features_used": features,
        "excluded": excluded,
        "prediction_budget": plan.get("prediction_budget"),
        "core_always_runs": chosen == "classical_core",
        "append_structural": False,
        "fallback_chain": plan["fallbacks"],
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }


def persist(work_dir: Path, profile: Dict[str, Any], plan: Dict[str, Any],
            decision: Dict[str, Any], *, receptor_pdb: str, ligand: Optional[str]) -> Dict[str, Any]:
    """Write the three objects, bound to the input hashes, before any engine runs."""
    out = Path(work_dir) / "routing"
    out.mkdir(parents=True, exist_ok=True)
    binding = {
        "receptor_sha256": _sha(receptor_pdb),
        "ligand_sha256": hashlib.sha256((ligand or "").encode()).hexdigest() if ligand else None,
    }
    payloads = {"system_profile.json": profile, "method_plan.json": plan,
                "routing_decision.json": dict(decision, input_binding=binding)}
    for name, value in payloads.items():
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    return {"directory": str(out), "files": sorted(payloads), "input_binding": binding}
