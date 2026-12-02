# -*- coding: utf-8 -*-
"""AgroDock-Fast 纯 CPU 友好独立对接与输出导出封装。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from agrodock.runtime import ensure_runtime_paths


def run_fast_docking(
    receptor_pdb: str | Path,
    ligand_input: str | Path,
    out_dir: str | Path,
    *,
    center: Optional[Tuple[float, float, float]] = None,
    box_size: Tuple[float, float, float] = (26.0, 26.0, 26.0),
    force_cpu: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """执行独立 AgroDock-Fast 多盒深度检索与农林物理门控审计。"""
    ensure_runtime_paths()
    from app.services.agrodock_fast_pipeline import run_agrodock_fast_docking
    from app.services.docking_service import DockingConfig
    from app.services.native_baseline import smiles_to_start_sdf

    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    rec_p = Path(receptor_pdb).resolve()
    if not rec_p.is_file():
        raise FileNotFoundError(f"Receptor PDB not found: {rec_p}")

    lig_str = str(ligand_input)
    lig_file = Path(lig_str)
    if lig_file.is_file():
        start_sdf = lig_file.resolve()
        input_kind = "sdf"
        hint = None
    else:
        start_sdf = smiles_to_start_sdf(lig_str, out_p / "smiles_start.sdf")
        input_kind = "smiles"
        hint = lig_str

    cfg = DockingConfig(
        center_x=float(center[0]) if center else 0.0,
        center_y=float(center[1]) if center else 0.0,
        center_z=float(center[2]) if center else 0.0,
        size_x=float(box_size[0]),
        size_y=float(box_size[1]),
        size_z=float(box_size[2]),
        seed=int(seed),
        num_modes=20,
        docking_mode="research",
        binding_evidence="manual" if center else "unknown",
    )

    t0 = time.time()
    fast_out = run_agrodock_fast_docking(
        receptor_path=rec_p,
        start_sdf_path=start_sdf,
        work_dir=out_p,
        config=cfg,
        input_kind=input_kind,
        declared_smiles_hint=hint,
        force_cpu=force_cpu,
        native_seed=int(seed),
    )
    wall_s = round(time.time() - t0, 2)
    best_res = fast_out["best_result"]
    best_run = fast_out["best_run"]
    best_pri = best_run["primary"]
    top_sdf = str(getattr(best_pri, "sdf_content", "") or "")
    top_out_sdf = out_p / "agrodock_fast_top1.sdf"
    if top_sdf:
        top_out_sdf.write_text(top_sdf.rstrip("\r\n") + "\n$$$$\n", encoding="utf-8")

    agro_gate = fast_out.get("agro_gate") or {}
    raw_flags = dict(agro_gate.get("microenv_flags") or {})
    metal_ctx = agro_gate.get("metal_coordination") or {}
    mem_ctx = agro_gate.get("membrane_context") or {}
    cov_ctx = agro_gate.get("covalent_nac") or {}
    cyp_ctx = agro_gate.get("cyp_metabolism_som") or agro_gate.get("cyp_metabolism") or {}
    lig_prof = agro_gate.get("ligand_profile") or {}
    derived_flags = {
        "metal_heme": bool(
            raw_flags.get("metal_heme")
            or metal_ctx.get("metal_present")
            or metal_ctx.get("metal_coordinated")
            or metal_ctx.get("bidentate_chelation")
            or metal_ctx.get("open_catalytic_metal_near")
        ),
        "water_bridge": bool(raw_flags.get("water_bridge")),
        "organic_cofactor": bool(raw_flags.get("organic_cofactor") or metal_ctx.get("heme_present")),
        "membrane_tm": bool(
            raw_flags.get("membrane_tm")
            or mem_ctx.get("is_membrane_like")
            or mem_ctx.get("is_membrane_pocket")
            or (mem_ctx.get("tm_helix_count") or 0) >= 2
        ),
        "covalent_nac_ready": bool(raw_flags.get("covalent_nac_ready") or cov_ctx.get("covalent_nac_ready")),
        "cyp_heme_som": bool(raw_flags.get("cyp_heme_som") or cyp_ctx.get("heme_present")),
        "is_polyanionic_or_zwitterion": bool(
            raw_flags.get("is_polyanionic_or_zwitterion")
            or lig_prof.get("is_polyanionic")
            or lig_prof.get("is_zwitterion")
        ),
    }
    hard_blockers = list(
        agro_gate.get("hard_blockers")
        or ((agro_gate.get("gate") or {}).get("hard_blockers"))
        or []
    )

    summary = {
        "brand": "AgroDock",
        "tier": "fast",
        "tier_name": "AgroDock-Fast",
        "wall_s": wall_s,
        "use_cpu_two_stage": bool(fast_out["use_cpu_two_stage"]),
        "n_boxes_searched": int(fast_out["n_boxes_searched"]),
        "winning_box_center": fast_out["winning_box_center"],
        "winning_box_size": fast_out["winning_box_size"],
        "rule_d_promoted": bool(fast_out["rule_d_promoted"]),
        "pb_local_repaired": bool(fast_out["pb_local_repaired"]),
        "top_affinity_kcal": getattr(best_pri, "affinity", None),
        "top_cnn_score": float(best_run.get("cnn_score") or 0.0),
        "delivery_status": (best_res.research_decision or {}).get("delivery_status"),
        "trust_tier": agro_gate.get("trust_tier"),
        "calibrated_confidence": agro_gate.get("calibrated_confidence"),
        "agro_ciq": (agro_gate.get("agro_ciq") or {}).get("agro_ciq_score"),
        "hard_blockers": hard_blockers,
        "microenv_flags": derived_flags,
        "top1_sdf_path": str(top_out_sdf) if top_sdf else None,
    }
    (out_p / "agrodock_fast_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
