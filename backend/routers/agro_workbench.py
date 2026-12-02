"""AgroDock 工作台专用路由：能力档位查询、开放示范案例、抗药性突变批量扫描与四大农林机制审计。"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.core.deployment_profile import (
    PROFILE_ORDER,
    PROFILE_SPECS,
    normalize_profile_key,
    resolve_deployment_profile,
)
from app.modules.analysis.agro_physics import (
    compute_agro_ligand_profile,
    detect_catalytic_nucleophiles,
    detect_heme_axial_focus,
    detect_membrane_pocket_context,
    evaluate_agro_trust_gate,
    evaluate_covalent_nac,
    evaluate_cyp_metabolism_som,
)
from app.modules.analysis.virtual_mutation import (
    build_mutant_receptor,
    evaluate_cross_species_selectivity,
    evaluate_in_place_perturbation,
    validate_mutation_specs,
)
from app.modules.preparation.covalent_applicability import assess_covalent_applicability
from app.modules.reports.agro_guidance_builder import (
    build_mech_audit_guidance,
    build_mutation_item_guidance,
    build_mutation_job_guidance_summary,
    compute_ligand_profile_from_sdf,
    render_mutation_scan_report_html,
    render_mutation_scan_report_markdown,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agro", tags=["AgroWorkbench"])

from app.core.runtime_paths import get_agrodock_home, get_agrodock_root

_PROJECT_ROOT = get_agrodock_root()
_DEMO_ROOT = _PROJECT_ROOT / "assets" / "demos"

_AA_1TO3: Dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

_DEMO_CASES: Dict[str, Dict[str, Any]] = {
    "herb_5ywg": {
        "case_id": "herb_5ywg",
        "category": "docking",
        "title": "拟南芥 4-羟基苯丙酮酸双加氧酶 HPPD (5YWG) + 硝磺草酮 (Mesotrione)",
        "subtitle": "纯 CPU Fast ~14 s 即达亚埃级 (0.70 Å) 精准命中的快速通用示范",
        "domain": "herbicide",
        "recommended_tier": "fast",
        "highlights": ["全三档高速精准命中", "双齿金属中心微环境", "0.70 Å 盲测标杆"],
        "files": {
            "receptor": str(_DEMO_ROOT / "docking_5ywg" / "receptor.pdb"),
            "ligand": str(_DEMO_ROOT / "docking_5ywg" / "start.sdf"),
        },
        "defaults": {
            "ligand_smiles": "CS(=O)(=O)c1ccc(C(O)=C2C(=O)CCCC2=O)c([N+](=O)[O-])c1",
        },
    },
    "herb_1ybh": {
        "case_id": "herb_1ybh",
        "category": "docking",
        "title": "拟南芥乙酰乳酸合成酶 ALS (1YBH) + 氯嘧磺隆",
        "subtitle": "双亚基超窄通道高难例 · 推荐 Standard/Pro 共折叠攻坚 (0.67–0.71 Å)",
        "domain": "herbicide",
        "recommended_tier": "standard",
        "highlights": ["双亚基超窄入口", "FAD/Mg2+ 邻近避让", "高难通道共折叠复核"],
        "files": {
            "receptor": str(_DEMO_ROOT / "docking_1ybh" / "receptor.pdb"),
            "ligand": str(_DEMO_ROOT / "docking_1ybh" / "start.sdf"),
        },
        "defaults": {
            "ligand_smiles": "CCOC(=O)c1ccccc1S(=O)(=O)NC(=O)Nc1nc(Cl)cc(OC)n1",
        },
    },
    "mut_cytb_azo": {
        "case_id": "mut_cytb_azo",
        "category": "mutation",
        "title": "线粒体细胞色素 bc1 (Cytb Qo) + 嘧菌酯抗性突变",
        "subtitle": "QoI 类杀菌剂经典靶标 G143A（强抗）与 F129L（中抗）对照扫描",
        "domain": "fungicide",
        "recommended_tier": "standard",
        "highlights": ["G143A 立体排斥抗性", "F129L π-堆积削弱", "跨膜疏水口袋"],
        "files": {
            "receptor": str(_DEMO_ROOT / "mut_cytb_azo" / "cytb_matched_wt.pdb"),
            "ligand": str(_DEMO_ROOT / "mut_cytb_azo" / "wt_fixed_pose.sdf"),
        },
        "defaults": {
            "mutations": "A:G143A,A:F129L",
        },
    },
    "mech_1_selectivity": {
        "case_id": "mech_1_selectivity",
        "category": "mechanism",
        "pillar": "selectivity",
        "title": "新烟碱吡虫啉对害虫 nAChR 同源物 (2ZJU) vs 人源 α4β2 (5KXI)",
        "subtitle": "种属选择性与非靶标安全红线量化评估",
        "domain": "insecticide",
        "recommended_tier": "standard",
        "highlights": ["种属选择性 ΔΔG", "人源安全边界", "阳离子-π互补"],
        "files": {
            "target_receptor": str(_DEMO_ROOT / "mech_1_selectivity" / "achbp_2zju.pdb"),
            "nontarget_receptor": str(_DEMO_ROOT / "mech_1_selectivity" / "nachr_5kxi.pdb"),
            "ligand": str(_DEMO_ROOT / "mech_1_selectivity" / "imidacloprid.sdf"),
        },
        "defaults": {
            "target_label": "Insect_AChBP_2ZJU",
            "nontarget_label": "Human_a4b2_nAChR_5KXI",
            "expected_outcome": "target_preferred",
            "target_center": [29.356, -27.247, -28.98],
            "nontarget_center": [67.942, -27.419, -40.783],
        },
    },
    "mech_2_microstate": {
        "case_id": "mech_2_microstate",
        "category": "mechanism",
        "pillar": "microstate",
        "title": "HPPD (5YWG) 硝磺草酮三酮烯醇阴离子 vs 中性二酮质子微态",
        "subtitle": "金属螯合除草剂活性去质子化烯醇态识别（Co2+/Fe2+ 双齿螯合）",
        "domain": "herbicide",
        "recommended_tier": "standard",
        "highlights": ["烯醇阴离子微态", "Fe2+/Co2+ 双齿螯合", "Agro-CIQ 打分"],
        "files": {
            "receptor": str(_DEMO_ROOT / "mech_2_microstate" / "hppd_5ywg.pdb"),
            "ligand": str(_DEMO_ROOT / "mech_2_microstate" / "mesotrione_enolate.sdf"),
            "control_ligand": str(_DEMO_ROOT / "mech_2_microstate" / "mesotrione_neutral.sdf"),
        },
        "defaults": {
            "active_label": "Mesotrione_Enolate_Active",
            "control_label": "Mesotrione_Neutral_Control",
            "expected_outcome": "active_microstate_preferred",
            "center": [23.66, -5.806, -29.124],
        },
    },
    "mech_3_covalent": {
        "case_id": "mech_3_covalent",
        "category": "mechanism",
        "pillar": "covalent",
        "title": "果蝇乙酰胆碱酯酶 DmAChE (6XYU) + 对氧磷有机磷共价近攻审计",
        "subtitle": "催化丝氨酸 Ser238 OH 与 P=O 亲电弹头 SN2 近攻几何验证",
        "domain": "insecticide",
        "recommended_tier": "fast",
        "highlights": ["有机磷 P=O 弹头", "Ser238 近攻角度", "共价 NAC 判定"],
        "files": {
            "receptor": str(_DEMO_ROOT / "mech_3_covalent" / "dmache_6xyu.pdb"),
            "ligand": str(_DEMO_ROOT / "mech_3_covalent" / "paraoxon.sdf"),
        },
        "defaults": {
            "expected_covalent": True,
            "nucleophile_anchor": "A:238 SER",
            "center": [33.121, 67.652, 9.895],
        },
    },
    "mech_4_cyp": {
        "case_id": "mech_4_cyp",
        "category": "mechanism",
        "pillar": "metabolism",
        "title": "细胞色素 P450 (CYP3A4 1TQN) + 溴氰菊酯代谢软点 (SOM) 审计",
        "subtitle": "区分血红素 Fe 配位抑制剂 vs 催化代谢抗性易损底物位点",
        "domain": "metabolism",
        "recommended_tier": "fast",
        "highlights": ["Heme Fe 轴向几何", "代谢软点 SOM 排序", "NTSR 风险评估"],
        "files": {
            "receptor": str(_DEMO_ROOT / "mech_4_cyp" / "cyp3a4_1tqn.pdb"),
            "ligand": str(_DEMO_ROOT / "mech_4_cyp" / "deltamethrin.sdf"),
        },
        "defaults": {
            "expected_role": "cyp_substrate_som",
            "center": [-20.16, -21.93, -10.62],
        },
    },
}

_MUT_JOBS_LOCK = threading.Lock()
_MUT_JOBS: Dict[str, Dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mutation_jobs_dir() -> Path:
    root = Path(
        os.environ.get("AGRODOCK_RESULTS_DIR")
        or os.environ.get("AGRODOCK_RESULTS_DIR")
        or (get_agrodock_home() / "workspace" / "results")
    )
    out = root / "agro_mutation_scans"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _save_mut_job(job: Dict[str, Any]) -> None:
    try:
        dst = _mutation_jobs_dir() / f"{job['job_id']}.json"
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(dst)
    except Exception:
        logger.debug("保存突变扫描任务失败: %s", job.get("job_id"), exc_info=True)


def _load_mut_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _MUT_JOBS_LOCK:
        if job_id in _MUT_JOBS:
            return dict(_MUT_JOBS[job_id])
    p = _mutation_jobs_dir() / f"{job_id}.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            with _MUT_JOBS_LOCK:
                _MUT_JOBS[job_id] = data
            return dict(data)
        except Exception:
            return None
    return None


def _detect_first_chain(receptor_path: Path) -> str:
    for ln in receptor_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 22:
            ch = ln[21:22].strip()
            if ch:
                return ch
    return "A"


def _parse_mutations_input(raw: str, receptor_path: Path) -> List[Dict[str, Any]]:
    """支持 JSON 对象数组、链定界表达式 (A:G143A) 及无链简写 (G143A,F129L)。"""
    text = (raw or "").strip()
    if not text:
        raise ValueError("请提供至少一个突变位点（例如 A:G143A 或 G143A,F129L）")

    default_chain = _detect_first_chain(receptor_path)
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            raise ValueError("mutations JSON 必须为对象或数组")
        out: List[Dict[str, Any]] = []
        for item in parsed:
            if isinstance(item, str):
                out.extend(_parse_mutations_input(item, receptor_path))
                continue
            if not isinstance(item, dict):
                raise ValueError("突变条目格式非法")
            row = dict(item)
            if not row.get("chain"):
                row["chain"] = default_chain
            for k in ("wild_type", "resname", "mutant", "target"):
                if k in row and isinstance(row[k], str) and len(row[k].strip()) == 1:
                    code = row[k].strip().upper()
                    if code in _AA_1TO3:
                        row[k] = _AA_1TO3[code]
            out.append(row)
        return out

    tokens = [tok.strip() for tok in re.split(r"[,;\s]+", text) if tok.strip()]
    specs: List[Dict[str, Any]] = []
    # 支持 A:G143A / A:GLY143ALA / G143A / GLY143ALA
    pat = re.compile(r"^(?:([A-Za-z0-9]):)?([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})$")
    for tok in tokens:
        m = pat.match(tok)
        if not m:
            raise ValueError(f"无法解析突变表达式 '{tok}'，期望格式如 A:G143A 或 G143A")
        ch, wt, pos_s, mt = m.groups()
        wt_u, mt_u = wt.upper(), mt.upper()
        if len(wt_u) == 1:
            wt_u = _AA_1TO3.get(wt_u, wt_u)
        if len(mt_u) == 1:
            mt_u = _AA_1TO3.get(mt_u, mt_u)
        specs.append({
            "chain": (ch or default_chain).strip(),
            "residue_number": int(pos_s),
            "wild_type": wt_u,
            "mutant": mt_u,
        })
    return specs


def _compact_demo_item(item: Dict[str, Any]) -> Dict[str, Any]:
    files_ok = all(Path(p).is_file() for p in (item.get("files") or {}).values())
    return {
        "case_id": item["case_id"],
        "category": item["category"],
        "pillar": item.get("pillar"),
        "title": item["title"],
        "subtitle": item["subtitle"],
        "domain": item["domain"],
        "recommended_tier": item.get("recommended_tier", "standard"),
        "highlights": list(item.get("highlights") or []),
        "defaults": dict(item.get("defaults") or {}),
        "file_keys": sorted((item.get("files") or {}).keys()),
        "available": files_ok,
    }


@router.get("/profiles")
async def get_agro_profiles(tier: Optional[str] = Query(default=None)):
    """获取 AgroDock 三档能力规格、别名映射及当前硬件自适应推荐。"""
    norm_tier = normalize_profile_key(tier) if tier else None
    if tier and norm_tier is None:
        raise HTTPException(status_code=422, detail=f"unsupported_tier:{tier}")

    resolved = resolve_deployment_profile(requested_profile=norm_tier)
    all_summaries = resolved.get("all_profiles") or {}
    profiles = []
    for key in PROFILE_ORDER:
        spec = dict(PROFILE_SPECS[key])
        summ = all_summaries.get(key) or {}
        api_defs = dict(spec.get("api_defaults") or {})
        profiles.append({
            "key": key,
            "name": spec["name"],
            "label_zh": spec["label_zh"],
            "label_en": spec.get("label_en") or spec["name"],
            "short_desc_zh": spec.get("short_desc_zh") or "",
            "short_desc_en": spec.get("short_desc_en") or "",
            "description": "；".join(spec.get("highlights_zh") or []),
            "description_en": "; ".join(spec.get("highlights_en") or []),
            "highlights_zh": list(spec.get("highlights_zh") or []),
            "highlights_en": list(spec.get("highlights_en") or []),
            "estimated_wall_s": spec["pose_est_wall_s"],
            "estimated_wall_en": spec.get("pose_est_wall_en") or spec["pose_est_wall_s"],
            "estimated_mut_wall_s": spec.get("mut_est_wall_s"),
            "estimated_mut_wall_en": spec.get("mut_est_wall_en") or spec.get("mut_est_wall_s"),
            "min_vram_gb": spec["min_vram_gb"],
            "min_ram_gb": spec["min_ram_gb"],
            "est_disk_gb": spec["est_disk_gb"],
            "eligible": bool(summ.get("eligible", True)),
            "readiness_status": summ.get("readiness_status") or ("ready" if summ.get("eligible", True) else "blocked"),
            "blockers": list(summ.get("blockers") or []),
            "blockers_en": list(summ.get("blockers_en") or []),
            "borderline_warnings": list(summ.get("borderline_warnings") or []),
            "borderline_warnings_en": list(summ.get("borderline_warnings_en") or []),
            "missing_engines": list(summ.get("missing_engines") or []),
            "install_hint": summ.get("install_hint"),
            "docking": api_defs.get("docking"),
            "cofold": api_defs.get("cofold"),
            "mutation": api_defs.get("mutation"),
            "mut_calibration_policy": api_defs.get("mut_calibration_policy"),
            "is_recommended": key == resolved["recommended_profile"],
            "is_effective": key == resolved["effective_profile"],
        })

    return {
        "brand": "AgroDock",
        "schema_version": resolved["schema_version"],
        "recommended_profile": resolved["recommended_profile"],
        "recommended_name": resolved["recommended_name"],
        "effective_profile": resolved["effective_profile"],
        "effective_name": resolved["effective_name"],
        "hardware_summary_zh": resolved.get("hardware_summary_zh") or "",
        "hardware_summary_en": resolved.get("hardware_summary_en") or "",
        "degraded": bool(resolved.get("degraded")),
        "degraded_reasons": list(resolved.get("degraded_reasons") or []),
        "degraded_reasons_en": list(resolved.get("degraded_reasons_en") or []),
        "hardware": resolved["hardware"],
        "engines": resolved["engines"],
        "profiles": profiles,
    }


@router.get("/demo-cases")
async def list_agro_demo_cases(category: Optional[str] = Query(default=None)):
    """返回 AgroDock 内置开放示范案例清单（对接 / 抗药性突变 / 四大机制支柱）。"""
    items = []
    for item in _DEMO_CASES.values():
        if category and item.get("category") != category:
            continue
        items.append(_compact_demo_item(item))
    return {"brand": "AgroDock", "count": len(items), "cases": items}


@router.get("/demo-cases/{case_id}/file")
async def get_agro_demo_case_file(case_id: str, kind: str = Query(default="receptor")):
    """按严格白名单读取示范案例文件文本，供前端一键加载。"""
    case = _DEMO_CASES.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"unknown_demo_case:{case_id}")
    files = case.get("files") or {}
    fpath_str = files.get(kind)
    if not fpath_str:
        raise HTTPException(status_code=404, detail=f"unknown_demo_file_kind:{kind}")
    fpath = Path(fpath_str)
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail=f"demo_file_missing:{fpath.name}")
    return {
        "case_id": case_id,
        "kind": kind,
        "filename": fpath.name,
        "content": fpath.read_text(encoding="utf-8", errors="replace"),
    }


def _run_mutation_scan_worker(
    job_id: str,
    rec_path: Path,
    pose_sdf: str,
    pose_path: Path,
    specs: List[Dict[str, Any]],
    tier_key: str,
    allow_local_ifd: bool,
    enable_catalytic_axis: bool,
    device_index: Optional[str],
    work_dir: Path,
) -> None:
    try:
        job = _load_mut_job(job_id) or {"job_id": job_id}
        job["status"] = "processing"
        job["started_at"] = _now_iso()
        with _MUT_JOBS_LOCK:
            _MUT_JOBS[job_id] = job
        _save_mut_job(job)

        mut_policy = dict(PROFILE_SPECS[tier_key].get("mut_calibration_policy") or {})
        use_vinardo = bool(mut_policy.get("use_vinardo_term", True))
        use_cnn = bool(mut_policy.get("use_cnn_term", True))
        use_mmgbsa = bool(mut_policy.get("use_mmgbsa_term", tier_key == "pro"))
        eff_cat = bool(enable_catalytic_axis and mut_policy.get("enable_catalytic_axis", tier_key != "fast"))
        ligand_profile = compute_ligand_profile_from_sdf(pose_sdf)
        job["ligand_profile"] = ligand_profile
        job["allow_local_ifd"] = bool(allow_local_ifd or tier_key == "pro")

        results: List[Dict[str, Any]] = []
        for idx, spec in enumerate(specs, 1):
            t0 = time.time()
            mut_id = spec["mutation_id"]
            mut_dir = work_dir / f"mut_{idx:02d}_{spec['chain']}_{spec['residue_number']}_{spec['mutant']}"
            mut_dir.mkdir(parents=True, exist_ok=True)
            mut_pdb = mut_dir / "mutant.pdb"
            build_mutant_receptor(
                str(rec_path),
                [spec],
                str(mut_pdb),
                ph=7.4,
                minimize_steps=0 if tier_key == "fast" else (60 if tier_key == "standard" else 160),
                require_minimization=False,
                local_sphere_relax=True,
                context_ligand_sdf=pose_sdf,
            )
            if use_mmgbsa:
                ev = evaluate_in_place_perturbation(
                    str(rec_path),
                    str(mut_pdb),
                    pose_sdf,
                    [spec],
                    work_dir=mut_dir,
                    allow_local_ifd=allow_local_ifd,
                    device_index=device_index,
                    enable_catalytic_axis=eff_cat,
                    use_vinardo_term=use_vinardo,
                    use_cnn_term=use_cnn,
                    use_mmgbsa_term=True,
                )
            else:
                # Fast / Standard: 保持冻结核心模块零改动，直接组合其公开内部原子重打分与双轴函数，
                # 免除重型 MM/GBSA 耗时并确保结果物理同源可比。
                import numpy as np
                from rdkit import Chem
                from app.modules.analysis.evolutionary_catalytic_axis import (
                    compute_esm2_zero_shot_constraint,
                    detect_catalytic_geometry_disruption,
                )
                from app.modules.analysis.virtual_mutation import (
                    _gnina_score_only,
                    _heavy_atom_min_distances,
                    compute_calibrated_mutation_scores,
                )

                mol = Chem.MolFromMolBlock(str(pose_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
                lig_pts = (
                    np.asarray(mol.GetConformer().GetPositions(), dtype=float)
                    if (mol is not None and mol.GetNumConformers() > 0)
                    else np.zeros((0, 3), dtype=float)
                )
                t_keys = {(spec["chain"], int(spec["residue_number"]))}
                wt_d, _ = _heavy_atom_min_distances(rec_path, lig_pts, t_keys)
                mut_d, _ = _heavy_atom_min_distances(mut_pdb, lig_pts, t_keys)
                pose_file = mut_dir / "wt_fixed_pose.sdf"
                pose_file.write_text(pose_sdf, encoding="utf-8")
                wt_sc = _gnina_score_only(rec_path, pose_file)
                mut_sc = _gnina_score_only(mut_pdb, pose_file)
                d_vin = (
                    round(mut_sc["vinardo"] - wt_sc["vinardo"], 4)
                    if wt_sc.get("vinardo") is not None and mut_sc.get("vinardo") is not None
                    else None
                )
                d_cnn = (
                    round(mut_sc["cnnscore"] - wt_sc["cnnscore"], 4)
                    if wt_sc.get("cnnscore") is not None and mut_sc.get("cnnscore") is not None
                    else None
                )
                d_cnna = (
                    round(float(wt_sc["cnnaffinity"]) - float(mut_sc["cnnaffinity"]), 4)
                    if wt_sc.get("cnnaffinity") is not None and mut_sc.get("cnnaffinity") is not None
                    else None
                )
                d_eff_list = [float(x) for x in (wt_d, mut_d) if x is not None]
                d_min_eff = min(d_eff_list) if d_eff_list else None
                if wt_d is not None and float(wt_d) <= 5.5:
                    shell_tier = "first_shell"
                elif d_min_eff is not None and float(d_min_eff) <= 8.5:
                    shell_tier = "first_shell"
                elif d_min_eff is not None and float(d_min_eff) <= 15.0:
                    shell_tier = "second_shell_allosteric"
                else:
                    shell_tier = "distal"

                cat_geom = detect_catalytic_geometry_disruption(rec_path, mut_pdb, pose_sdf, [spec]) if eff_cat else {}
                esm_ax = compute_esm2_zero_shot_constraint(rec_path, [spec], device="cpu") if eff_cat else {}
                esm_nllr = (
                    float(esm_ax["esm2_neg_llr"])
                    if (esm_ax.get("available") and esm_ax.get("esm2_neg_llr") is not None)
                    else None
                )
                cat_disrupted = bool(cat_geom.get("catalytic_geom_disrupted"))
                cat_risk = 0.0
                if eff_cat:
                    if cat_disrupted:
                        cat_risk += 1.8
                    if esm_nllr is not None and esm_nllr > 3.0:
                        import math as _m
                        cat_risk += 1.8 * _m.tanh((esm_nllr - 3.0) / 3.0)
                    cat_risk = round(max(0.0, cat_risk), 3)

                b_ddg, int_score, is_distal = compute_calibrated_mutation_scores(
                    d_vinardo=d_vin,
                    d_cnnaff_pk=d_cnna,
                    delta_cnnscore_wt_minus_mut=(-float(d_cnn)) if d_cnn is not None else None,
                    ddg_inplace_kcal=None,
                    d_min_eff=d_min_eff,
                    esm2_neg_llr=esm_nllr,
                    shell_tier=shell_tier,
                    enable_catalytic_axis=eff_cat,
                    use_vinardo_term=use_vinardo,
                    use_cnn_term=use_cnn,
                    use_mmgbsa_term=False,
                )
                clash = bool(mut_d is not None and mut_d < 2.2)
                if shell_tier == "distal" or is_distal:
                    mech = "distal_non_perturbing"
                elif float(b_ddg) >= 2.0:
                    mech = "second_shell_allosteric_binding" if shell_tier == "second_shell_allosteric" else "direct_binding_disruption"
                elif eff_cat and (cat_disrupted or (esm_nllr is not None and esm_nllr >= 3.5)):
                    mech = "catalytic_or_folding_disruption"
                else:
                    mech = "retained_or_neutral"
                ev = {
                    "wt_target_min_dist_angstrom": wt_d,
                    "mutant_target_min_dist_angstrom": mut_d,
                    "steric_clash_introduced": clash,
                    "shell_tier": shell_tier,
                    "binding_axis_ddg_kcal": b_ddg,
                    "integrated_disruption_score": int_score,
                    "mechanism_classification": mech,
                    "delta_vinardo_kcal": d_vin,
                    "mutant_minus_wt_fixed_cnnaffinity": round(-float(d_cnna), 4) if d_cnna is not None else None,
                    "ddg_inplace_kcal": None,
                    "agro_mutation_prediction": {
                        "shell_tier": shell_tier,
                        "binding_axis": {
                            "d_cnnaff_pk": d_cnna,
                            "binding_axis_ddg_kcal": b_ddg,
                        },
                        "catalytic_evolution_axis": {
                            "catalytic_geom_disrupted": cat_disrupted if eff_cat else False,
                            "esm2_available": bool(esm_ax.get("available")) if eff_cat else False,
                            "esm2_neg_llr": esm_nllr if eff_cat else None,
                            "catalytic_risk_score": cat_risk if eff_cat else None,
                        },
                    },
                    "in_place_interpretation": (
                        f"AgroDock-{tier_key.capitalize()} 双轴评估：结合扰动轴={b_ddg:+.3f}，综合破坏分={int_score:+.3f}"
                        if eff_cat else
                        f"AgroDock-{tier_key.capitalize()} 单结合轴评估：结合扰动轴 ΔΔG={b_ddg:+.3f} kcal/mol（已按用户设置关闭催化/ESM-2 轴）"
                    ),
                }

            agro_pred = ev.get("agro_mutation_prediction") or {}
            cat_ax = agro_pred.get("catalytic_evolution_axis") or {}
            bind_ax = agro_pred.get("binding_axis") or agro_pred.get("binding_components") or {}
            wall_s = round(time.time() - t0, 2)
            _cat_score_raw = cat_ax.get("catalytic_risk_score") if eff_cat else None
            _esm_nllr_val = cat_ax.get("esm2_neg_llr") if eff_cat else None
            _cat_disrupted_val = bool(cat_ax.get("catalytic_geom_disrupted")) if eff_cat else False
            _item_shell_tier = agro_pred.get("shell_tier") or ev.get("shell_tier")
            _guid = build_mutation_item_guidance(
                mutation_id=mut_id,
                label=f"{spec['wild_type']}{spec['residue_number']}{spec['mutant']}",
                wt_d=ev.get("wt_target_min_dist_angstrom"),
                mut_d=ev.get("mutant_target_min_dist_angstrom"),
                shell_tier=_item_shell_tier,
                binding_axis_ddg_kcal=ev.get("binding_axis_ddg_kcal"),
                integrated_disruption_score=ev.get("integrated_disruption_score"),
                catalytic_risk_score=_cat_score_raw,
                esm2_neg_llr=_esm_nllr_val,
                catalytic_geom_disrupted=_cat_disrupted_val,
                steric_clash_introduced=bool(ev.get("steric_clash_introduced")),
                mechanism_classification=ev.get("mechanism_classification"),
                rotatable_bonds=ligand_profile.get("rotatable_bonds"),
                allow_local_ifd=bool(allow_local_ifd or tier_key == "pro"),
                tier_key=tier_key,
                catalytic_axis_enabled=bool(eff_cat),
            )
            results.append({
                "mutation_id": mut_id,
                "label": f"{spec['wild_type']}{spec['residue_number']}{spec['mutant']}",
                "chain": spec["chain"],
                "residue_number": spec["residue_number"],
                "wild_type": spec["wild_type"],
                "mutant": spec["mutant"],
                "wall_s": wall_s,
                "wt_target_min_dist_A": ev.get("wt_target_min_dist_angstrom"),
                "mutant_target_min_dist_A": ev.get("mutant_target_min_dist_angstrom"),
                "steric_clash_introduced": bool(ev.get("steric_clash_introduced")),
                "binding_axis_ddg_kcal": ev.get("binding_axis_ddg_kcal"),
                "catalytic_risk_score": _cat_score_raw,
                "esm2_neg_llr": _esm_nllr_val,
                "catalytic_geom_disrupted": _cat_disrupted_val,
                "catalytic_axis_enabled": bool(eff_cat),
                "integrated_disruption_score": ev.get("integrated_disruption_score"),
                "mechanism_classification": ev.get("mechanism_classification"),
                "delta_vinardo_kcal": ev.get("delta_vinardo_kcal"),
                "d_cnnaff_pk": bind_ax.get("d_cnnaff_pk"),
                "ddg_mmgbsa_kcal": ev.get("ddg_inplace_kcal"),
                "interpretation": _guid["rich_interpretation"] or ev.get("in_place_interpretation"),
                "resistance_risk_level": _guid["resistance_risk_level"],
                "shell_tier": _guid["shell_tier"],
                "spatial_zone": _guid["spatial_zone"],
                "spatial_zone_label_zh": _guid["spatial_zone_label_zh"],
                "domain_status": _guid["domain_status"],
                "priority_tier": _guid["priority_tier"],
                "priority_tier_label_zh": _guid["priority_tier_label_zh"],
                "weak_signal_noise_zone": _guid["weak_signal_noise_zone"],
                "flexible_ligand_ifd_warning": _guid["flexible_ligand_ifd_warning"],
                "ntsr_followup_recommended": _guid["ntsr_followup_recommended"],
                "action_recommendation": _guid["action_recommendation"],
                "rotatable_bonds": _guid["rotatable_bonds"],
            })

            job["completed_count"] = idx
            job["results"] = list(results)
            job["guidance_summary"] = build_mutation_job_guidance_summary(job, results, ligand_profile)
            with _MUT_JOBS_LOCK:
                _MUT_JOBS[job_id] = dict(job)
            _save_mut_job(job)

        results.sort(key=lambda r: float(r.get("integrated_disruption_score") or 0.0), reverse=True)
        job.update({
            "status": "completed",
            "completed_at": _now_iso(),
            "completed_count": len(results),
            "total_mutations": len(specs),
            "results": results,
            "ligand_profile": ligand_profile,
            "guidance_summary": build_mutation_job_guidance_summary(job, results, ligand_profile),
        })
        with _MUT_JOBS_LOCK:
            _MUT_JOBS[job_id] = dict(job)
        _save_mut_job(job)
    except Exception as exc:
        logger.error("突变扫描任务 %s 失败: %s", job_id, exc, exc_info=True)
        job = _load_mut_job(job_id) or {"job_id": job_id}
        job.update({
            "status": "failed",
            "error": str(exc)[:400],
            "completed_at": _now_iso(),
        })
        with _MUT_JOBS_LOCK:
            _MUT_JOBS[job_id] = dict(job)
        _save_mut_job(job)


@router.post("/mutation-scan")
async def start_agro_mutation_scan(
    mutations: str = Form(..., description="逗号/空白分隔突变列表如 A:G143A,A:F129L 或 JSON"),
    tier: str = Form("standard", description="能力版本: fast / standard / pro"),
    demo_case_id: Optional[str] = Form(None),
    allow_local_ifd: bool = Form(False),
    enable_catalytic_axis: bool = Form(True),
    device_index: Optional[str] = Form("0"),
    wt_receptor_file: Optional[UploadFile] = File(None),
    wt_pose_file: Optional[UploadFile] = File(None),
):
    """提交 AgroDock 双轴抗药性突变扫描任务（支持上传结构或开放示范案例）。"""
    tier_key = normalize_profile_key(tier)
    if tier_key is None:
        raise HTTPException(status_code=422, detail=f"unsupported_tier:{tier}")

    job_id = f"mut-{uuid.uuid4().hex[:12]}"
    work_dir = _mutation_jobs_dir() / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    rec_path = work_dir / "wt_receptor.pdb"
    pose_path = work_dir / "wt_pose.sdf"

    if wt_receptor_file is not None and wt_pose_file is not None:
        rec_path.write_bytes(await wt_receptor_file.read())
        pose_path.write_bytes(await wt_pose_file.read())
        source_label = f"upload:{wt_receptor_file.filename}"
    elif demo_case_id:
        demo = _DEMO_CASES.get(demo_case_id)
        if not demo or not demo["files"].get("receptor") or not demo["files"].get("ligand"):
            raise HTTPException(status_code=404, detail=f"unknown_or_invalid_demo_case:{demo_case_id}")
        src_rec = Path(demo["files"]["receptor"])
        src_lig = Path(demo["files"]["ligand"])
        if not src_rec.is_file() or not src_lig.is_file():
            raise HTTPException(status_code=404, detail="demo_case_files_missing")
        rec_path.write_bytes(src_rec.read_bytes())
        pose_path.write_bytes(src_lig.read_bytes())
        source_label = f"demo:{demo_case_id}"
    else:
        raise HTTPException(status_code=422, detail="需要同时上传 wt_receptor_file/wt_pose_file 或提供 demo_case_id")

    pose_sdf = pose_path.read_text(encoding="utf-8", errors="replace")
    try:
        parsed_specs = _parse_mutations_input(mutations, rec_path)
        specs = validate_mutation_specs(str(rec_path), parsed_specs, max_mutations=16)
    except (ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid_mutation_spec:{exc}") from exc

    job = {
        "job_id": job_id,
        "brand": "AgroDock",
        "tier": tier_key,
        "tier_name": PROFILE_SPECS[tier_key]["name"],
        "source": source_label,
        "allow_local_ifd": bool(allow_local_ifd or tier_key == "pro"),
        "status": "pending",
        "created_at": _now_iso(),
        "total_mutations": len(specs),
        "completed_count": 0,
        "mutations": [s["mutation_id"] for s in specs],
        "results": [],
    }
    with _MUT_JOBS_LOCK:
        _MUT_JOBS[job_id] = dict(job)
    _save_mut_job(job)

    t = threading.Thread(
        target=_run_mutation_scan_worker,
        args=(
            job_id,
            rec_path,
            pose_sdf,
            pose_path,
            specs,
            tier_key,
            bool(allow_local_ifd or tier_key == "pro"),
            bool(enable_catalytic_axis),
            device_index,
            work_dir,
        ),
        daemon=True,
        name=f"agro_mut_{job_id}",
    )
    t.start()
    return job


@router.get("/mutation-scan/{job_id}")
async def get_agro_mutation_scan(job_id: str):
    """查询单个抗药性突变扫描任务的状态与结果。"""
    job = _load_mut_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"mutation_scan_not_found:{job_id}")
    return job


@router.get("/mutation-scan/{job_id}/report")
async def export_agro_mutation_scan_report(
    job_id: str,
    format: str = Query(default="html", description="导出格式: html / md"),
    lang: str = Query(default="zh", description="报告语言: zh / en"),
):
    """导出单个抗药性突变扫描任务的科研决策报告（HTML / Markdown，支持 zh / en）。"""
    job = _load_mut_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"mutation_scan_not_found:{job_id}")
    if not (job.get("results") or []) and job.get("status") not in ("completed", "failed"):
        raise HTTPException(status_code=409, detail=f"mutation_scan_not_ready:{job_id}")
    fmt = (format or "html").strip().lower()
    lang_norm = "en" if str(lang or "").strip().lower().startswith("en") else "zh"
    if fmt in ("md", "markdown"):
        content = render_mutation_scan_report_markdown(job, lang=lang_norm)
        return Response(
            content=content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="agrodock_mutation_report_{job_id}_{lang_norm}.md"'},
        )
    if fmt == "html":
        content = render_mutation_scan_report_html(job, lang=lang_norm)
        return Response(
            content=content,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="agrodock_mutation_report_{job_id}_{lang_norm}.html"'},
        )
    raise HTTPException(status_code=422, detail=f"unsupported_report_format:{format}")


@router.get("/mutation-scans")
async def list_agro_mutation_scans():
    """列出最近的抗药性突变扫描任务历史。"""
    jobs_dir = _mutation_jobs_dir()
    items: List[Dict[str, Any]] = []
    for p in sorted(jobs_dir.glob("mut-*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:30]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "job_id": d.get("job_id"),
                "tier": d.get("tier"),
                "tier_name": d.get("tier_name"),
                "source": d.get("source"),
                "status": d.get("status"),
                "total_mutations": d.get("total_mutations"),
                "completed_count": d.get("completed_count"),
                "created_at": d.get("created_at"),
                "completed_at": d.get("completed_at"),
            })
        except Exception:
            continue
    return {"brand": "AgroDock", "scans": items}


def _split_sdf_blocks(sdf_text: str) -> List[str]:
    blocks = []
    for raw in str(sdf_text or "").split("$$$$"):
        chunk = raw.strip()
        if chunk:
            blocks.append(chunk + "\n$$$$\n")
    return blocks


def _min_ligand_receptor_distance(rec_pdb: Path, lig_sdf: str) -> float:
    import numpy as np
    from rdkit import Chem

    rec_pts: List[List[float]] = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        aname = ln[12:16].strip()
        if aname.startswith("H"):
            continue
        try:
            rec_pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        except ValueError:
            continue
    mol = Chem.MolFromMolBlock(str(lig_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
    if not rec_pts or mol is None or mol.GetNumConformers() == 0:
        return 999.0
    lpts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    rpts = np.asarray(rec_pts, dtype=float)
    diff = rpts[:, None, :] - lpts[None, :, :]
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


def _parse_gnina_pose_props(sdf_blk: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"affinity": None, "cnn_score": None, "cnn_affinity": None}
    for key, tag in [("affinity", "minimizedAffinity"), ("cnn_score", "CNNscore"), ("cnn_affinity", "CNNaffinity")]:
        m = re.search(rf">\s*<{tag}>\s*\n\s*(-?\d+(?:\.\d+)?)", sdf_blk)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def _ensure_docked_poses(
    rec_pdb: Path,
    lig_sdf_path: Path,
    center: Optional[List[float]],
    work_dir: Path,
    tag: str,
    device_index: Optional[str] = "0",
    box_size: float = 20.0,
    force_dock: bool = False,
) -> Tuple[List[str], bool]:
    """若配体未落入结合口袋（最小距 > 5.8 Å）或启用局部聚焦采样，使用 GNINA 生成口袋姿态池。"""
    import subprocess
    import numpy as np

    lig_text = lig_sdf_path.read_text(encoding="utf-8", errors="replace")
    blocks = _split_sdf_blocks(lig_text)
    if not blocks:
        return [lig_text], False
    if (not force_dock) and _min_ligand_receptor_distance(rec_pdb, blocks[0]) <= 5.8:
        return blocks, False

    box_center = list(center) if center and len(center) == 3 else None
    if box_center is None:
        try:
            from app.services.p2rank_service import P2RankService
            if P2RankService.is_available():
                pr = P2RankService.predict_pockets(str(rec_pdb))
                pks = pr.get("pockets") or []
                if pks:
                    box_center = [float(pks[0][f"center_{ax}"]) for ax in "xyz"]
        except Exception:
            box_center = None
    if box_center is None:
        pts = []
        for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("ATOM  ") and len(ln) >= 54:
                try:
                    pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except ValueError:
                    pass
        box_center = np.asarray(pts, dtype=float).mean(axis=0).tolist() if pts else [0.0, 0.0, 0.0]

    from app.core.runtime_paths import build_runtime_env, resolve_binary
    _gnina_resolved = resolve_binary(
        ["gnina.real", "gnina"],
        env_vars=("AGRODOCK_GNINA_BIN",),
        extra_paths=("/usr/local/bin/gnina.real", "/usr/local/bin/gnina"),
    )
    gnina_bin = Path(_gnina_resolved) if _gnina_resolved else Path("/usr/local/bin/gnina")
    if not gnina_bin.is_file():
        return blocks, False

    out_sdf = work_dir / f"{tag}_docked.sdf"
    cmd = [
        str(gnina_bin),
        "--receptor", str(rec_pdb),
        "--ligand", str(lig_sdf_path),
        "--out", str(out_sdf),
        "--center_x", str(round(float(box_center[0]), 3)),
        "--center_y", str(round(float(box_center[1]), 3)),
        "--center_z", str(round(float(box_center[2]), 3)),
        "--size_x", str(float(box_size)), "--size_y", str(float(box_size)), "--size_z", str(float(box_size)),
        "--scoring", "vinardo",
        "--exhaustiveness", "8",
        "--num_modes", "10",
        "--seed", "42",
    ]
    env = build_runtime_env(dict(os.environ))
    if device_index is not None and str(device_index).strip() != "":
        env["CUDA_VISIBLE_DEVICES"] = str(device_index).strip()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not out_sdf.is_file():
            proc = subprocess.run(cmd + ["--no_gpu"], env=env, capture_output=True, text=True, timeout=90)
        if out_sdf.is_file():
            docked = _split_sdf_blocks(out_sdf.read_text(encoding="utf-8", errors="replace"))
            if docked:
                return docked, True
    except Exception:
        logger.debug("Mech audit quick dock fallback to raw ligand", exc_info=True)
    return blocks, False


@router.post("/mech-audit")
async def run_agro_mech_audit(
    pillar: str = Form(..., description="四大支柱: selectivity / microstate / covalent / metabolism"),
    tier: str = Form("standard"),
    lang: str = Form("zh"),
    demo_case_id: Optional[str] = Form(None),
    run_mmgbsa: bool = Form(False),
    device_index: Optional[str] = Form("0"),
    receptor_file: Optional[UploadFile] = File(None),
    ligand_file: Optional[UploadFile] = File(None),
    nontarget_receptor_file: Optional[UploadFile] = File(None),
    control_ligand_file: Optional[UploadFile] = File(None),
):
    """运行 AgroDock 农林四大物理机制支柱专项审计。"""
    pillar_norm = (pillar or "").strip().lower()
    if pillar_norm not in ("selectivity", "microstate", "covalent", "metabolism"):
        raise HTTPException(status_code=422, detail=f"unsupported_pillar:{pillar}")
    tier_key = normalize_profile_key(tier) or "standard"

    with tempfile.TemporaryDirectory(prefix="agro_mech_") as tmp:
        td = Path(tmp)
        demo = _DEMO_CASES.get(demo_case_id) if demo_case_id else None
        if demo_case_id and demo is None:
            raise HTTPException(status_code=404, detail=f"unknown_demo_case:{demo_case_id}")

        def _resolve_input(up: Optional[UploadFile], demo_key: str, dst_name: str, required: bool = True) -> Optional[Path]:
            out_p = td / dst_name
            if up is not None:
                out_p.write_bytes(up.file.read())
                return out_p
            if demo and demo["files"].get(demo_key):
                src = Path(demo["files"][demo_key])
                if src.is_file():
                    out_p.write_bytes(src.read_bytes())
                    return out_p
            if required:
                raise HTTPException(status_code=422, detail=f"missing_input:{demo_key}")
            return None

        t0 = time.time()
        demo_defs = (demo.get("defaults") or {}) if demo else {}
        payload: Dict[str, Any] = {
            "brand": "AgroDock",
            "pillar": pillar_norm,
            "tier": tier_key,
            "tier_name": PROFILE_SPECS[tier_key]["name"],
            "demo_case_id": demo_case_id,
        }

        if pillar_norm == "selectivity":
            t_rec = _resolve_input(receptor_file, "target_receptor", "target.pdb", required=False) or _resolve_input(receptor_file, "receptor", "target.pdb")
            nt_rec = _resolve_input(nontarget_receptor_file, "nontarget_receptor", "nontarget.pdb")
            lig_p = _resolve_input(ligand_file, "ligand", "ligand.sdf")
            t_poses, t_docked = _ensure_docked_poses(
                t_rec, lig_p, demo_defs.get("target_center") or demo_defs.get("center"),
                td, "sel_target", device_index=device_index,
            )
            nt_poses, nt_docked = _ensure_docked_poses(
                nt_rec, lig_p, demo_defs.get("nontarget_center") or demo_defs.get("center"),
                td, "sel_nontarget", device_index=device_index,
            )
            t_sdf = t_poses[0]
            nt_sdf = nt_poses[0]
            mem_ctx = detect_membrane_pocket_context(t_rec, t_sdf)
            nt_mem_ctx = detect_membrane_pocket_context(nt_rec, nt_sdf)
            is_mem_any = bool(mem_ctx.get("is_membrane_like") or nt_mem_ctx.get("is_membrane_like"))
            diel = 4.0 if is_mem_any else 78.5
            sel = evaluate_cross_species_selectivity(
                str(t_rec),
                t_sdf,
                str(nt_rec),
                nt_sdf,
                target_label=demo_defs.get("target_label", "target_species"),
                nontarget_label=demo_defs.get("nontarget_label", "nontarget_species"),
                relax_mode="fast" if tier_key == "fast" else "standard",
                device_index=device_index,
                solvent_dielectric=diel,
            )
            nt_tier = sel.get("nontarget_trust_tier")
            t_tier = sel.get("target_trust_tier")
            _tier_zh_map = {
                "high_trust": "高可信",
                "moderate_trust": "中等可信",
                "low_trust": "低可信",
                "reject": "构象驳回",
            }
            reliability_warning = None
            if nt_tier == "reject" or t_tier == "reject":
                t_zh = _tier_zh_map.get(str(t_tier or ""), str(t_tier or "未知"))
                nt_zh = _tier_zh_map.get(str(nt_tier or ""), str(nt_tier or "未知"))
                reliability_warning = (
                    f"单侧构象质量预警（靶标={t_zh}，非靶标={nt_zh}）："
                    "非靶标侧结合异常或评分拒收会人为放大原始 MM/GBSA 差值，建议参考校准选择性并启用 Standard/Pro 复核。"
                )
            payload.update({
                "auto_docked": bool(t_docked or nt_docked),
                "membrane_context": mem_ctx,
                "nontarget_membrane_context": nt_mem_ctx,
                "selectivity": sel,
                "docked_pose_sdf": t_sdf,
                "summary": {
                    "calibrated_selectivity_kcal": sel.get("calibrated_selectivity_kcal"),
                    "ddg_selectivity_kcal": sel.get("ddg_selectivity_kcal"),
                    "target_dg_mmgbsa_kcal": sel.get("target_dg_mmgbsa_kcal"),
                    "nontarget_dg_mmgbsa_kcal": sel.get("nontarget_dg_mmgbsa_kcal"),
                    "target_trust_tier": t_tier,
                    "nontarget_trust_tier": nt_tier,
                    "is_membrane_env": is_mem_any,
                    "solvent_dielectric": diel,
                    "reliability_warning": reliability_warning,
                    "calibration_formula_zh": "校准选择性 = 物理评分差、CNN 亲和力差与双侧信任门控置信度的加权稳健估计（抑制单侧刚性碰撞虚高）。",
                    "verdict": sel.get("calibrated_selectivity_verdict") or sel.get("selectivity_verdict"),
                },
            })

        elif pillar_norm == "microstate":
            rec_p = _resolve_input(receptor_file, "receptor", "receptor.pdb")
            act_p = _resolve_input(ligand_file, "ligand", "active.sdf")
            ctl_p = _resolve_input(control_ligand_file, "control_ligand", "control.sdf")
            act_poses, act_docked = _ensure_docked_poses(rec_p, act_p, demo_defs.get("center"), td, "micro_act", device_index=device_index)
            ctl_poses, ctl_docked = _ensure_docked_poses(rec_p, ctl_p, demo_defs.get("center"), td, "micro_ctl", device_index=device_index)

            def _eval_state(pose_blocks: List[str]) -> Tuple[Dict[str, Any], str]:
                best_sdf = pose_blocks[0]
                best_props = _parse_gnina_pose_props(best_sdf)
                best_gate = evaluate_agro_trust_gate(
                    receptor_pdb_path=str(rec_p),
                    ligand_sdf_block=best_sdf,
                    affinity_vinardo=best_props["affinity"],
                    cnn_score=best_props["cnn_score"],
                )
                top1_cnn = best_props["cnn_score"]
                for blk in pose_blocks[1:8]:
                    pr = _parse_gnina_pose_props(blk)
                    gt = evaluate_agro_trust_gate(
                        receptor_pdb_path=str(rec_p),
                        ligand_sdf_block=blk,
                        affinity_vinardo=pr["affinity"],
                        cnn_score=pr["cnn_score"],
                    )
                    mg_b = (best_gate.get("metal_coordination") or {})
                    mg_c = (gt.get("metal_coordination") or {})
                    c_bi = bool(mg_c.get("bidentate_chelation"))
                    b_bi = bool(mg_b.get("bidentate_chelation"))
                    if (c_bi and not b_bi) or (
                        c_bi == b_bi
                        and float(gt.get("calibrated_confidence") or 0.0) > float(best_gate.get("calibrated_confidence") or 0.0) + 0.05
                    ):
                        if top1_cnn is None or pr["cnn_score"] is None or c_bi or float(pr["cnn_score"]) >= float(top1_cnn) - 0.15:
                            best_sdf, best_props, best_gate = blk, pr, gt

                prof = compute_agro_ligand_profile(best_sdf, affinity_kcal=best_props["affinity"])
                out = {
                    "ligand_profile": prof,
                    "gnina_vinardo_kcal": best_props["affinity"],
                    "gnina_cnn_score": best_props["cnn_score"],
                    "trust_tier": best_gate.get("trust_tier"),
                    "calibrated_confidence": best_gate.get("calibrated_confidence"),
                    "agro_ciq": best_gate.get("agro_ciq"),
                    "metal_coordination": best_gate.get("metal_coordination"),
                    "membrane_context": best_gate.get("membrane_context"),
                }
                if run_mmgbsa or tier_key == "pro":
                    try:
                        from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
                        diel = 4.0 if (best_gate.get("membrane_context") or {}).get("is_membrane_like") else 78.5
                        gb = compute_single_trajectory_mmgbsa(
                            str(rec_p), best_sdf, minimize_steps=100, device_index=str(device_index or "0"),
                            relax_mode="standard", include_pocket_metals=True, solvent_dielectric=diel,
                        )
                        out["mmgbsa_dg_kcal"] = gb.get("metal_corrected_dg_kcal") if gb.get("metal_corrected_dg_kcal") is not None else gb.get("delta_g_mmgbsa_kcal")
                    except Exception as exc:
                        out["mmgbsa_error"] = str(exc)[:160]
                return out, best_sdf

            act_res, act_best_sdf = _eval_state(act_poses)
            ctl_res, _ = _eval_state(ctl_poses)
            payload.update({
                "auto_docked": bool(act_docked or ctl_docked),
                "active_state": act_res,
                "control_state": ctl_res,
                "docked_pose_sdf": act_best_sdf,
                "summary": {
                    "active_bidentate_chelation": bool((act_res.get("metal_coordination") or {}).get("bidentate_chelation")),
                    "control_bidentate_chelation": bool((ctl_res.get("metal_coordination") or {}).get("bidentate_chelation")),
                    "confidence_delta": round(
                        float(act_res.get("calibrated_confidence") or 0.0) - float(ctl_res.get("calibrated_confidence") or 0.0), 4
                    ),
                    "active_ciq": (act_res.get("agro_ciq") or {}).get("agro_ciq_score"),
                    "control_ciq": (ctl_res.get("agro_ciq") or {}).get("agro_ciq_score"),
                },
            })

        elif pillar_norm == "covalent":
            rec_p = _resolve_input(receptor_file, "receptor", "receptor.pdb")
            lig_p = _resolve_input(ligand_file, "ligand", "ligand.sdf")
            poses, did_dock = _ensure_docked_poses(rec_p, lig_p, demo_defs.get("center"), td, "cov", device_index=device_index)
            pool_poses = list(poses[:20])
            triads = detect_catalytic_nucleophiles(rec_p, center=demo_defs.get("center"), radius_A=15.0)
            if triads and did_dock:
                focus_poses, _ = _ensure_docked_poses(
                    rec_p, lig_p, triads[0]["xyz"], td, "cov_focus",
                    device_index=device_index, box_size=12.0, force_dock=True,
                )
                pool_poses.extend(focus_poses[:20])
            best_sdf = pool_poses[0]
            best_nac = evaluate_covalent_nac(rec_p, best_sdf, max_distance_A=4.2)
            best_key = (
                0 if best_nac.get("covalent_nac_ready") else 1,
                0 if best_nac.get("is_catalytic_triad_nuc") else 1,
                float(best_nac.get("d_nuc_elec_A") or 99.0),
            )
            for blk in pool_poses[1:]:
                cand_nac = evaluate_covalent_nac(rec_p, blk, max_distance_A=4.2)
                cand_key = (
                    0 if cand_nac.get("covalent_nac_ready") else 1,
                    0 if cand_nac.get("is_catalytic_triad_nuc") else 1,
                    float(cand_nac.get("d_nuc_elec_A") or 99.0),
                )
                if cand_key < best_key:
                    best_sdf, best_nac, best_key = blk, cand_nac, cand_key
            cov_app = assess_covalent_applicability(best_sdf, rec_p)
            w_types = best_nac.get("warhead_types") or [w.get("kind") for w in (cov_app.get("warheads") or [])]
            is_op = any("phosph" in str(wt).lower() for wt in w_types)
            angle_label = "SN2(P) 磷酰背面进攻角 (O_nuc–P=O/lg)" if is_op else "Bürgi–Dunitz 亲核进攻角"
            app_verdict = cov_app.get("applicability")
            if best_nac.get("covalent_nac_ready") and app_verdict == "pass_no_covalent_claim":
                app_verdict = "pre_reactive_nac_ready"
            payload.update({
                "auto_docked": did_dock,
                "covalent_applicability": cov_app,
                "covalent_nac": best_nac,
                "docked_pose_sdf": best_sdf,
                "summary": {
                    "warhead_present": bool(best_nac.get("has_electrophile") or (cov_app.get("checks") or {}).get("warhead_present")),
                    "warhead_types": w_types,
                    "covalent_nac_ready": bool(best_nac.get("covalent_nac_ready")),
                    "best_nucleophile": best_nac.get("best_nucleophile"),
                    "is_catalytic_triad_nuc": bool(best_nac.get("is_catalytic_triad_nuc")),
                    "d_nuc_elec_A": best_nac.get("d_nuc_elec_A"),
                    "attack_angle_deg": best_nac.get("attack_angle_deg"),
                    "attack_angle_label_zh": angle_label,
                    "applicability": app_verdict,
                },
            })

        else:  # metabolism
            rec_p = _resolve_input(receptor_file, "receptor", "receptor.pdb")
            lig_p = _resolve_input(ligand_file, "ligand", "ligand.sdf")
            heme_focus = detect_heme_axial_focus(rec_p, center=demo_defs.get("center"))
            lig_raw_txt = lig_p.read_text(encoding="utf-8", errors="replace")
            raw_cyp = evaluate_cyp_metabolism_som(rec_p, lig_raw_txt)
            raw_min_fe = min(
                [float(a["d_fe_A"]) for a in (raw_cyp.get("top_som_atoms") or []) if a.get("d_fe_A") is not None]
                or [99.0]
            )
            # 若配体尚未进入 Heme 催化腔（距 Fe > 7.5 Å），强制以 Heme 轴向位点为中心执行对接
            need_heme_dock = heme_focus is not None and raw_min_fe > 7.5
            dock_center = heme_focus["focus_center"] if heme_focus is not None else demo_defs.get("center")
            poses, did_dock = _ensure_docked_poses(
                rec_p, lig_p, dock_center, td, "met",
                device_index=device_index, box_size=18.0, force_dock=need_heme_dock,
            )
            raw_pool = list(poses)
            if heme_focus is not None:
                focus_poses, focus_docked = _ensure_docked_poses(
                    rec_p, lig_p, heme_focus["focus_center"], td, "met_focus",
                    device_index=device_index, box_size=14.0, force_dock=True,
                )
                raw_pool.extend(focus_poses)
                did_dock = bool(did_dock or focus_docked)
            ranked = []
            for blk in raw_pool:
                aff_v = _parse_gnina_pose_props(blk).get("affinity")
                ranked.append((float(aff_v) if aff_v is not None else 0.0, blk))
            ranked.sort(key=lambda x: x[0])
            best_aff = ranked[0][0] if ranked else 0.0
            win_poses = [blk for aff_v, blk in ranked if aff_v <= best_aff + 3.0][:24]
            if len(win_poses) < min(12, len(ranked)):
                win_poses = [blk for _, blk in ranked[:12]]
            if poses and poses[0] not in win_poses:
                win_poses.insert(0, poses[0])
            best_sdf = win_poses[0] if win_poses else lig_raw_txt
            cyp_evals = [evaluate_cyp_metabolism_som(rec_p, b) for b in win_poses]
            inh_pairs = [
                (b, ev) for b, ev in zip(win_poses, cyp_evals)
                if ev.get("mechanism_classification") in ("heme_iron_inhibitor", "mechanism_based_heme_inhibitor")
            ]
            if inh_pairs:
                def _inh_dist(pair: Tuple[str, Dict[str, Any]]) -> float:
                    ev = pair[1]
                    ds = [float(ev[k]) for k in ("azole_n_fe_dist_A", "heme_fe_coord_dist_A", "mbi_carbon_dist_A") if ev.get(k) is not None]
                    return min(ds) if ds else 99.0
                best_sdf, cyp = min(inh_pairs, key=_inh_dist)
            else:
                def _som_dist(pair: Tuple[str, Dict[str, Any]]) -> float:
                    soms = pair[1].get("top_som_atoms") or []
                    ds = [float(a["d_fe_A"]) for a in soms if a.get("d_fe_A") is not None]
                    return min(ds) if ds else 99.0
                if cyp_evals:
                    best_sdf, cyp = min(zip(win_poses, cyp_evals), key=_som_dist)
                else:
                    cyp = evaluate_cyp_metabolism_som(rec_p, best_sdf)

            # 标准化 top_som_atoms，补充明确可解释的 som_score (0-1)
            norm_soms = []
            for a in (cyp.get("top_som_atoms") or []):
                item = dict(a)
                d_fe = item.get("d_fe_A")
                if item.get("som_score") is None:
                    base_s = max(0.05, min(0.99, 1.0 - max(0.0, (float(d_fe or 12.0) - 2.8)) / 10.0))
                    if item.get("in_reaction_window"):
                        base_s = min(0.99, max(base_s, 0.80))
                    item["som_score"] = round(base_s, 2)
                norm_soms.append(item)
            cyp["top_som_atoms"] = norm_soms

            pr = _parse_gnina_pose_props(best_sdf)
            gate = evaluate_agro_trust_gate(
                receptor_pdb_path=str(rec_p),
                ligand_sdf_block=best_sdf,
                affinity_vinardo=pr["affinity"],
                cnn_score=pr["cnn_score"],
            )
            min_fe_dist = cyp.get("heme_fe_coord_dist_A") or cyp.get("azole_n_fe_dist_A") or cyp.get("mbi_carbon_dist_A")
            if min_fe_dist is None and norm_soms:
                min_fe_dist = norm_soms[0].get("d_fe_A")
            payload.update({
                "auto_docked": did_dock,
                "cyp_metabolism_som": cyp,
                "agro_trust_gate": gate,
                "docked_pose_sdf": best_sdf,
                "summary": {
                    "heme_present": bool(cyp.get("heme_present")),
                    "mechanism_classification": cyp.get("mechanism_classification"),
                    "heme_fe_coord_dist_A": min_fe_dist,
                    "azole_n_fe_dist_A": cyp.get("azole_n_fe_dist_A"),
                    "mbi_carbon_dist_A": cyp.get("mbi_carbon_dist_A"),
                    "top_som_count": len(norm_soms),
                },
            })

        lang_norm = "en" if str(lang or "").strip().lower().startswith("en") else "zh"
        payload["lang"] = lang_norm
        payload["guidance"] = build_mech_audit_guidance(pillar_norm, payload, lang=lang_norm)
        payload["wall_s"] = round(time.time() - t0, 3)
        return payload
