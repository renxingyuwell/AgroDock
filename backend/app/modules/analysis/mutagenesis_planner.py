"""Conservative site-directed mutagenesis hypotheses from pose ensembles.

This module does not claim residue free-energy decomposition.  It promotes only
chain-aware contacts reproduced across receptor-frame pose clusters and explicitly
separates binding hypotheses from folding/catalysis confounders.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)


_RESIDUE_RE = re.compile(
    r"^(?:(?P<chain>[^:]+):)?(?P<resname>[A-Za-z]{3})(?P<resnr>-?\d+)(?P<icode>[A-Za-z]?)$"
)

_CONSERVATIVE = {
    "ARG": "LYS", "LYS": "ARG", "ASP": "ASN", "GLU": "GLN",
    "ASN": "GLN", "GLN": "ASN", "SER": "THR", "THR": "SER",
    "PHE": "LEU", "TYR": "PHE", "TRP": "PHE", "HIS": "ASN",
    "ILE": "VAL", "LEU": "VAL", "VAL": "LEU", "MET": "LEU",
}
_STRUCTURAL_CAUTION = {"GLY", "PRO", "CYS"}
_DIRECT_TYPES = {
    "hydrogen_bond", "hydrophobic", "pi_stacking", "pi_cation",
    "salt_bridge", "halogen_bond", "metal_complex",
}
_STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
_POLAR_CONTROL_AA = {"SER", "THR", "ASN", "GLN", "GLU", "ASP", "LYS", "ARG"}

_PLIP_KEY_TO_TYPE = (
    ("hydrogen_bonds", "hydrogen_bond"),
    ("hydrophobic_contacts", "hydrophobic"),
    ("pi_stacking", "pi_stacking"),
    ("pi_cation", "pi_cation"),
    ("salt_bridges", "salt_bridge"),
    ("halogen_bonds", "halogen_bond"),
    ("metal_complexes", "metal_complex"),
)


def _pose_get(pose: Any, attr: str, default: Any = None) -> Any:
    return pose.get(attr, default) if isinstance(pose, dict) else getattr(pose, attr, default)


def _pose_summary(pose: Any) -> Dict[str, Any]:
    summary = _pose_get(pose, "interaction_summary")
    if isinstance(summary, dict):
        return summary
    summary = {}
    if isinstance(pose, dict):
        pose["interaction_summary"] = summary
    else:
        setattr(pose, "interaction_summary", summary)
    return summary


def _parse_residue(residue_id: str) -> Optional[Dict[str, Any]]:
    match = _RESIDUE_RE.match(str(residue_id or "").strip())
    if not match:
        return None
    data = match.groupdict()
    # A residue number without a chain is ambiguous in oligomers and therefore
    # cannot support a site-directed mutation instruction.
    if not data.get("chain"):
        return None
    return {
        "residue_id": residue_id,
        "chain": data.get("chain") or "",
        "resname": data["resname"].upper(),
        "resnr": int(data["resnr"]),
        "insertion_code": data.get("icode") or "",
    }


def _mutation_options(
    resname: str,
    interaction_types: List[str],
    contact_scope: str = "sidechain",
    min_distance: Optional[float] = None,
    *,
    is_interface_residue: bool = False,
    interface_partner_chains: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    # Metal-coordinating residues are deliberately not converted into a mutation
    # instruction: an effect can reflect loss of catalysis, folding or the metal
    # centre rather than validation of the docked ligand pose.
    if "metal_complex" in interaction_types:
        return []

    options: List[Dict[str, Any]] = []
    seen: set[str] = set()
    partner_tag = ", ".join(interface_partner_chains or [])
    iface_hint = (
        f"（位于跨亚基界面 [配对链 {partner_tag}]，优先等体积去官能团替换以降低复合体解聚风险，建议配套 Co-IP 验证）"
        if is_interface_residue else ""
    )

    def _add(mut: str, category: str, purpose: str, *, interface_safe: bool = True) -> None:
        if mut not in seen:
            seen.add(mut)
            note = purpose
            if is_interface_residue:
                if interface_safe:
                    note = f"{purpose}{iface_hint}"
                else:
                    note = f"{purpose}（⚠️ 界面残基大体积或截短扰动可能引起亚基解聚，需严格做复合体完整性对照）"
            options.append({
                "mutation": mut,
                "category": category,
                "purpose": note,
                "priority_rank": len(options) + 1,
                "interface_safe": interface_safe,
            })

    # 纯主链接触（例如主链羰基 O 或酰胺 N 形成氢键）：常规 Ala 截短不会消除该主链氢键
    if contact_scope == "backbone_only":
        if resname in {"ALA", "VAL", "GLY"} and min_distance is not None and min_distance <= 3.8:
            _add(
                f"{resname}->PHE",
                "steric_bump",
                "空间位阻填充：该残基仅主链参与接触，引入芳香大侧链正向检验配体子口袋占据",
                interface_safe=False,
            )
            _add(
                f"{resname}->TRP",
                "steric_bump",
                "空间位阻填充：引入吲哚环检验配体结合空间位阻敏感性",
                interface_safe=False,
            )
        return options

    # 1. 等体积去官能团 / 电荷中和替换（优先推荐，机制最清晰且对亚基界面扰动最小）
    if resname == "TYR" and "hydrogen_bond" in interaction_types:
        _add(
            "TYR->PHE",
            "isosteric_ablation",
            "等体积去羟基：精准剥离酚羟基氢键，保留苯环 π 堆积与空间体积",
            interface_safe=True,
        )
    elif resname == "SER" and "hydrogen_bond" in interaction_types:
        _add(
            "SER->ALA",
            "isosteric_ablation",
            "去羟基截短：消除侧链羟基氢键，测试极性锚定贡献",
            interface_safe=True,
        )
        _add(
            "SER->THR",
            "conservative",
            "保守替换：保留羟基氢键并测试 β-甲基空间耐受性",
            interface_safe=True,
        )
    elif resname == "THR" and "hydrogen_bond" in interaction_types:
        _add(
            "THR->VAL",
            "isosteric_ablation",
            "等体积去羟基：将羟基替换为甲基，精准剥离氢键而保持 β-碳分支体积",
            interface_safe=True,
        )
        _add(
            "THR->SER",
            "conservative",
            "保守替换：保留侧链羟基氢键能力，评估 β-甲基疏水贡献",
            interface_safe=True,
        )
    elif resname == "ASP":
        _add(
            "ASP->ASN",
            "charge_neutralization",
            "等体积电荷中和：消除负电荷与盐桥，保留酰胺氢键几何与侧链体积",
            interface_safe=True,
        )
    elif resname == "GLU":
        _add(
            "GLU->GLN",
            "charge_neutralization",
            "等体积电荷中和：消除负电荷与盐桥，保留酰胺氢键几何与侧链体积",
            interface_safe=True,
        )
    elif resname == "GLN":
        _add(
            "GLN->LEU",
            "isosteric_ablation",
            "等体积去极性：保持相近侧链空间体积，同时消除酰胺极性氢键供/受体功能",
            interface_safe=True,
        )
        _add(
            "GLN->ASN",
            "chain_shortening",
            "侧链缩臂微调：缩短一个亚甲基同时保留酰胺基团，用于检验氢键距离敏感性",
            interface_safe=True,
        )
    elif resname == "ASN":
        _add(
            "ASN->VAL",
            "isosteric_ablation",
            "等体积去极性：保持相近分支体积并消除酰胺侧链氢键能力",
            interface_safe=True,
        )
        _add(
            "ASN->GLN",
            "chain_shortening",
            "侧链伸臂微调：延长一个亚甲基并保留酰胺基团，探测口袋极性几何耐受度",
            interface_safe=True,
        )
    else:
        conservative = _CONSERVATIVE.get(resname)
        if conservative:
            _add(
                f"{resname}->{conservative}",
                "conservative",
                "保守替换：测试该侧链化学特征，降低整体结构扰动",
                interface_safe=True,
            )

    # 2. 侧链截短（Alanine Scan）
    if resname not in _STRUCTURAL_CAUTION and resname != "ALA":
        _add(
            f"{resname}->ALA",
            "alanine_scan",
            "侧链截短：测试直接接触贡献；必须同时检测折叠和稳定性",
            interface_safe=not is_interface_residue,
        )

    # 3. 疏水小残基空间位阻填充（Steric Bump）
    if resname in {"ALA", "VAL"} and "hydrophobic" in interaction_types:
        _add(
            f"{resname}->PHE",
            "steric_bump",
            "空间位阻填充：增大侧链体积以正向检验配体对该疏水子口袋的占据",
            interface_safe=not is_interface_residue,
        )
        if resname == "ALA":
            _add(
                "ALA->VAL",
                "steric_probe",
                "温和体积探针：适度增加侧链体积测试口袋紧密度",
                interface_safe=True,
            )

    return options


def _extract_residue_interactions_from_summary(summary: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-residue direct interaction types, regions, and min distance from one pose summary."""
    per_res: Dict[str, Dict[str, Any]] = {}
    for key, itype in _PLIP_KEY_TO_TYPE:
        for item in summary.get(key) or []:
            if not isinstance(item, dict):
                continue
            rid = item.get("residue_id") or item.get("residue")
            if not rid or ":" not in str(rid):
                continue
            entry = per_res.setdefault(rid, {
                "types": {},
                "sidechain_count": 0,
                "backbone_count": 0,
                "min_distance": None,
            })
            entry["types"][itype] = entry["types"].get(itype, 0) + 1
            region = item.get("contact_region")
            if region is None:
                region = "sidechain" if item.get("sidechain", True) else "backbone"
            if region == "backbone":
                entry["backbone_count"] += 1
            else:
                entry["sidechain_count"] += 1
            dist = item.get("distance")
            if isinstance(dist, (int, float)):
                if entry["min_distance"] is None or float(dist) < entry["min_distance"]:
                    entry["min_distance"] = float(dist)
    return per_res


def compute_pool_interaction_consensus(
    poses: List[Any],
    receptor_pdb_path: str,
    *,
    primary_pose: Any = None,
    rmsd_cutoff: float = 2.5,
    max_cluster_poses: int = 10,
    aux_dir: Optional[str | Path] = None,
    structure_complex_profile: Optional[Dict[str, Any]] = None,
    crystal_relaxation: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Compute PLIP atomic contacts for display poses and cross-pose/cross-seed contact consensus."""
    if not poses or not receptor_pdb_path or not Path(receptor_pdb_path).is_file():
        return []

    from app.modules.analysis.plip_analyzer import populate_pose_plip_summary
    from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols

    anchor = primary_pose if primary_pose is not None else poses[0]
    anchor_sdf = _pose_get(anchor, "sdf_content")
    if not anchor_sdf:
        return []

    anchor_summary = _pose_summary(anchor)
    if not anchor_summary.get("binding_residues") or not anchor_summary.get("residue_contact_regions"):
        populate_pose_plip_summary(anchor, receptor_pdb_path)
    anchor_state = ((anchor_summary.get("ligand_microstate") or {}).get("smiles") or "").strip()

    # 为展示队列前 6 个非 fail 构象补充 PLIP 数据，使 P4 SAR 结合模式聚类有完整互作明细
    for pose in poses[:6]:
        if pose is anchor:
            continue
        ps = _pose_summary(pose)
        if not ps.get("binding_residues") or not ps.get("residue_contact_regions"):
            populate_pose_plip_summary(pose, receptor_pdb_path)

    def _source_tag(pose: Any, idx: int) -> str:
        ps = _pose_summary(pose)
        aux_meta = ps.get("aux_auto_admission") or {}
        if aux_meta.get("seed"):
            return f"aux_{aux_meta['seed']}"
        pid = ps.get("pocket_id")
        if pid and pid != "aux_two_seed":
            return f"native_{pid}"
        rep = _pose_get(pose, "replicate_id")
        if rep is not None:
            return f"rep_{rep}"
        return f"source_{idx}"

    cluster_members: List[Tuple[Any, str]] = [(anchor, _source_tag(anchor, 0))]
    seen_sdfs = {anchor_sdf.strip()}

    for idx, pose in enumerate(poses):
        if pose is anchor or len(cluster_members) >= max_cluster_poses:
            continue
        ps = _pose_summary(pose)
        pv_status = ((ps.get("physical_validation") or {}).get("status") or "").lower()
        if pv_status == "fail":
            continue
        p_state = ((ps.get("ligand_microstate") or {}).get("smiles") or "").strip()
        if anchor_state and p_state and p_state != anchor_state:
            continue
        psdf = _pose_get(pose, "sdf_content")
        if not psdf or psdf.strip() in seen_sdfs:
            continue
        try:
            metric = receptor_frame_rmsd_mols(mol_from_sdf(anchor_sdf), mol_from_sdf(psdf), allow_mcs=False, use_chirality=True)
        except Exception:
            metric = None
        if metric is not None and metric.rmsd <= rmsd_cutoff:
            if not ps.get("binding_residues") or not ps.get("residue_contact_regions"):
                populate_pose_plip_summary(pose, receptor_pdb_path)
            cluster_members.append((pose, _source_tag(pose, idx + 1)))
            seen_sdfs.add(psdf.strip())

    # 若提供了 aux_exec 目录，拉取各 seed 中与主选姿态 RMSD <= 2.0 A 的跨种子几何支持构象作为独立源证据
    if aux_dir and Path(aux_dir).is_dir():
        for seed_dir in sorted(Path(aux_dir).glob("seed*")):
            complex_dir = seed_dir / "complex_0"
            if not complex_dir.is_dir():
                continue
            seed_tag = f"aux_{seed_dir.name}"
            if any(tag == seed_tag for _, tag in cluster_members):
                continue
            best_sdf = None
            best_rmsd = None
            for sdf_path in sorted(complex_dir.glob("*.sdf")):
                try:
                    cand_sdf = sdf_path.read_text(encoding="utf-8", errors="ignore")
                    metric = receptor_frame_rmsd_mols(mol_from_sdf(anchor_sdf), mol_from_sdf(cand_sdf), allow_mcs=False, use_chirality=True)
                except Exception:
                    metric = None
                if metric is not None and metric.rmsd <= 2.0:
                    if best_rmsd is None or metric.rmsd < best_rmsd:
                        best_rmsd = metric.rmsd
                        best_sdf = cand_sdf
            if best_sdf and best_sdf.strip() not in seen_sdfs:
                aux_pose = {"sdf_content": best_sdf, "interaction_summary": {}}
                populate_pose_plip_summary(aux_pose, receptor_pdb_path)
                cluster_members.append((aux_pose, seed_tag))
                seen_sdfs.add(best_sdf.strip())

    n_poses = len(cluster_members)
    unique_sources = sorted({tag for _, tag in cluster_members})
    n_sources = len(unique_sources)

    agg: Dict[str, Dict[str, Any]] = {}
    for pose, tag in cluster_members:
        ps = _pose_summary(pose)
        per_res = _extract_residue_interactions_from_summary(ps)
        for rid, info in per_res.items():
            rec = agg.setdefault(rid, {
                "poses_present": 0,
                "sources_present": set(),
                "interaction_types": {},
                "sidechain_count": 0,
                "backbone_count": 0,
                "min_distance": None,
                "induced_fit_recovered": False,
                "recovered_types": set(),
            })
            rec["poses_present"] += 1
            rec["sources_present"].add(tag)
            for itype, cnt in info["types"].items():
                rec["interaction_types"][itype] = rec["interaction_types"].get(itype, 0) + cnt
            rec["sidechain_count"] += info["sidechain_count"]
            rec["backbone_count"] += info["backbone_count"]
            if info["min_distance"] is not None:
                if rec["min_distance"] is None or info["min_distance"] < rec["min_distance"]:
                    rec["min_distance"] = info["min_distance"]

    # 融合受控口袋诱导契合弛豫所恢复的晶体级互作
    relax_data = crystal_relaxation if crystal_relaxation is not None else anchor_summary.get("crystal_relaxation")
    anchor_tag = _source_tag(anchor, 0)
    if isinstance(relax_data, dict):
        for item in relax_data.get("recovered_interactions") or []:
            if not isinstance(item, dict):
                continue
            rid = item.get("residue_id")
            itype = item.get("type")
            if not rid or ":" not in str(rid) or not itype:
                continue
            rec = agg.setdefault(str(rid), {
                "poses_present": 1,
                "sources_present": {anchor_tag},
                "interaction_types": {},
                "sidechain_count": 0,
                "backbone_count": 0,
                "min_distance": None,
                "induced_fit_recovered": True,
                "recovered_types": set(),
            })
            rec["induced_fit_recovered"] = True
            rec["recovered_types"].add(str(itype))
            rec["interaction_types"][str(itype)] = rec["interaction_types"].get(str(itype), 0) + 1
            if str(item.get("contact_region") or "sidechain") == "backbone":
                rec["backbone_count"] += 1
            else:
                rec["sidechain_count"] += 1
            dist = item.get("distance")
            if isinstance(dist, (int, float)):
                if rec["min_distance"] is None or float(dist) < rec["min_distance"]:
                    rec["min_distance"] = float(dist)

    plddt_map = (structure_complex_profile or {}).get("per_residue_plddt") or {}
    interface_map = (structure_complex_profile or {}).get("inter_chain_interface_residues") or {}

    consensus: List[Dict[str, Any]] = []
    for rid, rec in agg.items():
        pose_occ = min(1.0, rec["poses_present"] / n_poses) if n_poses else 0.0
        # 多源存在时按独立来源覆盖率评估；仅单一来源但同源多构象时沿用构象占有率，不虚报跨源收敛
        if n_sources >= 2:
            rep_cov = min(1.0, len(rec["sources_present"]) / n_sources)
        else:
            rep_cov = pose_occ
        total_contacts = rec["sidechain_count"] + rec["backbone_count"]
        sc_frac = (rec["sidechain_count"] / total_contacts) if total_contacts > 0 else 1.0
        if rec["sidechain_count"] > 0 and rec["backbone_count"] > 0:
            scope = "both"
        elif rec["backbone_count"] > 0 and rec["sidechain_count"] == 0:
            scope = "backbone_only"
        else:
            scope = "sidechain"

        iface_info = interface_map.get(rid)
        plddt_val = plddt_map.get(rid)
        consensus.append({
            "residue_id": rid,
            "interaction_types": rec["interaction_types"],
            "pose_occupancy": round(pose_occ, 3),
            "replicate_coverage": round(rep_cov, 3),
            "microstate_coverage": 1.0,
            "protomer_coverage": 1.0,
            "contact_scope": scope,
            "sidechain_fraction": round(sc_frac, 3),
            "min_distance": round(rec["min_distance"], 2) if rec["min_distance"] is not None else None,
            "cluster_pose_count": n_poses,
            "source_count": n_sources,
            "induced_fit_recovered": bool(rec.get("induced_fit_recovered")),
            "recovered_interaction_types": sorted(rec.get("recovered_types") or []),
            "residue_plddt": round(float(plddt_val), 2) if plddt_val is not None else None,
            "is_interface_residue": bool(iface_info),
            "interface_partner_chains": list((iface_info or {}).get("partner_chains") or []),
            "interface_partner_residues": list((iface_info or {}).get("partner_residues") or []),
        })

    consensus.sort(key=lambda x: (-x["pose_occupancy"], -x["replicate_coverage"], x["residue_id"]))
    anchor_summary["cluster_interaction_consensus"] = consensus
    anchor_summary["cluster_size"] = max(int(anchor_summary.get("cluster_size") or 0), n_poses)
    return consensus


def select_negative_control_residues(
    receptor_pdb_path: Optional[str],
    ligand_sdf: Optional[str],
    contact_residue_ids: Iterable[str],
    *,
    structure_complex_profile: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Select concrete proximal non-contact and distal surface negative control residues.

    在多亚基复合体中自动避开跨链界面残基，在预测结构中优先选择高置信 (pLDDT >= 70) 区域。
    """
    if not receptor_pdb_path or not ligand_sdf or not Path(receptor_pdb_path).is_file():
        return []
    try:
        import numpy as np
        from rdkit import Chem
    except ImportError:
        return []

    lig_mol = Chem.MolFromMolBlock(str(ligand_sdf).split("$$$$")[0], removeHs=True, sanitize=False)
    if lig_mol is None or lig_mol.GetNumConformers() == 0:
        return []
    lig_pts = np.asarray(lig_mol.GetConformer().GetPositions(), dtype=float)
    if len(lig_pts) == 0:
        return []

    contact_set = {str(r).strip() for r in (contact_residue_ids or []) if r}
    interface_map = (structure_complex_profile or {}).get("inter_chain_interface_residues") or {}
    plddt_map = (structure_complex_profile or {}).get("per_residue_plddt") or {}
    is_pred_model = (structure_complex_profile or {}).get("structure_source_type") == "predicted_model"

    residues: Dict[Tuple[str, int, str, str], List[List[float]]] = {}
    try:
        lines = Path(receptor_pdb_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    for ln in lines:
        if not ln.startswith("ATOM  "):
            continue
        atom_name = ln[12:16].strip()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if elem == "H" or atom_name.startswith("H"):
            continue
        resname = ln[17:20].strip().upper()
        if resname not in _STANDARD_AA:
            continue
        chain = ln[21:22].strip()
        if not chain:
            continue
        icode = ln[26:27].strip()
        if icode:
            # 虚拟突变当前要求无 insertion code
            continue
        try:
            resnr = int(ln[22:26].strip())
            xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
        except ValueError:
            continue
        residues.setdefault((chain, resnr, icode, resname), []).append(xyz)

    scored: List[Dict[str, Any]] = []
    for (chain, resnr, icode, resname), pts in residues.items():
        rid = f"{chain}:{resname}{resnr}{icode}"
        if rid in contact_set:
            continue
        # 复合体场景下避开跨亚基界面残基，避免对照突变干扰复合体组装
        if rid in interface_map:
            continue
        arr = np.asarray(pts, dtype=float)
        diff = arr[:, None, :] - lig_pts[None, :, :]
        d_min = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        plddt_val = plddt_map.get(rid)
        scored.append({
            "residue_id": rid,
            "chain": chain,
            "resnr": resnr,
            "resname": resname,
            "insertion_code": icode,
            "min_distance_angstrom": round(d_min, 2),
            "residue_plddt": round(float(plddt_val), 2) if plddt_val is not None else None,
            "is_interface_residue": False,
        })

    def _plddt_rank(r: Dict[str, Any]) -> int:
        if not is_pred_model or r.get("residue_plddt") is None:
            return 0
        return 0 if float(r["residue_plddt"]) >= 70.0 else 1

    controls: List[Dict[str, Any]] = []
    # 1. 口袋邻近非接触阴性对照: 6.5 - 10.5 A, 排除 GLY/PRO/CYS/ALA, 优先高 pLDDT 极性非界面残基
    proximal_pool = [
        r for r in scored
        if 6.5 <= r["min_distance_angstrom"] <= 10.5 and r["resname"] not in (_STRUCTURAL_CAUTION | {"ALA"})
    ]
    proximal_pool.sort(
        key=lambda r: (
            _plddt_rank(r),
            0 if r["resname"] in _POLAR_CONTROL_AA else 1,
            abs(r["min_distance_angstrom"] - 8.0),
            r["residue_id"],
        )
    )
    if proximal_pool:
        p = proximal_pool[0]
        plddt_note = f"，pLDDT={p['residue_plddt']:.1f}" if p.get("residue_plddt") is not None else ""
        iface_note = "、非跨亚基界面" if interface_map else ""
        controls.append({
            **p,
            "control_type": "proximal_non_contact_control",
            "control_label": "口袋邻近非接触阴性对照",
            "recommended_mutations": [{
                "mutation": f"{p['resname']}->ALA",
                "category": "negative_control",
                "purpose": (
                    f"口袋邻近非接触对照（距配体 {p['min_distance_angstrom']:.1f} Å，无直接接触{iface_note}{plddt_note}）："
                    "检验突变操作及蛋白表达/折叠本身的非特异性基线影响"
                ),
            }],
        })

    # 2. 远端表面阴性对照: >= 18.0 A, 优先 26 A 附近高 pLDDT 极性非界面表面残基
    distal_pool = [
        r for r in scored
        if r["min_distance_angstrom"] >= 18.0 and r["resname"] in _POLAR_CONTROL_AA
    ]
    distal_pool.sort(
        key=lambda r: (
            _plddt_rank(r),
            abs(r["min_distance_angstrom"] - 26.0),
            r["residue_id"],
        )
    )
    if distal_pool:
        d = distal_pool[0]
        plddt_note = f"，pLDDT={d['residue_plddt']:.1f}" if d.get("residue_plddt") is not None else ""
        iface_note = "、非跨亚基界面" if interface_map else ""
        controls.append({
            **d,
            "control_type": "distal_surface_control",
            "control_label": "远端表面阴性对照",
            "recommended_mutations": [{
                "mutation": f"{d['resname']}->ALA",
                "category": "negative_control",
                "purpose": (
                    f"远端表面阴性对照（距配体 {d['min_distance_angstrom']:.1f} Å{iface_note}{plddt_note}）："
                    "排除非特异性变构/稳定性假阳性"
                ),
            }],
        })

    return controls


def assess_two_call_evidence_readiness(
    formal_decision: Optional[Dict[str, Any]],
    research_decision: Optional[Dict[str, Any]],
    primary_pose: Any,
    aux_receipt: Optional[Dict[str, Any]] = None,
    catalytic_residues: Optional[Iterable[str]] = None,
    work_dir: Optional[str | Path] = None,
    box_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Assess strict four-layer research evidence readiness for docking deliveries."""
    formal = formal_decision or {}
    rd = research_decision or {}
    aux = aux_receipt or {}
    summary = _pose_summary(primary_pose) if primary_pose is not None else {}

    pv_status = ((summary.get("physical_validation") or {}).get("status") or "").lower()
    delivery_ok = rd.get("delivery_status") == "qualified_candidate" and pv_status == "pass"

    supports: List[str] = []
    blockers: List[str] = list(rd.get("blockers") or [])
    informational: List[str] = []

    if not delivery_ok:
        if pv_status != "pass" and "physical_validation_not_pass" not in blockers:
            blockers.append("physical_validation_not_pass")
        return {
            "schema_version": "1.0",
            "mode": "native_two_call",
            "evidence_tier": "insufficient",
            "mutation_candidate_ready": False,
            "experimentally_validated": False,
            "is_calibrated_probability": False,
            "supports": supports,
            "blockers": blockers,
            "informational": informational,
            "four_layer_gate": {
                "physical_acceptable": False,
                "pocket_supported": False,
                "pose_supported": False,
                "interaction_hypothesis_ready": False,
            },
            "interpretation": "正式候选未通过物理/化学态合格门控，不能用于定点突变设计",
        }

    # 若提供 work_dir，从 native_records_ledger.json 补读 CNNscore / CNNaffinity（避免 p1/p2 锚点缺失评分）
    if work_dir and summary.get("cnn_pose_score") is None:
        wpath = Path(work_dir)
        rec_idx = summary.get("native_record_index")
        pid_hint = summary.get("pocket_id") or formal.get("primary")
        if rec_idx is not None:
            cand_pids = [p for p in (pid_hint, "p1", "p2", "p3", "p4") if p in ("p1", "p2", "p3", "p4")]
            for cpid in dict.fromkeys(cand_pids):
                led_path = wpath / f"native_two_call_{cpid}" / "native_records_ledger.json"
                if led_path.is_file():
                    try:
                        led = json.loads(led_path.read_text(encoding="utf-8"))
                        for row in led.get("records") or []:
                            if row.get("record_index") == rec_idx:
                                props = row.get("properties") or {}
                                if props.get("CNNscore") is not None:
                                    summary["cnn_pose_score"] = float(props["CNNscore"])
                                if props.get("CNNaffinity") is not None:
                                    summary["cnn_affinity"] = float(props["CNNaffinity"])
                                break
                        if summary.get("cnn_pose_score") is not None:
                            break
                    except (OSError, ValueError, TypeError):
                        pass

    # 若存在 aux_exec，计算主候选与各 DiffDock 种子构象的受体坐标系最小 RMSD
    min_aux_rmsd_A: Optional[float] = None
    aux_seed_hits = 0
    pri_sdf = _pose_get(primary_pose, "sdf_content")
    if work_dir and pri_sdf:
        aux_root = Path(work_dir) / "aux_exec"
        if aux_root.is_dir():
            try:
                from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols
                from rdkit import Chem
                pri_mol = mol_from_sdf(pri_sdf)
                if pri_mol is not None:
                    for seed_dir in sorted(aux_root.glob("seed*")):
                        cdir = seed_dir / "complex_0"
                        if not cdir.is_dir():
                            continue
                        seed_min = None
                        for sdf_p in sorted(cdir.glob("*.sdf")):
                            am = Chem.MolFromMolFile(str(sdf_p), removeHs=True, sanitize=False)
                            if am is None:
                                continue
                            res = receptor_frame_rmsd_mols(pri_mol, am, allow_mcs=False, use_chirality=True)
                            if res is not None:
                                if seed_min is None or res.rmsd < seed_min:
                                    seed_min = float(res.rmsd)
                                if min_aux_rmsd_A is None or res.rmsd < min_aux_rmsd_A:
                                    min_aux_rmsd_A = float(res.rmsd)
                        if seed_min is not None and seed_min <= 2.0:
                            aux_seed_hits += 1
            except Exception:
                pass

    # 1. 跨种子/跨方法支持检查
    has_cross_seed = aux_seed_hits >= 2
    if not has_cross_seed:
        if aux.get("action") == "promote_aux" and (aux.get("chosen") or {}).get("partner_cross_seed_rmsd") is not None:
            if float(aux["chosen"]["partner_cross_seed_rmsd"]) <= 2.0:
                has_cross_seed = True
        elif (summary.get("aux_auto_admission") or {}).get("partner_cross_seed_rmsd") is not None:
            if float(summary["aux_auto_admission"]["partner_cross_seed_rmsd"]) <= 2.0:
                has_cross_seed = True
        else:
            alt_pose = aux.get("alternative_pose_entry")
            if alt_pose and primary_pose is not None:
                alt_sdf = _pose_get(alt_pose, "sdf_content")
                if alt_sdf and pri_sdf:
                    try:
                        from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols
                        m = receptor_frame_rmsd_mols(mol_from_sdf(pri_sdf), mol_from_sdf(alt_sdf), allow_mcs=False, use_chirality=True)
                        if m is not None and m.rmsd <= 2.0:
                            has_cross_seed = True
                    except Exception:
                        pass
    if has_cross_seed:
        supports.append("cross_seed_reproducible_pose")

    # 2. 同引擎多构象收敛检查
    consensus = summary.get("cluster_interaction_consensus") or []
    cluster_pose_count = max(
        [int(summary.get("cluster_size") or 0), int(summary.get("intra_box_cluster_size") or 0)]
        + [int(c.get("cluster_pose_count") or 0) for c in consensus if isinstance(c, dict)]
    )
    if cluster_pose_count >= 2:
        supports.append("multi_mode_pose_convergence")

    # 3. CNN 与结合能特征
    cnn_val: Optional[float] = None
    raw_cnn = summary.get("cnn_pose_score")
    if raw_cnn is None and isinstance(aux.get("trigger_detail"), dict):
        raw_cnn = aux["trigger_detail"].get("rep_cnn") or aux["trigger_detail"].get("anchor_cnn")
    try:
        if raw_cnn is not None:
            cnn_val = float(raw_cnn)
            if cnn_val >= 0.65:
                supports.append("cnn_pose_confidence_support")
    except (TypeError, ValueError):
        cnn_val = None

    aff_val: Optional[float] = None
    try:
        raw_aff = _pose_get(primary_pose, "affinity")
        if raw_aff is not None:
            aff_val = float(raw_aff)
    except (TypeError, ValueError):
        aff_val = None

    cnn_aff_val: float = 0.0
    try:
        raw_cnn_aff = summary.get("cnn_affinity")
        if raw_cnn_aff is not None:
            cnn_aff_val = float(raw_cnn_aff)
    except (TypeError, ValueError):
        cnn_aff_val = 0.0

    # 4. 四层独立证据门控评估
    eff_box_source = str(box_source or summary.get("box_source") or formal.get("box_source") or "").strip().lower()
    is_known_site = eff_box_source in ("manual", "binding_site_residues", "reference_ligand", "user_site_clue")
    cqual = summary.get("crystal_interaction_quality") or {}
    qtier = str(cqual.get("quality_tier") or "")
    b_tot = cqual.get("buried_polar_total")
    b_sat = int(cqual.get("buried_polar_satisfied") or 0)
    wb_sat = int(cqual.get("water_mediated_satisfied_count") or 0)
    spec_polar = int(cqual.get("specific_polar_contacts") or 0)
    has_polar_water_network_support = bool(
        cnn_val is not None
        and cnn_val >= 0.70
        and cnn_aff_val >= 7.8
        and aff_val is not None
        and aff_val <= -6.0
        and qtier not in ("buried_polar_penalty", "unknown")
        and (b_sat >= 1 or wb_sat >= 2)
    )
    _boltz_iptm_raw = summary.get("boltz_ligand_iptm")
    try:
        boltz_iptm_val = float(_boltz_iptm_raw) if _boltz_iptm_raw is not None else None
    except (TypeError, ValueError):
        boltz_iptm_val = None
    has_cofold_cross_method_support = bool(
        summary.get("native_record_source") == "holo_cofold_boltz2"
        and boltz_iptm_val is not None
        and boltz_iptm_val >= 0.80
        and cnn_val is not None
        and cnn_val >= 0.70
        and aff_val is not None
        and aff_val <= -7.0
        and qtier not in ("buried_polar_penalty", "unknown")
    )

    # 检测极性小分子 (N/O/S >= 4) 是否处于 0 深埋极性且 0 特异极性接触的外翻空转陷阱
    # 同时检测全盲模式下多聚磷酸 (P >= 2) 在缺失配位金属且存在未满足深埋极性时呈非特异弱静电贴敷
    is_polar_ligand_false_surface = False
    is_polyphosphate_missing_metal = False
    try:
        sdf_txt = str(_pose_get(primary_pose, "sdf_content") or "")
        if sdf_txt and b_tot is not None:
            from rdkit import Chem
            _lm = Chem.MolFromMolBlock(sdf_txt, removeHs=True, sanitize=False)
            if _lm is not None:
                _n_polar = sum(1 for a in _lm.GetAtoms() if a.GetAtomicNum() in (7, 8, 16))
                if _n_polar >= 4 and int(b_tot) == 0 and spec_polar == 0 and wb_sat == 0:
                    is_polar_ligand_false_surface = True
                _n_phos = sum(1 for a in _lm.GetAtoms() if a.GetAtomicNum() == 15)
                _metal_contacts = int(cqual.get("metal_coordination_contacts") or 0)
                _unsat_b = int(cqual.get("unsatisfied_buried_polar_count") or 0)
                if (
                    (not is_known_site)
                    and _n_phos >= 2
                    and _metal_contacts == 0
                    and _unsat_b >= 1
                    and aff_val is not None
                    and aff_val > -6.0
                ):
                    is_polyphosphate_missing_metal = True
    except Exception:
        is_polar_ligand_false_surface = False
        is_polyphosphate_missing_metal = False

    rtm_eval = summary.get("rtmscore_orthogonal_eval") or {}
    has_rtmscore_ortho_support = bool(
        rtm_eval.get("delivered_is_top1")
        and float(rtm_eval.get("delivered_score") or 0.0) >= 30.0
        and aff_val is not None
        and aff_val <= -7.5
        and cnn_val is not None
        and cnn_val >= 0.58
        and qtier not in ("buried_polar_penalty", "unknown")
    )

    pocket_supported = bool(
        (not is_polyphosphate_missing_metal)
        and (
            is_known_site
            or has_cross_seed
            or (min_aux_rmsd_A is not None and min_aux_rmsd_A <= 3.5)
            or (aff_val is not None and aff_val <= -7.0 and cnn_val is not None and cnn_val >= 0.65)
            or has_polar_water_network_support
            or has_cofold_cross_method_support
            or has_rtmscore_ortho_support
        )
    )
    pose_supported = bool(
        (not is_polyphosphate_missing_metal)
        and (
            has_cross_seed
            or (min_aux_rmsd_A is not None and min_aux_rmsd_A <= 2.0 and cnn_val is not None and cnn_val >= 0.65)
            or (cnn_val is not None and cnn_val >= 0.65 and aff_val is not None and aff_val <= -7.0 and cluster_pose_count >= 3)
            or has_polar_water_network_support
            or has_cofold_cross_method_support
            or has_rtmscore_ortho_support
        )
    )
    if is_polyphosphate_missing_metal:
        blockers.append("polyphosphate_ligand_missing_metal_cofactor")
    if has_polar_water_network_support:
        supports.append("polar_water_network_high_cnn_affinity_support")
    if has_cofold_cross_method_support:
        supports.append("holo_cofold_diffusion_and_gnina_rescore_support")
    if has_rtmscore_ortho_support:
        supports.append("rtmscore_orthogonal_rank1_support")

    has_non_backbone_contact = False
    for c in consensus:
        if isinstance(c, dict) and str(c.get("contact_scope") or "sidechain") != "backbone_only":
            has_non_backbone_contact = True
            break
    if not has_non_backbone_contact:
        rcr = summary.get("residue_contact_regions") or {}
        if rcr:
            has_non_backbone_contact = any(v != "backbone_only" for v in rcr.values())
        else:
            # 兼容未携带 residue_contact_regions 的轻量 mock
            has_non_backbone_contact = bool(summary.get("contact_residues") or not consensus)

    interaction_hypothesis_ready = bool(
        qtier not in ("buried_polar_penalty", "unknown")
        and has_non_backbone_contact
        and not is_polar_ligand_false_surface
    )
    if is_polar_ligand_false_surface:
        blockers.append("no_buried_or_specific_polar_engagement")

    if is_known_site:
        supports.append("known_binding_site_prior")
    elif pocket_supported and not (has_cross_seed or (min_aux_rmsd_A is not None and min_aux_rmsd_A <= 3.5)):
        informational.append("blind_pocket_without_orthogonal_engine_confirmation")
    if min_aux_rmsd_A is not None and min_aux_rmsd_A <= 2.0:
        supports.append("orthogonal_diffdock_pose_corroboration")

    four_layer_gate = {
        "physical_acceptable": bool(delivery_ok),
        "pocket_supported": pocket_supported,
        "pose_supported": pose_supported,
        "interaction_hypothesis_ready": interaction_hypothesis_ready,
    }

    if pocket_supported and pose_supported and interaction_hypothesis_ready:
        ready = True
        if (min_aux_rmsd_A is not None and min_aux_rmsd_A <= 2.0) or (
            has_cross_seed and (cnn_val is None or cnn_val >= 0.75)
        ):
            tier = "high"
            interp = "四层门控全部通过：物理合法、位点确立、具备跨方法独立几何印证且极性网络合格，可进入定点突变实验设计"
        else:
            tier = "moderate"
            interp = "四层门控通过：物理合法、位点与盒内主导构象簇强结合且 CNN 高置信支撑，可作为中等置信度突变验证假说（仍建议配合同源阴性对照）"
    else:
        tier = "exploratory"
        ready = False
        if not pocket_supported and "pocket_not_supported_in_blind_search" not in blockers:
            blockers.append("pocket_not_supported_in_blind_search")
        if not pose_supported and "pose_confidence_or_cross_method_support_insufficient" not in blockers:
            blockers.append("pose_confidence_or_cross_method_support_insufficient")
        if not interaction_hypothesis_ready and "interaction_polar_quality_not_satisfied" not in blockers:
            blockers.append("interaction_polar_quality_not_satisfied")
        interp = "探索性结合假说：盲搜口袋支撑或跨方法/高置信姿态支持不足（或存在深埋极性失配），已自动拦截定点突变建议生成"

    return {
        "schema_version": "1.0",
        "mode": "native_two_call",
        "evidence_tier": tier,
        "mutation_candidate_ready": ready,
        "experimentally_validated": False,
        "is_calibrated_probability": False,
        "supports": supports,
        "blockers": blockers,
        "informational": informational,
        "four_layer_gate": four_layer_gate,
        "min_aux_rmsd_A": round(min_aux_rmsd_A, 3) if min_aux_rmsd_A is not None else None,
        "catalytic_caution_residues": sorted(set(catalytic_residues or [])),
        "interpretation": interp,
    }


def _compute_in_silico_sensitivity_preview(
    resname: str,
    direct_types: List[str],
    contact_scope: str,
    sidechain_fraction: float,
    min_distance: Optional[float],
    recommended_mutations: List[Dict[str, Any]],
    is_interface_residue: bool = False,
) -> Dict[str, Any]:
    """基于直接接触类型、侧链参与度与最近接触距离估算原位突变对配体结合的理论敏感度预扫描。"""
    specific_polar_set = {"hydrogen_bond", "salt_bridge", "pi_cation", "halogen_bond", "metal_complex"}
    disrupted_polar = sum(1 for t in direct_types if t in specific_polar_set)
    aromatic_count = sum(1 for t in direct_types if t == "pi_stacking")
    primary_probe = recommended_mutations[0]["mutation"] if recommended_mutations else None
    sc_score = round(max(0.0, min(1.0, float(sidechain_fraction))), 3)

    if contact_scope == "backbone_only":
        tier = "backbone_insensitive"
        label = "主链介导（常规侧链截短不敏感）"
        disrupted_contacts = 0
        rationale = "当前仅由蛋白主链（酰胺 N / 羰基 O）参与配体识别，常规侧链 Ala 替换通常无法直接破坏该接触。"
    elif disrupted_polar >= 1 and sc_score >= 0.5:
        tier = "high_impact_anchor"
        label = "高敏感极性/静电核心锚点（预计显著削弱结合）"
        disrupted_contacts = len(direct_types)
        rationale = (
            f"侧链深度参与 {disrupted_polar} 项高方向性极性/静电作用（总计 {disrupted_contacts} 项直接接触），"
            "定向消融突变预计引发显著亲和力下降。"
        )
    elif aromatic_count >= 1 or (min_distance is not None and float(min_distance) <= 3.6 and sc_score >= 0.5):
        tier = "moderate_modulator"
        label = "中等敏感芳香/紧致疏水核心位点"
        disrupted_contacts = len(direct_types)
        dist_txt = f"{float(min_distance):.2f} Å" if min_distance is not None else "紧密"
        rationale = (
            f"侧链以芳香 π 堆积或紧致接触（最小距离 {dist_txt}）稳定配体疏水口袋，突变后预计产生明显亲和力或构象波动。"
        )
    else:
        tier = "steric_probe"
        label = "外围疏水/空间位阻探针位点"
        disrupted_contacts = max(1, int(round(len(direct_types) * max(sc_score, 0.25))))
        rationale = "主要以侧链疏水接触包埋配体，推荐采用体积递减或空间阻断突变作为机理探针。"

    if is_interface_residue and contact_scope != "backbone_only":
        rationale += " 注意：位点兼属多亚基跨链界面，实验中应同步检测亚基组装完整性。"

    return {
        "expected_impact_tier": tier,
        "expected_impact_label": label,
        "predicted_disrupted_contacts": int(disrupted_contacts),
        "disrupted_specific_polar_count": int(disrupted_polar),
        "sidechain_dependency_score": sc_score,
        "primary_mutation_probe": primary_probe,
        "rationale": rationale,
    }


def build_mutagenesis_plan(
    poses: List[Any],
    evidence_readiness: Dict[str, Any],
    *,
    min_pose_occupancy: float = 2.0 / 3.0,
    min_replicate_coverage: float = 2.0 / 3.0,
    min_microstate_coverage: float = 2.0 / 3.0,
    min_protomer_coverage: float = 2.0 / 3.0,
    max_candidates: int = 8,
    receptor_pdb_path: Optional[str] = None,
    structure_complex_profile: Optional[Dict[str, Any]] = None,
    crystal_relaxation: Optional[Dict[str, Any]] = None,
    allow_exploratory_hypotheses: bool = False,
) -> Dict[str, Any]:
    """Build a hypothesis-ranked mutation panel from the top structural cluster."""
    ready = bool((evidence_readiness or {}).get("mutation_candidate_ready"))
    result: Dict[str, Any] = {
        "schema_version": "1.0",
        "available": bool(poses),
        "mutation_candidate_ready": ready,
        "evidence_is_experimental": False,
        "ddg_predicted": False,
        "selection_thresholds": {
            "min_pose_occupancy": min_pose_occupancy,
            "min_replicate_coverage": min_replicate_coverage,
            "min_microstate_coverage": min_microstate_coverage,
            "min_protomer_coverage": min_protomer_coverage,
        },
        "candidates": [],
        "backbone_only_contacts": [],
        "negative_control_candidates": [],
        "n_chain_resolved_direct_contacts": 0,
        "n_reproducible_contacts": 0,
        "n_reproducible_candidates": 0,
        "n_induced_fit_recovered_candidates": 0,
        "n_interface_bridge_candidates": 0,
        "controls": [
            "至少一个口袋邻近但不接触配体的阴性对照突变",
            "至少一个远端表面阴性对照突变",
            "WT与全部突变体必须验证表达、单分散性和折叠/热稳定性",
            "直接结合（SPR/ITC/MST）与功能实验分别测量",
        ],
        "interpretation": (
            "达到计算证据门槛，可用于优先安排候选位点；仍不是相互作用的实验确认"
            if ready else
            "证据门槛未通过；不输出突变候选，不能据此直接启动定点突变"
        ),
    }
    if not poses:
        return result

    top_summary = _pose_summary(poses[0])
    contacts = top_summary.get("cluster_interaction_consensus") or []
    catalytic_cautions = set((evidence_readiness or {}).get("catalytic_caution_residues") or [])
    relax_info = crystal_relaxation if crystal_relaxation is not None else top_summary.get("crystal_relaxation")
    recovered_rids = {
        str(item.get("residue_id"))
        for item in ((relax_info or {}).get("recovered_interactions") or [])
        if isinstance(item, dict) and item.get("residue_id")
    }
    plddt_map = (structure_complex_profile or {}).get("per_residue_plddt") or {}
    interface_map = (structure_complex_profile or {}).get("inter_chain_interface_residues") or {}
    is_pred_model = (structure_complex_profile or {}).get("structure_source_type") == "predicted_model"

    observed_contacts = []
    backbone_only_contacts = []
    all_contact_rids = set()

    for contact in contacts:
        parsed = _parse_residue(contact.get("residue_id"))
        if parsed is None:
            continue
        rid = parsed["residue_id"]
        all_contact_rids.add(rid)
        occupancy = float(contact.get("run_occupancy", contact.get("pose_occupancy")) or 0.0)
        rep_coverage = float(contact.get("replicate_coverage") or 0.0)
        microstate_coverage = float(contact.get("microstate_coverage") or 0.0)
        protomer_coverage = float(contact.get("protomer_coverage") or 0.0)
        interaction_counts = contact.get("interaction_types") or {}
        direct_types = sorted(set(interaction_counts).intersection(_DIRECT_TYPES))
        if not direct_types:
            continue
        contact_scope = str(contact.get("contact_scope") or "sidechain")
        sidechain_fraction = float(contact.get("sidechain_fraction", 1.0 if contact_scope != "backbone_only" else 0.0))
        min_distance = contact.get("min_distance")

        plddt_val = contact.get("residue_plddt")
        if plddt_val is None:
            plddt_val = plddt_map.get(rid)
        if plddt_val is not None:
            plddt_val = round(float(plddt_val), 2)
            if plddt_val >= 85.0:
                plddt_tier = "very_high"
            elif plddt_val >= 70.0:
                plddt_tier = "confident"
            else:
                plddt_tier = "low_loop_caution"
        else:
            plddt_tier = "confident" if is_pred_model else "experimental"

        iface_rec = interface_map.get(rid)
        is_iface = bool(contact.get("is_interface_residue") or iface_rec)
        partner_chains = list(
            contact.get("interface_partner_chains") or (iface_rec or {}).get("partner_chains") or []
        )
        partner_residues = list(
            contact.get("interface_partner_residues") or (iface_rec or {}).get("partner_residues") or []
        )
        contact_role = "inter_subunit_bridge" if is_iface else "ligand_binding_only"
        induced_fit_recovered = bool(contact.get("induced_fit_recovered") or (rid in recovered_rids))

        strict_reproducible = (
            occupancy >= min_pose_occupancy
            and rep_coverage >= min_replicate_coverage
            and microstate_coverage >= min_microstate_coverage
            and protomer_coverage >= min_protomer_coverage
        )
        has_specific_polar = bool(
            set(direct_types).intersection({"hydrogen_bond", "salt_bridge", "pi_cation", "halogen_bond"})
        )
        # 诱导契合恢复召回：对预测/Apo 结构刚性对接中被侧链微偏漏掉的强特异性极性接触，凭借弛豫证据召回
        induced_fit_recalled = (
            not strict_reproducible
            and induced_fit_recovered
            and has_specific_polar
            and contact_scope != "backbone_only"
            and (plddt_val is None or plddt_val >= 55.0)
            and microstate_coverage >= min_microstate_coverage
            and protomer_coverage >= min_protomer_coverage
        )
        passes = strict_reproducible or induced_fit_recalled
        selection_source = (
            "induced_fit_crystal_recovery" if induced_fit_recalled else "rigid_cluster_consensus"
        )

        caution = []
        if parsed["resname"] in _STRUCTURAL_CAUTION:
            caution.append("该残基可能承担特殊骨架/二硫键功能，首轮 Ala 突变解释风险高")
        if "metal_complex" in direct_types:
            caution.append("金属配位位点：结合、催化和结构效应高度混杂")
        if rid in catalytic_cautions:
            caution.append("PropKa 提示可能为催化三联体/关键酸碱残基，需区分结合贡献与催化丧失")
        if contact_scope == "backbone_only":
            caution.append(
                "仅通过蛋白主链原子（羰基 O / 酰胺 N）参与氢键或卤键，常规侧链 Ala 截短不会消除该主链接触"
            )
        if plddt_val is not None and plddt_val < 65.0:
            caution.append(
                f"该残基位于预测结构低置信区域（pLDDT={plddt_val:.1f} < 65），侧链构象不确定性较高"
            )
        if is_iface:
            caution.append(
                f"复合体跨亚基界面桥接残基（配对链 {', '.join(partner_chains)}）：突变实验须配套 Co-IP/Pull-down 验证复合体组装未被破坏"
            )

        priority = (
            occupancy * 0.30
            + rep_coverage * 0.30
            + microstate_coverage * 0.20
            + protomer_coverage * 0.20
        )

        # 定量突变优先级分 (0 - 100)：融合共识率、作用力特异性、距离紧致度、pLDDT 与界面解耦纯度
        consensus_pts = ((occupancy + rep_coverage) * 0.5) * 40.0
        dist_f = float(min_distance) if min_distance is not None else 3.5
        if has_specific_polar:
            chem_pts = 26.0 + (4.0 if induced_fit_recovered and dist_f <= 3.5 else 0.0)
            if dist_f > 3.6:
                chem_pts -= min(10.0, (dist_f - 3.6) * 14.0)
        elif "pi_stacking" in direct_types:
            chem_pts = 22.0 + (4.0 if dist_f <= 3.7 else 0.0)
        else:
            chem_pts = 18.0 + (3.0 if dist_f <= 3.5 else 0.0)
        if plddt_val is not None:
            conf_pts = min(15.0, max(0.0, (plddt_val / 100.0) * 15.0))
        else:
            conf_pts = 13.0
        role_pts = 15.0 if not is_iface else 7.0
        penalty_pts = 0.0
        if parsed["resname"] in _STRUCTURAL_CAUTION:
            penalty_pts += 25.0
        if plddt_val is not None and plddt_val < 65.0:
            penalty_pts += 12.0
        if contact_scope == "backbone_only":
            penalty_pts += 30.0
        from app.modules.analysis.predicted_complex_profiler import annotate_functional_pocket_motif
        pocket_cofactors = (structure_complex_profile or {}).get("pocket_cofactors") or []
        hotspot_note = annotate_functional_pocket_motif(
            rid,
            parsed["resname"],
            int(parsed["resnr"]),
            contact_role=contact_role,
            receptor_pdb_path=receptor_pdb_path,
            interaction_types=direct_types,
            pocket_cofactors=pocket_cofactors,
        )
        quant_score = round(
            max(
                0.0,
                min(
                    100.0,
                    consensus_pts + chem_pts + conf_pts + role_pts - penalty_pts + (2.0 if hotspot_note else 0.0),
                ),
            ),
            1,
        )

        mutation_options = _mutation_options(
            parsed["resname"],
            direct_types,
            contact_scope=contact_scope,
            min_distance=float(min_distance) if min_distance is not None else None,
            is_interface_residue=is_iface,
            interface_partner_chains=partner_chains,
        )
        sensitivity_preview = _compute_in_silico_sensitivity_preview(
            parsed["resname"],
            direct_types,
            contact_scope=contact_scope,
            sidechain_fraction=sidechain_fraction,
            min_distance=float(min_distance) if min_distance is not None else None,
            recommended_mutations=mutation_options,
            is_interface_residue=is_iface,
        )
        experimentally_actionable = bool(passes and mutation_options)
        entry = {
            **parsed,
            "interaction_types": direct_types,
            "pose_occupancy": round(occupancy, 3),
            "sample_pose_frequency": round(occupancy, 3),
            "occupancy_basis": "sample_pose_frequency_not_thermodynamic_occupancy",
            "replicate_coverage": round(rep_coverage, 3),
            "microstate_coverage": round(microstate_coverage, 3),
            "protomer_coverage": round(protomer_coverage, 3),
            "contact_scope": contact_scope,
            "sidechain_fraction": round(sidechain_fraction, 3),
            "min_distance": min_distance,
            "passes_contact_reproducibility": passes,
            "experimentally_actionable": experimentally_actionable,
            "priority_score": round(priority, 3),
            "mutation_priority_score": quant_score,
            "contact_role": contact_role,
            "is_interface_residue": is_iface,
            "interface_partner_chains": partner_chains,
            "interface_partner_residues": partner_residues,
            "residue_plddt": plddt_val,
            "plddt_tier": plddt_tier,
            "induced_fit_recovered": induced_fit_recovered,
            "selection_source": selection_source,
            "functional_motif_annotation": hotspot_note,
            "resistance_hotspot_annotation": hotspot_note,
            "in_silico_sensitivity_preview": sensitivity_preview,
            "recommended_mutations": mutation_options,
            "cautions": caution,
            "claim": "reproducible_geometric_contact_hypothesis",
        }
        observed_contacts.append(entry)
        if contact_scope == "backbone_only" and passes:
            backbone_only_contacts.append({
                "residue_id": rid,
                "interaction_types": direct_types,
                "pose_occupancy": round(occupancy, 3),
                "note": "该氢键/接触由蛋白主链介导，不建议仅做 Ala 截短来验证该氢键；可结合邻近位阻突变或配体类似物去供/受体验证",
            })

    observed_contacts.sort(key=lambda x: (
        not x["passes_contact_reproducibility"],
        not x["experimentally_actionable"],
        x["contact_scope"] == "backbone_only",
        -x["mutation_priority_score"],
        -x["priority_score"],
        x["residue_id"],
    ))
    result["n_chain_resolved_direct_contacts"] = len(observed_contacts)
    result["n_reproducible_contacts"] = sum(
        1 for item in observed_contacts if item["passes_contact_reproducibility"]
    )
    actionable = [item for item in observed_contacts if item["experimentally_actionable"]]
    result["n_reproducible_candidates"] = len(actionable)
    result["n_induced_fit_recovered_candidates"] = sum(
        1 for item in actionable if item.get("induced_fit_recovered")
    )
    result["n_interface_bridge_candidates"] = sum(
        1 for item in actionable if item.get("is_interface_residue")
    )
    result["backbone_only_contacts"] = backbone_only_contacts

    # Candidate identities are an experimental recommendation, so they are not
    # exposed at all unless the complete pose-level evidence gate has passed,
    # OR exploratory fast-tier hypotheses are explicitly requested with transparent gating.
    if ready:
        result["candidates"] = actionable[:max_candidates]
    elif allow_exploratory_hypotheses and observed_contacts:
        exploratory_pool = [
            item for item in observed_contacts
            if item.get("recommended_mutations") and item.get("contact_scope") != "backbone_only"
        ]
        if not exploratory_pool:
            exploratory_pool = [item for item in observed_contacts if item.get("recommended_mutations")]
        result["candidates"] = exploratory_pool[:max_candidates]
        result["n_reproducible_candidates"] = len(result["candidates"])
        result["advisory_mode"] = "fast_screening_hypothesis"
        result["interpretation"] = (
            "初筛探索性优先突变假说：基于物理合规与构象簇高频直接接触自动排序（湿实验前建议经 Standard/Pro 复核并搭配阴性对照）"
        )

    if (ready or (allow_exploratory_hypotheses and result.get("candidates"))) and receptor_pdb_path:
        # 将主构象展示池的直接接触残基也加入排除集合，确保阴性对照在所有邻近接触外
        for rid in (top_summary.get("contact_residues") or []):
            all_contact_rids.add(rid)
        result["negative_control_candidates"] = select_negative_control_residues(
            receptor_pdb_path,
            _pose_get(poses[0], "sdf_content"),
            all_contact_rids,
            structure_complex_profile=structure_complex_profile,
        )
    if ready and result["n_reproducible_candidates"] == 0:
        result["mutation_candidate_ready"] = False
        result["interpretation"] = (
            "整体构象门槛通过，但没有兼具跨构象/重复再现性且可清晰解释的直接接触残基"
        )
    return result


def enrich_complex_crystal_and_consensus(
    poses: List[Any],
    receptor_pdb_path: Optional[str | Path],
    work_dir: Optional[str | Path] = None,
    *,
    primary_pose: Any = None,
    aux_dir: Optional[str | Path] = None,
    run_relax: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    """统一执行预测结构/复合体界面诊断、受控诱导契合弛豫、极性互补度及跨源共识统计。

    Returns:
        (compact_profile, compact_relax, full_profile, full_relax)
    """
    if not poses or not receptor_pdb_path or not Path(receptor_pdb_path).is_file():
        return {}, {}, {}, None

    from app.modules.analysis.plip_analyzer import populate_pose_plip_summary
    from app.modules.analysis.predicted_complex_profiler import (
        compute_crystal_interaction_quality,
        profile_receptor_structure_and_complex,
    )

    anchor = primary_pose if primary_pose is not None else poses[0]
    top_summary = _pose_summary(anchor)
    top_sdf = _pose_get(anchor, "sdf_content")
    rec_str = str(receptor_pdb_path)

    if not top_summary.get("binding_residues") or not top_summary.get("residue_contact_regions"):
        populate_pose_plip_summary(anchor, rec_str)

    full_profile = profile_receptor_structure_and_complex(
        rec_str,
        ligand_sdf_block=top_sdf,
    )
    compact_profile = {
        k: v for k, v in full_profile.items()
        if k not in ("per_residue_plddt", "inter_chain_interface_residues")
    }
    top_summary["structure_complex_profile"] = compact_profile

    full_relax: Optional[Dict[str, Any]] = None
    compact_relax: Dict[str, Any] = {}
    if run_relax and top_sdf and work_dir:
        try:
            from app.modules.analysis.crystal_grade_relaxer import (
                relax_complex_for_crystal_grade_interactions,
            )
            full_relax = relax_complex_for_crystal_grade_interactions(
                rec_str,
                str(top_sdf),
                Path(work_dir) / "crystal_grade_relax",
                per_residue_plddt=full_profile.get("per_residue_plddt"),
            )
            compact_relax = {
                k: v for k, v in (full_relax or {}).items()
                if k not in ("relaxed_pose_sdf", "relaxed_binding_residues", "relaxed_residue_contact_regions")
            }
            top_summary["crystal_relaxation"] = compact_relax

            # 若受控弛豫新发现了残基接触，并入 top_summary.binding_residues / contact_residues
            rec_br = (full_relax or {}).get("relaxed_binding_residues") or {}
            cur_br = top_summary.setdefault("binding_residues", {})
            cur_cr = list(top_summary.get("contact_residues") or [])
            for btype, rids in rec_br.items():
                if not isinstance(rids, list):
                    continue
                bucket = cur_br.setdefault(btype, [])
                for rid in rids:
                    if rid not in bucket:
                        bucket.append(rid)
                    if btype != "water_bridge" and rid not in cur_cr:
                        cur_cr.append(rid)
            top_summary["contact_residues"] = cur_cr
        except Exception:
            logger.warning("Crystal-grade local relaxation skipped (non-fatal)", exc_info=True)
            full_relax = None

    if top_sdf:
        eval_pdb = (full_relax or {}).get("relaxed_receptor_path") or rec_str
        eval_sdf = (full_relax or {}).get("relaxed_pose_sdf") or str(top_sdf)
        top_summary["crystal_interaction_quality"] = compute_crystal_interaction_quality(
            eval_pdb, eval_sdf, top_summary
        )

    compute_pool_interaction_consensus(
        poses,
        rec_str,
        primary_pose=anchor,
        aux_dir=aux_dir,
        structure_complex_profile=full_profile,
        crystal_relaxation=full_relax,
    )
    return compact_profile, compact_relax, full_profile, full_relax
