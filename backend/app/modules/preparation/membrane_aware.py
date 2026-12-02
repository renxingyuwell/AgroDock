# -*- coding: utf-8 -*-
"""
膜环境证据辅助模块。

疏水窗口仅产生待核查片段，不确定膜蛋白身份、跨膜螺旋或膜法向。
结合区分类为配体性质启发式提示。未经独立验证的膜环境协议不修改
PROPKA 的 pKa；原始结果与未应用校正的原因分别保留。
"""

import logging
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

# 疏水氨基酸（跨膜螺旋的经典标志）
HYDROPHOBIC_AA = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "GLY", "PRO"}
# 跨膜螺旋检测参数
TM_MIN_LENGTH = 15        # 连续疏水残基最少长度
TM_WINDOW = 19            # 滑动窗口
TM_FRACTION = 0.60        # 窗口内疏水比例阈值
MEMBRANE_HALF_THICKNESS = 15.0  # 默认膜半厚度 (Å)，膜总厚 ~30Å
MEMBRANE_SLACK = 3.0      # 膜边界扩展容差，用于分类


def _load_residue_hydrophobicity(pdb_path: str) -> Dict[str, Dict[str, Any]]:
    """
    从 PDB 提取每个残基的 (名称, CA坐标)，仅重链 A。
    返回 { (chain, resnum): {residue, ca} }
    """
    residues: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            try:
                atom_name = line[12:16].strip()
                res_name = line[17:20].strip()
                chain = line[21].strip() or "A"
                res_num = int(line[22:26].strip())
                if atom_name == "CA":
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    residues[(chain, res_num)] = {
                        "residue": res_name,
                        "ca": (x, y, z),
                    }
            except (ValueError, IndexError):
                continue
    return residues


def detect_membrane_plane(pdb_path: str) -> Dict[str, Any]:
    """记录疏水候选片段；膜平面与跨膜螺旋保持未确定。

    为兼容调用保留函数名和原字段。默认膜厚度仅是未验证假设，
    不构成坐标系中的膜位置证据。
    """
    result = {
        "is_membrane_protein": False,
        "membrane_center_z": None,
        "membrane_thickness": MEMBRANE_HALF_THICKNESS * 2,
        "tm_helices": [],
        "helices_count": 0,
    }

    try:
        residues = _load_residue_hydrophobicity(pdb_path)
        if len(residues) < 40:
            return result

        # 按链分组并按残基号排序
        chains: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
        for (chain, resnum), info in residues.items():
            chains.setdefault(chain, []).append((resnum, info))
        for c in chains:
            chains[c].sort(key=lambda x: x[0])

        # 滑动窗口检测跨膜螺旋（允许螺旋内少量极性残基穿插）
        # 方法：窗口内疏水比例 >= TM_FRACTION 视为"跨膜窗口"，合并连续窗口为跨膜段。
        tm_helices = []
        for chain, res_list in chains.items():
            seq = [1 if info["residue"] in HYDROPHOBIC_AA else 0 for _, info in res_list]
            n = len(seq)
            if n < TM_MIN_LENGTH:
                continue
            window_hits = [False] * n  # 每个位置是否属于"跨膜窗口"
            for w_start in range(n - TM_WINDOW + 1):
                window = seq[w_start:w_start + TM_WINDOW]
                frac = sum(window) / TM_WINDOW
                if frac >= TM_FRACTION:
                    for k in range(w_start, w_start + TM_WINDOW):
                        window_hits[k] = True
            # 合并连续命中区段
            i = 0
            while i < n:
                if window_hits[i]:
                    j = i
                    while j < n and window_hits[j]:
                        j += 1
                    length = j - i
                    if length >= TM_MIN_LENGTH:
                        # 该段内实际疏水比例
                        seg_hydro = sum(seq[i:j])
                        seg_frac = seg_hydro / length if length else 0
                        zs = [info["ca"][2] for _, info in res_list[i:j] if info.get("ca")]
                        z_center = sum(zs) / len(zs) if zs else None
                        tm_helices.append({
                            "chain": chain,
                            "start": res_list[i][0],
                            "end": res_list[j - 1][0],
                            "length": length,
                            "hydro_ratio": round(seg_frac, 3),
                            "z_center": z_center,
                        })
                    i = j
                else:
                    i += 1

        result["tm_helices"] = tm_helices
        result["helices_count"] = len(tm_helices)

        # Hydrophobic sequence windows neither identify a membrane protein nor
        # orient an arbitrary PDB coordinate frame relative to a bilayer.
        result["candidate_hydrophobic_segments"] = tm_helices
        result["tm_helices"] = []
        result["helices_count"] = 0
        result["assessment_status"] = "membrane_context_unresolved"
        result["evidence_basis"] = "sequence_hydrophobicity_screen_only"
        result["requires"] = ["independent_membrane_annotation", "oriented_membrane_frame"]
        return result
    except Exception as e:
        logger.warning(f"[MembraneAware] 膜平面检测失败（按非膜蛋白处理）: {e}")
        return result


def compute_ligand_logp_charge(ligand_input: str, ligand_is_smiles: bool) -> Tuple[Optional[float], int]:
    """
    计算配体 clogP（RDKit MolLogP）与形式电荷。
    用于膜感知结合区域分类。
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        mol = None
        if ligand_is_smiles:
            mol = Chem.MolFromSmiles(ligand_input)
        else:
            mol = Chem.MolFromMolFile(ligand_input, sanitize=True)
        if mol is None:
            return None, 0
        clogp = Descriptors.MolLogP(mol)
        charge = Chem.GetFormalCharge(mol)
        return float(clogp), int(charge)
    except Exception as e:
        logger.debug(f"[MembraneAware] 配体 logP/电荷计算失败: {e}")
        return None, 0


def classify_binding_zone(
    ligand_logp: Optional[float],
    ligand_charge: int,
    membrane_info: Dict[str, Any],
    user_center: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    """
    根据配体亲脂性(clogP)/电荷 与 膜平面信息，推荐结合区域。

    规则（专业经验）：
      - clogP > 3  且 电荷 <= 0   → 膜内 (TM 疏水口袋)
      - clogP < 1  或 电荷 >= 2   → 水溶性域
      - 其余                       → 膜-水界面（两亲性）

    Returns:
        {
          "zone": "membrane_core" | "interface" | "soluble_domain" | "unknown",
          "zone_label": str,
          "reason": str,
          "recommended_center_z": float|None,   # 建议的盒子中心 Z（膜相关区域时）
          "membrane_center_z": float|None,
          "is_membrane_protein": bool,
        }
    """
    result = {
        "zone": "unknown",
        "zone_label": "未知（非膜蛋白或无法判断）",
        "reason": "",
        "recommended_center_z": None,
        "membrane_center_z": membrane_info.get("membrane_center_z"),
        "is_membrane_protein": membrane_info.get("is_membrane_protein", False),
    }

    if not membrane_info.get("is_membrane_protein"):
        result["reason"] = "未检测到跨膜螺旋，按可溶性蛋白处理。"
        return result

    mem_z = membrane_info.get("membrane_center_z")
    if mem_z is None:
        return result

    clogp = ligand_logp
    charge = ligand_charge

    if clogp is None:
        # 无法计算 clogP 时用电荷粗略判断
        if charge >= 2:
            result["zone"] = "soluble_domain"
            result["zone_label"] = "水溶性域"
            result["reason"] = f"配体带 +{charge} 电荷（强极性），预计结合在膜外水溶性域。"
        else:
            result["zone"] = "interface"
            result["zone_label"] = "膜-水界面"
            result["reason"] = "无法计算 clogP，按两亲性处理，建议关注膜-水界面。"
        result["recommended_center_z"] = mem_z + MEMBRANE_HALF_THICKNESS + MEMBRANE_SLACK
        return result

    if clogp > 3.0 and charge <= 0:
        result["zone"] = "membrane_core"
        result["zone_label"] = "膜内 (TM 疏水口袋)"
        result["reason"] = (
            f"配体 clogP={clogp:.1f}（高亲脂）且电荷={charge}，"
            f"预计穿越/结合膜内 TM 疏水口袋。"
        )
        result["recommended_center_z"] = mem_z
    elif clogp < 1.0 or charge >= 2:
        result["zone"] = "soluble_domain"
        result["zone_label"] = "水溶性域"
        result["reason"] = (
            f"配体 clogP={clogp:.1f}（低亲脂）或电荷={charge}（强极性），"
            f"预计结合在膜外水溶性域（远离膜芯）。"
        )
        result["recommended_center_z"] = mem_z + MEMBRANE_HALF_THICKNESS + MEMBRANE_SLACK
    else:
        result["zone"] = "interface"
        result["zone_label"] = "膜-水界面"
        result["reason"] = (
            f"配体 clogP={clogp:.1f}、电荷={charge}（两亲性），"
            f"预计结合在膜-水界面区域。"
        )
        result["recommended_center_z"] = mem_z + MEMBRANE_SLACK

    logger.info(
        f"[MembraneAware] 结合区域推荐: {result['zone_label']} "
        f"(clogP={clogp}, charge={charge}, 膜中心Z={mem_z:.1f})"
    )
    return result


def correct_membrane_protonation(
    propka_results: Optional[Dict[str, Any]],
    membrane_info: Dict[str, Any],
    pdb_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Preserve PROPKA output; a constant membrane pKa offset is unvalidated.

    An oriented bilayer alone does not supply a residue-specific pKa model.
    Retain the original measured/computed values for downstream preparation.
    """
    import copy
    result = copy.deepcopy(propka_results)
    if result and not result.get("error"):
        result["membrane_correction_assessment"] = {
            "status": "not_applied", "reason": "validated_membrane_pka_protocol_required",
            "original_pka_values_preserved": True}
    return result


def summarize_membrane(membrane_info: Dict[str, Any], zone_result: Dict[str, Any]) -> List[str]:
    """
    生成膜蛋白处理的提示文本（用于任务 issues / 报告）。
    """
    msgs = []
    if membrane_info.get("is_membrane_protein"):
        msgs.append(
            f"🧬 检测到膜蛋白：{membrane_info.get('helices_count', 0)} 条跨膜螺旋，"
            f"膜中心 Z≈{membrane_info.get('membrane_center_z', 0):.1f} Å"
        )
        if zone_result.get("zone") != "unknown":
            msgs.append(
                f"🧭 结合区域推荐：{zone_result.get('zone_label')} "
                f"({zone_result.get('reason', '')})"
            )
    return msgs
