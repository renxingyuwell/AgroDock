# -*- coding: utf-8 -*-
"""
PLIP 相互作用分析器 (Protein-Ligand Interaction Profiler)

严格采用外部命令行子进程（`plip -f <complex.pdb> -x -O --nofixfile -q`）解析 XML，
避免在 AgroDock 主进程内直接 import GPL-2.0-only 的 plip Python 包，从而满足开源协议隔离规范。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.runtime_paths import get_agrodock_home

logger = logging.getLogger(__name__)


def _resolve_plip_bin() -> Optional[str]:
    """Locate the external `plip` CLI binary across env vars, AGRODOCK_HOME, current env bin, and PATH."""
    py_bin = Path(sys.executable).resolve().parent
    cands = [
        os.environ.get("AGRODOCK_PLIP_BIN"),
        str(py_bin / "plip"),
        str(get_agrodock_home() / "bin" / "plip"),
        str(Path.home() / ".agrodock" / "bin" / "plip"),
        shutil.which("plip"),
    ]
    for c in cands:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def _text(node: Optional[ET.Element], tag: str, default: str = "") -> str:
    if node is None:
        return default
    el = node.find(tag)
    if el is not None and el.text is not None:
        return el.text.strip()
    return default


def _float(node: Optional[ET.Element], tag: str, default: float = 0.0) -> float:
    raw = _text(node, tag, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int(node: Optional[ET.Element], tag: str, default: int = 0) -> int:
    raw = _text(node, tag, "")
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _bool(node: Optional[ET.Element], tag: str, default: bool = False) -> bool:
    raw = _text(node, tag, "").lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return default


class PLIPAnalyzer:
    """基于外部 CLI 子进程与 XML 解析的 PLIP 非共价相互作用分析器。"""

    @staticmethod
    def is_available() -> bool:
        """检查外部 plip CLI 可执行程序是否可用。"""
        return _resolve_plip_bin() is not None

    @classmethod
    def analyze_complex(
        cls,
        receptor_pdb_path: str,
        ligand_sdf_content: str,
        ligand_name: str = "LIG",
    ) -> Dict[str, Any]:
        """调用外部 `plip` CLI 并解析 XML 输出，返回与主流程完全一致的结构化相互作用字典。"""
        plip_bin = _resolve_plip_bin()
        if not plip_bin:
            return {
                "success": False,
                "error": "PLIP CLI 可执行程序未安装",
                "source": "plip",
            }

        temp_complex_path: Optional[str] = None
        temp_ligand_path: Optional[str] = None

        try:
            from rdkit import Chem

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".sdf", delete=False, encoding="utf-8"
            ) as temp_ligand:
                temp_ligand_path = temp_ligand.name
                temp_ligand.write(ligand_sdf_content)

            mol = Chem.MolFromMolFile(temp_ligand_path)
            if mol is None:
                return {
                    "success": False,
                    "error": "无法解析配体 SDF",
                    "source": "plip",
                }

            ligand_pdb_block = Chem.MolToPDBBlock(mol)
            with open(receptor_pdb_path, "r", encoding="utf-8", errors="ignore") as f:
                receptor_content = f.read()

            is_pdbqt = str(receptor_pdb_path).lower().endswith(".pdbqt")
            ad_type_to_element = {
                "C": "C", "A": "C",
                "N": "N", "NA": "N", "NS": "N",
                "O": "O", "OA": "O", "OS": "O",
                "S": "S", "SA": "S",
                "H": "H", "HD": "H", "HS": "H",
                "P": "P", "F": "F", "CL": "CL", "BR": "BR", "I": "I",
                "MG": "MG", "CA": "CA", "FE": "FE", "ZN": "ZN", "MN": "MN",
            }

            receptor_lines: List[str] = []
            for line in receptor_content.split("\n"):
                if line.startswith("END"):
                    continue
                if is_pdbqt and (line.startswith("ATOM") or line.startswith("HETATM")):
                    pdb_line = line[:66].ljust(66)
                    if len(line) >= 78:
                        ad_type = line[77:79].strip().upper()
                        element = ad_type_to_element.get(ad_type)
                        if element is None:
                            element = (
                                ad_type.capitalize()
                                if len(ad_type) == 2
                                else ad_type[:1] if ad_type else ""
                            )
                        pdb_line = pdb_line + " " * 10 + element.rjust(2)
                    receptor_lines.append(pdb_line)
                else:
                    receptor_lines.append(line)

            used_chains = {
                ln[21]
                for ln in receptor_lines
                if ln.startswith(("ATOM  ", "HETATM")) and len(ln) > 21
            }
            lig_chain = next(
                (c for c in "ZYXWVUTSRQPONMLKJIHGFEDCBA" if c not in used_chains),
                "Z",
            )
            lig_resseq, lig_icode = "   1", " "
            lig_resname = ligand_name[:3].ljust(3)
            target_site_parts = (lig_chain, lig_resname.strip(), lig_resseq.strip())

            ligand_lines: List[str] = []
            for line in ligand_pdb_block.split("\n"):
                if line.startswith("HETATM") or line.startswith("ATOM"):
                    modified = (
                        line[:17]
                        + lig_resname
                        + line[20:21]
                        + lig_chain
                        + lig_resseq
                        + lig_icode
                        + line[27:]
                    )
                    ligand_lines.append(modified)
                elif line.startswith("CONECT") or line.startswith("END"):
                    continue
                else:
                    ligand_lines.append(line)

            complex_content = (
                "\n".join(receptor_lines) + "\n" + "\n".join(ligand_lines) + "\nEND\n"
            )

            with tempfile.TemporaryDirectory(prefix="agrodock_plip_") as work_td:
                temp_complex_path = os.path.join(work_td, "complex.pdb")
                with open(temp_complex_path, "w", encoding="utf-8") as cf:
                    cf.write(complex_content)

                cmd = [
                    plip_bin,
                    "-f",
                    temp_complex_path,
                    "-x",
                    "-O",
                    "--nofixfile",
                    "-q",
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=work_td,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if proc.returncode != 0 or not (proc.stdout or "").strip():
                    return {
                        "success": False,
                        "error": f"PLIP CLI 执行失败 (rc={proc.returncode}): {(proc.stderr or '')[:240]}",
                        "source": "plip",
                    }
                root = ET.fromstring(proc.stdout)

            result: Dict[str, Any] = {
                "success": True,
                "source": "plip",
                "binding_sites": [],
                "summary": {
                    "num_hbonds": 0,
                    "num_hydrophobic": 0,
                    "num_pi_stacking": 0,
                    "num_pi_cation": 0,
                    "num_salt_bridges": 0,
                    "num_halogen_bonds": 0,
                    "num_metal_complexes": 0,
                    "num_water_bridges": 0,
                },
                "interactions": {
                    "hydrogen_bonds": [],
                    "hydrophobic_contacts": [],
                    "pi_stacking": [],
                    "pi_cation": [],
                    "salt_bridges": [],
                    "halogen_bonds": [],
                    "metal_complexes": [],
                    "water_bridges": [],
                },
            }

            def _residue_fields_xml(elem: ET.Element) -> Dict[str, Any]:
                resname = (_text(elem, "restype", "UNK") or "UNK").upper()
                resnr = _int(elem, "resnr", 0)
                chain = _text(elem, "reschain", "")
                insertion = _text(elem, "resicode", "")
                label = f"{resname}{resnr}{insertion}"
                residue_id = f"{chain}:{label}" if chain else label
                return {
                    "residue": label,
                    "residue_id": residue_id,
                    "resname": resname,
                    "resnr": resnr,
                    "chain": chain,
                    "insertion_code": insertion,
                }

            other_sites: List[str] = []
            for bs in root.findall("bindingsite"):
                ident = bs.find("identifiers")
                hetid = _text(ident, "hetid")
                ch = _text(ident, "chain")
                pos = _text(ident, "position")
                site_key = f"{hetid}:{ch}:{pos}"
                is_target = (
                    hetid.upper() == target_site_parts[1].upper()
                    and ch == target_site_parts[0]
                    and pos == target_site_parts[2]
                )
                if not is_target:
                    other_sites.append(site_key)
                    continue

                inter = bs.find("interactions")
                if inter is None:
                    result["binding_sites"].append({"ligand": site_key, "interactions": {}})
                    continue

                # Hydrogen bonds
                for hb in inter.findall("./hydrogen_bonds/hydrogen_bond"):
                    dist = round(_float(hb, "dist_d-a", _float(hb, "dist_h-a", 0.0)), 2)
                    ang = round(_float(hb, "don_angle", 0.0), 1)
                    dist_score = (
                        max(0.0, min(1.0, (3.5 - dist) / 0.5))
                        if dist > 3.0
                        else (1.0 if dist >= 2.5 else 0.8)
                    )
                    ang_score = max(0.0, min(1.0, (ang - 110.0) / 20.0)) if ang else 1.0
                    quality = round(dist_score * ang_score, 2)
                    sidechain = _bool(hb, "sidechain", True)
                    protisdon = _bool(hb, "protisdon", False)
                    donor_type = _text(hb, "donortype", "N/A") or "N/A"
                    acceptor_type = _text(hb, "acceptortype", "N/A") or "N/A"
                    result["interactions"]["hydrogen_bonds"].append({
                        "donor": donor_type,
                        "acceptor": acceptor_type,
                        "sidechain": sidechain,
                        "protisdon": protisdon,
                        "contact_region": "sidechain" if sidechain else "backbone",
                        "distance": dist,
                        "angle": ang,
                        **_residue_fields_xml(hb),
                        "quality": quality,
                    })
                    result["summary"]["num_hbonds"] += 1

                # Hydrophobic interactions
                for hc in inter.findall("./hydrophobic_interactions/hydrophobic_interaction"):
                    result["interactions"]["hydrophobic_contacts"].append({
                        **_residue_fields_xml(hc),
                        "sidechain": True,
                        "contact_region": "sidechain",
                        "distance": round(_float(hc, "dist", 0.0), 2),
                    })
                    result["summary"]["num_hydrophobic"] += 1

                # Pi-stacking
                for ps in inter.findall("./pi_stacks/pi_stack"):
                    result["interactions"]["pi_stacking"].append({
                        **_residue_fields_xml(ps),
                        "sidechain": True,
                        "contact_region": "sidechain",
                        "type": _text(ps, "type", "unknown") or "unknown",
                        "distance": round(_float(ps, "centdist", _float(ps, "dist", 0.0)), 2),
                        "angle": round(_float(ps, "angle", 0.0), 1),
                    })
                    result["summary"]["num_pi_stacking"] += 1

                # Pi-cation
                for pc in inter.findall("./pi_cation_interactions/pi_cation_interaction"):
                    result["interactions"]["pi_cation"].append({
                        **_residue_fields_xml(pc),
                        "sidechain": True,
                        "contact_region": "sidechain",
                        "distance": round(_float(pc, "dist", 0.0), 2),
                    })
                    result["summary"]["num_pi_cation"] += 1

                # Salt bridges
                for sb in inter.findall("./salt_bridges/salt_bridge"):
                    dist = round(_float(sb, "dist", 0.0), 2)
                    dist_score = (
                        max(0.0, min(1.0, (5.5 - dist) / 1.5))
                        if dist > 4.0
                        else (1.0 if dist >= 2.5 else 0.8)
                    )
                    result["interactions"]["salt_bridges"].append({
                        **_residue_fields_xml(sb),
                        "sidechain": True,
                        "contact_region": "sidechain",
                        "distance": dist,
                        "quality": round(dist_score, 2),
                    })
                    result["summary"]["num_salt_bridges"] += 1

                # Halogen bonds
                for hal in inter.findall("./halogen_bonds/halogen_bond"):
                    hal_sidechain = _bool(hal, "sidechain", True)
                    result["interactions"]["halogen_bonds"].append({
                        **_residue_fields_xml(hal),
                        "sidechain": hal_sidechain,
                        "contact_region": "sidechain" if hal_sidechain else "backbone",
                        "halogen": _text(hal, "donortype", "X") or "X",
                        "distance": round(_float(hal, "dist", 0.0), 2),
                        "angle": round(_float(hal, "don_angle", 0.0), 1),
                    })
                    result["summary"]["num_halogen_bonds"] += 1

                # Metal complexes
                for mc in inter.findall("./metal_complexes/metal_complex"):
                    result["interactions"]["metal_complexes"].append({
                        "metal": _text(mc, "metal_type", "UNK") or "UNK",
                        **_residue_fields_xml(mc),
                        "sidechain": True,
                        "contact_region": "sidechain",
                        "distance": round(_float(mc, "dist", 0.0), 2),
                        "geometry": _text(mc, "geometry", "unknown") or "unknown",
                    })
                    result["summary"]["num_metal_complexes"] += 1

                # Water bridges
                for wb in inter.findall("./water_bridges/water_bridge"):
                    result["interactions"]["water_bridges"].append({
                        **_residue_fields_xml(wb),
                        "water_idx": _int(wb, "water_idx", 0),
                        "distance_aw": round(_float(wb, "dist_a-w", 0.0), 2),
                        "distance_dw": round(_float(wb, "dist_d-w", 0.0), 2),
                    })
                    result["summary"]["num_water_bridges"] += 1

                result["binding_sites"].append({"ligand": site_key, "interactions": {}})

            binding_residues: Dict[str, List[str]] = {
                "hydrogen_bond": [],
                "hydrophobic": [],
                "pi_stacking": [],
                "pi_cation": [],
                "salt_bridge": [],
                "halogen_bond": [],
                "metal_complex": [],
                "water_bridge": [],
            }
            type_map = (
                ("hydrogen_bonds", "hydrogen_bond"),
                ("hydrophobic_contacts", "hydrophobic"),
                ("pi_stacking", "pi_stacking"),
                ("pi_cation", "pi_cation"),
                ("salt_bridges", "salt_bridge"),
                ("halogen_bonds", "halogen_bond"),
                ("metal_complexes", "metal_complex"),
                ("water_bridges", "water_bridge"),
            )
            contact_residues: List[str] = []
            seen_direct = set()
            seen_by_type: Dict[str, set] = {k: set() for k in binding_residues}
            region_flags: Dict[str, set] = {}

            for list_key, norm_key in type_map:
                for item in result["interactions"].get(list_key, []):
                    rid = item.get("residue_id") or item.get("residue") or ""
                    if not rid:
                        continue
                    if rid not in seen_by_type[norm_key]:
                        seen_by_type[norm_key].add(rid)
                        binding_residues[norm_key].append(rid)
                    if norm_key != "water_bridge":
                        if rid not in seen_direct:
                            seen_direct.add(rid)
                            contact_residues.append(rid)
                        region = item.get("contact_region") or (
                            "sidechain" if item.get("sidechain", True) else "backbone"
                        )
                        region_flags.setdefault(rid, set()).add(region)

            residue_contact_regions: Dict[str, str] = {}
            for rid, regions in region_flags.items():
                if "sidechain" in regions and "backbone" in regions:
                    residue_contact_regions[rid] = "both"
                elif "backbone" in regions and "sidechain" not in regions:
                    residue_contact_regions[rid] = "backbone_only"
                else:
                    residue_contact_regions[rid] = "sidechain"

            result["binding_residues"] = binding_residues
            result["contact_residues"] = contact_residues
            result["residue_contact_regions"] = residue_contact_regions

            total_interactions = sum(result["summary"].values())
            result["description"] = f"PLIP 检测到 {total_interactions} 个相互作用"
            result["target_ligand"] = {
                "chain": target_site_parts[0],
                "resname": target_site_parts[1],
                "resseq": target_site_parts[2],
            }
            result["target_interaction_set_found"] = bool(result["binding_sites"])
            result["other_ligand_sites"] = other_sites
            if not result["binding_sites"]:
                result["status"] = "unknown_target_not_identified"
                result["description"] = "目标配体的 interaction set 未识别；不以其它位点接触替代"

            logger.info("PLIP CLI 子进程分析完成")
            return result

        except Exception as e:
            logger.error(f"PLIP CLI 分析失败: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "source": "plip",
            }
        finally:
            if temp_ligand_path and os.path.exists(temp_ligand_path):
                try:
                    os.remove(temp_ligand_path)
                except Exception:
                    pass


def analyze_with_plip(
    receptor_pdb_path: str,
    ligand_sdf_content: str,
) -> Dict[str, Any]:
    """使用外部 PLIP CLI 分析非共价相互作用。"""
    return PLIPAnalyzer.analyze_complex(receptor_pdb_path, ligand_sdf_content)


def populate_pose_plip_summary(pose: Any, receptor_pdb_path: str) -> Dict[str, Any]:
    """Run external PLIP CLI on a single pose (dict or DockingPose) and merge interaction fields in-place."""
    if isinstance(pose, dict):
        sdf_content = pose.get("sdf_content")
        summary = pose.get("interaction_summary")
        if not isinstance(summary, dict):
            summary = {}
            pose["interaction_summary"] = summary
    else:
        sdf_content = getattr(pose, "sdf_content", None)
        summary = getattr(pose, "interaction_summary", None)
        if not isinstance(summary, dict):
            summary = {}
            setattr(pose, "interaction_summary", summary)

    if not sdf_content or not receptor_pdb_path or not Path(receptor_pdb_path).is_file():
        return summary

    plip_result = PLIPAnalyzer.analyze_complex(str(receptor_pdb_path), str(sdf_content))
    if not plip_result.get("success"):
        return summary

    plip_summary = plip_result.get("summary") or {}
    plip_interactions = plip_result.get("interactions") or {}
    summary.update({
        "source": "plip",
        "num_hbonds": plip_summary.get("num_hbonds", 0),
        "num_hydrophobic": plip_summary.get("num_hydrophobic", 0),
        "num_pi_pi": plip_summary.get("num_pi_stacking", 0),
        "num_pi_cation": plip_summary.get("num_pi_cation", 0),
        "num_salt_bridges": plip_summary.get("num_salt_bridges", 0),
        "num_halogen_bonds": plip_summary.get("num_halogen_bonds", 0),
        "num_water_bridges": plip_summary.get("num_water_bridges", 0),
        "num_metal_complexes": plip_summary.get("num_metal_complexes", 0),
        "description": plip_result.get("description", ""),
        "binding_residues": plip_result.get("binding_residues") or {},
        "contact_residues": plip_result.get("contact_residues") or [],
        "residue_contact_regions": plip_result.get("residue_contact_regions") or {},
        "hydrogen_bonds": plip_interactions.get("hydrogen_bonds", []),
        "hydrophobic_contacts": plip_interactions.get("hydrophobic_contacts", []),
        "pi_stacking": plip_interactions.get("pi_stacking", []),
        "pi_cation": plip_interactions.get("pi_cation", []),
        "salt_bridges": plip_interactions.get("salt_bridges", []),
        "water_bridges": plip_interactions.get("water_bridges", []),
        "halogen_bonds": plip_interactions.get("halogen_bonds", []),
        "metal_complexes": plip_interactions.get("metal_complexes", []),
    })
    return summary
