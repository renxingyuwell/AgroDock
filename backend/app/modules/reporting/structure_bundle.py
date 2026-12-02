"""Scientifically explicit structure exports for a finalized docking Top-1 pose.

The structure shown to a user, used by the final evidence gate, and written to a
download must be the same object.  This module therefore accepts one explicit
pose instead of independently re-ranking a result during export.

PDB is used for broad visualisation compatibility.  Ligand bond orders,
stereochemistry, formal charge and the retained microstate are preserved in the
companion SDF because PDB cannot represent them reliably.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple


_PDB_COORD_RECORDS = {"ATOM", "HETATM"}
_PDB_TRAILER_RECORDS = {"END", "ENDMDL", "MASTER"}
_PDBQT_CONTROL_PREFIXES = (
    "MODEL", "ENDMDL", "ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF",
)


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def pose_coordinate_digest(pose: Any) -> str:
    """Return a stable digest for the selected pose coordinates and chemistry."""
    payload = (_get(pose, "sdf_content") or _get(pose, "pdbqt_content") or "").encode(
        "utf-8", errors="replace"
    )
    ligand_digest = hashlib.sha256(payload).hexdigest()
    receptor = (_get(pose, 'interaction_summary') or {}).get('receptor_conformation') or {}
    if receptor.get('mode') == 'flexible':
        return hashlib.sha256(json.dumps([ligand_digest, receptor.get('pdb_sha256'),
                                          receptor.get('pose_pdbqt_sha256')]).encode()).hexdigest()
    return ligand_digest


def _element_from_atom_name(atom_name: str) -> str:
    letters = re.sub(r"[^A-Za-z]", "", atom_name or "")
    if not letters:
        return "C"
    two = letters[:2].title()
    if two in {"Cl", "Br", "Si", "Se", "Na", "Mg", "Ca", "Zn", "Fe", "Mn", "Cu"}:
        return two.upper()
    return letters[0].upper()


def _ligand_pdb_lines_from_sdf(sdf_content: str) -> Iterable[str]:
    try:
        from rdkit import Chem
    except ImportError as exc:  # pragma: no cover - production dependency
        raise RuntimeError("RDKit 不可用，无法从 SDF 生成复合体 PDB") from exc

    mol = Chem.MolFromMolBlock(str(sdf_content or ""), removeHs=False, sanitize=True)
    if mol is None:
        raise ValueError("TOP1 SDF 无法解析")
    if mol.GetNumConformers() == 0:
        raise ValueError("TOP1 SDF 不包含三维坐标")
    for line in Chem.MolToPDBBlock(mol).splitlines():
        if line[0:6].strip() in _PDB_COORD_RECORDS:
            yield line


def _ligand_pdb_lines_from_pdbqt(pdbqt_content: str) -> Iterable[str]:
    from app.modules.preparation.flexible_receptor import ligand_only_pdbqt
    for line in ligand_only_pdbqt(str(pdbqt_content or "")).splitlines():
        if line.startswith(_PDBQT_CONTROL_PREFIXES):
            continue
        if line[0:6].strip() in _PDB_COORD_RECORDS:
            if re.fullmatch(r'G\d+', line.split()[-1]):
                continue
            yield line


def _choose_ligand_chain(receptor_pdb: str) -> str:
    used = {
        line[21:22]
        for line in receptor_pdb.splitlines()
        if line[0:6].strip() in _PDB_COORD_RECORDS and len(line) >= 22
    }
    for candidate in ("Z", "Y", "X", "L", "Q"):
        if candidate not in used:
            return candidate
    raise ValueError("受体已占用全部候选 PDB 链标识，无法安全分配配体链")


def _max_atom_serial(receptor_pdb: str) -> int:
    serials = []
    for line in receptor_pdb.splitlines():
        if line[0:6].strip() not in _PDB_COORD_RECORDS:
            continue
        try:
            serials.append(int(line[6:11]))
        except (ValueError, IndexError):
            continue
    return max(serials, default=0)


def _format_ligand_record(
    raw_line: str,
    *,
    serial: int,
    chain_id: str,
    residue_number: int = 1,
) -> str:
    try:
        atom_name = raw_line[12:16].strip() or f"C{serial}"
        x = float(raw_line[30:38])
        y = float(raw_line[38:46])
        z = float(raw_line[46:54])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"无法解析 TOP1 配体坐标行: {raw_line!r}") from exc
    element = raw_line[76:78].strip() if len(raw_line) >= 78 else ""
    element = element or _element_from_atom_name(atom_name)
    # A ligand atom name is limited to four columns in PDB.  Right alignment is
    # adequate here because the authoritative ligand chemistry remains in SDF.
    return (
        f"HETATM{serial:5d} {atom_name[:4]:>4s} LIG {chain_id:1s}{residue_number:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {element[:2]:>2s}  "
    )


def build_top1_complex_pdb(
    receptor_pdb: str,
    pose: Any,
    *,
    task_id: Optional[str] = None,
) -> str:
    """Combine the prepared receptor and one explicit ligand pose.

    The receptor coordinate records are not transformed.  Ligand coordinates
    come from the selected pose SDF (preferred) or PDBQT and are assigned a new
    chain/residue identity to avoid accidental polymer interpretation.
    """
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor
    pose_receptor = resolve_pose_receptor(pose)
    if pose_receptor:
        receptor_pdb = Path(pose_receptor).read_text()
    if not str(receptor_pdb or "").strip():
        raise ValueError("缺少 prepared receptor PDB，不能生成复合体")

    sdf_content = _get(pose, "sdf_content")
    pdbqt_content = _get(pose, "pdbqt_content")
    ligand_lines = []
    ligand_source = ""
    if sdf_content:
        try:
            ligand_lines = list(_ligand_pdb_lines_from_sdf(sdf_content))
            ligand_source = "top1_sdf"
        except (ValueError, RuntimeError):
            if not pdbqt_content:
                raise
    if not ligand_lines and pdbqt_content:
        ligand_lines = list(_ligand_pdb_lines_from_pdbqt(pdbqt_content))
        ligand_source = "top1_pdbqt_fallback"
    if not ligand_lines and not (sdf_content or pdbqt_content):
        raise ValueError("TOP1 不包含 SDF 或 PDBQT 坐标")
    if not ligand_lines:
        raise ValueError("TOP1 配体没有可导出的坐标原子")

    receptor_lines = []
    for line in str(receptor_pdb).splitlines():
        record = line[0:6].strip()
        if record in _PDB_TRAILER_RECORDS or record == "CONECT":
            continue
        receptor_lines.append(line)

    chain_id = _choose_ligand_chain(receptor_pdb)
    start_serial = _max_atom_serial(receptor_pdb) + 1
    if start_serial + len(ligand_lines) > 99999:
        raise ValueError("复合体原子数超过传统 PDB serial 上限；需要 mmCIF 导出")

    digest = pose_coordinate_digest(pose)
    remarks = [
        "REMARK 950 AGRODOCK TOP1 COMPLEX EXPORT",
        f"REMARK 950 TASK_ID {task_id or 'unknown'}",
        f"REMARK 950 FINAL_RANK {_get(pose, 'mode', 1)}",
        f"REMARK 950 POSE_SHA256 {digest}",
        f"REMARK 950 LIGAND_COORDINATE_SOURCE {ligand_source}",
        "REMARK 950 LIGAND BOND ORDER/STEREOCHEMISTRY: SEE COMPANION SDF",
    ]
    formatted_ligand = [
        _format_ligand_record(line, serial=start_serial + index, chain_id=chain_id)
        for index, line in enumerate(ligand_lines)
    ]
    return "\n".join(remarks + receptor_lines + ["TER"] + formatted_ligand + ["TER", "END", ""])


def build_top1_provenance(
    *,
    task_id: str,
    pose: Any,
    receptor_path: str,
    config: Optional[Dict[str, Any]] = None,
    receptor_manifest: Optional[Dict[str, Any]] = None,
    evidence_readiness: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    summary = _get(pose, "interaction_summary", {}) or {}
    return {
        "schema_version": "1.1",
        "task_id": task_id,
        "selection": "finalized_result_poses_index_0",
        "final_rank": int(_get(pose, "mode", 1) or 1),
        "pose_sha256": pose_coordinate_digest(pose),
        "protocol_score": _get(pose, "affinity"),
        "protocol_score_is_experimental_delta_g": False,
        "prepared_receptor_path": str(receptor_path),
        "receptor_conformation": summary.get("receptor_conformation"),
        "separate_flex_output": summary.get("separate_flex_output"),
        "ligand_microstate": summary.get("ligand_microstate"),
        "pre_final_rank_mode": summary.get("pre_final_rank_mode"),
        "crossval_orig_mode": summary.get("crossval_orig_mode"),
        "docking_config": config or {},
        "receptor_preparation_manifest": receptor_manifest or {},
        "evidence_readiness": evidence_readiness or {},
    }


def build_top1_validation_bundle(
    *,
    task_id: str,
    receptor_pdb: str,
    receptor_path: str,
    pose: Any,
    config: Optional[Dict[str, Any]] = None,
    receptor_manifest: Optional[Dict[str, Any]] = None,
    evidence_readiness: Optional[Dict[str, Any]] = None,
    mutagenesis_plan: Optional[Dict[str, Any]] = None,
    all_poses_sdf: Optional[str] = None,
    report_files: Optional[Iterable[Tuple[str, Path]]] = None,
) -> bytes:
    """Create a self-describing, mutation-validation-oriented ZIP package."""
    from app.modules.preparation.flexible_receptor import resolve_pose_receptor
    pose_receptor = resolve_pose_receptor(pose)
    if pose_receptor:
        receptor_path = pose_receptor
        receptor_pdb = Path(pose_receptor).read_text()
    complex_pdb = build_top1_complex_pdb(receptor_pdb, pose, task_id=task_id)
    provenance = build_top1_provenance(
        task_id=task_id,
        pose=pose,
        receptor_path=receptor_path,
        config=config,
        receptor_manifest=receptor_manifest,
        evidence_readiness=evidence_readiness,
    )
    provenance["prepared_receptor_sha256"] = hashlib.sha256(
        receptor_pdb.encode("utf-8", errors="replace")
    ).hexdigest()
    provenance["top1_complex_sha256"] = hashlib.sha256(
        complex_pdb.encode("utf-8", errors="replace")
    ).hexdigest()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        written_names = set()
        archive.writestr("top1_complex.pdb", complex_pdb)
        written_names.add("top1_complex.pdb")
        archive.writestr("top1_receptor_prepared.pdb", receptor_pdb)
        written_names.add("top1_receptor_prepared.pdb")
        receptor_conformation = (_get(pose, 'interaction_summary') or {}).get('receptor_conformation') or {}
        if receptor_conformation.get('mode') == 'flexible':
            from app.modules.preparation.flexible_receptor import _read_artifact
            preparation = receptor_conformation.get('preparation') or {}
            for role, artifact in preparation.get('artifacts', {}).items():
                suffix = Path(artifact['path']).suffix
                name = f'receptor_preparation/{role}{suffix}'
                archive.writestr(name, _read_artifact(artifact))
                written_names.add(name)
            archive.writestr('receptor_preparation/manifest.json', json.dumps(preparation, indent=2))
            written_names.add('receptor_preparation/manifest.json')
            separate = (_get(pose, 'interaction_summary') or {}).get('separate_flex_output')
            if separate:
                archive.writestr('receptor_preparation/raw_flexible_output.pdb', _read_artifact(separate))
                written_names.add('receptor_preparation/raw_flexible_output.pdb')
        if _get(pose, "sdf_content"):
            sdf = str(_get(pose, "sdf_content")).rstrip()
            archive.writestr("top1_ligand.sdf", sdf + ("\n" if sdf.endswith("$$$$") else "\n$$$$\n"))
            written_names.add("top1_ligand.sdf")
        if _get(pose, "pdbqt_content"):
            archive.writestr("top1_ligand.pdbqt", _get(pose, "pdbqt_content"))
            written_names.add("top1_ligand.pdbqt")
        archive.writestr(
            "provenance.json", json.dumps(provenance, ensure_ascii=False, indent=2, default=str)
        )
        archive.writestr(
            "evidence_readiness.json",
            json.dumps(evidence_readiness or {}, ensure_ascii=False, indent=2, default=str),
        )
        archive.writestr(
            "mutagenesis_plan.json",
            json.dumps(mutagenesis_plan or {}, ensure_ascii=False, indent=2, default=str),
        )
        if all_poses_sdf:
            archive.writestr("all_ranked_poses.sdf", all_poses_sdf)
        for arcname, path in report_files or []:
            if arcname not in written_names and path.exists() and path.is_file():
                archive.write(path, arcname=arcname)
                written_names.add(arcname)
    return buffer.getvalue()


def build_pymol_script(
    *,
    receptor_file: Optional[str] = None,
    ligand_file: Optional[str] = None,
    complex_file: Optional[str] = None,
    receptor_pdb_inline: Optional[str] = None,
    ligand_sdf_inline: Optional[str] = None,
    binding_residues: Optional[List[str]] = None,
    hbond_residues: Optional[List[str]] = None,
    metal_residues: Optional[List[str]] = None,
    task_id: str = "agrodock",
) -> str:
    """生成出版级 PyMOL 可视化脚本 (.pml)。支持相对文件加载或内嵌单文件即开即用。"""
    import re as _re

    def _parse_res_sele(res_tokens: Optional[List[str]]) -> str:
        parts: List[str] = []
        for tok in (res_tokens or []):
            s = str(tok or "").strip()
            if not s:
                continue
            m = _re.match(r"^(?:([A-Za-z0-9]):)?[A-Za-z]{0,4}(\d+)[A-Za-z]?$", s)
            if not m:
                m = _re.search(r"(?:([A-Za-z0-9]):)?[A-Za-z]+(\d+)", s)
            if not m:
                continue
            chain_ch = (m.group(1) or "").strip()
            resi_num = m.group(2)
            if chain_ch:
                parts.append(f"(chain {chain_ch} and resi {resi_num})")
            else:
                parts.append(f"resi {resi_num}")
        return " or ".join(dict.fromkeys(parts))

    lines: List[str] = [
        "# AgroDock Publication-Ready PyMOL Session Script",
        f"# Task ID: {task_id}",
        "reinitialize",
        "bg_color white",
        "set ray_opaque_background, 1",
        "set cartoon_fancy_helices, 1",
        "set cartoon_smooth_loops, 1",
        "set stick_radius, 0.22",
        "set dash_gap, 0.25",
        "set dash_radius, 0.08",
        "set label_size, 14",
        "set label_color, gray20",
        "set antialias, 2",
        "",
    ]

    if receptor_pdb_inline and ligand_sdf_inline:
        rec_b64 = receptor_pdb_inline.replace('"""', "'''")
        lig_b64 = ligand_sdf_inline.replace('"""', "'''")
        lines.extend([
            "python",
            "from pymol import cmd",
            f'_rec_pdb = """{rec_b64}"""',
            f'_lig_sdf = """{lig_b64}"""',
            'cmd.read_pdbstr(_rec_pdb, "receptor")',
            'cmd.read_molstr(_lig_sdf, "ligand", format="sdf")',
            "python end",
        ])
    elif receptor_file and ligand_file:
        lines.extend([
            f"load {receptor_file}, receptor",
            f"load {ligand_file}, ligand",
        ])
    elif complex_file:
        lines.extend([
            f"load {complex_file}, complex",
            "extract ligand, complex and (resn LIG or resn UNK)",
            "set_name complex, receptor",
        ])
    else:
        lines.append("# No coordinates provided")

    lines.extend([
        "",
        "# Receptor & Ligand Styling (AgroDock PAL_UNIFIED Palette)",
        "hide everything",
        "show cartoon, receptor",
        "color slate, receptor",
        "set cartoon_transparency, 0.22, receptor",
        "select metals, receptor and (elem FE+ZN+MG+MN+CA+CU)",
        "show spheres, metals",
        "set sphere_scale, 0.55, metals",
        "color firebrick, metals",
        "show sticks, ligand",
        "color warmpink, ligand and elem C",
        "util.cnc ligand",
        "set stick_color, warmpink, ligand",
        "",
        "# Binding Pocket & Non-Covalent Interactions",
        "select pocket_zone, byres (receptor within 4.5 of ligand)",
        "show sticks, pocket_zone and not hydro",
        "color tv_blue, pocket_zone and elem C",
        "util.cnc pocket_zone",
        "distance hbonds, (ligand and (elem N or elem O or elem F)), (receptor and (elem N or elem O)), 3.6, mode=2",
        "color marine, hbonds",
        "hide labels, hbonds",
        "distance metal_coord, metals, (ligand and (elem N or elem O or elem S)), 2.8",
        "color firebrick, metal_coord",
        "hide labels, metal_coord",
    ])

    all_res_sele = _parse_res_sele(binding_residues)
    if all_res_sele:
        lines.extend([
            f"select key_residues, receptor and ({all_res_sele})",
            "show sticks, key_residues and not hydro",
            "label key_residues and name CA, '%s%s' % (resn, resi)",
        ])
    hb_sele = _parse_res_sele(hbond_residues)
    if hb_sele:
        lines.extend([
            f"select hbond_residues, receptor and ({hb_sele})",
            "color density, hbond_residues and elem C",
            "util.cnc hbond_residues",
        ])
    if metal_residues:
        mt_sele = _parse_res_sele(metal_residues)
        if mt_sele:
            lines.append(f"select metal_residues, receptor and ({mt_sele})")

    lines.extend([
        "",
        "orient ligand",
        "zoom ligand, 8.0",
        "deselect",
        "",
    ])
    return "\n".join(lines)

