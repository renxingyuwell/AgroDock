"""Holo-First 全息共折叠与局部诱导契合对接引擎。

面向无真实晶体结构、缺失内源辅因子或存在多亚基协同塑形的靶标体系：
1. 自动探测源 PDB 是否缺失典型双组氨酸血红素（bL/bH）配位腔并推荐/接纳辅因子 CCD 列表；
2. 借助本地离线 Boltz-2 对蛋白模板 + 缺失辅因子 + 配体 SMILES 执行联合全柔性共折叠；
3. 对回齐后的复合体执行 GNINA --local_only --minimize 精修、可选 OpenMM CUDA 短程退火 IFD、
   PoseBusters 物理校验、PLIP 互作解析及晶体极性网络评估，直接融入标准研究交付与定点突变闭环。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem

from app.modules.analysis.openmm_ifd_refiner import run_openmm_ifd_refinement
from app.modules.analysis.physical_validation import validate_poses
from app.modules.analysis.plip_analyzer import PLIPAnalyzer
from app.modules.analysis.pose_metrics import mol_from_sdf as _mfs_fr, receptor_frame_rmsd_mols as _rfrm_fr
from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
from app.modules.preparation.pdb_hygiene_cofold import sanitize_pdb_for_cofold
from app.modules.preparation.state_identity import chemical_state_id
from app.modules.preparation.structure_templates import prepare_boltz_templates
from app.services.boltz_docking import (
    BACKEND,
    align_to_source,
    prepare_chain_msas,
    protein_assembly_input,
    protein_input,
    sha,
)
from app.services.docking_service import DockingConfig, DockingPose
from app.services.native_baseline import (
    GNINA_BIN,
    GNINA_LIB,
    _sha_text,
    parse_native_record,
    split_native_records,
)

_HEME_RESNAMES = frozenset({"HEM", "HEC", "HEA", "HEB"})
_METAL_RESNAMES = frozenset({"ZN", "MG", "MN", "FE", "CA", "CO", "CU", "NI", "FES", "SF4", "F3S"})
_FLAVIN_NAD_RESNAMES = frozenset({"FAD", "FMN", "NAD", "NAP", "NDP", "NAI"})
_AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}


def inspect_missing_cofactor_microenvironments(receptor_pdb_path: str | Path) -> Dict[str, Any]:
    """通用三维化学微环境模板扫描器：识别裸蛋白结构中可能缺失的关键辅因子与模型特征。

    扫描三类通用生物物理微环境：
    1. 跨螺旋双组氨酸配位腔 (b-type Heme -> HEM)；
    2. 四面体 Cys/His/Asp/Glu 向心催化配位笼 (催化锌 -> ZN)；
    3. 折叠空间 GxGxxG 磷酸环邻接酸性双齿基序 (Rossmann 核苷酸口袋提示 -> FAD/NAD)。
    同时检测 B-factor 分布特征以判断是否为 AlphaFold/Boltz 预测模型。
    """
    path = Path(receptor_pdb_path)
    if not path.is_file():
        return {
            "auto_cofactors": [],
            "advisory_cofactors": [],
            "signals": [],
            "is_predicted_like": False,
            "mean_bfactor": None,
        }

    present_het: set[str] = set()
    his_nitrogens: Dict[str, Dict[int, List[np.ndarray]]] = {}
    metal_ligands: List[Tuple[str, int, str, np.ndarray]] = []
    chain_ca: Dict[str, List[Tuple[int, str, np.ndarray]]] = {}
    acid_oxygens: List[Tuple[str, int, np.ndarray]] = []
    bfactors: List[float] = []

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("HETATM") and len(line) >= 20:
            rname = line[17:20].strip().upper()
            present_het.add(rname)
        elif line.startswith("ATOM  ") and len(line) >= 54:
            resname = line[17:20].strip().upper()
            aname = line[12:16].strip().upper()
            chain = line[21].strip() or "A"
            try:
                resnr = int(line[22:26].strip())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            except ValueError:
                continue
            if len(line) >= 66:
                try:
                    bfactors.append(float(line[60:66]))
                except ValueError:
                    pass
            if aname == "CA":
                aa1 = _AA3TO1.get(resname, "X")
                chain_ca.setdefault(chain, []).append((resnr, aa1, xyz))
            if resname in ("HIS", "HID", "HIE", "HIP") and aname in ("ND1", "NE2"):
                his_nitrogens.setdefault(chain, {}).setdefault(resnr, []).append(xyz)
                metal_ligands.append((chain, resnr, "HIS", xyz))
            elif resname == "CYS" and aname == "SG":
                metal_ligands.append((chain, resnr, "CYS", xyz))
            elif resname in ("ASP", "GLU") and aname in ("OD1", "OD2", "OE1", "OE2"):
                metal_ligands.append((chain, resnr, resname, xyz))
                acid_oxygens.append((chain, resnr, xyz))

    auto_cofactors: List[str] = []
    advisory_cofactors: List[str] = []
    signals: List[Dict[str, Any]] = []

    _non_heme_catalytic_cofactors = frozenset({"FAD", "FMN", "TDP", "TPP", "NAD", "NAP", "NDP", "PLP", "THP"})
    # 1. 双组氨酸跨螺旋轴向配位腔 -> HEM（若受体已携带血红素、非血红素催化辅因子或真实催化金属如 CO/ZN/FE 则跳过以免误报）
    if not (present_het & _HEME_RESNAMES) and not (present_het & _non_heme_catalytic_cofactors) and not (present_het & _METAL_RESNAMES):
        heme_centers: List[np.ndarray] = []
        for chain, res_map in his_nitrogens.items():
            res_nums = sorted(res_map.keys())
            for i, r1 in enumerate(res_nums):
                for r2 in res_nums[i + 1 :]:
                    if abs(r2 - r1) < 40:
                        continue
                    for p1 in res_map[r1]:
                        for p2 in res_map[r2]:
                            d = float(np.linalg.norm(p1 - p2))
                            if 3.6 <= d <= 5.0:
                                mid = 0.5 * (p1 + p2)
                                if all(float(np.linalg.norm(mid - c)) > 8.0 for c in heme_centers):
                                    heme_centers.append(mid)
                                break
        if heme_centers:
            n_h = min(2, len(heme_centers))
            auto_cofactors.extend(["HEM"] * n_h)
            signals.append({
                "ccd": "HEM",
                "count": n_h,
                "mode": "auto_cofold",
                "basis": f"bis_his_axial_cavity (count={n_h}, dist=3.2-5.8A)",
            })

    # 2. 催化锌四面体 Cys/His 配位笼 -> ZN（仅当无已存在金属时）
    if not (present_het & _METAL_RESNAMES) and len(metal_ligands) >= 3:
        m_pts = np.asarray([m[3] for m in metal_ligands], dtype=float)
        zn_centers: List[np.ndarray] = []
        seen_res_groups: set[frozenset[Tuple[str, int]]] = set()
        for i, m in enumerate(metal_ligands):
            dists = np.linalg.norm(m_pts - m[3][None, :], axis=1)
            near = [j for j in np.where((dists >= 2.2) & (dists <= 4.6))[0]]
            cluster_res: Dict[Tuple[str, int], Tuple[str, np.ndarray]] = {(m[0], m[1]): (m[2], m[3])}
            for j in near:
                rk = (metal_ligands[j][0], metal_ligands[j][1])
                if rk not in cluster_res:
                    cluster_res[rk] = (metal_ligands[j][2], metal_ligands[j][3])
            if len(cluster_res) < 3:
                continue
            # 要求至少包含 2 个 CYS 或 HIS 强配位供体，以防止普通表面盐桥误判为锌位点
            n_cys_his = sum(1 for rn, _ in cluster_res.values() if rn in ("CYS", "HIS"))
            if n_cys_his < 2:
                continue
            group_key = frozenset(cluster_res.keys())
            if group_key in seen_res_groups:
                continue
            pts_grp = np.asarray([v[1] for v in cluster_res.values()], dtype=float)
            center = pts_grp.mean(axis=0)
            radii = np.linalg.norm(pts_grp - center[None, :], axis=1)
            if float(np.max(radii)) <= 3.1 and float(np.min(radii)) >= 1.5:
                if all(float(np.linalg.norm(center - zc)) > 8.0 for zc in zn_centers):
                    seen_res_groups.add(group_key)
                    zn_centers.append(center)
        if zn_centers and "HEM" not in auto_cofactors:
            auto_cofactors.append("ZN")
            signals.append({
                "ccd": "ZN",
                "count": 1,
                "mode": "auto_cofold",
                "basis": "tetrahedral_cys_his_coordination_cage",
            })

    # 3. Rossmann 折叠 GxGxxG + 空间邻近酸性残基 -> 提示可能缺失 FAD/NAD
    if not (present_het & _FLAVIN_NAD_RESNAMES):
        import re
        rossmann_hits = 0
        acid_arr = np.asarray([a[2] for a in acid_oxygens], dtype=float) if acid_oxygens else np.zeros((0, 3))
        for chain, calist in chain_ca.items():
            calist.sort(key=lambda x: x[0])
            seq = "".join(aa for _, aa, _ in calist)
            for match in re.finditer(r"G.G..[GA]", seq):
                s_idx = match.start()
                loop_xyz = calist[s_idx][2]
                if len(acid_arr) > 0:
                    d_acid = np.linalg.norm(acid_arr - loop_xyz[None, :], axis=1)
                    if float(np.min(d_acid)) <= 12.0:
                        rossmann_hits += 1
        if rossmann_hits > 0:
            advisory_cofactors.extend(["NAD", "FAD"])
            signals.append({
                "ccd": "NAD/FAD",
                "count": rossmann_hits,
                "mode": "advisory",
                "basis": f"rossmann_gxgxxg_motif_with_acid_anchor (hits={rossmann_hits})",
            })

    mean_bf = round(float(np.mean(bfactors)), 2) if bfactors else None
    is_pred_like = bool(mean_bf is not None and mean_bf >= 55.0)
    return {
        "auto_cofactors": auto_cofactors,
        "advisory_cofactors": advisory_cofactors,
        "present_heterogens": sorted(present_het),
        "signals": signals,
        "is_predicted_like": is_pred_like,
        "mean_bfactor": mean_bf,
    }


def detect_missing_cofactor_ccds(receptor_pdb_path: str | Path) -> List[str]:
    """返回可自动补全共折叠的高置信缺失辅因子 CCD 列表（HEM/ZN 等）。"""
    info = inspect_missing_cofactor_microenvironments(receptor_pdb_path)
    return list(info.get("auto_cofactors") or [])


def _gnina_local_eval(receptor_pdb: Path, ligand_sdf: Path, out_sdf: Path, *, minimize: bool = True) -> Optional[Dict[str, Any]]:
    """对已对齐复合体执行 GNINA --local_only --minimize 或 --score_only 打分。"""
    gnina_bin = os.environ.get("AGRODOCK_GNINA_BIN", str(GNINA_BIN))
    env = dict(os.environ, LD_LIBRARY_PATH=GNINA_LIB)
    if minimize:
        cmd = [
            gnina_bin, "--receptor", str(receptor_pdb), "--ligand", str(ligand_sdf),
            "--local_only", "--minimize", "--scoring", "vinardo", "--cnn_scoring", "rescore",
            "--out", str(out_sdf),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not out_sdf.is_file():
            return None
        chunks = split_native_records(out_sdf.read_text(errors="replace"))
        if not chunks:
            return None
        mol, props, _, err = parse_native_record(chunks[0])
        if mol is None or err:
            return None
        sdf_block = Chem.MolToMolBlock(mol)
        if not sdf_block.strip().endswith("$$$$"):
            sdf_block = sdf_block.rstrip() + "\n$$$$\n"
        return {
            "sdf_block": sdf_block,
            "affinity": float(props["minimizedAffinity"]) if props.get("minimizedAffinity") is not None else None,
            "cnn_score": float(props["CNNscore"]) if props.get("CNNscore") is not None else None,
            "cnn_affinity": float(props["CNNaffinity"]) if props.get("CNNaffinity") is not None else None,
        }

    cmd = [
        gnina_bin, "--receptor", str(receptor_pdb), "--ligand", str(ligand_sdf),
        "--score_only", "--scoring", "vinardo", "--cnn_scoring", "rescore",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return None
    out = {}
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("Affinity:"):
            try:
                out["affinity"] = float(s.split()[1])
            except Exception:
                pass
        elif s.startswith("CNNscore:"):
            try:
                out["cnn_score"] = float(s.split()[1])
            except Exception:
                pass
        elif s.startswith("CNNaffinity:"):
            try:
                out["cnn_affinity"] = float(s.split()[1])
            except Exception:
                pass
    return out if out else None


def _predict_p2rank_pockets_cached(rec_path: Path, threads: int = 2) -> List[Dict[str, Any]]:
    """按受体文件 SHA256 原子缓存并返回 P2Rank 口袋预测列表，避免重复扫描同一受体。"""
    from app.services.p2rank_service import P2RankService

    cache_dir = Path(os.environ.get("AGRODOCK_CACHE_DIR") or "/tmp/agrodock_target_cache") / "p2rank"
    rec_sha = ""
    cache_file: Optional[Path] = None
    try:
        rec_sha = hashlib.sha256(rec_path.read_bytes()).hexdigest()[:24]
        cache_file = cache_dir / f"{rec_sha}.json"
        if cache_file.is_file():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            cached = payload.get("pockets")
            if isinstance(cached, list):
                return cached
    except Exception:
        cache_file = None

    with tempfile.TemporaryDirectory(prefix="p2rank_anchor_") as td_p2:
        res_p2 = P2RankService.predict_pockets(str(rec_path), output_dir=td_p2, threads=threads) or {}
    pockets = res_p2.get("pockets") or []
    if cache_file is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_dir / f".{rec_sha}.{os.getpid()}.tmp"
            tmp_file.write_text(
                json.dumps({"schema": "p2rank-cache-v1", "receptor_sha256": rec_sha, "pockets": pockets}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_file, cache_file)
        except Exception:
            pass
    return pockets


def detect_pocket_anchor_contacts(
    receptor_pdb_path: str | Path,
    proteins: List[Dict[str, Any]],
    mapping: Dict[Any, Any],
    *,
    pocket_center: Optional[Sequence[float]] = None,
    auto_p2rank: bool = False,
    pocket_rank: int = 1,
    min_p2rank_probability: float = 0.45,
    min_fpocket_score: float = 0.35,
    radius_A: float = 7.5,
    max_contacts: int = 12,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    """根据显式口袋中心或 P2Rank 自动探测高置信第 pocket_rank 个活性腔，提取 Boltz-2 1-based 口袋软锚定残基列表。

    严格仅使用输入蛋白受体，不读取任何晶体配体参考坐标；若 P2Rank 最高概率低于 min_p2rank_probability，
    直接阻断软锚定（不退化到低分假腔），避免把全息共折叠误导至错误浅凹陷。
    """
    rec_path = Path(receptor_pdb_path)
    rk_idx = max(1, int(pocket_rank))
    meta: Dict[str, Any] = {
        "source": "none",
        "pocket_rank": rk_idx,
        "center": None,
        "n_contacts": 0,
        "p2rank_pockets_summary": [],
    }
    center_xyz: Optional[np.ndarray] = None

    p2rank_direct_res: List[Tuple[str, int]] = []
    if pocket_center is not None and len(pocket_center) == 3:
        center_xyz = np.asarray([float(v) for v in pocket_center], dtype=float)
        meta["source"] = "explicit_pocket_center"
    elif auto_p2rank:
        pockets: List[Dict[str, Any]] = []
        p2rank_ran_clean = False
        try:
            pockets = _predict_p2rank_pockets_cached(rec_path, threads=2)
            p2rank_ran_clean = True
            meta["p2rank_pockets_summary"] = [
                {
                    "rank": i + 1,
                    "score": p.get("score"),
                    "probability": p.get("probability"),
                    "center": [p.get("center_x"), p.get("center_y"), p.get("center_z")],
                }
                for i, p in enumerate(pockets[:3])
            ]
            if len(pockets) >= rk_idx:
                top_p = pockets[rk_idx - 1]
                prob = float(top_p.get("probability") or 0.0)
                meta["p2rank_score"] = top_p.get("score")
                meta["p2rank_probability"] = prob
                if prob < float(min_p2rank_probability):
                    meta["source"] = f"p2rank_rank{rk_idx}_below_min_prob"
                    return [], meta
                cx, cy, cz = top_p.get("center_x"), top_p.get("center_y"), top_p.get("center_z")
                if cx is not None and cy is not None and cz is not None:
                    center_xyz = np.asarray([float(cx), float(cy), float(cz)], dtype=float)
                    meta["source"] = f"p2rank_top{rk_idx}"
                ev_res = ((top_p.get("residue_evidence") or {}).get("residues") or [])
                for er in ev_res:
                    try:
                        p2rank_direct_res.append((str(er.get("chain") or "A").strip(), int(er.get("label"))))
                    except Exception:
                        continue
            elif pockets and rk_idx > len(pockets):
                meta["source"] = f"p2rank_rank{rk_idx}_missing"
                return [], meta
        except Exception as exc:
            meta["p2rank_error"] = str(exc)[:120]

        if center_xyz is None and (not pockets) and rk_idx == 1:
            try:
                from app.services.fpocket_service import FpocketService
                res_fp = FpocketService.predict_pockets(str(rec_path)) or {}
                fp_pockets = res_fp.get("pockets") or []
                if fp_pockets:
                    top_fp = fp_pockets[0]
                    fp_score = float(top_fp.get("score") or 0.0)
                    meta["fpocket_score"] = top_fp.get("score")
                    if fp_score < float(min_fpocket_score):
                        meta["source"] = "fpocket_below_min_score"
                        return [], meta
                    cx, cy, cz = top_fp.get("center_x"), top_fp.get("center_y"), top_fp.get("center_z")
                    if cx is not None and cy is not None and cz is not None:
                        center_xyz = np.asarray([float(cx), float(cy), float(cz)], dtype=float)
                        meta["source"] = "fpocket_top1_fallback"
            except Exception as exc:
                meta["fpocket_error"] = str(exc)[:120]
        elif center_xyz is None and p2rank_ran_clean and not pockets:
            meta["source"] = "p2rank_no_pockets"

    if center_xyz is None:
        return [], meta

    meta["center"] = [round(float(v), 3) for v in center_xyz]

    # 构建 (source_chain, source_resnum) -> (prediction_chain, 1-based seq_index) 映射
    src_to_pred: Dict[Tuple[str, int], Tuple[str, int]] = {}
    if isinstance(mapping, dict):
        # 单链 protein_input 返回 {seq_idx_1based: (chain, resnum, icode)} 或 {pred_chain: ...}
        first_val = next(iter(mapping.values()), None)
        if len(proteins) == 1 and isinstance(first_val, (tuple, list)):
            p_ch = proteins[0]["prediction_chain"]
            for k, v in mapping.items():
                try:
                    seq_i = int(k)
                    s_ch = str(v[0]).strip() if len(v) >= 2 else proteins[0]["source_chain"]
                    s_rn = int(v[1]) if len(v) >= 2 else int(v[0])
                    src_to_pred[(s_ch, s_rn)] = (p_ch, seq_i)
                except Exception:
                    continue
        elif isinstance(first_val, dict):
            for p_ch, sub in mapping.items():
                if not isinstance(sub, dict):
                    continue
                for k, v in sub.items():
                    try:
                        seq_i = int(k)
                        if isinstance(v, (tuple, list)) and len(v) >= 2:
                            src_to_pred[(str(v[0]).strip(), int(v[1]))] = (str(p_ch), seq_i)
                    except Exception:
                        continue

    # 回退：按输入 PDB 标准残基出现顺序建立 1-based 序列映射
    if not src_to_pred:
        chain_map_src2pred = {p["source_chain"]: p["prediction_chain"] for p in proteins}
        seen_order: Dict[str, int] = {}
        seen_res: set[Tuple[str, int]] = set()
        for ln in rec_path.read_text(errors="replace").splitlines():
            if not ln.startswith("ATOM  ") or len(ln) < 54:
                continue
            rname = ln[17:20].strip().upper()
            if rname not in _AA3TO1:
                continue
            ch = ln[21:22].strip() or "A"
            if ch not in chain_map_src2pred:
                continue
            try:
                rn = int(ln[22:26].strip())
            except ValueError:
                continue
            key = (ch, rn)
            if key not in seen_res:
                seen_res.add(key)
                seen_order[ch] = seen_order.get(ch, 0) + 1
                src_to_pred[key] = (chain_map_src2pred[ch], seen_order[ch])

    # 按距口袋中心最小重原子距离挑选最核心的 max_contacts 个口袋残基
    res_min_dist: Dict[Tuple[str, int], float] = {}
    for ln in rec_path.read_text(errors="replace").splitlines():
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        ch = ln[21:22].strip() or "A"
        try:
            rn = int(ln[22:26].strip())
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        key = (ch, rn)
        if key not in src_to_pred:
            continue
        d = float(np.linalg.norm(xyz - center_xyz))
        if d < res_min_dist.get(key, 999.0):
            res_min_dist[key] = d

    ranked = sorted(
        [(d, key) for key, d in res_min_dist.items() if d <= float(radius_A)],
        key=lambda x: x[0],
    )
    if len(ranked) < 4:
        ranked = sorted([(d, key) for key, d in res_min_dist.items()], key=lambda x: x[0])[:6]

    contacts: List[List[Any]] = []
    seen_pred: set[Tuple[str, int]] = set()
    # 优先采用 P2Rank 高置信残基列表（如可用）
    for key in p2rank_direct_res:
        if key not in src_to_pred:
            continue
        pred_ch, seq_i = src_to_pred[key]
        if (pred_ch, seq_i) in seen_pred or seq_i < 1:
            continue
        seen_pred.add((pred_ch, seq_i))
        contacts.append([pred_ch, int(seq_i)])
        if len(contacts) >= int(max_contacts):
            break

    if len(contacts) < 4:
        for _, key in ranked:
            pred_ch, seq_i = src_to_pred[key]
            if (pred_ch, seq_i) in seen_pred or seq_i < 1:
                continue
            seen_pred.add((pred_ch, seq_i))
            contacts.append([pred_ch, int(seq_i)])
            if len(contacts) >= int(max_contacts):
                break

    meta["n_contacts"] = len(contacts)
    return contacts, meta


def _build_pocket_shaved_template_pdb(
    raw_pdb: str | Path,
    pocket_center: Sequence[float],
    *,
    shave_radius_A: float = 5.5,
    out_pdb: Optional[str | Path] = None,
) -> Path:
    """生成口袋局部侧链削平（仅保留 N/CA/C/O/CB）模板 PDB。

    保留口袋外全局蛋白折叠框架与活性腔内主链+CB 锚点，同时释放距口袋中心
    <= shave_radius_A 残基的远端侧链（允许 Boltz-2 自由重构 Holo 口袋诱导契合）。
    """
    src = Path(raw_pdb).resolve()
    ctr = np.asarray([float(pocket_center[0]), float(pocket_center[1]), float(pocket_center[2])], dtype=float)
    lines = src.read_text(errors="replace").splitlines(keepends=True)

    shave_keys: set[Tuple[str, str]] = set()
    for ln in lines:
        if not ln.startswith("ATOM  ") or len(ln) < 54:
            continue
        aname = ln[12:16].strip().upper()
        if aname.startswith("H"):
            continue
        ch = ln[21].strip() or "A"
        rseq = ln[22:26].strip()
        try:
            xyz = np.asarray([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except Exception:
            continue
        if float(np.linalg.norm(xyz - ctr)) <= float(shave_radius_A):
            shave_keys.add((ch, rseq))

    keep_backbone = {"N", "CA", "C", "O", "CB"}
    out_lines: List[str] = []
    for ln in lines:
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            ch = ln[21].strip() or "A"
            rseq = ln[22:26].strip()
            aname = ln[12:16].strip().upper()
            if (ch, rseq) in shave_keys and aname not in keep_backbone:
                continue
            out_lines.append(ln)
        elif ln.startswith(("TER", "END")):
            out_lines.append(ln)

    target = Path(out_pdb) if out_pdb is not None else src.with_name(f"{src.stem}_shaved.pdb")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(out_lines), encoding="utf-8")
    return target


def select_pocket_proximal_chains(
    receptor_pdb_path: str | Path,
    available_chains: Sequence[str],
    pocket_center: Optional[Sequence[float]],
    *,
    max_total_residues: int = 750,
    interface_radius_A: float = 18.0,
) -> Tuple[List[str], Dict[str, Any]]:
    """多亚基大复合体按口袋近邻界面贪心裁剪，保留活性腔核心及其紧邻界面亚基。"""
    rec_p = Path(receptor_pdb_path)
    avail = [str(c).strip() or "A" for c in available_chains if str(c).strip()]
    if not avail:
        return [], {"pruned": False, "reason": "empty_chains"}
    struct = PDBParser(QUIET=True).get_structure("prune_in", str(rec_p))
    chain_res_cnt: Dict[str, int] = {}
    chain_pts: Dict[str, np.ndarray] = {}
    all_pts: List[List[float]] = []
    for ch in struct[0]:
        cid = str(ch.id).strip() or "A"
        if cid not in avail:
            continue
        std_res = [r for r in ch.get_residues() if r.id[0] == " "]
        if not std_res:
            continue
        pts = []
        for r in std_res:
            for atom in r.get_atoms():
                elem = str(getattr(atom, "element", "") or "").strip().upper()
                if elem != "H":
                    coord = atom.get_coord().tolist()
                    pts.append(coord)
                    all_pts.append(coord)
        chain_res_cnt[cid] = len(std_res)
        if pts:
            chain_pts[cid] = np.asarray(pts, dtype=float)

    ordered_avail = [c for c in avail if c in chain_res_cnt]
    total_res = sum(chain_res_cnt.values())
    if len(ordered_avail) <= 1 or total_res <= int(max_total_residues):
        return ordered_avail, {
            "pruned": False,
            "reason": "within_budget_or_single_chain",
            "total_residues_before": total_res,
            "total_residues_after": total_res,
            "kept_chains": ordered_avail,
            "dropped_chains": [],
        }

    if pocket_center is not None and len(pocket_center) == 3:
        ctr = np.asarray([float(v) for v in pocket_center], dtype=float)
        ctr_src = "provided"
    else:
        ctr = np.asarray(all_pts, dtype=float).mean(axis=0) if all_pts else np.zeros(3, dtype=float)
        ctr_src = "protein_centroid"

    scored: List[Tuple[float, int, str]] = []
    for idx, cid in enumerate(ordered_avail):
        pts = chain_pts.get(cid)
        if pts is not None and len(pts) > 0:
            min_d = float(np.min(np.linalg.norm(pts - ctr[None, :], axis=1)))
        else:
            min_d = 9999.0
        scored.append((min_d, idx, cid))
    scored.sort()

    kept: List[str] = []
    res_sum = 0
    kept_dists: Dict[str, float] = {}
    for pos, (min_d, _, cid) in enumerate(scored):
        n_r = chain_res_cnt[cid]
        if pos == 0:
            kept.append(cid)
            res_sum += n_r
            kept_dists[cid] = round(min_d, 2)
            continue
        if min_d <= float(interface_radius_A) and (res_sum + n_r) <= int(max_total_residues):
            kept.append(cid)
            res_sum += n_r
            kept_dists[cid] = round(min_d, 2)

    kept_ordered = [c for c in ordered_avail if c in kept]
    dropped = [c for c in ordered_avail if c not in kept]
    return kept_ordered, {
        "pruned": len(dropped) > 0,
        "center_source": ctr_src,
        "total_residues_before": total_res,
        "total_residues_after": res_sum,
        "max_total_residues": int(max_total_residues),
        "interface_radius_A": float(interface_radius_A),
        "kept_chains": kept_ordered,
        "dropped_chains": dropped,
        "kept_min_dist_A": kept_dists,
    }


def _write_pruned_chains_pdb(
    src_pdb: Path,
    kept_chains: Sequence[str],
    out_pdb: Path,
    *,
    het_proximity_A: float = 6.0,
) -> Path:
    """按保留蛋白链写出完整自洽的裁剪受体 PDB（同步保留邻近完整非水 HET 残基与 TER/END）。"""
    kept_set = {str(c).strip() or "A" for c in kept_chains if str(c).strip()}
    prot_lines: List[str] = []
    prot_xyz: List[List[float]] = []
    het_groups: Dict[Tuple[str, str], List[Tuple[str, Optional[List[float]]]]] = {}
    prev_ch: Optional[str] = None

    for ln in src_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            cid = ln[21].strip() or "A"
            if cid not in kept_set:
                continue
            if prev_ch is not None and cid != prev_ch:
                prot_lines.append("TER")
            prev_ch = cid
            prot_lines.append(ln)
            elem = (ln[76:78].strip().upper() if len(ln) >= 78 else ln[12:16].strip()[:1].upper())
            if elem != "H":
                try:
                    prot_xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                except Exception:
                    pass
        elif ln.startswith("HETATM") and len(ln) >= 54:
            rname = ln[17:20].strip().upper()
            if rname in ("HOH", "WAT", "DOD"):
                continue
            cid = ln[21].strip() or "A"
            rkey = (cid, ln[22:27])
            xyz: Optional[List[float]] = None
            try:
                xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            except Exception:
                pass
            het_groups.setdefault(rkey, []).append((ln, xyz))

    out_lines = list(prot_lines)
    if prot_lines:
        out_lines.append("TER")

    prot_arr = np.asarray(prot_xyz, dtype=float) if prot_xyz else None
    for (cid, _), entries in het_groups.items():
        keep_het = cid in kept_set
        if not keep_het and prot_arr is not None:
            pts = [xyz for _, xyz in entries if xyz is not None]
            if pts:
                h_arr = np.asarray(pts, dtype=float)
                dists = np.linalg.norm(h_arr[:, None, :] - prot_arr[None, :, :], axis=2)
                if float(np.min(dists)) <= float(het_proximity_A):
                    keep_het = True
        if keep_het:
            out_lines.extend(ln for ln, _ in entries)
    out_lines.append("END")

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_pdb


def run_holo_cofold_docking(
    work_dir: str | Path,
    receptor_pdb_path: str | Path,
    ligand_smiles: str,
    *,
    chain_ids: Optional[Sequence[str]] = None,
    cofactors: Optional[Sequence[str]] = None,
    auto_detect_cofactors: bool = True,
    samples: int = 3,
    sampling_steps: int = 100,
    seed: int = 1701,
    gpu: int = 1,
    use_openmm_ifd: bool = True,
    use_receptor_template: bool = True,
    use_msa_server: bool = False,
    pocket_contacts: Optional[Sequence[Sequence[Any]]] = None,
    pocket_center: Optional[Sequence[float]] = None,
    auto_p2rank_pocket_anchor: bool = False,
    pocket_rank: int = 1,
    min_p2rank_probability: float = 0.45,
    pocket_max_distance: float = 6.5,
    shave_template_pocket_sidechains: bool = False,
    step_scale: Optional[float] = None,
    sanitize_receptor: bool = True,
    max_multichain_residues: Optional[int] = 750,
) -> Dict[str, Any]:
    """执行 Boltz-2 模板引导全息共折叠 + 诱导契合局部精修 + 物理与极性优选。"""
    t_start = time.time()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw_rec = Path(receptor_pdb_path).resolve()
    if not raw_rec.is_file():
        raise FileNotFoundError(f"receptor_not_found:{raw_rec}")

    inputs_dir = work / "native_inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    origin_rec_copy = inputs_dir / "source_receptor_origin.pdb"
    shutil.copyfile(raw_rec, origin_rec_copy)

    if sanitize_receptor:
        clean_info = sanitize_pdb_for_cofold(origin_rec_copy, inputs_dir / "sanitized_receptor.pdb")
        if clean_info.get("sanitized") and Path(str(clean_info["sanitized_pdb"])).is_file():
            raw_rec = Path(str(clean_info["sanitized_pdb"]))

    # 1. 自动识别链并判定是否补加生理缺失辅因子（解除原 4 链硬截断，保留完整有效多聚体蛋白链）
    struct = PDBParser(QUIET=True).get_structure("cofold_in", str(raw_rec))
    avail_chains = [c.id for c in struct[0] if any(r.id[0] == " " for r in c.get_residues())]
    if not avail_chains:
        raise ValueError("no_protein_chains_in_receptor")
    if chain_ids:
        selected_chains = [c for c in chain_ids if c in avail_chains]
    else:
        selected_chains = avail_chains
    if not selected_chains:
        raise ValueError("requested_chains_missing_in_receptor")

    chain_pruning_info: Optional[Dict[str, Any]] = None
    if (
        not chain_ids
        and max_multichain_residues is not None
        and len(selected_chains) >= 2
    ):
        tot_res_est = sum(
            sum(1 for r in struct[0][c].get_residues() if r.id[0] == " ")
            for c in selected_chains
        )
        if tot_res_est > int(max_multichain_residues):
            prune_ctr = pocket_center
            if prune_ctr is None:
                try:
                    p2_pockets = _predict_p2rank_pockets_cached(raw_rec, threads=2)
                    if p2_pockets:
                        tp = p2_pockets[max(0, int(pocket_rank) - 1)] if len(p2_pockets) >= int(pocket_rank) else p2_pockets[0]
                        cx, cy, cz = tp.get("center_x"), tp.get("center_y"), tp.get("center_z")
                        if cx is not None and cy is not None and cz is not None:
                            prune_ctr = [float(cx), float(cy), float(cz)]
                except Exception:
                    prune_ctr = None
            pruned_chains, chain_pruning_info = select_pocket_proximal_chains(
                raw_rec,
                selected_chains,
                prune_ctr,
                max_total_residues=int(max_multichain_residues),
                interface_radius_A=18.0,
            )
            if pruned_chains:
                selected_chains = pruned_chains
                if set(selected_chains) < set(avail_chains):
                    raw_rec = _write_pruned_chains_pdb(
                        raw_rec, selected_chains, inputs_dir / "pruned_receptor.pdb",
                    )
                    if chain_pruning_info is not None:
                        chain_pruning_info["pruned_receptor_pdb"] = str(raw_rec)

    if cofactors is not None:
        cofactor_ccds = [str(c).strip().upper() for c in cofactors if str(c).strip()]
    elif auto_detect_cofactors:
        cofactor_ccds = detect_missing_cofactor_ccds(raw_rec)
    else:
        cofactor_ccds = []

    if len(selected_chains) == 1:
        seq, mapping = protein_input(raw_rec, selected_chains[0])
        proteins = [{"prediction_chain": "A", "source_chain": selected_chains[0], "sequence": seq}]
        ligand_chain = "B"
    else:
        proteins, mapping, ligand_chain = protein_assembly_input(raw_rec, selected_chains)

    used_ids = {p["prediction_chain"] for p in proteins} | {ligand_chain}
    extra_chain_pool = [ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in used_ids]
    if len(extra_chain_pool) < len(cofactor_ccds):
        cofactor_ccds = cofactor_ccds[: len(extra_chain_pool)]

    # 2. 解析口袋锚定与组装 Boltz study.yaml（含可选削平侧链源 PDB 模板 + MSA + 缺失辅因子 CCD）
    boltz_dir = work / "boltz_cofold"
    boltz_dir.mkdir(parents=True, exist_ok=True)
    msas = prepare_chain_msas(proteins, boltz_dir, single_sequence=True)
    msa_by_chain = {r["prediction_chain"]: r["path"] or "empty" for r in msas}

    # 先解析口袋软锚定与中心坐标（仅基于输入结构或 P2Rank 盲预测，绝不泄露晶体配体）
    resolved_contacts: List[List[Any]] = []
    pocket_anchor_meta: Dict[str, Any] = {"source": "none", "n_contacts": 0}
    if pocket_contacts:
        resolved_contacts = [[str(c[0]), int(c[1])] for c in pocket_contacts if len(c) >= 2]
        pocket_anchor_meta = {"source": "explicit_contacts", "n_contacts": len(resolved_contacts)}
    elif pocket_center is not None or auto_p2rank_pocket_anchor:
        resolved_contacts, pocket_anchor_meta = detect_pocket_anchor_contacts(
            raw_rec, proteins, mapping,
            pocket_center=pocket_center,
            auto_p2rank=bool(auto_p2rank_pocket_anchor),
            pocket_rank=int(pocket_rank),
            min_p2rank_probability=float(min_p2rank_probability),
        )

    template_payload = None
    shaved_template_used = False
    if use_receptor_template:
        tpl_path = raw_rec
        shave_ctr = pocket_center if pocket_center is not None else pocket_anchor_meta.get("center")
        if shave_template_pocket_sidechains and shave_ctr is not None:
            tpl_path = _build_pocket_shaved_template_pdb(
                raw_rec, shave_ctr, shave_radius_A=5.5, out_pdb=boltz_dir / "shaved_template.pdb",
            )
            shaved_template_used = True
        tpl_spec = [{
            "path": str(tpl_path),
            "chain_map": {c: c for c in selected_chains},
            "source_id": raw_rec.stem,
            "release_date": "2024-01-01",
            "role": "provided_receptor_structure",
        }]
        template_payload, _ = prepare_boltz_templates(proteins, boltz_dir, tpl_spec, cutoff_date="2025-01-01")
    if pocket_anchor_meta is not None:
        pocket_anchor_meta["shaved_template_used"] = shaved_template_used

    sequences_payload: List[Dict[str, Any]] = []
    for p in proteins:
        entry = {"id": p["prediction_chain"], "sequence": p["sequence"]}
        if (not use_msa_server) and msa_by_chain.get(p["prediction_chain"]):
            entry["msa"] = msa_by_chain[p["prediction_chain"]]
        sequences_payload.append({"protein": entry})
    sequences_payload.append({"ligand": {"id": ligand_chain, "smiles": ligand_smiles}})

    context_chains: List[str] = []
    for ccd, c_chain in zip(cofactor_ccds, extra_chain_pool):
        sequences_payload.append({"ligand": {"id": c_chain, "ccd": ccd}})
        context_chains.append(c_chain)

    payload: Dict[str, Any] = {"version": 1, "sequences": sequences_payload}
    if template_payload:
        payload["templates"] = template_payload

    if resolved_contacts:
        payload["constraints"] = [{
            "pocket": {
                "binder": ligand_chain,
                "contacts": resolved_contacts,
                "max_distance": float(pocket_max_distance),
            }
        }]

    study_yaml = boltz_dir / "study.yaml"
    study_yaml.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    from app.core.runtime_paths import resolve_boltz_cache, resolve_python_env
    _default_py = BACKEND / ".venvs/boltz/bin/python"
    if not _default_py.is_file():
        _resolved_bz = resolve_python_env("boltz", env_vars=("AGRODOCK_BOLTZ_PYTHON",), fallback_import="boltz")
        _default_py = Path(_resolved_bz) if _resolved_bz else _default_py
    _default_cache = resolve_boltz_cache()
    boltz_py = Path(os.environ.get("AGRODOCK_BOLTZ_PYTHON") or _default_py)
    boltz_bin = boltz_py.with_name("boltz")
    if not boltz_bin.is_file():
        import shutil as _sh
        boltz_bin = Path(_sh.which("boltz") or boltz_bin)
    boltz_cache = Path(os.environ.get("AGRODOCK_BOLTZ_CACHE") or _default_cache).resolve()
    cmd = [
        str(boltz_bin), "predict", str(study_yaml),
        "--out_dir", str(boltz_dir / "output"),
        "--cache", str(boltz_cache),
        "--model", "boltz2",
        "--seed", str(int(seed)),
        "--diffusion_samples", str(int(samples)),
        "--sampling_steps", str(int(sampling_steps)),
        "--devices", "1", "--no_kernels", "--use_potentials",
    ]
    if step_scale is not None:
        cmd.extend(["--step_scale", str(float(step_scale))])
    if use_msa_server:
        cmd.append("--use_msa_server")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(int(gpu)))
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    (boltz_dir / "boltz_run.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"boltz_cofold_failed_rc_{proc.returncode}:{(proc.stderr or proc.stdout)[-500:]}")

    pred_folder = boltz_dir / "output/boltz_results_study/predictions/study"
    cifs = sorted(pred_folder.glob("study_model_*.cif"))
    if not cifs:
        raise RuntimeError("boltz_cofold_no_models")

    # 3. 逐模型转换、坐标系回齐、局域物理精修与双门验收
    canon_mol = Chem.MolFromSmiles(ligand_smiles)
    declared_smiles = Chem.MolToSmiles(canon_mol) if canon_mol is not None else ligand_smiles
    declared_id = "state_id:" + chemical_state_id(declared_smiles)

    evaluated: List[Dict[str, Any]] = []
    worker_py = BACKEND / "app/services/boltz_structure_worker.py"
    for idx, cif in enumerate(cifs, start=1):
        mdir = boltz_dir / cif.stem
        if mdir.exists():
            shutil.rmtree(mdir, ignore_errors=True)
        conv_cmd = [
            str(boltz_py), str(worker_py),
            "--cif", str(cif), "--smiles", declared_smiles, "--out", str(mdir),
            "--protein-chains", *[p["prediction_chain"] for p in proteins],
            "--ligand-chain", ligand_chain,
        ]
        if context_chains:
            conv_cmd.extend(["--context-chains", *context_chains])
        cproc = subprocess.run(conv_cmd, capture_output=True, text=True, timeout=180)
        if cproc.returncode != 0:
            continue
        align_to_source(mdir, raw_rec, mapping, context_chains=context_chains or None)
        aligned_rec = mdir / "receptor_aligned.pdb"
        aligned_lig = mdir / "ligand_aligned.sdf"
        if not aligned_rec.is_file() or not aligned_lig.is_file():
            continue

        min_sdf = mdir / "ligand_local_min.sdf"
        gnina_min = _gnina_local_eval(aligned_rec, aligned_lig, min_sdf, minimize=True)
        if not gnina_min:
            continue

        cur_rec = aligned_rec
        cur_sdf_block = gnina_min["sdf_block"]
        cur_aff = gnina_min.get("affinity")
        cur_cnn = gnina_min.get("cnn_score")
        cur_cnn_aff = gnina_min.get("cnn_affinity")
        ifd_applied = False

        # 尝试短程 OpenMM 微球切片 CUDA 退火诱导契合（支持含辅因子 HETATM + 显式 TIP3P 水桥），严格不退化才采纳
        if use_openmm_ifd:
            ifd_res = run_openmm_ifd_refinement(
                cur_rec, cur_sdf_block, mdir / "openmm_ifd",
                pocket_radius_A=7.5, ps=12.0, device_index=str(int(gpu)),
                use_pocket_sphere=True, place_bridge_waters=True,
            )
            if ifd_res.get("refined"):
                ifd_rec = Path(ifd_res["refined_receptor_path"])
                ifd_lig = Path(ifd_res["refined_ligand_path"])
                sc = _gnina_local_eval(ifd_rec, ifd_lig, ifd_lig, minimize=False)
                if sc and sc.get("affinity") is not None and cur_aff is not None:
                    if float(sc["affinity"]) <= float(cur_aff) and float(sc.get("cnn_score") or 0.0) >= float(cur_cnn or 0.0) - 0.03:
                        cur_rec = ifd_rec
                        cur_sdf_block = ifd_res["refined_pose_sdf"]
                        cur_aff = sc["affinity"]
                        cur_cnn = sc.get("cnn_score") or cur_cnn
                        cur_cnn_aff = sc.get("cnn_affinity") or cur_cnn_aff
                        ifd_applied = True

        # 计算质心用于验证范围
        lmol = Chem.MolFromMolBlock(cur_sdf_block, removeHs=True, sanitize=False)
        if lmol is None or lmol.GetNumConformers() == 0:
            continue
        lpts = np.asarray([list(lmol.GetConformer().GetAtomPosition(i)) for i in range(lmol.GetNumAtoms())], dtype=float)
        center = lpts.mean(axis=0).tolist()
        vcfg = DockingConfig(
            center_x=float(center[0]), center_y=float(center[1]), center_z=float(center[2]),
            size_x=30.0, size_y=30.0, size_z=30.0, system_class="noncovalent_small_molecule",
        )
        ns = SimpleNamespace(
            sdf_content=cur_sdf_block, pdbqt_content="",
            interaction_summary={"ligand_microstate": {"smiles": declared_smiles, "source": "holo_cofold_boltz2"}},
        )
        validate_poses([ns], str(cur_rec), vcfg, mdir / "physical_validation")
        pv = dict(ns.interaction_summary.get("physical_validation") or {})
        plip_res = PLIPAnalyzer.analyze_complex(str(cur_rec), cur_sdf_block)
        ciq = compute_crystal_interaction_quality(str(cur_rec), cur_sdf_block, plip_res)
        agro_gate = None
        try:
            from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
            agro_gate = evaluate_agro_trust_gate(
                receptor_pdb_path=str(cur_rec),
                ligand_sdf_block=cur_sdf_block,
                affinity_vinardo=cur_aff,
                cnn_score=cur_cnn,
                posebusters_valid=(((pv or {}).get("status") or "").lower() == "pass"),
                plip_summary=plip_res,
                base_ciq=ciq,
            )
        except Exception:
            agro_gate = None
        conf_path = pred_folder / f"confidence_{cif.stem}.json"
        conf = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path.is_file() else {}

        evaluated.append({
            "index": idx,
            "model_name": cif.stem,
            "rec_path": cur_rec,
            "sdf_block": cur_sdf_block,
            "center": center,
            "affinity": cur_aff,
            "cnn_score": cur_cnn,
            "cnn_affinity": cur_cnn_aff,
            "lig_iptm": float(conf.get("ligand_iptm") or 0.0),
            "confidence_score": float(conf.get("confidence_score") or 0.0),
            "complex_plddt": float(conf.get("complex_plddt") or 0.0),
            "physical_validation": pv,
            "ciq": ciq,
            "agro_trust_gate": agro_gate,
            "plip_summary": plip_res.get("summary") or {},
            "ifd_applied": ifd_applied,
        })

    if not evaluated:
        raise RuntimeError("holo_cofold_no_valid_evaluated_models")

    def _rank_key(item: Dict[str, Any]):
        pv_ok = ((item["physical_validation"] or {}).get("status") or "").lower() == "pass"
        ag = item.get("agro_trust_gate") or {}
        mg = ag.get("metal_coordination") or {}
        no_metal_clash = not bool(mg.get("metal_clash"))
        metal_ok = 1 if (mg.get("metal_coordinated") or not mg.get("metal_coordination_missed")) else 0
        tier_ok = str((item["ciq"] or {}).get("quality_tier") or "") != "buried_polar_penalty"
        cnn_ok = float(item.get("cnn_score") or 0.0) >= 0.70
        hb_cnt = int((item.get("plip_summary") or {}).get("num_hbonds") or 0)
        return (
            1 if (pv_ok and no_metal_clash) else 0,
            metal_ok,
            1 if tier_ok else 0,
            1 if cnn_ok else 0,
            min(3, hb_cnt),
            float(item.get("cnn_score") or 0.0),
            float(item.get("lig_iptm") or 0.0),
            -float(item.get("affinity") or 0.0),
        )

    evaluated.sort(key=_rank_key, reverse=True)
    best = evaluated[0]

    # 将 Top 1 配套的完整全息受体坐标固化为标准主受体以保障科研包 SHA256 与 3D 互作严格同源
    primary_rec_dest = inputs_dir / "receptor.pdb"
    shutil.copyfile(best["rec_path"], primary_rec_dest)
    primary_rec_sha = sha(primary_rec_dest)

    poses: List[DockingPose] = []
    ledger_rows: List[Dict[str, Any]] = []
    for mode_idx, item in enumerate(evaluated, start=1):
        blk = item["sdf_block"]
        cid = hashlib.sha256((blk + "|" + declared_smiles + "|" + primary_rec_sha + "|holo_cofold").encode()).hexdigest()
        is_best = (mode_idx == 1)
        s_init: Dict[str, Any] = {
            "research_candidate_id": cid,
            "native_record_index": item["index"],
            "native_record_total": len(evaluated),
            "native_record_sha256": _sha_text(blk),
            "native_score_fidelity_ok": True,
            "ligand_microstate": {"smiles": declared_smiles, "source": "holo_cofold_boltz2"},
            "native_baseline": False,
            "native_mode": item["index"],
            "native_record_source": "holo_cofold_boltz2",
            "paired_receptor_sha256": primary_rec_sha,
            "cnn_pose_score": item["cnn_score"],
            "cnn_affinity": item["cnn_affinity"],
            "boltz_ligand_iptm": item["lig_iptm"],
            "boltz_confidence_score": item["confidence_score"],
            "boltz_complex_plddt": item["complex_plddt"],
            "cofactors_co_folded": list(cofactor_ccds),
            "openmm_ifd_applied": bool(item["ifd_applied"]),
            "model_name": item.get("model_name"),
            "model_receptor_path": str(item["rec_path"]),
            "physical_validation": item["physical_validation"],
            "crystal_interaction_quality": item["ciq"],
            "agro_trust_gate": item.get("agro_trust_gate"),
            "pocket_anchor_meta": pocket_anchor_meta,
            "delivery_status": "qualified_candidate" if is_best else "unavailable",
            "is_recommended": is_best,
            "is_primary_candidate": is_best,
            "pocket_id": "cofold_holo",
            "site_role": "formal" if is_best else "alternate",
        }
        poses.append(DockingPose(
            mode=mode_idx, affinity=item["affinity"], rmsd_lb=0.0, rmsd_ub=0.0,
            pdbqt_content="", sdf_content=blk, interaction_summary=s_init,
        ))
        ledger_rows.append({
            "record_index": item["index"],
            "candidate_id": cid,
            "affinity": item["affinity"],
            "cnn_pose_score": item["cnn_score"],
            "cnn_affinity": item["cnn_affinity"],
            "boltz_ligand_iptm": item["lig_iptm"],
            "source": "holo_cofold_boltz2",
        })

    top_cid = poses[0].interaction_summary["research_candidate_id"]
    dec_id = "cofold-" + hashlib.sha256(f"{top_cid}|{primary_rec_sha}".encode()).hexdigest()[:24]
    pv_pass = ((best["physical_validation"] or {}).get("status") or "").lower() == "pass"
    decision = {
        "schema_version": "2.0",
        "decision_id": dec_id,
        "protocol_version": "holo-cofold-boltz2-v1",
        "delivery_policy_version": "holo-cofold-boltz2-v1",
        "delivery_status": "qualified_candidate" if pv_pass else "unavailable",
        "delivery_source": "holo_cofold_boltz2",
        "delivery_candidate_id": top_cid,
        "primary_candidate_id": top_cid,
        "display_candidate_id": top_cid,
        "candidate_count": len(poses),
        "eligible_candidate_count": sum(1 for item in evaluated if ((item["physical_validation"] or {}).get("status") or "").lower() == "pass"),
        "selector_id": "holo_cofold_boltz2_gnina_ciq_v1",
        "selector_version": "1.0",
        "declared_state_id": declared_id,
        "declared_start_smiles": declared_smiles,
        "cofactors_co_folded": list(cofactor_ccds),
        "openmm_ifd_applied": bool(best["ifd_applied"]),
        "native_selection_trigger": "holo_cofold_boltz2_joint_delivery",
        "blockers": [] if pv_pass else ["cofold_physical_validation_failed"],
        "is_calibrated_probability": False,
        "recommended_candidate_ids": [top_cid],
        "states_without_primary": [],
        "chemical_state_hypotheses": [],
    }
    return {
        "poses": poses,
        "ledger_rows": ledger_rows,
        "research_decision": decision,
        "primary_receptor_path": str(primary_rec_dest),
        "primary_receptor_sha256": primary_rec_sha,
        "best_center": best["center"],
        "cofactor_ccds": cofactor_ccds,
        "pocket_anchor_meta": pocket_anchor_meta,
        "chain_pruning": chain_pruning_info,
        "wall_s": round(time.time() - t_start, 2),
    }


def run_multipocket_anchored_cofold(
    work_dir: str | Path,
    receptor_pdb_path: str | Path,
    ligand_smiles: str,
    *,
    chain_ids: Optional[Sequence[str]] = None,
    max_pockets: int = 2,
    min_primary_prob: float = 0.45,
    min_secondary_prob: float = 0.25,
    min_pocket_separation_A: float = 8.0,
    samples: int = 3,
    sampling_steps: int = 100,
    seed: int = 1701,
    gpu: int = 0,
    use_msa_server: bool = True,
    baseline_unanchored: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """双口袋高置信软锚定并发全息共折叠与微球 MM/GBSA + Agro-Trust Gate 跨腔物理仲裁。

    严格零晶体配体泄露：仅依赖 P2Rank 对无配体预测蛋白的盲扫描。
    """
    t0 = time.time()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw_rec = Path(receptor_pdb_path).resolve()
    if not raw_rec.is_file():
        raise FileNotFoundError(f"receptor_not_found:{raw_rec}")

    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa

    # 1. P2Rank 盲扫描高置信口袋（受体级 SHA256 原子磁盘缓存）
    p2_pockets: List[Dict[str, Any]] = []
    try:
        p2_pockets = _predict_p2rank_pockets_cached(raw_rec, threads=2)
    except Exception:
        p2_pockets = []

    p2_summary = [
        {
            "rank": i + 1,
            "score": p.get("score"),
            "probability": p.get("probability"),
            "center": [p.get("center_x"), p.get("center_y"), p.get("center_z")],
        }
        for i, p in enumerate(p2_pockets[:3])
    ]

    selected_ranks: List[int] = []
    if p2_pockets:
        p1 = p2_pockets[0]
        p1_prob = float(p1.get("probability") or 0.0)
        if p1_prob >= float(min_primary_prob):
            selected_ranks.append(1)
            if int(max_pockets) >= 2 and len(p2_pockets) >= 2:
                p2 = p2_pockets[1]
                p2_prob = float(p2.get("probability") or 0.0)
                c1 = np.array([float(p1.get("center_x") or 0.0), float(p1.get("center_y") or 0.0), float(p1.get("center_z") or 0.0)])
                c2 = np.array([float(p2.get("center_x") or 0.0), float(p2.get("center_y") or 0.0), float(p2.get("center_z") or 0.0)])
                sep = float(np.linalg.norm(c2 - c1))
                if p2_prob >= float(min_secondary_prob) and sep >= float(min_pocket_separation_A):
                    selected_ranks.append(2)

    # 若无任何高置信 P2Rank 口袋（如 9i9g prob=0.18 或 4g6i 无腔），阻断软锚定避免假腔误导
    if not selected_ranks:
        if baseline_unanchored and baseline_unanchored.get("sdf") and baseline_unanchored.get("rec_path"):
            return {
                "selected_pocket_source": "unanchored_low_conf_guard",
                "reason": "no_high_confidence_p2rank_pocket",
                "p2rank_pockets_summary": p2_summary,
                "primary_receptor_path": str(baseline_unanchored["rec_path"]),
                "best_sdf_block": str(baseline_unanchored["sdf"]),
                "poses": baseline_unanchored.get("poses") or [],
                "pocket_arbitration_rows": [baseline_unanchored],
                "wall_s": round(time.time() - t0, 2),
            }
        res_un = run_holo_cofold_docking(
            work / "unanchored_fallback", raw_rec, ligand_smiles,
            chain_ids=chain_ids, auto_detect_cofactors=True,
            samples=samples, sampling_steps=sampling_steps, seed=seed, gpu=gpu,
            use_openmm_ifd=False, use_receptor_template=False, use_msa_server=use_msa_server,
            auto_p2rank_pocket_anchor=False,
        )
        res_un["selected_pocket_source"] = "unanchored_fallback"
        res_un["reason"] = "no_high_confidence_p2rank_pocket"
        res_un["p2rank_pockets_summary"] = p2_summary
        res_un["best_sdf_block"] = res_un["poses"][0].sdf_content if res_un.get("poses") else ""
        res_un["pocket_arbitration_rows"] = []
        return res_un

    # 2. 并发/顺序执行每个选中高置信口袋的软锚定共折叠并汇入统一仲裁池
    candidates: List[Dict[str, Any]] = []
    if baseline_unanchored and baseline_unanchored.get("sdf") and baseline_unanchored.get("rec_path"):
        candidates.append({
            "source": str(baseline_unanchored.get("source") or "unanchored"),
            "rec_path": Path(baseline_unanchored["rec_path"]),
            "sdf": str(baseline_unanchored["sdf"]),
            "affinity": baseline_unanchored.get("affinity"),
            "cnn_score": baseline_unanchored.get("cnn_score"),
            "lig_iptm": float(baseline_unanchored.get("lig_iptm") or 0.0),
            "pb_valid": baseline_unanchored.get("pb_valid"),
            "cofold_result": None,
        })

    for rk in selected_ranks:
        prob_cut = min_primary_prob if rk == 1 else min_secondary_prob
        cf = run_holo_cofold_docking(
            work / f"pocket_rank{rk}", raw_rec, ligand_smiles,
            chain_ids=chain_ids, auto_detect_cofactors=True,
            samples=samples, sampling_steps=sampling_steps, seed=seed, gpu=gpu,
            use_openmm_ifd=False, use_receptor_template=False, use_msa_server=use_msa_server,
            auto_p2rank_pocket_anchor=True, pocket_rank=rk,
            min_p2rank_probability=float(prob_cut), pocket_max_distance=6.5,
        )
        top_p = cf["poses"][0] if cf.get("poses") else None
        if top_p is None:
            continue
        ts = top_p.interaction_summary or {}
        pv_ok = str(((ts.get("physical_validation") or {}).get("status") or "")).lower() == "pass"
        candidates.append({
            "source": f"p2rank_top{rk}",
            "rec_path": Path(cf["primary_receptor_path"]),
            "sdf": str(top_p.sdf_content),
            "affinity": top_p.affinity,
            "cnn_score": ts.get("cnn_pose_score"),
            "lig_iptm": float(ts.get("boltz_ligand_iptm") or 0.0),
            "pb_valid": pv_ok,
            "pocket_anchor_meta": cf.get("pocket_anchor_meta"),
            "cofold_result": cf,
        })

    if not candidates:
        raise RuntimeError("multipocket_anchored_cofold_produced_no_valid_candidates")

    # 3. 统一物理仲裁（PoseBusters + 微球 MM/GBSA + Agro-Trust Gate + lig_iptm）
    arb_rows: List[Dict[str, Any]] = []
    scored_pool: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for item in candidates:
        crec = item["rec_path"]
        csdf = item["sdf"]
        c_aff = item.get("affinity")
        c_cnn = item.get("cnn_score")
        if c_aff is None or c_cnn is None:
            with tempfile.TemporaryDirectory(prefix="mp_eval_") as td_e:
                ep = Path(td_e) / "c.sdf"
                ep.write_text(csdf, encoding="utf-8")
                sc_e = _gnina_local_eval(crec, ep, ep, minimize=False) or {}
                c_aff = c_aff if c_aff is not None else sc_e.get("affinity")
                c_cnn = c_cnn if c_cnn is not None else sc_e.get("cnn_score")

        pb_ok = item.get("pb_valid")
        if pb_ok is None:
            lmol = Chem.MolFromMolBlock(csdf, removeHs=True, sanitize=False)
            lpts = np.asarray([list(lmol.GetConformer().GetAtomPosition(i)) for i in range(lmol.GetNumAtoms())], dtype=float) if (lmol and lmol.GetNumConformers() > 0) else np.zeros((1, 3))
            ctr = lpts.mean(axis=0).tolist()
            vcfg = DockingConfig(center_x=float(ctr[0]), center_y=float(ctr[1]), center_z=float(ctr[2]), size_x=30.0, size_y=30.0, size_z=30.0, system_class="noncovalent_small_molecule")
            ns = SimpleNamespace(sdf_content=csdf, pdbqt_content="", interaction_summary={"ligand_microstate": {"smiles": ligand_smiles}})
            validate_poses([ns], str(crec), vcfg, work / f"_mp_pb_{item['source']}")
            pb_ok = str(((ns.interaction_summary.get("physical_validation") or {}).get("status") or "")).lower() == "pass"

        plip = PLIPAnalyzer.analyze_complex(str(crec), csdf) or {}
        gate = evaluate_agro_trust_gate(
            receptor_pdb_path=str(crec), ligand_sdf_block=csdf,
            affinity_vinardo=c_aff, cnn_score=c_cnn,
            posebusters_valid=bool(pb_ok), plip_summary=plip,
        )
        mm = compute_single_trajectory_mmgbsa(
            crec, csdf, minimize_steps=100, device_index=str(int(gpu)),
        )
        dg_adj = float(mm.get("strain_adjusted_score_kcal") if mm.get("available") and mm.get("strain_adjusted_score_kcal") is not None else 0.0)
        cal_conf = float(gate.get("calibrated_confidence") or 0.0)
        ciq_s = float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0)
        cnn_v = float(c_cnn or 0.0)
        iptm_v = float(item.get("lig_iptm") or 0.0)
        m_clash = bool((gate.get("metal_coordination") or {}).get("metal_clash"))

        arb_score = (
            (100.0 if pb_ok else 0.0)
            + (-max(-120.0, dg_adj))
            + 18.0 * cal_conf
            + 15.0 * cnn_v
            + 12.0 * ciq_s
            + 8.0 * iptm_v
            - (80.0 if m_clash else 0.0)
        )
        row_meta = {
            "source": item["source"],
            "pb_valid": bool(pb_ok),
            "dg_adj_kcal": round(dg_adj, 3),
            "calibrated_confidence": round(cal_conf, 4),
            "agro_ciq": round(ciq_s, 3),
            "cnn_score": round(cnn_v, 4),
            "affinity": round(float(c_aff), 3) if c_aff is not None else None,
            "lig_iptm": round(iptm_v, 4),
            "metal_clash": m_clash,
            "trust_tier": gate.get("trust_tier"),
            "arb_score": round(arb_score, 3),
        }
        arb_rows.append(row_meta)
        scored_pool.append((arb_score, row_meta, item))

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    _, win_meta, win_item = scored_pool[0]
    win_cf = win_item.get("cofold_result") or {}

    return {
        **({k: v for k, v in win_cf.items()} if isinstance(win_cf, dict) else {}),
        "selected_pocket_source": win_item["source"],
        "reason": f"multipocket_arbitrated:{win_item['source']}",
        "p2rank_pockets_summary": p2_summary,
        "selected_ranks": selected_ranks,
        "primary_receptor_path": str(win_item["rec_path"]),
        "best_sdf_block": win_item["sdf"],
        "pocket_arbitration_rows": arb_rows,
        "winner_arbitration": win_meta,
        "wall_s": round(time.time() - t0, 2),
    }


def _apply_xtb_rerank_to_pool(
    scored_pool: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    *,
    score_gap: float = 22.0,
    min_div_rmsd: float = 1.5,
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], bool]:
    """对综合排序前三且存在空间分歧的异构共折叠候选应用统一残基并集 GFN2-xTB 电子级重排。"""
    if len(scored_pool) < 2:
        return scored_pool, False
    try:
        from app.modules.analysis.cross_engine_consensus import _calc_pair_rmsd
        from app.modules.analysis.openmm_ifd_refiner import _WATER_RESNAMES, _parse_pdb_lines_for_relax
        from app.modules.analysis.sqm_xtb_rescorer import (
            _collect_protein_cluster_residues,
            _extract_ligand_atoms,
            compute_xtb_pocket_binding_energy,
            resolve_xtb_binary,
        )

        if not resolve_xtb_binary():
            return scored_pool, False

        top_s = scored_pool[0][0]
        top_m = Chem.MolFromMolBlock(str(scored_pool[0][2]["sdf"]), removeHs=True, sanitize=False)
        xtb_cands = [scored_pool[0]]
        for entry in scored_pool[1:]:
            if len(xtb_cands) >= 3:
                break
            if (top_s - entry[0]) <= score_gap:
                xtb_cands.append(entry)
        if len(xtb_cands) < 2 or top_m is None:
            return scored_pool, False

        has_divergent = any(
            (_calc_pair_rmsd(top_m, Chem.MolFromMolBlock(str(itm_c["sdf"]), removeHs=True, sanitize=False)) or 0.0) > min_div_rmsd
            for _, _, itm_c in xtb_cands[1:]
        )
        if not has_divergent:
            return scored_pool, False

        # 取各竞争模型的统一残基并集，严格消除簇边界原子差异
        union_keys: set[Tuple[str, int]] = set()
        for _, _, itm_c in xtb_cands:
            _, recs = _parse_pdb_lines_for_relax(Path(itm_c["rec_path"]))
            prot_recs = [r for r in recs if not r.get("is_het")]
            metal_pts = np.asarray(
                [r["xyz"] for r in recs if r.get("is_het") and str(r.get("elem") or "").upper() in {"FE", "CO", "ZN", "MG", "MN", "CU", "NI"}],
                dtype=float,
            ) if recs else np.zeros((0, 3), dtype=float)
            cm = Chem.MolFromMolBlock(str(itm_c["sdf"]), removeHs=True, sanitize=False)
            if cm is not None and cm.GetNumConformers() > 0:
                _, hpts, _ = _extract_ligand_atoms(cm)
                union_keys |= _collect_protein_cluster_residues(prot_recs, hpts, metal_pts, cluster_radius_A=5.0)

        applied = False
        for _, rmeta, itm_c in xtb_cands:
            xr = compute_xtb_pocket_binding_energy(
                itm_c["rec_path"], itm_c["sdf"], cluster_radius_A=5.0,
                forced_residue_keys=(union_keys or None),
            )
            if xr.get("ok") and xr.get("dg_xtb_kcal") is not None:
                d_xtb = float(xr["dg_xtb_kcal"])
                rmeta["dg_xtb_kcal"] = d_xtb
                bonus = max(-8.0, min(8.0, -0.20 * d_xtb))
                rmeta["arb_score_xtb"] = round(rmeta["arb_score"] + bonus, 3)
                applied = True

        if not applied:
            return scored_pool, False
        reranked = sorted(scored_pool, key=lambda x: float(x[1].get("arb_score_xtb", x[0])), reverse=True)
        return reranked, True
    except Exception:
        return scored_pool, False


def _merge_flex_sidechains_to_pdb(orig_pdb: Path, flex_out_pdb: Path, model_idx: int, out_pdb: Path) -> bool:
    """将 GNINA --out_flex 的第 model_idx（1-based）个构象柔性侧链坐标合并回完整受体 PDB。"""
    if not (orig_pdb.is_file() and flex_out_pdb.is_file()):
        return False
    flex_lines: List[str] = []
    cur_model = 0
    inside = False
    for line in flex_out_pdb.read_text(errors="replace").splitlines():
        if line.startswith("MODEL"):
            cur_model += 1
            inside = (cur_model == int(model_idx))
        elif line.startswith("ENDMDL"):
            if inside:
                break
        elif inside and line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            flex_lines.append(line)
    if not flex_lines:
        return False
    rep = {
        (ln[21].strip() or "A", ln[22:26].strip(), ln[12:16].strip()): ln[30:54]
        for ln in flex_lines
    }
    out_lines: List[str] = []
    for ln in orig_pdb.read_text(errors="replace").splitlines(keepends=True):
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            k = (ln[21].strip() or "A", ln[22:26].strip(), ln[12:16].strip())
            if k in rep:
                ln = ln[:30] + rep[k] + ln[54:]
        out_lines.append(ln)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(out_lines), encoding="utf-8")
    return out_pdb.is_file()


def run_local_flexible_redock_refine(
    receptor_pdb_path: str | Path,
    seed_sdf_block: str,
    work_dir: str | Path,
    *,
    ligand_smiles: str = "",
    flexdist_A: float = 4.0,
    exhaustiveness: int = 16,
    seed: int = 1701,
    device_index: str = "1",
) -> Dict[str, Any]:
    """对共折叠或初筛种子执行局部柔性侧链再对接，并用 PB + Agro-Trust + 微球 MM/GBSA 严格不退化择优。"""
    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa

    rec_path = Path(receptor_pdb_path).resolve()
    seed_clean = str(seed_sdf_block or "").split("$$$$")[0].rstrip("\r\n") + "\n$$$$\n"
    if not rec_path.is_file() or not seed_clean.strip():
        return {"adopted": False, "reason": "invalid_inputs", "receptor_path": str(rec_path), "sdf_block": seed_sdf_block}

    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    seed_sdf_p = wdir / "seed.sdf"
    seed_sdf_p.write_text(seed_clean, encoding="utf-8")

    mol_s = Chem.MolFromMolBlock(seed_clean, removeHs=True, sanitize=False)
    resolved_smiles = ligand_smiles
    if not resolved_smiles and mol_s is not None:
        try:
            resolved_smiles = Chem.MolToSmiles(mol_s, isomericSmiles=True)
        except Exception:
            resolved_smiles = ""

    def _eval_complex(rec_p: Path, sdf_blk: str, tag_dir: Path, known_aff: Optional[float] = None, known_cnn: Optional[float] = None) -> Dict[str, Any]:
        tmp_s = tag_dir / "pose.sdf"
        tag_dir.mkdir(parents=True, exist_ok=True)
        tmp_s.write_text(sdf_blk, encoding="utf-8")
        sc = _gnina_local_eval(rec_p, tmp_s, tmp_s, minimize=False) or {}
        aff = known_aff if known_aff is not None else sc.get("affinity")
        cnn = known_cnn if known_cnn is not None else sc.get("cnn_score")

        lmol = Chem.MolFromMolBlock(sdf_blk, removeHs=True, sanitize=False)
        if lmol is not None and lmol.GetNumConformers() > 0:
            pts = np.asarray([list(lmol.GetConformer().GetAtomPosition(i)) for i in range(lmol.GetNumAtoms())], dtype=float)
            ctr = pts.mean(axis=0).tolist()
        else:
            ctr = [0.0, 0.0, 0.0]
        vcfg = DockingConfig(
            center_x=float(ctr[0]), center_y=float(ctr[1]), center_z=float(ctr[2]),
            size_x=32.0, size_y=32.0, size_z=32.0, system_class="noncovalent_small_molecule",
        )
        ns = SimpleNamespace(
            sdf_content=sdf_blk, pdbqt_content="",
            interaction_summary={"ligand_microstate": {"smiles": resolved_smiles}} if resolved_smiles else {},
        )
        validate_poses([ns], str(rec_p), vcfg, tag_dir / "pb")
        pb_valid = str(((ns.interaction_summary.get("physical_validation") or {}).get("status") or "")).lower() == "pass"
        plip = PLIPAnalyzer.analyze_complex(str(rec_p), sdf_blk) or {}
        gate = evaluate_agro_trust_gate(
            receptor_pdb_path=str(rec_p), ligand_sdf_block=sdf_blk,
            affinity_vinardo=aff, cnn_score=cnn, posebusters_valid=pb_valid, plip_summary=plip,
        )
        mm = compute_single_trajectory_mmgbsa(
            rec_p, sdf_blk, minimize_steps=100, device_index=str(device_index),
        )
        dg_adj = float(mm["strain_adjusted_score_kcal"]) if (mm.get("available") and mm.get("strain_adjusted_score_kcal") is not None) else None
        return {
            "rec_path": rec_p,
            "sdf_block": sdf_blk,
            "affinity": aff,
            "cnn_score": cnn,
            "pb_valid": pb_valid,
            "dg_adj": dg_adj,
            "agro_ciq": float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0),
            "trust_tier": str(gate.get("trust_tier") or "reject"),
            "metal_clash": bool((gate.get("metal_coordination") or {}).get("metal_clash")),
            "gate": gate,
        }

    seed_eval = _eval_complex(rec_path, seed_clean, wdir / "seed_eval")
    seed_cnn = float(seed_eval.get("cnn_score") or 0.0)
    seed_dg = seed_eval.get("dg_adj")
    seed_pb = bool(seed_eval.get("pb_valid"))
    seed_ciq = float(seed_eval.get("agro_ciq") or 0.0)
    seed_tier = str(seed_eval.get("trust_tier") or "reject")

    flex_out_sdf = wdir / "flex_out.sdf"
    flex_out_pdb = wdir / "flex_out.pdb"
    gnina_bin = os.environ.get("AGRODOCK_GNINA_BIN", str(GNINA_BIN))
    env = dict(os.environ, LD_LIBRARY_PATH=GNINA_LIB, CUDA_VISIBLE_DEVICES=str(device_index))
    cmd = [
        gnina_bin,
        "--receptor", str(rec_path),
        "--ligand", str(seed_sdf_p),
        "--autobox_ligand", str(seed_sdf_p),
        "--autobox_add", "4.5",
        "--flexdist_ligand", str(seed_sdf_p),
        "--flexdist", str(float(flexdist_A)),
        "--flex_max", "5",
        "--scoring", "vinardo",
        "--cnn_scoring", "rescore",
        "--exhaustiveness", str(int(exhaustiveness)),
        "--num_modes", "9",
        "--seed", str(int(seed)),
        "--out", str(flex_out_sdf),
        "--out_flex", str(flex_out_pdb),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not flex_out_sdf.is_file():
        return {
            "adopted": False,
            "reason": f"flex_redock_failed_rc_{proc.returncode}",
            "receptor_path": str(rec_path),
            "sdf_block": seed_clean,
            "seed_eval": seed_eval,
        }

    chunks = split_native_records(flex_out_sdf.read_text(errors="replace"))
    winners: List[Tuple[float, Dict[str, Any], int]] = []
    for m_idx, chunk in enumerate(chunks[:3], start=1):
        mol, props, _, err = parse_native_record(chunk)
        if mol is None or err:
            continue
        c_sdf = Chem.MolToMolBlock(mol).rstrip("\r\n") + "\n$$$$\n"
        c_rec = wdir / f"merged_rec_m{m_idx}.pdb"
        if not _merge_flex_sidechains_to_pdb(rec_path, flex_out_pdb, m_idx, c_rec):
            c_rec = rec_path
        aff_val = float(props["minimizedAffinity"]) if props.get("minimizedAffinity") is not None else None
        cnn_val = float(props["CNNscore"]) if props.get("CNNscore") is not None else None
        ceval = _eval_complex(c_rec, c_sdf, wdir / f"flex_m{m_idx}", known_aff=aff_val, known_cnn=cnn_val)
        if not ceval.get("pb_valid") or ceval.get("metal_clash"):
            continue
        c_cnn = float(ceval.get("cnn_score") or 0.0)
        c_dg = ceval.get("dg_adj")
        c_ciq = float(ceval.get("agro_ciq") or 0.0)
        c_tier = str(ceval.get("trust_tier") or "reject")
        tier_not_degraded = (seed_tier != "high_trust") or (c_tier == "high_trust")
        drift_ok = True
        if seed_pb:
            max_local_drift = 1.2 if seed_cnn >= 0.90 else 1.5
            sm_a = _mfs_fr(seed_clean)
            sm_b = _mfs_fr(c_sdf)
            rr_drift = _rfrm_fr(sm_a, sm_b, allow_mcs=False, use_chirality=True) if (sm_a is not None and sm_b is not None) else None
            if rr_drift is None or float(rr_drift.rmsd) > max_local_drift:
                drift_ok = False
        cond_pb_rescue = (not seed_pb) and (c_cnn >= seed_cnn - 0.05)
        cond_phys_better = (
            drift_ok
            and tier_not_degraded
            and c_cnn >= seed_cnn
            and c_ciq >= seed_ciq - 0.005
            and c_dg is not None
            and seed_dg is not None
            and float(c_dg) <= float(seed_dg) - 4.0
        )
        if cond_pb_rescue or cond_phys_better:
            comp = (
                (-max(-120.0, float(c_dg)) if c_dg is not None else 0.0)
                + 15.0 * c_cnn
                + 12.0 * float(ceval.get("agro_ciq") or 0.0)
                + (5.0 if ceval.get("trust_tier") == "high_trust" else 0.0)
            )
            winners.append((comp, ceval, m_idx))

    if not winners:
        return {
            "adopted": False,
            "reason": "seed_preserved_under_non_degradation_gate",
            "receptor_path": str(rec_path),
            "sdf_block": seed_clean,
            "seed_eval": seed_eval,
        }

    winners.sort(key=lambda x: x[0], reverse=True)
    _, win, win_mode = winners[0]
    return {
        "adopted": True,
        "reason": f"flex_redock_adopted_mode_{win_mode}",
        "receptor_path": str(win["rec_path"]),
        "sdf_block": str(win["sdf_block"]),
        "affinity": win.get("affinity"),
        "cnn_score": win.get("cnn_score"),
        "dg_adj": win.get("dg_adj"),
        "trust_tier": win.get("trust_tier"),
        "pb_valid": win.get("pb_valid"),
        "seed_eval": seed_eval,
        "winner_eval": win,
    }


def _compute_input_ca_drift_A(input_pdb: str | Path, pred_pdb: str | Path) -> Optional[float]:
    """仅相对输入受体（Apo 或从头预测单体）自身计算 CA 原子 Kabsch RMSD（零 Holo 泄露）。"""
    in_p = Path(input_pdb)
    pr_p = Path(pred_pdb)
    if not in_p.is_file() or not pr_p.is_file():
        return None

    def _extract_ca(pdb_p: Path) -> Dict[Tuple[str, int], np.ndarray]:
        out: Dict[Tuple[str, int], np.ndarray] = {}
        for ln in pdb_p.read_text(errors="replace").splitlines():
            if not ln.startswith("ATOM  ") or len(ln) < 54:
                continue
            if ln[12:16].strip().upper() != "CA":
                continue
            ch = ln[21].strip() or "A"
            try:
                rn = int(ln[22:26].strip())
                xyz = np.asarray([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            except ValueError:
                continue
            if (ch, rn) not in out:
                out[(ch, rn)] = xyz
        return out

    ca_in = _extract_ca(in_p)
    ca_pr = _extract_ca(pr_p)
    common = sorted(set(ca_in.keys()) & set(ca_pr.keys()))
    if len(common) < 10:
        # 若预测单链 ID 与源多链不同但按序匹配，则退化为共同序列截断对齐
        in_pts = list(ca_in.values())
        pr_pts = list(ca_pr.values())
        n_min = min(len(in_pts), len(pr_pts))
        if n_min < 10:
            return None
        P = np.asarray(pr_pts[:n_min], dtype=float)
        Q = np.asarray(in_pts[:n_min], dtype=float)
    else:
        P = np.asarray([ca_pr[k] for k in common], dtype=float)
        Q = np.asarray([ca_in[k] for k in common], dtype=float)

    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    P_rot = Pc @ R.T
    diff = P_rot - Qc
    return round(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))), 3)


def clean_a3m_for_protenix(
    raw_a3m_path: str | Path,
    expected_seq: str,
    out_a3m_path: str | Path,
    *,
    max_seqs: int = 1024,
) -> Optional[Path]:
    """清洗 ColabFold/MMseqs2 生成的 uniref.a3m，确保通过 Protenix/Boltz 严格的对齐列校验。"""
    src = Path(raw_a3m_path)
    if not src.is_file() or not expected_seq:
        return None
    txt = src.read_text(encoding="utf-8", errors="ignore").replace("\x00", "")
    recs: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    cur: List[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(cur)))
            hdr, cur = s, []
        elif hdr is not None:
            cur.append(s)
    if hdr is not None:
        recs.append((hdr, "".join(cur)))

    valid: List[Tuple[str, str]] = []
    allowed_chars = set("ACDEFGHIKLMNPQRSTVWYBXZJUO-")
    exp_len = len(expected_seq)
    for h, row in recs:
        al = "".join(c for c in row if not c.islower() and c != ".")
        if len(al) == exp_len and all(c in allowed_chars for c in al):
            if not valid and al != expected_seq:
                continue
            valid.append((h, row))
        if len(valid) >= max(1, int(max_seqs)):
            break

    if not valid or valid[0][1] != expected_seq:
        return None
    out_p = Path(out_a3m_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(f"{h}\n{r}\n" for h, r in valid), encoding="utf-8")
    return out_p


def run_tri_arm_cofold_pipeline(
    work_dir: str | Path,
    receptor_pdb_path: str | Path,
    ligand_smiles: str,
    *,
    chain_ids: Optional[Sequence[str]] = None,
    cofactors: Optional[Sequence[str]] = None,
    auto_detect_cofactors: bool = True,
    samples: int = 4,
    sampling_steps: int = 100,
    seed: int = 1701,
    gpu: int = 1,
    use_msa_server: bool = True,
    enable_flex_redock: bool = True,
    min_primary_prob: float = 0.35,
    min_secondary_prob: float = 0.20,
    min_pocket_separation_A: float = 8.0,
    top_k_per_arm: int = 5,
    existing_arm_results: Optional[Dict[str, Dict[str, Any]]] = None,
    enable_protenix_arm: bool = False,
    enable_xtb_rerank: bool = False,
    protenix_msa_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """无锚 vs P2Rank Top-1/Top-2 削平三路平行竞争全息共折叠 + 主链漂移守卫 + 局部柔性再对接。

    严格零晶体泄露：仅使用输入受体、配体 SMILES 与 P2Rank 盲口袋预测。
    """
    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa

    t0 = time.time()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw_rec = Path(receptor_pdb_path).resolve()
    if not raw_rec.is_file():
        raise FileNotFoundError(f"receptor_not_found:{raw_rec}")

    # 1. P2Rank 盲扫口袋（利用受体 SHA256 原子缓存）
    p2_pockets: List[Dict[str, Any]] = []
    try:
        p2_pockets = _predict_p2rank_pockets_cached(raw_rec, threads=2)
    except Exception:
        p2_pockets = []

    p2_summary = [
        {
            "rank": i + 1,
            "score": p.get("score"),
            "probability": p.get("probability"),
            "center": [p.get("center_x"), p.get("center_y"), p.get("center_z")],
        }
        for i, p in enumerate(p2_pockets[:3])
    ]

    run_arm_b = False
    run_arm_c = False
    if p2_pockets:
        p1 = p2_pockets[0]
        p1_prob = float(p1.get("probability") or 0.0)
        if p1_prob >= float(min_primary_prob):
            run_arm_b = True
        if len(p2_pockets) >= 2:
            p2 = p2_pockets[1]
            p2_prob = float(p2.get("probability") or 0.0)
            c1 = np.array([float(p1.get("center_x") or 0.0), float(p1.get("center_y") or 0.0), float(p1.get("center_z") or 0.0)])
            c2 = np.array([float(p2.get("center_x") or 0.0), float(p2.get("center_y") or 0.0), float(p2.get("center_z") or 0.0)])
            sep = float(np.linalg.norm(c2 - c1))
            if p2_prob >= float(min_secondary_prob) and sep >= float(min_pocket_separation_A):
                run_arm_c = True

    preloaded = dict(existing_arm_results or {})
    arm_cf_results: Dict[str, Dict[str, Any]] = {}

    # Arm A：全盲无锚 MSA 共折叠（防止假闭口锚定误导）
    if "arm_a_unanchored" in preloaded and preloaded["arm_a_unanchored"]:
        arm_cf_results["arm_a_unanchored"] = preloaded["arm_a_unanchored"]
    else:
        try:
            arm_cf_results["arm_a_unanchored"] = run_holo_cofold_docking(
                work / "arm_a_unanchored", raw_rec, ligand_smiles,
                chain_ids=chain_ids, cofactors=cofactors, auto_detect_cofactors=auto_detect_cofactors,
                samples=samples, sampling_steps=sampling_steps, seed=seed, gpu=gpu,
                use_openmm_ifd=False, use_receptor_template=False, use_msa_server=use_msa_server,
                auto_p2rank_pocket_anchor=False, shave_template_pocket_sidechains=False,
            )
        except Exception as exc:
            arm_cf_results["arm_a_unanchored_err"] = {"error": str(exc)[:180]}

    # Arm B：P2Rank Top-1 侧链削平模板共折叠
    if "arm_b_shaved_p1" in preloaded and preloaded["arm_b_shaved_p1"]:
        arm_cf_results["arm_b_shaved_p1"] = preloaded["arm_b_shaved_p1"]
    elif run_arm_b:
        try:
            arm_cf_results["arm_b_shaved_p1"] = run_holo_cofold_docking(
                work / "arm_b_shaved_p1", raw_rec, ligand_smiles,
                chain_ids=chain_ids, cofactors=cofactors, auto_detect_cofactors=auto_detect_cofactors,
                samples=samples, sampling_steps=sampling_steps, seed=seed, gpu=gpu,
                use_openmm_ifd=False, use_receptor_template=True, use_msa_server=use_msa_server,
                auto_p2rank_pocket_anchor=True, pocket_rank=1,
                min_p2rank_probability=float(min_primary_prob),
                shave_template_pocket_sidechains=True,
            )
        except Exception as exc:
            arm_cf_results["arm_b_shaved_p1_err"] = {"error": str(exc)[:180]}

    # Arm C：P2Rank Top-2 侧链削平模板共折叠
    if "arm_c_shaved_p2" in preloaded and preloaded["arm_c_shaved_p2"]:
        arm_cf_results["arm_c_shaved_p2"] = preloaded["arm_c_shaved_p2"]
    elif run_arm_c:
        try:
            arm_cf_results["arm_c_shaved_p2"] = run_holo_cofold_docking(
                work / "arm_c_shaved_p2", raw_rec, ligand_smiles,
                chain_ids=chain_ids, cofactors=cofactors, auto_detect_cofactors=auto_detect_cofactors,
                samples=samples, sampling_steps=sampling_steps, seed=seed, gpu=gpu,
                use_openmm_ifd=False, use_receptor_template=True, use_msa_server=use_msa_server,
                auto_p2rank_pocket_anchor=True, pocket_rank=2,
                min_p2rank_probability=float(min_secondary_prob),
                shave_template_pocket_sidechains=True,
            )
        except Exception as exc:
            arm_cf_results["arm_c_shaved_p2_err"] = {"error": str(exc)[:180]}

    # Arm D：第四正交共折叠基座 Protenix（纯序列去模板探索大幅构象变化/Apo锁死体系）
    if "arm_d_protenix" in preloaded and preloaded["arm_d_protenix"]:
        arm_cf_results["arm_d_protenix"] = preloaded["arm_d_protenix"]
    elif enable_protenix_arm:
        try:
            from app.services.protenix_docking import ProtenixDockingAdapter

            # 从源受体 PDB 自动探测实际存在的所有蛋白链 ID（兼容非 A 单链及多链复合体）
            chains_present: List[str] = []
            seen_ch: set[str] = set()
            for ln in raw_rec.read_text(errors="replace").splitlines():
                if ln.startswith("ATOM  ") and len(ln) >= 22:
                    ch_s = ln[21].strip() or "A"
                    if ch_s not in seen_ch:
                        seen_ch.add(ch_s)
                        chains_present.append(ch_s)
            eff_chain_ids = list(chain_ids) if chain_ids else chains_present
            ptx_dir = work / "arm_d_protenix"
            ptx_dir.mkdir(parents=True, exist_ok=True)
            adapter = ProtenixDockingAdapter(ptx_dir)
            ptx_cfg = DockingConfig(
                center_x=0.0, center_y=0.0, center_z=0.0,
                size_x=30.0, size_y=30.0, size_z=30.0,
                system_class="joint_prediction",
            )
            # 优先使用指定或已存在的 ColabFold uniref.a3m 并清洗为合法单链比对格式，单链时避免退化至无共进化单序列
            resolved_msa: Optional[Path] = None
            if len(eff_chain_ids) <= 1:
                c_id = eff_chain_ids[0] if eff_chain_ids else "A"
                try:
                    q_seq, _ = protein_input(str(raw_rec), c_id)
                except Exception:
                    q_seq = ""
                if q_seq:
                    cand_a3ms: List[Path] = []
                    if protenix_msa_path and Path(protenix_msa_path).is_file():
                        cand_a3ms.append(Path(protenix_msa_path))
                    cand_a3ms.extend(sorted(work.glob("**/uniref.a3m")))
                    for raw_a3m in cand_a3ms:
                        cleaned = clean_a3m_for_protenix(raw_a3m, q_seq, ptx_dir / "cleaned_input.a3m")
                        if cleaned is not None:
                            resolved_msa = cleaned
                            break

            ptx_res = adapter.run(
                str(raw_rec), ligand_smiles, ptx_cfg,
                chain_id=(eff_chain_ids[0] if eff_chain_ids else "A"),
                chain_ids=(eff_chain_ids if len(eff_chain_ids) > 1 else None),
                msa_path=(str(resolved_msa) if resolved_msa is not None else None),
                single_sequence=(resolved_msa is None),
                samples=min(4, max(1, int(samples))),
                sampling_steps=max(100, int(sampling_steps)),
                seed=int(seed),
                gpu=int(gpu),
            )
            if ptx_res.get("status") == "completed" and ptx_res.get("candidates"):
                ptx_poses: List[DockingPose] = []
                for ci, cand in enumerate(ptx_res["candidates"], start=1):
                    sdf_p = Path(str(cand.get("sdf_path") or ""))
                    rec_p = Path(str(cand.get("receptor_path") or ""))
                    if not (sdf_p.is_file() and rec_p.is_file()):
                        continue
                    cf = cand.get("confidence") or {}
                    iptm_c = float(cf.get("iptm") or cf.get("ranking_score") or 0.0)
                    # 空虚拟框下的 pv 可能因 search_region 报假 fail；置空以强制仲裁池以配体真实质心重验真 PB
                    ptx_poses.append(DockingPose(
                        mode=ci,
                        affinity=None,
                        rmsd_lb=0.0,
                        rmsd_ub=0.0,
                        pdbqt_content="",
                        sdf_content=sdf_p.read_text(encoding="utf-8", errors="replace"),
                        interaction_summary={
                            "model_name": cand.get("model") or f"protenix_{ci}",
                            "model_receptor_path": str(rec_p),
                            "boltz_ligand_iptm": iptm_c,
                            "physical_validation": {},
                        },
                    ))
                if ptx_poses:
                    ptx_poses.sort(
                        key=lambda po: float((po.interaction_summary or {}).get("boltz_ligand_iptm") or 0.0),
                        reverse=True,
                    )
                    arm_cf_results["arm_d_protenix"] = {
                        "poses": ptx_poses,
                        "primary_receptor_path": (ptx_poses[0].interaction_summary or {}).get("model_receptor_path"),
                    }
        except Exception as exc:
            arm_cf_results["arm_d_protenix_err"] = {"error": str(exc)[:180]}

    # 2. 提取每个 Arm 的 Top-K 模型入统一仲裁池
    pool_items: List[Dict[str, Any]] = []
    for arm_name, cf in arm_cf_results.items():
        if not isinstance(cf, dict) or not cf.get("poses"):
            continue
        default_rec = cf.get("primary_receptor_path")
        for rank_i, pose in enumerate(list(cf["poses"])[:max(1, int(top_k_per_arm))], start=1):
            ts = pose.interaction_summary or {}
            rec_cand = ts.get("model_receptor_path") or default_rec
            if not rec_cand or not Path(str(rec_cand)).is_file():
                continue
            sdf_blk = str(pose.sdf_content or "")
            if not sdf_blk.strip():
                continue
            pv_status = str(((ts.get("physical_validation") or {}).get("status") or "")).lower()
            pool_items.append({
                "arm": arm_name,
                "arm_rank": rank_i,
                "source": f"{arm_name}#m{rank_i}",
                "rec_path": Path(str(rec_cand)),
                "sdf": sdf_blk,
                "affinity": pose.affinity,
                "cnn_score": ts.get("cnn_pose_score"),
                "lig_iptm": float(ts.get("boltz_ligand_iptm") or 0.0),
                "pb_valid": (pv_status == "pass") if pv_status else None,
                "cofold_result": cf,
                "pose_obj": pose,
            })

    if not pool_items:
        raise RuntimeError("tri_arm_cofold_produced_no_valid_candidates")

    # 3. 统一物理仲裁 + 输入受体主链 CA 漂移守卫
    arb_rows: List[Dict[str, Any]] = []
    scored_pool: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for idx_c, item in enumerate(pool_items, start=1):
        crec = item["rec_path"]
        csdf = item["sdf"]
        c_aff = item.get("affinity")
        c_cnn = item.get("cnn_score")
        if c_aff is None or c_cnn is None:
            with tempfile.TemporaryDirectory(prefix="tri_eval_") as td_e:
                ep = Path(td_e) / "c.sdf"
                ep.write_text(csdf, encoding="utf-8")
                sc_e = _gnina_local_eval(crec, ep, ep, minimize=False) or {}
                c_aff = c_aff if c_aff is not None else sc_e.get("affinity")
                c_cnn = c_cnn if c_cnn is not None else sc_e.get("cnn_score")

        pb_ok = item.get("pb_valid")
        if pb_ok is None:
            lmol = Chem.MolFromMolBlock(csdf, removeHs=True, sanitize=False)
            lpts = np.asarray([list(lmol.GetConformer().GetAtomPosition(i)) for i in range(lmol.GetNumAtoms())], dtype=float) if (lmol and lmol.GetNumConformers() > 0) else np.zeros((1, 3))
            ctr = lpts.mean(axis=0).tolist()
            vcfg = DockingConfig(center_x=float(ctr[0]), center_y=float(ctr[1]), center_z=float(ctr[2]), size_x=30.0, size_y=30.0, size_z=30.0, system_class="noncovalent_small_molecule")
            ns = SimpleNamespace(sdf_content=csdf, pdbqt_content="", interaction_summary={"ligand_microstate": {"smiles": ligand_smiles}})
            validate_poses([ns], str(crec), vcfg, work / f"_tri_pb_{idx_c}")
            pb_ok = str(((ns.interaction_summary.get("physical_validation") or {}).get("status") or "")).lower() == "pass"

        plip = PLIPAnalyzer.analyze_complex(str(crec), csdf) or {}
        gate = evaluate_agro_trust_gate(
            receptor_pdb_path=str(crec), ligand_sdf_block=csdf,
            affinity_vinardo=c_aff, cnn_score=c_cnn,
            posebusters_valid=bool(pb_ok), plip_summary=plip,
        )
        mm = compute_single_trajectory_mmgbsa(
            crec, csdf, minimize_steps=100, device_index=str(int(gpu)),
        )
        dg_adj = float(mm.get("strain_adjusted_score_kcal") if mm.get("available") and mm.get("strain_adjusted_score_kcal") is not None else 0.0)
        cal_conf = float(gate.get("calibrated_confidence") or 0.0)
        ciq_s = float((gate.get("agro_ciq") or {}).get("agro_ciq_score") or 0.0)
        cnn_v = float(c_cnn or 0.0)
        iptm_v = float(item.get("lig_iptm") or 0.0)
        m_clash = bool((gate.get("metal_coordination") or {}).get("metal_clash"))

        ca_drift = _compute_input_ca_drift_A(raw_rec, crec)
        drift_pen = 0.0
        if ca_drift is not None and ca_drift > 3.5:
            drift_pen = 18.0 * float(ca_drift - 3.5) + (40.0 if ca_drift > 6.0 else 0.0)

        arb_score = (
            (100.0 if pb_ok else 0.0)
            + (-max(-120.0, dg_adj))
            + 18.0 * cal_conf
            + 16.0 * cnn_v
            + 12.0 * ciq_s
            + 10.0 * iptm_v
            - (80.0 if m_clash else 0.0)
            - drift_pen
        )
        row_meta = {
            "source": item["source"],
            "arm": item["arm"],
            "arm_rank": item["arm_rank"],
            "pb_valid": bool(pb_ok),
            "dg_adj_kcal": round(dg_adj, 3),
            "calibrated_confidence": round(cal_conf, 4),
            "agro_ciq": round(ciq_s, 3),
            "cnn_score": round(cnn_v, 4),
            "affinity": round(float(c_aff), 3) if c_aff is not None else None,
            "lig_iptm": round(iptm_v, 4),
            "ca_drift_from_input_A": ca_drift,
            "drift_penalty": round(drift_pen, 3),
            "metal_clash": m_clash,
            "trust_tier": gate.get("trust_tier"),
            "arb_score": round(arb_score, 3),
        }
        arb_rows.append(row_meta)
        scored_pool.append((arb_score, row_meta, item))

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    xtb_rerank_applied = False
    if enable_xtb_rerank:
        scored_pool, xtb_rerank_applied = _apply_xtb_rerank_to_pool(scored_pool)

    _, win_meta, win_item = scored_pool[0]
    win_cf = dict(win_item.get("cofold_result") or {})

    inputs_dir = work / "native_inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    primary_rec_dest = inputs_dir / "receptor.pdb"
    shutil.copyfile(win_item["rec_path"], primary_rec_dest)
    win_sdf = str(win_item["sdf"])
    win_aff = win_meta.get("affinity")
    win_cnn = win_meta.get("cnn_score")

    flex_meta = {"adopted": False, "reason": "skipped"}
    if enable_flex_redock:
        flx = run_local_flexible_redock_refine(
            primary_rec_dest,
            win_sdf,
            work / "tri_arm_flex_redock",
            ligand_smiles=ligand_smiles,
            flexdist_A=4.0,
            exhaustiveness=16,
            seed=seed,
            device_index=str(int(gpu)),
        )
        flex_meta = {k: v for k, v in flx.items() if k not in ("sdf_block", "seed_eval", "winner_eval")}
        if flx.get("adopted") and flx.get("sdf_block") and Path(str(flx["receptor_path"])).is_file():
            shutil.copyfile(flx["receptor_path"], primary_rec_dest)
            win_sdf = str(flx["sdf_block"])
            if flx.get("affinity") is not None:
                win_aff = float(flx["affinity"])
            if flx.get("cnn_score") is not None:
                win_cnn = float(flx["cnn_score"])

    primary_rec_sha = sha(primary_rec_dest)
    win_pose = win_item["pose_obj"]
    if isinstance(win_pose, DockingPose):
        out_pose = DockingPose(
            mode=1,
            affinity=win_aff if win_aff is not None else win_pose.affinity,
            rmsd_lb=0.0,
            rmsd_ub=0.0,
            pdbqt_content="",
            sdf_content=win_sdf,
            interaction_summary=dict(win_pose.interaction_summary or {}),
        )
    else:
        out_pose = DockingPose(
            mode=1,
            affinity=win_aff,
            rmsd_lb=0.0,
            rmsd_ub=0.0,
            pdbqt_content="",
            sdf_content=win_sdf,
            interaction_summary=dict(getattr(win_pose, "interaction_summary", None) or {}),
        )
    out_pose.interaction_summary["paired_receptor_sha256"] = primary_rec_sha
    out_pose.interaction_summary["tri_arm_winner_source"] = win_item["source"]
    out_pose.interaction_summary["ca_drift_from_input_A"] = win_meta.get("ca_drift_from_input_A")
    if win_cnn is not None:
        out_pose.interaction_summary["cnn_pose_score"] = win_cnn
    if flex_meta.get("adopted"):
        out_pose.interaction_summary["flex_redock_adopted"] = True

    lmol_w = Chem.MolFromMolBlock(win_sdf, removeHs=True, sanitize=False)
    best_ctr = (
        np.asarray([list(lmol_w.GetConformer().GetAtomPosition(i)) for i in range(lmol_w.GetNumAtoms())], dtype=float).mean(axis=0).tolist()
        if (lmol_w is not None and lmol_w.GetNumConformers() > 0)
        else (win_cf.get("best_center") or [0.0, 0.0, 0.0])
    )
    out_poses = [out_pose]
    seen_sdfs = {win_sdf}
    for _, _, itm in scored_pool[1:]:
        sb = str(itm["sdf"])
        if sb in seen_sdfs:
            continue
        seen_sdfs.add(sb)
        po = itm["pose_obj"]
        s_alt = dict(getattr(po, "interaction_summary", None) or {})
        s_alt["is_recommended"] = False
        s_alt["is_primary_candidate"] = False
        s_alt["site_role"] = "alternate"
        s_alt["tri_arm_winner_source"] = itm["source"]
        out_poses.append(DockingPose(
            mode=len(out_poses) + 1,
            affinity=getattr(po, "affinity", None),
            rmsd_lb=0.0,
            rmsd_ub=0.0,
            pdbqt_content="",
            sdf_content=sb,
            interaction_summary=s_alt,
        ))

    rd = dict(win_cf.get("research_decision") or {})
    top_cid = str(out_pose.interaction_summary.get("research_candidate_id") or rd.get("primary_candidate_id") or _sha_text(win_sdf))
    out_pose.interaction_summary["research_candidate_id"] = top_cid
    out_pose.interaction_summary["is_recommended"] = True
    out_pose.interaction_summary["is_primary_candidate"] = True
    out_pose.interaction_summary["delivery_status"] = "qualified_candidate" if win_meta["pb_valid"] else "unavailable"
    rd.update({
        "protocol_version": "tri-arm-cofold-sprintc-v1",
        "delivery_candidate_id": top_cid,
        "primary_candidate_id": top_cid,
        "display_candidate_id": top_cid,
        "recommended_candidate_ids": [top_cid],
        "native_selection_trigger": f"tri_arm_cofold:{win_item['source']}",
    })

    return {
        "poses": out_poses,
        "ledger_rows": list(win_cf.get("ledger_rows") or []),
        "research_decision": rd,
        "primary_receptor_path": str(primary_rec_dest),
        "primary_receptor_sha256": primary_rec_sha,
        "best_center": best_ctr,
        "cofactor_ccds": list(win_cf.get("cofactor_ccds") or []),
        "pocket_anchor_meta": win_cf.get("pocket_anchor_meta"),
        "selected_pocket_source": win_item["source"],
        "p2rank_pockets_summary": p2_summary,
        "tri_arm_meta": {
            "arms_attempted": [k for k in arm_cf_results.keys() if not k.endswith("_err")],
            "arms_errors": {k: v for k, v in arm_cf_results.items() if k.endswith("_err")},
            "winner_source": win_item["source"],
            "winner_arbitration": win_meta,
            "xtb_rerank_applied": xtb_rerank_applied,
            "arbitration_rows": arb_rows,
        },
        "flex_redock_meta": flex_meta,
        "wall_s": round(time.time() - t0, 2),
    }
