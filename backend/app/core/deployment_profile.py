# -*- coding: utf-8 -*-
"""AgroDock 分级部署能力探测与三档硬件配置解析器（Fast / Standard / Pro）。

支持单代码库按本地硬件与可用依赖自动或手动选择三档运行模式：
- fast     : 轻量化高速初筛版（CPU / 4-8 GB GPU，单轮加速物理+3D-CNN+Rule D+农林四大机制）
- standard : 单卡主力科研版（12-16 GB VRAM，三范式共识 Boltz-2/DiffDock/GNINA + 校准结合/催化轴）
- pro      : 全栈旗舰攻坚版（20 GB+ VRAM，再加第四正交基座 Protenix、Ch6 双共折叠共识与深度IFD/FEP）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

PROFILE_ORDER: List[str] = ["fast", "standard", "pro"]

LEGACY_PROFILE_ALIASES: Dict[str, str] = {
    "core": "fast",
    "studio": "standard",
    "ultra": "pro",
    "strict": "pro",
}


def normalize_profile_key(profile_name: Optional[str]) -> Optional[str]:
    """将 fast/standard/pro 及旧别名 core/studio/ultra/strict 规范化。"""
    if not profile_name:
        return None
    key = str(profile_name).strip().lower()
    if key in PROFILE_ORDER:
        return key
    return LEGACY_PROFILE_ALIASES.get(key)


PROFILE_SPECS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "name": "AgroDock-Fast",
        "label_zh": "个人电脑高速初筛版（纯 CPU / 无需 GPU）",
        "label_en": "Desktop Fast Triage Edition (CPU-Only / No GPU Required)",
        "short_desc_zh": "纯 CPU 约 14–20 s/例高速初筛，覆盖多盒检索、PoseBusters 修复与四大农林机制审计。",
        "short_desc_en": "CPU-ready fast triage (~14–20 s/case) with multi-box search, PoseBusters repair, and 4 agro-mechanism audits.",
        "min_vram_gb": 0.0,
        "min_ram_gb": 16.0,
        "est_disk_gb": 4.0,
        "unoptimized_disk_gb": 20.5,
        "pose_est_wall_s": "~14–20 s/例 (CPU)",
        "pose_est_wall_en": "~14–20 s/case (CPU)",
        "mut_est_wall_s": "~3.8 s/对 (CPU)",
        "mut_est_wall_en": "~3.8 s/pair (CPU)",
        "frontend_ui_included": True,
        "scientific_reporting_included": True,
        "required_engines": [
            "vina_glue60",
            "p2rank",
            "propka3",
            "posebusters_venv",
        ],
        "optional_engines": ["gnina", "openmm", "xtb"],
        "highlights_zh": [
            "纯 CPU 高速物理检索（多盒 26 Å + 两阶段 3D-CNN）",
            "PoseBusters 合规修复 + 约束 MMFF94s 张力舒缓",
            "完整支持四大农林物理审计与 3.8 s/对快速抗性扫描",
        ],
        "highlights_en": [
            "Pure CPU fast physics search (multi-box 26 Å + two-stage 3D-CNN)",
            "PoseBusters compliance repair + restrained MMFF94s strain relaxation",
            "Full 4-pillar agro-physics audit & ~3.8 s/pair rapid resistance scan",
        ],
        "api_defaults": {
            "docking": {
                "tier": "fast",
                "docking_mode": "research",
                "native_two_call": False,
                "exhaustiveness": 16,
                "num_modes": 20,
                "size_x": 26.0,
                "size_y": 26.0,
                "size_z": 26.0,
                "enable_agro_microstate": True,
                "enable_agro_physics_audit": True,
                "enable_transmembrane_auto_dielectric": True,
            },
            "cofold": {
                "strategy": "none",
                "auto_p2rank_pocket_anchor": True,
                "enable_protenix_arm": False,
                "enable_xtb_rerank": False,
            },
            "mutation": {
                "allow_local_ifd": False,
                "enable_mutant_local_redock": False,
                "use_explicit_water_ensemble": False,
                "enable_xtb_rescore": False,
                "enable_alchemical_fep": False,
                "alchemical_mode": "fast",
                "use_mutant_cofold": False,
            },
            "mut_calibration_policy": {
                "use_vinardo_term": True,
                "use_cnn_term": True,
                "use_mmgbsa_term": False,
                "use_boltz2_aff": False,
                "enable_catalytic_axis": False,
            },
        },
    },
    "standard": {
        "name": "AgroDock-Standard",
        "label_zh": "单卡主力科研版（物理 + Boltz-2 双范式）",
        "label_en": "Single-GPU Research Edition (Physics + Boltz-2 Dual-Paradigm)",
        "short_desc_zh": "12 GB+ 显存主力科研版，结合多盒物理锚点与 Boltz-2 共折叠共识及双轴突变评估。",
        "short_desc_en": "12 GB+ VRAM flagship workbench uniting multi-box physics anchors, Boltz-2 co-folding consensus, and dual-axis mutation triage.",
        "min_vram_gb": 12.0,
        "min_ram_gb": 32.0,
        "est_disk_gb": 15.5,
        "unoptimized_disk_gb": 23.0,
        "pose_est_wall_s": "~140–155 s/例",
        "pose_est_wall_en": "~140–155 s/case",
        "mut_est_wall_s": "~8.4 s/对",
        "mut_est_wall_en": "~8.4 s/pair",
        "frontend_ui_included": True,
        "scientific_reporting_included": True,
        "required_engines": [
            "vina_glue60",
            "p2rank",
            "propka3",
            "openmm",
            "posebusters_venv",
            "gnina",
            "boltz_venv",
        ],
        "optional_engines": [],
        "highlights_zh": [
            "多盒物理锚点 + Boltz-2 共折叠双范式共振（免 DiffDock 提速 >2×）",
            "三维双范式共识仲裁 + Apo/Holo 构象探索性救援",
            "ESM-2 + Boltz-2 ipTM 门控双轴抗药性突变评估",
        ],
        "highlights_en": [
            "Multi-box physics anchors + Boltz-2 co-folding consensus (>2× faster without DiffDock)",
            "3D dual-paradigm consensus arbitration + exploratory Apo/Holo rescue",
            "ESM-2 + Boltz-2 ipTM gated dual-axis resistance mutation triage",
        ],
        "api_defaults": {
            "docking": {
                "tier": "standard",
                "docking_mode": "research",
                "native_two_call": False,
                "exhaustiveness": 16,
                "num_modes": 20,
                "enable_agro_microstate": True,
                "enable_agro_physics_audit": True,
                "enable_transmembrane_auto_dielectric": True,
            },
            "cofold": {
                "strategy": "dual_arm",
                "auto_p2rank_pocket_anchor": True,
                "enable_protenix_arm": False,
                "enable_xtb_rerank": False,
            },
            "mutation": {
                "allow_local_ifd": False,
                "enable_mutant_local_redock": False,
                "use_explicit_water_ensemble": False,
                "enable_xtb_rescore": False,
                "enable_alchemical_fep": False,
                "alchemical_mode": "fast",
                "use_mutant_cofold": False,
            },
            "mut_calibration_policy": {
                "use_vinardo_term": True,
                "use_cnn_term": True,
                "use_mmgbsa_term": False,
                "use_boltz2_aff": True,
                "enable_catalytic_axis": True,
            },
        },
    },
    "pro": {
        "name": "AgroDock-Pro",
        "label_zh": "全栈旗舰攻坚版（四范式 Ch0–Ch7 + IFD）",
        "label_en": "Full-Stack Flagship Edition (4-Paradigm Ch0–Ch7 + IFD)",
        "short_desc_zh": "20 GB+ 显存四范式全栈攻坚，含 Boltz-2 / DiffDock-L / Protenix、OpenMM IFD 及完整突变 FEP。",
        "short_desc_en": "20 GB+ VRAM full-stack solver with Boltz-2, DiffDock-L, Protenix, OpenMM IFD, and full mutation FEP.",
        "min_vram_gb": 20.0,
        "min_ram_gb": 64.0,
        "est_disk_gb": 21.0,
        "unoptimized_disk_gb": 42.0,
        "pose_est_wall_s": "~359 s/例",
        "pose_est_wall_en": "~359 s/case",
        "mut_est_wall_s": "~11.6 s/对",
        "mut_est_wall_en": "~11.6 s/pair",
        "frontend_ui_included": True,
        "scientific_reporting_included": True,
        "required_engines": [
            "vina_glue60",
            "p2rank",
            "propka3",
            "xtb",
            "openmm",
            "posebusters_venv",
            "gnina",
            "diffdock",
            "boltz_venv",
            "protenix_venv",
        ],
        "optional_engines": [],
        "highlights_zh": [
            "四范式全栈联合搜索（Vinardo/GNINA + Boltz-2 + DiffDock-L + Protenix）",
            "Ch0–Ch7 全通道高难例攻坚与 OpenMM IFD 诱导契合微调",
            "完整双轴突变评估（含 MM/GBSA、显式水帽与复合突变 FEP）",
        ],
        "highlights_en": [
            "4-paradigm joint search (Vinardo/GNINA + Boltz-2 + DiffDock-L + Protenix)",
            "Ch0–Ch7 hard-case routing + OpenMM IFD induced-fit refinement",
            "Full dual-axis mutation suite (MM/GBSA, explicit water cap & complex FEP)",
        ],
        "api_defaults": {
            "docking": {
                "tier": "pro",
                "docking_mode": "research",
                "native_two_call": True,
                "shared_physical_base_version": "v3",
                "exhaustiveness": 16,
                "num_modes": 20,
                "enable_agro_microstate": True,
                "enable_agro_physics_audit": True,
                "enable_transmembrane_auto_dielectric": True,
            },
            "cofold": {
                "strategy": "tri_arm",
                "auto_p2rank_pocket_anchor": True,
                "enable_protenix_arm": True,
                "enable_xtb_rerank": True,
            },
            "mutation": {
                "allow_local_ifd": True,
                "enable_mutant_local_redock": True,
                "use_explicit_water_ensemble": True,
                "enable_xtb_rescore": False,
                "enable_alchemical_fep": True,
                "alchemical_mode": "fast",
                "use_mutant_cofold": True,
            },
            "mut_calibration_policy": {
                "use_vinardo_term": True,
                "use_cnn_term": True,
                "use_mmgbsa_term": True,
                "use_boltz2_aff": True,
                "enable_catalytic_axis": True,
            },
        },
    },
}


def _read_ram_gb() -> float:
    """读取宿主机物理内存大小（GB）。"""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024 ** 3), 2)
    except (AttributeError, OSError, ValueError):
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / (1024 ** 2), 2)
    return 0.0


def probe_hardware() -> Dict[str, Any]:
    """探测 CPU 核数、系统内存及 NVIDIA GPU 显存。"""
    cpu_cores = int(os.cpu_count() or 1)
    ram_gb = _read_ram_gb()
    gpus: List[Dict[str, Any]] = []
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_disabled = cuda_env is not None and cuda_env.strip().lower() in ("", "-1", "none", "no")
    nvidia_smi = None if cuda_disabled else shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for raw in proc.stdout.strip().splitlines():
                    cols = [c.strip() for c in raw.split(",")]
                    if len(cols) >= 3:
                        try:
                            mem_mib = float(cols[2])
                        except ValueError:
                            mem_mib = 0.0
                        gpus.append(
                            {
                                "index": int(cols[0]) if cols[0].isdigit() else cols[0],
                                "name": cols[1],
                                "memory_mib": int(mem_mib),
                                "memory_gb": round(mem_mib / 1024.0, 2),
                            }
                        )
        except Exception:
            pass

    max_vram_gb = max((g["memory_gb"] for g in gpus), default=0.0)
    return {
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "gpu_count": len(gpus),
        "max_vram_gb": max_vram_gb,
        "gpus": gpus,
    }


def _first_existing(candidates: List[Optional[str]], require_exec: bool = False) -> Optional[str]:
    """返回候选路径列表中首个真实存在的路径或可执行程序。"""
    for item in candidates:
        if not item:
            continue
        p = Path(item)
        if p.exists():
            if not require_exec or p.is_dir() or os.access(p, os.X_OK):
                return str(p)
        resolved = shutil.which(item)
        if resolved:
            return resolved
    return None


def _discover_repo_root(repo_root: Optional[Path] = None) -> Path:
    """定位 AgroDock 仓库根目录：优先显式参数与环境变量，其次向上探测根目录。"""
    if repo_root is not None:
        return Path(repo_root)
    env_root = (os.environ.get("AGRODOCK_ROOT") or "").strip()
    if env_root and Path(env_root).is_dir():
        return Path(env_root)
    from app.core.runtime_paths import get_agrodock_root
    return get_agrodock_root()


def probe_engines(repo_root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """快速探测 10 项核心/扩展计算引擎的本地可用状态。"""
    from app.core.runtime_paths import (
        get_agrodock_home,
        resolve_binary,
        resolve_dir,
        resolve_python_env,
    )
    root = _discover_repo_root(repo_root)
    home = get_agrodock_home()

    vina_path = resolve_binary(
        ["vina"],
        env_vars=("AGRODOCK_VINA_BIN", "AGRODOCK_GLUE60_VINA"),
        extra_paths=(
            home / "bin/vina",
            root / "backend/bin/vina",
            "/usr/bin/vina",
            "/usr/local/bin/vina",
        ),
    )
    p2rank_path = resolve_binary(
        ["prank"],
        env_vars=("AGRODOCK_P2RANK_BIN",),
        extra_paths=(
            home / "external/p2rank_2.5.1/prank",
            root / "external/p2rank_2.5.1/prank",
            root / "backend/tools/p2rank/prank",
        ),
    )
    propka_path = resolve_binary(["propka3"], env_vars=("AGRODOCK_PROPKA_BIN",))
    xtb_path = resolve_binary(["xtb"], env_vars=("AGRODOCK_XTB_BIN",))

    openmm_spec = importlib.util.find_spec("openmm")
    openmm_path = str(openmm_spec.origin) if openmm_spec is not None else None

    val_py = resolve_python_env(
        "validation",
        env_vars=("AGRODOCK_VALIDATION_PYTHON",),
        fallback_import="posebusters",
    )
    if not val_py and importlib.util.find_spec("posebusters") is not None:
        val_py = sys.executable

    gnina_path = resolve_binary(
        ["gnina", "gnina.real"],
        env_vars=("AGRODOCK_GNINA_BIN",),
        extra_paths=(home / "bin/gnina", "/usr/local/bin/gnina"),
    )
    diffdock_dir = resolve_dir(
        ["DiffDock", "DiffDock-1.1", "external/DiffDock", "external/DiffDock-1.1"],
        env_vars=("AGRODOCK_DIFFDOCK_DIR", "DIFFDOCK_PATH"),
    )
    boltz_py = resolve_python_env(
        "boltz",
        env_vars=("AGRODOCK_BOLTZ_PYTHON",),
        fallback_import="boltz",
    )
    if not boltz_py:
        boltz_py = resolve_binary(["boltz"], env_vars=("AGRODOCK_BOLTZ_BIN",))
    protenix_py = resolve_python_env(
        "protenix",
        env_vars=("AGRODOCK_PROTENIX_PYTHON",),
        fallback_import="protenix",
    )
    if not protenix_py:
        protenix_py = resolve_binary(["protenix"], env_vars=("AGRODOCK_PROTENIX_BIN",))

    entries = {
        "vina_glue60": (vina_path, "fast", "物理对接主引擎 (Vina / Vina-Glue60)"),
        "p2rank": (p2rank_path, "fast", "无偏口袋探测与削平锚点 (P2Rank)"),
        "propka3": (propka_path, "fast", "口袋残基 pKa 与质子化审计 (PROPKA3)"),
        "posebusters_venv": (val_py, "fast", "化学立体几何物理合规校验 (PoseBusters)"),
        "gnina": (gnina_path, "fast", "3D-CNN 评分与多盒对接引擎 (Fast/Standard/Pro)"),
        "xtb": (xtb_path, "pro", "半经验量子重打分引擎 (GFN2-xTB，可选)"),
        "openmm": (openmm_path, "standard", "局部诱导契合精修与能量修复 (OpenMM)"),
        "boltz_venv": (boltz_py, "standard", "全原子共折叠与 ipTM 亲和力基座 (Boltz-2)"),
        "diffdock": (diffdock_dir, "pro", "SE(3) 扩散分子对接引擎 (DiffDock-L)"),
        "protenix_venv": (protenix_py, "pro", "第四正交共折叠与 Ch6 共识基座 (Protenix)"),
    }
    return {
        key: {
            "available": bool(path),
            "path": path,
            "tier": tier,
            "description_zh": desc,
        }
        for key, (path, tier, desc) in entries.items()
    }


def _check_profile_eligibility(
    profile_name: str,
    hardware: Dict[str, Any],
    engines: Dict[str, Dict[str, Any]],
) -> List[str]:
    """检查给定配置档位在当前环境下的硬阻塞原因列表。"""
    spec = PROFILE_SPECS[profile_name]
    reasons: List[str] = []
    max_vram = float(hardware.get("max_vram_gb", 0.0) or 0.0)
    ram_gb = float(hardware.get("ram_gb", 0.0) or 0.0)
    min_vram = float(spec["min_vram_gb"])
    hard_vram_floor = {"fast": 0.0, "standard": 10.0, "pro": 18.0}.get(profile_name, min_vram)
    hard_ram_floor = {"fast": 6.0, "standard": 14.0, "pro": 28.0}.get(profile_name, 8.0)

    if min_vram > 0 and max_vram + 0.2 < hard_vram_floor:
        reasons.append(
            f"显存不足：需 >= {hard_vram_floor:.0f} GB VRAM（推荐 {min_vram:.0f} GB），当前 {max_vram:.1f} GB"
        )
    if ram_gb > 0 and ram_gb + 0.5 < hard_ram_floor:
        reasons.append(
            f"内存不足：需 >= {hard_ram_floor:.0f} GB RAM，当前 {ram_gb:.1f} GB"
        )
    missing = [
        eng
        for eng in spec["required_engines"]
        if not (engines.get(eng) or {}).get("available", False)
    ]
    if missing:
        reasons.append(f"缺少必需引擎：{', '.join(missing)}")
    return reasons


def _check_profile_eligibility_en(
    profile_name: str,
    hardware: Dict[str, Any],
    engines: Dict[str, Dict[str, Any]],
) -> List[str]:
    """English counterpart of _check_profile_eligibility."""
    spec = PROFILE_SPECS[profile_name]
    reasons: List[str] = []
    max_vram = float(hardware.get("max_vram_gb", 0.0) or 0.0)
    ram_gb = float(hardware.get("ram_gb", 0.0) or 0.0)
    min_vram = float(spec["min_vram_gb"])
    hard_vram_floor = {"fast": 0.0, "standard": 10.0, "pro": 18.0}.get(profile_name, min_vram)
    hard_ram_floor = {"fast": 6.0, "standard": 14.0, "pro": 28.0}.get(profile_name, 8.0)

    if min_vram > 0 and max_vram + 0.2 < hard_vram_floor:
        reasons.append(
            f"Insufficient VRAM: requires ≥{hard_vram_floor:.0f} GB (recommended {min_vram:.0f} GB), detected {max_vram:.1f} GB"
        )
    if ram_gb > 0 and ram_gb + 0.5 < hard_ram_floor:
        reasons.append(
            f"Insufficient RAM: requires ≥{hard_ram_floor:.0f} GB, detected {ram_gb:.1f} GB"
        )
    missing = [
        eng
        for eng in spec["required_engines"]
        if not (engines.get(eng) or {}).get("available", False)
    ]
    if missing:
        reasons.append(f"Missing required engines: {', '.join(missing)}")
    return reasons


def _check_profile_borderline(
    profile_name: str,
    hardware: Dict[str, Any],
    engines: Dict[str, Dict[str, Any]],
) -> List[str]:
    """检查处于可运行但硬件接近下限（临界卡顿风险）的提示列表。"""
    spec = PROFILE_SPECS[profile_name]
    cpu_cores = int(hardware.get("cpu_cores", 1) or 1)
    ram_gb = float(hardware.get("ram_gb", 0.0) or 0.0)
    max_vram = float(hardware.get("max_vram_gb", 0.0) or 0.0)
    min_vram = float(spec["min_vram_gb"])
    min_ram = float(spec.get("min_ram_gb", 16.0) or 16.0)

    warnings: List[str] = []
    if profile_name == "fast" and cpu_cores < 4:
        warnings.append(f"CPU 核心偏少（{cpu_cores} 核），多盒物理检索耗时约延长 1.5–2×")
    if min_vram > 0 and max_vram < min_vram + 0.5:
        warnings.append(f"显存处于临界区（{max_vram:.1f} GB / 建议 ≥{min_vram:.0f} GB），大体系请勿并发提交以免 OOM 卡死")
    if ram_gb > 0 and ram_gb < min_ram - 2.0:
        warnings.append(f"系统内存接近下限（{ram_gb:.1f} GB / 建议 ≥{min_ram:.0f} GB），建议关闭其他大型进程")
    if profile_name == "fast" and not (engines.get("gnina") or {}).get("available", False):
        warnings.append("未检测到 gnina，将以纯 Vina-Glue60 物理引擎执行初筛")
    return warnings


def _check_profile_borderline_en(
    profile_name: str,
    hardware: Dict[str, Any],
    engines: Dict[str, Dict[str, Any]],
) -> List[str]:
    """English counterpart of _check_profile_borderline."""
    spec = PROFILE_SPECS[profile_name]
    cpu_cores = int(hardware.get("cpu_cores", 1) or 1)
    ram_gb = float(hardware.get("ram_gb", 0.0) or 0.0)
    max_vram = float(hardware.get("max_vram_gb", 0.0) or 0.0)
    min_vram = float(spec["min_vram_gb"])
    min_ram = float(spec.get("min_ram_gb", 16.0) or 16.0)

    warnings: List[str] = []
    if profile_name == "fast" and cpu_cores < 4:
        warnings.append(f"Low CPU core count ({cpu_cores} cores); multi-box physics search may take 1.5–2× longer")
    if min_vram > 0 and max_vram < min_vram + 0.5:
        warnings.append(f"VRAM near lower bound ({max_vram:.1f} GB / ≥{min_vram:.0f} GB advised); avoid concurrent large runs")
    if ram_gb > 0 and ram_gb < min_ram - 2.0:
        warnings.append(f"System RAM near floor ({ram_gb:.1f} GB / ≥{min_ram:.0f} GB advised); close heavy background jobs")
    if profile_name == "fast" and not (engines.get("gnina") or {}).get("available", False):
        warnings.append("gnina not detected; running Fast triage with Vina-Glue60 physics search")
    return warnings


def _format_hardware_summary(hw: Dict[str, Any]) -> str:
    gpus = hw.get("gpus") or []
    cpu_cores = int(hw.get("cpu_cores") or 1)
    ram_gb = float(hw.get("ram_gb") or 0.0)
    if gpus:
        top_gpu = max(gpus, key=lambda g: float(g.get("memory_gb") or 0.0))
        g_name = str(top_gpu.get("name") or "NVIDIA GPU").replace("NVIDIA GeForce ", "")
        g_vram = float(top_gpu.get("memory_gb") or 0.0)
        gpu_part = f"{len(gpus)}× {g_name} ({g_vram:.0f} GB)"
    else:
        gpu_part = "纯 CPU 模式"
    return f"{gpu_part} · {cpu_cores} 核 · {ram_gb:.0f} GB RAM"


def _format_hardware_summary_en(hw: Dict[str, Any]) -> str:
    gpus = hw.get("gpus") or []
    cpu_cores = int(hw.get("cpu_cores") or 1)
    ram_gb = float(hw.get("ram_gb") or 0.0)
    if gpus:
        top_gpu = max(gpus, key=lambda g: float(g.get("memory_gb") or 0.0))
        g_name = str(top_gpu.get("name") or "NVIDIA GPU").replace("NVIDIA GeForce ", "")
        g_vram = float(top_gpu.get("memory_gb") or 0.0)
        gpu_part = f"{len(gpus)}× {g_name} ({g_vram:.0f} GB)"
    else:
        gpu_part = "CPU-Only Mode"
    return f"{gpu_part} · {cpu_cores} Cores · {ram_gb:.0f} GB RAM"


def resolve_deployment_profile(
    requested_profile: Optional[str] = None,
    hardware: Optional[Dict[str, Any]] = None,
    engines: Optional[Dict[str, Dict[str, Any]]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """根据显式请求、硬件能力与本地引擎解析实际可运行的 AgroDock 部署档位（fast/standard/pro）。"""
    raw_in = (requested_profile or os.environ.get("AGRODOCK_PROFILE") or "auto").strip().lower()
    raw_req = "auto" if raw_in == "auto" else (normalize_profile_key(raw_in) or "auto")

    hw = hardware if hardware is not None else probe_hardware()
    eng = engines if engines is not None else probe_engines(repo_root=repo_root)

    eligibility = {
        name: _check_profile_eligibility(name, hw, eng)
        for name in PROFILE_ORDER
    }
    eligibility_en = {
        name: _check_profile_eligibility_en(name, hw, eng)
        for name in PROFILE_ORDER
    }
    borderlines = {
        name: ([] if eligibility[name] else _check_profile_borderline(name, hw, eng))
        for name in PROFILE_ORDER
    }
    borderlines_en = {
        name: ([] if eligibility[name] else _check_profile_borderline_en(name, hw, eng))
        for name in PROFILE_ORDER
    }

    recommended = "fast"
    for candidate in reversed(PROFILE_ORDER):
        if not eligibility[candidate] and not borderlines[candidate]:
            recommended = candidate
            break
    else:
        for candidate in reversed(PROFILE_ORDER):
            if not eligibility[candidate]:
                recommended = candidate
                break

    degraded_reasons: List[str] = []
    degraded_reasons_en: List[str] = []
    if raw_req == "auto":
        effective = recommended
        if eligibility["fast"] and effective == "fast":
            degraded_reasons.extend(eligibility["fast"])
            degraded_reasons_en.extend(eligibility_en["fast"])
    else:
        req_idx = PROFILE_ORDER.index(raw_req)
        effective = "fast"
        found_eligible = False
        for idx in range(req_idx, -1, -1):
            cand = PROFILE_ORDER[idx]
            if not eligibility[cand]:
                effective = cand
                found_eligible = True
                break
        if eligibility[raw_req]:
            degraded_reasons.extend(eligibility[raw_req])
            degraded_reasons_en.extend(eligibility_en[raw_req])
            if found_eligible and effective != raw_req:
                degraded_reasons.append(f"已自动降级为当前可稳定运行的 AgroDock-{effective.capitalize()} 档位")
                degraded_reasons_en.append(f"Automatically downgraded to AgroDock-{effective.capitalize()} for stable execution")

    spec_eff = PROFILE_SPECS[effective]
    all_profiles_summary = {}
    for name, s in PROFILE_SPECS.items():
        blockers = eligibility[name]
        blockers_en = eligibility_en[name]
        bwarnings = borderlines[name]
        bwarnings_en = borderlines_en[name]
        missing = [e for e in s["required_engines"] if not (eng.get(e) or {}).get("available", False)]
        r_status = "blocked" if blockers else ("borderline" if bwarnings else "ready")
        install_hint = f"python -m agrodock.cli fetch-models --profile {name}" if missing else None
        all_profiles_summary[name] = {
            "tier_id": name,
            "name": s["name"],
            "label_zh": s["label_zh"],
            "label_en": s["label_en"],
            "short_desc_zh": s["short_desc_zh"],
            "short_desc_en": s["short_desc_en"],
            "min_vram_gb": s["min_vram_gb"],
            "min_ram_gb": s["min_ram_gb"],
            "est_disk_gb": s["est_disk_gb"],
            "unoptimized_disk_gb": s["unoptimized_disk_gb"],
            "pose_est_wall_s": s["pose_est_wall_s"],
            "pose_est_wall_en": s["pose_est_wall_en"],
            "mut_est_wall_s": s["mut_est_wall_s"],
            "mut_est_wall_en": s["mut_est_wall_en"],
            "frontend_ui_included": s["frontend_ui_included"],
            "scientific_reporting_included": s["scientific_reporting_included"],
            "eligible": len(blockers) == 0,
            "readiness_status": r_status,
            "blockers": blockers,
            "blockers_en": blockers_en,
            "borderline_warnings": bwarnings,
            "borderline_warnings_en": bwarnings_en,
            "missing_engines": missing,
            "install_hint": install_hint,
            "highlights_zh": s["highlights_zh"],
            "highlights_en": s["highlights_en"],
            "required_engines": s["required_engines"],
        }

    return {
        "schema_version": "agrodock-profile-v2",
        "brand": "AgroDock",
        "requested_profile": raw_req,
        "requested_raw": raw_in,
        "effective_profile": effective,
        "effective_name": spec_eff["name"],
        "recommended_profile": recommended,
        "recommended_name": PROFILE_SPECS[recommended]["name"],
        "effective_label_zh": spec_eff["label_zh"],
        "effective_label_en": spec_eff["label_en"],
        "hardware_summary_zh": _format_hardware_summary(hw),
        "hardware_summary_en": _format_hardware_summary_en(hw),
        "frontend_ui_included": spec_eff["frontend_ui_included"],
        "scientific_reporting_included": spec_eff["scientific_reporting_included"],
        "degraded": effective != raw_req if raw_req != "auto" else False,
        "degraded_reasons": degraded_reasons,
        "degraded_reasons_en": degraded_reasons_en,
        "remote_cofold_url": (os.environ.get("AGRODOCK_REMOTE_COFOLD_URL") or "").strip() or None,
        "hardware": hw,
        "engines": eng,
        "active_api_defaults": spec_eff["api_defaults"],
        "all_profiles": all_profiles_summary,
    }


def format_doctor_report_zh(report: Dict[str, Any]) -> str:
    """将环境诊断字典格式化为简体中文终端报告。"""
    hw = report["hardware"]
    lines = [
        "=== AgroDock 分层部署诊断报告 ===",
        f"请求档位: {report['requested_profile']} | 推荐档位: {report['recommended_profile']} ({report['recommended_name']}) | 实际生效: {report['effective_profile']} ({report['effective_label_zh']})",
        f"硬件环境: CPU {hw['cpu_cores']} 核 | 内存 {hw['ram_gb']} GB | GPU {hw['gpu_count']} 块 (最高 {hw['max_vram_gb']} GB VRAM)",
    ]
    if report["remote_cofold_url"]:
        lines.append(f"远程共折叠卸载地址: {report['remote_cofold_url']}")
    if report["degraded_reasons"]:
        lines.append("降级/提示原因:")
        for r in report["degraded_reasons"]:
            lines.append(f"  - {r}")
    lines.append("\n[引擎可用性清单]")
    for k, meta in report["engines"].items():
        status = "OK  " if meta["available"] else "MISS"
        path_txt = meta["path"] or "-"
        lines.append(f"  [{status}] {k:<16} ({meta['tier']:<8}) | {meta['description_zh']} -> {path_txt}")
    lines.append("\n[三档支持评估]")
    for p in PROFILE_ORDER:
        info = report["all_profiles"][p]
        mark = "就绪" if info["eligible"] else "受限"
        lines.append(
            f"  - {info['name']:<18} ({info['label_zh']}) | >= {info['min_vram_gb']:.0f} GB VRAM, {info['pose_est_wall_s']} -> [{mark}]"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroDock 部署能力探测工具")
    parser.add_argument(
        "--profile",
        default=None,
        choices=["auto", *PROFILE_ORDER, *LEGACY_PROFILE_ALIASES.keys()],
        help="目标部署档位（fast/standard/pro，兼容 core/studio/ultra/strict）",
    )
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    args = parser.parse_args()
    result = resolve_deployment_profile(requested_profile=args.profile)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report_zh(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
