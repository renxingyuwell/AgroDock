# -*- coding: utf-8 -*-
"""AgroDock 独立三档硬件探测与能力规格解析器。"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from agrodock.runtime import AGRODOCK_ROOT, ensure_runtime_paths

_FALLBACK_SPECS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "name": "AgroDock-Fast",
        "label_zh": "个人电脑高速初筛版（纯 CPU / 无需 GPU）",
        "min_vram_gb": 0.0,
        "min_ram_gb": 16.0,
        "est_disk_gb": 4.0,
        "pose_est_wall_s": "~14–20 s/例 (CPU)",
        "mut_est_wall_s": "~3.8 s/对 (CPU)",
        "required_engines": ["vina_glue60", "p2rank", "propka3", "posebusters_venv"],
    },
    "standard": {
        "name": "AgroDock-Standard",
        "label_zh": "单卡主力科研版（物理 + Boltz-2 双范式）",
        "min_vram_gb": 12.0,
        "min_ram_gb": 32.0,
        "est_disk_gb": 15.5,
        "pose_est_wall_s": "~140–155 s/例",
        "mut_est_wall_s": "~8.4 s/对",
        "required_engines": ["vina_glue60", "p2rank", "propka3", "openmm", "posebusters_venv", "gnina", "boltz_venv"],
    },
    "pro": {
        "name": "AgroDock-Pro",
        "label_zh": "全栈旗舰攻坚版（全机制多盒物理 + 四范式 Ch0–Ch7 + IFD）",
        "min_vram_gb": 20.0,
        "min_ram_gb": 64.0,
        "est_disk_gb": 21.0,
        "pose_est_wall_s": "~359 s/例",
        "mut_est_wall_s": "~11.6 s/对",
        "shared_physical_base_version": "v3",
        "required_engines": ["vina_glue60", "p2rank", "propka3", "xtb", "openmm", "posebusters_venv", "gnina", "diffdock", "boltz_venv", "protenix_venv"],
    },
}


def resolve_profiles(requested_profile: Optional[str] = None) -> Dict[str, Any]:
    """解析 AgroDock 当前软硬件支持档位。"""
    ensure_runtime_paths()
    try:
        from app.core.deployment_profile import resolve_deployment_profile

        return resolve_deployment_profile(requested_profile=requested_profile, repo_root=AGRODOCK_ROOT)
    except ImportError:
        cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        cuda_disabled = cuda_env is not None and cuda_env.strip().lower() in ("", "-1", "none", "no")
        gpu_count = 0
        max_vram = 0.0
        if not cuda_disabled and shutil.which("nvidia-smi"):
            try:
                p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False,
                )
                if p.returncode == 0 and p.stdout.strip():
                    vals = [float(x.strip()) / 1024.0 for x in p.stdout.strip().splitlines() if x.strip()]
                    gpu_count = len(vals)
                    max_vram = round(max(vals, default=0.0), 2)
            except Exception:
                pass
        rec = "pro" if max_vram >= 19.5 else ("standard" if max_vram >= 11.5 else "fast")
        req = (requested_profile or "auto").strip().lower()
        eff = rec if req == "auto" else (req if req in _FALLBACK_SPECS else "fast")
        if _FALLBACK_SPECS[eff]["min_vram_gb"] > max_vram + 0.5:
            eff = rec
        return {
            "schema_version": "agrodock-profile-v2",
            "brand": "AgroDock",
            "requested_profile": req,
            "recommended_profile": rec,
            "recommended_name": _FALLBACK_SPECS[rec]["name"],
            "effective_profile": eff,
            "effective_name": _FALLBACK_SPECS[eff]["name"],
            "hardware": {"cpu_cores": os.cpu_count() or 1, "gpu_count": gpu_count, "max_vram_gb": max_vram},
            "all_profiles": {
                k: {**v, "tier_id": k, "eligible": (max_vram + 0.5 >= v["min_vram_gb"])}
                for k, v in _FALLBACK_SPECS.items()
            },
        }


def doctor_text(requested_profile: Optional[str] = None) -> str:
    ensure_runtime_paths()
    try:
        from app.core.deployment_profile import format_doctor_report_zh, resolve_deployment_profile

        report = resolve_deployment_profile(requested_profile=requested_profile, repo_root=AGRODOCK_ROOT)
        return format_doctor_report_zh(report)
    except ImportError:
        rep = resolve_profiles(requested_profile)
        hw = rep["hardware"]
        return (
            f"=== AgroDock 独立运行诊断 ===\n"
            f"推荐档位: {rep['recommended_name']} | 当前可用: {rep['effective_name']}\n"
            f"硬件: CPU {hw['cpu_cores']} 核 | GPU {hw['gpu_count']} 块 ({hw['max_vram_gb']} GB VRAM)"
        )
