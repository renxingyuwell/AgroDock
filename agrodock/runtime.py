# -*- coding: utf-8 -*-
"""AgroDock 独立运行时定位与核心冻结模块哈希校验（完全自包含，零外部宿主强依赖）。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

AGRODOCK_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = AGRODOCK_ROOT / "backend"
CORE_DIR = AGRODOCK_ROOT / "core"
FREEZE_MANIFEST_PATH = AGRODOCK_ROOT / "FREEZE_MANIFEST.json"


def discover_external_backend_root() -> Optional[Path]:
    """仅在用户显式指定 AGRODOCK_HOST_BACKEND 时返回可选扩展后端根目录。"""
    env_backend = (os.environ.get("AGRODOCK_HOST_BACKEND") or "").strip()
    if env_backend and Path(env_backend).is_dir():
        return Path(env_backend).resolve().parent
    return None


def ensure_runtime_paths() -> Path:
    """将 AgroDock 自身根目录与 backend/ 挂载至 sys.path，确保完全独立运行。"""
    if str(AGRODOCK_ROOT) not in sys.path:
        sys.path.insert(0, str(AGRODOCK_ROOT))
    if BACKEND_DIR.is_dir() and str(BACKEND_DIR) not in sys.path:
        sys.path.insert(1, str(BACKEND_DIR))
    os.environ.setdefault("AGRODOCK_ROOT", str(AGRODOCK_ROOT))
    ext_repo = discover_external_backend_root()
    if ext_repo is not None:
        ext_be = ext_repo / "backend"
        if ext_be.is_dir() and str(ext_be) not in sys.path:
            sys.path.append(str(ext_be))
    return AGRODOCK_ROOT


def verify_freeze_integrity() -> Dict[str, Any]:
    """校验独立仓库内 core/ 冻结副本与 backend/app/modules/analysis/ 的 SHA-256 一致性。"""
    if not FREEZE_MANIFEST_PATH.is_file():
        return {"ok": False, "reason": "manifest_missing", "mismatches": []}
    manifest = json.loads(FREEZE_MANIFEST_PATH.read_text(encoding="utf-8"))
    modules = manifest.get("frozen_modules") or {}
    mismatches = []
    checked = {}
    for fname, meta in modules.items():
        expected = str(meta.get("sha256") or "")
        local_p = CORE_DIR / fname
        if not local_p.is_file():
            mismatches.append({"file": fname, "issue": "local_core_missing"})
            continue
        actual_local = hashlib.sha256(local_p.read_bytes()).hexdigest()
        mirror_rel = meta.get("backend_mirror") or f"backend/app/modules/analysis/{fname}"
        mirror_p = AGRODOCK_ROOT / mirror_rel
        mirror_match = None
        if mirror_p.is_file():
            mirror_match = hashlib.sha256(mirror_p.read_bytes()).hexdigest() == expected
        if actual_local != expected or (mirror_match is False):
            mismatches.append({
                "file": fname,
                "expected": expected,
                "actual_local": actual_local,
                "mirror_match": mirror_match,
            })
        checked[fname] = {"local_ok": actual_local == expected, "mirror_match": mirror_match}
    return {
        "ok": len(mismatches) == 0 and len(modules) == 4,
        "checked": checked,
        "mismatches": mismatches,
    }
