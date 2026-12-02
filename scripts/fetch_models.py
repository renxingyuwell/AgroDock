#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AgroDock 外置开源工具与模型权重按需拉取脚本（严格对齐 Fast / Standard / Pro 三档，支持跨平台探测）。

设计原则：
- 不捆绑分发第三方模型权重，统一由官方上游按需拉取至 ~/.agrodock（或 --target-dir）。
- fast     : 下载并自动裁剪 P2Rank v2.5.1（只留 default / alphafold / _score_transform）；在 Linux x86_64 上下载 GNINA v1.3.2 预编译二进制。
- standard : 在 fast 基础上，拉取 Boltz-2 核心权重 (boltz2_conf.ckpt 2.2 GB + boltz2_aff.ckpt 2.0 GB + mols.tar 1.8 GB，解压后自动删除 .tar) 与 ESM-2 650M 权重 (2.5 GB)。
- pro      : 在 standard 基础上，拉取 DiffDock v1.1 精简推理源码与权重，以及 Protenix v1.0.0 权重 (1.4 GB) 与 PDB CCD 组件库 (common/)。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional


TIER_ORDER = ("fast", "standard", "pro")

ASSET_PLAN: Dict[str, List[Dict[str, str]]] = {
    "fast": [
        {
            "name": "p2rank_2.5.1",
            "kind": "tar_slim_dir",
            "rel_path": "external/p2rank_2.5.1.tar.gz",
            "target_dir": "external/p2rank_2.5.1",
            "url": "https://github.com/rdk/p2rank/releases/download/2.5.1/p2rank_2.5.1.tar.gz",
            "est_gb": "0.12",
            "note": "P2Rank v2.5.1 口袋定位器（自动裁除 test_data 与闲置模型，仅留 default/alphafold/_score_transform）",
        },
        {
            "name": "gnina_v1.3.2_linux_bin",
            "kind": "binary",
            "os_arch": "linux-x86_64",
            "rel_path": "bin/gnina",
            "url": "https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2",
            "est_gb": "1.43",
            "note": "GNINA v1.3.2 官方 Linux x86_64 预编译二进制（Vinardo + 3D-CNN 评分）",
        },
    ],
    "standard": [
        {
            "name": "boltz2_conf.ckpt",
            "kind": "file",
            "rel_path": "models/boltz/boltz2_conf.ckpt",
            "url": "https://model-cdn.boltz.bio/boltz2_conf.ckpt",
            "est_gb": "2.20",
            "note": "Boltz-2 全原子共折叠构象权重",
        },
        {
            "name": "boltz2_aff.ckpt",
            "kind": "file",
            "rel_path": "models/boltz/boltz2_aff.ckpt",
            "url": "https://model-cdn.boltz.bio/boltz2_aff.ckpt",
            "est_gb": "2.00",
            "note": "Boltz-2 ipTM 门控亲和力头权重（AgroDock-Standard 抗药性双轴评分必需）",
        },
        {
            "name": "boltz_mols.tar",
            "kind": "tar_extract_dir",
            "rel_path": "models/boltz/mols.tar",
            "target_dir": "models/boltz/mols",
            "url": "https://model-cdn.boltz.bio/mols.tar",
            "est_gb": "1.80",
            "note": "CCD 标准配体拓扑库（解压完毕自动删除 .tar 省 1.8 GB）",
        },
        {
            "name": "esm2_t33_650M_UR50D.pt",
            "kind": "file",
            "rel_path": "models/esm2/esm2_t33_650M_UR50D.pt",
            "url": "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",
            "est_gb": "2.50",
            "note": "ESM-2 650M 蛋白语言模型权重（催化进化辅助轴必需）",
        },
    ],
    "pro": [
        {
            "name": "diffdock_v1.1_repo",
            "kind": "tar_extract_dir",
            "rel_path": "external/DiffDock-1.1.tar.gz",
            "target_dir": "external/DiffDock-1.1",
            "url": "https://github.com/gcorso/DiffDock/archive/refs/tags/v1.1.tar.gz",
            "est_gb": "0.02",
            "note": "DiffDock v1.1 MIT 官方推理源码框架",
        },
        {
            "name": "diffdock_v1.1_weights",
            "kind": "zip_extract_dir",
            "rel_path": "external/DiffDock-1.1/workdir/v1.1/diffdock_models.zip",
            "target_dir": "external/DiffDock-1.1/workdir/v1.1",
            "url": "https://github.com/gcorso/DiffDock/releases/download/v1.1/diffdock_models.zip",
            "est_gb": "0.26",
            "note": "DiffDock-L v1.1 Score & Confidence 官方扩散模型权重",
        },
        {
            "name": "protenix_base_default_v1.0.0.pt",
            "kind": "file",
            "rel_path": "models/protenix/checkpoint/protenix_base_default_v1.0.0.pt",
            "url": "https://af3-dev.tos-cn-beijing.volces.com/release_model/protenix_base_default_v1.0.0.pt",
            "est_gb": "1.40",
            "note": "Protenix v2.0.0 核心共折叠权重（Ch6 双共折叠共识专用）",
        },
        {
            "name": "protenix_ccd_components.cif",
            "kind": "file",
            "rel_path": "models/protenix/common/components.cif",
            "url": "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif",
            "est_gb": "0.47",
            "note": "RCSB PDB 完整 CCD 化学组分字典（供 Protenix 与 Meeko 离线残基模板注入）",
        },
    ],
}


def _detect_platform_tag(override: Optional[str] = None) -> str:
    """识别当前 OS 与 CPU 架构，返回规范化平台标签（如 linux-x86_64、darwin-arm64）。"""
    if override and override.strip():
        return override.strip().lower()
    sys_name = platform.system().lower()
    if sys_name.startswith("linux"):
        os_tag = "linux"
    elif sys_name == "darwin":
        os_tag = "darwin"
    elif sys_name.startswith("win"):
        os_tag = "windows"
    else:
        os_tag = sys_name or "unknown"

    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        arch_tag = "x86_64"
    elif mach in ("arm64", "aarch64"):
        arch_tag = "arm64"
    else:
        arch_tag = mach or "unknown"
    return f"{os_tag}-{arch_tag}"


def _slim_p2rank_dir(p2_dir: Path) -> None:
    test_data = p2_dir / "test_data"
    if test_data.is_dir():
        shutil.rmtree(test_data, ignore_errors=True)
    models_dir = p2_dir / "models"
    keep = {"default", "alphafold", "_score_transform", "readme.md"}
    if models_dir.is_dir():
        for child in list(models_dir.iterdir()):
            if child.name not in keep:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)


def _apply_mirror(url: str, mirror_prefix: Optional[str]) -> str:
    prefix = (mirror_prefix or "").strip().rstrip("/")
    if not prefix:
        return url
    if url.startswith("https://github.com/") or url.startswith("https://raw.githubusercontent.com/"):
        return f"{prefix}/{url}"
    return url


def _download_file(url: str, dst: Path, *, max_retries: int = 5, timeout_s: int = 60) -> None:
    """支持 HTTP Range 断点续传、指数退避重试与进度提示的稳健下载器。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = tmp.stat().st_size if tmp.is_file() else 0
            headers = {"User-Agent": "AgroDock-ModelFetcher/1.0"}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing_bytes > 0:
                    mode = "ab"
                    downloaded = existing_bytes
                else:
                    mode = "wb"
                    downloaded = 0
                content_len = resp.headers.get("Content-Length")
                total = (downloaded + int(content_len)) if (content_len and content_len.isdigit()) else None

                last_report = 0
                with tmp.open(mode) as fh:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_report >= 5 * 1024 * 1024:
                            mb = downloaded / (1024 * 1024)
                            if total:
                                pct = downloaded * 100.0 / total
                                print(f"  [{dst.name}] {mb:.1f} MB ({pct:.1f}%)", file=sys.stderr, flush=True)
                            else:
                                print(f"  [{dst.name}] {mb:.1f} MB", file=sys.stderr, flush=True)
                            last_report = downloaded
            shutil.move(str(tmp), str(dst))
            return
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
            last_err = exc
            if attempt < max_retries:
                wait_s = min(30, 2 ** attempt)
                print(f"  [重试 {attempt}/{max_retries}] {dst.name} 下载受阻 ({exc})，{wait_s}s 后断点续传...", file=sys.stderr, flush=True)
                time.sleep(wait_s)
    raise RuntimeError(f"下载失败 ({dst.name}): {last_err}")


def fetch_tier_assets(
    tier: str,
    target_dir: Path,
    dry_run: bool = False,
    mirror_prefix: Optional[str] = None,
    platform_override: Optional[str] = None,
    skip_gnina: bool = False,
) -> Dict[str, Any]:
    norm = tier.strip().lower()
    if norm not in TIER_ORDER:
        raise ValueError(f"Unsupported tier: {tier}")
    max_idx = TIER_ORDER.index(norm)
    items: List[Dict[str, str]] = []
    for idx in range(max_idx + 1):
        items.extend(ASSET_PLAN[TIER_ORDER[idx]])

    plat_tag = _detect_platform_tag(platform_override)
    effective_mirror = (mirror_prefix if mirror_prefix is not None else os.environ.get("AGRODOCK_MIRROR_PREFIX", "")).strip() or None

    target_dir = Path(target_dir).expanduser().resolve()
    actions: List[Dict[str, Any]] = []
    total_gb = 0.0
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)

    skipped_gnina = False
    for item in items:
        req_arch = item.get("os_arch")
        if (item["name"] == "gnina_v1.3.2_linux_bin" and skip_gnina) or (req_arch and req_arch != plat_tag):
            skipped_gnina = skipped_gnina or (item["name"] == "gnina_v1.3.2_linux_bin")
            reason = (
                "skipped_by_flag"
                if skip_gnina
                else f"platform_mismatch ({plat_tag} != {req_arch}; GNINA v1.3.2 prebuilt binary requires linux-x86_64)"
            )
            actions.append({
                "item": item["name"],
                "status": "skipped_unsupported_platform",
                "platform": plat_tag,
                "reason": reason,
            })
            continue

        total_gb += float(item.get("est_gb") or 0.0)
        kind = item["kind"]
        dst = target_dir / item["rel_path"]
        out_dir = target_dir / item["target_dir"] if "target_dir" in item else None
        fetch_url = _apply_mirror(item["url"], effective_mirror)

        if out_dir and out_dir.is_dir() and any(out_dir.iterdir()):
            actions.append({"item": item["name"], "status": "already_present", "path": str(out_dir)})
            continue
        if dst.is_file() and not out_dir:
            actions.append({"item": item["name"], "status": "already_present", "path": str(dst)})
            continue

        if dry_run:
            actions.append({
                "item": item["name"],
                "status": "planned_download",
                "url": fetch_url,
                "dst": str(out_dir or dst),
                "est_gb": float(item["est_gb"]),
                "note": item["note"],
            })
            continue

        _download_file(fetch_url, dst)
        if kind == "binary":
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            actions.append({"item": item["name"], "status": "downloaded_executable", "path": str(dst)})
        elif kind in ("tar_extract_dir", "tar_slim_dir") and out_dir is not None:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(dst, "r:*") as tf:
                tf.extractall(out_dir.parent)
            dst.unlink(missing_ok=True)
            if kind == "tar_slim_dir":
                _slim_p2rank_dir(out_dir)
            if item["name"] == "diffdock_v1.1_repo":
                alias_dir = out_dir.parent / "DiffDock"
                if not alias_dir.exists():
                    try:
                        alias_dir.symlink_to(out_dir.name)
                    except OSError:
                        pass
            actions.append({"item": item["name"], "status": "extracted_and_cleaned", "path": str(out_dir)})
        elif kind == "zip_extract_dir" and out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dst, "r") as zf:
                zf.extractall(out_dir)
            dst.unlink(missing_ok=True)
            actions.append({"item": item["name"], "status": "extracted_and_cleaned", "path": str(out_dir)})
        else:
            actions.append({"item": item["name"], "status": "downloaded", "path": str(dst)})

    note = ""
    if norm == "pro":
        note = "Pro 档已包含 DiffDock v1.1 与 Protenix 模型清单；若 DiffDock 环境变量尚未设置，可设 AGRODOCK_DIFFDOCK_DIR=~/.agrodock/external/DiffDock-1.1。"

    platform_note = ""
    if skipped_gnina:
        platform_note = (
            f"当前平台 ({plat_tag}) 不适用 GNINA 预编译二进制，已跳过 gnina 下载；"
            "原生运行时将自动使用 AutoDock Vina + P2Rank（Fast 物理检索路径）；如需完整 GNINA 3D-CNN 评分，建议使用 Docker Compose (--platform linux/amd64)。"
        )

    return {
        "tier": norm,
        "platform": plat_tag,
        "target_dir": str(target_dir),
        "dry_run": dry_run,
        "mirror_prefix": effective_mirror or "",
        "est_download_gb": round(total_gb, 2),
        "actions": actions,
        "note": note,
        "platform_note": platform_note,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AgroDock 按档位按需拉取最小第三方二进制与模型权重")
    ap.add_argument("--tier", required=True, choices=list(TIER_ORDER))
    ap.add_argument("--target-dir", default=os.path.expanduser("~/.agrodock"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mirror-prefix", default="", help="可选 GitHub 下载加速镜像前缀，例如 https://ghfast.top")
    ap.add_argument("--platform-override", default="", help="可选覆盖平台检测标签，例如 linux-x86_64 或 darwin-arm64")
    ap.add_argument("--skip-gnina", action="store_true", help="跳过下载 2.0 GB GNINA 二进制（纯 Vina 轻量部署）")
    args = ap.parse_args()
    res = fetch_tier_assets(
        args.tier,
        Path(args.target_dir),
        dry_run=args.dry_run,
        mirror_prefix=args.mirror_prefix or None,
        platform_override=args.platform_override or None,
        skip_gnina=args.skip_gnina,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
