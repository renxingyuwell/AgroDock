# -*- coding: utf-8 -*-
"""Unified dynamic path resolution for standalone AgroDock (zero user-home hardcoding)."""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable, List, Optional


def get_agrodock_root() -> Path:
    """Resolve the AgroDock repository root directory."""
    env_root = (os.environ.get("AGRODOCK_ROOT") or "").strip()
    if env_root and Path(env_root).is_dir():
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "backend").is_dir() and ((parent / "agrodock").is_dir() or (parent / "FREEZE_MANIFEST.json").is_file()):
            return parent
    return here.parents[3] if len(here.parents) > 3 else here.parent


def get_agrodock_home() -> Path:
    """Resolve the writable AgroDock model/data home directory (~/.agrodock by default)."""
    raw = (os.environ.get("AGRODOCK_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / ".agrodock").resolve()


def get_runtime_lib_dirs() -> List[str]:
    """Return candidate shared library directories (current env lib, /usr/local/lib, CUDA)."""
    dirs: List[str] = []
    py_lib = Path(sys.executable).resolve().parent.parent / "lib"
    if py_lib.is_dir():
        dirs.append(str(py_lib))
    conda_prefix = (os.environ.get("CONDA_PREFIX") or "").strip()
    if conda_prefix:
        c_lib = Path(conda_prefix) / "lib"
        if c_lib.is_dir() and str(c_lib) not in dirs:
            dirs.append(str(c_lib))
    for std in ("/opt/conda/envs/agrodock/lib", "/opt/conda/envs/agrodock-core/lib", "/usr/local/lib"):
        if Path(std).is_dir() and std not in dirs:
            dirs.append(std)
    return dirs


def build_runtime_env(extra: Optional[dict] = None) -> dict:
    """Build subprocess environment with dynamic LD_LIBRARY_PATH and PATH."""
    env = dict(os.environ)
    libs = get_runtime_lib_dirs()
    cur_ld = env.get("LD_LIBRARY_PATH", "")
    merged = [d for d in libs if d]
    if cur_ld:
        merged.append(cur_ld)
    if merged:
        env["LD_LIBRARY_PATH"] = ":".join(merged)
    py_bin = str(Path(sys.executable).resolve().parent)
    home_bin = str(get_agrodock_home() / "bin")
    cur_path = env.get("PATH", "")
    path_parts = [p for p in (home_bin, py_bin, cur_path) if p]
    env["PATH"] = ":".join(path_parts)
    if extra:
        env.update(extra)
    return env


def first_existing(candidates: Iterable[Optional[str | Path]], *, require_exec: bool = False) -> Optional[str]:
    """Return the first existing path or PATH-resolved command."""
    for item in candidates:
        if not item:
            continue
        s = str(item).strip()
        if not s:
            continue
        p = Path(s).expanduser()
        if p.exists():
            if not require_exec or p.is_dir() or os.access(p, os.X_OK):
                return str(p)
        resolved = shutil.which(s)
        if resolved:
            return resolved
    return None


def resolve_binary(names: Iterable[str], *, env_vars: Iterable[str] = (), extra_paths: Iterable[str | Path] = ()) -> Optional[str]:
    """Locate an executable across env vars, ~/.agrodock/bin, current Python bin, repo tools, and PATH."""
    cands: List[Optional[str | Path]] = []
    for ev in env_vars:
        cands.append(os.environ.get(ev))
    home = get_agrodock_home()
    root = get_agrodock_root()
    py_bin = Path(sys.executable).resolve().parent
    for nm in names:
        cands.append(home / "bin" / nm)
        cands.append(root / "backend" / "bin" / nm)
        cands.append(py_bin / nm)
    for ep in extra_paths:
        cands.append(ep)
    for nm in names:
        cands.append(shutil.which(nm))
        cands.append(nm)
    return first_existing(cands, require_exec=True)


def resolve_python_env(
    env_name: str,
    *,
    env_vars: Iterable[str] = (),
    fallback_import: Optional[str] = None,
) -> Optional[str]:
    """Locate a specialized Python interpreter via env vars, ~/.agrodock/venvs, conda envs, or current env."""
    cands: List[Optional[str | Path]] = [os.environ.get(ev) for ev in env_vars]
    home = get_agrodock_home()
    root = get_agrodock_root()
    py_dir = Path(sys.executable).resolve().parent
    conda_envs = py_dir.parent.parent
    cands.extend([
        home / "venvs" / env_name / "bin" / "python",
        home / "envs" / env_name / "bin" / "python",
        root / "backend" / ".venvs" / env_name / "bin" / "python",
        Path("/opt/agrodock/venvs") / env_name / "bin" / "python",
        conda_envs / env_name / "bin" / "python",
        conda_envs / f"agrodock-{env_name}" / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / env_name / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / env_name / "bin" / "python",
        Path.home() / "mambaforge" / "envs" / env_name / "bin" / "python",
    ])
    found = first_existing(cands, require_exec=True)
    if found:
        return found
    if fallback_import and importlib.util.find_spec(fallback_import) is not None:
        return sys.executable
    return None


def resolve_dir(rel_candidates: Iterable[str | Path], *, env_vars: Iterable[str] = ()) -> Optional[Path]:
    """Locate an external tool or model directory cleanly."""
    for ev in env_vars:
        val = (os.environ.get(ev) or "").strip()
        if val and Path(val).expanduser().is_dir():
            return Path(val).expanduser().resolve()
    home = get_agrodock_home()
    root = get_agrodock_root()
    for rc in rel_candidates:
        p = Path(rc).expanduser()
        if p.is_absolute():
            if p.is_dir():
                return p.resolve()
        else:
            for base in (home, home / "models", home / "external", root, root / "external"):
                cand = base / p
                if cand.is_dir():
                    return cand.resolve()
    return None


def resolve_boltz_cache() -> Path:
    """Resolve Boltz model & CCD cache directory."""
    d = resolve_dir(
        ["boltz", "models/boltz", Path.home() / ".boltz", "backend/.venvs/boltz/cache"],
        env_vars=("BOLTZ_CACHE", "AGRODOCK_BOLTZ_CACHE"),
    )
    return d or (get_agrodock_home() / "models" / "boltz")


def resolve_protenix_cache() -> Path:
    """Resolve Protenix cache directory."""
    d = resolve_dir(
        ["protenix", "models/protenix", "backend/.venvs/protenix/cache"],
        env_vars=("PROTENIX_ROOT_DIR", "AGRODOCK_PROTENIX_CACHE"),
    )
    return d or (get_agrodock_home() / "models" / "protenix")


def resolve_esm2_checkpoint() -> Path:
    """Resolve ESM-2 650M checkpoint path."""
    home = get_agrodock_home()
    torch_home = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch"))
    found = first_existing([
        os.environ.get("AGRODOCK_ESM2_CKPT"),
        os.environ.get("AGRODOCK_ESM2_CKPT"),
        home / "models" / "torch" / "hub" / "checkpoints" / "esm2_t33_650M_UR50D.pt",
        home / "models" / "esm2" / "esm2_t33_650M_UR50D.pt",
        torch_home / "hub" / "checkpoints" / "esm2_t33_650M_UR50D.pt",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "esm2_t33_650M_UR50D.pt",
    ])
    return Path(found) if found else (home / "models" / "esm2" / "esm2_t33_650M_UR50D.pt")
