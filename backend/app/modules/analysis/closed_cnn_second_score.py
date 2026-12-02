"""Closed-SDF GNINA score-only second score for glue-route pools ().

For pools searched by Vina (glue route) the search-time CNN is unavailable;
scoring the chemistry-complete pool SDFs with ``gnina --score_only`` adds an
independent second ranking without moving coordinates (verified in E03: input
SDF bytes are never modified, scores-only mode writes no structure).

Contract:
- bounded budget (default 120 wall s per task); failures are reported, never
  fabricated; cache key binds (pose content, receptor content, gnina version)
  under the task work dir.
- used ONLY for alternates/consistency reporting and conditional-alternate
  disagreement order - the production primary is untouched.
"""
import hashlib
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

GNINA = "/usr/local/bin/gnina"
_CACHE_NAME = "closed_cnn_second_score_cache.json"


def _gnina_version() -> str:
    try:
        p = subprocess.run([GNINA, "--version"], capture_output=True, text=True, timeout=20)
        return ((p.stdout or "") + (p.stderr or "")).strip().splitlines()[-1][:60]
    except Exception:
        return "unknown"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def score_closed_sdfs(rows: List[Dict], receptor_path: str, work_dir: Path,
                      *, box: Optional[Dict] = None, budget_wall_s: float = 120.0,
                      cpu: int = 2) -> Dict:
    """Score ``rows`` = [{id, sdf_text}] with gnina --score_only.

    Returns {status, source, scores: {id: {cnn, cnn_affinity}}, coverage,
    actual_cost}.  Cache binds pose+receptor+version; rows lacking a finite
    CNNscore stay missing (never fabricated).
    """
    t0 = time.monotonic()
    receptor_txt = Path(receptor_path).read_text()
    r_sha = _sha(receptor_txt)
    ver = _gnina_version()
    cache_p = work_dir / _CACHE_NAME
    cache = {}
    if cache_p.is_file():
        try:
            cache = json.loads(cache_p.read_text())
        except Exception:
            cache = {}
    scores: Dict[str, Dict[str, float]] = {}
    pending = []
    for r in rows:
        key = f"{_sha(r['sdf_text'])}:{r_sha[:12]}:{ver}"
        hit = cache.get(key)
        if isinstance(hit, dict) and "cnn" in hit:
            scores[r["id"]] = {"cnn": hit["cnn"], "cnn_affinity": hit.get("cnn_affinity")}
        else:
            pending.append((r, key))
    n_requested = len(rows)
    spent = 0.0
    for r, key in pending:
        if time.monotonic() - t0 > budget_wall_s:
            break
        tmp = None
        try:
            tf = tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False)
            tf.write(r["sdf_text"])
            tf.close()
            tmp = tf.name
            cmd = [GNINA, "--receptor", receptor_path, "--ligand", tmp,
                   "--score_only", "--cpu", str(cpu)]
            if box:
                cmd += ["--center_x", str(box.get("cx", 0.0)),
                        "--center_y", str(box.get("cy", 0.0)),
                        "--center_z", str(box.get("cz", 0.0)),
                        "--size_x", str(box.get("sx", 26.0)),
                        "--size_y", str(box.get("sy", 26.0)),
                        "--size_z", str(box.get("sz", 26.0))]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            txt = (p.stdout or "") + (p.stderr or "")
            cnn = cnn_aff = None
            for line in txt.splitlines():
                if line.startswith("CNNscore:"):
                    try:
                        cnn = float(line.split(":")[1].split()[0])
                    except (IndexError, ValueError):
                        cnn = None
                elif line.startswith("CNNaffinity:"):
                    try:
                        cnn_aff = float(line.split(":")[1].split()[0])
                    except (IndexError, ValueError):
                        cnn_aff = None
            if cnn is not None:
                scores[r["id"]] = {"cnn": cnn, "cnn_affinity": cnn_aff}
                cache[key] = {"cnn": cnn, "cnn_affinity": cnn_aff}
        except Exception:
            pass
        finally:
            if tmp and Path(tmp).exists():
                Path(tmp).unlink(missing_ok=True)
    try:
        cache_p.write_text(json.dumps(cache))
    except Exception:
        pass
    spent = time.monotonic() - t0
    n_finite = sum(1 for v in scores.values() if v.get("cnn") is not None)
    status = ("complete" if n_finite == n_requested and n_requested
              else ("unscored" if not scores else "partial"))
    return {"status": status, "source": "closed_sdf_gnina_score_only",
            "gnina": ver, "scores": scores, "n_requested": n_requested,
            "n_scored": len(scores), "n_finite": n_finite,
            "actual_cost": {"wall_s": round(spent, 1)}}


def parse_remark_scores(pdbqt_text: str) -> Dict[int, Dict[str, Optional[float]]]:
    """Engine-native per-MODEL scores from a gnina docked PDBQT (search-time)."""
    out: Dict[int, Dict[str, Optional[float]]] = {}
    idx = 0
    aff = cnn = None
    for line in pdbqt_text.splitlines():
        if line.startswith("MODEL"):
            idx += 1
            aff = cnn = None
        elif "minimizedAffinity" in line:
            try:
                aff = float(line.split()[-1])
            except (IndexError, ValueError):
                aff = None
        elif "CNNscore" in line:
            try:
                cnn = float(line.split()[-1])
            except (IndexError, ValueError):
                cnn = None
        elif line.startswith("ENDMDL"):
            out[idx] = {"affinity": aff, "cnn": cnn}
    return out
