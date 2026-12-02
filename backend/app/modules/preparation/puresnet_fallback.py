"""N01/S03: one-shot PUResNetV2 CPU fallback when P2Rank returns no pocket.

Contract (bottleneck plan §5): a normal P2Rank empty output triggers exactly
one PUResNetV2 CPU top-1 fallback; if the fallback fails too, the case is
declared no-site — no pocket-engine tournament.  Budget <= 2 CPU-h total.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

from app.core.runtime_paths import get_agrodock_home

_MODEL_PATH = get_agrodock_home() / "models" / "puresnet" / "model90_70210.pt"
_THRESHOLD = 0.34

# B07: distinguish WHY the fallback produced no site.  'runtime' (engine or
# weights missing), 'model_no_site' (model ran, nothing above threshold) and
# 'error' are different facts; only model_no_site is a scientific no-site.
LAST_FAILURE: Optional[dict[str, str]] = None


def puresnet_top1_site(receptor_pdb: str) -> Optional[dict[str, Any]]:
    """Return {'center': [...], 'score': ..., 'source': 'puresnet_cpu_fallback'}
    for the highest-confidence PUResNetV2 pocket, or None when unavailable.
    ``LAST_FAILURE`` records the stage when None is returned."""
    global LAST_FAILURE
    LAST_FAILURE = None
    model_path = Path(os.environ.get('PURESNET_MODEL', _MODEL_PATH))
    if not model_path.is_file():
        LAST_FAILURE = {'stage': 'runtime', 'detail': f'model weights missing: {model_path}'}
        logger.warning("[PocketFallback] PUResNetV2 model missing: %s", model_path)
        return None
    try:
        import numpy as np
        import torch
        import MinkowskiEngine as ME
        from sklearn.cluster import DBSCAN
        from puresnet.sparse import get_data, get_coordinates_features
        from puresnet.model import get_trained_model

        v, chains = get_data(pdb_file=str(receptor_pdb))
        coord, feat, info = get_coordinates_features(v, chains)
        x = ME.utils.batched_coordinates([coord], device='cpu')
        inp = ME.SparseTensor(feat.float(), coordinates=x, device='cpu')
        model = get_trained_model(str(model_path)).eval()
        with torch.no_grad():
            pred = torch.sigmoid(model(inp).F).detach().cpu().numpy().reshape(-1)
        mask = pred >= _THRESHOLD
        pts = info[mask][:, 6:9].astype(float)
        probs = pred[mask]
        if len(pts) < 2:
            LAST_FAILURE = {'stage': 'model_no_site', 'detail': 'no residue above threshold'}
            logger.warning("[PocketFallback] no residue above threshold; declared no-site")
            return None
        labels = DBSCAN(eps=6, algorithm='kd_tree', leaf_size=100, min_samples=5).fit(pts).labels_
        best = None
        for lab in np.unique(labels):
            if lab == -1:
                continue
            sel = labels == lab
            if sel.sum() < 2:
                continue
            cand = {'center': [round(float(c), 3) for c in pts[sel].mean(0)],
                    'score': round(float(probs[sel].max()), 4)}
            if best is None or cand['score'] > best['score']:
                best = cand
        if best is None:
            return None
        best['source'] = 'puresnet_cpu_fallback'
        best['model_sha256'] = hashlib_sha(model_path)
        logger.info("[PocketFallback] PUResNetV2 top1 center=%s score=%s", best['center'], best['score'])
        return best
    except Exception as exc:
        LAST_FAILURE = {'stage': 'runtime', 'detail': str(exc)[:200]}
        logger.warning("[PocketFallback] PUResNetV2 fallback failed: %s", exc)
        return None


def hashlib_sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()
