"""Portable CCD chemical graphs for environments that cannot read the pickles.

The pinned Boltz CCD resources are RDKit pickles written by the Boltz venv's
RDKit.  The service environment ships an older RDKit that cannot read them, so
cofactor identity would silently degrade to ``unknown`` in production.  This
module keeps one verified portable graph per pinned pickle: it is generated with
the Boltz interpreter, records the pickle's sha256, and is re-checked on every
read against the pickle it claims to describe.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

CONVERTER = Path(__file__).resolve().parents[2] / 'services' / 'ccd_graph_converter.py'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def graph_path_for(pkl_path):
    pkl = Path(pkl_path)
    return pkl.with_name(pkl.stem + '.graph.json')


def graph_matches_pkl(pkl_path, graph):
    return graph.get('source_pkl_sha256') == sha256_file(pkl_path)


def load_ccd_graph(pkl_path):
    """Verified portable graph, or a typed reason why it is unavailable."""
    pkl = Path(pkl_path)
    if not pkl.is_file():
        return None, 'ccd_pkl_missing'
    graph_path = graph_path_for(pkl)
    if not graph_path.is_file():
        return None, 'ccd_graph_json_missing'
    try:
        graph = json.loads(graph_path.read_text())
    except (OSError, ValueError):
        return None, 'ccd_graph_json_unreadable'
    if graph.get('schema') != 'ccd-chemical-graph-v1':
        return None, 'ccd_graph_schema_unknown'
    if not graph_matches_pkl(pkl, graph):
        return None, 'ccd_graph_hash_mismatch'
    return graph, None


def ensure_ccd_graph(pkl_path, boltz_python, *, timeout=120):
    """Generate the portable graph with the Boltz interpreter when missing/stale.

    Returns (graph_path, generated_bool).  Raises a typed ValueError when the
    resource cannot be represented, so a run never proceeds on an unverified CCD.
    """
    pkl = Path(pkl_path)
    graph_path = graph_path_for(pkl)
    if graph_path.is_file():
        try:
            if graph_matches_pkl(pkl, json.loads(graph_path.read_text())):
                return graph_path, False
        except (OSError, ValueError):
            pass
    if not Path(boltz_python).is_file():
        raise ValueError('ccd_graph_requires_boltz_interpreter')
    result = subprocess.run([str(boltz_python), str(CONVERTER), '--pkl', str(pkl),
                             '--out', str(graph_path)],
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode or not graph_path.is_file():
        detail = (result.stderr or result.stdout or '')[-400:]
        raise ValueError('ccd_graph_conversion_failed:' + detail)
    graph = json.loads(graph_path.read_text())
    if not graph_matches_pkl(pkl, graph):
        raise ValueError('ccd_graph_hash_mismatch')
    return graph_path, True