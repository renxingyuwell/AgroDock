"""R106: bounded box-recentering rescue for a pose that fails only the
requested search-region check.

Frozen trigger (no case name, no reference, no per-case excursion threshold):
  * physical status == fail
  * search_region is the ONLY failing check; every other check is pass or
    not_applicable
  * outside_count <= 2 and 0 < maximum_axis_excursion <= 0.5 A
Action: move the same-size box centre by the smallest axis-aligned shift that
puts every ligand heavy atom inside with a 0.5 A margin, capped at 1.0 A per
axis and 1.5 A in total.  The engine is rerun once; the ordinary physical gate
is unchanged.  Anything outside the trigger returns None.
"""
from __future__ import annotations

import re

EXCURSION_MAX_A = 0.5
OUTSIDE_MAX = 2
MARGIN_A = 0.5
SHIFT_AXIS_MAX_A = 1.0
SHIFT_TOTAL_MAX_A = 1.5
REASON_RE = re.compile(
    r'outside_count=(?P<count>\d+);maximum_axis_excursion_angstrom=(?P<ex>[0-9.]+)')


def _coords(mol):
    conf = mol.GetConformer()
    return [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
             conf.GetAtomPosition(i).z) for i in range(mol.GetNumAtoms())]


def _recenter(pts, center, size):
    half = [float(s) / 2.0 - MARGIN_A for s in size]
    delta = [0.0, 0.0, 0.0]
    for axis in range(3):
        vals = [p[axis] for p in pts]
        lo, hi = min(vals), max(vals)
        lo_bound = center[axis] - half[axis]
        hi_bound = center[axis] + half[axis]
        if lo < lo_bound:
            delta[axis] = lo - lo_bound
        elif hi > hi_bound:
            delta[axis] = hi - hi_bound
    capped = [max(-SHIFT_AXIS_MAX_A, min(SHIFT_AXIS_MAX_A, d)) for d in delta]
    if sum(abs(d) for d in capped) > SHIFT_TOTAL_MAX_A:
        return None
    total = sum(abs(d) for d in capped)
    if total <= 0.01:
        return None
    return [round(center[i] + capped[i], 4) for i in range(3)], capped, total


def find_search_region_candidate(poses, center, size):
    """Return the first frozen-trigger candidate and its recentered box."""
    for pose in poses or []:
        summary = getattr(pose, 'interaction_summary', None) or {}
        pv = summary.get('physical_validation') or {}
        if pv.get('status') != 'fail':
            continue
        checks = pv.get('checks') or {}
        failing = [k for k, v in checks.items()
                   if (v or {}).get('status') == 'fail']
        if failing != ['search_region']:
            continue
        sr = checks.get('search_region') or {}
        m = REASON_RE.search(sr.get('reason') or '')
        if not m:
            continue
        outside = int(m.group('count'))
        excursion = float(m.group('ex'))
        if outside > OUTSIDE_MAX or excursion <= 0 or excursion > EXCURSION_MAX_A:
            continue
        block = summary.get('sdf_content')
        from rdkit import Chem
        mol = Chem.MolFromMolBlock(block, removeHs=True, sanitize=True) if block else None
        if mol is None:
            # The pose object itself may carry the block under a different key.
            block = getattr(pose, 'sdf_content', None)
            mol = Chem.MolFromMolBlock(block, removeHs=True, sanitize=True) if block else None
        if mol is None:
            continue
        out = _recenter(_coords(mol), center, size)
        if out is None:
            continue
        new_center, delta, total = out
        return {
            'record_index': summary.get('native_record_index'),
            'candidate_id': summary.get('research_candidate_id'),
            'outside_count': outside,
            'maximum_axis_excursion_A': excursion,
            'old_center': [round(float(x), 4) for x in center],
            'new_center': new_center,
            'shift_per_axis_A': [round(x, 4) for x in delta],
            'shift_total_A': round(total, 4),
            'trigger': 'search_region_only_small_excursion',
        }
    return None