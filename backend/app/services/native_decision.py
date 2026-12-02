"""R106: the single pure decision function shared by the runtime selector and
the offline replay.

The rule is the frozen R105 native-preservation rule.  This module deliberately
contains no file, engine or task access: callers supply the complete native
pool, the auxiliary support flags and the explicit validation-unknown marks.
That makes the online decision and an independent replay decision the same
function of the same evidence.

Decision order (frozen in decision_rule_lock.json):

1. anchor = first physically-qualified native record in canonical order
   (p1 first, then ascending record).
2. If auxiliary evidence forms exactly one supported basin:
   - anchor supported -> keep the anchor (explicit support of the R97 result);
   - >=2 basins -> keep the anchor (competing evidence);
   - one basin -> promote its lowest-record qualified representative, unless
     that representative is the anchor or its validation is unknown.
3. If auxiliary is absent/invalid or has no supported basin:
   - if the highest-CNN candidate's validation is unknown -> keep the anchor
     and record the abstain (the frozen rule forbids a blind switch);
   - otherwise switch to the highest-CNN qualified p2 record only when the
     p2-p1 CNN difference exceeds the frozen threshold and the anchor is the
     p1 highest-CNN qualified record.
4. Every other case keeps the anchor.
"""
from __future__ import annotations

RULE_ID = 'native-preservation-v1'
DECISION_VERSION = 'r106-unified-1'
DEFAULT_THRESHOLD = 0.05


def canonical_key(c):
    return (0 if c.get('pocket_id') == 'p1' else 1, int(c.get('record') or 0))


def find_anchor(pool):
    return next((c for c in sorted(pool, key=canonical_key) if c.get('qualified')), None)


def supported_candidates(pool):
    return [c for c in pool if c.get('supported')]


def build_basins(supported, rmsd_fn):
    """Single-linkage basins at <=2 A, canonical order for determinism."""
    basins = []
    for c in sorted(supported, key=canonical_key):
        placed = False
        for b in basins:
            d = rmsd_fn(b[0].get('mol'), c.get('mol'))
            if d is not None and d <= 2.0:
                b.append(c)
                placed = True
                break
        if not placed:
            basins.append([c])
    return basins


def qualified_cnn_ranking(pool, pocket_id):
    return sorted(
        [c for c in pool if c.get('pocket_id') == pocket_id and c.get('cnn') is not None],
        key=lambda c: (-float(c['cnn']), int(c.get('record') or 0)))


def pack(c):
    if c is None:
        return None
    return {k: c.get(k) for k in (
        'pocket_id', 'record', 'candidate_id', 'record_sha256', 'cnn',
        'physical', 'physical_context_sha256', 'supported', 'support_rmsd')}


def _fallback(pool, anchor, decision, native_preservation, validation_unknown):
    """No supported basin: the frozen CNN-difference fallback."""
    conf = native_preservation if isinstance(native_preservation, dict) else None
    if not conf:
        decision.update({'action': 'keep_anchor', 'reason': 'no_supported_basin'})
        return None, decision

    threshold = float(conf.get('threshold', DEFAULT_THRESHOLD))

    def qbest(pid):
        q = [c for c in pool if c.get('pocket_id') == pid and c.get('qualified')
             and c.get('cnn') is not None]
        return max(q, key=lambda c: (float(c['cnn']), -int(c.get('record') or 0))) if q else None

    p1q, p2q = qbest('p1'), qbest('p2')
    # A highest-CNN candidate that could not be validated aborts the switch.
    for pid in ('p1', 'p2'):
        if validation_unknown.get(pid):
            decision.update({'action': 'keep_anchor',
                             'reason': 'cnn_validation_unknown',
                             'unknown_pocket': pid,
                             'native_preservation': {
                                 'threshold': threshold,
                                 'p1_best': pack(p1q), 'p2_best': pack(p2q)}})
            return None, decision
    if p1q is None or p2q is None:
        decision.update({'action': 'keep_anchor',
                         'reason': 'native_preservation_missing_qualified'})
        return None, decision
    diff = float(p2q['cnn']) - float(p1q['cnn'])
    decision['native_preservation'] = {
        'threshold': threshold, 'p1_best': pack(p1q), 'p2_best': pack(p2q),
        'cnn_diff': round(diff, 6)}
    anchor_is_p1_best = bool(
        anchor is not None and anchor.get('pocket_id') == 'p1'
        and int(anchor.get('record')) == int(p1q.get('record')))
    if diff > threshold and anchor_is_p1_best:
        decision.update({'action': 'switch_A2q',
                         'reason': 'cnn_diff_above_threshold_no_supported_basin',
                         'cnn_diff': round(diff, 6), 'chosen': pack(p2q)})
        return p2q, decision
    decision.update({'action': 'keep_anchor',
                     'reason': 'cnn_diff_below_threshold_or_anchor_conflict',
                     'cnn_diff': round(diff, 6)})
    return None, decision


def decide_pool(pool, rmsd_fn, native_preservation=None, aux_state='available',
                validation_unknown=None, aux_errors=None):
    """Return (chosen_or_None, decision).

    ``pool`` items must already carry qualified/physical/cnn/supported.
    ``aux_state`` is ``available`` when the auxiliary poses loaded and passed
    integrity checks, else ``invalid``.  ``validation_unknown`` maps p1/p2 to a
    bool meaning the highest-CNN candidate could not be validated either way.
    """
    validation_unknown = validation_unknown or {}
    decision = {
        'rule_id': RULE_ID,
        'decision_version': DECISION_VERSION,
        'action': 'keep_anchor',
        'reason': 'empty_native_pool',
        'aux_state': aux_state,
        'aux_errors': list(aux_errors or [])[:20],
    }
    if not pool:
        return None, decision
    anchor = find_anchor(pool)
    decision['anchor'] = pack(anchor)
    if anchor is None:
        decision.update({'action': 'keep_anchor', 'reason': 'no_qualified_anchor'})
        return None, decision
    if aux_state != 'available':
        return _fallback(pool, anchor, decision, native_preservation, validation_unknown)
    supported = supported_candidates(pool)
    basins = build_basins(supported, rmsd_fn)
    decision['supported'] = [pack(c) for c in supported]
    decision['basins'] = [[pack(c) for c in b] for b in basins]
    if not supported:
        return _fallback(pool, anchor, decision, native_preservation, validation_unknown)
    if anchor.get('supported'):
        decision.update({'action': 'keep_anchor', 'reason': 'anchor_supported'})
        return None, decision
    if len(basins) != 1:
        decision.update({'action': 'keep_anchor', 'reason': 'competing_basins'})
        return None, decision
    basin = basins[0]
    unknown = [c for c in basin if c.get('physical') in (None, 'not_validated', 'unknown')]
    reps = [c for c in basin if c.get('qualified')]
    decision['basin_size'] = len(basin)
    decision['supported_count'] = len(supported)
    if unknown:
        decision.update({'action': 'keep_anchor',
                         'reason': 'representative_validation_unknown',
                         'unknown_representatives': [pack(c) for c in unknown]})
        return None, decision
    if not reps:
        decision.update({'action': 'keep_anchor', 'reason': 'no_qualified_representative'})
        return None, decision
    chosen = sorted(reps, key=canonical_key)[0]
    if canonical_key(chosen) == canonical_key(anchor):
        decision.update({'action': 'keep_anchor', 'reason': 'anchor_is_representative'})
        return None, decision
    decision.update({
        'action': 'publish', 'reason': 'unique_supported_basin_representative',
        'chosen': pack(chosen), 'basin_size': len(basin),
        'pool_size': len(pool), 'supported_count': len(supported),
    })
    return chosen, decision