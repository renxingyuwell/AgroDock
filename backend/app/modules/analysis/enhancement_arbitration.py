"""Whether a structural candidate may become the enhancement-version primary.

The rule is deliberately dumb and auditable: a joint-prediction candidate is
accepted only when its ORIGINAL projected pose passes full formal qualification on
the original experimental receptor.  Nothing here reads a reference ligand, an RMSD,
a case id or a known baseline outcome, and there is no confidence threshold to tune.

Local optimisation is explicitly not a substitute: in the 12-case batch nine
locally docked poses passed the physical checks while only five were correct, so a
clash that was optimised away is not evidence of correctness.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

RULE_VERSION = "admissibility_arbitration_v1"
RULE_VERSION_FROZEN = "2026-11-05"
PLAIN_SYSTEM_CLASSES = {"noncovalent_small_molecule"}


def _formal_pass(entry: Dict[str, Any]) -> tuple[bool, Optional[str]]:
    """Full formal qualification of the original projected pose.

    Every required piece of evidence must be PRESENT and must refer to the final
    delivered SDF.  A field that is missing is a rejection, not a pass; an explicit
    False is a rejection.  The earlier version accepted an entry on a ``status=pass``
    string alone, which let ``identity=False`` and ``authority.certified=False``
    through.
    """
    if not entry.get('candidate_id') or not entry.get('chemical_state_id'):
        return False, 'identity_context_incomplete'
    sdf_sha = entry.get('pose_sdf_sha256')
    if not sdf_sha:
        return False, 'final_sdf_hash_missing'

    # 1) chemical identity checked on the FINAL SDF, not on a declared string
    identity = entry.get('identity')
    if not isinstance(identity, dict):
        return False, 'identity_evidence_missing'
    if identity.get('status') != 'pass':
        return False, f"identity_{identity.get('status') or 'missing'}"
    if identity.get('checked_on_sdf_sha256') != sdf_sha:
        return False, 'identity_not_checked_on_final_sdf'

    # 2) prepared-state authority actually resolved for this candidate's state
    authority = entry.get('authority')
    if not isinstance(authority, dict):
        return False, 'authority_evidence_missing'
    if authority.get('certified') is not True:
        return False, 'authority_not_certified'
    if not authority.get('prepared_state_id'):
        return False, 'prepared_state_id_missing'
    if authority.get('prepared_state_id') != entry.get('prepared_state_id'):
        return False, 'authority_state_mismatch'

    # 3) the run the candidate came from is registered as an artifact, not asserted
    registration = entry.get('run_registration')
    if not isinstance(registration, dict) or registration.get('registered') is not True:
        return False, 'run_not_registered'
    if not registration.get('run_id'):
        return False, 'run_id_missing'

    # 4) system applicability must be declared and plain
    system_class = entry.get('system_applicability')
    if not system_class:
        return False, 'system_applicability_missing'
    if system_class not in PLAIN_SYSTEM_CLASSES:
        return False, 'system_applicability_not_plain'

    # 5) physical eligibility of the ORIGINAL pose on the ORIGINAL receptor
    original = entry.get('original_receptor_validation') or {}
    if original.get('receptor') != 'original_experimental':
        return False, 'original_receptor_not_used'
    status = original.get('status')
    if status == 'unknown':
        return False, 'system_applicability_unknown'
    if status != 'pass':
        return False, f'original_receptor_validation_{status or "missing"}'
    if entry.get('eligible_as_delivery') is not True:
        return False, 'eligibility_not_confirmed'
    return True, None


def arbitrate(core_primary_by_state: Dict[str, Any],
              supplementary: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the per-state primary decision.  The core is never displaced silently."""
    decisions, accepted, rejected = {}, [], []
    by_state: Dict[str, List[Dict[str, Any]]] = {}
    for entry in supplementary or []:
        by_state.setdefault(entry.get('chemical_state_id') or 'unknown', []).append(entry)
    # a state that only the core produced keeps the core decision; an empty
    # supplementary list never erases it
    for state, core_id in (core_primary_by_state or {}).items():
        by_state.setdefault(state, [])
        decisions[state] = {'primary_source': 'core' if core_id else 'none',
                            'candidate_id': core_id,
                            'reason': 'no_supplementary_candidate',
                            'rule_version': RULE_VERSION}
    for state, entries in by_state.items():
        if not entries and state in decisions:
            continue
        ordered = sorted(entries, key=lambda e: (e.get('rank_in_state') or 99, str(e.get('candidate_id'))))
        chosen, reason = None, 'no_supplementary_candidate'
        for entry in ordered:
            ok, why = _formal_pass(entry)
            if ok:
                chosen, reason = entry, 'accepted'
                break
            reason = why
            rejected.append({'candidate_id': entry.get('candidate_id'), 'state': state, 'reason': why})
        core = (core_primary_by_state or {}).get(state)
        if chosen:
            decisions[state] = {'primary_source': 'joint_prediction',
                                'candidate_id': chosen['candidate_id'],
                                'core_candidate_id': core,
                                'rule_version': RULE_VERSION}
            accepted.append(chosen['candidate_id'])
        else:
            decisions[state] = {'primary_source': 'core' if core else 'none',
                                'candidate_id': core,
                                'reason': reason,
                                'rule_version': RULE_VERSION}
    return {'rule_version': RULE_VERSION,
            'rule_version_frozen': RULE_VERSION_FROZEN,
            'per_state': decisions,
            'accepted_candidate_ids': accepted,
            'rejected': rejected,
            'core_primary_displaced': bool(accepted),
            'note': ('accepted means the enhancement version of this state has a structural primary; the online core '
                     'default is unchanged by this rule')}
