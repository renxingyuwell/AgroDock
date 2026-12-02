"""R65/T00: ONE production candidate-qualification entry.

Shared by ``ResearchDockingPipeline.finalize`` and independent research
runners.  The function consumes only pre-computed evidence and never accepts
native references, RMSD tables, contact labels or endpoint data as inputs.

Gate layers (all must hold for ``eligible``):
  receptor certification -> sealed prepared-state membership -> explicit
  input identity -> complete production physical validation -> finite score /
  readable coordinates -> (research) pre-search PreparedState/Ligand ids.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

from app.modules.analysis.physical_validation import REQUIRED_CHECKS, validation_blockers
from app.modules.preparation.prepared_state_authority import certify_candidate_identity

DELIVERY_POLICY_VERSION = 'r67-delivery-v2'
DELIVERY_QUALIFIED = 'qualified_candidate'
DELIVERY_HYPOTHESIS = 'hypothesis_pending_specialized_validation'
DELIVERY_UNAVAILABLE = 'unavailable'
SPECIALIZED_UNKNOWN_BLOCKER = 'physical_validation:system_applicability:unknown'
SPECIALIZED_PROTOCOL_ID = 'metal-coordination-v1'
HISTORICAL_AUTHORITY_BLOCKERS = {
    'prepared_state_authority_missing',
    'prepared_ligand_identity_missing',
}


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _coordinate_gate(sdf_content: Optional[str], pdbqt_content: Optional[str],
                     blockers: list) -> bool:
    if not (sdf_content or '').strip():
        blockers.append('coordinates_missing_sdf')
        return False
    if not (pdbqt_content or '').strip():
        blockers.append('coordinates_missing_pdbqt')
        return False
    if not any(line.startswith(('ATOM  ', 'HETATM'))
               for line in (pdbqt_content or '').splitlines()):
        blockers.append('coordinates_pdbqt_no_atoms')
        return False
    try:
        from rdkit import Chem
        mol = Chem.MolFromMolBlock((sdf_content or '').split('$$$$')[0], sanitize=True)
        if mol is None or mol.GetNumHeavyAtoms() < 1:
            blockers.append('coordinates_sdf_unreadable')
            return False
    except Exception:
        blockers.append('coordinates_sdf_unreadable')
        return False
    return True


def qualify_candidate(*, reconstructed_identity: Optional[str],
                      declared_state_smiles: Optional[str],
                      allowed_states: Optional[Sequence[str]],
                      input_smiles: Optional[str] = None,
                      identity_policy: Optional[Dict[str, Any]] = None,
                      reconstruction_status: Optional[str] = None,
                      receptor_certified: bool = True,
                      physical_validation_report: Optional[Dict[str, Any]] = None,
                      sdf_content: Optional[str] = None,
                      pdbqt_content: Optional[str] = None,
                      affinity: Optional[float] = None,
                      cnn_score: Optional[float] = None,
                      prepared_state_id: Optional[str] = None,
                      prepared_ligand_id: Optional[str] = None,
                      require_physical_validation: bool = True,
                      require_authority: bool = True,
                      require_prepared_ids: bool = False,
                      historical_recertification: bool = False) -> Dict[str, Any]:
    blockers: list = []
    # 1) receptor certification
    if not receptor_certified:
        blockers.append('receptor_uncertified_degraded')
    # 2) sealed prepared-state authority
    authority: Dict[str, Any]
    if allowed_states is not None:
        authority = certify_candidate_identity(
            reconstructed_identity, declared_state_smiles, set(allowed_states),
            input_smiles=input_smiles, policy=identity_policy)
        if not authority.get('certified'):
            blockers.append('not_in_frozen_authority')
    elif historical_recertification:
        authority = {'certified': None,
                     'reason': 'historical_recertification:no_pre_search_manifest'}
    else:
        authority = {'certified': None, 'reason': 'no_pre_search_manifest'}
        if require_authority:
            blockers.append('prepared_state_authority_missing')
    # 3) explicit input identity (shared policy)
    identity: Any = 'unknown'
    if reconstruction_status == 'verified' and reconstructed_identity and declared_state_smiles:
        if identity_policy:
            from app.modules.preparation.state_identity import identity_equal
            identity = bool(identity_equal(reconstructed_identity, declared_state_smiles,
                                           policy=identity_policy))
        else:
            from rdkit import Chem
            try:
                identity = (Chem.MolToSmiles(Chem.MolFromSmiles(reconstructed_identity))
                            == Chem.MolToSmiles(Chem.MolFromSmiles(declared_state_smiles)))
            except Exception:
                identity = 'unknown'
    if identity is False:
        blockers.append('chemical_identity_mismatch')
    elif identity == 'unknown':
        blockers.append('chemical_identity_unknown')
    # 4) complete production PB gate
    physical_blockers: list = []
    if physical_validation_report:
        pose_view = {'sdf_content': sdf_content or '', 'pdbqt_content': pdbqt_content or '',
                     'interaction_summary': {'physical_validation': physical_validation_report}}
        physical_blockers = validation_blockers(pose_view)
    elif require_physical_validation:
        physical_blockers = ['physical_validation_missing']
    blockers.extend(physical_blockers)
    # 5) finite scores and readable coordinates
    if not _finite(affinity):
        blockers.append('affinity_missing_or_nonfinite')
    if not _finite(cnn_score):
        blockers.append('cnn_score_missing_or_nonfinite')
    coordinates_ok = _coordinate_gate(sdf_content, pdbqt_content, blockers)
    # 6) research object identity
    if require_prepared_ids:
        if not prepared_state_id:
            blockers.append('prepared_state_identity_missing')
        if not prepared_ligand_id:
            blockers.append('prepared_ligand_identity_missing')
    blockers = list(dict.fromkeys(blockers))
    eligible = not blockers
    return {
        'eligible': eligible,
        'blockers': blockers,
        'physical_blockers': physical_blockers,
        'authority': authority,
        'identity': identity,
        'coordinates_readable': coordinates_ok,
        'selector_components': {
            'cnn_score': cnn_score if _finite(cnn_score) else None,
            'affinity': affinity if _finite(affinity) else None,
            'gate_passing': eligible,
        },
        'prepared_state_id': prepared_state_id,
        'prepared_ligand_id': prepared_ligand_id,
        'historical_recertification': bool(historical_recertification),
        'gate_version': 'r65-production-candidate-gate-v1',
    }


# Blockers from the shared qualification that must gate the POOL, the selector
# and the delivery -- not just be reported next to the candidate.  Score
# finiteness is intentionally excluded here because the delivery contract
# consumes affinity/CNN itself and a research pool can legitimately be scored
# after this gate; everything about chemical identity, frozen authority and
# readable coordinates belongs to the pool.
POOL_GATE_BLOCKERS = frozenset({
    'not_in_frozen_authority',
    'prepared_state_authority_missing',
    'chemical_identity_mismatch',
    'chemical_identity_unknown',
})


def pool_gate_blockers(qualification: dict) -> list:
    """The qualification blockers that decide pool membership.

    ``finalize`` previously merged only ``physical_blockers``, so a candidate
    could carry ``authority.certified = False`` while still being labelled
    production-qualified.
    """
    # Coordinates are already gated from the pose itself by
    # pose_validity_blockers(); duplicating the qualification view here would
    # reject fixtures and replay paths that legitimately carry no engine PDBQT.
    out = [name for name in (qualification or {}).get('blockers') or []
           if name in POOL_GATE_BLOCKERS]
    return list(dict.fromkeys(out))


def authority_ready(qualification: dict, *, manifest_present: bool,
                    prepared_state_id, prepared_ligand_id) -> bool:
    """Authority readiness must be the certification verdict, not id presence."""
    authority = (qualification or {}).get('authority') or {}
    return bool(manifest_present
                and authority.get('certified') is True
                and prepared_state_id and prepared_ligand_id)

def _allowed_not_applicable(name: str, item: dict) -> bool:
    if item.get('status') != 'not_applicable' or not item.get('reason'):
        return False
    return ('ring flatness' in name or 'ring non-flatness' in name
            or 'Double bond flatness' in name
            or any(role in name for role in
                   ('organic cofactors', 'inorganic cofactors', 'waters')))


def generic_validation_status(report: Optional[Dict[str, Any]]) -> str:
    """PoseBusters-only status, independent of specialized applicability.

    ``pass`` requires every PoseBusters rule present and either pass or an
    explicitly justified not_applicable.  Missing checks and any other status
    are ``unknown``; an explicit failing rule is ``fail``.
    """
    if not isinstance(report, dict) or not report:
        return 'unknown'
    checks = report.get('checks') or {}
    required = [name for name in REQUIRED_CHECKS if name.startswith('posebusters:')]
    if any(name not in checks for name in required):
        return 'unknown'
    saw_fail = False
    for name in required:
        item = checks.get(name) or {}
        status = item.get('status')
        if status == 'pass' or _allowed_not_applicable(name, item):
            continue
        if status == 'fail':
            saw_fail = True
        else:
            return 'unknown'
    return 'fail' if saw_fail else 'pass'


def specialized_validation_status(report: Optional[Dict[str, Any]]) -> str:
    """Specialized (metal/environment) status, never inferred from geometry.

    A future M02 specialized report may carry an explicit
    ``specialized_validation`` block.  Until then only the validator's
    ``system_applicability`` result is authoritative.
    """
    if not isinstance(report, dict) or not report:
        return 'unknown'
    explicit = report.get('specialized_validation')
    if isinstance(explicit, dict) and explicit.get('status'):
        status = explicit.get('status')
        if status in ('pass_with_coordination', 'pass_no_coordination_claim'):
            return 'pass'
        return status if status in ('pass', 'fail', 'unknown', 'not_applicable') else 'unknown'
    item = (report.get('checks') or {}).get('system_applicability') or {}
    status = item.get('status')
    if status == 'pass':
        return 'not_applicable'
    if status in ('fail', 'unknown'):
        return status
    return 'unknown'


def decide_candidate_delivery(*, blockers: Sequence[str],
                              physical_validation_report: Optional[Dict[str, Any]],
                              identity: Any,
                              coordinates_readable: bool,
                              affinity: Any,
                              cnn_score: Any,
                              receptor_certified: bool,
                              authority_ready: bool,
                              is_engine_baseline: bool,
                              historical_replay: bool = False,
                              candidate_id: Optional[str] = None,
                              engine_baseline_candidate_id: Optional[str] = None) -> Dict[str, Any]:
    """Classify one candidate into the R67 delivery contract.

    ``eligible`` (``blockers == []``) keeps its original meaning.  The new
    base-hypothesis path is deliberately narrow: it applies only to the raw
    engine baseline when the *sole* unresolved check is
    ``system_applicability``, generic PoseBusters checks are complete/pass,
    identity and coordinates are verified, scores are finite, the receptor is
    certified, and authority is either real or an explicitly versioned
    historical replay.  Specialized unknown is never converted to pass and
    never grants a research recommendation.
    """
    blockers = list(dict.fromkeys(str(b) for b in blockers))
    hard = [b for b in blockers if b != SPECIALIZED_UNKNOWN_BLOCKER]
    if historical_replay:
        hard = [b for b in hard if b not in HISTORICAL_AUTHORITY_BLOCKERS]
    generic = generic_validation_status(physical_validation_report)
    specialized = specialized_validation_status(physical_validation_report)
    authority_provenance = ('historical_replay_not_production' if historical_replay
                            else ('certified_pre_search' if authority_ready else 'unverified'))

    # ---- entry invariants ------------------------------------------------
    # ``blockers == []`` is an upstream claim, not proof.  An isolated review
    # fixture reached this function with identity=False, coordinates=False,
    # authority_ready=False, no physical report and no scores, yet an empty
    # blocker list -- and was returned as production-qualified.  The contract
    # therefore re-checks the facts it is handed; an unknown fact can never be
    # promoted to a qualified delivery just because nobody marked it.
    invariant_blockers = []
    if identity is not True:
        invariant_blockers.append('delivery_identity_not_verified')
    if not coordinates_readable:
        invariant_blockers.append('delivery_coordinates_unreadable')
    if not receptor_certified:
        invariant_blockers.append('delivery_receptor_not_certified')
    if not authority_ready and not historical_replay:
        invariant_blockers.append('delivery_authority_not_certified')
    if not historical_replay:
        # a historical replay carries its own (older) evidence by definition; it
        # is never production-qualified, so the current-report invariants only
        # guard the production path.
        # Only the PoseBusters part is required here: a specialized
        # (system_applicability) unknown is the legitimate hypothesis path and
        # must not be turned into a hard blocker by this guard.
        pb_check = physical_validation_report if isinstance(physical_validation_report, dict) else None
        pb_checks = (pb_check or {}).get('checks') or {}
        pb_required = [n for n in REQUIRED_CHECKS if n.startswith('posebusters:')]
        pb_pass = bool(pb_required) and all(
            (pb_checks.get(n) or {}).get('status') == 'pass' or _allowed_not_applicable(n, pb_checks.get(n) or {})
            for n in pb_required)
        if not pb_pass:
            invariant_blockers.append(f'delivery_generic_validation_{generic}')
        if not _finite(affinity):
            invariant_blockers.append('delivery_affinity_missing')
    blockers = list(dict.fromkeys(blockers + invariant_blockers))
    hard = [b for b in blockers if b != SPECIALIZED_UNKNOWN_BLOCKER]
    if historical_replay:   # replay keeps the same exemption as above
        hard = [b for b in hard if b not in HISTORICAL_AUTHORITY_BLOCKERS]

    status = DELIVERY_UNAVAILABLE
    reason = 'hard_blockers_present'
    production_qualified = False
    if not blockers and receptor_certified and not historical_replay:
        # a historical replay can be a labelled hypothesis, never a production
        # delivery: its pre-search provenance does not exist
        status, reason, production_qualified = DELIVERY_QUALIFIED, 'all_production_checks_passed', True
    elif (not blockers and receptor_certified and historical_replay
          and identity is True and coordinates_readable and _finite(affinity)):
        status = DELIVERY_HYPOTHESIS
        reason = 'historical_replay_missing_pre_search_authority'
    elif (is_engine_baseline and not hard and receptor_certified
          and SPECIALIZED_UNKNOWN_BLOCKER in blockers
          and generic == 'pass' and identity is True and coordinates_readable
          and _finite(affinity) and _finite(cnn_score)
          and (authority_ready or historical_replay)):
        status = DELIVERY_HYPOTHESIS
        reason = ('historical_replay_missing_pre_search_authority' if historical_replay
                  else 'sole_unresolved_system_applicability')
    elif not is_engine_baseline:
        reason = 'not_engine_baseline'
    elif not receptor_certified:
        reason = 'receptor_uncertified'
    elif not authority_ready and not historical_replay:
        reason = 'authority_unverified'
    elif generic != 'pass':
        reason = 'generic_validation_not_complete'
    elif identity is not True or not coordinates_readable:
        reason = 'identity_or_coordinates_unverified'
    elif not (_finite(affinity) and _finite(cnn_score)):
        reason = 'scores_missing_or_nonfinite'

    unresolved = []
    if specialized in ('unknown', 'fail'):
        unresolved.append('system_applicability')
    return {
        'delivery_status': status,
        'generic_validation': generic,
        'specialized_validation': specialized,
        'specialized_protocol_id': (SPECIALIZED_PROTOCOL_ID
                                    if specialized in ('unknown', 'fail') else None),
        'unresolved_checks': unresolved,
        'delivery_reason': reason,
        'hard_blockers': hard,
        'production_qualified': production_qualified,
        'authority_provenance': authority_provenance,
        'candidate_id': candidate_id,
        'engine_baseline_candidate_id': engine_baseline_candidate_id,
        'delivery_policy_version': DELIVERY_POLICY_VERSION,
    }
