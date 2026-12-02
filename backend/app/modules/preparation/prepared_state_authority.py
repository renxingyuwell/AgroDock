"""R55/D01 prepared-state authority chain (production module).

The allowed prepared-state set is derived from the ORIGINAL INPUT and frozen
BEFORE search.  Output SMILES REMARKs are consistency evidence only and can
never extend the allowed set.  ``explicit_input_identity`` self-consistency
alone cannot pass a wrong-ligand masquerade (pose+state both swapped): the
frozen authority membership gate is what rejects it.

Regimes:
  * 'fixed_input_state'  - declared input state only (single-state script runs)
  * 'ph_enumerated'      - {declared input state} U production pH microstate
    enumeration (service-chain runs)

Historical jobs without a pre-search manifest keep their historical
fingerprints; they may only carry post-hoc recertification sidecars traceable
to the original input - never retro-fitted as if the run had certification.
"""
from __future__ import annotations

# Bumped whenever the identity / specified-stereo rules change.  It is part of
# the validation cache context, so cached evidence produced under an older rule
# set can never be reused after a rule change.
IDENTITY_RULE_VERSION = "r2-identity-v2"

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def _input_declares_n_stereo(smiles: str) -> bool:
    """ provenance rule: the INPUT string is the only authority on
    user-declared stereo.  If the input carries any ammonium N stereo tag,
    NO nitrogen stereo is ever normalized away."""
    return bool(smiles) and ('N@@H+' in smiles or 'N@H+' in smiles or 'N@+' in smiles)


def _canon(smiles: str, *, keep_n_stereo: bool = False,
           policy: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Canonical identity key with ONE explicit chemistry rule layered on top
    (, narrowed by  provenance, per-atom in ):
    stereo tags on protonation-generated ammonium nitrogens are representational
    ONLY when the frozen input policy does not declare that specific nitrogen.
    User-declared nitrogen stereo, carbon stereo, bridgehead centers and
    isotopes are preserved verbatim; nothing is blanket-stripped."""
    try:
        from app.modules.preparation.state_identity import identity_key
        return identity_key(smiles, keep_n_stereo=keep_n_stereo, policy=policy)
    except Exception:
        return None


def identity_policy_from_authority(authority: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the frozen per-atom policy; rebuild it from the recorded input
    SMILES for manifests sealed before R64 (same deterministic construction)."""
    if not isinstance(authority, dict):
        return None
    policy = authority.get('identity_policy')
    if isinstance(policy, dict) and policy.get('policy_sha256'):
        return policy
    input_smiles = authority.get('input_smiles')
    if not input_smiles:
        return None
    try:
        from app.modules.preparation.state_identity import build_identity_policy
        return build_identity_policy(str(input_smiles))
    except Exception:
        return None


def prepared_state_id_for(smiles: str, policy: Optional[Dict[str, Any]] = None) -> Optional[str]:
    key = _canon(smiles, policy=policy)
    if not key:
        return None
    return hashlib.sha256(('prepared-state-v1:' + key).encode()).hexdigest()[:16]


def _skeleton_key(smiles: str) -> Optional[str]:
    """Parent heavy-atom connectivity key: elements + adjacency only.

    Bond orders, formal charges, isotopes and stereo are stripped, so legal
    protonation and tautomer variations map to the SAME key while unrelated
    skeletons (CCO vs CCCC) do not.  No MCS partial matching is used.
    """
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        rw = Chem.RWMol(Chem.RemoveHs(m))
        for atom in rw.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetIsotope(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for bond in rw.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        return Chem.MolToSmiles(rw.GetMol(), canonical=True)
    except Exception:
        return None


def _isotope_signature(smiles: str) -> List[Tuple[str, int]]:
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return []
        return sorted((a.GetSymbol(), int(a.GetIsotope()))
                      for a in m.GetAtoms() if a.GetIsotope())
    except Exception:
        return []


def _stereo_key(smiles: str) -> Optional[str]:
    """Canonical stereo signature, invariant to H/protonation representation.

    Canonical SMILES is *not* a safe key here: the same molecule written with an
    explicit hydrogen ('[H]N=...[S@]...') and without it canonicalises to
    different strings once implicit-H counts are recomputed, so an equivalent
    representation was falsely rejected as an inversion.

    The signature therefore compares stereo FACTS on a charge/isotope/H
    normalised graph:
      * tetrahedral centres: canonical graph rank -> CIP code
      * double bonds: sorted canonical ranks of the two atoms -> stereo label
    """
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        m = Chem.RemoveHs(m)
        # Zeroing the charge alone can create an invalid valence (e.g. a
        # protonated amide N with four bonds -> neutral N with valence 4), which
        # raised inside SanitizeMol, made this key None, and the gate then read
        # "None != None is not a match" as specified_stereo_inverted.  Clearing
        # explicit H counts lets the H count follow the normalised charge.
        for atom in m.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetIsotope(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
        try:
            Chem.SanitizeMol(m)
        except Exception:
            try:
                Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                                ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            except Exception:
                return None
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        ranks = Chem.CanonicalRankAtoms(m, breakTies=True, includeChirality=False)
        centres = {}
        for atom in m.GetAtoms():
            code = atom.GetPropsAsDict().get('_CIPCode')
            if code:
                centres[int(ranks[atom.GetIdx()])] = str(code)
        doubles = {}
        for bond in m.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            label = str(bond.GetStereo())
            if label in ('STEREONONE', 'STEREOCIS', 'STEREOTRANS', 'STEREOE', 'STEREOZ', 'STEREOANY'):
                if label in ('STEREONONE', 'STEREOANY'):
                    continue
            a = int(ranks[bond.GetBeginAtomIdx()])
            b = int(ranks[bond.GetEndAtomIdx()])
            doubles[f'{min(a)}-{max(a)}|{b}'] = label
        payload = {'centres': dict(sorted(centres.items())), 'double_bonds': dict(sorted(doubles.items()))}
        import json as _json
        import hashlib as _hl
        return _hl.sha256(_json.dumps(payload, sort_keys=True).encode()).hexdigest() + ':' + _json.dumps(payload, sort_keys=True)
    except Exception:
        return None



def _stereo_mol(smiles: str):
    """Parsed molecule with CIP codes assigned, H-suppressed, charges intact."""
    if not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        m = Chem.RemoveHs(m)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    except Exception:
        return None
    return m


def _skeleton_mol(mol):
    """Charge/H/bond-order stripped query used only to MAP atoms 1:1."""
    rw = Chem.RWMol(Chem.RemoveHs(mol))
    for atom in rw.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsotope(0)
        # allow implicit H: forcing NoImplicit with zero explicit H makes a
        # protonated nitrogen unsanitisable, and the mapping then disappears
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in rw.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None
    return rw.GetMol()


def compare_specified_stereo(observed_smiles: str, reference_smiles: str) -> Dict[str, Any]:
    """Compare specified stereo through an explicit atom mapping.

    Charge-normalising the molecules themselves is unsafe (a protonated amide N
    becomes a valence-4 neutral N and the key silently disappears), so the
    mapping is built on a stripped skeleton and the stereo facts are read from
    the untouched molecules.
    """
    ref, obs = _stereo_mol(reference_smiles), _stereo_mol(observed_smiles)
    if ref is None or obs is None:
        return {'status': 'unavailable', 'reason': 'molecule_unparsable'}
    sk_ref, sk_obs = _skeleton_mol(ref), _skeleton_mol(obs)
    if sk_ref is None or sk_obs is None:
        return {'status': 'unavailable', 'reason': 'skeleton_unparsable'}
    match = sk_obs.GetSubstructMatch(sk_ref)
    if not match or len(match) != sk_ref.GetNumAtoms():
        return {'status': 'unavailable', 'reason': 'no_complete_atom_mapping'}
    mismatches = []
    missing = []
    for atom in ref.GetAtoms():
        code = atom.GetPropsAsDict().get('_CIPCode')
        if not code:
            continue
        o_atom = obs.GetAtomWithIdx(match[atom.GetIdx()])
        o_code = o_atom.GetPropsAsDict().get('_CIPCode')
        if not o_code:
            # a DECLARED centre with no configuration in the observed form is
            # missing information, never a match
            missing.append({'kind': 'centre', 'ref_atom': atom.GetIdx(),
                            'observed_atom': o_atom.GetIdx(), 'reference': code,
                            'observed': None})
        elif o_code != code:
            mismatches.append({'kind': 'centre', 'ref_atom': atom.GetIdx(),
                               'observed_atom': o_atom.GetIdx(),
                               'reference': code, 'observed': o_code})
    for bond in ref.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        label = str(bond.GetStereo())
        if label in ('STEREONONE', 'STEREOANY'):
            continue
        a, b = match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()]
        o_bond = obs.GetBondBetweenAtoms(a, b)
        if o_bond is None:
            continue
        o_label = str(o_bond.GetStereo())
        if o_label in ('STEREONONE', 'STEREOANY'):
            missing.append({'kind': 'double_bond',
                            'ref_bond': [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()],
                            'reference': label, 'observed': o_label})
        elif o_label != label:
            mismatches.append({'kind': 'double_bond', 'ref_bond': [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()],
                               'reference': label, 'observed': o_label})
    # four-state vocabulary: match / mismatch / missing / unavailable
    if mismatches:
        status = 'mismatch'
    elif missing:
        status = 'missing'
    else:
        status = 'match'
    return {'status': status, 'mismatches': mismatches[:8], 'missing': missing[:8],
            'n_mismatches': len(mismatches), 'n_missing': len(missing)}


def verify_parent_skeleton(observed_smiles: Optional[str], input_smiles: str) -> Dict[str, Any]:
    """R56/E01 graph-level identity gate (no MCS partial pass).

    Layers (all must hold for ``consistent``):
      connectivity        parent heavy-atom skeleton identical
      isotopes            no declared isotope labels lost
      specified_stereo    when the INPUT declares stereochemistry the observed
                          form must preserve it; legal protonation/tautomer
                          variation does not flip this layer (charge/H
                          normalized stereo key)
    """
    out: Dict[str, Any] = {'input_smiles': input_smiles, 'observed_smiles': observed_smiles}
    if not observed_smiles:
        out.update({'connectivity': False, 'isotopes': False, 'specified_stereo': False,
                    'consistent': False, 'reject_reason': 'observed_identity_missing'})
        return out
    kin, kobs = _skeleton_key(input_smiles), _skeleton_key(observed_smiles)
    conn = kin is not None and kin == kobs
    iso_in, iso_obs = _isotope_signature(input_smiles), _isotope_signature(observed_smiles)
    iso = all(item in iso_obs for item in iso_in)
    stereo_declared = ('@' in (input_smiles or '')) or ('/' in (input_smiles or '')) or ('\\' in (input_smiles or ''))
    if stereo_declared:
        comparison = compare_specified_stereo(observed_smiles, input_smiles)
        out['stereo_comparison'] = comparison
        if comparison['status'] == 'missing':
            out.update({'connectivity': conn, 'isotopes': iso,
                        'specified_stereo': False, 'stereo_declared': True,
                        'consistent': False,
                        'reject_reason': 'specified_stereo_missing'})
            return out
        if comparison['status'] == 'unavailable':
            # Unknown is never an inversion.
            out.update({'connectivity': conn, 'isotopes': iso,
                        'specified_stereo': None, 'stereo_declared': True,
                        'consistent': False,
                        'reject_reason': 'stereo_comparison_unavailable'})
            return out
        stereo_ok = comparison['status'] == 'match'
    else:
        stereo_ok = True
    out.update({'connectivity': conn, 'isotopes': iso, 'specified_stereo': stereo_ok,
                'stereo_declared': stereo_declared})
    out['consistent'] = bool(conn and iso and stereo_ok)
    out['reject_reason'] = None if out['consistent'] else (
        'isotope_lost' if not iso else
        'parent_skeleton_mismatch' if not conn else 'specified_stereo_inverted')
    return out


def freeze_prepared_state_authority(input_smiles: str, *, regime: str = 'ph_enumerated',
                                    ph_min: float = 7.2, ph_max: float = 7.6,
                                    generation_cap: int = 64) -> Tuple[Dict[str, Any], Set[str]]:
    """Freeze the allowed prepared-state set from the INPUT (before search)."""
    base = Chem.MolFromSmiles(input_smiles)
    if base is None:
        raise ValueError('input_smiles_unparsable')
    input_canonical = Chem.MolToSmiles(base)
    # ONE immutable per-atom policy built from the INPUT.  The
    # legacy whole-molecule boolean is kept only as a summary of it.
    from app.modules.preparation.state_identity import build_identity_policy
    identity_policy = build_identity_policy(input_smiles)
    _keep_n = bool((identity_policy or {}).get('n_declared_n_atoms'))
    _allowed_key = _canon(input_canonical, policy=identity_policy) or input_canonical
    allowed = {_allowed_key: {'smiles': input_canonical, 'canonical': _allowed_key,
                              'formal_charge': int(Chem.GetFormalCharge(base)),
                              'source': 'declared_input_state'}}
    proto: List[str] = []
    if regime == 'ph_enumerated':
        proto = [input_smiles]
        try:
            from dimorphite_dl import protonate_smiles
            proto = list(protonate_smiles(input_smiles, ph_min=ph_min, ph_max=ph_max,
                                          precision=0.5, max_variants=generation_cap))
        except Exception:
            pass
    states: List[Chem.Mol] = []
    report: Dict[str, Any] = {'method': regime}
    if proto:
        try:
            from app.services.docking_service import MoleculeProcessor
            states, report = MoleculeProcessor.prepare_ph_microstates(
                base, proto, source='production_authority', generation_cap=generation_cap,
                ph_min=ph_min, ph_max=ph_max)
        except Exception as exc:
            report = {'method': regime, 'enumeration_error': str(exc)[:120]}
    for mol in states:
        try:
            smi = Chem.MolToSmiles(mol)
        except Exception:
            continue
        if smi:
            # R55/D02A fix: allowed-set KEYS are canonicalized (implicit-H
            # canonical SMILES) so enumeration output in explicit-H form still
            # matches candidate identities on the same canonical basis.
            key = _canon(smi, policy=identity_policy) or smi
            allowed.setdefault(key, {'smiles': smi, 'canonical': key,
                                     'formal_charge': int(Chem.GetFormalCharge(mol)),
                                     'source': 'ph_enumeration'})
    # freeze real PreparedState objects (one state_id per
    # canonical chemical state; search/score/select/report all carry it).
    prepared_states = []
    for key, entry in allowed.items():
        mm = Chem.MolFromSmiles(entry['smiles']) or Chem.MolFromSmiles(key)
        prepared_states.append({
            'state_id': hashlib.sha256(('prepared-state-v1:' + str(key)).encode()).hexdigest()[:16],
            'chemical_state_id': hashlib.sha256(('chemical-state-v1:' + str(key)).encode()).hexdigest()[:16],
            'canonical': key,
            'formal_charge': entry.get('formal_charge'),
            'has_isotope': bool(mm and any(a.GetIsotope() for a in mm.GetAtoms())) if mm is not None else None,
            'declared_stereo': entry.get('smiles', ''),
            'ph': [ph_min, ph_max], 'regime': regime,
            'preparation_version': 'r61_identity_first_single_repair_v1',
            'source': entry.get('source'),
        })
    auth = {
        'schema': 'prepared-state-authority-v1',
        'frozen_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'regime': regime,
        'input_smiles': input_smiles,
        'input_canonical': input_canonical,
        'input_sha256': hashlib.sha256(input_canonical.encode()).hexdigest(),
        'enumeration': {'ph': [ph_min, ph_max], 'n_proto': len(proto), **report},
        'allowed_states': list(allowed.values()),
        'prepared_states': prepared_states,
        'identity_policy': identity_policy,
        'identity_policy_sha256': (identity_policy or {}).get('policy_sha256'),
        'n_stereo_provenance': {'input_declares_n_stereo': _keep_n,
                                'declared_n_atom_indices': (identity_policy or {}).get(
                                    'declared_n_atom_indices', []),
                                'declared_ammonium_n_atom_indices': (identity_policy or {}).get(
                                    'declared_ammonium_n_atom_indices', []),
                                'policy_sha256': (identity_policy or {}).get('policy_sha256'),
                                'source': 'frozen_from_original_input_smiles',
                                'rule': 'normalize protonation-generated ammonium N stereo ONLY at input '
                                        'nitrogens without a declared tag; declared N/C stereo, bridgeheads, '
                                        'isotopes kept'},
    }
    auth['authority_sha256'] = hashlib.sha256(json.dumps(
        {'input': input_canonical, 'regime': regime, 'allowed': sorted(allowed)},
        sort_keys=True).encode()).hexdigest()
    return auth, set(allowed)


def save_prepared_state_manifest(path, authority: Dict[str, Any], *,
                                 engine_inputs: Optional[Dict[str, str]] = None,
                                 receptor_sha256: Optional[str] = None) -> str:
    """Seal the authority + engine-input hashes at preparation time (before search)."""
    manifest = dict(authority)
    manifest['engine_inputs'] = engine_inputs or {}
    manifest['receptor_sha256'] = receptor_sha256
    manifest['sealed_at'] = datetime.now().astimezone().isoformat(timespec='seconds')
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_prepared_state_manifest(path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def prepared_state_membership(observed_smiles: str, allowed: Set[str], *,
                              policy: Optional[Dict[str, Any]] = None) -> bool:
    c = _canon(observed_smiles, policy=policy) if observed_smiles else None
    return bool(c) and c in allowed


def certify_candidate_identity(reconstructed_identity: Optional[str],
                               declared_state_smiles: Optional[str],
                               allowed: Set[str],
                               input_smiles: Optional[str] = None,
                               policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Three separately-saved layers (C01 semantics, now production):
      prepared_state_membership / output_consistency / identity_presence

    R56/E01: when the declaring INPUT smiles is supplied, a fourth layer
    ``parent_skeleton`` is enforced (graph-level identity, no MCS partial
    pass).  the SAME frozen per-atom identity policy canonicalizes
    the observed, declared and membership keys.  Historical call sites without
    input_smiles/policy keep their semantics.
    """
    obs = _canon(reconstructed_identity, policy=policy) if reconstructed_identity else None
    decl = _canon(declared_state_smiles, policy=policy) if declared_state_smiles else None
    out = {
        'identity_present': obs is not None,
        'output_consistency': (obs == decl) if (obs and decl) else False,
        'prepared_state_membership': prepared_state_membership(
            reconstructed_identity or '', allowed, policy=policy),
        'identity_policy_sha256': (policy or {}).get('policy_sha256') if isinstance(policy, dict) else None,
    }
    if input_smiles:
        sk = verify_parent_skeleton(reconstructed_identity, input_smiles)
        out['parent_skeleton'] = sk
    out['certified'] = bool(out['identity_present'] and out['output_consistency']
                            and out['prepared_state_membership']
                            and (out.get('parent_skeleton', {}) or {}).get('consistent', True))
    out['reject_reason'] = (None if out['certified'] else
                            ('identity_missing' if not out['identity_present'] else
                             'output_state_inconsistent' if not out['output_consistency'] else
                             'not_in_frozen_authority' if not out['prepared_state_membership'] else
                             out.get('parent_skeleton', {}).get('reject_reason', 'parent_skeleton_failed')))
    return out


def certify_engine_block(block: str, allowed: Set[str],
                         declared_state_fallback: Optional[str] = None,
                         input_smiles: Optional[str] = None,
                         policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Restore one engine MODEL via the shared reconstruction and certify it.

    Uses the production Meeko atom-map restoration (metadata path with typed
    fallback); rejection reasons are explicit.
    """
    from app.modules.preparation.ligand_reconstruction import (
        reconstruct_ligand, chemical_identity, parse_ligand_records)
    declared = declared_state_fallback
    try:
        declared = parse_ligand_records(block).smiles or declared_state_fallback
    except Exception:
        pass
    mol, audit = reconstruct_ligand(block, template_mol=None)
    result: Dict[str, Any] = {'reconstruction': {'status': audit.get('status'),
                                                 'reason': audit.get('reason')},
                              'declared_state_smiles': declared}
    if mol is None:
        # typed Meeko fallback for Vina-style outputs without metadata
        try:
            import tempfile
            from meeko import PDBQTMolecule, RDKitMolCreate
            with tempfile.NamedTemporaryFile('w', suffix='.pdbqt', delete=False) as fh:
                fh.write(block)
                tmp = fh.name
            mols = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule.from_file(tmp))
            mol = mols[0] if mols else None
            Path(tmp).unlink(missing_ok=True)
            result['reconstruction'] = {'status': 'restored' if mol else 'unavailable',
                                        'method': 'meeko_typed',
                                        'reason': None if mol else 'meeko_typed_no_molecule'}
        except Exception as exc:
            result['reconstruction'] = {'status': 'unavailable', 'method': 'meeko_typed',
                                        'reason': f'meeko_typed_error:{exc}'[:120]}
            mol = None
    if mol is None:
        result['certified'] = False
        result['reject_reason'] = 'reconstruction_unavailable'
        return result
    obs = chemical_identity(mol)
    ident = certify_candidate_identity(obs, declared, allowed, input_smiles=input_smiles, policy=policy)
    result.update({'reconstructed_identity': obs, **ident})
    return result


def engine_block_coords(block: str):
    import numpy as np
    xyz = []
    for line in block.splitlines():
        if line.startswith(('ATOM', 'HETATM')) and line[54:56].strip() != 'G':
            try:
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                pass
    return np.asarray(xyz) if xyz else None


def binding_hashes(*, authority_sha256: str, pose_block: str, receptor_path,
                   box: Optional[Sequence[float]] = None, rules: Optional[str] = None) -> Dict[str, str]:
    """Cache-key / resume binding: authority + pose + own receptor + box + rules."""
    import numpy as np
    pose_sha = hashlib.sha256((pose_block or '').encode()).hexdigest()
    rec_sha = hashlib.sha256(Path(receptor_path).read_bytes()).hexdigest()
    out = {'authority_sha256': authority_sha256, 'pose_sha256': pose_sha,
           'receptor_sha256': rec_sha}
    if box is not None:
        out['box_sha256'] = hashlib.sha256(json.dumps([float(x) for x in box]).encode()).hexdigest()
    if rules is not None:
        out['rules_sha256'] = hashlib.sha256(rules.encode()).hexdigest()
    out['binding_sha256'] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    return out



def double_bond_stereo(smiles: str) -> Dict[Tuple[int, int], str]:
    """Specified double-bond configuration keyed by canonical atom ranks.

    Ranks are computed on a charge/isotope/H-normalised graph, so protonation,
    explicit-H style and atom order cannot change the key -- only a real
    configurational change can.
    """
    if not smiles:
        return {}
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return {}
    m = Chem.RemoveHs(m)
    for atom in m.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsotope(0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    ranks = Chem.CanonicalRankAtoms(m, breakTies=True, includeChirality=False)
    out: Dict[Tuple[int, int], str] = {}
    for bond in m.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        label = str(bond.GetStereo())
        if label in ('STEREONONE', 'STEREOANY'):
            continue
        a = int(ranks[bond.GetBeginAtomIdx()])
        b = int(ranks[bond.GetEndAtomIdx()])
        out[(min(a, b), max(a, b))] = label
    return out


def changed_double_bonds(observed_smiles: str, reference_smiles: str) -> List[Dict[str, Any]]:
    """Double bonds whose specified configuration differs from the reference.

    A bond present in the reference but not observed counts as changed only when
    the observed molecule still contains that bond; a deleted bond is a graph
    change and is handled by the skeleton gate.
    """
    ref = double_bond_stereo(reference_smiles)
    obs = double_bond_stereo(observed_smiles)
    out = []
    for key, ref_label in ref.items():
        obs_label = obs.get(key)
        if obs_label is None:
            # the observed form does not even declare that double bond's
            # configuration: a declared E/Z was silently dropped
            out.append({'bond': list(key), 'reference': ref_label, 'observed': 'unspecified'})
            continue
        if obs_label != ref_label:
            out.append({'bond': list(key), 'reference': ref_label, 'observed': obs_label})
    return out


def unauthorized_double_bond_change(observed_smiles: str, reference_smiles: str) -> Optional[str]:
    """Reason string when a declared double bond changed configuration."""
    changed = changed_double_bonds(observed_smiles, reference_smiles)
    if not changed:
        return None
    return ('unauthorized_double_bond_isomerism:'
            + ';'.join(f"{c['bond'][0]}-{c['bond'][1]}:{c['reference']}->{c['observed']}"
                       for c in changed[:4]))


def state_launch_gate(sealed_states, state_smiles, *, keep_n_stereo: bool = False,
                      policy: Optional[Dict[str, Any]] = None,
                      reference_smiles: Optional[str] = None) -> None:
    """ pre-search membership gate (real callable used by the
    service's ligand-variant loop and by negative controls): every ligand state
    that starts an engine must be in the FROZEN authority set sealed before
    search.  Observed outputs can never extend the allowed set.  Raises
    ValueError with a structured reason instead of silently searching."""
    if sealed_states is None:
        raise ValueError('state_launch_refused:no_frozen_authority')
    base = Chem.MolFromSmiles(state_smiles or '')
    if base is None:
        raise ValueError('state_launch_refused:unparsable_state')
    key = _canon(state_smiles, keep_n_stereo=keep_n_stereo, policy=policy) or state_smiles
    if key not in sealed_states:
        raise ValueError(f'state_not_in_frozen_authority:{key}')
    # Guard against double-bond stereochemical inversion (e.g. a prepared macrocycle
    # C=C flipping from declared Z to E).  A specified double bond may not change configuration before
    # search; the check runs on the same canonical mapping, so protonation and
    # explicit-H style cannot trigger it.
    if reference_smiles:
        reason = unauthorized_double_bond_change(state_smiles, reference_smiles)
        if reason:
            raise ValueError(reason)
