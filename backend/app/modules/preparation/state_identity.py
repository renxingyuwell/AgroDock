"""Shared RDKit-minimal chemical identity module.

ONE immutable identity policy object replaces the previous
whole-molecule ``keep_n_stereo`` switch.  The policy is built from the
ORIGINAL INPUT before search (``build_identity_policy``): it records the
input SMILES and the atom indices of every nitrogen whose stereochemistry
the user declared.  Normalization is per atom and provenance-gated:

  * only ammonium N (N+, exactly one H, three carbon neighbours) may lose a
    stereo tag;
  * a tag is removed only when the candidate atom maps (heavy-atom skeleton
    isomorphism) to an input nitrogen WITHOUT a declared tag;
  * an input-declared N keeps its tag; when the mapping cannot be resolved,
    tags are kept (fail closed), never silently erased;
  * declared C/N flips, isotopes and charge changes are NEVER equivalent.

The policy travels as plain JSON so the isolated physical-validation worker
can apply exactly the same rule as the main process.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None

POLICY_SCHEMA = 'identity-policy-v1'
NORMALIZATION_RULE = (
    'remove a stereo tag only on an ammonium N (N+, 1H, 3C) whose mapped '
    'input nitrogen carries no declared stereo tag; declared N stereo, carbon '
    'stereo, bridgeheads, isotopes and charges are preserved'
)


def ammonium_n_stereo_declared(smiles: str) -> bool:
    """Legacy string-level probe, retained for manifests written before R64.

    New code must use the per-atom policy; this helper only answers "did the
    textual input mention any nitrogen stereo"."""
    return bool(smiles) and ('N@@H+' in smiles or 'N@H+' in smiles or 'N@+' in smiles)


def _mol(smiles: Optional[str]):
    if Chem is None or not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def _ammonium_n_indices(mol) -> List[int]:
    out = []
    for atom in mol.GetAtoms():
        if (atom.GetSymbol() == 'N' and atom.GetFormalCharge() == 1
                and atom.GetTotalNumHs(includeNeighbors=True) == 1
                and atom.GetDegree() == 3
                and all(n.GetSymbol() == 'C' for n in atom.GetNeighbors())):
            out.append(atom.GetIdx())
    return out


def _declared_n_indices(mol) -> List[int]:
    return [a.GetIdx() for a in mol.GetAtoms()
            if a.GetSymbol() == 'N'
            and a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]


def _skeleton_mol(smiles: Optional[str]):
    """Heavy-atom connectivity-only molecule used for atom mapping."""
    m = _mol(smiles)
    if m is None:
        return None
    try:
        rw = Chem.RWMol(Chem.RemoveHs(m))
        for atom in rw.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetIsotope(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.SetAtomMapNum(0)
        for bond in rw.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return None


def build_identity_policy(input_smiles: str) -> Optional[Dict[str, Any]]:
    """Freeze the per-atom nitrogen-stereo provenance policy from the INPUT."""
    m = _mol(input_smiles)
    if m is None:
        return None
    declared = _declared_n_indices(m)
    policy: Dict[str, Any] = {
        'schema': POLICY_SCHEMA,
        'input_smiles': input_smiles,
        'input_canonical': Chem.MolToSmiles(m),
        'declared_n_atom_indices': declared,
        'declared_ammonium_n_atom_indices': sorted(set(declared) & set(_ammonium_n_indices(m))),
        'n_declared_n_atoms': len(declared),
        'rule': NORMALIZATION_RULE,
    }
    policy['policy_sha256'] = hashlib.sha256(
        json.dumps(policy, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return policy


def identity_policy_sha256(policy: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(policy, dict):
        return None
    value = policy.get('policy_sha256')
    if value:
        return str(value)
    body = {k: v for k, v in policy.items() if k != 'policy_sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _map_input_to_candidate(input_smiles: str, candidate_smiles: str):
    query, target = _skeleton_mol(input_smiles), _skeleton_mol(candidate_smiles)
    if query is None or target is None:
        return None
    if query.GetNumAtoms() != target.GetNumAtoms():
        return None
    try:
        matches = target.GetSubstructMatches(
            query, useChirality=False, uniquify=False, maxMatches=20000)
    except Exception:
        return None
    return list(matches)


def _policy_key(smiles: str, policy: Dict[str, Any]) -> Optional[str]:
    m = _mol(smiles)
    if m is None:
        return None
    ammonium = _ammonium_n_indices(m)
    if not ammonium:
        return Chem.MolToSmiles(m)
    declared = set(policy.get('declared_ammonium_n_atom_indices') or [])
    if not declared:
        for idx in ammonium:
            m.GetAtomWithIdx(idx).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return Chem.MolToSmiles(m)
    matches = _map_input_to_candidate(str(policy.get('input_smiles') or ''), smiles)
    if not matches:
        # Unknown mapping: keep every tag (fail closed).
        return Chem.MolToSmiles(m)
    ammonium_set = set(ammonium)
    best, best_score = None, -1
    for match in matches:
        score = sum(1 for idx in declared if match[idx] in ammonium_set)
        if score > best_score or (score == best_score and (best is None or match < best)):
            best, best_score = match, score
    if best is None:
        return Chem.MolToSmiles(m)
    keep = {best[idx] for idx in declared if best[idx] in ammonium_set}
    for idx in ammonium:
        if idx not in keep:
            m.GetAtomWithIdx(idx).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(m)


def identity_key(smiles: str, *, keep_n_stereo: bool = False,
                 policy: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Canonical identity key with provenance-gated ammonium-N normalization.

    ``policy`` is the frozen per-atom provenance object.  ``keep_n_stereo`` is
    the legacy whole-molecule switch and is only consulted when no policy is
    supplied (historical jobs without a pre-search manifest)."""
    if Chem is None:
        return None
    if policy:
        try:
            return _policy_key(smiles, policy)
        except Exception:
            return None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        if not keep_n_stereo:
            for idx in _ammonium_n_indices(m):
                m.GetAtomWithIdx(idx).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def identity_equal(pred_smiles: str, expected_smiles: str, *,
                   keep_n_stereo=None,
                   policy: Optional[Dict[str, Any]] = None) -> bool:
    """Chemical identity comparison under one shared policy.

    With a policy, both sides are normalized per atom against the frozen
    input provenance.  Without one, the legacy fallback keeps the EXPECTED
    SMILES as the declaration source.  Declared C/N inversions, isotopes and
    charge changes always differ."""
    if policy:
        a = identity_key(pred_smiles, policy=policy)
        b = identity_key(expected_smiles, policy=policy)
        return a is not None and a == b
    keep = ammonium_n_stereo_declared(expected_smiles) if keep_n_stereo is None else bool(keep_n_stereo)
    a = identity_key(pred_smiles, keep_n_stereo=keep)
    b = identity_key(expected_smiles, keep_n_stereo=keep)
    return a is not None and a == b


def chemical_state_id(smiles: str, *, keep_n_stereo: bool = False,
                      policy: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Stable canonical chemical-state id (search/score/select/deliver share it)."""
    key = identity_key(smiles, keep_n_stereo=keep_n_stereo, policy=policy)
    if key is None:
        return None
    return hashlib.sha256(('chemical-state-v1:' + key).encode()).hexdigest()[:16]