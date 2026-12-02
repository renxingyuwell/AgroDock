"""Authoritative topology export for closed-conformer/gnina pool poses ().

Production module (moved out of the round-2 review script).  For each engine
MODEL, coordinates are preserved verbatim and the chemical graph (bond orders,
formal charges, specified tetrahedral and E/Z stereo) is restored from the
sealed prepared-state authority template — never re-perceived from distances.

Restoration steps per pose SDF:
  1. parse without sanitization (OpenBabel output may carry invalid valences);
  2. re-charge under-coordinated cationic nitrogens (degree >= 4);
  3. strip hydrogens without sanitization, clear implicit-H flags;
  4. ``AssignBondOrdersFromTemplate`` against the authority graph;
  5. ``AssignStereochemistryFrom3D`` — stereo re-derived from the PRESERVED
     docked coordinates (the geometry is the evidence; nothing is moved);
  6. sanitize once; strict round-trip verification: canonical SMILES AND
     InChI must both equal the authority reference (no OR fallback).

Quarantine contract: any pose failing parse/template/identity is returned with
a typed reason and must not enter primary/alternates.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem


def load_authority(reference_molblock: str) -> Optional[Dict[str, Any]]:
    mol = Chem.MolFromMolBlock(reference_molblock, sanitize=False)
    if mol is None:
        return None
    try:
        ref = Chem.RemoveHs(Chem.Mol(mol))
        Chem.SanitizeMol(ref)
    except Exception:
        return None
    return {
        "template": Chem.Mol(Chem.MolFromSmiles(Chem.MolToSmiles(ref))),
        "reference_smiles": Chem.MolToSmiles(ref),
        "reference_inchi": Chem.MolToInchi(ref),
        "formal_charge": Chem.GetFormalCharge(ref),
    }


def repair_pose_sdf(sdf_text: str, template: Chem.Mol) -> Tuple[Optional[Chem.Mol], str]:
    m = Chem.MolFromMolBlock(sdf_text, sanitize=False, removeHs=False)
    if m is None:
        return None, "molblock_parse_failed"
    fixed_charge = 0
    for a in m.GetAtoms():
        if a.GetSymbol() == "N" and a.GetDegree() >= 4:
            a.SetFormalCharge(1)
            a.SetNoImplicit(True)
            fixed_charge += 1
    try:
        m = Chem.RemoveHs(m, sanitize=False)
    except Exception as exc:
        return None, f"removehs_failed:{exc}"[:80]
    for a in m.GetAtoms():
        a.SetNoImplicit(False)
    try:
        out = AllChem.AssignBondOrdersFromTemplate(template, m)
    except Exception as exc:
        return None, f"template_match_failed:{exc}"[:100]
    # stereo from the preserved docked coordinates (no coordinate movement)
    Chem.AssignStereochemistryFrom3D(out)
    try:
        Chem.SanitizeMol(out)
    except Exception as exc:
        return None, f"sanitize_failed:{exc}"[:100]
    return out, f"repaired_charge_sites:{fixed_charge}"


def identity_check(mol: Chem.Mol, reference_smiles: str,
                   reference_inchi: str) -> Tuple[bool, Dict[str, Any]]:
    smi = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)))
    inchi = Chem.MolToInchi(mol)
    smiles_match = smi == reference_smiles
    inchi_match = inchi == reference_inchi
    # strict: BOTH must match (a loose OR could hide specified-stereo loss —
    # the round-2 conf_11 defect)
    return bool(smiles_match and inchi_match), {
        "smiles_match": smiles_match, "inchi_match": inchi_match,
        "smiles": smi[:140]}


def verify_roundtrip_identity(sdf_text: str, reference_smiles: str,
                              reference_inchi: str) -> Tuple[bool, Optional[Chem.Mol], str]:
    """Re-read a written SDF and require strict identity + parseable 3D."""
    import tempfile as _tf
    if "\n" in sdf_text:  # text block, not a path
        _tmp = _tf.NamedTemporaryFile("w", suffix=".sdf", delete=False)
        _tmp.write(sdf_text)
        _tmp.close()
        _path = _tmp.name
    else:
        _path = sdf_text
    mol = next(iter(Chem.SDMolSupplier(_path, removeHs=False)), None)
    if sdf_text != _path:
        try:
            os.unlink(_path)
        except OSError:
            pass
    if mol is None:
        return False, None, "roundtrip_parse_failed"
    ok, detail = identity_check(mol, reference_smiles, reference_inchi)
    if not ok:
        return False, mol, f"roundtrip_identity_mismatch:{detail}"
    if mol.GetNumConformers() == 0:
        return False, mol, "roundtrip_missing_conformer"
    return True, mol, "ok"
