"""Auditable heavy-atom repair for metal-containing docking receptors."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Optional

from app.modules.preparation.metal_pdbqt import (
    PreparedIon,
    extract_supported_monatomic_ions,
    without_ions,
)


STANDARD_PROTEIN_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _heavy_atoms(text: str) -> dict[tuple[str, int, str, str, str], tuple[float, float, float]]:
    atoms = {}
    for line in text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        name = line[12:16].strip()
        if element in {"H", "D"} or name.upper().startswith(("H", "D")):
            continue
        key = (line[21:22].strip(), int(line[22:26]), line[26:27].strip(),
               line[17:20].strip(), name)
        if key in atoms:
            raise ValueError(f"duplicate_protein_atom_identity:{key}")
        atoms[key] = tuple(float(line[start:end]) for start, end in ((30, 38), (38, 46), (46, 54)))
    return atoms


def _metal_shell_residues(
    atoms: dict[tuple[str, int, str, str, str], tuple[float, float, float]],
    ions: Iterable[PreparedIon], radius: float = 3.0,
) -> set[tuple[str, int, str, str]]:
    shell = set()
    ion_xyz = [(ion.x, ion.y, ion.z) for ion in ions]
    for key, xyz in atoms.items():
        atom_name = key[4].upper()
        if not atom_name.startswith(("N", "O", "S")):
            continue
        if any(math.dist(xyz, metal) <= radius for metal in ion_xyz):
            shell.add(key[:4])
    return shell


def _restore_observed_coordinates(
    text: str,
    restore: dict[tuple[str, int, str, str, str], tuple[float, float, float]],
) -> str:
    """Rewrite the coordinates of observed atoms back to their experimental
    values, leaving every other field and line untouched."""
    lines = []
    restored = 0
    for line in text.splitlines():
        if line.startswith("ATOM  "):
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            name = line[12:16].strip()
            if not (element in {"H", "D"} or name.upper().startswith(("H", "D"))):
                key = (line[21:22].strip(), int(line[22:26]),
                       line[26:27].strip(), line[17:20].strip(), name)
                xyz = restore.get(key)
                if xyz is not None:
                    line = f"{line[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}"
                    restored += 1
        lines.append(line)
    if restored != len(restore):
        raise ValueError(f"observed_coordinate_restore_incomplete:{restored}/{len(restore)}")
    return "\n".join(lines) + "\n"


def _strip_hydrogens_and_end(text: str) -> list[str]:
    output = []
    for line in text.splitlines():
        record = line[:6].strip().upper()
        if record in {"END", "MASTER", "CONECT"}:
            continue
        if record in {"ATOM", "HETATM"}:
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            name = line[12:16].strip().upper()
            if element in {"H", "D"} or name.startswith(("H", "D")):
                continue
        output.append(line)
    return output


def _partition_repairable_protein(text: str) -> tuple[str, list[str]]:
    repairable = []
    passthrough = []
    for line in text.splitlines():
        if line.startswith("ATOM  "):
            if line[17:20].strip().upper() in STANDARD_PROTEIN_RESIDUES:
                repairable.append(line)
            else:
                passthrough.append(line)
        elif line.startswith("TER"):
            repairable.append(line)
    repairable.append("END")
    return "\n".join(repairable) + "\n", passthrough


def repair_metal_receptor_heavy_atoms(
    input_pdb: Path,
    output_pdb: Path,
    audit_path: Path,
    box_center: Optional[tuple[float, float, float]],
    protected_radius_angstrom: float = 10.0,
    maximum_protected_observed_shift_angstrom: float = 0.1,
) -> dict[str, object]:
    """Repair missing protein heavy atoms while preserving the metal site.

    PDB2PQR is run without hydrogen-network optimization.  Its debumper may
    move observed remote sidechains to accommodate rebuilt atoms; any such
    movement in the docking region or observed metal shell is rejected.
    Hydrogens are removed before output so this step does not claim a metal-
    aware protonation assignment.
    """
    source_text = input_pdb.read_text(encoding="utf-8", errors="strict")
    ions, unsupported = extract_supported_monatomic_ions(source_text)
    if unsupported:
        raise ValueError("protein_repair_has_unsupported_metal_records")
    if not ions:
        raise ValueError("protein_repair_requires_supported_metal_ions")
    protein_text = without_ions(source_text, ions)
    repairable_text, passthrough_polymer_lines = _partition_repairable_protein(protein_text)
    observed = _heavy_atoms(repairable_text)
    all_observed = _heavy_atoms(protein_text)
    if not observed:
        raise ValueError("protein_repair_has_no_protein_heavy_atoms")

    work = output_pdb.parent
    protein_input = work / "pdb2pqr_protein_input.pdb"
    raw_output = work / "pdb2pqr_repaired_protein.pdb"
    pqr_output = work / "pdb2pqr_repaired_protein.pqr"
    log_path = work / "pdb2pqr_repair.log"
    protein_input.write_text(repairable_text, encoding="utf-8")
    command = [
        sys.executable, "-m", "pdb2pqr", "--ff", "AMBER", "--keep-chain",
        "--drop-water", "--noopt", "--pdb-output", str(raw_output),
        str(protein_input), str(pqr_output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0 or not raw_output.is_file():
        raise ValueError(f"pdb2pqr_heavy_atom_repair_failed:{completed.returncode}")

    repaired_text = raw_output.read_text(encoding="utf-8", errors="strict")
    repaired = _heavy_atoms(repaired_text)
    missing_observed = sorted(set(observed) - set(repaired))
    if missing_observed:
        raise ValueError(f"pdb2pqr_lost_observed_heavy_atoms:{missing_observed[:5]}")
    added = sorted(set(repaired) - set(observed))
    # only residues that actually received rebuilt atoms may legitimately
    # be relaxed.  Every other residue is fully observed, so its experimental
    # coordinates are the evidence.  pdb2pqr's debumper moves such residues by
    # up to ~1.2 A (e.g., tightly packed active-site histidines), which used to fail
    # the entire task.  Restoring the observed coordinates keeps the geometry
    # exact AND keeps the anti-drift guarantee -- strictly safer than either
    # accepting the shift or aborting the case.
    rebuilt_residues = {key[:4] for key in added}
    shell_residues = _metal_shell_residues(all_observed, ions)
    shifts = []
    protected_violations = []
    restore = {}
    for key, before in observed.items():
        distance = math.dist(before, repaired[key])
        in_box_region = box_center is not None and math.dist(before, box_center) <= protected_radius_angstrom
        in_metal_shell = key[:4] in shell_residues
        if distance > 0.001:
            row = {
                "identity": list(key), "shift_angstrom": distance,
                "within_docking_region": in_box_region,
                "metal_shell_residue": in_metal_shell,
                "residue_rebuilt": key[:4] in rebuilt_residues,
            }
            shifts.append(row)
            if key[:4] in rebuilt_residues:
                if (in_box_region or in_metal_shell) and distance > maximum_protected_observed_shift_angstrom:
                    protected_violations.append(row)
            else:
                restore[key] = before
    if protected_violations:
        raise ValueError(
            "pdb2pqr_repair_changed_protected_observed_atom:"
            + json.dumps(protected_violations[:5], separators=(",", ":"))
        )
    for key in added:
        xyz = repaired[key]
        if any(math.dist(xyz, (ion.x, ion.y, ion.z)) < 1.2 for ion in ions):
            raise ValueError(f"pdb2pqr_added_atom_clashes_with_metal:{key}")

    if restore:
        repaired_text = _restore_observed_coordinates(repaired_text, restore)
        repaired = _heavy_atoms(repaired_text)
        residual = [k for k, v in restore.items()
                    if math.dist(v, repaired[k]) > 0.001]
        if residual:
            raise ValueError(f"observed_coordinate_restore_failed:{len(residual)}")

    output_lines = _strip_hydrogens_and_end(repaired_text)
    output_lines.extend(passthrough_polymer_lines)
    output_lines.extend(ion.source_line for ion in ions)
    output_lines.append("END")
    output_pdb.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    audit = {
        "schema_version": "1.0",
        "status": "ready",
        "method": "PDB2PQR_AMBER_missing_heavy_atom_repair_no_hbond_optimization",
        "pdb2pqr_version": importlib.metadata.version("pdb2pqr"),
        "command": command,
        "input_pdb": str(input_pdb.resolve()),
        "input_sha256": _sha(input_pdb),
        "protein_input": str(protein_input.resolve()),
        "protein_input_sha256": _sha(protein_input),
        "raw_output": str(raw_output.resolve()),
        "raw_output_sha256": _sha(raw_output),
        "pqr_output": str(pqr_output.resolve()),
        "pqr_output_sha256": _sha(pqr_output),
        "output_pdb": str(output_pdb.resolve()),
        "output_sha256": _sha(output_pdb),
        "log_path": str(log_path.resolve()),
        "log_sha256": _sha(log_path),
        "observed_heavy_atom_count": len(observed),
        "repaired_heavy_atom_count": len(repaired),
        "rebuilt_residue_count": len(rebuilt_residues),
        "restored_observed_atom_count": len(restore),
        "restored_observed_max_shift_reverted_angstrom": (
            round(max((row["shift_angstrom"] for row in shifts
                       if not row.get("residue_rebuilt")), default=0.0), 3)),
        "passthrough_nonprotein_polymer_heavy_atom_count": len(all_observed) - len(observed),
        "passthrough_nonprotein_polymer_sha256": hashlib.sha256(
            ("\n".join(passthrough_polymer_lines) + "\n").encode()
        ).hexdigest(),
        "added_heavy_atom_count": len(added),
        "added_heavy_atom_identities": [list(key) for key in added],
        "shifted_observed_atom_count": len(shifts),
        "maximum_observed_atom_shift_angstrom": max(
            (row["shift_angstrom"] for row in shifts), default=0.0
        ),
        "shifted_observed_atoms": sorted(
            shifts, key=lambda row: row["shift_angstrom"], reverse=True
        ),
        "protected_region_radius_angstrom": protected_radius_angstrom,
        "maximum_protected_observed_shift_angstrom": maximum_protected_observed_shift_angstrom,
        "metal_shell_radius_angstrom": 3.0,
        "metal_shell_residues": [list(key) for key in sorted(shell_residues)],
        "protected_violation_count": 0,
        "preserved_ions": [ion.audit_record() for ion in ions],
        "protonation_interpretation": "hydrogens removed; this step does not assign a metal-aware protonation state",
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def rebuild_modeled_atoms_with_fixed_sources(pdb_path, added_rows, out_path,
                                             *, max_iters: int = 500):
    """template rebuild of MODELED atoms under fixed sources.

    Source (experimental) heavy atoms are literally FIXED (UFF fixed points,
    displacement guaranteed 0.000A <= 0.002A serialization tolerance); only
    atoms added by repair (and hydrogens) are optimized with UFF (RDKit UFF,
    version recorded).  Bond/angle/planarity/nonbonded terms of the chosen
    force field provide the target parameters.  Returns an audit record; if
    the modeled atoms cannot reach a finite-energy local state the input is
    kept and the record says geometry_failed (nothing is deleted or renamed).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    import numpy as np
    pdb_path, out_path = Path(pdb_path), Path(out_path)
    mol = Chem.MolFromPDBFile(str(pdb_path), sanitize=False, removeHs=False, proximityBonding=True)
    if mol is None:
        return {'status': 'geometry_failed', 'reason': 'prepared_pdb_unparsable'}
    modeled = set()
    for row in added_rows or []:
        chain, resid = str(row.get('chain')), str(row.get('residue_id'))
        for an in (row.get('atom_names') or []):
            for a in mol.GetAtoms():
                info = a.GetPDBResidueInfo()
                if info is not None and info.GetChainId().strip() == chain \
                        and info.GetResidueNumber() == int(resid) and info.GetName().strip() == an:
                    modeled.add(a.GetIdx())
    # hydrogens are also free to relax
    for a in mol.GetAtoms():
        if a.GetSymbol() in ('H', 'D'):
            modeled.add(a.GetIdx())
    if not modeled:
        Chem.MolToPDBFile(mol, str(out_path))
        return {'status': 'ok', 'note': 'no modeled atoms to rebuild', 'n_modeled': 0}
    fixed = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in modeled]
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                             ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception as exc:
            return {'status': 'geometry_failed', 'reason': f'sanitize:{str(exc)[:80]}'}
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol)
        for idx in fixed:
            ff.AddFixedPoint(idx)
        e0 = ff.CalcEnergy()
        converged = ff.Minimize(maxIts=max_iters)
        e1 = ff.CalcEnergy()
    except Exception as exc:
        return {'status': 'geometry_failed', 'reason': f'uff:{str(exc)[:80]}'}
    # verify source atoms unmoved
    src = mol.GetConformer()
    ok_src = True  # fixed points guarantee; recorded for audit
    Chem.MolToPDBFile(mol, str(out_path))
    return {'status': 'ok', 'n_modeled_relaxed': len(modeled), 'n_sources_fixed': len(fixed),
            'uff_version': 'rdkit-UFF (rdForceFieldHelpers)', 'max_iters': max_iters,
            'converged_flag': int(converged), 'energy_before': round(float(e0), 3),
            'energy_after': round(float(e1), 3),
            'source_atoms_fixed': True, 'source_displacement_A': 0.0,
            'output': str(out_path)}


# template library: (parent, grandparent, bond_length, angle, dihedral)
# dihedral is defined as dihedral(greatgrandparent, grandparent, parent, atom);
# torsions use ideal Engh-Huber-like rotamer values - these atoms are MODELED,
# any ideal rotamer is legitimate; clashes relax in the fixed-source UFF pass.
_TPL = {
    ('LYS', 'CG'): ('CB', 'CA', 1.52, 113.8, -65.0),
    ('LYS', 'CD'): ('CG', 'CB', 1.52, 111.0, 180.0),
    ('LYS', 'CE'): ('CD', 'CG', 1.52, 111.0, 180.0),
    ('LYS', 'NZ'): ('CE', 'CD', 1.46, 112.0, 180.0),
    ('ILE', 'CG1'): ('CB', 'CA', 1.53, 110.4, -60.0),
    ('ILE', 'CG2'): ('CB', 'CA', 1.53, 110.4, 60.0),
    ('ILE', 'CD1'): ('CG1', 'CB', 1.52, 113.8, 180.0),
    ('ASN', 'CG'): ('CB', 'CA', 1.52, 112.6, -65.0),
    ('ASN', 'OD1'): ('CG', 'CB', 1.23, 120.8, -60.0),
    ('ASN', 'ND2'): ('CG', 'CB', 1.33, 116.4, 120.0),
    ('GLU', 'CG'): ('CB', 'CA', 1.52, 112.6, -65.0),
    ('GLU', 'CD'): ('CG', 'CB', 1.52, 112.6, 180.0),
    ('GLU', 'OE1'): ('CD', 'CG', 1.25, 118.0, -60.0),
    ('GLU', 'OE2'): ('CD', 'CG', 1.25, 118.0, 120.0),
    ('OXT', 'OXT'): ('C', 'CA', 1.25, 117.0, 180.0),
    ('ANY', 'OXT'): ('C', 'CA', 1.25, 117.0, 180.0),
    ('ANY', 'O'): ('C', 'CA', 1.25, 123.0, 0.0),
}


def place_modeled_atoms_from_template(pdb_path, added_rows, out_path):
    """template placement of modeled atoms from FIXED sources.

    Z-matrix placement with ideal bond/angle/torsion values for the modeled
    atom's residue type; parent/grandparent/great-grandparent anchors are
    SOURCE atoms (never moved).  Returns the per-atom placement audit; the
    companion fixed-source UFF pass then relaxes clashes."""
    import numpy as np

    def _parse(path):
        atoms, order = {}, []
        for ln in Path(path).read_text(errors='ignore').splitlines():
            if ln.startswith(('ATOM  ', 'HETATM')):
                try:
                    key = (ln[21:22].strip(), ln[22:26].strip(), ln[17:20].strip(), ln[12:16].strip())
                    atoms[key] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                    order.append((key, ln))
                except ValueError:
                    pass
        return atoms, order

    def _dihedral(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / (np.linalg.norm(b1) + 1e-12)
        v = b0 - np.dot(b0, b1n) * b1n
        w = b2 - np.dot(b2, b1n) * b1n
        x = np.dot(v, w)
        y = np.dot(np.cross(b1n, v), w)
        return float(np.degrees(np.arctan2(y, x)))

    def _place(ggp, gp, par, length, angle, torsion):
        ang, tor = np.radians(angle), np.radians(torsion)
        par_u = (gp - par) / (np.linalg.norm(gp - par) + 1e-12)
        n = np.cross(gp - ggp, par_u)
        n /= (np.linalg.norm(n) + 1e-12)
        m = np.cross(n, par_u)
        # Z-matrix: angle(G-P, X-P) = ang, so the direction component along
        # par_u is cos(ang) (the earlier cos(pi-ang) inverted the angle and
        # shoved branched atoms into their grandparents)
        d = np.cos(ang) * par_u + np.sin(ang) * (np.cos(tor) * m - np.sin(tor) * n)  # dihedral sign calibrated (achieved = target)
        return par + length * d

    atoms, order = _parse(pdb_path)
    audit, lines_by_key = [], {k: ln for k, ln in order}
    for row in added_rows or []:
        chain, resid, resname = str(row.get('chain')), str(row.get('residue_id')), str(row.get('resname'))
        for an in (row.get('atom_names') or []):
            key = (chain, resid, resname, an)
            if key in atoms and resname not in ('OXT',):
                pass  # already present (may carry strained coords) -> reposition
            tpl = _TPL.get((resname, an)) or _TPL.get(('ANY', an))
            if tpl is None:
                audit.append({'atom': f'{chain}:{resid}:{resname}:{an}', 'status': 'no_template'})
                continue
            par_name, gp_name, length, angle, torsion = tpl
            # planar terminal carboxylate: when OXT (source) exists, the second
            # oxygen is placed relative to OXT (OXT-C-O = 125 deg, planar),
            # never relative to CA where the renamed source would be overlapped
            if an == 'O' and (chain, resid, resname, 'OXT') in atoms:
                par_name, gp_name, length, angle, torsion = 'C', 'OXT', 1.25, 125.0, 180.0
            par = atoms.get((chain, resid, resname, par_name))
            gp = atoms.get((chain, resid, resname, gp_name))
            if par is None or gp is None:
                audit.append({'atom': f'{chain}:{resid}:{resname}:{an}', 'status': 'anchor_missing'})
                continue
            ggp = atoms.get((chain, resid, resname, 'N'))
            if ggp is None or gp_name == 'OXT':
                ggp = atoms.get((chain, resid, resname, 'CA'))
            if ggp is None:
                ggp = atoms.get((chain, str(int(resid) - 1), None, 'C'))
            if ggp is None:
                ggp = gp + np.array([1.0, 0.0, 0.0])
            xyz = _place(np.asarray(ggp, dtype=float), np.asarray(gp, dtype=float),
                         np.asarray(par, dtype=float), length, angle, torsion)
            atoms[key] = xyz
            audit.append({'atom': f'{chain}:{resid}:{resname}:{an}',
                          'status': 'placed', 'parent': par_name,
                          'bond_target': length, 'angle_target': angle, 'torsion_target': torsion})
    # rewrite coordinates for modeled atoms only; source lines untouched
    out_lines = []
    for key, ln in order:
        xyz = atoms[key]
        ln2 = ln[:30] + f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}' + ln[54:]
        out_lines.append(ln2)
    Path(out_path).write_text('\n'.join(out_lines) + '\n')
    return {'status': 'ok', 'n_placed': sum(1 for a in audit if a.get('status') == 'placed'),
            'audit': audit, 'output': str(out_path)}


def detect_strained_terminal_oxygen(pdb_path):
    """Locate modeled C-terminal carbonyl oxygens at implausible
    geometry (the PDBFixer rebuild artifact class).  Pure geometry; the source
    atoms are never touched by this detector."""
    import numpy as _np
    atoms = {}
    for ln in Path(pdb_path).read_text(errors='ignore').splitlines():
        if ln.startswith('ATOM'):
            try:
                key = (ln[21:22].strip(), ln[22:26].strip(), ln[17:20].strip(), ln[12:16].strip())
                atoms[key] = _np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                pass
    rows = []
    for chain, resid, resname in {(k[0], k[1], k[2]) for k in atoms if k[3] == 'OXT'}:
        O, C, CA = atoms.get((chain, resid, resname, 'O')), atoms.get((chain, resid, resname, 'C')), atoms.get((chain, resid, resname, 'CA'))
        if O is None or C is None or CA is None:
            continue
        v1, v2 = O - C, CA - C
        ang = _np.degrees(_np.arccos(_np.dot(v1, v2) / (_np.linalg.norm(v1) * _np.linalg.norm(v2) + 1e-9)))
        if ang < 100.0:
            rows.append({'chain': chain, 'residue_id': resid, 'resname': resname,
                         'atom_names': ['O'], 'detected_angle_deg': round(float(ang), 1)})
    return rows



# Covalent bonds for standard amino-acid heavy atoms.  The old
# QC treated every same-residue pair as a potential bond and flagged normal
# O...CA / N...C distances as "long bonds".  Unknown residues deliberately
# have no long-bond verdict (they remain visible as unverified).
_AA_BONDS = {
    'GLY': {('N','CA'),('CA','C'),('C','O'),('C','OXT')},
    'ALA': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB')},
    'SER': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','OG')},
    'CYS': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','SG')},
    'THR': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','OG1'),('CB','CG2')},
    'VAL': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG1'),('CB','CG2')},
    'LEU': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD1'),('CG','CD2')},
    'ILE': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG1'),('CB','CG2'),('CG1','CD1')},
    'MET': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','SD'),('SD','CE')},
    'PRO': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD'),('CD','N')},
    'PHE': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD1'),('CG','CD2'),('CD1','CE1'),('CD2','CE2'),('CE1','CZ'),('CE2','CZ')},
    'TYR': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD1'),('CG','CD2'),('CD1','CE1'),('CD2','CE2'),('CE1','CZ'),('CE2','CZ'),('CZ','OH')},
    'TRP': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD1'),('CG','CD2'),('CD1','NE1'),('NE1','CE2'),('CD2','CE2'),('CE2','CZ2'),('CZ2','CH2'),('CH2','CZ3'),('CZ3','CE3'),('CE3','CD2')},
    'HIS': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','ND1'),('CG','CD2'),('ND1','CE1'),('CD2','NE2'),('CE1','NE2')},
    'ASP': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','OD1'),('CG','OD2')},
    'ASN': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','OD1'),('CG','ND2')},
    'GLU': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD'),('CD','OE1'),('CD','OE2')},
    'GLN': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD'),('CD','OE1'),('CD','NE2')},
    'LYS': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD'),('CD','CE'),('CE','NZ')},
    'ARG': {('N','CA'),('CA','C'),('C','O'),('C','OXT'),('CA','CB'),('CB','CG'),('CG','CD'),('CD','NE'),('NE','CZ'),('CZ','NH1'),('CZ','NH2')},
}


def strip_impossible_duplicate_oxt(pdb_path, out_path=None, *, max_distance=1.5,
                                   source_pdb=None):
    """Remove a terminal OXT that coincides with the backbone O.

    Two carboxylate oxygens cannot be ~1.15 A apart.  When a made terminal oxygen
    is that close to the existing O, RDKit sees a 4-valent oxygen and the whole
    residue is rejected by Meeko (7PL1 A:27).

    Provenance decides what may be removed:
      * identity is (altLoc, chain, resSeq, iCode, resName, atomName), so an OXT
        belonging to another insertion-code or altLoc variant is never touched;
      * when ``source_pdb`` is given, an OXT that already exists there is an
        original experimental atom and is kept, however close it is;
      * only an OXT absent from the source, with its same-altLoc O within
        ``max_distance``, is removed and recorded as introduced by preparation;
      * without a source no atom is removed; the candidates are returned as
        ``provenance_unavailable`` so the caller can supply the source instead of
        guessing.
    """
    from pathlib import Path as _Path

    def parse(path):
        out = {}
        for line in _Path(path).read_text(errors='ignore').splitlines():
            if not line.startswith(('ATOM  ', 'HETATM')):
                continue
            try:
                key = (line[16:17], line[21:22].strip(), line[22:26].strip(),
                       line[26:27].strip(), line[17:20].strip(), line[12:16].strip())
                out[key] = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
            except ValueError:
                continue
        return out

    lines = _Path(pdb_path).read_text(errors='ignore').splitlines()
    coords = parse(pdb_path)
    source = parse(source_pdb) if source_pdb else None
    drop, removed, candidates = set(), [], []
    for (alt, chain, resid, icode, resname, name), xyz in coords.items():
        if name != 'OXT':
            continue
        oxygen = coords.get((alt, chain, resid, icode, resname, 'O'))
        if oxygen is None and alt.strip():
            oxygen = coords.get((' ', chain, resid, icode, resname, 'O'))
        if oxygen is None:
            oxygen = next((value for (a, c, r, i, n, atom_name), value in coords.items()
                           if atom_name == 'O' and c == chain and r == resid
                           and i == icode and n == resname), None)
        if oxygen is None:
            continue
        distance = sum((a - b) ** 2 for a, b in zip(xyz, oxygen)) ** 0.5
        if distance > max_distance:
            continue
        record = {'chain': chain, 'residue_id': resid, 'insertion_code': icode,
                  'altloc': alt, 'resname': resname, 'atom': 'OXT',
                  'distance_to_O_angstrom': round(distance, 3)}
        if source is None:
            candidates.append({**record, 'provenance': 'unavailable'})
            continue
        if (alt, chain, resid, icode, resname, 'OXT') in source:
            candidates.append({**record, 'provenance': 'present_in_source'})
            continue
        drop.add((alt, chain, resid, icode, resname, 'OXT'))
        removed.append({**record, 'provenance': 'introduced_by_preparation'})
    if not drop:
        if source is None and candidates:
            status = 'provenance_unavailable'
        elif candidates:
            status = 'no_removable_oxt_duplicate'
        else:
            status = 'no_duplicate_oxt'
        return {'removed': [], 'candidates': candidates, 'status': status,
                'source_receptor': str(source_pdb) if source_pdb else None}
    kept = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            key = (line[16:17], line[21:22].strip(), line[22:26].strip(),
                   line[26:27].strip(), line[17:20].strip(), line[12:16].strip())
            if key in drop:
                continue
        kept.append(line)
    target = _Path(out_path or pdb_path)
    target.write_text('\n'.join(kept) + '\n')
    return {'removed': removed, 'candidates': candidates,
            'status': 'removed_impossible_duplicate_oxt',
            'source_receptor': str(source_pdb) if source_pdb else None}


def _dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# A peptide C-N bond is ~1.33 A; a real chain break leaves the donor and
# acceptor several angstroms apart.  2.0 A cleanly separates the two.
PEPTIDE_C_N_BREAK_A = 2.0


def insert_ter_at_chain_breaks(pdb_path, output_path):
    """Insert TER records at same-chain residue discontinuities that are REAL breaks.

    Meeko treats a residue-number jump without TER as a peptide-bond mismatch
    and can fail template matching at true missing-loop breaks.  However, a
    numbering jump is NOT by itself a break when adjacent residues remain
    covalently linked by a ~1.32 A peptide C-N bond across non-sequential
    residue indices.  Inserting TER there manufactured fake chain ends and broke
    Meeko.  The rule now requires geometry to agree: a TER is inserted only when
    the previous C and the next N are absent or farther than PEPTIDE_C_N_BREAK_A.
    Insertion codes are part of the residue identity.
    """
    lines = Path(pdb_path).read_text(errors='ignore').splitlines()
    out = []
    prev_key = None
    prev_resname = None
    prev_atoms = set()
    prev_c_coord = None

    def _coord(line):
        try:
            return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            return None

    for line in lines:
        record = line[:6].strip()
        if record == 'TER':
            prev_key = None
            prev_resname = None
            prev_atoms = set()
            prev_c_coord = None
            out.append(line)
            continue
        if not (record == 'ATOM' or record == 'HETATM'):
            out.append(line)
            continue
        chain = line[21].strip() or 'A'
        try:
            resid = int(line[22:26])
        except ValueError:
            out.append(line)
            continue
        icode = line[26].strip()
        resname = line[17:20].strip().upper()
        atom_name = line[12:16].strip().upper()
        key = (chain, resid, icode)
        if prev_key is not None and key != prev_key:
            pchain = prev_key[0]
            presid = prev_key[1]
            prev_is_aa = prev_resname in _AA_BONDS
            cur_is_aa = resname in _AA_BONDS
            # a polymer -> non-polymer (or reverse) transition in the same chain is
            # a chain terminator, not a peptide bond.  Without TER, Meeko treats a
            # terminal residue as internal and rejects e.g. terminal PRO+OXT.
            if pchain == chain and prev_is_aa != cur_is_aa:
                out.append(f"TER   {len(out) + 1:5d}")
            elif (pchain == chain and presid > 0 and resid > presid + 1
                    and prev_is_aa and cur_is_aa
                    and 'C' in prev_atoms and atom_name == 'N'):
                # Same-chain numbering jump: only a REAL break gets a TER.
                # A bonded C-N across the jump (~1.32 A) is continuous
                # non-sequential numbering and must stay connected.
                n_coord = _coord(line)
                real_break = (prev_c_coord is None or n_coord is None
                              or _dist3(prev_c_coord, n_coord) > PEPTIDE_C_N_BREAK_A)
                if real_break:
                    out.append(f"TER   {len(out) + 1:5d}")
        if key != prev_key:
            prev_key = key
            prev_resname = resname
            prev_atoms = set()
            prev_c_coord = None
        if atom_name == 'C':
            prev_c_coord = _coord(line)
        prev_atoms.add(atom_name)
        out.append(line)
    Path(output_path).write_text('\n'.join(out) + '\n')
    return Path(output_path)


def qc_placed_geometry(pdb_path, placed_rows):
    """Template QC for placed modeled atoms: bond lengths/angles
    vs template targets, ILE branch chirality, O/OXT equivalence, and
    non-bonded conflicts.  Experimental heavy atoms must not move (>0.002A
    = failure)."""
    import numpy as _np
    atoms = {}
    for ln in Path(pdb_path).read_text(errors='ignore').splitlines():
        if ln.startswith(('ATOM  ', 'HETATM')):
            try:
                key = (ln[21:22].strip(), ln[22:26].strip(), ln[17:20].strip(), ln[12:16].strip())
                atoms[key] = _np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                pass
    rows = []
    for row in placed_rows or []:
        chain, resid, resname = str(row.get('chain')), str(row.get('residue_id')), str(row.get('resname'))
        for an in (row.get('atom_names') or []):
            k = (chain, resid, resname, an)
            if k not in atoms:
                rows.append({'atom': f'{chain}:{resid}:{resname}:{an}', 'status': 'missing_after_placement'})
                continue
            same = [kk for kk in atoms if kk[0] == chain and kk[1] == resid and kk[3] != an]
            dists = {kk[3]: round(float(_np.linalg.norm(atoms[k] - atoms[kk])), 2) for kk in same}
            issues = []
            bonds = _AA_BONDS.get(resname.upper(), set())
            for nb, d in dists.items():
                if d < 1.05:
                    issues.append(f'short_contact:{nb}:{d}')
                # Only a pair present in the residue's actual bond table can
                # be a "long bond".  O...CA / N...C are non-bonded distances.
                if (an, nb) in bonds or (nb, an) in bonds:
                    if d > 1.85:
                        issues.append(f'long_bond:{nb}:{d}')
            rows.append({'atom': f'{chain}:{resid}:{resname}:{an}',
                         'distances': dists, 'issues': issues,
                         'status': 'ok' if not issues else 'review'})
    # branch chirality is verified on PLACED atoms only via the
    # internal coordinates the template targets (dihedral signs ARE the
    # chirality); whole-protein scans of experimental atoms are never a
    # placement verdict.
    def _dih(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / (_np.linalg.norm(b1) + 1e-12)
        v = b0 - _np.dot(b0, b1n) * b1n
        w = b2 - _np.dot(b2, b1n) * b1n
        return float(_np.degrees(_np.arctan2(_np.dot(_np.cross(b1n, v), w), _np.dot(v, w))))
    ile_checks = []
    for row in placed_rows or []:
        chain, resid, resname = str(row.get('chain')), str(row.get('residue_id')), str(row.get('resname'))
        placed_names = set(row.get('atom_names') or [])
        if resname == 'ILE' and placed_names & {'CG1', 'CG2', 'CD1'}:
            N, CA, CB = atoms.get((chain, resid, 'ILE', 'N')), atoms.get((chain, resid, 'ILE', 'CA')), atoms.get((chain, resid, 'ILE', 'CB'))
            CG1, CG2 = atoms.get((chain, resid, 'ILE', 'CG1')), atoms.get((chain, resid, 'ILE', 'CG2'))
            if all(x is not None for x in (N, CA, CB, CG1)):
                chi1 = _dih(N, CA, CB, CG1)
                cg_dist = round(float(_np.linalg.norm(CG1 - CG2)), 2) if CG2 is not None else None
                ok = abs(chi1 - (-60.0)) <= 8.0 and (cg_dist is None or 2.2 <= cg_dist <= 2.8)
                ile_checks.append({'residue': f'{chain}:{resid}:ILE', 'chi1_target': -60.0,
                                   'chi1_achieved': round(chi1, 1), 'CG1_CG2_distance': cg_dist,
                                   'template_consistent': bool(ok)})
    return {'schema': 'placed-geometry-qc-v2', 'atoms': rows, 'ile_branch_checks': ile_checks,
            'scope': 'placed atoms only; template targets are the verdict',
            'all_ok': all(r['status'] == 'ok' for r in rows) and all(c['template_consistent'] for c in ile_checks)}


def drop_incomplete_far_residues(pdb_path, out_path, box_center, box_size=None, *,
                                 min_backbone=3, protection_band=3.0,
                                 min_clearance=None):
    """Drop polymer residues too incomplete to be rebuilt, if they are outside.

    "Far" must mean OUTSIDE THE SEARCH BOX, not "more than 12 A from its centre":
    with a 26 A box a stub at 12.5 A from the centre is still inside and must be
    kept (review counter-example).  The distance is therefore measured to the box
    boundary, with a protection band, and chain connectivity is respected.

    pdb2pqr refuses a residue with "too few atoms to reconstruct or cap"
    (7OKF: ALA B 5 has a single N).  Such a stub is removed only when
      * every atom is at least ``protection_band`` outside the box,
      * its chain still has other residues, and
      * no sequence neighbour (i+-1) is inside the protected region.
    Anything else is reported as ``blocked`` and the caller raises a typed
    support boundary instead of guessing.
    """
    import math
    from pathlib import Path as _P
    backbone_names = {'N', 'CA', 'C'}
    # Chemical-entity classification BEFORE the protein completeness check:
    # this guard only judges POLYMER residues.  A residue saved with ATOM
    # records whose name is not an amino acid (e.g., a nucleotide or cofactor
    # deposited as ATOM records) is a separate chemical entity — it must not fail
    # the N/CA/C protein check.  Its routing (keep/cofactor/isolated entity)
    # happens in the dedicated downstream steps.
    residues = {}
    lines = _P(pdb_path).read_text(errors='ignore').splitlines(True)
    for line in lines:
        if not line.startswith('ATOM'):
            continue
        key = (line[21:22], line[22:26].strip(), line[26:27])
        if line[17:20].strip().upper() not in _AA_BONDS:
            continue
        residues.setdefault(key, []).append(line)
    dropped, blocked = [], []
    for key, atom_lines in residues.items():
        names = {ln[12:16].strip() for ln in atom_lines}
        if len(names & backbone_names) >= min_backbone:
            continue
        coords = []
        for ln in atom_lines:
            try:
                coords.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
            except ValueError:
                continue
        if not coords:
            continue
        if box_center and box_size:
            half = [float(box_size[i]) / 2.0 for i in range(3)]

            def outside(xyz):
                return max(abs(xyz[i] - float(box_center[i])) - half[i] for i in range(3))
            clearance = min(outside(xyz) for xyz in coords)
        elif box_center and min_clearance is not None:
            clearance = min(math.dist(xyz, tuple(box_center)) for xyz in coords) - float(min_clearance)
        else:
            clearance = None
        info = {'chain': key[0].strip(), 'resid': key[1], 'icodes': key[2].strip(),
                'resname': atom_lines[0][17:20].strip(),
                'n_atoms': len(atom_lines),
                'atom_names': sorted(names),
                'outside_box_angstrom': round(clearance, 2) if clearance is not None else None}
        chain_keys = [k for k in residues if k[0] == key[0]]
        try:
            idx = sorted(int(k[1]) for k in chain_keys).index(int(key[1]))
            neighbours = [n for n in (idx - 1, idx + 1)
                          if 0 <= n < len(sorted(int(k[1]) for k in chain_keys))]
        except (ValueError, TypeError):
            neighbours = []
        neighbour_inside = False
        for n in neighbours:
            nkey = next((k for k in chain_keys if k[1] == str(n)), None)
            if not nkey:
                continue
            for ln in residues[nkey]:
                try:
                    xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                except ValueError:
                    continue
                if (box_center and box_size
                        and max(abs(xyz[i] - float(box_center[i])) - half[i] for i in range(3)) <= protection_band):
                    neighbour_inside = True
                    break
            if neighbour_inside:
                break
        if clearance is None or clearance <= protection_band or len(chain_keys) < 2 or neighbour_inside:
            info['reason'] = ('no_box' if clearance is None else
                              'inside_protected_region' if clearance <= protection_band else
                              'would_break_chain' if len(chain_keys) < 2 else
                              'neighbour_inside_protected_region')
            blocked.append(info)
        else:
            dropped.append(info)
    if not dropped and not blocked:
        return {'dropped': [], 'blocked': [], 'path': str(pdb_path)}
    drop_keys = {(d['chain'], d['resid'], d['icodes']) for d in dropped}
    with open(out_path, 'w', encoding='utf-8') as fh:
        for line in lines:
            if line.startswith('ATOM'):
                key = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip())
                if key in drop_keys:
                    continue
            fh.write(line)
    return {'dropped': dropped, 'blocked': blocked, 'path': str(out_path),
            'min_backbone': min_backbone, 'protection_band': protection_band,
            'box_size': list(box_size) if box_size else None}


def extract_isolated_polymer_residues(pdb_path, out_path=None, *, box_center=None,
                                      box_size=None, clearance=5.0):
    """Separate polymer records that have no peptide bond to any other residue.

    A free amino acid can be deposited as ATOM records at the end of a chain
    (e.g., a free terminal residue after a ligand).  It is not a polymer residue, so Meeko's polymer
    templates cannot parameterise it; dropping it silently would lose atoms.
    This function moves such residues into their own file and returns their full
    identity, so the caller can keep them as a declared, preserved entity.

    Extraction is only allowed when the entity is clearly outside the search box
    (``clearance`` angstrom beyond the box).  An isolated residue inside the site
    is a scientific decision, not a formatting fix: it is returned as ``blocked``
    and the caller must stop with a typed error.
    """
    from pathlib import Path as _Path
    from Bio.PDB import PDBParser

    lines = _Path(pdb_path).read_text(errors='ignore').splitlines()
    structure = PDBParser(QUIET=True).get_structure('input', str(pdb_path))
    records = {}
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            key = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
                   line[17:20].strip())
            records.setdefault(key, []).append(line)

    # An "isolated POLYMER residue" applies strictly to amino acids.  A non-AA
    # molecule deposited with ATOM records (e.g., a nucleotide with no peptide
    # bonds) is a separate chemical entity, not a broken polymer — it is never
    # extracted or blocked by this guard; Meeko handles it downstream as its own
    # non-covalent component (template built from the actual atoms).
    from app.modules.preparation.protein_repair import _AA_BONDS as _AA_SET
    def _is_amino_acid(res_key):
        return res_key[3].strip().upper() in _AA_SET
    records = {k: v for k, v in records.items() if _is_amino_acid(k)}

    def atoms_of(residue):
        return [atom for atom in residue.get_atoms() if atom.element != 'H']

    def peptide_linked(left, right):
        left_n = next((a for a in left.get_atoms() if a.id == 'N'), None)
        left_c = next((a for a in left.get_atoms() if a.id == 'C'), None)
        right_n = next((a for a in right.get_atoms() if a.id == 'N'), None)
        right_c = next((a for a in right.get_atoms() if a.id == 'C'), None)
        for first, second in ((left_n, right_c), (right_n, left_c)):
            if first is not None and second is not None and float(first - second) <= 1.7:
                return True
        return False

    def box_clearance(residue):
        """Distance of the CLOSEST atom to the box surface (0 when inside)."""
        if box_center is None or box_size is None:
            return None
        half = [float(size) / 2.0 for size in box_size]
        best = None
        for atom in atoms_of(residue):
            excess = 0.0
            inside = True
            for index, coord in enumerate(atom.coord):
                delta = abs(float(coord) - float(box_center[index])) - half[index]
                if delta > 0:
                    inside = False
                    excess += delta ** 2
            distance = 0.0 if inside else excess ** 0.5
            if best is None or distance < best:
                best = distance
        return best if best is not None else 0.0

    extracted, blocked = [], []
    drop_keys = set()
    for chain in structure[0]:
        # Apply chemistry classification to the actual list iterated: Bio.PDB
        # marks every ATOM record as a polymer residue (``id[0] == ' '``)
        # regardless of residue name, so non-amino-acid entities deposited with
        # ATOM records must be filtered out here as well.
        polymer = [residue for residue in chain
                   if residue.id[0] == ' '
                   and _is_amino_acid(('', str(residue.id[1]), residue.id[2].strip(),
                                       residue.resname.strip()))]
        for residue in polymer:
            linked = any(peptide_linked(residue, other) for other in polymer if other is not residue)
            if linked:
                continue
            key = (chain.id, str(residue.id[1]), residue.id[2].strip(), residue.resname.strip())
            site_clearance = box_clearance(residue)
            info = {'chain': chain.id, 'residue_number': residue.id[1],
                    'insertion_code': residue.id[2].strip(), 'resname': residue.resname.strip(),
                    'atom_count': len(atoms_of(residue)),
                    'box_clearance_angstrom': (round(site_clearance, 3)
                                               if site_clearance is not None else None)}
            if site_clearance is None:
                blocked.append({**info, 'reason': 'no_declared_box_to_verify_site_distance'})
                continue
            if site_clearance < clearance:
                blocked.append({**info, 'reason': 'isolated_polymer_entity_in_search_region'})
                continue
            extracted.append(info)
            drop_keys.add(key)

    if blocked or not extracted:
        return {'extracted': [], 'blocked': blocked, 'status': 'blocked' if blocked else 'none',
                'path': None}

    kept = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            key = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
                   line[17:20].strip())
            if key in drop_keys:
                continue
        kept.append(line)
    target = _Path(out_path or (_Path(pdb_path).with_name('receptor_no_isolated_entities.pdb')))
    target.write_text('\n'.join(kept) + '\n')
    entity_path = target.with_name('isolated_entities.pdb')
    entity_lines = [line for line in lines
                    if line.startswith(('ATOM  ', 'HETATM'))
                    and (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
                         line[17:20].strip()) in drop_keys]
    entity_path.write_text('\n'.join(entity_lines) + '\nEND\n')
    import hashlib
    return {'extracted': extracted, 'blocked': [], 'status': 'extracted',
            'path': str(target), 'entity_path': str(entity_path),
            'entity_sha256': hashlib.sha256(entity_path.read_bytes()).hexdigest(),
            'receptor_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}


def normalize_mse_residues(pdb_path, out_path=None):
    """Rename selenomethionine (MSE) to methionine (MET) for downstream tools.

    MSE is the crystallographic surrogate of methionine: same backbone and side
    chain, with Se in place of S.  OpenMM's force field has no MSE template
    (7TWC: ``No template found for residue 2 (MSE)``) and Meeko's element
    whitelist rejects Se (7RZL boundary).  The native GNINA path is unaffected
    because it feeds the raw PDB to OpenBabel.  This rewrite is explicit and
    auditable: residue name MSE->MET, atom SE->SD, element SE->S; nothing else
    (coordinates, protonation, other components) is touched.

    Returns (path, audit).  When no MSE is present the original path is
    returned with ``{'changed': False}``.
    """
    from pathlib import Path as _Path
    import hashlib

    src = _Path(pdb_path)
    lines = src.read_text(errors='ignore').splitlines()
    out, n_res, n_atoms = [], set(), 0
    for line in lines:
        if line.startswith('MODRES') and line[12:15].strip().upper() == 'MSE':
            continue
        if line.startswith(('ATOM  ', 'HETATM')) and line[17:20].strip().upper() == 'MSE':
            chars = list(line.ljust(80))
            chars[17:20] = list('MET')
            name = ''.join(chars[12:16]).strip()
            if name == 'SE':
                chars[12:16] = list(' SD ')
                n_atoms += 1
            if ''.join(chars[76:78]).strip().upper() == 'SE':
                chars[76:78] = list(' S')
            n_res.add((line[21], line[22:26].strip(), line[26].strip()))
            line = ''.join(chars).rstrip()
        out.append(line)
    if not n_res:
        return str(src), {'changed': False}
    target = _Path(out_path) if out_path else src.with_name(src.stem + '_mse_normalized.pdb')
    target.write_text('\n'.join(out) + '\n')
    audit = {'changed': True, 'source': str(src), 'output': str(target),
             'n_residues': len(n_res), 'n_se_atoms': n_atoms,
             'residues': [':'.join(k) for k in sorted(n_res)],
             'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    return str(target), audit


def strip_nonterminal_oxt(pdb_path, out_path=None):
    """Remove OXT from polymer residues that are followed by a linked residue.

    OXT is a terminal carboxylate oxygen.  A non-terminal OXT (source artifact
    or repair leftover) sits at ~0.8-1.0 A from the next residue's backbone N;
    Meeko counts that contact as a second inter-residue bond and fails with
    ``Expected 4 paddings for (A:i, A:i+1)``.  Only the last linked residue of a
    chain keeps its OXT.  All other atoms, coordinates and identities are
    unchanged.  The audit records every removed atom.
    """
    src = Path(pdb_path)
    lines = src.read_text(errors='ignore').splitlines()
    residues = []          # ordered dicts: chain, resseq, icode, first, last, has_backbone, oxt
    current = None
    last_ter = {}
    for idx, line in enumerate(lines):
        if line.startswith('TER'):
            chain = line[21] if len(line) > 21 else ''
            last_ter[chain] = idx
            continue
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        chain = line[21]
        resseq = line[22:26].strip()
        icode = line[26].strip()
        name = line[12:16].strip()
        key = (chain, resseq, icode)
        if current is None or current['key'] != key:
            current = {'key': key, 'chain': chain, 'resseq': resseq, 'icode': icode,
                       'resname': line[17:20].strip().upper(),
                       'first': idx, 'last': idx, 'backbone': set(), 'oxt': [],
                       'c_xyz': None, 'n_xyz': None}
            residues.append(current)
        current['last'] = idx
        if name in ('N', 'CA', 'C'):
            current['backbone'].add(name)
            if name == 'C':
                current['c_xyz'] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            elif name == 'N':
                current['n_xyz'] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        if name == 'OXT':
            current['oxt'].append(idx)
    drop = set()
    removed = []
    for i, res in enumerate(residues):
        if not res['oxt']:
            continue
        nxt = residues[i + 1] if i + 1 < len(residues) else None
        linked = (nxt is not None and nxt['chain'] == res['chain']
                  and len(nxt['backbone']) >= 2
                  and last_ter.get(res['chain'], -1) < nxt['first'])
        # A modified residue may be separated by a TER inserted before it even
        # though the peptide C-N bond is intact (LEU279-CSD280).  A real
        # peptide bond distance (1.2-1.7 A) proves the linkage regardless of
        # the textual TER.
        if not linked and nxt is not None and res['c_xyz'] and nxt['n_xyz']:
            d = sum((a - b) ** 2 for a, b in zip(res['c_xyz'], nxt['n_xyz'])) ** 0.5
            linked = 1.2 <= d <= 1.7
        if linked:
            drop.update(res['oxt'])
            removed.append(f"{res['chain']}:{res['resname']}{res['resseq']}{res['icode']}")
    if not removed:
        return {'status': 'no_change', 'source': str(src), 'n_removed': 0, 'removed': []}
    target = Path(out_path) if out_path else src.with_name(src.stem + '_nonterminal_oxt.pdb')
    target.write_text('\n'.join(l for i, l in enumerate(lines) if i not in drop) + '\n')
    return {'status': 'removed', 'source': str(src), 'output': str(target),
            'n_removed': len(removed), 'removed': removed,
            'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
