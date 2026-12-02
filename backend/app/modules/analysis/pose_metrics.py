"""Scientifically safe pose-comparison utilities.

Docking poses must be compared in the *receptor coordinate frame*.  A ligand-only
Kabsch alignment answers whether two isolated conformers have similar internal
geometry, but erases exactly the translation/rotation error that docking is meant
to measure.  The helpers below therefore never superpose the ligand.

Atom correspondence is derived from the molecular graph and all available
symmetry-equivalent mappings are evaluated.  Coordinate-only assignment is used
only as a labelled PDBQT fallback and is constrained by atom element/type.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    RDKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - deployment guard
    Chem = None
    rdFMCS = None
    RDKIT_AVAILABLE = False


@dataclass(frozen=True)
class PoseRMSDResult:
    """A receptor-frame RMSD result with mapping provenance."""

    rmsd: float
    matched_atoms: int
    coverage: float
    mapping_method: str
    symmetry_mappings_evaluated: int = 1


def mol_from_sdf(sdf_content: str):
    """Parse one SDF/Mol block while retaining its docked coordinates."""
    if not RDKIT_AVAILABLE or not sdf_content:
        return None
    mol = Chem.MolFromMolBlock(sdf_content, removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolBlock(sdf_content, removeHs=False, sanitize=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
    if mol is None or mol.GetNumConformers() == 0:
        return None
    try:
        return Chem.RemoveHs(mol, sanitize=False)
    except Exception:
        return mol


def _coords(mol, atom_indices: Sequence[int]) -> np.ndarray:
    conf = mol.GetConformer()
    return np.asarray(
        [
            [
                conf.GetAtomPosition(int(i)).x,
                conf.GetAtomPosition(int(i)).y,
                conf.GetAtomPosition(int(i)).z,
            ]
            for i in atom_indices
        ],
        dtype=float,
    )


def _direct_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """RMSD without centering, translation, rotation, or reflection."""
    if coords_a.shape != coords_b.shape or coords_a.size == 0:
        raise ValueError("coordinate arrays must be non-empty and have identical shape")
    delta = coords_a - coords_b
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def _full_graph_mappings(mol_a, mol_b, max_matches: int, use_chirality: bool = False) -> List[Tuple[int, ...]]:
    """Return target-B atom indices corresponding to atom order in query A."""
    if (
        mol_a.GetNumAtoms() != mol_b.GetNumAtoms()
        or mol_a.GetNumBonds() != mol_b.GetNumBonds()
    ):
        return []
    matches = mol_b.GetSubstructMatches(
        mol_a,
        uniquify=False,
        useChirality=use_chirality,
        maxMatches=max_matches,
    )
    return [m for m in matches if len(m) == mol_a.GetNumAtoms()]


def _full_element_connectivity_mappings(
    mol_a, mol_b, max_matches: int, use_chirality: bool = False
) -> List[Tuple[int, ...]]:
    """Map a complete ligand despite formal-charge/tautomer bond-order differences.

    Crystal files often omit hydrogens and formal charges while the docked ligand
    carries an explicit pH state.  This fallback is accepted only when an
    element/connectivity MCS spans every atom and every bond in both molecules;
    partial scaffold mappings remain forbidden.
    """
    if (
        mol_a.GetNumAtoms() != mol_b.GetNumAtoms()
        or mol_a.GetNumBonds() != mol_b.GetNumBonds()
    ):
        return []
    try:
        def normalized_copy(mol):
            copied = Chem.Mol(mol)
            for atom in copied.GetAtoms():
                atom.SetFormalCharge(0)
            copied.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(copied)
            return copied

        a = normalized_copy(mol_a)
        b = normalized_copy(mol_b)
        exact = b.GetSubstructMatches(
            a, uniquify=False, useChirality=use_chirality, maxMatches=max_matches
        )
        if exact:
            return [match for match in exact if len(match) == a.GetNumAtoms()]

        # Tautomers may shift formal bond orders while retaining the identical
        # complete elemental connectivity. Generic bonds handle that case; atom
        # elements and the full atom/bond counts remain mandatory.
        params = Chem.AdjustQueryParameters.NoAdjustments()
        params.makeBondsGeneric = True
        query = Chem.AdjustQueryProperties(a, params)
        matches = b.GetSubstructMatches(
            query, uniquify=False, useChirality=use_chirality, maxMatches=max_matches
        )
        return [match for match in matches if len(match) == a.GetNumAtoms()]
    except Exception:
        return []


def receptor_frame_rmsd_mols(
    mol_a,
    mol_b,
    *,
    allow_mcs: bool = False,
    min_mcs_coverage: float = 0.8,
    max_symmetry_matches: int = 4096,
    use_chirality: bool = False,
    require_same_identity: bool = False,
) -> Optional[PoseRMSDResult]:
    """Calculate symmetry-aware heavy-atom RMSD in a shared receptor frame.

    ``mol_a`` and ``mol_b`` must already be expressed in the same receptor
    coordinate system.  No ligand alignment is ever performed.
    """
    if not RDKIT_AVAILABLE or mol_a is None or mol_b is None:
        return None
    if mol_a.GetNumConformers() == 0 or mol_b.GetNumConformers() == 0:
        return None

    try:
        a = Chem.RemoveHs(mol_a, sanitize=False)
    except Exception:
        a = mol_a
    try:
        b = Chem.RemoveHs(mol_b, sanitize=False)
    except Exception:
        b = mol_b

    if require_same_identity:
        from app.modules.preparation.ligand_reconstruction import chemical_identity
        try:
            if chemical_identity(a) != chemical_identity(b):
                return None
        except Exception:
            return None
        use_chirality = True

    mappings = _full_graph_mappings(a, b, max_symmetry_matches, use_chirality)
    mapping_method = "full_graph_symmetry"
    if not mappings and not require_same_identity:
        mappings = _full_element_connectivity_mappings(a, b, max_symmetry_matches, use_chirality)
        mapping_method = "full_element_connectivity_symmetry"
    if mappings:
        coords_a = _coords(a, range(a.GetNumAtoms()))
        best = min(
            _direct_rmsd(coords_a, _coords(b, mapping))
            for mapping in mappings
        )
        return PoseRMSDResult(
            rmsd=best,
            matched_atoms=a.GetNumAtoms(),
            coverage=1.0,
            mapping_method=mapping_method,
            symmetry_mappings_evaluated=len(mappings),
        )

    if not allow_mcs:
        return None

    # MCS is intentionally a strict, labelled fallback.  Partial-graph RMSD must
    # never be presented as a full-ligand redocking success metric.
    try:
        mcs = rdFMCS.FindMCS(
            [a, b],
            timeout=10,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
        if not mcs or not mcs.smartsString:
            return None
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is None:
            return None
        coverage = mcs.numAtoms / max(a.GetNumAtoms(), b.GetNumAtoms(), 1)
        if mcs.numAtoms < 3 or coverage < min_mcs_coverage:
            return None
        matches_a = a.GetSubstructMatches(patt, uniquify=False, maxMatches=128)
        matches_b = b.GetSubstructMatches(patt, uniquify=False, maxMatches=128)
        if not matches_a or not matches_b:
            return None
        best = math.inf
        evaluated = 0
        for ma in matches_a:
            ca = _coords(a, ma)
            for mb in matches_b:
                best = min(best, _direct_rmsd(ca, _coords(b, mb)))
                evaluated += 1
        return PoseRMSDResult(
            rmsd=float(best),
            matched_atoms=mcs.numAtoms,
            coverage=float(coverage),
            mapping_method="mcs_partial_receptor_frame",
            symmetry_mappings_evaluated=evaluated,
        )
    except Exception:
        return None


def receptor_frame_rmsd_sdf(
    sdf_a: str,
    sdf_b: str,
    *,
    allow_mcs: bool = False,
    min_mcs_coverage: float = 0.8,
    require_same_identity: bool = False,
) -> Optional[PoseRMSDResult]:
    """Convenience wrapper for two SDF/Mol blocks."""
    return receptor_frame_rmsd_mols(
        mol_from_sdf(sdf_a),
        mol_from_sdf(sdf_b),
        allow_mcs=allow_mcs,
        min_mcs_coverage=min_mcs_coverage,
        require_same_identity=require_same_identity,
    )


def _pdbqt_atoms(content: str) -> List[Tuple[str, np.ndarray]]:
    atoms: List[Tuple[str, np.ndarray]] = []
    for line in (content or "").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_type = (line[77:].split() or [""])[0].upper()
        element = "".join(c for c in atom_type if c.isalpha()).upper()
        if element in {"H", "HD", "HS"} or element.startswith("H"):
            continue
        try:
            xyz = np.asarray(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
        except (TypeError, ValueError):
            continue
        atoms.append((element or atom_type, xyz))
    return atoms


def receptor_frame_rmsd_pdbqt(content_a: str, content_b: str) -> Optional[PoseRMSDResult]:
    """Element-constrained, non-superposing fallback for PDBQT-only poses."""
    atoms_a = _pdbqt_atoms(content_a)
    atoms_b = _pdbqt_atoms(content_b)
    if not atoms_a or len(atoms_a) != len(atoms_b):
        return None
    labels_a = [x[0] for x in atoms_a]
    labels_b = [x[0] for x in atoms_b]
    if sorted(labels_a) != sorted(labels_b):
        return None
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        if labels_a != labels_b:
            return None
        rmsd = _direct_rmsd(
            np.asarray([x[1] for x in atoms_a]),
            np.asarray([x[1] for x in atoms_b]),
        )
        return PoseRMSDResult(rmsd, len(atoms_a), 1.0, "pdbqt_ordered_fallback")

    total_sq = 0.0
    for label in sorted(set(labels_a)):
        ia = [i for i, value in enumerate(labels_a) if value == label]
        ib = [i for i, value in enumerate(labels_b) if value == label]
        ca = np.asarray([atoms_a[i][1] for i in ia])
        cb = np.asarray([atoms_b[i][1] for i in ib])
        cost = np.sum((ca[:, None, :] - cb[None, :, :]) ** 2, axis=2)
        rows, cols = linear_sum_assignment(cost)
        total_sq += float(cost[rows, cols].sum())
    return PoseRMSDResult(
        rmsd=float(np.sqrt(total_sq / len(atoms_a))),
        matched_atoms=len(atoms_a),
        coverage=1.0,
        mapping_method="pdbqt_element_assignment_fallback",
    )
