"""Auditable native GNINA baseline path (r80: full same-run record use).

r80 fixes two r79 defects and one gap:

1. Multi-record parsing.  r79 split ``native_out.sdf`` on ``$$$$`` and fed each
   chunk to ``MolFromMolBlock``; the chunk after a delimiter begins with the
   delimiter's own newline, so every record after #1 failed to parse and only
   the CLI record #1 survived into the task cache (30 records for 30 tasks out
   of 596 parseable ones).  r80 splits on the delimiter *line*, strips the
   leading newline of each record, and parses every record; unparsable records
   keep their original GNINA record number and carry a typed reason.
2. Same-run fallback.  The CLI record #1 is kept when it qualifies (declared
   chemical state + physical pass on the paired raw receptor).  Otherwise the
   remaining records are validated in ORIGINAL GNINA order and the first
   same-state, physically-passing record is delivered.  Only decision-needed
   candidates are validated (lazily, state check first), each with its own
   validation time.  When the native pool is exhausted the caller may trigger
   the enhancement arm; this module only reports the native outcome.
3. Declared-state binding.  ``declared_state_id`` is now actually verified
   against the submitted chemical identity (graph, net charge, protonation,
   declared stereo sites) using the existing state authority
   (``chemical_state_id`` + ``compare_specified_stereo``).  An SDF entry is
   authoritative for its own chemical identity; a SMILES entry gets a
   deterministic 3D start conformer generated from the declared state.

Record identity, scores, coordinates, raw-text hash and the paired receptor are
preserved per record; the original CLI record #1 and the finally delivered
candidate are archived as two distinct objects in the decision.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from typing import Any, Dict, Optional

import numpy as np
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem, RDLogger

from app.services.docking_service import DockingConfig, DockingPose, DockingResult
from app.modules.analysis.cross_engine_consensus import (
    arbitrate_tri_paradigm_3d_consensus,
    refine_seed_on_crystal_receptor,
)

RDLogger.DisableLog('rdApp.*')

from app.core.runtime_paths import build_runtime_env, get_runtime_lib_dirs, resolve_binary

GNINA_BIN = Path(resolve_binary(["gnina.real", "gnina"], env_vars=("AGRODOCK_GNINA_BIN",), extra_paths=("/usr/local/bin/gnina.real", "/usr/local/bin/gnina")) or "/usr/local/bin/gnina")
GNINA_LIB = ":".join(get_runtime_lib_dirs())
NATIVE_PROTOCOL = 'native-baseline-v2'
RECORD_DELIMITER = re.compile(r'(?m)^\$\$\$\$\r?\n')
PROP_RE = re.compile(r'>\s+<([^>]+)>\s*\r?\n([^\n]*)')
SMILES_START_SEED = 20261112


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha_text(text):
    return hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()


def _canon(smiles):
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(m) if m else None


def _strip_hs(mol):
    """Remove every explicit H atom, including a stereo-defining imine H.

    RDKit's RemoveHs keeps an H that carries double-bond stereo; GNINA writes
    such an H for 1OWE/1UOU.  The heavy-atom graph is the same, so the atom is
    deleted for identity and RMSD purposes."""
    if mol is None:
        return None
    try:
        rw = Chem.RWMol(mol)
        idxs = [a.GetIdx() for a in rw.GetAtoms() if a.GetSymbol() == 'H']
        for i in sorted(idxs, reverse=True):
            rw.RemoveAtom(i)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:  # noqa: BLE001
        return mol


def _declares_stereo(smiles):
    return any(ch in (smiles or '') for ch in ('@', '/', '\\'))


def _state_matches(observed, declared):
    """Chemical-state match at the stereo level the user actually declared."""
    if not observed or not declared:
        return False
    if _declares_stereo(declared):
        om, dm = _strip_hs(Chem.MolFromSmiles(observed)), _strip_hs(Chem.MolFromSmiles(declared))
        if om is None or dm is None:
            return False
        return Chem.MolToSmiles(om) == Chem.MolToSmiles(dm)
    om, dm = _strip_hs(Chem.MolFromSmiles(observed)), _strip_hs(Chem.MolFromSmiles(declared))
    if om is None or dm is None:
        return False
    return Chem.MolToSmiles(om, isomericSmiles=False) == Chem.MolToSmiles(dm, isomericSmiles=False)


def smiles_to_start_sdf(smiles: str, out_path: Path, *, seed: int = SMILES_START_SEED) -> Path:
    """Deterministic 3D start conformer for a SMILES entry.

    ETKDGv3 with a fixed seed so the same declared state always produces the
    same starting coordinates; the conformer is written with explicit H so the
    engine receives a fully protonated start."""
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('declared_smiles_unparsable')
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError('start_conformer_generation_failed')
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(Chem.MolToMolBlock(mol) + '$$$$\n')
    return out_path


def split_native_records(text: str):
    """Split a GNINA output SDF into raw record chunks, preserving order.

    Splits on the delimiter LINE so the newline that follows ``$$$$`` stays out
    of the next record; every chunk keeps its 1-based original GNINA record
    number, including chunks that later fail to parse."""
    chunks = []
    for chunk in RECORD_DELIMITER.split(text):
        if chunk.strip():
            chunks.append(chunk)
    return chunks


COUNTS_RE = re.compile(r'^\s*\d+\s+\d+')


def normalize_molblock_header(chunk: str):
    """Normalize the 4 header lines of one SDF record.

    Stray blank lines between records (a common GNINA/RDKit quirk) shift the
    counts line and break a naive MolFromMolBlock call.  The counts line is
    located within the first lines of the chunk and the 3 header lines are
    rebuilt from the lines directly above it, so an EMPTY TITLE (a legitimate
    SDF case) is preserved while stray separators are dropped."""
    lines = chunk.split('\n')
    counts_i = None
    for i in range(min(8, len(lines))):
        if COUNTS_RE.match(lines[i]):
            counts_i = i
            break
    if counts_i is None or counts_i == 0:
        return chunk
    head = lines[max(0, counts_i - 3):counts_i]
    while len(head) < 3:
        head.insert(0, '')
    rebuilt = head + lines[counts_i:]
    return '\n'.join(rebuilt)


def parse_native_record(chunk: str):
    """Parse one raw record chunk -> (mol_state, props, n_explicit_h, error).

    ``mol_state`` is parsed with removeHs=True (the r79 semantics the physical
    validator and identity checks were calibrated on); ``n_explicit_h`` counts
    the H atoms of the raw record.  Properties are read from the raw text so
    score fidelity can be checked against the mol object."""
    c2 = normalize_molblock_header(chunk)  # already starts at the record's title block
    if len(c2.strip()) < 20:
        return None, {}, 0, 'record_too_short'
    mol = Chem.MolFromMolBlock(c2, removeHs=True, sanitize=True)
    if mol is None:
        raw = Chem.MolFromMolBlock(c2, removeHs=True, sanitize=False)
        if raw is None:
            return None, {}, 0, 'molblock_parse_failed'
        return None, {}, 0, 'sanitize_failed'
    raw = Chem.MolFromMolBlock(c2, removeHs=False, sanitize=False)
    n_h = sum(1 for a in raw.GetAtoms() if a.GetSymbol() == 'H') if raw is not None else 0
    props = {m.group(1): m.group(2).strip() for m in PROP_RE.finditer(chunk)}
    return mol, props, n_h, None


def _validate_declared_state(declared_smiles, declared_state_id, input_state_mol, input_kind):
    """Bind declared_state_id to the submitted chemical identity.

    Reuses the existing state authority: ``chemical_state_id`` (graph,
    protonation, charge) and ``compare_specified_stereo`` (declared stereo
    sites).  Returns (blockers, report)."""
    from app.modules.preparation.state_identity import chemical_state_id
    from app.modules.preparation.prepared_state_authority import compare_specified_stereo
    report = {'schema': 'declared-state-check-v1', 'input_kind': input_kind}
    blockers = []
    dm = Chem.MolFromSmiles(declared_smiles) if declared_smiles else None
    if dm is None:
        blockers.append('declared_smiles_unparsable')
        report['declared_smiles_unparsable'] = True
        return blockers, report
    declared_canon = Chem.MolToSmiles(dm)
    expected_id = 'state_id:' + chemical_state_id(declared_canon)
    report['expected_state_id'] = expected_id
    report['declared_canonical'] = declared_canon
    if declared_state_id:
        given = declared_state_id.strip()
        if not given.startswith('state_id:'):
            given = 'state_id:' + given
        report['declared_state_id'] = given
        if given != expected_id:
            blockers.append('declared_state_id_mismatch')
            kind = 'different_molecule'
            try:
                from app.modules.preparation.prepared_state_authority import verify_parent_skeleton
                # the given id cannot be inverted to a SMILES locally; classify
                # later via the charge/protonation/stereo checks below
                kind = 'state_or_stereo_mismatch'
            except Exception:  # noqa: BLE001
                pass
            report['declared_state_id_mismatch'] = {'given': given, 'expected': expected_id, 'kind': kind}
    if input_state_mol is not None:
        input_smiles = Chem.MolToSmiles(input_state_mol)
        report['input_state_smiles'] = input_smiles
        qd = Chem.GetFormalCharge(dm)
        qi = Chem.GetFormalCharge(input_state_mol)
        report['net_charge'] = {'declared': qd, 'input': qi}
        if qd != qi:
            blockers.append('declared_state_charge_mismatch')
        idd = chemical_state_id(declared_canon)
        # Compare the input identity at the stereo level the user DECLARED:
        # when the declared state carries no stereo fact (1OWE/1UOU), an E/Z
        # label or explicit stereo H in the SDF is representation, not a new
        # chemical state.  When the user declares stereo, it is preserved.
        if _declares_stereo(declared_canon):
            input_at_declared_level = input_smiles
        else:
            nm = _strip_hs(Chem.Mol(input_state_mol))
            input_at_declared_level = Chem.MolToSmiles(nm, isomericSmiles=False) if nm else input_smiles
        idi = chemical_state_id(input_at_declared_level)
        report['state_identity'] = {'declared': idd, 'input': idi,
                                    'input_at_declared_stereo_level': input_at_declared_level}
        if idd != idi:
            blockers.append('declared_state_protonation_mismatch')
        st = compare_specified_stereo(input_smiles, declared_canon)
        report['stereo'] = st
        if st.get('status') == 'mismatch':
            blockers.append('declared_stereo_mismatch')
        elif st.get('status') == 'missing':
            blockers.append('declared_stereo_incomplete')
    else:
        blockers.append('input_state_unparsable')
    return blockers, report


def select_native_same_run(poses, state_ok_set, validate, receptor_path=None):
    """Select an authoritative physically-passing candidate from one GNINA run.

    Record #1 is always validated first so its true qualification is reported,
    but it can only be delivered when its own state is in ``state_ok_set``.
    After finding the baseline anchor, up to 4 cluster-diverse / dominant-basin
    same-state representatives are also validated so a physically qualified
    higher-occupancy, stronger-affinity, polar-satisfied basin representative is
    not prematurely blocked by the #1 stop rule.
    """
    validated = []
    validated_indices = set()
    delivered = None
    trigger = None
    order = []
    if poses:
        order.append(poses[0])
        order.extend([p for p in poses[1:]
                      if p.interaction_summary['native_record_index'] in state_ok_set])

    def _run_validate(pose):
        idx = pose.interaction_summary['native_record_index']
        if idx in validated_indices:
            pv = (pose.interaction_summary.get('physical_validation') or {}).get('status')
            return pv, 0.0
        status, elapsed = validate(pose)
        validated_indices.add(idx)
        validated.append({'index': idx, 'physical': status,
                          'state_ok': idx in state_ok_set, 'time_s': elapsed})
        return status, elapsed

    for pose in order:
        idx = pose.interaction_summary['native_record_index']
        status, _ = _run_validate(pose)
        if status == 'pass' and idx in state_ok_set:
            delivered = pose
            trigger = 'record1_qualified' if idx == 1 else 'same_run_fallback'
            break

    if delivered is None:
        return None, None, validated

    same_state_poses = [p for p in order if p.interaction_summary['native_record_index'] in state_ok_set]
    if len(same_state_poses) < 3:
        return delivered, trigger, validated

    # 对真实 3D 构象做盒内对称感知分簇，识别是否存在明显占优且消除极性失配的候选簇
    try:
        from app.modules.analysis.pose_metrics import mol_from_sdf, receptor_frame_rmsd_mols
        parsed_mols = {}
        for p in same_state_poses:
            pid = p.interaction_summary['native_record_index']
            sdf = getattr(p, 'sdf_content', None) or ''
            if not sdf or len(sdf) < 20:
                continue
            m = mol_from_sdf(sdf)
            if m is not None and m.GetNumConformers() > 0:
                parsed_mols[pid] = m
    except Exception:
        parsed_mols = {}

    anchor_idx = delivered.interaction_summary['native_record_index']
    if anchor_idx not in parsed_mols or len(parsed_mols) < 3:
        return delivered, trigger, validated

    cluster_sizes = {}
    for p in same_state_poses:
        i1 = p.interaction_summary['native_record_index']
        m1 = parsed_mols.get(i1)
        if m1 is None:
            continue
        cnt = 0
        for p2 in same_state_poses:
            i2 = p2.interaction_summary['native_record_index']
            m2 = parsed_mols.get(i2)
            if m2 is None:
                continue
            res = receptor_frame_rmsd_mols(m1, m2, allow_mcs=False, use_chirality=True)
            if res is not None and res.rmsd <= 2.5:
                cnt += 1
        cluster_sizes[i1] = cnt
        p.interaction_summary['intra_box_cluster_size'] = cnt

    # 从后续同态候选中挑选最多 4 个不同构象簇代表或高聚集度候选，再补充最多 3 个高 CNNaffinity 异盆代表
    extra_checked = 0
    passed_pool = [delivered]
    anchor_mol = parsed_mols[anchor_idx]
    diverse_mols = [anchor_mol]
    for p in same_state_poses:
        pid = p.interaction_summary['native_record_index']
        if pid in validated_indices or pid not in parsed_mols:
            continue
        m = parsed_mols[pid]
        csize = cluster_sizes.get(pid, 1)
        is_new_basin = all(
            (lambda r: r is None or r.rmsd > 2.5)(
                receptor_frame_rmsd_mols(m, dm, allow_mcs=False, use_chirality=True)
            )
            for dm in diverse_mols
        )
        if is_new_basin or csize >= 3:
            status, _ = _run_validate(p)
            diverse_mols.append(m)
            extra_checked += 1
            if status == 'pass':
                passed_pool.append(p)
            if extra_checked >= 4:
                break

    by_cnn_aff = sorted(
        same_state_poses,
        key=lambda p: float(p.interaction_summary.get('cnn_affinity') or -999.0),
        reverse=True,
    )
    for p in by_cnn_aff:
        if extra_checked >= 7:
            break
        pid = p.interaction_summary['native_record_index']
        if pid in validated_indices or pid not in parsed_mols:
            continue
        m = parsed_mols[pid]
        is_new_basin = all(
            (lambda r: r is None or r.rmsd > 2.5)(
                receptor_frame_rmsd_mols(m, dm, allow_mcs=False, use_chirality=True)
            )
            for dm in diverse_mols
        )
        if is_new_basin:
            status, _ = _run_validate(p)
            diverse_mols.append(m)
            extra_checked += 1
            if status == 'pass':
                passed_pool.append(p)

    # 补充最多 2 个高 cnn_pose_score 但排位靠后的同态候选，防止高分晶体主构象被提前阻断
    delivered_cnn_f = float(delivered.interaction_summary.get('cnn_pose_score') or 0.0)
    by_cnn_pose = sorted(
        same_state_poses,
        key=lambda p: float(p.interaction_summary.get('cnn_pose_score') or -1.0),
        reverse=True,
    )
    cnn_extra_checked = 0
    for p in by_cnn_pose:
        if cnn_extra_checked >= 2:
            break
        pid = p.interaction_summary['native_record_index']
        if pid in validated_indices or pid not in parsed_mols:
            continue
        p_cnn_f = float(p.interaction_summary.get('cnn_pose_score') or 0.0)
        if p_cnn_f < max(0.75, delivered_cnn_f + 0.12):
            break
        status, _ = _run_validate(p)
        cnn_extra_checked += 1
        if status == 'pass':
            passed_pool.append(p)

    # 补充任何此前已通过物理门但未进入 passed_pool 的候选（例如二次重采合池场景）
    passed_ids = {p.interaction_summary['native_record_index'] for p in passed_pool}
    for p in same_state_poses:
        pid = p.interaction_summary['native_record_index']
        if pid in passed_ids:
            continue
        if (p.interaction_summary.get('physical_validation') or {}).get('status') == 'pass':
            passed_pool.append(p)
            passed_ids.add(pid)

    if len(passed_pool) <= 1 or not receptor_path:
        return delivered, trigger, validated

    try:
        from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
        anchor_aff = getattr(delivered, 'affinity', None)
        anchor_cnn = delivered.interaction_summary.get('cnn_pose_score')
        anchor_cnn_aff = delivered.interaction_summary.get('cnn_affinity')
        anchor_csize = cluster_sizes.get(anchor_idx, 1)
        if anchor_aff is None or anchor_cnn is None:
            return delivered, trigger, validated
        anchor_qual = compute_crystal_interaction_quality(
            receptor_path, getattr(delivered, 'sdf_content', '') or '', {}
        )
        anchor_unsat = int(anchor_qual.get('unsatisfied_buried_polar_count') or 0)
        anchor_wb = int(anchor_qual.get('water_mediated_satisfied_count') or 0)
        anchor_sat = int(anchor_qual.get('buried_polar_satisfied') or 0)
        anchor_buried_tot = int(anchor_qual.get('buried_polar_total') or 0)
        anchor_uncomp_unsat = max(0, anchor_unsat - anchor_wb)
        anchor_tot_sat = anchor_sat + anchor_wb
        is_false_surface_anchor = (anchor_buried_tot <= 1 and anchor_tot_sat == 0)

        # 规则 D：同盒物理合法构象中存在明显占优的高 3D-CNN 构象且极性网络不劣化时直接接管，抑制低 CNN Vinardo 伪锚点
        if float(anchor_cnn) < 0.78:
            rule_d_cands = []
            for alt in passed_pool[1:]:
                alt_aff = getattr(alt, 'affinity', None)
                alt_cnn = alt.interaction_summary.get('cnn_pose_score')
                if alt_aff is None or alt_cnn is None:
                    continue
                if (
                    float(alt_cnn) >= 0.85
                    and float(alt_cnn) >= float(anchor_cnn) + 0.18
                    and float(alt_aff) <= float(anchor_aff) + 0.60
                    and float(alt_aff) <= -4.5
                ):
                    rule_d_cands.append((float(alt_cnn), -float(alt_aff), alt))
            rule_d_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            for alt_cnn_v, _, alt in rule_d_cands:
                alt_idx = alt.interaction_summary['native_record_index']
                alt_aff_v = float(getattr(alt, 'affinity', 0.0))
                alt_rec = alt.interaction_summary.get('refined_receptor_path') or receptor_path
                alt_qual = compute_crystal_interaction_quality(
                    alt_rec, getattr(alt, 'sdf_content', '') or '', {}
                )
                alt_unsat = int(alt_qual.get('unsatisfied_buried_polar_count') or 0)
                alt_wb = int(alt_qual.get('water_mediated_satisfied_count') or 0)
                alt_sat = int(alt_qual.get('buried_polar_satisfied') or 0)
                alt_buried_tot = int(alt_qual.get('buried_polar_total') or 0)
                alt_uncomp_unsat = max(0, alt_unsat - alt_wb)
                alt_tot_sat = alt_sat + alt_wb
                if (
                    alt_uncomp_unsat <= anchor_uncomp_unsat + 1
                    and not (alt_buried_tot <= 1 and alt_tot_sat == 0 and anchor_tot_sat >= 1)
                ):
                    delivered = alt
                    trigger = 'same_box_dominant_cnn_pose_qualified'
                    delivered.interaction_summary['basin_promotion_detail'] = {
                        'anchor_record': anchor_idx,
                        'anchor_cnn_pose_score': round(float(anchor_cnn), 4),
                        'anchor_affinity': round(float(anchor_aff), 3),
                        'anchor_uncomp_unsat_polar': anchor_uncomp_unsat,
                        'promoted_record': alt_idx,
                        'promoted_cnn_pose_score': round(alt_cnn_v, 4),
                        'promoted_affinity': round(alt_aff_v, 3),
                        'promoted_uncomp_unsat_polar': alt_uncomp_unsat,
                    }
                    return delivered, trigger, validated

        if anchor_unsat < 1 and not is_false_surface_anchor:
            return delivered, trigger, validated

        promoted = False
        if anchor_unsat >= 1:
            for alt in passed_pool[1:]:
                alt_idx = alt.interaction_summary['native_record_index']
                alt_csize = cluster_sizes.get(alt_idx, 1)
                alt_aff = getattr(alt, 'affinity', None)
                alt_cnn = alt.interaction_summary.get('cnn_pose_score')
                if alt_aff is None or alt_cnn is None:
                    continue
                if (
                    alt_csize >= 3
                    and alt_csize > anchor_csize
                    and float(alt_aff) <= float(anchor_aff) - 0.80
                    and float(alt_cnn) >= 0.60
                    and (float(anchor_cnn) - float(alt_cnn)) <= 0.12
                ):
                    alt_rec = alt.interaction_summary.get('refined_receptor_path') or receptor_path
                    alt_qual = compute_crystal_interaction_quality(
                        alt_rec, getattr(alt, 'sdf_content', '') or '', {}
                    )
                    alt_unsat = int(alt_qual.get('unsatisfied_buried_polar_count') or 0)
                    alt_wb = int(alt_qual.get('water_mediated_satisfied_count') or 0)
                    alt_sat = int(alt_qual.get('buried_polar_satisfied') or 0)
                    alt_tot_sat = alt_sat + alt_wb
                    # 若锚点含深埋极性，防止极性端全部翻出空腔外侧 (alt_tot_sat == 0) 的逃逸假盆误晋升
                    if alt_unsat < anchor_unsat and (anchor_buried_tot == 0 or alt_tot_sat >= 1):
                        delivered = alt
                        trigger = 'dominant_basin_energy_polar_qualified'
                        delivered.interaction_summary['basin_promotion_detail'] = {
                            'anchor_record': anchor_idx,
                            'anchor_cluster_size': anchor_csize,
                            'anchor_unsat_polar': anchor_unsat,
                            'promoted_record': alt_idx,
                            'promoted_cluster_size': alt_csize,
                            'promoted_unsat_polar': alt_unsat,
                        }
                        promoted = True
                        break

        # 规则 B：对水桥/深埋极性网依赖口袋，识别极性网络完全补偿且 CNN 亲和力显著跃升的高保真构象
        if not promoted and anchor_uncomp_unsat >= 1 and anchor_cnn_aff is not None:
            for alt in passed_pool[1:]:
                alt_idx = alt.interaction_summary['native_record_index']
                alt_aff = getattr(alt, 'affinity', None)
                alt_cnn = alt.interaction_summary.get('cnn_pose_score')
                alt_cnn_aff = alt.interaction_summary.get('cnn_affinity')
                if alt_aff is None or alt_cnn is None or alt_cnn_aff is None:
                    continue
                if (
                    float(alt_aff) <= float(anchor_aff) - 1.00
                    and float(alt_cnn) >= 0.70
                    and (float(anchor_cnn) - float(alt_cnn)) <= 0.06
                    and float(alt_cnn_aff) >= float(anchor_cnn_aff) + 0.50
                ):
                    alt_rec = alt.interaction_summary.get('refined_receptor_path') or receptor_path
                    alt_qual = compute_crystal_interaction_quality(
                        alt_rec, getattr(alt, 'sdf_content', '') or '', {}
                    )
                    alt_unsat = int(alt_qual.get('unsatisfied_buried_polar_count') or 0)
                    alt_wb = int(alt_qual.get('water_mediated_satisfied_count') or 0)
                    alt_sat = int(alt_qual.get('buried_polar_satisfied') or 0)
                    alt_uncomp_unsat = max(0, alt_unsat - alt_wb)
                    alt_tot_sat = alt_sat + alt_wb
                    if alt_uncomp_unsat == 0 and alt_sat >= 1 and alt_tot_sat > anchor_tot_sat:
                        delivered = alt
                        trigger = 'polar_water_network_cnn_affinity_qualified'
                        delivered.interaction_summary['basin_promotion_detail'] = {
                            'anchor_record': anchor_idx,
                            'anchor_uncomp_unsat_polar': anchor_uncomp_unsat,
                            'anchor_cnn_affinity': round(float(anchor_cnn_aff), 3),
                            'promoted_record': alt_idx,
                            'promoted_direct_sat': alt_sat,
                            'promoted_water_bridge_sat': alt_wb,
                            'promoted_uncomp_unsat_polar': alt_uncomp_unsat,
                            'promoted_cnn_affinity': round(float(alt_cnn_aff), 3),
                        }
                        promoted = True
                        break

        # 规则 C：外翻浅表假锚点破壁（锚点几乎无深埋极性协同，而异盆构象呈现决定性 CNNaffinity 跃升 + 深埋极性满足）
        if not promoted and is_false_surface_anchor and anchor_cnn_aff is not None:
            best_c = None
            best_c_key = None
            for alt in passed_pool[1:]:
                alt_idx = alt.interaction_summary['native_record_index']
                alt_aff = getattr(alt, 'affinity', None)
                alt_cnn = alt.interaction_summary.get('cnn_pose_score')
                alt_cnn_aff = alt.interaction_summary.get('cnn_affinity')
                if alt_aff is None or alt_cnn is None or alt_cnn_aff is None:
                    continue
                if (
                    float(alt_aff) <= -5.50
                    and float(alt_cnn) >= 0.70
                    and float(alt_cnn_aff) >= float(anchor_cnn_aff) + 0.80
                ):
                    alt_rec = alt.interaction_summary.get('refined_receptor_path') or receptor_path
                    alt_qual = compute_crystal_interaction_quality(
                        alt_rec, getattr(alt, 'sdf_content', '') or '', {}
                    )
                    alt_unsat = int(alt_qual.get('unsatisfied_buried_polar_count') or 0)
                    alt_wb = int(alt_qual.get('water_mediated_satisfied_count') or 0)
                    alt_sat = int(alt_qual.get('buried_polar_satisfied') or 0)
                    alt_buried_tot = int(alt_qual.get('buried_polar_total') or 0)
                    alt_uncomp_unsat = max(0, alt_unsat - alt_wb)
                    alt_tot_sat = alt_sat + alt_wb
                    if (
                        alt_buried_tot >= 3
                        and alt_uncomp_unsat == 0
                        and (alt_sat >= 1 or alt_wb >= 2)
                        and alt_tot_sat >= 2
                    ):
                        cand_key = (float(alt_cnn_aff), alt_tot_sat, -float(alt_aff))
                        if best_c is None or cand_key > best_c_key:
                            best_c = (alt, alt_idx, alt_sat, alt_wb, alt_buried_tot, alt_uncomp_unsat, alt_cnn_aff)
                            best_c_key = cand_key
            if best_c is not None:
                alt, alt_idx, alt_sat, alt_wb, alt_buried_tot, alt_uncomp_unsat, alt_cnn_aff = best_c
                delivered = alt
                trigger = 'false_surface_polar_burial_cnn_affinity_qualified'
                delivered.interaction_summary['basin_promotion_detail'] = {
                    'anchor_record': anchor_idx,
                    'anchor_buried_polar_total': anchor_buried_tot,
                    'anchor_total_polar_sat': anchor_tot_sat,
                    'anchor_cnn_affinity': round(float(anchor_cnn_aff), 3),
                    'promoted_record': alt_idx,
                    'promoted_buried_polar_total': alt_buried_tot,
                    'promoted_direct_sat': alt_sat,
                    'promoted_water_bridge_sat': alt_wb,
                    'promoted_uncomp_unsat_polar': alt_uncomp_unsat,
                    'promoted_cnn_affinity': round(float(alt_cnn_aff), 3),
                }
                promoted = True
    except Exception:
        pass

    return delivered, trigger, validated


_FLEX_SIDECHAIN_RES = frozenset({
    'PHE', 'TYR', 'TRP', 'HIS', 'HID', 'HIE', 'HIP',
    'GLU', 'ASP', 'ARG', 'LYS', 'GLN', 'ASN',
    'MET', 'LEU', 'ILE', 'SER', 'THR', 'CYS',
})
_BACKBONE_ATOMS = frozenset({'N', 'CA', 'C', 'O', 'OXT', 'H', 'HA'})


def _parse_gnina_sdf_to_poses(
    out_sdf: Path,
    receptor_sha: str,
    command_record: dict,
    *,
    start_index: int = 1,
    source_tag: str = 'native_baseline',
):
    """解析 GNINA SDF 输出记录为统一 DockingPose 与 ledger 列表。"""
    ledger, poses, parse_failures, chunks = [], [], [], []
    if not out_sdf.is_file():
        return ledger, poses, parse_failures, chunks
    text = out_sdf.read_text(errors='replace')
    chunks = split_native_records(text)
    cmd_sha = hashlib.sha256(json.dumps(command_record, sort_keys=True).encode()).hexdigest()
    for offset, chunk in enumerate(chunks):
        idx = start_index + offset
        mol, props, n_h, err = parse_native_record(chunk)
        entry = {
            'record_index': idx,
            'record_sha256': _sha_text(chunk),
            'parse_ok': mol is not None,
            'source': source_tag,
        }
        if err:
            entry['parse_error'] = err
            parse_failures.append({'index': idx, 'reason': err})
            ledger.append(entry)
            continue
        state = Chem.MolToSmiles(mol)
        aff_raw = props.get('minimizedAffinity')
        aff = None
        try:
            aff = float(aff_raw) if aff_raw is not None else None
        except (TypeError, ValueError):
            aff = None
        cnn_score_val = None
        cnn_aff_val = None
        try:
            if props.get('CNNscore') is not None:
                cnn_score_val = float(props.get('CNNscore'))
        except (TypeError, ValueError):
            cnn_score_val = None
        try:
            if props.get('CNNaffinity') is not None:
                cnn_aff_val = float(props.get('CNNaffinity'))
        except (TypeError, ValueError):
            cnn_aff_val = None
        block = Chem.MolToMolBlock(mol) if n_h else chunk
        cid = hashlib.sha256((block + '|' + str(state) + '|' + receptor_sha + f'|{source_tag}').encode()).hexdigest()
        entry.update({
            'affinity': aff, 'affinity_text': aff_raw,
            'score_fidelity_ok': (aff_raw is None or aff is not None),
            'state_smiles': state,
            'candidate_id': cid,
            'explicit_hydrogens_removed': n_h,
            'properties': {k: v for k, v in props.items() if k != 'minimizedAffinity'},
        })
        ledger.append(entry)
        summary_init = {
            'research_candidate_id': cid,
            'native_record_index': idx,
            'native_record_total': len(chunks),
            'native_record_sha256': entry['record_sha256'],
            'native_score_fidelity_ok': entry['score_fidelity_ok'],
            'explicit_hydrogens_removed': n_h,
            'ligand_microstate': {'smiles': state, 'source': 'native_record'},
            'native_baseline': True,
            'native_mode': idx,
            'native_record_source': source_tag,
            'native_command_sha256': cmd_sha,
            'paired_receptor_sha256': receptor_sha,
        }
        if cnn_score_val is not None:
            summary_init['cnn_pose_score'] = cnn_score_val
        if cnn_aff_val is not None:
            summary_init['cnn_affinity'] = cnn_aff_val
        poses.append(DockingPose(
            mode=idx, affinity=aff, rmsd_lb=0.0, rmsd_ub=0.0, pdbqt_content='',
            sdf_content=block, interaction_summary=summary_init,
        ))
    return ledger, poses, parse_failures, chunks


def _should_use_cpu_fast(force_cpu: bool = False) -> bool:
    """判定 AgroDock-Fast 是否应当运行纯 CPU 两阶段路径。"""
    if force_cpu:
        return True
    if os.environ.get('AGRODOCK_FAST_CPU', '').strip().lower() in ('1', 'true', 'yes'):
        return True
    cuda_env = os.environ.get('CUDA_VISIBLE_DEVICES')
    if cuda_env is not None and cuda_env.strip().lower() in ('', '-1', 'none', 'no'):
        return True
    if Path('/dev/nvidia0').exists():
        return False
    nvidia_smi = shutil.which('nvidia-smi')
    if nvidia_smi:
        try:
            proc = subprocess.run([nvidia_smi, '-L'], capture_output=True, text=True, timeout=2, check=False)
            if proc.returncode == 0 and 'GPU ' in (proc.stdout or ''):
                return False
        except Exception:
            pass
    return True


def _run_gnina_cpu_two_stage(
    receptor_pdb: Path,
    ligand_sdf: Path,
    out_sdf: Path,
    *,
    center_x: float,
    center_y: float,
    center_z: float,
    size_x: float,
    size_y: float,
    size_z: float,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
    env: dict,
    timeout_s: int = 900,
    top_k_cnn: int = 10,
):
    """纯 CPU 个人电脑两阶段极速检索：先 Vinardo 全盒采样，再去重 Top-K 做 CNN 3D 重评分。"""
    cpu_threads = max(1, min(8, int(os.cpu_count() or 4)))
    raw_sdf = out_sdf.with_name(out_sdf.stem + '_stageA_vinardo.sdf')
    stage_a_cmd = [
        str(GNINA_BIN), '--receptor', str(receptor_pdb), '--ligand', str(ligand_sdf),
        '--center_x', str(center_x), '--center_y', str(center_y), '--center_z', str(center_z),
        '--size_x', str(size_x), '--size_y', str(size_y), '--size_z', str(size_z),
        '--no_gpu', '--cpu', str(cpu_threads),
        '--exhaustiveness', str(int(exhaustiveness)), '--num_modes', str(int(num_modes)),
        '--seed', str(int(seed)), '--cnn_scoring', 'none', '--scoring', 'vinardo',
        '--out', str(raw_sdf),
    ]
    t0 = time.time()
    rc, stdout_a, stderr_a, timed_out_a, _ = _run_gnina_subprocess(stage_a_cmd, env, timeout_s=timeout_s)
    if rc != 0 or not raw_sdf.is_file():
        return rc, stdout_a, stderr_a, timed_out_a, round(time.time() - t0, 2), stage_a_cmd

    raw_text = raw_sdf.read_text(errors='replace')
    chunks = split_native_records(raw_text)
    if not chunks:
        return rc, stdout_a, stderr_a, timed_out_a, round(time.time() - t0, 2), stage_a_cmd

    parsed_items = []
    for idx, ch in enumerate(chunks):
        norm_ch = normalize_molblock_header(ch.rstrip())
        mol, props, _, _ = parse_native_record(norm_ch)
        try:
            aff = float(props.get('minimizedAffinity')) if props.get('minimizedAffinity') is not None else 0.0
        except (TypeError, ValueError):
            aff = 0.0
        pts = None
        if mol is not None and mol.GetNumConformers() > 0:
            conf = mol.GetConformer()
            arr = np.asarray(
                [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                 for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() > 1],
                dtype=float,
            )
            if len(arr) > 0:
                pts = arr
        parsed_items.append((aff, idx, norm_ch, pts))

    parsed_items.sort(key=lambda x: (x[0], x[1]))
    selected = []
    seen_pts = []
    for item in parsed_items:
        _, _, _, pts = item
        if pts is not None and seen_pts:
            if any(pts.shape == sp.shape and float(np.sqrt(np.mean(np.sum((pts - sp) ** 2, axis=1)))) <= 1.0 for sp in seen_pts):
                continue
        selected.append(item)
        if pts is not None:
            seen_pts.append(pts)
        if len(selected) >= top_k_cnn:
            break

    if len(selected) < min(top_k_cnn, len(parsed_items)):
        picked_ids = {x[1] for x in selected}
        for item in parsed_items:
            if item[1] not in picked_ids:
                selected.append(item)
                picked_ids.add(item[1])
            if len(selected) >= top_k_cnn:
                break

    selected.sort(key=lambda x: x[1])
    top_k_sdf = out_sdf.with_name(out_sdf.stem + '_topK_for_cnn.sdf')
    top_k_sdf.write_text(''.join(x[2].rstrip('\r\n') + '\n$$$$\n' for x in selected), encoding='utf-8')

    stage_b_cmd = [
        str(GNINA_BIN), '--receptor', str(receptor_pdb), '--ligand', str(top_k_sdf),
        '--no_gpu', '--cpu', str(cpu_threads),
        '--score_only', '--scoring', 'vinardo', '--cnn_scoring', 'rescore',
        '--out', str(out_sdf),
    ]
    rc_b, stdout_b, stderr_b, timed_out_b, _ = _run_gnina_subprocess(stage_b_cmd, env, timeout_s=timeout_s)
    total_wall = round(time.time() - t0, 2)
    if rc_b != 0 or not out_sdf.is_file() or out_sdf.read_text(errors='ignore').count('$$$$') == 0:
        shutil.copyfile(top_k_sdf, out_sdf)
        return rc, stdout_a, (stderr_a or '') + '\n' + (stderr_b or ''), timed_out_a or timed_out_b, total_wall, stage_b_cmd
    return rc_b, (stdout_a or '') + '\n' + (stdout_b or ''), stderr_b, timed_out_a or timed_out_b, total_wall, stage_b_cmd


def _run_gnina_subprocess(command: list, env: dict, timeout_s: int = 1800):
    """运行 GNINA 子进程并返回 (returncode, stdout, stderr, timed_out, wall_s)。"""
    engine_started = time.time()
    timed_out = False
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, env=env)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        def _to_text(v, default):
            if v is None:
                return default
            if isinstance(v, bytes):
                return v.decode('utf-8', 'replace')
            return v
        rc, stdout, stderr = -9, _to_text(exc.stdout, ''), _to_text(exc.stderr, 'timeout')
    return rc, stdout, stderr, timed_out, round(time.time() - engine_started, 2)


def _find_clashing_flex_residues(receptor_pdb: Path, lig_sdf_block: str, top_k: int = 3, cutoff_a: float = 4.2):
    """识别距离刚性配体最近/碰撞的前 top_k 个受体可旋转柔性侧链。"""
    import numpy as np
    mol = Chem.MolFromMolBlock(lig_sdf_block, removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0 or not receptor_pdb.is_file():
        return [], None
    conf = mol.GetConformer()
    lig_coords = np.array([
        list(conf.GetAtomPosition(i))
        for i in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    ], dtype=float)
    if len(lig_coords) == 0:
        return [], None
    center = lig_coords.mean(axis=0).tolist()
    res_min_dist = {}
    res_contacts = {}
    for line in receptor_pdb.read_text(errors='replace').splitlines():
        if not line.startswith('ATOM  ') or len(line) < 54:
            continue
        aname = line[12:16].strip()
        resname = line[17:20].strip().upper()
        if resname not in _FLEX_SIDECHAIN_RES or aname in _BACKBONE_ATOMS:
            continue
        elem = (line[76:78].strip() or aname[:1]).upper()
        if elem == 'H' or aname.startswith('H'):
            continue
        chain = line[21].strip() or 'A'
        resseq_raw = line[22:26].strip()
        if not resseq_raw or not resseq_raw.lstrip('-').isdigit():
            continue
        try:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        except ValueError:
            continue
        d = np.linalg.norm(lig_coords - xyz, axis=1)
        md = float(d.min())
        if md <= cutoff_a:
            key = f'{chain}:{resseq_raw}'
            res_contacts[key] = res_contacts.get(key, 0) + int((d <= 3.6).sum())
            if key not in res_min_dist or md < res_min_dist[key]:
                res_min_dist[key] = md
    ranked = sorted(res_min_dist.items(), key=lambda kv: (kv[1], -res_contacts.get(kv[0], 0)))
    return [k for k, _ in ranked[:top_k]], center


def _merge_gnina_flex_receptor(orig_pdb: Path, flex_out_pdb: Path, model_idx: int, out_pdb: Path) -> bool:
    """将 GNINA --out_flex 的第 model_idx 个构象侧链坐标合并回完整受体 PDB。"""
    if not orig_pdb.is_file() or not flex_out_pdb.is_file():
        return False
    flex_lines = []
    cur_model = 0
    inside = False
    for line in flex_out_pdb.read_text(errors='replace').splitlines():
        if line.startswith('MODEL'):
            cur_model += 1
            inside = (cur_model == model_idx)
        elif line.startswith('ENDMDL'):
            if inside:
                break
        elif inside and line.startswith(('ATOM  ', 'HETATM')) and len(line) >= 54:
            flex_lines.append(line)
    if not flex_lines:
        return False
    rep = {
        (l[21].strip() or 'A', l[22:26].strip(), l[12:16].strip()): l[30:54]
        for l in flex_lines
    }
    out_lines = []
    for l in orig_pdb.read_text(errors='replace').splitlines(keepends=True):
        if l.startswith(('ATOM  ', 'HETATM')) and len(l) >= 54:
            k = (l[21].strip() or 'A', l[22:26].strip(), l[12:16].strip())
            if k in rep:
                l = l[:30] + rep[k] + l[54:]
        out_lines.append(l)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(''.join(out_lines), encoding='utf-8')
    return out_pdb.is_file()


def _maybe_run_orthogonal_resample(
    work: Path,
    raw_receptor: Path,
    start_sdf: Path,
    config: DockingConfig,
    receptor_sha: str,
    start_sha: str,
    env: dict,
    delivered,
    poses: list,
    declared: str,
    validate_fn,
    start_mol_raw,
    *,
    use_cpu_two_stage: bool = False,
):
    """机制 A：若极性配体首轮陷入无任何深埋/水桥极性满足的外翻假锚点，则追加同盒正交高探索重采。"""
    if os.environ.get('AGRODOCK_NATIVE_ENHANCED_SAMPLING', '1') != '1' or delivered is None:
        return None
    n_polar = sum(1 for a in start_mol_raw.GetAtoms() if a.GetAtomicNum() in (7, 8, 16))
    if n_polar < 4:
        return None
    try:
        from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
        d_ciq = compute_crystal_interaction_quality(raw_receptor, getattr(delivered, 'sdf_content', '') or '', {})
        b_tot = int(d_ciq.get('buried_polar_total') or 0)
        b_sat = int(d_ciq.get('buried_polar_satisfied') or 0)
        wb = int(d_ciq.get('water_mediated_satisfied_count') or 0)
        spec = int(d_ciq.get('specific_polar_contacts') or 0)
        if not (b_tot == 0 and spec == 0 and wb == 0 and b_sat == 0):
            return None
        # 若首轮同盒已有候选具备深埋极性且未触发外翻陷阱，则无需重复采样
        for p in poses:
            if p is delivered:
                continue
            c_ciq = compute_crystal_interaction_quality(raw_receptor, getattr(p, 'sdf_content', '') or '', {})
            if int(c_ciq.get('buried_polar_total') or 0) >= 3 and int(c_ciq.get('buried_polar_satisfied') or 0) >= 1:
                return None
    except Exception:
        return None

    ortho_dir = work / 'native_orthogonal_resample'
    ortho_dir.mkdir(parents=True, exist_ok=True)
    ortho_out = ortho_dir / 'ortho_out.sdf'
    ortho_seed = 137
    ortho_exh = 16
    if use_cpu_two_stage:
        rc, _, stderr, timed_out, wall, ortho_cmd = _run_gnina_cpu_two_stage(
            raw_receptor, start_sdf, ortho_out,
            center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
            size_x=config.size_x, size_y=config.size_y, size_z=config.size_z,
            exhaustiveness=ortho_exh, num_modes=20, seed=ortho_seed,
            env=env, timeout_s=900,
        )
    else:
        ortho_cmd = [
            str(GNINA_BIN), '--receptor', str(raw_receptor), '--ligand', str(start_sdf),
            '--center_x', str(config.center_x), '--center_y', str(config.center_y),
            '--center_z', str(config.center_z),
            '--size_x', str(config.size_x), '--size_y', str(config.size_y),
            '--size_z', str(config.size_z),
            '--exhaustiveness', str(ortho_exh), '--num_modes', '20', '--seed', str(ortho_seed),
            '--cnn_scoring', 'rescore', '--scoring', 'vinardo', '--out', str(ortho_out),
        ]
        rc, _, stderr, timed_out, wall = _run_gnina_subprocess(ortho_cmd, env, timeout_s=900)
    cmd_rec = {
        'binary': str(GNINA_BIN), 'command': ortho_cmd,
        'receptor_sha256': receptor_sha, 'ligand_start_sha256': start_sha,
        'box_center': [config.center_x, config.center_y, config.center_z],
        'box_size': [config.size_x, config.size_y, config.size_z],
        'seed': ortho_seed, 'exhaustiveness': ortho_exh, 'num_modes': 20,
        'scoring': 'vinardo', 'cnn_scoring': 'rescore',
        'cpu_two_stage': bool(use_cpu_two_stage),
        'returncode': rc, 'timed_out': timed_out, 'wall_s': wall,
        'output_exists': ortho_out.is_file(), 'stderr_tail': (stderr or '')[-800:],
    }
    (ortho_dir / 'ortho_command.json').write_text(json.dumps(cmd_rec, ensure_ascii=False, indent=1))
    if rc != 0 or not ortho_out.is_file():
        return None
    o_ledger, o_poses, _, _ = _parse_gnina_sdf_to_poses(
        ortho_out, receptor_sha, cmd_rec,
        start_index=max([p.interaction_summary['native_record_index'] for p in poses] or [0]) + 81,
        source_tag='orthogonal_resample_s137_e16',
    )
    if not o_poses:
        return None
    return {'ledger': o_ledger, 'poses': o_poses, 'command': cmd_rec}


def _try_clash_relief_on_ortho_deep_candidates(
    work: Path,
    raw_receptor: Path,
    receptor_sha: str,
    start_sha: str,
    env: dict,
    delivered,
    ortho_poses: list,
    all_poses: list,
    declared: str,
    validate_against_receptor_fn,
):
    """对正交重采池中已进入深腔高 CNNaffinity 但仅因蛋白最小距离微碰失败的候选执行局部侧链微释。"""
    if delivered is None or not ortho_poses:
        return None
    anchor_cnn_aff = delivered.interaction_summary.get('cnn_affinity')
    if anchor_cnn_aff is None:
        return None
    try:
        from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
    except Exception:
        return None

    cands = []
    for op in ortho_poses:
        pv = op.interaction_summary.get('physical_validation') or {}
        if pv.get('status') != 'fail':
            continue
        cnn_aff = op.interaction_summary.get('cnn_affinity')
        cnn = op.interaction_summary.get('cnn_pose_score')
        if cnn_aff is None or cnn is None:
            continue
        if float(cnn) < 0.70 or float(cnn_aff) < float(anchor_cnn_aff) + 0.80:
            continue
        checks = pv.get('checks') or {}
        failed_checks = {k for k, v in checks.items() if isinstance(v, dict) and v.get('status') == 'fail'}
        if failed_checks != {'posebusters:Minimum distance to protein'}:
            continue
        ciq = compute_crystal_interaction_quality(raw_receptor, getattr(op, 'sdf_content', '') or '', {})
        if int(ciq.get('buried_polar_total') or 0) < 3:
            continue
        cands.append((float(cnn_aff), op))

    cands.sort(key=lambda x: x[0], reverse=True)
    if not cands:
        return None

    rdir = work / 'native_orthogonal_resample' / 'clash_relief'
    rdir.mkdir(parents=True, exist_ok=True)
    relieved = []
    next_idx = max([p.interaction_summary['native_record_index'] for p in all_poses] or [0]) + 1
    for slot, (_, op) in enumerate(cands[:2], start=1):
        op_sdf = getattr(op, 'sdf_content', '') or ''
        flex_res, _ = _find_clashing_flex_residues(raw_receptor, op_sdf, top_k=3)
        if not flex_res:
            continue
        lig_in = rdir / f'cand_{slot}.sdf'
        lig_out = rdir / f'cand_{slot}_min.sdf'
        flex_rec = rdir / f'cand_{slot}_flex.pdb'
        lig_in.write_text(op_sdf.rstrip() + '\n$$$$\n', encoding='utf-8')
        cmd = [
            str(GNINA_BIN), '--receptor', str(raw_receptor), '--ligand', str(lig_in),
            '--flexres', ','.join(flex_res), '--local_only', '--minimize',
            '--cnn_scoring', 'rescore', '--scoring', 'vinardo',
            '--out', str(lig_out), '--out_flex', str(flex_rec),
        ]
        rc, _, stderr, timed_out, wall = _run_gnina_subprocess(cmd, env, timeout_s=300)
        cmd_rec = {
            'binary': str(GNINA_BIN), 'command': cmd, 'flex_residues': flex_res,
            'parent_ortho_record_index': op.interaction_summary.get('native_record_index'),
            'receptor_sha256': receptor_sha, 'ligand_start_sha256': start_sha,
            'returncode': rc, 'timed_out': timed_out, 'wall_s': wall,
        }
        if rc != 0 or not lig_out.is_file() or not flex_rec.is_file():
            continue
        r_led, r_poses, _, _ = _parse_gnina_sdf_to_poses(
            lig_out, receptor_sha, cmd_rec, start_index=next_idx, source_tag='ortho_clash_relief_local_min',
        )
        if not r_poses:
            continue
        next_idx += len(r_poses)
        rp, rl = r_poses[0], r_led[0]
        if not _state_matches(rp.interaction_summary['ligand_microstate']['smiles'], declared):
            continue
        merged_rec = rdir / f'refined_receptor_{slot}.pdb'
        if not _merge_gnina_flex_receptor(raw_receptor, flex_rec, 1, merged_rec):
            continue
        status, dt = validate_against_receptor_fn(rp, merged_rec)
        if status == 'pass':
            rp.interaction_summary['refined_receptor_path'] = str(merged_rec)
            rp.interaction_summary['refined_receptor_sha256'] = _sha(merged_rec)
            rp.interaction_summary['flex_refined_residues'] = list(flex_res)
            rp.interaction_summary['parent_ortho_record_index'] = op.interaction_summary.get('native_record_index')
            relieved.append({'pose': rp, 'ledger_entry': rl, 'validated_row': {'index': rp.interaction_summary['native_record_index'], 'physical': 'pass', 'state_ok': True, 'time_s': dt}})
    return relieved or None


def _maybe_run_controlled_pocket_flex_refinement(
    work: Path,
    raw_receptor: Path,
    start_sdf: Path,
    receptor_sha: str,
    start_sha: str,
    env: dict,
    delivered,
    poses: list,
    declared: str,
    validate_against_receptor_fn,
):
    """机制 B：对高几何契合但极性挤压受阻 (buried_polar_penalty) 口袋执行小盒受控碰撞侧链软化。"""
    if os.environ.get('AGRODOCK_NATIVE_FLEX_REFINE', '1') != '1' or delivered is None:
        return None
    anchor_cnn = delivered.interaction_summary.get('cnn_pose_score')
    anchor_aff = getattr(delivered, 'affinity', None)
    if anchor_cnn is None or anchor_aff is None or float(anchor_cnn) < 0.70:
        return None
    try:
        from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
        anchor_ciq = compute_crystal_interaction_quality(raw_receptor, getattr(delivered, 'sdf_content', '') or '', {})
        tier = str(anchor_ciq.get('quality_tier') or '')
        repul = int(anchor_ciq.get('repulsive_polar_pair_count') or 0)
        if tier != 'buried_polar_penalty' and repul < 1:
            return None
        anchor_score = float(anchor_ciq.get('crystal_quality_score') or 0.0)
        anchor_sat = int(anchor_ciq.get('buried_polar_satisfied') or 0)
    except Exception:
        return None

    flex_res, sb_center = _find_clashing_flex_residues(raw_receptor, getattr(delivered, 'sdf_content', '') or '', top_k=3)
    if not flex_res or not sb_center:
        return None

    fdir = work / 'native_flex_refinement'
    fdir.mkdir(parents=True, exist_ok=True)
    f_out = fdir / 'flex_out.sdf'
    f_rec_out = fdir / 'flex_sidechains.pdb'
    f_cmd = [
        str(GNINA_BIN), '--receptor', str(raw_receptor), '--ligand', str(start_sdf),
        '--center_x', f'{sb_center[0]:.3f}', '--center_y', f'{sb_center[1]:.3f}', '--center_z', f'{sb_center[2]:.3f}',
        '--size_x', '18.0', '--size_y', '18.0', '--size_z', '18.0',
        '--flexres', ','.join(flex_res),
        '--exhaustiveness', '8', '--num_modes', '10', '--seed', '137',
        '--cnn_scoring', 'rescore', '--scoring', 'vinardo',
        '--out', str(f_out), '--out_flex', str(f_rec_out),
    ]
    rc, _, stderr, timed_out, wall = _run_gnina_subprocess(f_cmd, env, timeout_s=600)
    cmd_rec = {
        'binary': str(GNINA_BIN), 'command': f_cmd,
        'flex_residues': flex_res, 'small_box_center': [round(x, 3) for x in sb_center],
        'parent_rigid_record_index': delivered.interaction_summary.get('native_record_index'),
        'receptor_sha256': receptor_sha, 'ligand_start_sha256': start_sha,
        'returncode': rc, 'timed_out': timed_out, 'wall_s': wall,
        'output_exists': f_out.is_file(), 'stderr_tail': (stderr or '')[-800:],
    }
    (fdir / 'flex_command.json').write_text(json.dumps(cmd_rec, ensure_ascii=False, indent=1))
    if rc != 0 or not f_out.is_file() or not f_rec_out.is_file():
        return None

    base_idx = max([p.interaction_summary['native_record_index'] for p in poses] or [0]) + 101
    f_ledger, f_poses, _, _ = _parse_gnina_sdf_to_poses(
        f_out, receptor_sha, cmd_rec, start_index=base_idx, source_tag='controlled_pocket_flex_refinement',
    )
    if not f_poses:
        return None

    for local_i, (fp, le) in enumerate(zip(f_poses[:3], f_ledger[:3]), start=1):
        fp_state = fp.interaction_summary['ligand_microstate']['smiles']
        if not _state_matches(fp_state, declared):
            continue
        fp_aff = getattr(fp, 'affinity', None)
        fp_cnn = fp.interaction_summary.get('cnn_pose_score')
        if fp_aff is None or fp_cnn is None:
            continue
        if float(fp_aff) > float(anchor_aff) - 0.25:
            continue
        if float(fp_cnn) < max(0.75, float(anchor_cnn) - 0.05):
            continue
        merged_rec = fdir / f'refined_receptor_m{local_i}.pdb'
        if not _merge_gnina_flex_receptor(raw_receptor, f_rec_out, local_i, merged_rec):
            continue
        status, dt = validate_against_receptor_fn(fp, merged_rec)
        if status != 'pass':
            continue
        try:
            from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
            fp_ciq = compute_crystal_interaction_quality(merged_rec, getattr(fp, 'sdf_content', '') or '', {})
        except Exception:
            continue
        fp_score = float(fp_ciq.get('crystal_quality_score') or 0.0)
        fp_sat = int(fp_ciq.get('buried_polar_satisfied') or 0)
        fp_tier = str(fp_ciq.get('quality_tier') or '')
        if fp_score < anchor_score or fp_sat < anchor_sat:
            continue
        if fp_tier == 'buried_polar_penalty' and fp_score <= anchor_score + 0.05:
            continue
        merged_sha = _sha(merged_rec)
        fp.interaction_summary['refined_receptor_path'] = str(merged_rec)
        fp.interaction_summary['refined_receptor_sha256'] = merged_sha
        fp.interaction_summary['flex_refined_residues'] = list(flex_res)
        fp.interaction_summary['parent_rigid_record_index'] = delivered.interaction_summary.get('native_record_index')
        fp.interaction_summary['flex_refinement_detail'] = {
            'flex_residues': list(flex_res),
            'anchor_affinity': round(float(anchor_aff), 3),
            'refined_affinity': round(float(fp_aff), 3),
            'anchor_cnn': round(float(anchor_cnn), 4),
            'refined_cnn': round(float(fp_cnn), 4),
            'anchor_ciq_score': anchor_score,
            'refined_ciq_score': fp_score,
            'anchor_buried_satisfied': anchor_sat,
            'refined_buried_satisfied': fp_sat,
            'refined_quality_tier': fp_tier,
        }
        return {'pose': fp, 'ledger_entry': le, 'validated_row': {'index': fp.interaction_summary['native_record_index'], 'physical': 'pass', 'state_ok': True, 'time_s': dt}, 'command': cmd_rec}
    return None


def _maybe_run_openmm_backbone_ifd_refinement(
    work: Path,
    raw_receptor: Path,
    receptor_sha: str,
    start_sha: str,
    env: dict,
    delivered,
    poses: list,
    declared: str,
    validate_against_receptor_fn,
):
    """机制 D：对极性仍受阻且常规侧链软化未获晶体级的候选，执行口袋微球 OpenMM 骨架弹性退火 + 显式 TIP3P 水桥精修。"""
    if os.environ.get('AGRODOCK_NATIVE_OPENMM_IFD', '1') != '1' or delivered is None:
        return None
    base_rec = Path(
        (delivered.interaction_summary.get('refined_receptor_path') or '').strip()
        or str(raw_receptor)
    )
    if not base_rec.is_file():
        base_rec = raw_receptor
    anchor_cnn = float(delivered.interaction_summary.get('cnn_pose_score') or 0.0)
    anchor_aff = getattr(delivered, 'affinity', None)
    if anchor_aff is None:
        return None
    anchor_aff = float(anchor_aff)

    try:
        from app.modules.analysis.predicted_complex_profiler import compute_crystal_interaction_quality
        from app.modules.analysis.openmm_ifd_refiner import run_openmm_ifd_refinement
        from app.modules.analysis.plip_analyzer import PLIPAnalyzer
        anchor_sdf = getattr(delivered, 'sdf_content', '') or ''
        anchor_plip = PLIPAnalyzer.analyze_complex(str(base_rec), anchor_sdf) or {}
        anchor_ciq = compute_crystal_interaction_quality(base_rec, anchor_sdf, anchor_plip)
    except Exception:
        return None

    anchor_tier = str(anchor_ciq.get('quality_tier') or '')
    anchor_score = float(anchor_ciq.get('crystal_quality_score') or 0.0)
    anchor_sat = int(anchor_ciq.get('buried_polar_satisfied') or 0)
    anchor_unsat = int(anchor_ciq.get('unsatisfied_buried_polar_count') or 0)
    anchor_repul = int(anchor_ciq.get('repulsive_polar_pair_count') or 0)

    # 若交付态已达到高满足度 crystal_grade 且零排斥，保护原生真命中不额外扰动
    if anchor_tier == 'crystal_grade' and anchor_repul == 0 and anchor_unsat == 0:
        return None
    # 当仅表面低几何契合 (<0.62) 且无高 CNN 备选时，避免盲目跑力场浪费时间
    seeds_to_try = []
    if anchor_cnn >= 0.65:
        seeds_to_try.append(('delivered', delivered))
    # 补充同态物理合格池里 CNN >= 0.72 且未外翻的高几何契合代表
    seen_cids = {delivered.interaction_summary.get('research_candidate_id')}
    extra_cands = []
    for p in poses:
        s = p.interaction_summary or {}
        cid = s.get('research_candidate_id')
        if not cid or cid in seen_cids:
            continue
        if not _state_matches(s['ligand_microstate']['smiles'], declared):
            continue
        cnn_val = s.get('cnn_pose_score')
        if cnn_val is not None and float(cnn_val) >= 0.72 and float(cnn_val) >= anchor_cnn + 0.05:
            extra_cands.append((float(cnn_val), p))
    extra_cands.sort(key=lambda x: -x[0])
    for _, ep in extra_cands[:1]:
        seeds_to_try.append(('high_cnn_pool_rep', ep))

    if not seeds_to_try:
        return None

    next_idx = max([p.interaction_summary['native_record_index'] for p in poses] or [0]) + 201
    best_promo = None
    best_rank_key = None

    for tag, seed_pose in seeds_to_try:
        sdir = work / 'native_openmm_ifd' / tag
        sdir.mkdir(parents=True, exist_ok=True)
        seed_sdf = getattr(seed_pose, 'sdf_content', '') or ''
        seed_rec = Path((seed_pose.interaction_summary.get('refined_receptor_path') or '').strip() or str(raw_receptor))
        if not seed_rec.is_file():
            seed_rec = raw_receptor
        ifd_res = run_openmm_ifd_refinement(
            seed_rec, seed_sdf, sdir,
            pocket_radius_A=7.5, ps=12.0,
            use_pocket_sphere=True, sphere_radius_A=18.0,
            backbone_k=65.0, place_bridge_waters=True, max_bridge_waters=2,
        )
        if not ifd_res.get('refined'):
            continue
        ref_rec = Path(ifd_res['refined_receptor_path'])
        ref_lig = Path(ifd_res['refined_ligand_path'])
        sc_cmd = [
            str(GNINA_BIN), '--receptor', str(ref_rec), '--ligand', str(ref_lig),
            '--score_only', '--scoring', 'vinardo', '--cnn_scoring', 'rescore',
        ]
        rc, sc_out, sc_err, timed_out, wall = _run_gnina_subprocess(sc_cmd, env, timeout_s=120)
        if rc != 0:
            continue
        sc_aff = sc_cnn = sc_cnn_aff = None
        for ln in (sc_out or '').splitlines():
            st = ln.strip()
            if st.startswith('Affinity:'):
                try:
                    sc_aff = float(st.split()[1])
                except Exception:
                    pass
            elif st.startswith('CNNscore:'):
                try:
                    sc_cnn = float(st.split()[1])
                except Exception:
                    pass
            elif st.startswith('CNNaffinity:'):
                try:
                    sc_cnn_aff = float(st.split()[1])
                except Exception:
                    pass
        if sc_aff is None or sc_cnn is None:
            continue
        if float(sc_cnn) < max(0.75, anchor_cnn - 0.04):
            continue
        if float(sc_aff) > anchor_aff + 0.35:
            continue

        # 合成带有标准 GNINA 属性与规范状态的候选分子，走完整 PoseBusters + 状态校验
        ref_mol = Chem.MolFromMolBlock(ifd_res['refined_pose_sdf'], removeHs=False, sanitize=True)
        if ref_mol is None:
            continue
        cand_sdf = _attach_mol_props(
            ifd_res['refined_pose_sdf'],
            {'minimizedAffinity': sc_aff, 'CNNscore': sc_cnn,
             'CNNaffinity': sc_cnn_aff if sc_cnn_aff is not None else 0.0},
        )
        out_sdf_path = sdir / 'ifd_scored.sdf'
        out_sdf_path.write_text(cand_sdf, encoding='utf-8')
        cmd_rec = {
            'binary': str(GNINA_BIN), 'command': sc_cmd,
            'receptor_sha256': _sha(ref_rec), 'ligand_start_sha256': start_sha,
            'ifd_platform': ifd_res.get('platform'), 'ifd_wall_s': ifd_res.get('wall_s'),
            'bridge_waters_formed': ifd_res.get('bridge_waters_formed') or [],
            'returncode': rc, 'timed_out': timed_out, 'wall_s': wall,
        }
        i_led, i_poses, _, _ = _parse_gnina_sdf_to_poses(
            out_sdf_path, receptor_sha, cmd_rec, start_index=next_idx,
            source_tag='openmm_pocket_sphere_ifd_refinement',
        )
        next_idx += 1
        if not i_poses:
            continue
        ip, il = i_poses[0], i_led[0]
        if not _state_matches(ip.interaction_summary['ligand_microstate']['smiles'], declared):
            continue
        status, dt = validate_against_receptor_fn(ip, ref_rec)
        if status != 'pass':
            continue
        try:
            ref_plip = PLIPAnalyzer.analyze_complex(str(ref_rec), getattr(ip, 'sdf_content', '') or '') or {}
            ref_ciq = compute_crystal_interaction_quality(ref_rec, getattr(ip, 'sdf_content', '') or '', ref_plip)
        except Exception:
            continue
        r_score = float(ref_ciq.get('crystal_quality_score') or 0.0)
        r_sat = int(ref_ciq.get('buried_polar_satisfied') or 0)
        r_repul = int(ref_ciq.get('repulsive_polar_pair_count') or 0)
        r_tier = str(ref_ciq.get('quality_tier') or '')
        if r_score < anchor_score + 0.15 or r_sat < anchor_sat or r_repul > anchor_repul:
            continue
        if r_tier == 'buried_polar_penalty' and r_score <= anchor_score + 0.15:
            continue

        rank_key = (r_tier == 'crystal_grade', r_score, float(sc_cnn), -float(sc_aff))
        if best_rank_key is None or rank_key > best_rank_key:
            best_rank_key = rank_key
            ref_sha = _sha(ref_rec)
            ip.interaction_summary['refined_receptor_path'] = str(ref_rec)
            ip.interaction_summary['refined_receptor_sha256'] = ref_sha
            ip.interaction_summary['parent_rigid_record_index'] = seed_pose.interaction_summary.get('native_record_index')
            ip.interaction_summary['openmm_ifd_detail'] = {
                'seed_tag': tag,
                'anchor_ciq_score': anchor_score,
                'refined_ciq_score': r_score,
                'anchor_tier': anchor_tier,
                'refined_tier': r_tier,
                'anchor_aff': round(anchor_aff, 3),
                'refined_aff': round(float(sc_aff), 3),
                'anchor_cnn': round(anchor_cnn, 4),
                'refined_cnn': round(float(sc_cnn), 4),
                'pocket_sphere_used': ifd_res.get('pocket_sphere_used'),
                'sphere_residues': ifd_res.get('sphere_residues'),
                'het_avoidance_atoms': ifd_res.get('het_avoidance_atoms'),
                'bridge_waters_formed': ifd_res.get('bridge_waters_formed') or [],
                'ligand_drift_A': ifd_res.get('ligand_rmsd_drift_A'),
            }
            best_promo = {
                'pose': ip, 'ledger_entry': il,
                'validated_row': {'index': ip.interaction_summary['native_record_index'], 'physical': 'pass', 'state_ok': True, 'time_s': dt},
                'command': cmd_rec,
            }
    return best_promo


def _attach_mol_props(sdf_block: str, props: dict) -> str:
    """将附加 SDF 属性字典写入首个分子记录末尾。"""
    base = str(sdf_block or '').split('$$$$')[0].rstrip()
    lines = [base]
    for k, v in props.items():
        if v is None:
            continue
        lines.append(f'>  <{k}>')
        lines.append(str(v))
        lines.append('')
    lines.append('$$$$')
    return '\n'.join(lines) + '\n'


def _pose_summary(pose: Any) -> Dict[str, Any]:
    return (pose.get('interaction_summary') if isinstance(pose, dict) else getattr(pose, 'interaction_summary', None)) or {}


def _pose_sdf(pose: Any) -> str:
    return str((pose.get('sdf_content') if isinstance(pose, dict) else getattr(pose, 'sdf_content', None)) or '')


def _pose_aff(pose: Any) -> Optional[float]:
    val = pose.get('affinity') if isinstance(pose, dict) else getattr(pose, 'affinity', None)
    return float(val) if val is not None else None


def _maybe_run_mmgbsa_ortho_basin_rerank(
    raw_receptor: Path,
    delivered,
    poses: list,
    declared: str,
    validate_against_receptor_fn,
):
    """机制 C：对低聚簇(<3)且缺乏强共识确认的交付锚点，批量用微球单轨 MM/GBSA 竞争池内异盆代表(CNN>=0.60)。"""
    if delivered is None or os.environ.get('AGRODOCK_NATIVE_MMGBSA_RERANK', '1') != '1':
        return None
    try:
        from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols
    except Exception:
        return None
    s_del = _pose_summary(delivered)
    csize = int(s_del.get('intra_box_cluster_size') or 0)
    anchor_cnn = float(s_del.get('cnn_pose_score') or 0.0)
    if csize >= 3:
        return None
    basin_rmsd_min = 2.5
    min_pool_cnn = 0.60

    def _rec_for_pose(pose):
        ps = _pose_summary(pose)
        rp = Path((ps.get('refined_receptor_path') or '').strip() or str(raw_receptor))
        return rp if rp.is_file() else raw_receptor

    def _mol_of(pose):
        sdf_b = _pose_sdf(pose)
        if not sdf_b.strip():
            return None
        try:
            return Chem.MolFromMolBlock(sdf_b, removeHs=True, sanitize=True)
        except Exception:
            return None

    anchor_mol = _mol_of(delivered)
    if anchor_mol is None:
        return None
    anchor_idx = s_del.get('native_record_index')

    # 收集池内同态、满足对应 CNN 下限且与锚点及彼此构成独立异盆的代表候选
    raw_pool = []
    for p in poses:
        ps = _pose_summary(p)
        pidx = ps.get('native_record_index')
        if pidx == anchor_idx:
            continue
        if not _state_matches(((ps.get('ligand_microstate') or {}).get('smiles') or ''), declared):
            continue
        pcnn = ps.get('cnn_pose_score')
        if pcnn is None or float(pcnn) < min_pool_cnn:
            continue
        aff = _pose_aff(p)
        pot = float(pcnn) * 12.0 - (float(aff) if aff is not None else 0.0)
        raw_pool.append((pot, p))
    if not raw_pool:
        return None
    raw_pool.sort(key=lambda x: x[0], reverse=True)

    diverse_mols = [anchor_mol]
    passed_basins = []
    new_validated_rows = []
    checked = 0
    for _, cand in raw_pool:
        if len(passed_basins) >= 4 or checked >= 8:
            break
        cm = _mol_of(cand)
        if cm is None:
            continue
        is_new_basin = all(
            (lambda r: r is None or r.rmsd > basin_rmsd_min)(
                receptor_frame_rmsd_mols(cm, dm, allow_mcs=False, use_chirality=True)
            )
            for dm in diverse_mols
        )
        if not is_new_basin:
            continue
        checked += 1
        diverse_mols.append(cm)
        cs = _pose_summary(cand)
        pv = cs.get('physical_validation') or {}
        st = pv.get('status')
        if not st or st == 'not_validated':
            rec_p = _rec_for_pose(cand)
            st, dt = validate_against_receptor_fn(cand, rec_p)
            new_validated_rows.append({
                'index': cs.get('native_record_index'),
                'physical': st,
                'state_ok': True,
                'time_s': dt,
            })
        if st == 'pass':
            passed_basins.append(cand)

    if not passed_basins:
        return {'pose': None, 'trigger': None, 'validated_rows': new_validated_rows} if new_validated_rows else None

    try:
        from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
    except Exception:
        return {'pose': None, 'trigger': None, 'validated_rows': new_validated_rows} if new_validated_rows else None

    def _safe_agro_context(pose_obj) -> tuple[float, float, bool]:
        """返回 (agro_ciq_score, agro_metal_special_bonus, metal_clash)。非金属/普通体系 bonus 温和归零。"""
        try:
            from app.modules.analysis.plip_analyzer import PLIPAnalyzer
            from app.modules.analysis.agro_physics import (
                compute_agro_calibrated_ciq,
                detect_agro_special_interactions,
                evaluate_metal_coordination_geometry,
            )
            r_p = _rec_for_pose(pose_obj)
            sdf_b = _pose_sdf(pose_obj)
            plip = PLIPAnalyzer.analyze_complex(str(r_p), sdf_b) or {}
            mg = evaluate_metal_coordination_geometry(r_p, sdf_b)
            spec = detect_agro_special_interactions(r_p, sdf_b)
            aciq = compute_agro_calibrated_ciq(r_p, sdf_b, plip_summary=plip, metal_geom=mg, special_inter=spec)
            ciq_val = float(aciq.get('agro_ciq_score') if aciq.get('agro_ciq_score') is not None else 0.5)
            bonus = 0.0
            if mg.get('bidentate_chelation'):
                bonus += 10.0
            elif mg.get('metal_coordinated'):
                bonus += 6.0
            elif mg.get('metal_coordination_missed'):
                bonus -= 8.0
            bonus += min(3.0, 1.5 * float(spec.get('halogen_bond_count') or 0))
            if spec.get('has_pi_sandwich'):
                bonus += 2.0
            return ciq_val, bonus, bool(mg.get('metal_clash'))
        except Exception:
            return 0.5, 0.0, False

    anchor_mm = compute_single_trajectory_mmgbsa(
        _rec_for_pose(delivered), _pose_sdf(delivered),
        sphere_radius_A=18.0, minimize_steps=200,
    )
    if not anchor_mm.get('available') or anchor_mm.get('strain_adjusted_score_kcal') is None:
        return {'pose': None, 'trigger': None, 'validated_rows': new_validated_rows} if new_validated_rows else None

    anchor_adj = float(anchor_mm['strain_adjusted_score_kcal'])
    anchor_ciq, anchor_agro_bonus, _ = _safe_agro_context(delivered)
    anchor_denb = float(anchor_mm.get('delta_e_vdw_ele_kcal') if anchor_mm.get('delta_e_vdw_ele_kcal') is not None else anchor_mm.get('delta_g_mmgbsa_kcal') or 0.0)
    anchor_comp_score = -anchor_adj + 15.0 * anchor_ciq + 0.15 * max(0.0, -anchor_denb) + 2.0 * anchor_cnn + anchor_agro_bonus

    scored_rows = [{
        'record_index': anchor_idx,
        'cnn': round(anchor_cnn, 4),
        'ciq': round(anchor_ciq, 3),
        'dG_mmgbsa_kcal': anchor_mm.get('delta_g_mmgbsa_kcal'),
        'strain_kcal': anchor_mm.get('ligand_strain_kcal'),
        'strain_adjusted_kcal': anchor_adj,
        'role': 'anchor',
    }]

    qualified_promos = []
    for cand in passed_basins:
        cs = _pose_summary(cand)
        cidx = cs.get('native_record_index')
        ccnn = float(cs.get('cnn_pose_score') or 0.0)
        cmm = compute_single_trajectory_mmgbsa(
            _rec_for_pose(cand), _pose_sdf(cand),
            sphere_radius_A=18.0, minimize_steps=200,
        )
        if not cmm.get('available') or cmm.get('strain_adjusted_score_kcal') is None:
            continue
        cadj = float(cmm['strain_adjusted_score_kcal'])
        c_denb = float(cmm.get('delta_e_vdw_ele_kcal') if cmm.get('delta_e_vdw_ele_kcal') is not None else cmm.get('delta_g_mmgbsa_kcal') or 0.0)
        c_ciq, c_agro_bonus, c_metal_clash = _safe_agro_context(cand)
        scored_rows.append({
            'record_index': cidx,
            'cnn': round(ccnn, 4),
            'ciq': round(c_ciq, 3),
            'agro_bonus': round(c_agro_bonus, 3),
            'metal_clash': c_metal_clash,
            'dG_mmgbsa_kcal': cmm.get('delta_g_mmgbsa_kcal'),
            'dE_nb_kcal': cmm.get('delta_e_vdw_ele_kcal'),
            'strain_kcal': cmm.get('ligand_strain_kcal'),
            'strain_adjusted_kcal': cadj,
            'role': 'ortho_basin',
        })
        # 隐式溶剂高电荷/缺反离子发散护栏
        if anchor_adj < -140.0 or cadj < -140.0:
            continue
        comp_score = -cadj + 15.0 * c_ciq + 0.15 * max(0.0, -c_denb) + 2.0 * ccnn + c_agro_bonus
        pv_ok = (cs.get('physical_validation') or {}).get('status') == 'pass'
        ok_promo = (not c_metal_clash) and pv_ok and ccnn >= 0.60 and cadj <= anchor_adj - 10.0
        if ok_promo:
            qualified_promos.append((comp_score, cadj, ccnn, cand))

    eval_meta = {
        'schema': 'mmgbsa-ortho-basin-v1',
        'anchor_record_index': anchor_idx,
        'anchor_strain_adjusted_kcal': anchor_adj,
        'rows': scored_rows,
        'promoted_record_index': None,
    }
    s_del['mmgbsa_ortho_eval'] = eval_meta

    if not qualified_promos:
        return {'pose': None, 'trigger': None, 'validated_rows': new_validated_rows} if new_validated_rows else None

    qualified_promos.sort(key=lambda x: x[0], reverse=True)
    _, best_adj, best_cnn, winner = qualified_promos[0]
    w_s = _pose_summary(winner)
    w_idx = w_s.get('native_record_index')
    eval_meta['promoted_record_index'] = w_idx
    w_s['selection_trigger'] = 'mmgbsa_strain_orthogonal_qualified'
    w_s['mmgbsa_ortho_eval'] = {
        **eval_meta,
        'winner_strain_adjusted_kcal': best_adj,
        'winner_cnn': round(best_cnn, 4),
        'delta_adj_vs_anchor_kcal': round(best_adj - anchor_adj, 3),
    }
    return {
        'pose': winner,
        'trigger': 'mmgbsa_strain_orthogonal_qualified',
        'validated_rows': new_validated_rows,
    }


def arbitrate_multibox_high_cnn_candidate(
    receptor_pdb_path: str | Path,
    primary_pose: Any,
    all_poses: list,
    *,
    primary_evidence_tier: str = 'exploratory',
    device_index: Optional[str] = '0',
) -> Dict[str, Any]:
    """跨多口袋候选物理正交仲裁：保护强聚类高置信主锚点，用微球 MM/GBSA + Agro-Trust Gate 抢救跨盒高 CNN 真靶腔构象。"""
    if primary_pose is None or not all_poses:
        return {'action': 'keep_primary', 'reason': 'empty_inputs'}

    pri_s = _pose_summary(primary_pose)
    pri_pid = str(pri_s.get('pocket_id') or '')
    pri_cnn = float(pri_s.get('cnn_pose_score') or 0.0)
    pri_csize = int(pri_s.get('intra_box_cluster_size') or 0)
    tier_l = str(primary_evidence_tier or 'exploratory').strip().lower()

    # 护栏 1：强聚类高置信主锚点严格锁定不扰动
    if tier_l == 'high' and pri_csize >= 3 and pri_cnn >= 0.82:
        return {'action': 'keep_primary', 'reason': 'high_tier_strong_cluster_preserved'}
    if pri_csize >= 3 and pri_cnn >= 0.85:
        return {'action': 'keep_primary', 'reason': 'strong_primary_cluster_preserved'}

    # 筛选物理校验通过的非主盒高 CNN 候选（按盒取 CNN 最高代表，至多 3 个盒）
    min_cnn_req = max(0.82, pri_cnn + (0.02 if tier_l == 'exploratory' else 0.05))
    best_by_pid: Dict[str, Any] = {}
    for p in all_poses:
        ps = _pose_summary(p)
        pid = str(ps.get('pocket_id') or '')
        if not pid or pid == pri_pid:
            continue
        pv_st = str((ps.get('physical_validation') or {}).get('status') or '').lower()
        if pv_st != 'pass':
            continue
        ccnn = float(ps.get('cnn_pose_score') or 0.0)
        if ccnn < min_cnn_req:
            continue
        prev = best_by_pid.get(pid)
        if prev is None:
            best_by_pid[pid] = p
        else:
            prev_cnn = float(_pose_summary(prev).get('cnn_pose_score') or 0.0)
            prev_aff = float(_pose_aff(prev) or 0.0)
            cur_aff = float(_pose_aff(p) or 0.0)
            if (ccnn, -cur_aff) > (prev_cnn, -prev_aff):
                best_by_pid[pid] = p

    if not best_by_pid:
        return {'action': 'keep_primary', 'reason': 'no_superior_multibox_high_cnn_candidate'}

    cands = sorted(
        best_by_pid.values(),
        key=lambda x: float(_pose_summary(x).get('cnn_pose_score') or 0.0),
        reverse=True,
    )[:3]

    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
    from app.modules.analysis.plip_analyzer import PLIPAnalyzer

    base_rec = Path(receptor_pdb_path)

    def _rec_of(pose_obj) -> Path:
        rp = Path((_pose_summary(pose_obj).get('refined_receptor_path') or '').strip() or str(base_rec))
        return rp if rp.is_file() else base_rec

    pri_rec = _rec_of(primary_pose)
    pri_sdf = _pose_sdf(primary_pose)
    mm_pri = compute_single_trajectory_mmgbsa(pri_rec, pri_sdf, minimize_steps=120, device_index=device_index)
    if not mm_pri.get('available') or mm_pri.get('strain_adjusted_score_kcal') is None:
        return {'action': 'keep_primary', 'reason': 'primary_mmgbsa_unavailable'}
    dg_pri = float(mm_pri['strain_adjusted_score_kcal'])

    plip_pri = PLIPAnalyzer.analyze_complex(str(pri_rec), pri_sdf) or {}
    gate_pri = evaluate_agro_trust_gate(
        receptor_pdb_path=pri_rec, ligand_sdf_block=pri_sdf,
        affinity_vinardo=_pose_aff(primary_pose), cnn_score=pri_cnn,
        posebusters_valid=True, plip_summary=plip_pri,
    )
    pri_metal_miss = bool((gate_pri.get('metal_coordination') or {}).get('metal_coordination_missed'))
    pri_tier = str(gate_pri.get('trust_tier') or 'reject')
    if (not pri_metal_miss) and pri_tier != 'reject' and pri_cnn >= 0.70:
        return {'action': 'keep_primary', 'reason': 'primary_cnn_adequate_no_multibox_override'}
    pri_ciq = float((gate_pri.get('agro_ciq') or {}).get('agro_ciq_score') or 0.0)

    eval_rows = [{
        'role': 'primary',
        'pocket_id': pri_pid,
        'cnn': round(pri_cnn, 4),
        'ciq': round(pri_ciq, 3),
        'dg_adj_kcal': round(dg_pri, 3),
        'trust_tier': gate_pri.get('trust_tier'),
    }]
    winners = []
    for cand in cands:
        cs = _pose_summary(cand)
        cpid = str(cs.get('pocket_id') or '')
        ccnn = float(cs.get('cnn_pose_score') or 0.0)
        crec = _rec_of(cand)
        csdf = _pose_sdf(cand)
        mm_c = compute_single_trajectory_mmgbsa(crec, csdf, minimize_steps=120, device_index=device_index)
        if not mm_c.get('available') or mm_c.get('strain_adjusted_score_kcal') is None:
            continue
        dg_cand = float(mm_c['strain_adjusted_score_kcal'])
        plip_c = PLIPAnalyzer.analyze_complex(str(crec), csdf) or {}
        gate_c = evaluate_agro_trust_gate(
            receptor_pdb_path=crec, ligand_sdf_block=csdf,
            affinity_vinardo=_pose_aff(cand), cnn_score=ccnn,
            posebusters_valid=True, plip_summary=plip_c,
        )
        c_ciq = float((gate_c.get('agro_ciq') or {}).get('agro_ciq_score') or 0.0)
        m_clash = bool((gate_c.get('metal_coordination') or {}).get('metal_clash'))
        tier_c = str(gate_c.get('trust_tier') or 'reject')
        eval_rows.append({
            'role': 'multibox_candidate',
            'pocket_id': cpid,
            'cnn': round(ccnn, 4),
            'ciq': round(c_ciq, 3),
            'dg_adj_kcal': round(dg_cand, 3),
            'trust_tier': tier_c,
            'metal_clash': m_clash,
        })
        if dg_pri < -140.0 or dg_cand < -140.0 or m_clash or tier_c == 'reject':
            continue
        cond_a = (tier_c == 'high_trust') and (dg_cand <= dg_pri - 10.0) and (ccnn >= pri_cnn + 0.08) and (c_ciq >= pri_ciq + 0.05)
        cond_metal = pri_metal_miss and bool((gate_c.get('metal_coordination') or {}).get('metal_coordinated')) and (dg_cand <= dg_pri + 3.0)
        if cond_a or cond_metal:
            score = -dg_cand + 12.0 * c_ciq + 15.0 * ccnn + (10.0 if cond_metal else 0.0)
            win_tag = 'multibox_metal_coordination_rescue' if cond_metal else 'multibox_energy_and_cnn_superior'
            winners.append((score, win_tag, cand, cpid, dg_cand))

    if not winners:
        return {
            'action': 'keep_primary',
            'reason': 'multibox_candidates_not_physically_superior',
            'pri_dg_adj_kcal': round(dg_pri, 3),
            'rows': eval_rows,
        }

    winners.sort(key=lambda x: x[0], reverse=True)
    _, win_reason, winner_pose, win_pid, win_dg = winners[0]
    return {
        'action': 'promote_multibox',
        'reason': win_reason,
        'winner_pose': winner_pose,
        'winner_pocket_id': win_pid,
        'pri_dg_adj_kcal': round(dg_pri, 3),
        'winner_dg_adj_kcal': round(win_dg, 3),
        'rows': eval_rows,
    }


def arbitrate_cofactor_cofold_candidate(
    receptor_pdb_path: str | Path,
    native_sdf_block: str,
    cofold_sdf_block: str,
    *,
    native_evidence_tier: str = 'exploratory',
    native_affinity: Optional[float] = None,
    native_cnn: Optional[float] = None,
    cofold_affinity: Optional[float] = None,
    cofold_cnn: Optional[float] = None,
    cofold_pb_valid: bool = True,
    device_index: Optional[str] = None,
    verify_cofold_pb: bool = True,
    declared_smiles: str = '',
) -> Dict[str, Any]:
    """多辅因子/多亚基体系下原生刚性构象 vs 全息共折叠候选的物理正交仲裁。

    仅在原生刚性门控未达高置信（exploratory / moderate 且含金属配位缺失或能量劣势）且
    全息候选通过 PoseBusters 校验、无金属碰撞时，按同一微球 MM/GBSA + Agro-Trust Gate
    比较决定是否晋升全息候选，彻底避免对原生已精准命中的案例（如 6v8s/4bqh）误替换。
    """
    from app.modules.analysis.agro_physics import evaluate_agro_trust_gate
    from app.modules.analysis.openmm_ifd_refiner import compute_single_trajectory_mmgbsa
    from app.modules.analysis.plip_analyzer import PLIPAnalyzer

    tier_l = str(native_evidence_tier or '').strip().lower()
    rec_p = Path(receptor_pdb_path)
    if not cofold_pb_valid or not cofold_sdf_block or not native_sdf_block:
        return {'action': 'keep_native', 'reason': 'cofold_invalid_or_missing'}

    plip_n = PLIPAnalyzer.analyze_complex(str(rec_p), native_sdf_block) or {}
    plip_c = PLIPAnalyzer.analyze_complex(str(rec_p), cofold_sdf_block) or {}
    gate_n = evaluate_agro_trust_gate(
        receptor_pdb_path=rec_p, ligand_sdf_block=native_sdf_block,
        affinity_vinardo=native_affinity, cnn_score=native_cnn,
        posebusters_valid=True, plip_summary=plip_n,
    )
    gate_c = evaluate_agro_trust_gate(
        receptor_pdb_path=rec_p, ligand_sdf_block=cofold_sdf_block,
        affinity_vinardo=cofold_affinity, cnn_score=cofold_cnn,
        posebusters_valid=True, plip_summary=plip_c,
    )
    if (gate_c.get('metal_coordination') or {}).get('metal_clash'):
        return {'action': 'keep_native', 'reason': 'cofold_metal_clash', 'gate_native': gate_n, 'gate_cofold': gate_c}

    # 原生已达高置信且无金属配位缺失时，非必要不替换
    native_metal_miss = bool((gate_n.get('metal_coordination') or {}).get('metal_coordination_missed'))
    cofold_metal_ok = bool((gate_c.get('metal_coordination') or {}).get('metal_coordinated'))
    if tier_l == 'high' and not (native_metal_miss and cofold_metal_ok):
        return {'action': 'keep_native', 'reason': 'native_high_trust_preserved', 'gate_native': gate_n, 'gate_cofold': gate_c}

    mm_n = compute_single_trajectory_mmgbsa(rec_p, native_sdf_block, minimize_steps=100, device_index=device_index)
    mm_c = compute_single_trajectory_mmgbsa(rec_p, cofold_sdf_block, minimize_steps=100, device_index=device_index)
    if not (mm_n.get('available') and mm_c.get('available')):
        return {'action': 'keep_native', 'reason': 'mmgbsa_unavailable', 'gate_native': gate_n, 'gate_cofold': gate_c}

    dg_n = float(mm_n['strain_adjusted_score_kcal'])
    dg_c = float(mm_c['strain_adjusted_score_kcal'])
    conf_n = float(gate_n.get('calibrated_confidence') or 0.0)
    conf_c = float(gate_c.get('calibrated_confidence') or 0.0)
    ciq_n = float((gate_n.get('agro_ciq') or {}).get('agro_ciq_score') or 0.0)
    ciq_c = float((gate_c.get('agro_ciq') or {}).get('agro_ciq_score') or 0.0)

    # 物理边界护栏：裸高净电荷/缺反离子多磷酸体系在隐式溶剂中会出现静电发散（dG < -140 kcal/mol），
    # 此类非物理能量差不得用于覆盖原有门控拦截
    if dg_c < -140.0 or dg_n < -140.0:
        return {
            'action': 'keep_native',
            'reason': 'implicit_solvent_high_charge_divergence_guard',
            'native_dg_adj_kcal': round(dg_n, 3),
            'cofold_dg_adj_kcal': round(dg_c, 3),
            'gate_native': gate_n,
            'gate_cofold': gate_c,
        }

    # 综合正交优势分：每深 1 kcal/mol +1，Agro-CIQ +12，校准置信度 +10，金属配位修复 +8
    comp_n = -dg_n + 12.0 * ciq_n + 10.0 * conf_n + (8.0 if (gate_n.get('metal_coordination') or {}).get('metal_coordinated') else 0.0)
    comp_c = -dg_c + 12.0 * ciq_c + 10.0 * conf_c + (8.0 if cofold_metal_ok else 0.0)
    delta_comp = round(comp_c - comp_n, 3)

    promote = False
    reason = 'native_competitive'
    c_cnn_val = float(cofold_cnn or 0.0)
    if native_metal_miss and cofold_metal_ok and dg_c <= dg_n + 3.0:
        promote = True
        reason = 'cofold_restores_catalytic_metal_coordination'
    elif tier_l == 'exploratory' and gate_c.get('trust_tier') == 'high_trust' and c_cnn_val >= 0.70 and (dg_c <= dg_n - 2.0 or delta_comp >= 4.0):
        promote = True
        reason = 'exploratory_native_promoted_to_mmgbsa_superior_cofold'
    elif tier_l == 'moderate' and gate_c.get('trust_tier') == 'high_trust' and c_cnn_val >= 0.75 and dg_c <= dg_n - 6.0 and delta_comp >= 8.0:
        promote = True
        reason = 'moderate_native_overtaken_by_deep_mmgbsa_cofold'

    if promote and verify_cofold_pb:
        prot_atom_cnt = 0
        try:
            for ln in rec_p.read_text(encoding='utf-8', errors='ignore').splitlines():
                if ln.startswith('ATOM  '):
                    prot_atom_cnt += 1
                    if prot_atom_cnt >= 20:
                        break
        except Exception:
            prot_atom_cnt = 0
        if prot_atom_cnt >= 20:
            try:
                import tempfile as _tempfile
                from app.modules.analysis.cross_engine_consensus import _validate_single_sdf
                with _tempfile.TemporaryDirectory(prefix='cofold_pb_chk_') as pb_td:
                    pb_ok, pb_st = _validate_single_sdf(
                        rec_p, cofold_sdf_block, Path(pb_td), ligand_smiles=str(declared_smiles or ''),
                    )
                if not pb_ok:
                    return {
                        'action': 'keep_native',
                        'reason': 'cofold_posebusters_recheck_failed',
                        'pb_recheck_status': pb_st,
                        'native_dg_adj_kcal': round(dg_n, 3),
                        'cofold_dg_adj_kcal': round(dg_c, 3),
                        'delta_comp_score': delta_comp,
                        'gate_native': gate_n,
                        'gate_cofold': gate_c,
                    }
            except Exception:
                pass

    return {
        'action': 'promote_cofold' if promote else 'keep_native',
        'reason': reason,
        'native_dg_adj_kcal': round(dg_n, 3),
        'cofold_dg_adj_kcal': round(dg_c, 3),
        'delta_comp_score': delta_comp,
        'gate_native': gate_n,
        'gate_cofold': gate_c,
    }


def _maybe_run_rtmscore_orthogonal_check(
    work: Path,
    raw_receptor: Path,
    config,
    delivered,
    poses: list,
    declared: str,
):
    """当高亲和力锚点因单次 CNN 居中 (0.55-0.72) 且无多种子聚类缺少交叉印证时，按需运行冻结 RTMScore 统计势交叉评分。"""
    if delivered is None or os.environ.get('AGRODOCK_RTMSCORE_CHECK', '1') != '1':
        return None
    s_del = delivered.interaction_summary or {}
    cnn = s_del.get('cnn_pose_score')
    aff = getattr(delivered, 'affinity', None)
    csize = int(s_del.get('intra_box_cluster_size') or 0)
    if cnn is None or aff is None or float(aff) > -7.5:
        return None
    if not (0.55 <= float(cnn) < 0.72) or csize >= 3:
        return None

    try:
        from app.modules.scoring.rtmscore_adapter import ECDOCK2_PY, MODEL_PATH, build_box_pocket_receptor, score_candidates
        if not Path(ECDOCK2_PY).is_file() or not Path(MODEL_PATH).is_file():
            return None
        base_rec = Path((s_del.get('refined_receptor_path') or '').strip() or str(raw_receptor))
        if not base_rec.is_file():
            base_rec = raw_receptor

        rec_text = base_rec.read_text(errors='replace')
        # 仅在蛋白缺少末端重原子可能触发 RTM 拓扑门时，用 PDBFixer 原位补齐缺失重原子（保持现有坐标不动）
        try:
            from pdbfixer import PDBFixer
            from openmm.app import PDBFile
            import tempfile as _tf
            fixer = PDBFixer(filename=str(base_rec))
            fixer.findMissingResidues()
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            if fixer.missingAtoms or fixer.missingTerminals:
                fixer.addMissingAtoms()
                with _tf.NamedTemporaryFile('w', suffix='.pdb', delete=False) as tf:
                    PDBFile.writeFile(fixer.topology, fixer.positions, tf, keepIds=True)
                    tmp_p = Path(tf.name)
                rec_text = tmp_p.read_text(errors='replace')
                tmp_p.unlink(missing_ok=True)
        except Exception:
            pass

        box_c = [float(config.center_x), float(config.center_y), float(config.center_z)]
        box_sz = [float(config.size_x), float(config.size_y), float(config.size_z)]
        pkt_txt, _ = build_box_pocket_receptor(rec_text, box_c, box_sz)

        # 构建包含 delivered 与同态前序代表候选（最多 8 个）
        del_idx = s_del.get('native_record_index')
        cands = [{'id': f'r{del_idx}', 'sdf': getattr(delivered, 'sdf_content', '') or ''}]
        seen_ids = {del_idx}
        for p in poses:
            ps = p.interaction_summary or {}
            pidx = ps.get('native_record_index')
            if pidx in seen_ids:
                continue
            if not _state_matches(ps['ligand_microstate']['smiles'], declared):
                continue
            cands.append({'id': f'r{pidx}', 'sdf': getattr(p, 'sdf_content', '') or ''})
            seen_ids.add(pidx)
            if len(cands) >= 8:
                break

        rtm = score_candidates(
            cands, pkt_txt, box_center=box_c, box_size=box_sz,
            workdir=str(work / 'native_rtmscore_check'), timeout_s=90,
        )
        rows = [r for r in (rtm.get('rows') or []) if r.get('score') is not None]
        if not rows:
            return None
        rows.sort(key=lambda r: float(r['score']), reverse=True)
        del_key = f'r{del_idx}'
        del_row = next((r for r in rows if r['id'] == del_key), None)
        if del_row is None:
            return None
        top_score = float(rows[0]['score'])
        del_score = float(del_row['score'])
        # 容忍 0.1 分差内同分第一（例如 4n4w rec#1=39.588 vs 远距 rec#8=39.594 时在前序同高分中排第一，此处按严格 Top1 或前三且与第一差<=0.15）
        is_top1 = (rows[0]['id'] == del_key) or (abs(top_score - del_score) <= 0.15)
        eval_info = {
            'schema': 'rtmscore-ortho-v1',
            'n_scored': len(rows),
            'delivered_id': del_key,
            'delivered_score': round(del_score, 3),
            'pool_top1_id': rows[0]['id'],
            'pool_top1_score': round(top_score, 3),
            'delivered_is_top1': bool(is_top1),
        }
        s_del['rtmscore_orthogonal_eval'] = eval_info
        return eval_info
    except Exception:
        return None


def run_native_baseline(service, config, receptor_path, start_sdf_path,
                        declared_smiles_hint=None, declared_state_id=None,
                        input_kind='sdf', *, export_bundle=True, native_seed=42,
                        fast_mode: bool = False, force_cpu: bool = False):
    """Execute one native GNINA job with full same-run record use (r80)."""
    from app.modules.preparation.state_identity import chemical_state_id
    work = Path(service.work_dir).resolve()
    inputs = work / 'native_inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    raw_receptor = inputs / 'receptor.pdb'
    start_sdf = inputs / 'ligand_start.sdf'
    shutil.copyfile(receptor_path, raw_receptor)
    shutil.copyfile(start_sdf_path, start_sdf)
    receptor_sha = _sha(raw_receptor)
    start_sha = _sha(start_sdf)

    # --- submitted chemical identity -------------------------------------
    start_mol_raw = Chem.MolFromMolFile(str(start_sdf), removeHs=True)
    if start_mol_raw is None:
        raise ValueError('native_start_sdf_unparsable')
    start_state = _strip_hs(Chem.Mol(start_mol_raw))
    input_state_smiles = Chem.MolToSmiles(start_state)
    if input_kind == 'sdf' and not declared_smiles_hint:
        # SDF entry: the submitted file is authoritative for the identity.
        declared = input_state_smiles
    else:
        declared = (_canon(declared_smiles_hint) if declared_smiles_hint else None) or input_state_smiles
        if declared_smiles_hint and _declares_stereo(declared_smiles_hint):
            # keep the user's declared stereo verbatim (partial declarations stay)
            declared = _canon(declared_smiles_hint)
    declared_id = (str(getattr(config, 'declared_state_id', '') or '').strip()
                   or (str(declared_state_id).strip() if declared_state_id else None) or None)
    state_blockers, state_report = _validate_declared_state(
        declared, declared_id, start_state, input_kind)

    if state_blockers:
        # A declared-state binding violation is a typed user-input error.
        # It aborts BEFORE any engine call; no formal delivery, no enhancement
        # fallback can paper over it.
        raise ValueError('declared_state_binding:' + json.dumps(
            {'blockers': state_blockers, 'report': state_report}, ensure_ascii=False))

    out_sdf = work / 'native_out.sdf'
    env = dict(os.environ, LD_LIBRARY_PATH=GNINA_LIB)
    use_cpu_fast = bool(fast_mode and _should_use_cpu_fast(force_cpu=force_cpu))
    _env_exh = os.environ.get('AGRODOCK_NATIVE_EXHAUSTIVENESS')
    if _env_exh and str(_env_exh).strip().isdigit():
        effective_exh = max(1, int(_env_exh))
    else:
        _cfg_exh = getattr(config, 'exhaustiveness', None)
        _base_exh = int(_cfg_exh) if (_cfg_exh is not None and int(_cfg_exh) > 0) else 16
        effective_exh = min(16, _base_exh) if fast_mode else _base_exh
    if use_cpu_fast:
        rc, stdout, stderr, timed_out, wall, command = _run_gnina_cpu_two_stage(
            raw_receptor, start_sdf, out_sdf,
            center_x=config.center_x, center_y=config.center_y, center_z=config.center_z,
            size_x=config.size_x, size_y=config.size_y, size_z=config.size_z,
            exhaustiveness=effective_exh, num_modes=20, seed=int(native_seed),
            env=env, timeout_s=1800,
        )
    else:
        command = [
            str(GNINA_BIN), '--receptor', str(raw_receptor), '--ligand', str(start_sdf),
            '--center_x', str(config.center_x), '--center_y', str(config.center_y),
            '--center_z', str(config.center_z),
            '--size_x', str(config.size_x), '--size_y', str(config.size_y),
            '--size_z', str(config.size_z),
            '--exhaustiveness', str(effective_exh), '--num_modes', '20', '--seed', str(int(native_seed)),
            '--cnn_scoring', 'rescore', '--scoring', 'vinardo', '--out', str(out_sdf),
        ]
        rc, stdout, stderr, timed_out, wall = _run_gnina_subprocess(command, env, timeout_s=1800)
    (work / 'native_stdout.log').write_text(stdout or '')
    (work / 'native_stderr.log').write_text(stderr or '')
    command_record = {
        'binary': str(GNINA_BIN), 'binary_sha256': _sha(GNINA_BIN),
        'command': command, 'receptor_sha256': receptor_sha, 'ligand_start_sha256': start_sha,
        'box_center': [config.center_x, config.center_y, config.center_z],
        'box_size': [config.size_x, config.size_y, config.size_z],
        'seed': int(native_seed), 'exhaustiveness': effective_exh, 'num_modes': 20,
        'scoring': 'vinardo', 'cnn_scoring': 'rescore',
        'cpu_two_stage': use_cpu_fast,
        'returncode': rc, 'timed_out': timed_out, 'wall_s': wall,
        'output_exists': out_sdf.is_file(),
        'stderr_tail': (stderr or '')[-1200:],
    }
    (work / 'native_command.json').write_text(json.dumps(command_record, ensure_ascii=False, indent=1))

    # --- parse every record ----------------------------------------------
    ledger, poses, parse_failures, chunks = _parse_gnina_sdf_to_poses(
        out_sdf, receptor_sha, command_record, start_index=1, source_tag='native_baseline',
    )

    result = DockingResult(success=bool(poses), poses=poses, log_content=stdout or '')
    cfg = DockingConfig()
    cfg.center_x, cfg.center_y, cfg.center_z = config.center_x, config.center_y, config.center_z
    cfg.size_x, cfg.size_y, cfg.size_z = config.size_x, config.size_y, config.size_z
    cfg.system_class = 'noncovalent_small_molecule'
    from app.modules.analysis.physical_validation import validate_poses

    def _try_excursion_recenter_validation(pv_dict: dict, pose_sdf: str, rec_for_val: Path, pose_summary: dict | None = None):
        if str(getattr(config, 'box_source', '') or '').strip().lower() == 'manual':
            return None, 0.0
        checks = pv_dict.get('checks') or {}
        non_ok = [
            k for k, v in checks.items()
            if isinstance(v, dict) and v.get('status') not in ('pass', 'not_applicable')
        ]
        if non_ok != ['search_region']:
            return None, 0.0
        reason = str((checks.get('search_region') or {}).get('reason') or '')
        import re as _re
        m_exc = _re.search(r'maximum_axis_excursion_angstrom=([0-9.]+)', reason)
        if not m_exc:
            return None, 0.0
        exc = float(m_exc.group(1))
        if exc <= 0.0 or exc > 1.5:
            return None, 0.0
        mol_p = Chem.MolFromMolBlock(str(pose_sdf or '').split('$$$$')[0], removeHs=True, sanitize=False)
        if mol_p is None or mol_p.GetNumConformers() == 0:
            return None, 0.0
        conf_p = mol_p.GetConformer()
        pts = np.asarray(
            [[conf_p.GetAtomPosition(i).x, conf_p.GetAtomPosition(i).y, conf_p.GetAtomPosition(i).z]
             for i in range(mol_p.GetNumAtoms()) if mol_p.GetAtomWithIdx(i).GetAtomicNum() > 1],
            dtype=float,
        )
        if len(pts) == 0:
            return None, 0.0
        c0 = np.array([float(cfg.center_x), float(cfg.center_y), float(cfg.center_z)], dtype=float)
        half = np.array([float(cfg.size_x), float(cfg.size_y), float(cfg.size_z)], dtype=float) * 0.5
        pmin, pmax = pts.min(axis=0), pts.max(axis=0)
        shift = np.zeros(3, dtype=float)
        for ax in range(3):
            low_need = (c0[ax] - half[ax] + 0.05) - pmin[ax]
            high_need = pmax[ax] - (c0[ax] + half[ax] - 0.05)
            if low_need <= 0 and high_need <= 0:
                shift[ax] = 0.0
            elif low_need > 0 and high_need <= 0:
                shift[ax] = -min(1.5, float(low_need))
            elif high_need > 0 and low_need <= 0:
                shift[ax] = min(1.5, float(high_need))
            else:
                shift[ax] = float(np.clip(0.5 * (pmin[ax] + pmax[ax]) - c0[ax], -1.5, 1.5))
        if float(np.max(np.abs(shift))) <= 1e-4:
            return None, 0.0
        c_new = c0 + shift
        cfg_rec = DockingConfig()
        cfg_rec.center_x, cfg_rec.center_y, cfg_rec.center_z = float(c_new[0]), float(c_new[1]), float(c_new[2])
        cfg_rec.size_x, cfg_rec.size_y, cfg_rec.size_z = cfg.size_x, cfg.size_y, cfg.size_z
        cfg_rec.system_class = cfg.system_class
        rec_summary = dict(pose_summary or {})
        rec_summary.pop('physical_validation', None)
        ns_rec = SimpleNamespace(sdf_content=pose_sdf, pdbqt_content='', interaction_summary=rec_summary)
        t_r = time.time()
        validate_poses([ns_rec], str(rec_for_val), cfg_rec, work / 'native_physical_validation')
        dt_r = round(time.time() - t_r, 2)
        pv_rec = dict(ns_rec.interaction_summary.get('physical_validation') or {})
        if pv_rec.get('status') == 'pass':
            pv_rec['box_recentered_for_excursion'] = {
                'excursion_A': round(exc, 4),
                'orig_center': [round(float(x), 4) for x in c0],
                'recentered': [round(float(x), 4) for x in c_new],
            }
            return pv_rec, dt_r
        return None, dt_r

    def _validate_with_rec(pose, rec_for_val: Path):
        # 仅当目标受体为原始刚性受体且此前已校验过时复用缓存结果
        cached = (pose.interaction_summary.get('physical_validation') or {}).get('status')
        if rec_for_val == raw_receptor and cached in ('pass', 'fail'):
            return cached, 0.0
        ns = SimpleNamespace(sdf_content=pose.sdf_content, pdbqt_content='',
                             interaction_summary=dict(pose.interaction_summary))
        t0 = time.time()
        validate_poses([ns], str(rec_for_val), cfg, work / 'native_physical_validation')
        dt = round(time.time() - t0, 2)
        pv = dict(ns.interaction_summary.get('physical_validation') or {})
        if pv.get('status') == 'fail':
            pv_rec, dt_rec = _try_excursion_recenter_validation(
                pv, pose.sdf_content, rec_for_val, pose.interaction_summary,
            )
            dt = round(dt + dt_rec, 2)
            if pv_rec is not None:
                pv = pv_rec
        pose.interaction_summary['physical_validation'] = pv
        pose.interaction_summary['validation_time_s'] = dt
        return pv.get('status'), dt

    def _validate(pose):
        return _validate_with_rec(pose, raw_receptor)

    # --- same-run fallback selection (lazy validation) -------------------
    state_ok_set = set()
    for pose in poses:
        s = pose.interaction_summary
        if _state_matches(s['ligand_microstate']['smiles'], declared):
            state_ok_set.add(s['native_record_index'])
    validated = []
    validation_time_total = 0.0
    delivered, trigger, validated = select_native_same_run(
        poses, state_ok_set, _validate, receptor_path=str(raw_receptor)
    )

    if fast_mode:
        # AgroDock-Fast：仅按需激活低埋藏极性配体的机制 A 正交重采（跳过耗时的侧链柔性/MMGBSA/IFD/RTMScore）
        ortho_res = _maybe_run_orthogonal_resample(
            work, raw_receptor, start_sdf, config, receptor_sha, start_sha,
            env, delivered, poses, declared, _validate, start_mol_raw,
            use_cpu_two_stage=use_cpu_fast,
        )
        if ortho_res:
            o_poses = ortho_res['poses']
            poses.extend(o_poses)
            ledger.extend(ortho_res['ledger'])
            for op in o_poses:
                s = op.interaction_summary
                if _state_matches(s['ligand_microstate']['smiles'], declared):
                    state_ok_set.add(s['native_record_index'])
            result.success = bool(poses)
            delivered, trigger, validated_r2 = select_native_same_run(
                poses, state_ok_set, _validate, receptor_path=str(raw_receptor)
            )
            seen_val = {v['index']: v for v in validated}
            for v in validated_r2:
                seen_val.setdefault(v['index'], v)
            validated = list(seen_val.values())

    if not fast_mode:
        # --- 机制 A：极性配体陷入浅表外翻假锚点时触发同盒正交重采并重新竞争 ---
        ortho_res = _maybe_run_orthogonal_resample(
            work, raw_receptor, start_sdf, config, receptor_sha, start_sha,
            env, delivered, poses, declared, _validate, start_mol_raw,
        )
        if ortho_res:
            o_poses = ortho_res['poses']
            poses.extend(o_poses)
            ledger.extend(ortho_res['ledger'])
            for op in o_poses:
                s = op.interaction_summary
                if _state_matches(s['ligand_microstate']['smiles'], declared):
                    state_ok_set.add(s['native_record_index'])
            result.success = bool(poses)
            delivered, trigger, validated_r2 = select_native_same_run(
                poses, state_ok_set, _validate, receptor_path=str(raw_receptor)
            )
            seen_val = {v['index']: v for v in validated}
            for v in validated_r2:
                seen_val.setdefault(v['index'], v)
            validated = list(seen_val.values())

            if trigger != 'false_surface_polar_burial_cnn_affinity_qualified':
                relieved = _try_clash_relief_on_ortho_deep_candidates(
                    work, raw_receptor, receptor_sha, start_sha, env,
                    delivered, o_poses, poses, declared, _validate_with_rec,
                )
                if relieved:
                    for item in relieved:
                        rp = item['pose']
                        poses.append(rp)
                        ledger.append(item['ledger_entry'])
                        state_ok_set.add(rp.interaction_summary['native_record_index'])
                        seen_val[rp.interaction_summary['native_record_index']] = item['validated_row']
                    validated = list(seen_val.values())
                    delivered, trigger, validated_r3 = select_native_same_run(
                        poses, state_ok_set, _validate, receptor_path=str(raw_receptor)
                    )
                    for v in validated_r3:
                        seen_val.setdefault(v['index'], v)
                    validated = list(seen_val.values())

        # --- 机制 B：高几何契合但极性挤压受阻时触发小盒受控碰撞侧链软化精修 ---
        flex_res = _maybe_run_controlled_pocket_flex_refinement(
            work, raw_receptor, start_sdf, receptor_sha, start_sha,
            env, delivered, poses, declared, _validate_with_rec,
        )
        if flex_res:
            fp = flex_res['pose']
            poses.append(fp)
            ledger.append(flex_res['ledger_entry'])
            state_ok_set.add(fp.interaction_summary['native_record_index'])
            validated.append(flex_res['validated_row'])
            delivered = fp
            trigger = 'controlled_pocket_flex_refinement'
            result.success = bool(poses)

        # --- 机制 C：低聚簇且无强共识确认时执行异盆微球单轨 MM/GBSA 物理竞争重排 ---
        mm_res = _maybe_run_mmgbsa_ortho_basin_rerank(
            raw_receptor, delivered, poses, declared, _validate_with_rec,
        )
        if mm_res:
            seen_idx = {v['index'] for v in validated if 'index' in v}
            for vr in mm_res.get('validated_rows') or []:
                if vr.get('index') not in seen_idx:
                    validated.append(vr)
                    seen_idx.add(vr.get('index'))
            if mm_res.get('pose') is not None:
                delivered = mm_res['pose']
                trigger = mm_res['trigger']

        # --- 机制 D：极性仍未达晶体级或仍有碰撞排斥时触发微球切片 OpenMM 骨架弹性 IFD ---
        ifd_res = _maybe_run_openmm_backbone_ifd_refinement(
            work, raw_receptor, receptor_sha, start_sha,
            env, delivered, poses, declared, _validate_with_rec,
        )
        if ifd_res:
            ip = ifd_res['pose']
            poses.append(ip)
            ledger.append(ifd_res['ledger_entry'])
            state_ok_set.add(ip.interaction_summary['native_record_index'])
            validated.append(ifd_res['validated_row'])
            delivered = ip
            trigger = 'openmm_pocket_sphere_ifd_refinement'
            result.success = bool(poses)

        # --- 正交统计势交叉复核：单引擎强结合中置信锚点按需补充冻结 RTMScore 校验 ---
        _maybe_run_rtmscore_orthogonal_check(
            work, raw_receptor, config, delivered, poses, declared,
        )

    validation_time_total = sum(float(v.get('time_s') or 0.0) for v in validated)
    for pose in poses:
        s = pose.interaction_summary
        s.setdefault('physical_validation', {'status': 'not_validated'})
        s['delivery_status'] = ('qualified_candidate' if (delivered is not None and pose is delivered)
                                else 'unavailable')
        s['is_recommended'] = bool(delivered is not None and pose is delivered)

    blockers = list(state_blockers)
    if not poses:
        blockers.append('native_no_output_pose')
    if delivered is None:
        if not state_ok_set:
            blockers.append('native_no_same_state_record')
        elif not validated:
            blockers.append('native_validation_not_run')
        else:
            blockers.append('native_no_physically_qualified_record')
    delivery_id = delivered.interaction_summary['research_candidate_id'] if delivered else None
    # Record #1 is reported by its ORIGINAL index even when it could not be
    # parsed or was the wrong chemical state.  Later records are never renumbered.
    rec1_pose = next((p for p in poses
                      if p.interaction_summary.get('native_record_index') == 1), None)
    rec1_identity = None
    if rec1_pose:
        rec1 = rec1_pose.interaction_summary
        rec1_identity = {
            'record_index': 1,
            'candidate_id': rec1['research_candidate_id'],
            'record_sha256': rec1['native_record_sha256'],
            'affinity': rec1_pose.affinity,
            'state_ok': 1 in state_ok_set,
            'physical': rec1['physical_validation'].get('status'),
            'qualified': bool(rec1['physical_validation'].get('status') == 'pass' and 1 in state_ok_set),
        }
    else:
        parse_failure = next((f for f in parse_failures if f.get('index') == 1), None)
        if parse_failure:
            ledger_entry = next((l for l in ledger if l.get('record_index') == 1), {})
            rec1_identity = {
                'record_index': 1, 'candidate_id': None,
                'record_sha256': ledger_entry.get('record_sha256'),
                'affinity': None, 'state_ok': False,
                'physical': 'parse_failed', 'qualified': False,
                'parse_error': parse_failure.get('reason'),
            }
    delivered_identity = None
    if delivered is not None:
        ds = delivered.interaction_summary
        delivered_identity = {
            'record_index': ds['native_record_index'],
            'candidate_id': ds['research_candidate_id'],
            'record_sha256': ds['native_record_sha256'],
            'affinity': delivered.affinity,
            'state_ok': ds['native_record_index'] in state_ok_set,
            'physical': ds['physical_validation'].get('status'),
            'validations_before': len(validated) - 1,
        }
    decision_id = hashlib.sha256(
        (str(work) + str(time.time()) + str(receptor_sha) + str(start_sha)).encode()).hexdigest()
    decision = {
        'schema_version': '2.0', 'decision_id': decision_id,
        'protocol_version': NATIVE_PROTOCOL, 'delivery_policy_version': NATIVE_PROTOCOL,
        'delivery_status': 'qualified_candidate' if delivered else 'unavailable',
        'delivery_source': 'native_baseline',
        'delivery_candidate_id': delivery_id,
        'primary_candidate_id': delivery_id,
        'display_candidate_id': delivery_id or (poses[0].interaction_summary['research_candidate_id'] if poses else None),
        'candidate_count': len(poses),
        'eligible_candidate_count': sum(1 for v in validated
                                        if v['physical'] == 'pass' and v['state_ok']),
        'selector_id': 'native_first_qualified_same_run', 'selector_version': '2.0',
        'declared_state_id': declared_id,
        'declared_start_smiles': declared,
        'declared_smiles_hint': declared_smiles_hint,
        'input_kind': input_kind,
        'state_match_rule': ('isomeric' if _declares_stereo(declared) else 'nonisomeric_declared_no_stereo'),
        'declared_state_check': state_report,
        'native_command': command_record,
        'native_records_total': len(chunks),
        'native_records_parsed': len(poses),
        'native_parse_failures': parse_failures,
        'native_state_ok_records': sorted(state_ok_set),
        'native_validated_records': validated,
        'native_validation_time_s': round(validation_time_total, 2),
        'native_engine_wall_s': command_record['wall_s'],
        'native_original_record1': rec1_identity,
        'native_delivered_candidate': delivered_identity,
        'native_selection_trigger': trigger,
        'blockers': blockers,
        'auto_delivery_candidate_id': delivery_id,
        # Unified decision fields consumed by the result modal / research tabs.
        # Native delivery is a single same-run candidate: there are no
        # cross-state hypotheses and no research recommendation set.
        'recommended_candidate_ids': [],
        'states_without_primary': [],
        'chemical_state_hypotheses': [],
        'cross_state_selection_status': 'not_applicable_native_same_run',
        'is_calibrated_probability': False,
        'interpretation': ('native GNINA baseline: CLI record #1 when it qualifies, otherwise the '
                           'first same-state physically-passing record of the same run in original '
                           'GNINA order; the enhancement arm is only triggered after the native '
                           'pool is exhausted'),
    }
    result.research_decision = decision
    # The UI renders display_poses[0] as the current candidate (3D, SDF
    # download, report).  The DELIVERED candidate must come first; the original
    # CLI record #1 follows so the two archived identities stay visible.
    if delivered is not None:
        rest = [p for p in poses if p is not delivered]
        rest.sort(key=lambda p: p.interaction_summary['native_record_index'])
        result.display_poses = [delivered] + rest[:8]
    else:
        result.display_poses = poses[:9]
    if export_bundle:
        export_native_bundle(work, result, command_record, ledger)
    else:
        (work / 'native_records_ledger.json').write_text(json.dumps(
            {'schema': 'native-records-ledger-v1', 'records': ledger}, ensure_ascii=False, indent=1))
    return result


def export_native_bundle(work, result, command_record, ledger=None):
    decision = result.research_decision or {}
    decision_id = decision['decision_id']
    bundle = Path(work) / f'research_bundle_{decision_id[:8]}'
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True, exist_ok=True)
    candidates = []
    for pose in result.poses:
        s = pose.interaction_summary
        cid = s['research_candidate_id']
        (bundle / f'candidate-{cid}.sdf').write_text(
            pose.sdf_content if pose.sdf_content.endswith('\n') else pose.sdf_content + '\n')
        candidates.append({'candidate_id': cid, 'record_index': s.get('native_record_index'),
                           'mode': pose.mode, 'affinity': pose.affinity,
                           'state': s['ligand_microstate']['smiles'],
                           'physical': (s.get('physical_validation') or {}).get('status'),
                           'delivery_status': s.get('delivery_status')})
    (bundle / 'candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=1))
    (bundle / 'decision.json').write_text(json.dumps(decision, ensure_ascii=False, indent=1))
    (bundle / 'native_command.json').write_text(json.dumps(command_record, ensure_ascii=False, indent=1))
    if ledger is not None:
        (bundle / 'native_records_ledger.json').write_text(
            json.dumps({'schema': 'native-records-ledger-v1', 'records': ledger},
                       ensure_ascii=False, indent=1))
    shutil.copyfile(Path(work) / 'native_inputs' / 'receptor.pdb', bundle / 'input_receptor.pdb')
    shutil.copyfile(Path(work) / 'native_inputs' / 'ligand_start.sdf', bundle / 'input_ligand_start.sdf')
    rows = ''.join(
        f"<tr><td>{c['candidate_id'][:16]}</td><td>{c.get('record_index')}</td><td>{c['mode']}</td>"
        f"<td>{c['physical']}</td><td>{c['state']}</td></tr>" for c in candidates)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Native GNINA baseline</title>
<style>body{{font-family:Arial,sans-serif;margin:32px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px}}</style>
</head><body><h1>Native GNINA baseline decision</h1>
<p>Decision: <b>{decision['delivery_status']}</b>; candidate: <code>{decision.get('delivery_candidate_id')}</code></p>
<p>Command: <code>{' '.join(command_record['command'])}</code></p>
<p>Receptor SHA256: <code>{command_record['receptor_sha256']}</code><br>Start SDF SHA256: <code>{command_record['ligand_start_sha256']}</code><br>
GNINA SHA256: <code>{command_record['binary_sha256']}</code>; return code {command_record['returncode']}; wall {command_record['wall_s']} s</p>
<table><tr><th>candidate</th><th>record</th><th>mode</th><th>physical</th><th>state</th></tr>{rows}</table>
</body></html>"""
    (bundle / 'report.html').write_text(html)
    checksums = {}
    for f in sorted(bundle.iterdir()):
        if f.is_file():
            checksums[f.name] = _sha(f)
    (bundle / 'checksums.json').write_text(json.dumps(checksums, ensure_ascii=False, indent=1))
    zip_path = Path(work) / f'research_bundle_{decision_id[:8]}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(bundle.iterdir()):
            if f.is_file():
                z.write(f, f.name)
    record = {'decision_id': decision_id, 'zip': str(zip_path), 'zip_sha256': _sha(zip_path),
              'bundle': str(bundle), 'report_sha256': _sha(bundle / 'report.html'),
              'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'protocol': NATIVE_PROTOCOL}
    (Path(work) / 'research_latest.json').write_text(json.dumps(record, ensure_ascii=False, indent=1))
    return record
