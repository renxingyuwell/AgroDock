"""R116: automatic admission with a single protected paired selector (v3).

Promotion tree (frozen):
1. No qualified native candidate -> gap-fill promote the unique two-seed
   physics-passing family (R112 v2 semantics, unchanged).
2. Qualified native anchor exists -> the anchor is replaced ONLY when a
   two-seed family triggers the protected selector:
     a) cross-site: family centroid >= 8 A from the anchor's search box centre;
     b) same-site: fixed-pose GNINA --score_only CNN(representative) >
        CNN(anchor) on the same receptor and the actual poses.
   Otherwise the anchor is kept and the aux family is materialized as a
   clickable, physics-labeled alternative.
Every representative must itself own a <=2.0 A cross-seed partner (support pair
bound to the published candidate).  Validation is bound to the published bytes;
cache keys include candidate-list hash, anchor id/qualification, declared state,
site rule, validation runtime, anchor box and the policy id.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.services.docking_publication import write_json_atomically
from app.services.site_proposal import CENTROID_LINK_A

RULE_ID = 'r116-aux-selector-v3'
BOX_SIZE_A = 26.0
ORIENT_MAX_FAMILY = 2.0
NEW_SITE_MIN_A = 8.0
CONF_RE = re.compile(r'confidence(-?\d+\.?\d*)')
RANK_RE = re.compile(r'rank(\d+)')


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _centroid(mol):
    conf = mol.GetConformer()
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
            conf.GetAtomPosition(i).z) for i in range(mol.GetNumAtoms())]
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n)


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _aux_entries(work_dir, aux_dir=None):
    root = Path(aux_dir) if aux_dir else Path(work_dir) / 'aux_exec'
    if not root.is_dir():
        return {}
    out = {}
    for seed_dir in sorted(root.glob('seed*')):
        complex_dir = seed_dir / 'complex_0'
        if not complex_dir.is_dir():
            continue
        entries = []
        for p in sorted(complex_dir.glob('*.sdf')):
            m = CONF_RE.search(p.stem)
            rm = RANK_RE.match(p.stem)
            entries.append({'path': str(p), 'seed': seed_dir.name,
                            'rank': int(rm.group(1)) if rm else None,
                            'confidence': float(m.group(1)) if m else None,
                            'sha256': _sha_bytes(p.read_bytes())})
        if entries:
            out[seed_dir.name] = entries
    return out


def _candidate_list_hash(entries):
    parts = []
    for seed in sorted(entries):
        for e in sorted(entries[seed], key=lambda x: (x.get('rank') or 0, x['path'])):
            parts.append(f"{seed}:{e['rank']}:{e['sha256']}")
    return _sha_text('|'.join(parts))


def _rmsd_heavy(mol_a, mol_b):
    """Graph-mapped symmetry/stereo-aware heavy-atom RMSD (receptor frame)."""
    from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols
    res = receptor_frame_rmsd_mols(mol_a, mol_b, allow_mcs=False,
                                   use_chirality=True)
    return res.rmsd if res is not None else None


def _score_only_metrics(receptor_path, sdf_block, workdir):
    """Fixed-pose GNINA --score_only --scoring vinardo metrics for one pose block."""
    import os as _os
    import subprocess as _sp
    import tempfile as _tf
    bin_path = _os.environ.get('AGRODOCK_GNINA_BIN', '/usr/local/bin/gnina')
    out = {'cnn_score': None, 'affinity': None, 'cnn_affinity': None}
    try:
        Path(workdir).mkdir(parents=True, exist_ok=True)
        with _tf.TemporaryDirectory(dir=str(workdir)) as tmpd:
            p = Path(tmpd) / 'pose.sdf'
            p.write_text(sdf_block)
            r = _sp.run([bin_path, '--receptor', str(receptor_path), '--ligand', str(p),
                         '--score_only', '--autobox_ligand', str(p), '--scoring', 'vinardo', '--no_gpu'],
                        capture_output=True, text=True, timeout=300)
        text = (r.stdout or '') + '\n' + (r.stderr or '')
        m_aff = re.search(r'Affinity:\s*(-?\d+(?:\.\d+)?)', text)
        m_cnn = re.search(r'CNNscore:\s*(-?\d+(?:\.\d+)?)', text)
        m_ca = re.search(r'CNNaffinity:\s*(-?\d+(?:\.\d+)?)', text)
        if m_aff:
            out['affinity'] = float(m_aff.group(1))
        if m_cnn:
            out['cnn_score'] = float(m_cnn.group(1))
        if m_ca:
            out['cnn_affinity'] = float(m_ca.group(1))
    except Exception:
        pass
    return out


def _score_only_cnn(receptor_path, sdf_block, workdir):
    """Fixed-pose GNINA --score_only CNNscore for one pose block."""
    return _score_only_metrics(receptor_path, sdf_block, workdir).get('cnn_score')


def auto_admit(results, work_dir, receptor_path, start_sdf, validate_fn,
               declared_smiles, formal_delivered, native_anchor_id=None,
               aux_dir=None, site_rule_id=None, validation_runtime=None,
               anchor_sdf_block=None, anchor_box_center=None):
    """Run the frozen v3 admission/selector; returns (pose_entry_or_None, receipt)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    receptor_path = Path(receptor_path)
    receptor_sha = _sha_bytes(receptor_path.read_bytes())
    lig_sha = _sha_bytes(Path(start_sdf).read_bytes())

    entries = _aux_entries(work_dir, aux_dir)
    cand_hash = _candidate_list_hash(entries)
    cache_key = {'rule_id': RULE_ID, 'receptor_sha256': receptor_sha,
                 'ligand_sha256': lig_sha, 'declared_smiles': declared_smiles,
                 'formal_delivered_native': bool(formal_delivered),
                 'native_anchor_id': native_anchor_id,
                 'native_anchor_qualified': bool(formal_delivered),
                 'candidate_list_hash': cand_hash,
                 'site_rule_id': site_rule_id,
                 'validation_runtime': validation_runtime,
                 'anchor_box_center': anchor_box_center}
    receipt = dict(cache_key)
    cache_path = Path(work_dir) / 'aux_auto_admission.json'
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text())
            if all(cached.get(k) == v for k, v in cache_key.items()):
                return cached.get('pose_entry'), cached
        except (OSError, ValueError):
            pass

    receipt['aux_seed_files'] = {s: len(v) for s, v in entries.items()}
    if len(entries) < 2:
        receipt.update({'action': 'abstain', 'reason': 'aux_seeds_missing'})
        write_json_atomically(cache_path, receipt)
        return None, receipt

    poses = []
    for seed, files in sorted(entries.items()):
        for e in files:
            m = Chem.MolFromMolFile(e['path'], removeHs=True, sanitize=True)
            if m is None:
                continue
            state = Chem.MolToSmiles(m)
            poses.append({'seed': seed, 'rank': e['rank'], 'confidence': e['confidence'],
                          'source_sdf_sha256': e['sha256'], 'mol': m, 'state': state,
                          'state_ok': state == declared_smiles,
                          'sdf_block': Chem.MolToMolBlock(m)})
    receipt['aux_poses_parsed'] = len(poses)
    if not poses:
        receipt.update({'action': 'abstain', 'reason': 'aux_unparsable'})
        write_json_atomically(cache_path, receipt)
        return None, receipt

    items = [{'p': _centroid(x['mol']), 'x': x} for x in poses]
    clusters = []
    for it in items:
        for cl in clusters:
            if _dist(it['p'], cl[0]['p']) <= CENTROID_LINK_A:
                cl.append(it)
                break
        else:
            clusters.append([it])
    families = []
    for cl in clusters:
        seeds = {it['x']['seed'] for it in cl}
        states = {it['x']['state'] for it in cl}
        c = (sum(it['p'][0] for it in cl) / len(cl),
             sum(it['p'][1] for it in cl) / len(cl),
             sum(it['p'][2] for it in cl) / len(cl))
        families.append({'members': cl, 'seeds': sorted(seeds),
                         'state_consistent': len(states) == 1,
                         'centroid': c,
                         'state': states.pop() if len(states) == 1 else None})
    receipt['n_site_families'] = len(families)
    eligible = [f for f in families
                if len(f['seeds']) >= 2 and f['state_consistent']
                and f['state'] == declared_smiles]
    receipt['n_eligible_families'] = len(eligible)

    def check_family(f):
        from types import SimpleNamespace
        c = f['centroid']
        cfg = SimpleNamespace(center_x=c[0], center_y=c[1], center_z=c[2],
                              size_x=BOX_SIZE_A, size_y=BOX_SIZE_A, size_z=BOX_SIZE_A,
                              system_class='noncovalent_small_molecule')
        checked = []
        for it in f['members']:
            x = it['x']
            if x.get('physical') in ('pass', 'fail'):
                checked.append(x)
                continue
            block = x['sdf_block']
            po = SimpleNamespace(sdf_content=block, pdbqt_content='',
                                 interaction_summary={'ligand_microstate': {'smiles': declared_smiles}})
            try:
                validate_fn(po, str(receptor_path), cfg,
                            Path(work_dir) / 'aux_admission_physical')
                pv = (po.interaction_summary or {}).get('physical_validation') or {}
                x['physical'] = pv.get('status')
            except Exception as exc:
                x['physical'] = f'validator_error:{str(exc)[:80]}'
            x['published_sdf_sha256'] = _sha_text(block)
            checked.append(x)
        f['checked'] = checked
        passing = [x for x in checked if x['physical'] == 'pass' and x['state_ok']]
        seeds_pass = {}
        for x in passing:
            seeds_pass.setdefault(x['seed'], []).append(x)
        f['pass_members'] = passing
        f['seeds_passed'] = sorted(seeds_pass)
        f['all_seeds_pass'] = len(seeds_pass) >= 2
        # bind each candidate to its own cross-seed partner (<=2.0 A)
        for x in passing:
            partner_best = None
            for y in passing:
                if y['seed'] == x['seed']:
                    continue
                d = _rmsd_heavy(x['mol'], y['mol'])
                if d is not None and (partner_best is None or d < partner_best):
                    partner_best = d
            x['partner_best'] = partner_best
        f['supported_members'] = [x for x in passing
                                  if x.get('partner_best') is not None
                                  and x['partner_best'] <= ORIENT_MAX_FAMILY]
        return f

    def build_pose(x, role, reason=None):
        aux_cid = f"aux-{x['source_sdf_sha256'][:12]}"
        info = {
            'research_candidate_id': aux_cid,
            'pocket_id': 'aux_two_seed',
            'site_role': role,
            'ligand_microstate': {'smiles': declared_smiles},
            'physical_validation': {'status': x['physical'], 'rule': RULE_ID,
                                    'published_sdf_sha256': x.get('published_sdf_sha256'),
                                    'site_centroid': None},
            'paired_receptor_sha256': receptor_sha,
            'native_baseline': True,
            'aux_auto_admission': {
                'rule_id': RULE_ID,
                'candidate_id': aux_cid,
                'source': f"task_aux_exec/{x['seed']}/rank{x['rank']}",
                'seed': x['seed'], 'rank': x['rank'],
                'confidence': x.get('confidence'),
                'source_sdf_sha256': x['source_sdf_sha256'],
                'published_sdf_sha256': x.get('published_sdf_sha256'),
                'partner_cross_seed_rmsd': round(x.get('partner_best') or 0, 4),
                'role': role,
                'decision_reason': reason,
                'parent': 'diffdock_two_seed_aux_exec',
            },
        }
        if x.get('cnn_pose_score') is not None:
            info['cnn_pose_score'] = x.get('cnn_pose_score')
        if x.get('cnn_affinity') is not None:
            info['cnn_affinity'] = x.get('cnn_affinity')
        return {'mode': 1, 'affinity': x.get('gnina_affinity'),
                'rmsd_lb': 0.0, 'rmsd_ub': 0.0,
                'sdf_content': x['sdf_block'], 'pdbqt_content': '',
                'interaction_summary': info}

    # Keep-native branch: qualified anchor preserved unless the selector fires.
    if formal_delivered:
        candidates = []
        best_fam = None
        for f in eligible:
            check_family(f)
            if f.get('supported_members'):
                candidates.append(f)
            if best_fam is None or len(f.get('seeds_passed', [])) > len(best_fam.get('seeds_passed', [])):
                best_fam = f
        trigger = None
        chosen = None
        trigger_detail = {}
        for f in candidates:
            rep = sorted(f['supported_members'],
                         key=lambda x: (round(x.get('partner_best') or 99, 6),
                                        round(_dist(_centroid(x['mol']), f['centroid']), 6),
                                        -(x.get('confidence') if x.get('confidence') is not None else -9e9),
                                        0 if x['seed'] == 'seed1701' else 1,
                                        x.get('rank') or 99))[0]
            delta_box = (_dist(f['centroid'], anchor_box_center)
                         if anchor_box_center is not None else None)
            if delta_box is not None and delta_box >= NEW_SITE_MIN_A:
                trigger, chosen = 'cross_site', rep
                trigger_detail = {'delta_to_anchor_box': round(delta_box, 2)}
                break
            if delta_box is not None and delta_box < NEW_SITE_MIN_A and anchor_sdf_block:
                m_anchor = _score_only_metrics(receptor_path, anchor_sdf_block, work_dir)
                c_anchor = m_anchor.get('cnn_score')
                best_same_site_rep = rep
                best_m_rep = None
                for cand_m in f['supported_members']:
                    m_cand = _score_only_metrics(receptor_path, cand_m['sdf_block'], work_dir)
                    if m_cand.get('affinity') is not None:
                        cand_m['gnina_affinity'] = m_cand['affinity']
                    if m_cand.get('cnn_score') is not None:
                        cand_m['cnn_pose_score'] = m_cand['cnn_score']
                    if m_cand.get('cnn_affinity') is not None:
                        cand_m['cnn_affinity'] = m_cand['cnn_affinity']
                    if best_m_rep is None or (
                        (m_cand.get('cnn_score') if m_cand.get('cnn_score') is not None else -9e9)
                        > (best_m_rep.get('cnn_score') if best_m_rep.get('cnn_score') is not None else -9e9)
                    ):
                        best_m_rep = m_cand
                        best_same_site_rep = cand_m
                rep = best_same_site_rep
                m_rep = best_m_rep or _score_only_metrics(receptor_path, rep['sdf_block'], work_dir)
                c_rep = m_rep.get('cnn_score')
                trigger_detail = {'delta_to_anchor_box': round(delta_box, 2),
                                  'anchor_cnn': c_anchor, 'rep_cnn': c_rep}
                if c_anchor is not None and c_rep is not None and c_rep > c_anchor:
                    trigger, chosen = 'same_site_cnn', rep
                    break
        if trigger and chosen is not None:
            pose_entry = build_pose(chosen, 'formal_aux_selector',
                                    reason=f'selector_v3_{trigger}')
            pose_entry['interaction_summary']['physical_validation']['site_centroid'] =                 [round(v, 3) for v in next(f['centroid'] for f in candidates
                                           if chosen in f['supported_members'])]
            receipt.update({'action': 'promote_aux',
                            'reason': f'selector_v3_{trigger}',
                            'trigger': trigger, 'trigger_detail': trigger_detail,
                            'chosen': {'candidate_id': pose_entry['interaction_summary']['research_candidate_id'],
                                       'seed': chosen['seed'], 'rank': chosen['rank'],
                                       'source_sdf_sha256': chosen['source_sdf_sha256'],
                                       'partner_cross_seed_rmsd': chosen.get('partner_best'),
                                       'physical': chosen['physical']},
                            'pose_entry': pose_entry})
            write_json_atomically(cache_path, receipt)
            return pose_entry, receipt
        # keep anchor + best alternative
        alt_entry = None
        if best_fam is not None and best_fam.get('supported_members'):
            rep = sorted(best_fam['supported_members'],
                         key=lambda x: (round(x.get('partner_best') or 99, 6),
                                        round(_dist(_centroid(x['mol']), best_fam['centroid']), 6),
                                        0 if x['seed'] == 'seed1701' else 1,
                                        x.get('rank') or 99))[0]
            alt_entry = build_pose(rep, 'alternative_aux_auto',
                                   reason='anchor_kept_selector_not_triggered')
        receipt.update({'action': 'keep_native_anchor',
                        'reason': 'selector_v3_not_triggered' if candidates else 'no_supported_family',
                        'trigger_detail': trigger_detail,
                        'aux_alternative': True,
                        'alternative_families': [
                            {'centroid': [round(v, 3) for v in f['centroid']],
                             'members': len(f['members']), 'seeds': f['seeds'],
                             'seeds_passed': f.get('seeds_passed', [])} for f in eligible],
                        'alternative_pose_entry': alt_entry})
        write_json_atomically(cache_path, receipt)
        return None, receipt

    # Gap-fill branch (no qualified native): unique two-seed family promotes.
    if not eligible:
        receipt.update({'action': 'abstain', 'reason': 'aux_no_two_seed_state_consistent_family'})
        write_json_atomically(cache_path, receipt)
        return None, receipt
    for f in eligible:
        check_family(f)
    passing_fams = [f for f in eligible if f.get('all_seeds_pass')]
    passing_fams = [f for f in passing_fams if f.get('supported_members')]
    receipt['families_physically_qualified'] = len(passing_fams)
    if len(passing_fams) != 1:
        receipt.update({'action': 'abstain',
                        'reason': ('aux_family_ambiguous' if len(passing_fams) > 1
                                   else 'aux_no_family_physically_qualified'),
                        'family_report': [
                            {'centroid': [round(v, 3) for v in f['centroid']],
                             'seeds_passed': f.get('seeds_passed', []),
                             'all_seeds_pass': f.get('all_seeds_pass', False),
                             'supported_members': len(f.get('supported_members', []))}
                            for f in eligible]})
        write_json_atomically(cache_path, receipt)
        return None, receipt
    fam = passing_fams[0]
    rep = sorted(fam['supported_members'],
                 key=lambda x: (round(x.get('partner_best') or 99, 6),
                                round(_dist(_centroid(x['mol']), fam['centroid']), 6),
                                -(x.get('confidence') if x.get('confidence') is not None else -9e9),
                                0 if x['seed'] == 'seed1701' else 1,
                                x.get('rank') or 99))[0]
    pose_entry = build_pose(rep, 'formal_aux_auto', reason='aux_gap_fill_two_seed_qualified')
    pose_entry['interaction_summary']['physical_validation']['site_centroid'] =         [round(v, 3) for v in fam['centroid']]
    receipt.update({'action': 'promote_aux', 'reason': 'aux_gap_fill_two_seed_qualified',
                    'chosen': {'candidate_id': pose_entry['interaction_summary']['research_candidate_id'],
                               'seed': rep['seed'], 'rank': rep['rank'],
                               'source_sdf_sha256': rep['source_sdf_sha256'],
                               'published_sdf_sha256': rep.get('published_sdf_sha256'),
                               'partner_cross_seed_rmsd': rep.get('partner_best'),
                               'physical': rep['physical']},
                    'pose_entry': pose_entry})
    write_json_atomically(cache_path, receipt)
    return pose_entry, receipt
