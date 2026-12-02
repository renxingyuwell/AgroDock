"""R106: cold auxiliary site proposal.

Runs on the two-seed full-rank DiffDock output before the second GNINA call.
It builds contact/centroid clusters, keeps only clusters reproducible in both
seeds with a stable centre, real receptor contacts, and searchable heavy atoms,
and returns one direct search centre or a P2Rank box to reuse.  A single
ambiguous or competing proposal abstains; the caller then keeps the fixed
P2Rank plan.  No reference, case name or known answer is read here.
"""
from __future__ import annotations

import itertools
import statistics
from pathlib import Path

RULE_ID = 'r106-cold-site-v1'
CENTROID_LINK_A = 4.0          # same-pocket conformers merge at <=4 A
STABILITY_A = 2.5              # max member-centroid distance to cluster centre
CONTACT_CUTOFF_A = 4.5
CONTACT_JACCARD_MIN = 0.30
BOX_SIZE_A = 26.0
BOX_MARGIN_A = 0.0
NEW_SITE_MIN_A = 8.0           # distance from the p1 centre
REUSE_P2RANK_A = 5.0
MIN_POSES = 3
MIN_CONTACTS = 3


def _centroid(mol):
    conf = mol.GetConformer()
    pts = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    return (sum(p.x for p in pts) / len(pts),
            sum(p.y for p in pts) / len(pts),
            sum(p.z for p in pts) / len(pts))


def _lig_pts(mol):
    conf = mol.GetConformer()
    return [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
             conf.GetAtomPosition(i).z) for i in range(mol.GetNumAtoms())]


def load_receptor_residues(receptor_path):
    """Return {residue_key: [atom xyz, ...]} keeping every atom."""
    residues = {}
    for line in Path(receptor_path).read_text(errors='replace').splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        chain = line[21].strip() or '_'
        resseq = line[22:26].strip()
        icode = line[26].strip()
        key = f'{chain}:{resseq}{icode}'
        residues.setdefault(key, []).append((x, y, z))
    return residues


def _contacts(pts, residues):
    out = set()
    for key, atoms in residues.items():
        for (lx, ly, lz) in pts:
            for (ax, ay, az) in atoms:
                if (lx - ax) ** 2 + (ly - ay) ** 2 + (lz - az) ** 2 <= CONTACT_CUTOFF_A ** 2:
                    out.add(key)
                    break
            if key in out:
                break
    return out


def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def _cluster(items):
    """Single-linkage on pose centroids."""
    clusters = []
    for it in items:
        placed = False
        for cl in clusters:
            if any(_dist(it['centroid'], m['centroid']) <= CENTROID_LINK_A for m in cl):
                cl.append(it)
                placed = True
                break
        if not placed:
            clusters.append([it])
    return clusters


def _axis_fit(mol, center):
    half = BOX_SIZE_A / 2.0 - BOX_MARGIN_A
    worst = 0.0
    for (x, y, z) in _lig_pts(mol):
        worst = max(worst, abs(x - center[0]), abs(y - center[1]), abs(z - center[2]))
    return worst <= half, round(worst, 3)


def _cluster_summary(cl, receptor_residues, p1_center, p2rank_pockets):
    centroids = [i['centroid'] for i in cl]
    center = tuple(statistics.median(p[c] for p in centroids) for c in range(3))
    spread = max(_dist(c, center) for c in centroids)
    seeds = sorted({i['seed'] for i in cl})
    contacts = [i['contacts'] for i in cl]
    jaccards = []
    for a, b in itertools.combinations(contacts, 2):
        union = a | b
        jaccards.append(len(a & b) / len(union) if union else 0.0)
    min_j = min(jaccards) if jaccards else 0.0
    fits = [_axis_fit(i['mol'], center) for i in cl]
    fit_ok = sum(1 for ok, _ in fits if ok)
    dist_p1 = _dist(center, p1_center)
    reuse = None
    for p in p2rank_pockets:
        try:
            rank = int(p.get('rank'))
        except (TypeError, ValueError):
            continue
        if rank < 2:
            continue
        d = _dist(center, p['center'])
        if d <= REUSE_P2RANK_A and (reuse is None or d < reuse['distance']):
            reuse = {'rank': rank, 'distance': round(d, 3), 'center': p['center']}
    reasons = []
    if len(cl) < MIN_POSES:
        reasons.append('few_poses')
    if seeds != ['1701', '2718']:
        reasons.append('not_two_seed')
    if spread > STABILITY_A:
        reasons.append('unstable_centre')
    if min(len(c) for c in contacts) < MIN_CONTACTS:
        reasons.append('few_contacts')
    if min_j < CONTACT_JACCARD_MIN:
        reasons.append('contact_disagreement')
    if fit_ok < len(cl):
        reasons.append('outside_box')
    if dist_p1 <= NEW_SITE_MIN_A:
        reasons.append('same_as_p1')
    reliable = not reasons
    return {
        'center': [round(x, 4) for x in center],
        'n_poses': len(cl),
        'seeds': seeds,
        'n_per_seed': {s: sum(1 for i in cl if i['seed'] == s) for s in seeds},
        'centroid_spread_A': round(spread, 3),
        'min_contact_jaccard': round(min_j, 3),
        'contact_union': sorted(set().union(*contacts)) if contacts else [],
        'box_fit_poses': fit_ok,
        'box_worst_axis_A': max(w for _, w in fits) if fits else None,
        'distance_to_p1_A': round(dist_p1, 3),
        'p2rank_reuse': reuse,
        'reliable': reliable,
        'excluded_reasons': reasons,
    }


def propose_site(aux_mols, pockets, receptor_path, box_size=26.0, allow_same_pocket=False):
    """Return {'action': direct|reuse_p2rank|abstain, ...} with evidence."""
    global BOX_SIZE_A
    BOX_SIZE_A = float(box_size)
    p1_center = tuple(float(x) for x in pockets[0]['center'])
    residues = load_receptor_residues(receptor_path)
    items = []
    for seed, mols in (aux_mols or {}).items():
        for mol in mols:
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            pts = _lig_pts(mol)
            items.append({
                'seed': str(seed),
                'mol': mol,
                'centroid': _centroid(mol),
                'contacts': _contacts(pts, residues),
            })
    if not items:
        return {'action': 'abstain', 'reason': 'no_auxiliary_poses',
                'rule_id': RULE_ID, 'clusters': []}
    clusters = _cluster(items)
    summaries = [_cluster_summary(cl, residues, p1_center, pockets[1:])
                 for cl in clusters]
    reliable = [s for s in summaries if s['reliable']]
    same_pocket = [s for s in summaries
                   if s.get('excluded_reasons') == ['same_as_p1']]
    base = {
        'rule_id': RULE_ID,
        'n_poses': len(items),
        'p1_center': list(p1_center),
        'clusters': summaries,
        'n_clusters': len(summaries),
        'n_reliable_new_sites': len(reliable),
    }
    if len(reliable) == 1:
        s = reliable[0]
        if s['p2rank_reuse']:
            base.update({'action': 'reuse_p2rank',
                         'second_rank': s['p2rank_reuse']['rank'],
                         'center': s['p2rank_reuse']['center'],
                         'reason': 'unique_reliable_site_matches_p2rank',
                         'chosen_cluster': s})
        else:
            base.update({'action': 'direct', 'center': s['center'],
                         'reason': 'unique_reliable_new_site',
                         'chosen_cluster': s})
        return base
    if len(reliable) > 1:
        base.update({'action': 'abstain', 'reason': 'competing_reliable_sites'})
        return base
    if allow_same_pocket and len(same_pocket) == 1:
        s = same_pocket[0]
        base.update({'action': 'same_pocket_recenter', 'center': s['center'],
                     'reason': 'unique_reliable_same_pocket_cluster',
                     'chosen_cluster': s})
        return base
    base.update({'action': 'abstain', 'reason': 'no_reliable_new_site'})
    return base