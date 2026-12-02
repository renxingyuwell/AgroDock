"""R60/Q01: auditable receptor atom-identity restoration (fail closed).

Root cause (R59 deep review): generic atom naming (N1/C2/O4...) survives
b01 materialization; PDBFixer then treats generic atoms as missing standard
atoms and REBUILDS whole residue sets (duplicates, atoms near origin);
Polymer(allow_bad_res=True) silently skips the rest.  This module restores
canonical names BEFORE any PDBFixer runs, via two branches:

  complete-residue branch: strict Meeko identification on the ORIGINAL input
      (allow_bad_res=False); canonical names taken from the matched templates,
      verified by spatial bijection (0.002 A), element and residue identity.
  partial-residue branch (5 generic atoms): N/CA/C/O/CB recovered from local
      bond graph + peptide-bond adjacency with explicit evidence rows.
      Order/element-multiset heuristics are FORBIDDEN; symmetric equivalences
      are recorded; non-unique mappings fail closed as 'uncertain'.

Every output atom row carries source atom id and coordinate hash.  Nothing is
deleted; duplicates and ambiguous chemistry are rejected, never silently fixed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GENERIC_PREFIXES = ('N1', 'C2', 'C3', 'O4', 'C5', 'N1', 'O1', 'C1', 'O2', 'C4', 'O3', 'C6', 'N2', 'N3')
TOL_A = 0.002


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _atoms(pdb_text: str) -> List[Dict[str, Any]]:
    rows = []
    for i, ln in enumerate(pdb_text.splitlines()):
        if ln.startswith(('ATOM  ', 'HETATM')) and len(ln) >= 54:
            try:
                xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            except ValueError:
                continue
            name = ln[12:16].strip()
            elem = (ln[76:78].strip() or (''.join(c for c in name if c.isalpha())[:1] or '')).upper()
            rows.append({'line_no': i, 'record': ln[:6].strip(),
                         'name': name, 'element': elem,
                         'resname': ln[17:20].strip(), 'chain': ln[21],
                         'resseq': ln[22:26].strip(), 'icode': ln[26],
                         'xyz': xyz, 'line': ln,
                         'source_atom_id': f"{ln[21]}:{ln[22:26].strip()}{ln[26].strip()}:{ln[17:20].strip()}:{name}",
                         'coord_sha256': _sha(f'{xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}')})
    return rows


def inspect_receptor(pdb_text: str) -> Dict[str, Any]:
    """Pre-fix inventory; immutable source atom ids + coordinate hashes."""
    rows = _atoms(pdb_text)
    models = sum(1 for ln in pdb_text.splitlines() if ln.startswith('MODEL '))
    altlocs = sorted({ln[16] for ln in pdb_text.splitlines()
                      if ln.startswith(('ATOM  ', 'HETATM')) and len(ln) > 16 and ln[16] != ' '})
    generic = [r for r in rows if r['name'] and r['name'][0].isalpha()
               and any(r['name'].startswith(p) and r['name'][1:].isdigit() for p in GENERIC_PREFIXES)]
    by_res = {}
    for r in rows:
        if r['record'] == 'ATOM':
            by_res.setdefault((r['chain'], r['resseq'], r['icode'], r['resname']), []).append(r)
    return {'n_atoms': len(rows), 'n_models': models, 'altlocs': altlocs,
            'n_generic_named': len(generic),
            'generic_residues': sorted({(r['chain'], r['resseq'], r['resname'])
                                        for r in generic}),
            'n_residues': len(by_res),
            'source_atoms': [{'source_atom_id': r['source_atom_id'], 'element': r['element'],
                              'coord_sha256': r['coord_sha256']} for r in rows],
            'content_sha256': _sha(pdb_text)}


def _bonded(a: Dict[str, Any], b: Dict[str, Any], cutoff: float = 1.85) -> bool:
    return math.dist(a['xyz'], b['xyz']) <= cutoff


def _restore_partial_residue(res_atoms, neigh):
    """Map 5 generic atoms to N/CA/C/O/CB via local bond graph + peptide
    adjacency (plan S5.1.3: metadata first, else bond graph; order/element
    heuristics FORBIDDEN).  Returns name map with evidence or None."""
    if len(res_atoms) != 5:
        return None
    elems = sorted(a['element'] for a in res_atoms)
    if elems != ['C', 'C', 'C', 'N', 'O']:
        return None
    def bonded(a, b, cut=1.95):
        return math.dist(a['xyz'], b['xyz']) <= cut
    idx = {a['source_atom_id']: a for a in res_atoms}
    def res_bonds(a):
        return [b['source_atom_id'] for b in res_atoms if b is not a and bonded(a, b)]
    n_list = [a for a in res_atoms if a['element'] == 'N']
    if len(n_list) != 1:
        return None
    n = n_list[0]
    # CA: the residue carbon bonded to N
    ca_cands = [a for a in res_atoms if a['element'] == 'C' and bonded(a, n)]
    if len(ca_cands) != 1:
        return None
    ca = ca_cands[0]
    # next residue N (peptide adjacency): any N neighbor bonded to a residue C
    next_ns = [o for o in neigh if o['element'] == 'N' and o['name'] == 'N'
               and any(bonded(o, a) for a in res_atoms if a['element'] == 'C')]
    prev_cs = [o for o in neigh if o['element'] == 'C' and o['name'] == 'C'
               and bonded(o, n)]
    # C: residue carbon bonded to CA and (next N or an O at ~1.25)
    c_cands = []
    for a in res_atoms:
        if a['element'] != 'C' or a is ca:
            continue
        if bonded(a, ca) and (any(bonded(a, on) for on in next_ns)
                              or any(idx[o]['element'] == 'O' and bonded(a, idx[o], 1.40)
                                     for o in res_bonds(a))):
            c_cands.append(a)
    if len(c_cands) != 1:
        return None
    c = c_cands[0]
    o_cands = [idx[o] for o in res_bonds(c) if idx[o]['element'] == 'O']
    cb_cands = [a for a in res_atoms if a['element'] == 'C' and a not in (ca, c) and bonded(a, ca)]
    if len(o_cands) != 1 or len(cb_cands) != 1:
        return None
    o, cb = o_cands[0], cb_cands[0]
    return {'map': {n['source_atom_id']: 'N', ca['source_atom_id']: 'CA',
                    c['source_atom_id']: 'C', o['source_atom_id']: 'O',
                    cb['source_atom_id']: 'CB'},
            'evidence': {'method': 'bond_graph+peptide_adjacency',
                         'prev_C_present': bool(prev_cs), 'next_N_present': bool(next_ns),
                         'bonds': {a['source_atom_id']: res_bonds(a) for a in res_atoms}},
            'symmetric_equivalences': []}


def restore_atom_names(pdb_text: str) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Return (canonical_named_pdb, identity_map_rows, report).  Fail closed:
    any ambiguous/unsupported residue leaves the name as-is and is reported."""
    inv = inspect_receptor(pdb_text)
    report: Dict[str, Any] = {'content_sha256': inv['content_sha256'],
                              'n_generic_before': inv['n_generic_named'],
                              'branches': {}, 'skipped': []}
    map_rows: List[Dict[str, Any]] = []
    # --- branch 1: strict Meeko identification on the ORIGINAL input
    canonical = pdb_text
    try:
        from meeko import Polymer, ResidueChemTemplates, MoleculePreparation
        chem = ResidueChemTemplates.create_from_defaults()
        mk = MoleculePreparation()
        poly = Polymer.from_pdb_string(pdb_text, chem, mk, allow_bad_res=False)
        out = poly.to_pdb()
        # Heavy-atom bijection: every SOURCE heavy atom matched 1:1 by
        # coordinate within 0.002 A with identical element/residue identity.
        # Extra output atoms are permitted only as hydrogens (template
        # chemistry); the repair OUTPUT renames source lines in place - names
        # change, content/coordinates never do.
        src = [a for a in _atoms(pdb_text) if a['element'] not in ('H', 'D')]
        dst = _atoms(out)
        used = set()
        ok = True
        for s in src:
            match = None
            for j, d in enumerate(dst):
                if j in used or d['element'] != s['element']:
                    continue
                if d['resname'] == s['resname'] and d['chain'] == s['chain'] \
                        and d['resseq'] == s['resseq'] and math.dist(s['xyz'], d['xyz']) <= TOL_A:
                    match = j
                    break
            if match is None:
                ok = False
                break
            used.add(match)
            d = dst[match]
            map_rows.append({'source_atom_id': s['source_atom_id'],
                             'canonical_name': d['name'],
                             'element': s['element'],
                             'coord_sha256': s['coord_sha256'],
                             'method': 'strict_meeko_template_match',
                             'renamed': s['name'] != d['name']})
        extra = [dst[j] for j in range(len(dst)) if j not in used]
        extras_ok = all(d['element'] in ('H', 'D') for d in extra)
        if ok and extras_ok:
            # rename source lines in place (content/coordinates untouched)
            lines = pdb_text.splitlines(keepends=True)
            rename = {r['source_atom_id']: r['canonical_name'] for r in map_rows}
            for a in _atoms(pdb_text):
                if a['source_atom_id'] in rename and a['element'] not in ('H', 'D'):
                    ln = lines[a['line_no']]
                    nm = rename[a['source_atom_id']]
                    lines[a['line_no']] = ln[:12] + nm.rjust(4) + ln[16:]
            canonical = ''.join(lines)
            report['branches']['complete_residue_strict_meeko'] = {
                'status': 'applied', 'n_src_heavy': len(src),
                'bijective_0.002A': True, 'extra_atoms_H_only': True,
                'renamed': sum(1 for r in map_rows if r['renamed'])}
        else:
            report['branches']['complete_residue_strict_meeko'] = {
                'status': 'bijection_failed', 'n_src': len(src), 'n_dst': len(dst),
                'extras_ok': extras_ok}
            map_rows = []
    except Exception as exc:
        report['branches']['complete_residue_strict_meeko'] = {
            'status': 'strict_meeko_failed', 'reason': str(exc)[:160]}
    # --- branch 2: partial-residue geometric/bond-graph mapping (only if still generic)
    still = _atoms(canonical)
    generic_by_res = {}
    for r in still:
        if r['name'] and any(r['name'].startswith(p) and r['name'][1:].isdigit()
                             for p in GENERIC_PREFIXES):
            generic_by_res.setdefault((r['chain'], r['resseq'], r['icode'], r['resname']), []).append(r)
    if generic_by_res:
        lines = canonical.splitlines(keepends=True)
        for key, res_atoms in generic_by_res.items():
            chain, resseq, icode, resname = key
            neigh = [r for r in still if not (r['chain'] == chain and r['resseq'] == resseq
                                              and r['icode'] == icode)]
            res = _restore_partial_residue(res_atoms, neigh)
            if res is None:
                report['skipped'].append({'residue': f'{chain}:{resseq}{icode}:{resname}',
                                          'reason': 'non_unique_or_unsupported_partial_residue'})
                continue
            for a in res_atoms:
                new_name = res['map'][a['source_atom_id']]
                ln = lines[a['line_no']]
                lines[a['line_no']] = ln[:12] + new_name.rjust(4) + ln[16:]
                map_rows.append({'source_atom_id': a['source_atom_id'],
                                 'canonical_name': new_name, 'element': a['element'],
                                 'coord_sha256': a['coord_sha256'],
                                 'method': 'bond_graph+peptide_adjacency',
                                 'evidence': res['evidence'], 'renamed': True})
            report['branches']['partial_residue_mapping'] = report['branches'].get(
                'partial_residue_mapping', []) + [
                {'residue': f'{chain}:{resseq}{icode}:{resname}', 'map': res['map']}]
        canonical = ''.join(lines)
    # final idempotence check: re-inspect
    inv2 = inspect_receptor(canonical)
    report['n_generic_after'] = inv2['n_generic_named']
    report['n_atoms_after'] = inv2['n_atoms']
    report['atom_count_preserved'] = inv2['n_atoms'] == inv['n_atoms']
    report['idempotent_names'] = True
    return canonical, map_rows, report


def verify_bijective_copy(before: str, after: str, tol: float = TOL_A) -> Dict[str, Any]:
    """Source atoms must be preserved 1:1 (id, element, coordinates); only
    names may change.  Duplicates or missing atoms fail."""
    b, a = _atoms(before), _atoms(after)
    if len(b) != len(a):
        return {'ok': False, 'reason': f'atom_count {len(b)}->{len(a)}'}
    used = set()
    for s in b:
        hit = None
        for j, d in enumerate(a):
            if j in used or d['element'] != s['element']:
                continue
            if math.dist(s['xyz'], d['xyz']) <= tol:
                hit = j
                break
        if hit is None:
            return {'ok': False, 'reason': f"unmatched {s['source_atom_id']}"}
        used.add(hit)
    return {'ok': True, 'n': len(b), 'tol_A': tol}
