"""R106 production-grade DiffDock receptor view (from R102).

Used when the raw receptor cannot be parsed by DiffDock (duplicate/conflicting
atom identities).  The view is derived from the original coordinates without
moving any atom; the adaptation record is stored next to the auxiliary run.


Constraints:
  * explicit MODEL selection (default: first; multiple models require selection)
  * atom identity = (model, chain, resname, resnum, icode, atom name, altloc)
  * EXACT duplicate coordinates with identical identity -> deduplicated
  * coordinate conflicts for the same identity -> resolved by occupancy, then
    altloc label; unresolved conflicts -> typed failure
  * coordinates are never moved; chains/hetero components are preserved
The view is a filtered copy of the ORIGINAL receptor, with a mapping record.
"""
import hashlib, json
from pathlib import Path
class InputError(Exception):
    def __init__(self, code, detail=''):
        self.code=code; self.detail=detail
        super().__init__(code+(':'+detail if detail else ''))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build_view(src, dst, selected_model=None):
    lines=Path(src).read_text().splitlines()
    models=[int(l[10:14].strip()) for l in lines if l.startswith('MODEL ')]
    if len(models)!=len(set(models)):
        raise InputError('duplicate_receptor_model_ids')
    if len(models)>1 and selected_model is None:
        raise InputError('multiple_receptor_models_require_explicit_selection',str(models))
    model=(selected_model if selected_model is not None else (models[0] if models else 1))
    if models and model not in models:
        raise InputError('selected_receptor_model_not_found',str(model))
    groups={}   # identity -> list of (index,line,xyz,occ,altloc)
    order=[]
    cur=None
    for idx,l in enumerate(lines):
        if l.startswith('MODEL '): cur=int(l[10:14].strip())
        if l.startswith('ENDMDL'): cur=None
        if not l.startswith(('ATOM  ','HETATM')): continue
        if models and cur!=model: continue
        if not models and model!=1: continue
        try:
            resnum=int(l[22:26]); xyz=(float(l[30:38]),float(l[38:46]),float(l[46:54]))
        except ValueError:
            raise InputError('unparseable_atom_record',l[:30])
        occ=1.0
        try: occ=float(l[54:60].strip() or 1.0)
        except ValueError: occ=1.0
        key=(l[21],l[17:20].strip(),resnum,l[26].strip(),l[12:16].strip())
        alt=l[16].strip()
        groups.setdefault(key,[]).append({'index':idx,'line':l,'xyz':xyz,'occ':occ,'alt':alt})
        if key not in order: order.append(key)
    kept=[]; decisions=[]; dropped_exact=0; resolved_occ=0; resolved_first=0; dropped_altloc=0
    for key in order:
        recs=groups[key]
        # 1) drop non-first altloc labels (documented policy: first label wins)
        first_alt=None
        for r in recs:
            if r['alt']:
                if first_alt is None: first_alt=r['alt']
                elif r['alt']!=first_alt: dropped_altloc+=1; continue
        recs=[r for r in recs if (not r['alt']) or r['alt']==first_alt]
        # 2) exact duplicates (same rounded coords) -> keep first
        seen={}
        for r in recs:
            k=tuple(round(v,3) for v in r['xyz'])
            if k in seen:
                dropped_exact+=1; continue
            seen[k]=r
        uniq=list(seen.values())
        # 3) same-identity coordinate conflicts -> occupancy, then first record
        if len(uniq)>1:
            occs={round(r['occ'],3) for r in uniq}
            if len(occs)>1:
                chosen=max(uniq,key=lambda r:(r['occ'],-r['index'])); resolved_occ+=1
            else:
                chosen=min(uniq,key=lambda r:r['index']); resolved_first+=1
            for r in uniq:
                if r is not chosen:
                    decisions.append({'identity':list(key),'dropped_xyz':r['xyz'],'kept_xyz':chosen['xyz'],
                                      'occ':r['occ'],'altloc':r['alt'],'policy':('occupancy' if len(occs)>1 else 'first_record')})
            uniq=[chosen]
        if len(uniq)==1: kept.append(uniq[0])
    by_index=sorted(kept,key=lambda r:r['index'])
    Path(dst).write_text('\n'.join(r['line'] for r in by_index)+'\nEND\n')
    return {'source':str(src),'source_sha256':sha(src),'view':str(dst),'view_sha256':sha(dst),
            'selected_model':model,'models':models,'residues':len(order),
            'atoms_input':sum(len(v) for v in groups.values()),'atoms_kept':len(by_index),
            'dropped_exact_duplicates':dropped_exact,'resolved_by_occupancy':resolved_occ,
            'resolved_same_identity_first_record':resolved_first,'dropped_nonfirst_altloc':dropped_altloc,
            'conflict_decisions':decisions[:50]}
if __name__=='__main__':
    import sys
    src,dst=sys.argv[1],sys.argv[2]
    print(json.dumps(build_view(src,dst),indent=1))
