"""Observed assembly/component/metal context; no inferred biological state labels."""
import hashlib
import math
from pathlib import Path

METALS={'ZN','FE','MG','MN','CA','CU','CO','NI','CD','HG'}
WATERS={'HOH','WAT','SOL','TP3'}


def inspect_context(path, *, center=None, coordination_radius=3.0):
    if not isinstance(coordination_radius,(int,float)) or isinstance(coordination_radius,bool) or not math.isfinite(coordination_radius) or coordination_radius<=0:
        raise ValueError('positive_finite_coordination_radius_required')
    if center is not None and (len(center)!=3 or not all(math.isfinite(v) for v in center)):
        raise ValueError('finite_search_center_required')
    raw=Path(path).read_bytes();lines=raw.decode().splitlines()
    atoms=[];components={};chains={};missing=[];assembly=[];model=1
    for line in lines:
        if line.startswith('MODEL '):model=int(line[10:14])
        if line.startswith(('REMARK 465','REMARK 470')):missing.append(line)
        if line.startswith('REMARK 350'):assembly.append(line)
        if not line.startswith(('ATOM  ','HETATM')):continue
        xyz=[float(line[30:38]),float(line[38:46]),float(line[46:54])]
        if not all(math.isfinite(x) for x in xyz):raise ValueError('nonfinite_receptor_context_coordinate')
        chain=line[21:22];number=int(line[22:26]);insertion=line[26:27];name=line[17:20].strip()
        element=line[76:78].strip().upper()
        row={'model':model,'altloc':line[16:17].strip(),'chain':chain,'residue_number':number,'insertion_code':insertion,'residue_name':name,
             'atom_name':line[12:16].strip(),'element':element,'coordinates':xyz,'record':line[:6].strip()}
        atoms.append(row)
        if line.startswith('ATOM  '):chains.setdefault((model,chain),set()).add((number,insertion,name))
        else:
            key=f'{model}:{chain}:{name}:{number}:{insertion.strip()}'
            components.setdefault(key,{'component_id':key,'residue_name':name,'atom_count':0,
                'type':'water' if name in WATERS else 'nonwater_heterogen'})['atom_count']+=1
    sites=[]
    for atom in atoms:
        if atom['element'] not in METALS:continue
        neighbors=[]
        for candidate in atoms:
            if candidate is atom or candidate['model']!=atom['model'] or candidate['element'] not in {'N','O','S'}:continue
            if candidate['altloc'] and atom['altloc'] and candidate['altloc']!=atom['altloc']:continue
            distance=math.dist(atom['coordinates'],candidate['coordinates'])
            if distance<=coordination_radius:
                neighbors.append(dict(candidate,distance_angstrom=distance))
        sites.append({'metal':atom,'potential_donor_neighbors':neighbors,
                      'distance_to_search_center_angstrom':math.dist(center,atom['coordinates']) if center else None,
                      'coordination_assignment':'unassigned_distance_candidates_only',
                      'oxidation_state':None,'parameter_protocol':None})
    return {'schema_version':'1.0','input_sha256':hashlib.sha256(raw).hexdigest(),
        'protein_chains':[{'model':m,'chain':c,'observed_residue_count':len(r)} for (m,c),r in sorted(chains.items())],
        'assembly_records':assembly,'biological_assembly_assignment':'not_inferred_from_chain_count',
        'missing_structure_records':missing,'components':list(components.values()),'metal_sites':sites,
        'metal_neighbor_radius_angstrom':coordination_radius,
        'interpretation':'observed input context; metal proximity does not establish coordination, occupancy, oxidation or parameters'}
