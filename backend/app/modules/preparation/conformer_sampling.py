"""Seeded ETKDGv3 sampling with explicit small-ring/macrocycle and optimizer audit."""
import json
import secrets
from rdkit import Chem,rdBase
from rdkit.Chem import AllChem


def sample_conformers(molecule, count, *, seed=42):
    if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=64:
        raise ValueError('conformer_count_in_1_64_required')
    requested_seed=seed
    if seed is None or seed == -1:seed=secrets.randbelow(2**31-2)+1
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<seed<2**31:
        raise ValueError('positive_int32_conformer_seed_required')
    if molecule is None:return []
    mol=Chem.AddHs(Chem.Mol(molecule));mol.RemoveAllConformers()
    parameters=AllChem.ETKDGv3();parameters.randomSeed=seed;parameters.numThreads=1
    parameters.useSmallRingTorsions=True;parameters.useMacrocycleTorsions=True
    parameters.useMacrocycle14config=True;parameters.maxIterations=1000
    ids=list(AllChem.EmbedMultipleConfs(mol,numConfs=count,params=parameters))
    fallback=False
    if not ids:
        parameters.useRandomCoords=True;fallback=True
        ids=list(AllChem.EmbedMultipleConfs(mol,numConfs=count,params=parameters))
    result=[]
    for index, conf_id in enumerate(ids):
        copy=Chem.Mol(mol);copy.RemoveAllConformers();copy.AddConformer(Chem.Conformer(mol.GetConformer(conf_id)),assignId=True)
        audit={'method':'ETKDGv3','rdkit_version':rdBase.rdkitVersion,'seed':seed,
               'requested_seed':requested_seed,'requested_count':count,'embedded_count':len(ids),'conformer_index':index,
               'small_ring_torsions':True,'macrocycle_torsions':True,'macrocycle_14_config':True,
               'random_coordinate_fallback':fallback,'optimizer':None,'optimization_converged':None,
               'energy_is_population_weight':False}
        try:
            if AllChem.MMFFHasAllMoleculeParams(copy):
                audit['optimizer']='MMFF94s';code=AllChem.MMFFOptimizeMolecule(copy,mmffVariant='MMFF94s',maxIters=1000)
            elif AllChem.UFFHasAllMoleculeParams(copy):
                audit['optimizer']='UFF';code=AllChem.UFFOptimizeMolecule(copy,maxIters=1000)
            else:code=None;audit['optimization_reason']='forcefield_parameters_unavailable'
            audit['optimization_converged']=code==0 if code is not None else None
            audit['optimizer_return_code']=code
        except (ValueError,RuntimeError) as exc:audit['optimization_reason']=str(exc)
        # Audit applies only to the input conformer; final docked geometry receives
        # its own independent identity/stereochemistry and physical validation.
        copy.SetProp('ConformerPreparationJSON',json.dumps(audit,sort_keys=True));result.append(copy)
    return result
