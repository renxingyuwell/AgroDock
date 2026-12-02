"""Same-state MMFF local relaxation diagnostic, never a binding free energy."""
import hashlib
import math
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem


def identity(mol):
    mol = Chem.RemoveHs(Chem.Mol(mol))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def local_strain(sdf, *, max_iterations=1000):
    report={'schema_version':'1.0','method':'MMFF94s_same_pose_local_relaxation',
        'scope':'vacuum local energy drop; not global conformer strain or solution-state population',
        'units':'kcal/mol','rdkit_version':rdBase.rdkitVersion,
        'pose_sha256':hashlib.sha256(sdf.encode()).hexdigest(),'status':'unknown','energy_drop':None}
    try:
        mol=Chem.MolFromMolBlock(sdf,removeHs=True)
        if mol is None or not mol.GetNumConformers() or not mol.GetConformer().Is3D():
            raise ValueError('readable_3d_ligand_required')
        if mol.GetNumHeavyAtoms()>128:raise ValueError('diagnostic_atom_budget_exceeded')
        if len(Chem.GetMolFrags(mol))!=1:raise ValueError('one_connected_ligand_required')
        if not all(math.isfinite(v) for p in mol.GetConformer().GetPositions() for v in p):
            raise ValueError('nonfinite_coordinates')
        heavy=mol.GetNumAtoms();mol=Chem.AddHs(mol,addCoords=True)
        if not AllChem.MMFFHasAllMoleculeParams(mol):raise ValueError('MMFF_parameters_unavailable')
        properties=AllChem.MMFFGetMoleculeProperties(mol,mmffVariant='MMFF94s')
        constrained=AllChem.MMFFGetMoleculeForceField(mol,properties,confId=0)
        for i in range(heavy):constrained.AddFixedPoint(i)
        constrained.Initialize();h_code=constrained.Minimize(maxIts=max_iterations)
        report['hydrogen_relaxation_converged']=h_code==0
        if h_code!=0:raise ValueError('hydrogen_relaxation_not_converged')
        before=constrained.CalcEnergy()
        relaxed=Chem.Mol(mol)
        # Properties belong to the molecule they were computed on; the free
        # relaxation runs on a copy and must name its conformer explicitly.
        free_properties=AllChem.MMFFGetMoleculeProperties(relaxed,mmffVariant='MMFF94s')
        free=AllChem.MMFFGetMoleculeForceField(relaxed,free_properties,confId=0)
        free.Initialize();code=free.Minimize(maxIts=max_iterations)
        report['unconstrained_relaxation_converged']=code==0
        if code!=0:raise ValueError('local_relaxation_not_converged')
        after=free.CalcEnergy()
        if not math.isfinite(before) or not math.isfinite(after) or before-after < -1e-5:
            raise ValueError('invalid_energy_comparison')
        report.update(status='observed',fixed_heavy_energy=before,relaxed_energy=after,
                      energy_drop=max(0.,before-after),max_iterations=max_iterations)
    except (ValueError,RuntimeError) as exc:report['reason']=str(exc)
    return report


def same_state_conformer_strain(sdf, expected_smiles, *, n_free=20, seed=20261022,
                                max_iterations=500):
    """Corrected bound-vs-free same-state intramolecular diagnostic.

    Fixes the two R62 defects: hydrogens are placed with ``AddHs(addCoords=True)``
    (never at the origin) and every free conformer is minimised through its own
    explicit ``confId`` (never the default conformer).  Bound heavy atoms stay
    fixed while only H relaxes; free conformers come from one seeded ETKDGv3
    ensemble of the SAME microstate (never across charges).  Records MMFF
    variant, parameter coverage, convergence and per-conformer energies.

    Scope: vacuum intramolecular energy diagnostic only.  It is not a binding
    free energy, not a validated selection feature, and its magnitude is not
    evidence of binding difficulty or of CNN error.
    """
    report={'schema_version':'2.0','method':'MMFF_same_state_bound_vs_free_conformers',
        'scope':'vacuum intramolecular diagnostic; NOT a free energy or selection feature',
        'units':'kcal/mol','rdkit_version':rdBase.rdkitVersion,
        'pose_sha256':hashlib.sha256(sdf.encode()).hexdigest(),
        'seed':seed,'n_free_requested':n_free,'status':'unknown'}
    try:
        ref=Chem.MolFromSmiles(expected_smiles or '')
        bound=Chem.MolFromMolBlock(sdf.split('$$$$')[0],removeHs=True)
        if ref is None:raise ValueError('state_smiles_unparsable')
        if bound is None or not bound.GetNumConformers() or not bound.GetConformer().Is3D():
            raise ValueError('readable_3d_ligand_required')
        if bound.GetNumHeavyAtoms()>128:raise ValueError('diagnostic_atom_budget_exceeded')
        if len(Chem.GetMolFrags(bound))!=1:raise ValueError('one_connected_ligand_required')
        if Chem.GetFormalCharge(ref)!=Chem.GetFormalCharge(bound):
            raise ValueError('cross_charge_comparison_refused')
        if identity(bound)!=identity(ref):
            raise ValueError('bound_pose_not_same_state_as_reference')
        # bound: hydrogens get real coordinates, heavy atoms stay fixed
        heavy_positions=bound.GetConformer().GetPositions().copy()
        n_heavy=bound.GetNumAtoms()
        b=Chem.AddHs(bound,addCoords=True)
        if not AllChem.MMFFHasAllMoleculeParams(b):raise ValueError('mmff_params_missing_for_bound')
        mp=AllChem.MMFFGetMoleculeProperties(b,mmffVariant='MMFF94')
        ff=AllChem.MMFFGetMoleculeForceField(b,mp,confId=0)
        for atom in b.GetAtoms():
            if atom.GetAtomicNum()>1:ff.AddFixedPoint(atom.GetIdx())
        bound_code=ff.Minimize(maxIts=max_iterations)
        report['bound_h_only_converged']=bound_code==0
        if bound_code!=0:raise ValueError('bound_hydrogen_relaxation_not_converged')
        report['bound_energy']=ff.CalcEnergy()
        report['max_bound_heavy_displacement_A']=float(
            max(((p-q)**2).sum()**0.5 for p,q in
                zip(b.GetConformer().GetPositions()[:n_heavy],heavy_positions)))
        # free: one seeded ensemble, each conformer minimised by explicit confId
        free=Chem.AddHs(Chem.MolFromSmiles(expected_smiles))
        params=AllChem.ETKDGv3();params.randomSeed=seed
        cids=list(AllChem.EmbedMultipleConfs(free,numConfs=n_free,params=params))
        if not cids:raise ValueError('free_embed_failed')
        free_mp=AllChem.MMFFGetMoleculeProperties(free,mmffVariant='MMFF94')
        if free_mp is None:raise ValueError('mmff_params_missing_for_free')
        rows=[]
        for cid in cids:
            conf_ff=AllChem.MMFFGetMoleculeForceField(free,free_mp,confId=int(cid))
            code=conf_ff.Minimize(maxIts=max_iterations)
            rows.append({'confId':int(cid),'converged':code==0,'energy':conf_ff.CalcEnergy()})
        eligible=[r['energy'] for r in rows if r['converged'] and math.isfinite(r['energy'])]
        report.update(status='observed',mmff_variant='MMFF94',
            mmff_parameter_coverage='complete' if AllChem.MMFFHasAllMoleculeParams(free)
            else 'incomplete',
            free_conformers=rows,free_n_converged=len(eligible),
            free_min_energy=min(eligible) if eligible else None,
            delta_bound_minus_free_min=(report['bound_energy']-min(eligible))
            if eligible else None)
    except (ValueError,RuntimeError) as exc:report['reason']=str(exc)
    return report
