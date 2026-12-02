"""Protein-only positional restraints in the correct periodic coordinate frame."""
PROTEIN_RESIDUES=set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL ASH GLH HID HIE HIP LYN CYM CYX ACE NME'.split())


def protein_restraints(topology, positions, *, periodic):
    import numpy as np
    from openmm import CustomExternalForce,unit
    xyz=np.asarray(positions.value_in_unit(unit.nanometer),dtype=float)
    if xyz.shape!=(topology.getNumAtoms(),3) or not np.isfinite(xyz).all():
        raise ValueError('finite_restraint_reference_coordinates_required')
    expression='0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2' if periodic else '0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)'
    force=CustomExternalForce(expression)
    for name in ('k','x0','y0','z0'):force.addPerParticleParameter(name)
    force.setForceGroup(31)
    for atom in topology.atoms():
        if atom.residue.name.upper() not in PROTEIN_RESIDUES or atom.element is None or atom.element.atomic_number<=1:continue
        k=(10. if atom.name.strip() in {'N','CA','C','O'} else 2.5)*418.4
        force.addParticle(atom.index,[k,*xyz[atom.index].tolist()])
    return force
