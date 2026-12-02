"""One frozen random seed for the receptor preparation.

PDBFixer's ``addMissingAtoms(seed=...)`` forwards the seed to the OpenMM
integrator it uses while relaxing the newly added atoms.  Without it the same
input produces different modelled side-chain coordinates across runs, which
made the preparation flip between a Meeko-prepared receptor and an OpenBabel
fallback.

Setting ``random``/``numpy`` seeds or ``PYTHONHASHSEED`` does NOT control that
integrator; the seed has to reach PDBFixer itself.
"""

PREPARATION_SEED = 20261105
