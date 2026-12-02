"""Local CCD templates for Meeko without network access.

Meeko's template generation downloads CCD CIFs from rcsb.org on demand; in this
deployment there is no outbound network, so any residue outside Meeko's shipped
set (7RZL: MSE) aborted the certified conversion and fell to the uncertified
OpenBabel path.  The full PDB Chemical Component Dictionary is already on this
host (Protenix cache components.cif, MSE included with its Se), so this module
extracts the requested component locally and builds Meeko residue templates with
Meeko's own variant machinery.  Every injected template is recorded for audit.
"""
from __future__ import annotations

import os
from pathlib import Path

_AUDIT: dict = {}

from app.core.runtime_paths import get_agrodock_home, resolve_protenix_cache

_DEFAULT_CCD_SOURCES = [
    str(resolve_protenix_cache() / "common" / "components.cif"),
    str(get_agrodock_home() / "models" / "protenix" / "common" / "components.cif"),
    str(get_agrodock_home() / "models" / "common" / "components.cif"),
]


def local_ccd_cif_path() -> str | None:
    """Path of a local full-CCD components.cif, or None."""
    env = os.environ.get("AGRODOCK_LOCAL_CCD_CIF")
    candidates = ([env] if env else []) + _DEFAULT_CCD_SOURCES
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def inject_local_ccd_templates(templates, resnames) -> dict:
    """Add locally-sourced residue templates for `resnames` to `templates`.

    Uses Meeko's own ChemicalComponent/add_variants machinery on the locally
    cached CCD, so the produced templates follow exactly the same recipe as the
    network path.  Returns an audit dict; failures are recorded, never silent.
    """
    audit: dict = {"injected": {}, "failed": {}, "source": None}
    wanted = sorted({str(r).strip().upper() for r in resnames})
    if not wanted:
        return audit
    missing = [r for r in wanted if r not in templates.residue_templates]
    if not missing:
        audit["injected"]["(none needed)"] = "all requested templates already present"
        return audit
    cif_path = local_ccd_cif_path()
    if not cif_path:
        audit["failed"]["(source)"] = "no local components.cif available"
        return audit
    audit["source"] = cif_path

    import gemmi
    from meeko.chemtempgen import (AA_recipe, ChemicalComponent, add_variants)

    # R51/D: read ONE block per component instead of the whole 469 MiB table.
    # The old code parsed the full CCD (3.3 GB / 2.4 s) and then MechanicComponent
    # .from_cif re-read it for every template (another ~3 s and ~0.7 GB each).
    # Extraction is a streaming line scan; the per-component CIF is cached by
    # (CCD sha256, Meeko version, resname) so repeated tasks reuse it.
    import hashlib
    import tempfile
    ccd_sha = hashlib.sha256()
    with open(cif_path, 'rb') as _fh:
        for _chunk in iter(lambda: _fh.read(1 << 20), b''):
            ccd_sha.update(_chunk)
    try:
        import meeko
        meeko_ver = getattr(meeko, '__version__', 'unknown')
    except Exception:                                       # noqa: BLE001
        meeko_ver = 'unknown'
    cache_dir = Path(os.environ.get('AGRODOCK_CCD_BLOCK_CACHE')
                     or os.environ.get('AGRODOCK_CCD_BLOCK_CACHE')
                     or str(Path.home() / '.cache/agrodock/ccd_blocks'))
    block_dir = cache_dir / f"{ccd_sha.hexdigest()[:16]}-meeko{meeko_ver}"

    def _extract_block(resname):
        """(path, error) for a single-component CIF, streamed from the full table."""
        block_dir.mkdir(parents=True, exist_ok=True)
        target = block_dir / f'{resname}.cif'
        if target.is_file() and target.stat().st_size > 0:
            return target, None
        inside = False
        wrote = 0
        tmp = target.with_suffix('.cif.part')
        with open(cif_path, errors='replace') as src, open(tmp, 'w') as dst:
            for line in src:
                if line.startswith('data_'):
                    inside = line[5:].strip() == resname
                if inside:
                    dst.write(line)
                    wrote += 1
        if wrote == 0:
            tmp.unlink(missing_ok=True)
            return None, 'component not in local CCD'
        tmp.replace(target)          # atomic for concurrent writers
        return target, None

    for resname in missing:
        try:
            block_path, block_err = _extract_block(resname)
            if block_path is None:
                audit["failed"][resname] = block_err
                continue
            cc = ChemicalComponent.from_cif(str(block_path), resname)
            if cc is None:
                audit["failed"][resname] = "ChemicalComponent.from_cif returned None"
                continue
            # same variant recipe Meeko uses for linked polymer residues
            import re
            from meeko.chemtempgen import Chem
            is_aa = bool(cc.rdkit_mol.GetSubstructMatch(
                Chem.MolFromSmarts(AA_recipe.embed_allowed_smarts)))
            variants = []
            if is_aa:
                variants = add_variants(cc_orig=cc, cc_list=[],
                                        embed_allowed_smarts=AA_recipe.embed_allowed_smarts,
                                        cap_allowed_smarts=AA_recipe.cap_allowed_smarts,
                                        cap_protonate=AA_recipe.cap_protonate,
                                        pattern_to_label_mapping_standard=AA_recipe.pattern_to_label_mapping_standard,
                                        variant_dict=AA_recipe.variant_dict)
            else:
                variants = [cc]
            group = []
            for variant in variants:
                # Meeko's lookup expects ResidueTemplate objects (with .match),
                # not raw dicts — a raw dict fails with
                # "'dict' object has no attribute 'match'" at template lookup.
                from meeko.polymer import ResidueTemplate
                templates.residue_templates[variant.resname] = ResidueTemplate(
                    smiles=variant.smiles_exh,
                    link_labels=dict(variant.link_labels or {}),
                    atom_names=list(variant.atom_name),
                )
                group.append(variant.resname)
            templates.ambiguous[resname] = group
            audit["injected"][resname] = {"variants": group,
                                          "se_atoms": sum(1 for a in variants[0].atom_name
                                                          if a.strip().upper() == "SE")}
        except Exception as exc:  # noqa: BLE001 - audit every failure
            audit["failed"][resname] = f"{type(exc).__name__}: {exc}"[:200]
    return audit
