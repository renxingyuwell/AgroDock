"""Meeko sidechain preparation and pose-specific receptor coordinate artifacts."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path


def normalize_flexible_docking(value):
    """Keep legacy boolean input consistent with the displayed receptor policy."""
    if isinstance(value, bool):
        return "flexible" if value else "rigid"
    normalized = str(value).strip().lower()
    normalized = {"true": "flexible", "false": "rigid"}.get(normalized, normalized)
    if normalized not in {"auto", "rigid", "flexible"}:
        raise ValueError("invalid_flexible_docking_policy")
    return normalized


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validate_flexible_search_region(path, center, size):
    """Check every prepared flexible atom before invoking grid-based sampling."""
    if (len(center) != 3 or len(size) != 3 or
            not all(math.isfinite(v) for v in (*center, *size)) or
            not all(v > 0 for v in size)):
        raise ValueError('invalid_flexible_search_region')
    text = Path(path).read_text()
    atoms = atom_records(text)
    lower = [c - s / 2 for c, s in zip(center, size)]
    upper = [c + s / 2 for c, s in zip(center, size)]
    outside = []
    for identity, (coordinates, _) in atoms.items():
        if any(v < lo or v > hi for v, lo, hi in zip(coordinates, lower, upper)):
            outside.append({'chain': identity[0], 'residue_number': identity[1],
                            'insertion_code': identity[2], 'residue_name': identity[3],
                            'atom_name': identity[4], 'coordinates': list(coordinates)})
    return {'status': 'fail' if outside else 'pass', 'flex_pdbqt_sha256': digest(text),
            'center': list(center), 'size': list(size), 'atom_count': len(atoms),
            'outside_atoms': outside,
            'scope': 'Initial flexible atom grid coverage; does not prove conformational sampling completeness.'}


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def residue_id(selection):
    if isinstance(selection, str):
        value = selection.strip()
    else:
        value = f"{selection['chain'].strip()}:{int(selection['resid'])}{selection.get('icode', '').strip()}"
        if selection.get('id') and selection['id'] != value:
            raise ValueError('inconsistent_flexible_residue_identifier')
    if not re.fullmatch(r'[^:]{0,1}:-?\d+[A-Za-z]?', value):
        raise ValueError('invalid_flexible_residue_identifier')
    return value


def metal_proximal_residue_ids(context):
    """Return observed metal-shell protein residues that must remain rigid."""
    protected = set()
    for site in (context or {}).get('metal_sites') or []:
        for atom in site.get('potential_donor_neighbors') or []:
            if atom.get('record') != 'ATOM':
                continue
            chain = str(atom.get('chain') or '').strip()
            number = int(atom['residue_number'])
            insertion = str(atom.get('insertion_code') or '').strip()
            protected.add(residue_id(f'{chain}:{number}{insertion}'))
    return protected


def protect_metal_shell_selections(selections, context):
    protected = metal_proximal_residue_ids(context)
    blocked = sorted({residue_id(value) for value in selections} & protected)
    safe = [value for value in selections if residue_id(value) not in protected]
    return safe, blocked


def atom_records(text):
    """Use complete PDB residue and atom identity, including insertion code."""
    result = {}
    for line in text.splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        key = (line[21:22].strip(), int(line[22:26]), line[26:27].strip(),
               line[17:20].strip(), line[12:16].strip())
        if key in result:
            raise ValueError('duplicate_receptor_atom_identity')
        xyz = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError('nonfinite_receptor_coordinates')
        result[key] = (xyz, line)
    if not result:
        raise ValueError('missing_receptor_atoms')
    return result


def _heavy(records):
    # PDB element column is authoritative; atom-name fallback is for old PDBs.
    return {k: v for k, v in records.items()
            if (v[1][76:78].strip() or k[-1].lstrip('0123456789')[:1]).upper() not in {'H', 'D'}}


def _same_positions(left, right, keys, tolerance=0.002):
    return all(max(abs(a - b) for a, b in zip(left[k][0], right[k][0])) <= tolerance for k in keys)


def synchronize_prepared_polymer(polymer_json_path, prepared_pdb_path,
                                 preserved_extra_identities=None,
                                 expected_dropped_identities=None):
    """Use the exact Meeko template names; allow only spatially identical atoms.

    Equivalent terminal oxygens may be renamed by template matching. Record
    such changes without claiming that a different receptor geometry is equal.

    ``expected_dropped_identities`` lists atoms the shared system inventory
    classified as policy-removable additives (T0).  Meeko may drop those from the
    docking template; they are removed from the comparison BEFORE the integrity
    gate so a policy-removable additive can never masquerade as an unexplained
    heavy-atom loss (7PL1 defect), while any OTHER drop still fails the gate.
    """
    from meeko import Polymer
    path = Path(prepared_pdb_path)
    original_text = path.read_text()
    original = atom_records(original_text)
    canonical = atom_records(Polymer.from_json(Path(polymer_json_path).read_text()).to_pdb())
    before, after = _heavy(original), _heavy(canonical)
    remaining = set(before)
    renamings = []
    for key, (xyz, line) in after.items():
        element = line[76:78].strip()
        matches = [k for k in remaining if k[:4] == key[:4]
                   and before[k][1][76:78].strip() == element
                   and max(abs(a - b) for a, b in zip(before[k][0], xyz)) <= 0.002]
        if len(matches) != 1:
            raise ValueError('meeko_preparation_spatial_atom_identity_mismatch')
        matched = matches[0]
        remaining.remove(matched)
        if matched != key:
            renamings.append({'input_atom': list(matched), 'template_atom': list(key)})
    allowed_extra = {tuple(value) for value in (preserved_extra_identities or [])}
    expected_dropped = {tuple(value) for value in (expected_dropped_identities or [])}
    unexplained = remaining - expected_dropped
    if unexplained != allowed_extra:
        detail = sorted(unexplained - allowed_extra)[:8]
        raise ValueError('meeko_preparation_dropped_heavy_atoms:'
                         + json.dumps([list(k) for k in detail]))
    remaining = unexplained
    snapshot = path.with_suffix('.before_meeko.pdb')
    snapshot.write_text(original_text)
    # Preserve record type and experimental occupancy/B factors where names
    # match; coordinates and atom names follow the actual docking template.
    lines = []
    for key, (_, line) in canonical.items():
        source = original.get(key)
        if source:
            old = source[1]
            line = old[:6] + line[6:54] + old[54:66] + line[66:]
        lines.append(line)
    # Polymer JSON deliberately covers the protein only.  Reattach exactly the
    # audited standalone ions after the protein coordinate/name synchronization.
    for key in sorted(allowed_extra):
        lines.append(original[key][1])
    canonical_text = '\n'.join(lines) + '\nEND\n'
    path.write_text(canonical_text)
    return {'input_snapshot': str(snapshot.resolve()), 'input_sha256': digest(original_text),
            'prepared_sha256': digest(canonical_text), 'atom_renamings': renamings,
            'method': 'meeko_template_names_spatial_heavy_atom_bijection'}


def prepare_flexible_receptor(polymer_json_path, prepared_pdb_path, selections, output_dir,
                              preserved_ion_parameters=None):
    """Split the exact prepared Polymer; preserve all prepared heavy atoms."""
    from meeko import Polymer, MoleculePreparation, PDBQTWriterLegacy
    source_json = Path(polymer_json_path).read_text()
    polymer = Polymer.from_json(source_json)
    original_pdb = Path(prepared_pdb_path).read_text()
    canonical_pdb = polymer.to_pdb()
    original = _heavy(atom_records(original_pdb))
    canonical = _heavy(atom_records(canonical_pdb))
    declared_ions = {
        tuple(item.get('identity') or ()) for item in (preserved_ion_parameters or [])
    }
    if any(len(key) != 5 for key in declared_ions):
        raise ValueError('invalid_preserved_ion_identity')
    if set(original) != set(canonical) | declared_ions or not _same_positions(
            original, canonical, canonical):
        raise ValueError('prepared_polymer_heavy_atom_identity_or_coordinate_mismatch')
    from app.modules.preparation.metal_pdbqt import (
        extract_supported_monatomic_ions, pdbqt_ion_line,
    )
    ions, unsupported = extract_supported_monatomic_ions(original_pdb)
    ion_by_identity = {tuple(ion.identity): ion for ion in ions}
    if unsupported or set(ion_by_identity) != declared_ions:
        raise ValueError('preserved_ion_parameters_do_not_match_prepared_receptor')
    keys = [residue_id(s) for s in selections]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('empty_or_duplicate_flexible_residue_selection')
    full_pdbqt, _ = PDBQTWriterLegacy.write_from_polymer(polymer)
    for key in keys:
        polymer.flexibilize_sidechain(key, MoleculePreparation())
    rigid, flexible = PDBQTWriterLegacy.write_from_polymer(polymer)
    max_serial = max((int(line[6:11]) for line in full_pdbqt.splitlines()
                      if line.startswith(('ATOM  ', 'HETATM'))), default=0)
    ion_pdbqt = '\n'.join(
        pdbqt_ion_line(ion_by_identity[key], max_serial + index)
        for index, key in enumerate(sorted(declared_ions), start=1)
    )
    if ion_pdbqt:
        ion_pdbqt += '\n'
        full_pdbqt = full_pdbqt.rstrip() + '\n' + ion_pdbqt
        rigid = rigid.rstrip() + '\n' + ion_pdbqt
    if set(flexible) != set(keys) or any('BRANCH' not in flexible[key] for key in keys):
        raise ValueError('incomplete_flexible_residue_preparation')
    # Preserve insertion codes in ATOM records as well as BEGIN_RES so engines
    # that export a separate receptor PDB can retain the full residue identity.
    for key in keys:
        number = key.split(':')[1]
        icode = number[-1] if number[-1].isalpha() else ' '
        flexible[key] = '\n'.join(line[:26] + icode + line[27:] if line.startswith('ATOM') else line
                                  for line in flexible[key].splitlines()) + '\n'
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    ion_pdb = '\n'.join(original[key][1] for key in sorted(declared_ions))
    canonical_lines = [line for line in canonical_pdb.splitlines()
                       if line.strip() not in {'END', 'ENDMDL'}]
    combined_pdb = '\n'.join(canonical_lines + ([ion_pdb] if ion_pdb else []) + ['END']) + '\n'
    files = {'polymer_json': ('receptor.json', polymer.to_json()),
             'prepared_pdb': ('receptor.pdb', combined_pdb),
             'full_pdbqt': ('receptor_full.pdbqt', full_pdbqt),
             'rigid_pdbqt': ('receptor_rigid.pdbqt', rigid),
             'flex_pdbqt': ('receptor_flex.pdbqt', ''.join(flexible[key] for key in keys))}
    report = {'status': 'ready', 'method': 'meeko_polymer_flexible_sidechains',
              'residue_ids': keys, 'source_polymer_sha256': digest(source_json),
              'source_prepared_pdb_sha256': digest(original_pdb), 'artifacts': {}}
    report['preserved_ion_parameters'] = list(preserved_ion_parameters or [])
    for label, (name, text) in files.items():
        path = directory / name
        path.write_text(text)
        report['artifacts'][label] = {'path': str(path), 'sha256': digest(text)}
    report['sampling_context_id'] = digest(report['artifacts']['polymer_json']['sha256']
                                          + report['artifacts']['flex_pdbqt']['sha256'])
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def _read_artifact(artifact):
    if not artifact.get('path') or not artifact.get('sha256'):
        raise ValueError('receptor_artifact_reference_missing')
    text = Path(artifact['path']).read_text()
    if digest(text) != artifact['sha256']:
        raise ValueError('receptor_artifact_hash_mismatch')
    return text


def _flex_blocks(text):
    blocks, key, lines = {}, None, []
    for line in text.splitlines():
        if line.startswith('BEGIN_RES'):
            if key is not None:
                raise ValueError('nested_flexible_residue')
            fields = line.split()
            if len(fields) == 4:
                key = residue_id(f'{fields[2]}:{fields[3]}')
            elif len(fields) == 3:
                key = residue_id(f':{fields[2]}')
            else:
                raise ValueError('invalid_flexible_residue_block')
            if key in blocks:
                raise ValueError('duplicate_flexible_residue_block')
            lines = [line]
        elif line.startswith('END_RES'):
            if key is None or line.replace('END_RES', 'BEGIN_RES', 1).split() != lines[0].split():
                raise ValueError('unmatched_flexible_residue_block')
            lines.append(line)
            blocks[key] = '\n'.join(lines) + '\n'
            key = None
        elif key is not None:
            lines.append(line)
    if key is not None:
        raise ValueError('unterminated_flexible_residue_block')
    return blocks


def ligand_only_pdbqt(text):
    # Validate boundaries before excluding receptor sidechains from a ligand.
    _flex_blocks(text)
    keep, in_flex = [], False
    for line in text.splitlines():
        if line.startswith('BEGIN_RES'):
            in_flex = True
        elif line.startswith('END_RES'):
            in_flex = False
        elif not in_flex:
            keep.append(line)
    return '\n'.join(keep) + '\n'


def _flex_atom_records(block, residue):
    # Meeko 0.7 writes the insertion code in BEGIN_RES but can omit it from
    # flexible ATOM lines. The block identity is authoritative in that format.
    chain, number = residue.split(':')
    match = re.fullmatch(r'(-?\d+)([A-Za-z]?)', number)
    resid, icode = int(match[1]), match[2]
    result = {}
    for key, record in atom_records(block).items():
        if key[:2] != (chain, resid) or key[2] not in ('', icode):
            raise ValueError('flexible_atom_block_identity_mismatch')
        result[(chain, resid, icode, key[3], key[4])] = record
    return result


def merge_separate_flex_output(poses, flex_pdb_path, preparation):
    """Pair GNINA/smina ligand and flex streams before any pose reordering.

    Both streams are written in result order (GNINA write_out/writeFlex).
    Open Babel's receptor MODEL labels need not equal ligand MODEL numbers;
    use the original ligand output ordinal, with exact count/identity checks.
    Only coordinates are imported; chemistry and torsion trees stay Meeko's.
    """
    text = Path(flex_pdb_path).read_text()
    models, current, in_model = [], [], False
    for line in text.splitlines():
        if line.startswith('MODEL'):
            if in_model:
                raise ValueError('nested_flex_output_model')
            current, in_model = [], True
        elif line.startswith('ENDMDL'):
            if not in_model:
                raise ValueError('unmatched_flex_output_model')
            models.append('\n'.join(current))
            current, in_model = [], False
        elif line.startswith(('ATOM  ', 'HETATM')):
            current.append(line)
    if in_model:
        raise ValueError('unterminated_flex_output_model')
    if current:
        if models:
            raise ValueError('mixed_flex_output_models')
        models = ['\n'.join(current)]
    modes = [_get(p, 'mode') for p in poses]
    if sorted(modes) != list(range(1, len(poses) + 1)):
        raise ValueError('ligand_flexible_output_pose_count_or_order_mismatch')
    # GNINA --out_flex writes ONE MODEL per (pose, flexible residue) when more
    # than one flexible residue exists; group consecutive MODELs in ORIGINAL
    # OUTPUT ORDER into one coordinate set per ligand pose ordinal.  A
    # non-divisible model count, or the same atom twice inside one pose group,
    # is a REJECT (plan 8.3: count mismatch or residue-coverage error must be
    # rejected, never hard-paired by final rank).  One-MODEL-per-pose streams
    # pass through unchanged.
    if len(models) != len(poses):
        if not poses or len(models) % len(poses) != 0:
            raise ValueError('ligand_flexible_output_pose_count_or_order_mismatch')
        per = len(models) // len(poses)
        grouped = []
        for i in range(len(poses)):
            merged, seen = [], set()
            for chunk in models[i * per:(i + 1) * per]:
                for key in atom_records(chunk):
                    if key in seen:
                        raise ValueError('flex_output_duplicate_atom_in_pose_group')
                    seen.add(key)
                merged.append(chunk)
            grouped.append('\n'.join(merged))
        models = grouped
    templates = _flex_blocks(_read_artifact(preparation['artifacts']['flex_pdbqt']))
    expected = {}
    for key, block in templates.items():
        expected.update(_flex_atom_records(block, key))
    paired = []
    for pose in poses:
        coordinates = atom_records(models[_get(pose, 'mode') - 1])
        if set(coordinates) != set(expected):
            raise ValueError('separate_flex_output_atom_identity_mismatch')
        lines = []
        for key, block in templates.items():
            for line in block.splitlines():
                if line.startswith(('ATOM  ', 'HETATM')):
                    atom_key = next(iter(_flex_atom_records(line, key)))
                    line = line[:30] + ''.join(f'{v:8.3f}' for v in coordinates[atom_key][0]) + line[54:]
                lines.append(line)
        ligand = ligand_only_pdbqt(_get(pose, 'pdbqt_content') or '')
        ligand = '\n'.join(l for l in ligand.splitlines() if not l.startswith(('MODEL', 'ENDMDL')))
        paired.append((pose, ligand + '\n' + '\n'.join(lines) + '\n'))
    for pose, combined in paired:
        summary = _get(pose, 'interaction_summary') or {}
        summary['separate_flex_output'] = {
            'path': str(Path(flex_pdb_path).resolve()), 'sha256': digest(text),
            'source_ligand_pose_sha256': digest(_get(pose, 'pdbqt_content') or ''),
            'pairing': 'original_ligand_output_ordinal', 'output_ordinal': _get(pose, 'mode'),
        }
        if isinstance(pose, dict):
            pose.update(pdbqt_content=combined, interaction_summary=summary)
        else:
            pose.pdbqt_content, pose.interaction_summary = combined, summary


@lru_cache(maxsize=4)
def _load_polymer(path, sha256):
    from meeko import Polymer
    return Polymer.from_json(_read_artifact({'path': path, 'sha256': sha256}))


def export_pose_receptor(pose, preparation, output_dir):
    """Attach one validated receptor artifact to this exact docked PDBQT."""
    text = _get(pose, 'pdbqt_content') or ''
    audit = {'status': 'unavailable', 'mode': 'flexible', 'reason': None,
             'pose_pdbqt_sha256': digest(text), 'method': 'meeko_export_pdb_updated_flexres'}
    try:
        from meeko import PDBQTMolecule, export_pdb_updated_flexres
        files = preparation['artifacts']
        expected = _flex_blocks(_read_artifact(files['flex_pdbqt']))
        observed = _flex_blocks(text)
        if set(expected) != set(observed):
            raise ValueError('docked_flexible_residue_coverage_mismatch')
        expected_atoms, observed_atoms = {}, {}
        for key in expected:
            before, after = _flex_atom_records(expected[key], key), _flex_atom_records(observed[key], key)
            if set(before) != set(after):
                raise ValueError('docked_flexible_atom_coverage_mismatch')
            expected_map = [l for l in expected[key].splitlines() if l.startswith('REMARK INDEX MAP')]
            observed_map = [l for l in observed[key].splitlines() if l.startswith('REMARK INDEX MAP')]
            if not expected_map or expected_map != observed_map:
                raise ValueError('docked_flexible_atom_index_map_mismatch')
            expected_atoms.update(before)
            observed_atoms.update(after)
        artifact = files['polymer_json']
        _read_artifact(artifact)
        polymer = copy.deepcopy(_load_polymer(artifact['path'], artifact['sha256']))
        output = export_pdb_updated_flexres(polymer, PDBQTMolecule(text, skip_typing=True))
        base_text = _read_artifact(files['prepared_pdb'])
        base = atom_records(base_text)
        final = atom_records(output)
        # R75/B: Meeko's polymer export covers the polymer only and drops
        # retained non-polymer components (e.g. NA/CL ions kept as required
        # context).  Those are not a coverage failure of the flexible
        # reconstruction: re-add the base HETATM lines unchanged.  A missing
        # polymer ATOM remains a hard failure.
        _missing = set(base) - set(final)
        if _missing:
            _base_lines = {next(iter(atom_records(l))): l for l in base_text.splitlines()
                           if l.startswith(('ATOM  ', 'HETATM'))}
            if any(_base_lines.get(k, '').startswith('ATOM  ') for k in _missing):
                raise ValueError('exported_receptor_atom_coverage_mismatch')
            output = output.rstrip() + '\n' + '\n'.join(
                _base_lines[k] for k in sorted(_missing) if k in _base_lines) + '\n'
            for k in _missing:
                final[k] = base[k]
        if set(base) != set(final):
            raise ValueError('exported_receptor_atom_coverage_mismatch')
        if not set(observed_atoms).issubset(final) or not _same_positions(observed_atoms, final, observed_atoms):
            raise ValueError('exported_flexible_coordinate_mismatch')
        rigid_heavy = set(_heavy(base)) - set(expected_atoms)
        if not _same_positions(base, final, rigid_heavy):
            raise ValueError('rigid_receptor_coordinates_changed')
        full_lines = []
        for line in _read_artifact(files['full_pdbqt']).splitlines():
            if line.startswith(('ATOM  ', 'HETATM')):
                key = next(iter(atom_records(line)))
                if key not in final:
                    raise ValueError('receptor_pdbqt_atom_not_in_export')
                line = line[:30] + ''.join(f'{v:8.3f}' for v in final[key][0]) + line[54:]
            full_lines.append(line)
        full_pdbqt = '\n'.join(full_lines) + '\n'
        directory = Path(output_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        stem = audit['pose_pdbqt_sha256']
        pdb_path, pdbqt_path = directory / f'{stem}.pdb', directory / f'{stem}.pdbqt'
        pdb_path.write_text(output)
        pdbqt_path.write_text(full_pdbqt)
        audit.update(status='ready', pdb_path=str(pdb_path), pdb_sha256=digest(output),
                     pdbqt_path=str(pdbqt_path), pdbqt_sha256=digest(full_pdbqt),
                     flexible_residue_ids=preparation['residue_ids'],
                     sampling_context_id=preparation['sampling_context_id'],
                     preparation=preparation,
                     hydrogens='meeko_template_regeneration_with_docked_polar_hydrogens')
    except Exception as exc:
        audit['reason'] = str(exc)
        audit['error_type'] = type(exc).__name__
    summary = _get(pose, 'interaction_summary') or {}
    summary['receptor_conformation'] = audit
    summary['receptor_sampling_context'] = preparation.get('sampling_context_id')
    if isinstance(pose, dict):
        pose['interaction_summary'] = summary
    else:
        pose.interaction_summary = summary
    return audit


def resolve_pose_receptor(pose, default_path=None, *, format='pdb'):
    """Never silently substitute a shared receptor for a flexible pose."""
    summary = _get(pose, 'interaction_summary') or {}
    audit = summary.get('receptor_conformation') or {}
    text = _get(pose, 'pdbqt_content') or ''
    if audit.get('mode') == 'joint_prediction':
        if audit.get('status') != 'ready' or audit.get('pose_sdf_sha256') != digest(_get(pose, 'sdf_content') or ''):
            raise ValueError('joint_prediction_receptor_stale')
        path = audit.get(f'{format}_path')
        _read_artifact({'path': path, 'sha256': audit.get(f'{format}_sha256')})
        return path
    is_flexible = audit.get('mode') == 'flexible' or any(l.startswith('BEGIN_RES') for l in text.splitlines())
    if not is_flexible:
        return str(default_path) if default_path is not None else None
    if audit.get('status') != 'ready':
        raise ValueError('pose_specific_receptor_unavailable')
    if audit.get('pose_pdbqt_sha256') != digest(text):
        raise ValueError('pose_specific_receptor_stale')
    path = audit.get(f'{format}_path')
    _read_artifact({'path': path, 'sha256': audit.get(f'{format}_sha256')})
    return path
