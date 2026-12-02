"""R104: evidence-gated full-pool candidate selection for native_two_call.

The selector is intentionally independent of any "override flag" or record
number in the request. It reads the current task's complete native candidate
pool, the original two-seed auxiliary pose files, computes strict same-frame
support, validates only the basin representatives (plus the anchor), and
returns a candidate that may be any qualified record from either box.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from app.modules.analysis.pose_metrics import receptor_frame_rmsd_mols
from app.modules.analysis.physical_validation import validate_poses
from app.services.native_decision import (
    decide_pool, pack as _pack, build_basins as _build_basins,
    qualified_cnn_ranking as _cnn_ranking, RULE_ID as _RULE_ID,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rmsd(a, b):
    r = receptor_frame_rmsd_mols(a, b, allow_mcs=False, use_chirality=True)
    return r.rmsd if r is not None else None


from app.core.runtime_paths import get_agrodock_home, get_agrodock_root, resolve_dir, resolve_python_env

DIFFDOCK_PY = resolve_python_env("diffdock", env_vars=("AGRODOCK_DIFFDOCK_PYTHON",), fallback_import="e3nn") or str(get_agrodock_home() / "venvs/diffdock/bin/python")
DIFFDOCK_ENTRY = Path(__file__).resolve().parents[2] / "scripts" / "diffdock_seeded_entry.py"
DIFFDOCK_REPO = resolve_dir(["DiffDock", "DiffDock-1.1", "external/DiffDock", "external/DiffDock-1.1"], env_vars=("AGRODOCK_DIFFDOCK_DIR", "DIFFDOCK_PATH")) or (get_agrodock_root() / "external/DiffDock")


def _sha_text_local(text: str) -> str:
    import hashlib as _h
    return _h.sha256(text.encode('utf-8')).hexdigest()


def _run_diffdock_seed(seed, receptor_path, ligand_path, seed_dir):
    cmd = [DIFFDOCK_PY, str(DIFFDOCK_ENTRY), '--repo', str(DIFFDOCK_REPO),
           '--seed', str(seed), '--deterministic', '--',
           '--config', 'default_inference_args.yaml',
           '--protein_path', str(Path(receptor_path).resolve()),
           '--ligand', str(Path(ligand_path).resolve()),
           '--out_dir', str(seed_dir.resolve()),
           '--samples_per_complex', '10', '--batch_size', '10', '--inference_steps', '20']
    started = time.monotonic()
    def _classify(rc, stderr, files):
        if files:
            return None
        low = (stderr or '').lower()
        if 'out of memory' in low or 'oom' in low or 'cuda error: out of memory' in low:
            return f'aux_oom:{seed}'
        if rc not in (0, None):
            return f'aux_exec_failed:{seed}:rc={rc}'
        return f'aux_exec_no_sdf:{seed}'

    def _gpu_free_mib():
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                                '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10)
            return max(int(x) for x in r.stdout.split() if x.strip().isdigit())
        except Exception:
            return None

    gpu_free = _gpu_free_mib()
    wait_s = 0
    if gpu_free is not None and gpu_free < 2000:
        # R112: device busy -- bounded wait for free VRAM before launching.
        for _ in range(12):
            time.sleep(10)
            wait_s += 10
            gpu_free = _gpu_free_mib()
            if gpu_free is None or gpu_free >= 2000:
                break

    def _launch(batch, samples):
        c = list(cmd)
        c[c.index('--batch_size') + 1] = str(batch)
        c[c.index('--samples_per_complex') + 1] = str(samples)
        r = subprocess.run(c, cwd=str(DIFFDOCK_REPO), capture_output=True, text=True,
                           timeout=float(os.environ.get('AGRODOCK_AUX_TIMEOUT_S', '900')))
        return r, sorted(seed_dir.rglob('rank*_confidence*.sdf'))

    try:
        r, files = _launch(10, 10)
    except Exception as exc:
        return [], f'aux_exec_exception:{seed}:{str(exc)[:120]}', {
            'seed': seed, 'receptor': str(receptor_path), 'returncode': None,
            'wall_s': round(time.monotonic() - started, 2),
            'gpu_free_mib_before': gpu_free, 'gpu_wait_s': wait_s,
            'stdout_tail': '', 'stderr_tail': str(exc)[:400]}
    err = _classify(r.returncode, r.stderr, files)
    reduced = False
    if err and err.startswith('aux_oom:'):
        # R112: one bounded retry with a smaller inference batch; the output
        # distribution change is recorded in the receipt.
        try:
            r2, files2 = _launch(5, 5)
            reduced = True
            files = files2 or files
            err = _classify(r2.returncode, r2.stderr, files)
            r = r2
        except Exception as exc2:
            err = f'aux_oom_retry_exception:{seed}:{str(exc2)[:100]}'
    files = sorted(seed_dir.rglob('rank*_confidence*.sdf'))
    receipt = {
        'seed': seed, 'receptor': str(Path(receptor_path).resolve()),
        'receptor_sha256': _sha(Path(receptor_path)),
        'returncode': r.returncode,
        'wall_s': round(time.monotonic() - started, 2),
        'gpu_free_mib_before': gpu_free, 'gpu_wait_s': wait_s,
        'reduced_batch_retry': reduced,
        'command': cmd,
        'stdout_tail': (r.stdout or '')[-1200:],
        'stderr_tail': (r.stderr or '')[-1200:],
        'n_sdf': len(files),
    }
    return files, err, receipt


def execute_auxiliary(receptor_path, ligand_path, work_dir, seeds=(1701, 2718)):
    """Run real DiffDock-L seeds when the cache has no poses.

    If a raw receptor cannot be parsed by DiffDock (duplicate/conflicting atom
    identities), build the audited R102 receptor view and retry that seed once.
    The adaptation is case-free and its record is stored in the receipt.
    """
    started = time.monotonic()
    out = {}
    errors = []
    root = Path(work_dir) / 'aux_exec'
    view_path = None
    view_record = None
    seed_receipts = []
    rerun = os.environ.get('AGRODOCK_AUX_RERUN') == '1'
    # R114 cross-task reuse: identical (receptor sha, ligand sha, seed, engine
    # config) artifacts are copied from the cache instead of re-running; only
    # genuinely missing seeds ever go to the GPU.
    import shutil as _shutil
    _cache_root = None
    _cache_dir = os.environ.get('AGRODOCK_AUX_CACHE_DIR')
    _fp = None
    _cache_meta = None
    if _cache_dir:
        _cache_root = Path(_cache_dir)
        # R115 cache fingerprint: receptor + ligand + engine executable content +
        # model weights content + config file content + inference budget.
        def _hit(p):
            try: return _sha(Path(p))
            except OSError: return 'missing'
        _engine_sha = _sha(Path(DIFFDOCK_ENTRY))
        _weights = []
        for w in sorted(Path(DIFFDOCK_REPO).glob('workdir/v1.1/*/*.pt')):
            _weights.append(f'{w.name}:{_hit(w)}')
        _cfg_file = Path(DIFFDOCK_REPO) / 'default_inference_args.yaml'
        _cfg_sha = _hit(_cfg_file)
        _budget = {'det': True, 'samples': 10, 'batch': 10, 'steps': 20,
                   'reduced_retry': 'only_on_oom(batch5_samples5)'}
        _fp_material = '|'.join([_sha(Path(receptor_path)), _sha(Path(ligand_path)),
                                 _engine_sha, ';'.join(_weights), _cfg_sha,
                                 json.dumps(_budget, sort_keys=True)])
        _fp = _sha_text_local(_fp_material)
        _cache_meta = {'fingerprint': _fp, 'receptor_sha256': _sha(Path(receptor_path)),
                       'ligand_sha256': _sha(Path(ligand_path)),
                       'engine_sha256': _engine_sha,
                       'model_weights': _weights,
                       'config_sha256': _cfg_sha, 'budget': _budget,
                       'model_version': 'diffdock-L v1.1 (score+confidence EMA)'}
    for seed in seeds:
        d = root / f'seed{seed}'
        d.mkdir(parents=True, exist_ok=True)
        # R112 per-seed resume: a seed directory with committed poses is reused
        # verbatim; only genuinely missing/empty seeds are re-run.
        existing = sorted(d.rglob('rank*_confidence*.sdf')) if d.is_dir() else []
        if existing and not rerun:
            out[str(seed)] = [{'path': str(f), 'sha256': _sha(f)} for f in existing]
            seed_receipts.append({'seed': seed, 'resumed': True, 'n_sdf': len(existing),
                                  'sha256s': [x['sha256'][:12] for x in out[str(seed)]][:3]})
            continue
        # cache lookup (R114/R115: manifest-verified, completion-marked)
        if _cache_root is not None and _fp and not rerun:
            cdir = _cache_root / _fp / f'seed{seed}'
            _manifest = cdir / 'manifest.json'
            cached = []
            _cache_state = 'miss'
            if _manifest.is_file():
                try:
                    _m = json.loads(_manifest.read_text())
                    if _m.get('complete') and _m.get('fingerprint') == _fp:
                        _files = _m.get('files') or {}
                        _bad = [n for n, s in _files.items()
                                if not (cdir / n).is_file() or _sha(cdir / n) != s]
                        if not _bad and _files:
                            cached = [cdir / n for n in _files]
                            _cache_state = 'reused'
                        else:
                            _cache_state = 'stale_missing_or_modified'
                except (OSError, ValueError):
                    _cache_state = 'manifest_unreadable'
            if cached:
                (d / 'complex_0').mkdir(parents=True, exist_ok=True)
                copied = []
                for f in cached:
                    tgt = d / 'complex_0' / f.name
                    _shutil.copyfile(f, tgt)
                    copied.append({'path': str(tgt), 'sha256': _sha(tgt),
                                   'source': str(f)})
                out[str(seed)] = copied
                seed_receipts.append({'seed': seed, 'cache_reused': True,
                                      'cache_state': _cache_state,
                                      'fingerprint': _fp, 'n_sdf': len(copied),
                                      'source_dir': str(cdir),
                                      'cache_manifest': _cache_meta,
                                      'sha256s': [x['sha256'][:12] for x in copied][:3]})
                continue
            receipt_cache_note = _cache_state
        files, err, receipt = _run_diffdock_seed(seed, receptor_path, ligand_path, d)
        # store successful artifacts + manifest (R115 completion marker)
        if files and _cache_root is not None and _fp:
            try:
                cdir = _cache_root / _fp / f'seed{seed}'
                cdir.mkdir(parents=True, exist_ok=True)
                _manifest = {'fingerprint': _fp, 'seed': seed, 'complete': False,
                             'files': {}, 'meta': _cache_meta,
                             'reduced_batch_retry': bool(receipt.get('reduced_batch_retry'))}
                for f in files:
                    tgt = cdir / Path(f).name
                    _shutil.copyfile(f, tgt)
                    _manifest['files'][Path(f).name] = _sha(tgt)
                _manifest['complete'] = True
                _tmp = cdir / 'manifest.json.tmp'
                _tmp.write_text(json.dumps(_manifest, indent=1))
                _tmp.replace(cdir / 'manifest.json')
                receipt['cache_stored'] = str(cdir)
            except OSError:
                receipt['cache_store_failed'] = True
        used_view = False
        if not files:
            if view_path is None:
                try:
                    from app.services.diffdock_receptor_view import build_view
                    view_path = root / 'receptor_view.pdb'
                    view_record = build_view(Path(receptor_path), view_path)
                except Exception as exc:
                    errors.append(f'aux_receptor_view_failed:{seed}:{str(exc)[:120]}')
                    view_path = False
            if view_path:
                files, err2, receipt2 = _run_diffdock_seed(seed, view_path, ligand_path, d)
                receipt = {'raw_attempt': receipt, 'adapted_attempt': receipt2,
                           'receptor_view': view_record}
                err = err2 if not files else None
                used_view = True
        if err:
            errors.append(err)
        receipt['used_receptor_view'] = used_view
        seed_receipts.append(receipt)
        if not files:
            continue
        out[str(seed)] = [{'path': str(f), 'sha256': _sha(f)} for f in files]
    return out, errors, {
        'executed': True, 'seeds': list(seeds),
        'wall_s': round(time.monotonic() - started, 2),
        'command': 'DiffDock-L v1.1-L seeded entry, deterministic',
        'receptor_view': view_record,
        'seed_receipts': seed_receipts,
    }


def load_auxiliary_poses(spec, receptor_path=None, ligand_path=None, work_dir=None):
    """Load and verify the original two-seed SDFs, or execute them."""
    errors = []
    mols = {}
    aux_exec = None
    if not spec.get('aux_poses') and spec.get('execute_if_missing'):
        if not (receptor_path and ligand_path and work_dir):
            return {}, ['aux_exec_missing_inputs'], {'executed': False}
        files, exec_errors, meta = execute_auxiliary(receptor_path, ligand_path, work_dir,
                                                     tuple(spec.get('seeds') or (1701, 2718)))
        errors.extend(exec_errors)
        aux_exec = meta
        spec = dict(spec); spec['aux_poses'] = files
    for seed, files in (spec.get('aux_poses') or {}).items():
        seed_mols = []
        if not files:
            errors.append(f'aux_missing_seed:{seed}')
            continue
        for entry in files:
            p = Path(entry.get('path') or '')
            if not p.is_file():
                errors.append(f'aux_file_missing:{seed}:{p.name}')
                continue
            expected = entry.get('sha256')
            actual = _sha(p)
            if expected and expected != actual:
                errors.append(f'aux_file_sha_mismatch:{seed}:{p.name}')
                continue
            for mol in Chem.SDMolSupplier(str(p), removeHs=True, sanitize=False):
                if mol is not None:
                    seed_mols.append(mol)
        if not seed_mols:
            errors.append(f'aux_no_poses:{seed}')
        mols[str(seed)] = seed_mols
    if len(mols) < 2:
        errors.append('aux_seed_count_lt_2')
    return mols, errors, aux_exec


def _candidate_pool(results, work_dir, declared_smiles=None):
    """Return every parsed native record from both executed boxes."""
    pool = []
    for pid, res in results.items():
        ledger_path = Path(work_dir) / f'native_two_call_{pid}' / 'native_records_ledger.json'
        ledger = {}
        if ledger_path.is_file():
            try:
                ld = json.loads(ledger_path.read_text())
                ledger = {r.get('record_index'): r for r in ld.get('records') or []}
            except (OSError, ValueError):
                ledger = {}
        for pose in getattr(res, 'poses', []) or []:
            info = getattr(pose, 'interaction_summary', None) or {}
            record = info.get('native_record_index')
            if record is None:
                continue
            block = getattr(pose, 'sdf_content', None)
            if not block:
                continue
            mol = Chem.MolFromMolBlock(block, removeHs=True, sanitize=True)
            if mol is None:
                continue
            lr = ledger.get(record) or {}
            cnn = None
            try:
                cnn = float((lr.get('properties') or {}).get('CNNscore'))
            except (TypeError, ValueError):
                cnn = None
            pv = info.get('physical_validation') or {}
            state_smiles = None
            try:
                state_smiles = Chem.MolToSmiles(mol)
            except Exception:
                state_smiles = None
            state_ok = (declared_smiles is None or state_smiles == declared_smiles)
            pool.append({
                'pocket_id': pid,
                'record': int(record),
                'candidate_id': info.get('research_candidate_id'),
                'record_sha256': info.get('native_record_sha256') or lr.get('record_sha256'),
                'cnn': cnn,
                'mol': mol,
                'pose': pose,
                'physical': pv.get('status'),
                'physical_context_sha256': pv.get('context_sha256'),
                'state_smiles': state_smiles,
                'state_ok': state_ok,
                'qualified': pv.get('status') == 'pass' and state_ok,
            })
    return pool


def _validate(pool_candidate, receptor_path, work_dir, config):
    """Run the project's physical validator on one candidate; mutate its pose."""
    pose = pool_candidate.get('pose')
    if pose is None:
        return 'not_evaluated'
    pid = pool_candidate['pocket_id']
    record = pool_candidate['record']
    cfg = SimpleNamespace(
        center_x=float(pool_candidate.get('box_center', [0, 0, 0])[0]),
        center_y=float(pool_candidate.get('box_center', [0, 0, 0])[1]),
        center_z=float(pool_candidate.get('box_center', [0, 0, 0])[2]),
        size_x=float(getattr(config, 'size_x', 26.0)),
        size_y=float(getattr(config, 'size_y', 26.0)),
        size_z=float(getattr(config, 'size_z', 26.0)),
        system_class='noncovalent_small_molecule',
    )
    try:
        validate_poses([pose], str(receptor_path), cfg,
                       Path(work_dir) / f'native_full_pool_physical_{pid}_{record}')
    except Exception:
        return 'unknown'
    pv = (getattr(pose, 'interaction_summary', None) or {}).get('physical_validation') or {}
    status = pv.get('status')
    pool_candidate['physical'] = status
    pool_candidate['physical_context_sha256'] = pv.get('context_sha256')
    pool_candidate['qualified'] = status == 'pass'
    return status


def _validate_cnn_order(pool, pocket_id, receptor_path, work_dir, config, limit=5):
    """Lazily validate records in descending CNN order for one box.

    Returns (best_qualified, unknown).  A clear ``fail`` advances to the next
    record; the first validation that cannot be decided (unknown/not_evaluated)
    stops the scan and is reported as an abstain, per decision_rule_lock.json.
    """
    best = None
    for c in _cnn_ranking(pool, pocket_id)[:limit]:
        status = c.get('physical')
        if status not in ('pass', 'fail'):
            status = _validate(c, receptor_path, work_dir, config)
        if status == 'pass':
            best = c
            break
        if status == 'fail':
            continue
        return None, True
    return best, False


def _declared_smiles(start_sdf):
    try:
        m = Chem.MolFromMolFile(str(start_sdf), removeHs=True, sanitize=True)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def select_full_pool(results, pockets, work_dir, receptor_path, start_sdf, config, spec):
    """Compute support, validate lazily, and run the shared pure decision.

    When ``spec['anchor_mode'] == 'A2Q'`` the selector bypasses auxiliary
    evidence entirely and publishes the highest-CNN physically-qualified
    native record across the actual pool as the formal anchor.
    """
    spec = dict(spec or {})
    if spec.get('anchor_mode') == 'A2Q':
        return _select_a2q_anchor(results, pockets, work_dir, receptor_path, start_sdf, config, spec)
    aux_mols, errors, aux_exec = load_auxiliary_poses(
        spec, receptor_path, start_sdf, work_dir)
    aux_state = 'available' if (aux_mols and not errors) else 'invalid'
    declared = _declared_smiles(start_sdf)
    pool = _candidate_pool(results, work_dir, declared_smiles=declared)
    boxes = {f'p{i}': p.get('center') for i, p in enumerate(pockets, 1)}
    for c in pool:
        c['box_center'] = boxes.get(c['pocket_id'], [0, 0, 0])
    if aux_state == 'available':
        for c in pool:
            per = []
            for seed, mols in aux_mols.items():
                best = None
                for m in mols:
                    d = _rmsd(c['mol'], m)
                    if d is not None and (best is None or d < best):
                        best = d
                per.append(best)
            c['support_rmsd'] = [round(x, 4) if x is not None else None for x in per]
            c['supported'] = all(x is not None and x <= 2.0 for x in per)
    else:
        for c in pool:
            c['support_rmsd'] = []
            c['supported'] = False

    # The native baseline normally assesses each delivered record; if the
    # anchor is still unassessed, validate it once before the decision.
    from app.services.native_decision import find_anchor as _find_anchor
    anchor = _find_anchor(pool)
    if anchor is None and pool:
        first = sorted(pool, key=lambda c: (0 if c['pocket_id'] == 'p1' else 1, c['record']))[0]
        _validate(first, receptor_path, work_dir, config)
        anchor = _find_anchor(pool)

    # Validate the single supported basin's representatives (and mark unknown),
    # or lazily validate the CNN leaders when there is no basin at all.
    supported = [c for c in pool if c.get('supported')]
    basins = _build_basins(supported, lambda a, b: _rmsd(a, b)) if supported else []
    validation_unknown = {}
    if supported and len(basins) == 1:
        for c in basins[0]:
            if c.get('physical') not in ('pass', 'fail'):
                _validate(c, receptor_path, work_dir, config)
    elif aux_state == 'available' and not supported:
        for pid in ('p1', 'p2'):
            _best, unknown = _validate_cnn_order(
                pool, pid, receptor_path, work_dir, config)
            if unknown:
                validation_unknown[pid] = True
    elif aux_state != 'available':
        for pid in ('p1', 'p2'):
            _best, unknown = _validate_cnn_order(
                pool, pid, receptor_path, work_dir, config)
            if unknown:
                validation_unknown[pid] = True

    chosen, decision = decide_pool(
        pool,
        rmsd_fn=lambda a, b: _rmsd(a, b),
        native_preservation=spec.get('native_preservation'),
        aux_state=aux_state,
        validation_unknown=validation_unknown,
        aux_errors=errors,
    )
    decision.update({
        'aux_seeds': {s: len(v) for s, v in aux_mols.items()},
        'aux_execution': aux_exec,
        'declared_smiles': declared,
        'pool_size': len(pool),
        'boxes': boxes,
    })
    return chosen, decision


def _select_a2q_anchor(results, pockets, work_dir, receptor_path, start_sdf, config, spec):
    """R108: publish the highest-CNN qualified record as the A2Q formal anchor."""
    declared = _declared_smiles(start_sdf)
    pool = _candidate_pool(results, work_dir, declared_smiles=declared)
    boxes = {f'p{i}': p.get('center') for i, p in enumerate(pockets, 1)}
    for c in pool:
        c['box_center'] = boxes.get(c['pocket_id'], [0, 0, 0])
    decision = {
        'rule_id': 'a2q-anchor-v1', 'anchor_mode': 'A2Q',
        'action': 'keep_anchor', 'reason': 'no_qualified_record',
        'declared_smiles': declared, 'pool_size': len(pool), 'boxes': boxes,
    }
    if not pool:
        decision['reason'] = 'empty_native_pool'
        return None, decision
    ranked = sorted(
        [c for c in pool if c.get('cnn') is not None],
        key=lambda c: (-float(c['cnn']),
                       0 if c['pocket_id'] == 'p1' else 1,
                       int(c.get('record') or 0)))
    decision['cnn_ranking'] = [_pack(c) for c in ranked[:10]]
    chosen = None
    abstain_reason = None
    for c in ranked[:10]:
        status = c.get('physical')
        if status not in ('pass', 'fail'):
            status = _validate(c, receptor_path, work_dir, config)
        if status == 'pass':
            chosen = c
            break
        if status == 'fail':
            continue
        abstain_reason = c
        break
    if chosen is not None:
        decision.update({'action': 'publish', 'reason': 'a2q_highest_qualified',
                         'chosen': _pack(chosen)})
        return chosen, decision
    if abstain_reason is not None:
        decision.update({'action': 'keep_anchor',
                         'reason': 'a2q_cnn_validation_unknown',
                         'abstain_candidate': _pack(abstain_reason)})
    else:
        decision.update({'action': 'keep_anchor', 'reason': 'no_qualified_record'})
    return None, decision



def _pack(c):
    if c is None:
        return None
    return {k: c.get(k) for k in (
        'pocket_id', 'record', 'candidate_id', 'record_sha256', 'cnn',
        'physical', 'physical_context_sha256', 'supported', 'support_rmsd')}
