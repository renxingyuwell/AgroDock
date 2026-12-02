"""Publish terminal status only after durable results and research evidence agree."""
import hashlib
import html
import json
import logging
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

logger = logging.getLogger(__name__)


def write_json_atomically(path, value):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, ensure_ascii=False, indent=1).encode())
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def publish_pocket_bundle(root):
    """Rebuild a task-level package from committed results and pocket receipts."""
    root = Path(root).resolve()
    cache = json.loads((root / 'result_cache.json').read_text())
    # The task list may omit null fields or coerce booleans to integers.
    summary = cache['multi_pocket_summary']
    decision = cache['research_decision']
    decision_id = decision['decision_id']
    primary = summary['formal_decision']['primary']
    aux_only = primary in ('aux_two_seed', 'cofold_holo')
    pockets = {f'p{i}': call for i, call in enumerate(summary.get('calls') or [], 1)}
    if aux_only:
        # R112/R116 aux / cofold delivery: receptor/ligand come from the task-level
        # native_inputs copy (with a fallback to the first native pocket's copy).
        rec_path = root / 'native_inputs/receptor.pdb'
        if not rec_path.is_file():
            import glob as _g
            cands = sorted(_g.glob(str(root / 'native_two_call_p*/native_inputs/receptor.pdb')))
            if cands:
                rec_path = Path(cands[0])
        lig_start_path = root / 'start.sdf'
        if not lig_start_path.is_file():
            lig_start_path = root / 'native_inputs/ligand_start.sdf'
        files = {
            'inputs/receptor.pdb': rec_path.read_bytes(),
            'inputs/ligand_start.sdf': lig_start_path.read_bytes(),
        }
    else:
        primary_root = root / f'native_two_call_{primary}'
        files = {
            'inputs/receptor.pdb': (primary_root / 'native_inputs/receptor.pdb').read_bytes(),
            'inputs/ligand_start.sdf': (primary_root / 'native_inputs/ligand_start.sdf').read_bytes(),
        }
    for pocket, call in pockets.items():
        files[f'pockets/{pocket}/attempt.json'] = json.dumps(call, ensure_ascii=False).encode()
        work = root / f'native_two_call_{pocket}'
        for name in ('native_command.json', 'native_out.sdf', 'native_records_ledger.json'):
            member = work / name
            if member.is_file():
                files[f'pockets/{pocket}/{name}'] = member.read_bytes()

    candidates = []
    for pose in cache['poses']:
        info = pose['interaction_summary']
        candidate_id = info['research_candidate_id']
        name = f'candidate-{candidate_id}.sdf'
        sdf = pose['sdf_content'].encode()
        if name in files and files[name] != sdf:
            raise ValueError('conflicting_scientific_candidate_id')
        if name in files:
            continue
        files[name] = sdf
        candidates.append({
            'candidate_id': candidate_id, 'pocket_id': info['pocket_id'],
            'pocket_role': info['site_role'], 'mode': pose['mode'],
            'record_index': info.get('native_record_index'),
            'state': (info.get('ligand_microstate') or {}).get('smiles'),
            'physical': (info.get('physical_validation') or {}).get('status'),
            'paired_receptor_sha256': info.get('paired_receptor_sha256'),
        })

    required_ids = {summary['formal_decision'].get(k)
                    for k in ('primary_candidate_id', 'alternate_candidate_id')} - {None}
    if not required_ids.issubset({row['candidate_id'] for row in candidates}):
        raise ValueError('formal_or_alternate_candidate_missing')
    receptor_sha = hashlib.sha256(files['inputs/receptor.pdb']).hexdigest()
    if any(row['paired_receptor_sha256'] != receptor_sha for row in candidates):
        raise ValueError('pocket_candidate_receptor_mismatch')

    published = {**summary, 'schema': 'research-pocket-package-v2',
                 'decision_id': decision_id, 'receptor_sha256': receptor_sha}
    files['decision.json'] = json.dumps(published, ensure_ascii=False, indent=1).encode()
    files['candidates.json'] = json.dumps(candidates, ensure_ascii=False, indent=1).encode()

    # R116 科研闭环补充交付：受控弛豫坐标、逐原子互作列表、结构/复合体置信分析及定点突变证据门控
    for analysis_key, filename in (
        ('structure_complex_profile', 'analysis/structure_complex_profile.json'),
        ('evidence_readiness', 'analysis/evidence_readiness.json'),
        ('mutagenesis_plan', 'analysis/mutagenesis_plan.json'),
        ('atomic_interactions_primary', 'analysis/atomic_interactions_primary.json'),
    ):
        if cache.get(analysis_key) is not None:
            files[filename] = json.dumps(cache[analysis_key], ensure_ascii=False, indent=1).encode()

    relax_dir = root / 'crystal_grade_relax'
    relaxed_rec = relax_dir / 'relaxed_receptor.pdb'
    relaxed_sdf = relax_dir / 'relaxed_pose.sdf'
    if relaxed_rec.is_file():
        files['relaxation/relaxed_receptor.pdb'] = relaxed_rec.read_bytes()
    if relaxed_sdf.is_file():
        files['relaxation/relaxed_pose.sdf'] = relaxed_sdf.read_bytes()
    if cache.get('crystal_relaxation') is not None:
        files['relaxation/crystal_relaxation.json'] = json.dumps(
            cache['crystal_relaxation'], ensure_ascii=False, indent=1
        ).encode()

    title = 'AgroDock 分子对接科研包'
    files['report.html'] = (f'<!doctype html><meta charset="utf-8"><title>{title}</title>'
                            f'<h1>{title}</h1><pre>' +
                            html.escape(files['decision.json'].decode()) + '</pre>').encode()
    files['checksums.json'] = json.dumps({name: hashlib.sha256(data).hexdigest()
                                          for name, data in files.items()}, sort_keys=True).encode()

    # Publish the manifest last. A reader can only see complete, content-addressed files.
    with NamedTemporaryFile(dir=root, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
                for name, data in sorted(files.items()):
                    archive.writestr(name, data)
            stream.flush()
            zip_sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
            archive_path = root / f'research_bundle_pockets_{zip_sha}.zip'
            temporary.replace(archive_path)
        finally:
            temporary.unlink(missing_ok=True)
    record = {'decision_id': decision_id, 'zip': str(archive_path), 'zip_sha256': zip_sha,
              'html_member': 'report.html', 'report_sha256': hashlib.sha256(files['report.html']).hexdigest(),
              'protocol': 'native_two_call'}
    write_json_atomically(root / 'research_latest.json', record)
    return record


def publish_fast_bundle(root, task=None, cache=None):
    """Build a complete, integrity-verified research bundle for AgroDock-Fast/Standard tasks."""
    root = Path(root).resolve()
    if cache is None:
        cache = json.loads((root / 'result_cache.json').read_text(encoding='utf-8'))
    decision = cache.get('research_decision') or (task or {}).get('research_decision') or {}
    decision_id = str(decision.get('decision_id') or f"fast-{root.name}")

    rec_candidates = [
        root / 'native_inputs' / 'receptor.pdb',
        root / 'fast_p1' / 'native_inputs' / 'receptor.pdb',
        root / 'fast_p2' / 'native_inputs' / 'receptor.pdb',
    ]
    rec_path = next((p for p in rec_candidates if p.is_file()), None)
    lig_candidates = [
        root / 'start.sdf',
        root / 'native_inputs' / 'ligand_start.sdf',
        root / 'native_inputs' / 'smiles_start.sdf',
        root / 'fast_p1' / 'native_inputs' / 'ligand_start.sdf',
    ]
    lig_path = next((p for p in lig_candidates if p.is_file()), None)

    files = {}
    if rec_path is not None:
        files['inputs/receptor.pdb'] = rec_path.read_bytes()
    if lig_path is not None:
        files['inputs/ligand_start.sdf'] = lig_path.read_bytes()
    receptor_sha = hashlib.sha256(files['inputs/receptor.pdb']).hexdigest() if 'inputs/receptor.pdb' in files else None

    for box_idx in range(1, 5):
        bdir = root / f'fast_p{box_idx}'
        if not bdir.is_dir():
            continue
        for fname in ('native_command.json', 'native_out.sdf'):
            fp = bdir / fname
            if fp.is_file():
                files[f'boxes/box_{box_idx}/{fname}'] = fp.read_bytes()

    poses = list(cache.get('poses') or [])
    candidates = []
    seen_ids = set()
    for idx, pose in enumerate(poses):
        info = pose.get('interaction_summary') if isinstance(pose, dict) else getattr(pose, 'interaction_summary', None)
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except Exception:
                info = {}
        info = info or {}
        cid = info.get('research_candidate_id') or f"fast_pose_{idx + 1}"
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        sdf_txt = pose.get('sdf_content') if isinstance(pose, dict) else getattr(pose, 'sdf_content', '')
        sdf_bytes = str(sdf_txt or '').encode('utf-8')
        if sdf_bytes:
            files[f'candidate-{cid}.sdf'] = sdf_bytes
        candidates.append({
            'candidate_id': cid,
            'pocket_id': info.get('fast_box_index') or 1,
            'mode': pose.get('mode') if isinstance(pose, dict) else getattr(pose, 'mode', idx + 1),
            'affinity': pose.get('affinity') if isinstance(pose, dict) else getattr(pose, 'affinity', None),
            'cnn_pose_score': info.get('cnn_pose_score'),
            'cnn_affinity': info.get('cnn_affinity'),
            'prepared_state_id': (info.get('ligand_microstate') or {}).get('chemical_state_id') or decision.get('declared_state_check', {}).get('expected_state_id'),
            'state': (info.get('ligand_microstate') or {}).get('smiles'),
            'physical': (info.get('physical_validation') or {}).get('status'),
            'paired_receptor_sha256': info.get('paired_receptor_sha256') or receptor_sha,
            'identity_provenance': {'source': 'agrodock_fast_pipeline'},
        })

    # TOP1 复合物 PDB 与 2D SVG
    if poses and rec_path is not None:
        try:
            from app.modules.reporting.structure_bundle import build_top1_complex_pdb
            files['top1_complex.pdb'] = build_top1_complex_pdb(
                files['inputs/receptor.pdb'].decode('utf-8', errors='replace'),
                poses[0],
                task_id=(task or {}).get('task_id') or root.name,
            ).encode('utf-8')
        except Exception:
            pass
        top_sdf = poses[0].get('sdf_content') if isinstance(poses[0], dict) else getattr(poses[0], 'sdf_content', None)
        if top_sdf:
            try:
                from app.modules.analysis.interaction_diagram import generate_interaction_diagram
                svg_txt = generate_interaction_diagram(
                    ligand_sdf=str(top_sdf),
                    receptor_pdb_path=str(rec_path),
                    title=f"AgroDock 2D Interaction Diagram ({root.name[:8]})",
                    interactions=cache.get('atomic_interactions_primary'),
                )
                if svg_txt and '<svg' in svg_txt:
                    files['2d_interaction.svg'] = svg_txt.encode('utf-8')
            except Exception:
                pass
        try:
            from app.modules.reporting.structure_bundle import build_pymol_script
            _pri_cid_pml = decision.get('primary_candidate_id') or (candidates[0]['candidate_id'] if candidates else 'pose1')
            _pri_sdf_arc = f'candidate-{_pri_cid_pml}.sdf'
            _top_sm = poses[0].get('interaction_summary') if isinstance(poses[0], dict) else getattr(poses[0], 'interaction_summary', {}) or {}
            _pml_txt = build_pymol_script(
                receptor_file='inputs/receptor.pdb',
                ligand_file=_pri_sdf_arc if _pri_sdf_arc in files else 'inputs/ligand_start.sdf',
                binding_residues=list(_top_sm.get('contact_residues') or []),
                hbond_residues=list(_top_sm.get('hydrogen_bonds') or []),
                task_id=root.name,
            )
            files['pymol_view.pml'] = _pml_txt.encode('utf-8')
        except Exception:
            pass

    files['decision.json'] = json.dumps({
        'schema': 'research-fast-package-v1',
        'brand': 'AgroDock',
        'tier': (task or {}).get('tier') or 'fast',
        'decision_id': decision_id,
        'receptor_sha256': receptor_sha,
        'research_decision': decision,
        'fast_pipeline_meta': cache.get('fast_pipeline_meta') or {},
    }, ensure_ascii=False, indent=1).encode('utf-8')
    files['candidates.json'] = json.dumps(candidates, ensure_ascii=False, indent=1).encode('utf-8')

    def _scrub_paths(obj):
        root_str = str(root.resolve())
        if isinstance(obj, dict):
            return {k: _scrub_paths(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_scrub_paths(v) for v in obj]
        if isinstance(obj, str):
            if root_str and root_str in obj:
                rel = obj.replace(root_str, ".").lstrip("/")
                return rel or "."
            obj = re.sub(r"/home/[^/\s]+/\.agrodock/workspace/(?:results|uploads|cache)/[^\s\"'<>]+/", "./", obj)
            obj = re.sub(r"/home/[^/\s]+/\.agrodock/workspace/(?:results|uploads|cache)/[^\s\"'<>]+", "./artifact", obj)
            return re.sub(r"/home/[^/\s]+/[^\s\"'<>]+", lambda m: Path(m.group(0)).name, obj)
        return obj

    for key, fname in (
        ('structure_complex_profile', 'analysis/structure_complex_profile.json'),
        ('evidence_readiness', 'analysis/evidence_readiness.json'),
        ('mutagenesis_plan', 'analysis/mutagenesis_plan.json'),
        ('atomic_interactions_primary', 'analysis/atomic_interactions_primary.json'),
        ('agro_trust_gate', 'analysis/agro_trust_gate.json'),
        ('receptor_preparation_manifest', 'analysis/receptor_preparation_manifest.json'),
        ('design_analysis', 'analysis/design_analysis.json'),
        ('druggability', 'analysis/druggability.json'),
        ('p4_analysis', 'analysis/p4_analysis.json'),
    ):
        val = cache.get(key) if cache.get(key) is not None else (task or {}).get(key)
        if val is not None:
            files[fname] = json.dumps(_scrub_paths(val), ensure_ascii=False, indent=1, default=str).encode('utf-8')

    cfg_dict = (task or {}).get('config') or {}
    cx = cfg_dict.get('center_x')
    cy = cfg_dict.get('center_y')
    cz = cfg_dict.get('center_z')
    sx = cfg_dict.get('size_x', 26.0)
    sy = cfg_dict.get('size_y', 26.0)
    sz = cfg_dict.get('size_z', 26.0)
    seed_v = int(cfg_dict.get('seed') or 42)
    tier_v = str((task or {}).get('tier') or cfg_dict.get('tier') or 'fast')
    center_flag = f" --center {float(cx):.2f} {float(cy):.2f} {float(cz):.2f}" if None not in (cx, cy, cz) else ""
    repro_lines = [
        "#!/usr/bin/env bash",
        "# AgroDock reproducible docking script",
        "set -euo pipefail",
        f"# Task ID: {root.name}",
        f"# Decision ID: {decision_id}",
        f"agrodock dock --receptor inputs/receptor.pdb --ligand inputs/ligand_start.sdf --tier {tier_v}{center_flag} --size {float(sx):.1f} {float(sy):.1f} {float(sz):.1f} --seed {seed_v} --out-dir ./repro_out",
    ]
    files['reproduce.sh'] = ('\n'.join(repro_lines) + '\n').encode('utf-8')

    # 若任务目录内已存在 HTML 报告则内嵌，否则生成完整交互式结构化 HTML 报告
    html_bytes = None
    existing_html = root / f'docking_report_{root.name}.html'
    if existing_html.is_file():
        html_bytes = existing_html.read_bytes()
    else:
        try:
            from app.modules.reports.html_report_generator import HTMLReportGenerator
            from app.services.docking_service import DockingConfig, DockingPose, DockingResult
            from dataclasses import fields as _dc_fields
            allowed_cfg = {f.name for f in _dc_fields(DockingConfig)}
            safe_cfg = DockingConfig(**{k: v for k, v in cfg_dict.items() if k in allowed_cfg})
            pose_objs = [
                p if not isinstance(p, dict) else DockingPose(**{
                    k: v for k, v in p.items()
                    if k in {f.name for f in _dc_fields(DockingPose)}
                })
                for p in (cache.get('poses') or [])
            ]
            raw_log = str(cache.get('log_content') or '')
            clean_log = '\n'.join(
                ln for ln in raw_log.splitlines()
                if 'libtinfo.so' not in ln and 'space-groups.txt' not in ln and 'Open Babel Warning' not in ln
            )
            res_obj = DockingResult(
                success=bool(cache.get('success', True)),
                poses=pose_objs,
                log_content=clean_log,
            )
            for _extra in ('design_analysis', 'p4_analysis', 'druggability', 'agro_trust_gate', 'research_decision'):
                _val = (task or {}).get(_extra) if (task or {}).get(_extra) is not None else cache.get(_extra)
                if _val is not None:
                    try:
                        setattr(res_obj, _extra, _val)
                    except Exception:
                        pass
            tmp_html = root / f'docking_report_{root.name}.html'
            _pri_cid = decision.get('primary_candidate_id') or (candidates[0]['candidate_id'] if candidates else None)
            _active_ident = (
                {
                    'candidate_id': _pri_cid,
                    'mode': 1,
                    'chemical_state_id': candidates[0].get('chemical_state_id') if candidates else None,
                    'sdf_sha256': candidates[0].get('sdf_sha256') if candidates else None,
                    'receptor_sha256': receptor_sha,
                    'is_formal_delivery': True,
                }
                if _pri_cid else None
            )
            ok = HTMLReportGenerator().generate_html_report(
                output_path=str(tmp_html),
                task_id=root.name,
                docking_result=res_obj,
                config=safe_cfg,
                issues=(task or {}).get('issues'),
                active_candidate=_active_ident,
            )
            if ok and tmp_html.is_file():
                _raw_html = tmp_html.read_text(encoding='utf-8', errors='ignore')
                _clean_html = _scrub_paths(_raw_html)
                tmp_html.write_text(_clean_html, encoding='utf-8')
                html_bytes = _clean_html.encode('utf-8')
        except Exception as exc:
            logger.warning("Fast bundle HTML report generation failed: %s", exc, exc_info=True)
            html_bytes = None
    if not html_bytes:
        title = 'AgroDock 分子对接科研报告'
        html_bytes = (
            f'<!doctype html><meta charset="utf-8"><title>{title}</title>'
            f'<h1>{title}</h1><p>Task: {html.escape(root.name)}</p>'
            f'<pre>{html.escape(json.dumps(_scrub_paths(json.loads(files["decision.json"])), ensure_ascii=False, indent=2))}</pre>'
        ).encode('utf-8')
    files['report.html'] = html_bytes
    files['checksums.json'] = json.dumps({
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }, sort_keys=True).encode('utf-8')

    with NamedTemporaryFile(dir=root, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
                for name, data in sorted(files.items()):
                    archive.writestr(name, data)
            stream.flush()
            zip_sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
            archive_path = root / f'research_bundle_fast_{zip_sha}.zip'
            temporary.replace(archive_path)
        finally:
            temporary.unlink(missing_ok=True)
    record = {
        'decision_id': decision_id,
        'zip': str(archive_path),
        'zip_sha256': zip_sha,
        'html_member': 'report.html',
        'report_sha256': hashlib.sha256(files['report.html']).hexdigest(),
        'protocol': 'agrodock_fast',
    }
    write_json_atomically(root / 'research_latest.json', record)
    return record


def restore_research_decision(task, work_dir):
    """Recover legacy terminal metadata only from a verified published bundle."""
    if task.get('status') not in {'completed', 'failed'} or task.get('research_decision'):
        return
    root = Path(work_dir)
    cache = json.loads((root / 'result_cache.json').read_text())
    result = SimpleNamespace(success=cache.get('success'), poses=cache.get('poses', []),
                             research_decision=cache.get('research_decision'))
    fields = publication_fields(result, 'research', root)
    if fields['status'] != task['status']:
        raise ValueError('persisted_task_status_mismatch')
    task['research_decision'] = result.research_decision


def publication_fields(result, mode, work_dir):
    root = Path(work_dir).resolve()
    cache = json.loads((root / 'result_cache.json').read_text())
    if bool(cache.get('success')) != bool(result.success):
        raise ValueError('result_cache_success_mismatch')
    if result.success and not result.poses:
        raise ValueError('successful_result_requires_candidates')
    if mode == 'research':
        decision = result.research_decision
        # R51/E: the cache is JSON (tuples/sets become lists), so a Python object
        # comparison reports a false mismatch.  Compare the serialized forms.
        try:
            _persisted = json.dumps(cache.get('research_decision'), sort_keys=True)
            _live = json.dumps(decision, sort_keys=True) if decision else None
        except (TypeError, ValueError):
            _persisted, _live = None, None
        if not decision or _persisted is None or _persisted != _live:
            raise ValueError('final_research_decision_not_persisted')
        latest = json.loads((root / 'research_latest.json').read_text())
        if latest.get('decision_id') != decision.get('decision_id'):
            raise ValueError('research_publication_decision_mismatch')
        for key, digest_key in [('zip', 'zip_sha256'), ('bundle', 'report_sha256')]:
            artifact = Path(latest[key]).resolve()
            if key == 'bundle':
                artifact = artifact / 'report.html'
            if not artifact.is_relative_to(root):
                raise ValueError('research_publication_path_outside_attempt')
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != latest[digest_key]:
                raise ValueError('research_publication_artifact_mismatch')
    return {'status': 'completed' if result.success else 'failed', 'success': bool(result.success)}
