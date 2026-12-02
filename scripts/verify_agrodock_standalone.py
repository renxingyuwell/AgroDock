#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone self-verification suite for AgroDock isolation, APIs, and compliance."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

# Pin standalone root to verify self-contained runtime execution
os.environ["AGRODOCK_ROOT"] = str(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "backend"))

_HOME_PATH_RE = re.compile(r"/home/[a-zA-Z0-9._-]+/")
_CDN_RE = re.compile(r"(?:cdn\.plot\.ly|cdn\.jsdelivr\.net/npm/chart\.js)", re.I)
_COPYLEFT_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+(?:plip|openbabel|pybel)\b", re.M)


def main() -> int:
    from agrodock.profiles import resolve_profiles
    from agrodock.runtime import verify_freeze_integrity
    from agrodock.server import app
    from app.modules.analysis.plip_analyzer import PLIPAnalyzer
    from fastapi.testclient import TestClient

    # 1. Static repository compliance audit
    hardcoded_hits = []
    cdn_hits = []
    copyleft_import_hits = []

    files_to_scan = []
    for sub in ("agrodock", "core", "backend", "frontend", "scripts", "deploy", ".github", "docs", "benchmarks"):
        d = ROOT / sub
        if d.is_dir():
            files_to_scan.extend(p for p in d.rglob("*") if p.is_file())
    for root_name in ("README.md", "README_zh.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md", "CITATION.cff", "THIRD_PARTY_LICENSES.md", "pyproject.toml"):
        rp = ROOT / root_name
        if rp.is_file():
            files_to_scan.append(rp)

    for required_doc in (
        "README.md",
        "README_zh.md",
        "docs/user_guide_en.md",
        "docs/user_guide_zh.md",
        "frontend/lib/i18n.tsx",
        "frontend/app/agrodock/guide/page.tsx",
    ):
        assert (ROOT / required_doc).is_file(), f"Missing documentation or UI guide file: {required_doc}"

    for p in files_to_scan:
        if any(part in p.parts for part in ("__pycache__", "node_modules", ".next", ".git")):
            continue
        if p.suffix not in (".py", ".ts", ".tsx", ".json", ".sh", ".yml", ".yaml", ".toml", ".md", ".cff", ".R") and not p.name.startswith("Dockerfile"):
            continue
        rel = str(p.relative_to(ROOT))
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if _HOME_PATH_RE.search(txt):
            hardcoded_hits.append(rel)
        if _CDN_RE.search(txt):
            cdn_hits.append(rel)
        if p.suffix == ".py" and _COPYLEFT_IMPORT_RE.search(txt):
            copyleft_import_hits.append(rel)

    assert not hardcoded_hits, f"Found hardcoded host home paths: {hardcoded_hits}"
    assert not cdn_hits, f"Found external CDN dependencies: {cdn_hits}"
    assert not copyleft_import_hits, f"Found direct copyleft imports: {copyleft_import_hits}"

    # 2. Frozen core module SHA-256 verification
    freeze = verify_freeze_integrity()
    assert freeze["ok"], f"Freeze verification failed: {freeze}"

    # 3. Hardware and tier profile detection
    profiles = resolve_profiles("auto")
    assert profiles["brand"] == "AgroDock"

    # 4. External PLIP CLI subprocess XML execution
    assert PLIPAnalyzer.is_available(), "External plip CLI not found"
    demo_rec = ROOT / "assets/demos/mut_cytb_azo/cytb_matched_wt.pdb"
    demo_lig = ROOT / "assets/demos/mut_cytb_azo/wt_fixed_pose.sdf"
    plip_res = PLIPAnalyzer.analyze_complex(str(demo_rec), demo_lig.read_text(encoding="utf-8"))
    assert plip_res.get("success") is True, f"PLIP CLI subprocess analysis failed: {plip_res}"

    # 5. FastAPI standalone route checks
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200 and r_health.json().get("freeze_sha_matched") is True

    r_prof = client.get("/api/agro/profiles")
    assert r_prof.status_code == 200 and len(r_prof.json().get("profiles", [])) == 3

    r_demos = client.get("/api/agro/demo-cases")
    assert r_demos.status_code == 200
    demo_cases = r_demos.json().get("cases", [])
    demo_ids = {c.get("case_id") for c in demo_cases}
    assert len(demo_cases) >= 7 and "herb_5ywg" in demo_ids and all(c.get("available") for c in demo_cases), demo_cases

    r_smiles = client.post("/api/validate-smiles", json={"smiles": "CCO"})
    assert r_smiles.status_code == 200 and r_smiles.json().get("valid") is True, r_smiles.text

    # 6. Built-in demo mechanism audits (covalent & metabolism, bilingual guidance)
    r_mech = client.post("/api/agro/mech-audit", data={"pillar": "covalent", "tier": "fast", "demo_case_id": "mech_3_covalent"})
    assert r_mech.status_code == 200, r_mech.text
    d_mech = r_mech.json()
    assert (d_mech.get("guidance") or {}).get("headline_zh") and (d_mech.get("guidance") or {}).get("action_items"), "Missing mech_3 guidance"

    r_mech4 = client.post("/api/agro/mech-audit", data={"pillar": "metabolism", "tier": "fast", "demo_case_id": "mech_4_cyp"})
    assert r_mech4.status_code == 200, r_mech4.text
    d_mech4 = r_mech4.json()
    assert (d_mech4.get("guidance") or {}).get("headline_zh") and (d_mech4.get("guidance") or {}).get("action_items"), "Missing mech_4 guidance"

    r_mech_en = client.post("/api/agro/mech-audit", data={"pillar": "covalent", "tier": "fast", "lang": "en", "demo_case_id": "mech_3_covalent"})
    assert r_mech_en.status_code == 200, r_mech_en.text
    d_mech_en = r_mech_en.json()
    assert d_mech_en.get("lang") == "en" and "NAC" in str((d_mech_en.get("guidance") or {}).get("headline_zh") or ""), d_mech_en.get("guidance")

    # 7. Resistance mutation scan, applicability domain checks, and bilingual HTML/MD reports
    import app.modules.reports.agro_guidance_builder as guidance_mod
    from app.modules.reports.agro_guidance_builder import build_mutation_item_guidance
    from app.modules.reports.candidate_pdf import (
        _classify_pdf_usability,
        _extract_microenv_flags,
        _rows,
        build_candidate_pdf,
    )
    from app.modules.reports.md_report_generator import MDReportGenerator

    assert not hasattr(guidance_mod, "build_fast_docking_guidance"), "Unexpected legacy Fast docking guidance helper"
    assert not hasattr(guidance_mod, "render_fast_docking_report_html"), "Unexpected legacy Fast HTML helper"

    g_distal = build_mutation_item_guidance(
        mutation_id="A:ALA301SER", wt_d=22.7, mut_d=22.7, shell_tier="distal",
        binding_axis_ddg_kcal=0.0, integrated_disruption_score=0.0, mechanism_classification="distal_non_perturbing",
    )
    assert g_distal["domain_status"] == "out_of_binding_domain" and g_distal["ntsr_followup_recommended"] is True
    g_flex = build_mutation_item_guidance(
        mutation_id="A:GLY399ALA", wt_d=3.3, mut_d=2.1, shell_tier="first_shell",
        binding_axis_ddg_kcal=1.1, integrated_disruption_score=1.1, rotatable_bonds=8, allow_local_ifd=False,
    )
    assert g_flex["flexible_ligand_ifd_warning"] is True

    def _mock_local_min(unmin_pdb, specs, output_pdb, **_kwargs):
        shutil.copyfile(str(unmin_pdb), str(output_pdb))
        return {
            "available": True,
            "optimized": True,
            "backbone_fixed": True,
            "mode": "mocked_ci",
            "relaxed_residues": 0,
            "output_path": str(output_pdb),
        }

    with (
        mock.patch("app.modules.analysis.virtual_mutation._local_sphere_minimize_mutant", side_effect=_mock_local_min),
        mock.patch("app.modules.analysis.virtual_mutation._gnina_score_only", return_value={"vinardo": -6.2, "cnnscore": 0.61, "cnnaffinity": 5.8}),
    ):
        r_mut = client.post(
            "/api/agro/mutation-scan",
            data={"demo_case_id": "mut_cytb_azo", "mutations": "A:G143A,A:F129L", "tier": "fast"},
        )
        assert r_mut.status_code == 200, r_mut.text
        mut_jid = r_mut.json()["job_id"]
        mut_job = None
        for _ in range(60):
            mut_job = client.get(f"/api/agro/mutation-scan/{mut_jid}").json()
            if mut_job.get("status") in ("completed", "failed"):
                break
            time.sleep(0.5)
        assert mut_job and mut_job["status"] == "completed", mut_job
        assert mut_job.get("guidance_summary") and all(x.get("priority_tier") and x.get("action_recommendation") for x in mut_job["results"])
        r_mut_html = client.get(f"/api/agro/mutation-scan/{mut_jid}/report", params={"format": "html"})
        r_mut_md = client.get(f"/api/agro/mutation-scan/{mut_jid}/report", params={"format": "md"})
        assert r_mut_html.status_code == 200 and "适用域红线" in r_mut_html.text
        assert r_mut_md.status_code == 200 and "核心决策结论" in r_mut_md.text
        r_mut_html_en = client.get(f"/api/agro/mutation-scan/{mut_jid}/report", params={"format": "html", "lang": "en"})
        r_mut_md_en = client.get(f"/api/agro/mutation-scan/{mut_jid}/report", params={"format": "md", "lang": "en"})
        assert r_mut_html_en.status_code == 200 and "Applicability Domain" in r_mut_html_en.text
        assert r_mut_md_en.status_code == 200 and "Executive Decision" in r_mut_md_en.text

    # 8. Candidate PDF and MD HTML report generation with strict evidence gating
    with tempfile.TemporaryDirectory(prefix="agrodock_verify_rep_") as tmpd:
        pdf_p = Path(tmpd) / "cand_report.pdf"
        pdf_p_real = Path(tmpd) / "cand_report_real.pdf"
        pdf_p_en = Path(tmpd) / "cand_report_en.pdf"
        t_real = {
            "task_id": "verify_t_real",
            "tier": "standard",
            "agro_trust_gate": {
                "agro_ciq": {"agro_ciq_score": 0.920},
                "calibrated_confidence": 0.765,
                "posebusters_valid": True,
                "metal_coordination": {"metal_present": True},
                "hard_blockers": [],
            },
            "evidence_readiness": {"evidence_tier": "exploratory", "blockers": []},
        }
        t_audit = {
            "task_id": "verify_t_audit",
            "tier": "fast",
            "agro_audit": {"agro_ciq": 0.812, "calibrated_confidence": 0.765, "pb_valid": True, "microenv_flags": {"metal_heme": True}},
            "evidence_readiness": {"evidence_tier": "exploratory", "blockers": []},
        }
        r_mock = {"poses": [{"mode": 1, "affinity": -8.4, "interaction_summary": {"research_candidate_id": "cid1", "cnn_pose_score": 0.88, "physical_validation": {"status": "pass", "checks": {"g": {"status": "pass"}}}}}]}
        id_mock = {"candidate_id": "cid1", "mode": 1, "affinity": -8.4, "is_formal_delivery": True}
        row_map_real = dict(_rows(id_mock, t_real, r_mock))
        row_map_audit = dict(_rows(id_mock, t_audit, r_mock))
        assert "0.920" in row_map_real["Agro-CIQ / 校准置信度"] and "0.765" in row_map_real["Agro-CIQ / 校准置信度"]
        assert "0.812" in row_map_audit["Agro-CIQ / 校准置信度"] and "0.765" in row_map_audit["Agro-CIQ / 校准置信度"]
        flags_real = _extract_microenv_flags(t_real, {}, t_real["agro_trust_gate"], {})
        assert flags_real.get("metal_heme") is True

        # Strict evidence readiness gating checks
        u_exp = _classify_pdf_usability(True, False, [], "exploratory", "standard")
        assert u_exp.startswith("中等证据等级可用"), u_exp
        u_none = _classify_pdf_usability(True, False, [], "", "standard")
        assert u_none.startswith("未完成完整证据门控分级"), u_none
        u_blk = _classify_pdf_usability(True, False, ["metal_missing"], "high", "pro")
        assert u_blk.startswith("不建议直接使用"), u_blk
        u_en = _classify_pdf_usability(True, False, [], "exploratory", "standard", lang="en")
        assert u_en.startswith("Moderate-evidence tier"), u_en

        build_candidate_pdf(str(pdf_p_real), identity=id_mock, task=t_real, result=r_mock)
        build_candidate_pdf(str(pdf_p), identity=id_mock, task=t_audit, result=r_mock)
        build_candidate_pdf(str(pdf_p_en), identity=id_mock, task=t_real, result=r_mock, lang="en")
        assert pdf_p_real.is_file() and pdf_p_real.stat().st_size > 1000
        assert pdf_p.is_file() and pdf_p.stat().st_size > 1000
        assert pdf_p_en.is_file() and pdf_p_en.stat().st_size > 1000

        md_mock = SimpleNamespace(
            rmsd_analysis=SimpleNamespace(rmsd_values=[1.0, 1.3], mean_rmsd=1.15, stability_level="stable"),
            rmsf_analysis=SimpleNamespace(rmsf_values=[0.8, 2.3], mean_rmsf=1.55),
            energy_analysis=None,
            ligand_rmsd_analysis=SimpleNamespace(average_rmsd=1.2, binding_stability="stable"),
            hbond_analysis=SimpleNamespace(average_hbonds=2.0, hbond_occupancy=0.6),
            targetability_assessment=None,
        )
        md_html = MDReportGenerator()._generate_html_report(md_mock, None, "RecDemo", "complex")
        assert "动力学结果解读、适用域边界与下一步指导" in md_html and "cdn.jsdelivr" not in md_html

    # 9. CLI contract check
    cli_src = (ROOT / "agrodock/cli.py").read_text(encoding="utf-8")
    assert "ligand_smiles" not in cli_src and "enable_protenix_arm" not in cli_src
    assert "--report" in cli_src and "--report-html" in cli_src and "--report-md" in cli_src and "--lang" in cli_src

    # 10. fetch_models dry-run check across all three tiers
    for tier in ("fast", "standard", "pro"):
        p = subprocess.run(
            [sys.executable, str(ROOT / "scripts/fetch_models.py"), "--tier", tier, "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(p.stdout)
        assert data["tier"] == tier

    print(json.dumps({
        "status": "PASS",
        "hardcoded_home_hits": 0,
        "external_cdn_hits": 0,
        "inprocess_copyleft_hits": 0,
        "freeze_ok": True,
        "plip_cli_interactions": sum((plip_res.get("summary") or {}).values()),
        "demo_cases_available": len(demo_cases),
        "smiles_validated": True,
        "health": r_health.json(),
        "mech3_status": r_mech.json().get("status") or r_mech.json().get("pillar"),
        "mutation_report_verified": True,
        "candidate_pdf_verified": True,
        "cli_contract_verified": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
