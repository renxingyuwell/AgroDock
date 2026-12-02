"""PDF adapter for the canonical docking HTML report.

There is intentionally one interpretation path for docking results.  The HTML
report owns evidence wording and mutation gates; this adapter only renders that
same report to PDF so a legacy PDF-only code path cannot reintroduce affinity,
confidence, or mutation claims.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.services.docking_service import DockingConfig, DockingResult

logger = logging.getLogger(__name__)


class DockingReportGenerator:
    """Render the canonical evidence-gated HTML report as PDF."""

    def generate_pdf_report(
        self,
        output_path: str,
        task_id: str,
        docking_result: DockingResult,
        config: Optional[DockingConfig],
        receptor_path: Optional[str] = None,
        ligand_input: Optional[str] = None,
        ligand_is_smiles: bool = False,
        reliability_score: Optional[float] = None,
        reliability_level: Optional[str] = None,
        issues: Optional[List[str]] = None,
        completed_at: Optional[str] = None,
        knowledge: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # Retained for API compatibility; the canonical HTML report obtains
        # scientific provenance from DockingConfig and the selected pose.
        del receptor_path, ligand_input, ligand_is_smiles, completed_at

        from app.modules.reports.html_report_generator import HTMLReportGenerator
        from playwright.sync_api import sync_playwright

        pdf_path = Path(output_path)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        temp_html_path = pdf_path.with_name(f"{pdf_path.stem}.temp.html")

        try:
            generated = HTMLReportGenerator().generate_html_report(
                output_path=str(temp_html_path),
                task_id=task_id,
                docking_result=docking_result,
                config=config,
                reliability_score=reliability_score,
                reliability_level=reliability_level,
                issues=issues,
                knowledge=knowledge,
                for_pdf=True,
            )
            if not generated:
                logger.error("Canonical HTML report generation failed")
                return False

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                try:
                    page = browser.new_page()
                    page.goto(temp_html_path.resolve().as_uri(), wait_until="networkidle")
                    page.pdf(
                        path=str(pdf_path),
                        format="A4",
                        print_background=True,
                        margin={
                            "top": "10mm",
                            "right": "5mm",
                            "bottom": "10mm",
                            "left": "5mm",
                        },
                        display_header_footer=True,
                        footer_template=(
                            '<div style="font-size:10px;color:#666;width:100%;text-align:center">'
                            f'AgroDock Report - {task_id} - '
                            '<span class="pageNumber"></span>/<span class="totalPages"></span>'
                            '</div>'
                        ),
                        header_template="<div></div>",
                    )
                finally:
                    browser.close()
            logger.info("PDF report generated from canonical HTML: %s", pdf_path)
            return True
        except Exception as exc:
            logger.error("Docking PDF report generation failed: %s", exc, exc_info=True)
            return False
        finally:
            try:
                temp_html_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove temporary report %s", temp_html_path)
