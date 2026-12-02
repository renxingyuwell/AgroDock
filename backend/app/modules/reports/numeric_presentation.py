# -*- coding: utf-8 -*-
"""Numeric presentation rules: never dress a descriptor up as a probability.

The report renders ``reliability_score``, ``ai_score``, ``composite_score`` and
``interaction_score`` through a generic percentage formatter.  Each of those is
a heuristic or an uncalibrated model output:

  * ``reliability_score``   - within-protocol sampling coverage
  * ``ai_score``            - GNINA's CNN score, not calibrated to any frequency
  * ``composite_score``     - a weighted heuristic aggregate
  * ``interaction_score``   - a contact count derived quantity

Writing ``72.0%`` beside any of them invites the reader to read it as a 72%
probability of being correct, which it is not and never was.  A disclaimer
elsewhere in the document does not undo the numeral.

The rules here are deliberately narrow so they cannot be argued around:

* ``percent()`` is callable **only** for values explicitly marked calibrated or
  for quantities that are percentages by construction (a solvent-accessible
  surface fraction, an occupancy, a sequence identity).
* everything else goes through ``descriptor()``, which emits a bare number with
  a scale comment and never a percent sign.
"""
from __future__ import annotations

from typing import Any, Optional

PERCENT_BY_CONSTRUCTION = {
    "occupancy", "sequence_identity", "sasa_fraction", "coverage",
    "identity_percent", "completeness",
}
PROBABILITY_MARKER = "%"


def percent(value: Optional[float], *, kind: str = "uncalibrated",
            calibrated: bool = False, decimals: int = 1) -> str:
    """Render a value as a percentage, refusing uncalibrated quantities.

    ``kind`` must be either a calibrated probability or one of
    ``PERCENT_BY_CONSTRUCTION``.  Anything else raises - a presentation helper
    that silently formats a heuristic as a percentage is exactly the failure
    mode this module exists to prevent.
    """
    if value is None:
        return "N/A"
    if not calibrated and kind not in PERCENT_BY_CONSTRUCTION:
        raise ValueError(
            "percent_format_refused_for_uncalibrated_value:"
            f"{kind} is neither a calibrated probability nor a percentage by "
            "construction; use descriptor() instead")
    number = float(value)
    if number <= 1.0:
        number *= 100.0
    return f"{min(number, 100.0):.{decimals}f}{PROBABILITY_MARKER}"


def descriptor(value: Optional[float], *, name: str = "score",
               decimals: int = 3, lang: str = "zh") -> str:
    """Render a heuristic or uncalibrated quantity with its scale stated.

    No percent sign is ever emitted.  The scale comment travels with the number
    so the reader cannot take it for a frequency.
    """
    if value is None:
        return "N/A"
    suffix = "uncalibrated" if str(lang).lower().startswith("en") else "未校准"
    return f"{float(value):.{decimals}f} ({name}, {suffix})"


def coverage_label(value: Optional[float], decimals: int = 3, lang: str = "zh") -> str:
    """Render the within-protocol coverage descriptor.

    Named for what it measures.  Never a percent sign: coverage is not the
    probability that the pose is correct.
    """
    if value is None:
        return "N/A"
    if str(lang).lower().startswith("en"):
        return f"{float(value):.{decimals}f} (sampling coverage, not correctness prob.)"
    return f"{float(value):.{decimals}f} (采样覆盖, 非正确性概率)"


def badge_label(value: Optional[float], lang: str = "zh") -> str:
    """Ordinal coverage band, expressed as coverage rather than confidence."""
    is_en = str(lang).lower().startswith("en")
    if value is None:
        return "Coverage Unknown" if is_en else "覆盖未知"
    number = float(value)
    if number >= 0.8:
        return "High Coverage" if is_en else "高覆盖"
    if number >= 0.6:
        return "Moderate Coverage" if is_en else "中覆盖"
    if number >= 0.4:
        return "Low Coverage" if is_en else "低覆盖"
    return "Insufficient Coverage" if is_en else "覆盖不足"


def render_score_field(value: Any, field: str, *, lang: str = "zh") -> str:
    """Route a report score field through the rule that fits it.

    This is the single entry point the report should use, so a new score field
    cannot accidentally inherit percentage formatting.
    """
    if field == "reliability":
        return coverage_label(_as_float(value), lang=lang)
    if field in ("ai_score", "overall_score", "inter_score", "composite_score",
                 "interaction_score", "reliability_score"):
        return descriptor(_as_float(value), name=field, lang=lang)
    return descriptor(_as_float(value), name=field, lang=lang)


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None
