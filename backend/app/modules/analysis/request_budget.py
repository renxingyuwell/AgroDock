"""Strict parsing of the optional research controls exposed by the API.

The night review found that ``run_docking`` accepted neither ``arm_b_enabled``
nor the sampling budgets, so a caller could not obtain the documented behaviour
through the standard entry point at all.  These helpers make the three states
explicit -- absent, disabled, invalid -- instead of silently ignoring a field.
"""
from __future__ import annotations

from typing import Optional

_TRUE = {'1', 'true', 'yes', 'on'}
_FALSE = {'0', 'false', 'no', 'off'}


def parse_optional_bool(raw: Optional[str], *, name: str) -> Optional[bool]:
    if raw is None or str(raw).strip() == '':
        return None
    token = str(raw).strip().lower()
    if token in _TRUE:
        return True
    if token in _FALSE:
        return False
    raise ValueError(f'{name}_invalid: expected one of true/false, got {raw!r}')


def parse_optional_int(raw: Optional[str], *, name: str, minimum: int = 1,
                       maximum: int = 100000) -> Optional[int]:
    if raw is None or str(raw).strip() == '':
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f'{name}_invalid: expected an integer, got {raw!r}') from None
    if value < minimum or value > maximum:
        raise ValueError(f'{name}_out_of_range: {value} not in [{minimum}, {maximum}]')
    return value


def parse_optional_float(raw: Optional[str], *, name: str, minimum: float = 1.0,
                         maximum: float = 7 * 24 * 3600.0) -> Optional[float]:
    if raw is None or str(raw).strip() == '':
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f'{name}_invalid: expected a number, got {raw!r}') from None
    if not (value >= minimum and value <= maximum):
        raise ValueError(f'{name}_out_of_range: {value} not in [{minimum}, {maximum}]')
    return value
