"""Sampling budget and staged-coverage contract ().

The batch exposed a real scheduling defect: a case with 32 declared microstates
and 3 replicates runs 96 dockings in state-major order, so the run count is
bounded (max_sampling_runs) while the wall clock is not, and no state is
guaranteed to be covered before the budget runs out.

This module holds the decision rule so it can be tested without running an
engine:

* two independent caps -- total runs and wall clock -- each with its own reason
  string, so a truncated case says WHY it stopped;
* coverage is reported per state, and a partial coverage is a declared state,
  not a silent success;
* nothing here reads a reference structure: early stopping may never be driven
  by RMSD.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional


def budget_decision(*, total_tasks: int, max_tasks: Optional[int],
                    elapsed_s: float, max_wall_s: Optional[float]) -> Optional[str]:
    """Return the stop reason for the NEXT sampling task, or None to run it."""
    if max_tasks is not None and total_tasks >= int(max_tasks):
        return 'max_sampling_runs'
    if max_wall_s is not None and elapsed_s >= float(max_wall_s):
        return 'max_sampling_wall_s'
    return None


def coverage_report(state_ids_run: Iterable[Any], state_ids_seen: Iterable[Any],
                    *, replicates_per_state: Optional[int] = None) -> Dict[str, Any]:
    run = {s for s in state_ids_run if s is not None}
    seen = {s for s in state_ids_seen if s is not None} | run
    covered = run & seen
    return {
        'n_states_seen': len(seen),
        'n_states_run': len(covered),
        'uncovered_states': sorted(str(s) for s in (seen - covered)),
        'coverage_fraction': (len(covered) / len(seen)) if seen else None,
        'complete': bool(seen) and covered == seen,
        'replicates_per_state_declared': replicates_per_state,
    }


def budget_record(*, executed_steps: int, skipped_steps: list, elapsed_s: float,
                  max_tasks: Optional[int], max_wall_s: Optional[float],
                  coverage: Dict[str, Any], stop_reason: Optional[str]) -> Dict[str, Any]:
    return {
        'schema': 'sampling-budget-v2',
        'limit': max_tasks,
        'limit_wall_s': max_wall_s,
        'executed_steps': executed_steps,
        'skipped_steps': skipped_steps,
        'elapsed_s': round(elapsed_s, 1),
        'stop_reason': stop_reason,
        'coverage': coverage,
        # a partial sampling is declared, never reported as a complete search
        'partial': bool(stop_reason) or not coverage.get('complete', False),
    }
