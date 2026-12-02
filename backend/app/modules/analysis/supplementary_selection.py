"""Frozen-order selection of structural state primaries.

The previous implementation cut every state to its first three candidates and
only then looked for a formally qualified one, so a legal fourth or fifth
candidate was silently dropped.  Selection now scans the COMPLETE frozen
confidence order, takes the first formally qualified candidate per state, and
only afterwards limits how many alternates are stored for display.

The cross-state scope is decided by the DECLARED states, not by how many states
happen to survive: one surviving state out of three does not prove that the other
two have zero population, so it may not be promoted to a global delivery.
"""
from __future__ import annotations

SELECTION_VERSION = "structural-state-primary-v2"


def declared_state_ids(declared_states, policy=None):
    """Map the sealed authority's canonical SMILES to chemical state ids.

    The authority stores SMILES, while candidate selection and the delivery
    decision are keyed by ``chemical_state_id``.  Treating the SMILES itself as the
    key silently produced an empty per-state decision (7U0U, r12).
    """
    from app.modules.preparation.state_identity import chemical_state_id
    ids = []
    for state in declared_states or []:
        try:
            ids.append(chemical_state_id(state, policy=policy))
        except Exception:  # noqa: BLE001 - an unmappable state stays an explicit key
            ids.append(state)
    return ids


def select_state_primaries(entries, *, max_alternates=2):
    """Return (kept, selected, audit) for one structural run.

    ``entries`` must already be in the frozen per-state confidence order.  The
    scan is over ALL entries; truncation happens only after the primary is fixed.
    """
    by_state = {}
    for entry in entries:
        by_state.setdefault(entry.get("chemical_state_id"), []).append(entry)
    kept, selected, audit = [], {}, []
    for state, items in by_state.items():
        items.sort(key=lambda e: (e.get("rank_in_state") or 10 ** 6, str(e.get("candidate_id"))))
        primary = next((e for e in items if e.get("formally_qualified")), None)
        if primary is not None:
            selected[state] = primary
        rest = [e for e in items if e is not primary]
        retained = ([primary] if primary is not None else []) + rest[:max_alternates]
        for entry in items:
            if entry is primary:
                entry["role"] = "enhancement_primary"
                entry["selected_as_state_primary"] = True
            elif entry in retained:
                entry["role"] = "enhancement_alternate"
                entry["selected_as_state_primary"] = False
            else:
                entry["role"] = "unselected_sample"
                entry["selected_as_state_primary"] = False
        kept.extend(retained)
        audit.append({
            "chemical_state_id": state,
            "n_candidates_considered": len(items),
            "n_formally_qualified": sum(1 for e in items if e.get("formally_qualified")),
            "selected_rank_in_state": (primary.get("rank_in_state") if primary is not None else None),
            "selected_candidate_id": (primary.get("candidate_id") if primary is not None else None),
            "first_three_formally_qualified": [bool(e.get("formally_qualified")) for e in items[:3]],
            "retained_alternates": len([e for e in retained if e is not primary]),
            "selection_scanned_beyond_top3": bool(
                primary is not None and (primary.get("rank_in_state") or 0) > 3),
        })
    return kept, selected, {"selection_version": SELECTION_VERSION,
                            "per_state": audit, "max_alternates_per_state": max_alternates}


def cross_state_scope(declared_states, chosen_states):
    """Decide delivery scope from declared state coverage, never survivor count.

    ``declared_states`` is the sealed pre-engine state set.  With one declared
    state a single formal candidate is a global delivery.  With more than one, no
    global winner exists without population weights, even when only one state
    produced a qualified candidate.
    """
    declared = [s for s in (declared_states or []) if s]
    chosen = [s for s in (chosen_states or []) if s]
    if len(declared) <= 1:
        return {
            "delivery_status": "qualified_candidate" if chosen else "unavailable",
            "delivery_candidate_id_allowed": len(chosen) == 1,
            "cross_state_scope": "single_declared_state",
            "cross_state_selection_status": "single_declared_state",
            "declared_state_count": len(declared),
            "states_with_primary": len(chosen),
            "states_without_primary": [],
        }
    missing = [s for s in declared if s not in chosen]
    return {
        "delivery_status": "per_state_primary_no_global" if chosen else "unavailable",
        "delivery_candidate_id_allowed": False,
        "cross_state_scope": ("per_state_hypotheses_without_population_weights"
                              if not missing else
                              "incomplete_state_coverage_conditional_per_state"),
        "cross_state_selection_status": ("unresolved_without_population_weights"
                                         if not missing else
                                         "declared_states_without_qualified_primary"),
        "declared_state_count": len(declared),
        "states_with_primary": len(chosen),
        "states_without_primary": missing,
    }