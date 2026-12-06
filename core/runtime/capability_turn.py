"""Ownership of transient capability results within a runtime turn."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import uuid4


def begin_capability_turn(modifiers: dict) -> None:
    """Open a new evidence scope before any capability runs."""
    for key in (
        "last_skill_objective_hash",
        "last_skill_ok",
        "last_skill_result_payload",
        "last_skill_run",
        "last_skill_turn_marker",
        "precomputed_grounded_reply",
        "required_search_evidence_executed",
    ):
        modifiers.pop(key, None)
    modifiers["evidence_turn_marker"] = uuid4().hex


def skill_result_is_current(modifiers: Mapping) -> bool:
    """Only an execution in this turn can supply its result."""
    marker = modifiers.get("evidence_turn_marker")
    return isinstance(marker, str) and bool(marker) and modifiers.get("last_skill_turn_marker") == marker
