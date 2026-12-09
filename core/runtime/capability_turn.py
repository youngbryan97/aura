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
        "last_task_id",
        "last_task_outcome",
        "last_task_result_payload",
        "last_task_turn_marker",
        "precomputed_grounded_reply",
        "required_search_evidence_executed",
    ):
        modifiers.pop(key, None)
    modifiers["evidence_turn_marker"] = uuid4().hex


def skill_result_is_current(modifiers: Mapping) -> bool:
    """Only an execution in this turn can supply its result."""
    marker = modifiers.get("evidence_turn_marker")
    return isinstance(marker, str) and bool(marker) and modifiers.get("last_skill_turn_marker") == marker


def task_result_is_current(modifiers: Mapping) -> bool:
    """Match the task receipt to the turn that dispatched or observed it."""
    marker = modifiers.get("evidence_turn_marker")
    return isinstance(marker, str) and bool(marker) and modifiers.get("last_task_turn_marker") == marker


def current_task_result(modifiers: Mapping) -> dict | None:
    payload = modifiers.get("last_task_result_payload")
    return payload if isinstance(payload, dict) and task_result_is_current(modifiers) else None
