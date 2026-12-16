"""Acquire reachable behavior by querying a bounded, read-only simulation port."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import FiniteObservationWorld
from core.cognition.finite_trace_model import (
    FiniteTraceSpec,
    StateObservation,
    TransitionObservation,
    learn_finite_trace,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


class FiniteTraceAcquisitionSpec(BaseModel):
    """A private simulator snapshot and the budget the observer may spend."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    observation_budget: int = Field(default=32, ge=1, le=128)
    transition_budget: int = Field(default=256, ge=0, le=4096)


@dataclass(frozen=True, slots=True)
class TraceVisit:
    state: str
    reading: StateObservation
    transitions: tuple[TransitionObservation, ...] = ()


def acquire_finite_trace(
    start: str,
    visit: Callable[[tuple[str, ...]], TraceVisit],
    *,
    observation_budget: int,
    transition_budget: int,
) -> dict[str, Any]:
    """Follow evidenced routes to acquire a missing reading, then verify the model.

    The port starts each visit in the same scoped snapshot. Each visited edge
    must carry its actual before and after state. A replay mismatch preserves
    the two witnessed transitions and stops acquisition.
    """
    spec = FiniteTraceSpec(start=start, states={}, observations=[], coverage="reachable")
    cost = 0
    count = 0
    reason = "observation_budget"
    for _ in range(observation_budget):
        model = learn_finite_trace(spec)
        if model["status"] == "proved":
            reason = "verified"
            break
        gap = model.get("next_observation")
        if gap is None or gap["kind"] in {"reconcile", "reconcile_actions"}:
            reason = "conflicting_or_unreachable_observations"
            break
        route = tuple(edge["action"] for edge in gap["path"])
        action = gap.get("action") if gap["kind"] == "observe" else None
        steps = route + ((action,) if action is not None else ())
        if len(steps) > transition_budget - cost:
            reason = "transition_budget"
            break
        count += 1
        cost += len(steps)
        reading = visit(steps)
        current = start
        if (len(reading.transitions) != len(steps)
                or any(trial.action != expected for trial, expected in zip(reading.transitions, steps))):
            reason = "incomplete_visit"
            break
        for trial in reading.transitions:
            if trial.before != current:
                reason = "disconnected_visit"
                break
            current = trial.after
        if reason == "disconnected_visit" or current != reading.state:
            reason = "disconnected_visit"
            break
        expected_path = tuple(TransitionObservation.model_validate(edge) for edge in gap["path"])
        changed_path = reading.transitions[:len(route)] != expected_path
        previous = spec.states.get(reading.state)
        if previous is not None and previous != reading.reading:
            reason = "conflicting_state_reading"
            break
        evidence = list(dict.fromkeys(
            (edge.before, edge.action, edge.after) for edge in (*spec.observations, *reading.transitions)
        ))
        spec = FiniteTraceSpec(
            start=start, states={**spec.states, reading.state: reading.reading},
            observations=[TransitionObservation(before=before, action=verb, after=after)
                          for before, verb, after in evidence], coverage="reachable",
        )
        if changed_path:
            reason = "changed_observed_path"
            break
    model = learn_finite_trace(spec)
    if reason == "observation_budget" and model["status"] == "proved":
        reason = "verified"
    body = {
        "schema": "aura.finite_trace_acquisition.v1",
        "status": "proved" if reason == "verified" else "unresolved",
        "termination": reason,
        "visits": count, "transitions_requested": cost,
        "observation_budget": observation_budget, "transition_budget": transition_budget,
        "trace": spec.model_dump(mode="json"), "model": model,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def explore_finite_snapshot(spec: FiniteTraceAcquisitionSpec) -> dict[str, Any]:
    """Expose a static simulator through observations rather than its transition table."""
    states = spec.world.checked()

    def visit(steps: tuple[str, ...]) -> TraceVisit:
        state = spec.world.start
        transitions = []
        for action in steps:
            following = states[state].transitions.get(action)
            if following is None:
                break
            transitions.append(TransitionObservation(before=state, action=action, after=following))
            state = following
        row = states[state]
        reading = StateObservation(observation=row.observation, owner=row.owner, terminal=row.terminal,
                                   legal_actions=sorted(row.transitions))
        return TraceVisit(state, reading, tuple(transitions))

    result = acquire_finite_trace(spec.world.start, visit, observation_budget=spec.observation_budget,
                                  transition_budget=spec.transition_budget)
    body = {key: value for key, value in result.items() if key != "receipt_sha256"}
    body.update(observation_source="supplied_simulator_snapshot",
                snapshot_sha256=canonical_request_hash(spec.world.model_dump(mode="json")))
    return {**body, "receipt_sha256": canonical_request_hash(body)}
