"""Acquire a deterministic finite world from attributed transition observations."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    abstract_finite_world,
    recheck_finite_abstraction,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


class StateObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observation: str = Field(max_length=256)
    owner: Literal["hers", "against"] = "hers"
    terminal: int | None = Field(default=None, ge=-1, le=1)
    legal_actions: list[str] = Field(max_length=32)


class TransitionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    before: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=128)
    after: str = Field(min_length=1, max_length=128)


class FiniteTraceSpec(BaseModel):
    """The states, independently observed legal choices, and individual trials."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    start: str = Field(min_length=1, max_length=128)
    states: dict[str, StateObservation] = Field(min_length=1, max_length=FINITE_STATE_LIMIT)
    observations: list[TransitionObservation] = Field(max_length=4096)
    coverage: Literal["inventory", "reachable"] = "inventory"
    prior_certificate: dict[str, Any] | None = None
    show_certificate: bool = False


def _reachable_states(
    start: str, states: Mapping[str, StateObservation], successors: Mapping[tuple[str, str], set[str]],
) -> set[str]:
    """Find the states reached by observations, including every conflicting successor."""
    reached = {start}
    pending = deque([start])
    while pending:
        state = pending.popleft()
        for action in states[state].legal_actions:
            for following in successors.get((state, action), ()):
                if following not in reached:
                    reached.add(following)
                    pending.append(following)
    return reached


def _next_observation(
    start: str, states: Mapping[str, StateObservation], successors: Mapping[tuple[str, str], set[str]],
) -> dict[str, Any] | None:
    """Find the nearest open choice along transitions with a single observed successor."""
    route: dict[str, tuple[str, str] | None] = {start: None}
    pending = deque([start])
    while pending:
        state = pending.popleft()
        for action in sorted(states[state].legal_actions):
            outcomes = successors.get((state, action), set())
            if len(outcomes) != 1:
                path = []
                cursor = state
                while (preceding := route[cursor]) is not None:
                    before, step = preceding
                    path.append({"before": before, "action": step, "after": cursor})
                    cursor = before
                return {"state": state, "action": action, "path": list(reversed(path)),
                        "kind": "reconcile" if outcomes else "observe"}
            following = next(iter(outcomes))
            if following not in route:
                route[following] = (state, action)
                pending.append(following)
    return None


def learn_finite_trace(spec: FiniteTraceSpec) -> dict[str, Any]:
    """Compile a model when every choice in the requested scope has one observed successor."""
    retained = spec.prior_certificate
    hidden_fields = {"show_certificate", "prior_certificate"}
    if spec.coverage == "inventory":
        hidden_fields.add("coverage")
    body = spec.model_dump(mode="json", exclude=hidden_fields)
    spec = FiniteTraceSpec.model_validate(body)
    if spec.start not in spec.states:
        raise ValueError("the starting state is absent from the observation inventory")
    declared = set()
    for name, row in spec.states.items():
        actions = set(row.legal_actions)
        if (not name or len(name) > 128 or len(actions) != len(row.legal_actions)
                or any(not action or len(action) > 128 for action in actions)
                or row.terminal is not None and actions):
            raise ValueError("the observation inventory contains invalid or repeated legal actions")
        declared.update((name, action) for action in actions)

    seen: dict[tuple[str, str], set[str]] = {}
    for reading in spec.observations:
        key = reading.before, reading.action
        if key not in declared or reading.after not in spec.states:
            raise ValueError("each trial needs declared states and an observed legal action")
        seen.setdefault(key, set()).add(reading.after)
    scoped_states = spec.states
    if spec.coverage == "reachable":
        reached = _reachable_states(spec.start, spec.states, seen)
        scoped_states = {name: row for name, row in spec.states.items() if name in reached}
        declared = {key for key in declared if key[0] in reached}
        seen = {key: value for key, value in seen.items() if key[0] in reached}
    missing = sorted(declared - seen.keys())
    conflicts = [
        {"state": state, "action": action, "successors": sorted(successors)}
        for (state, action), successors in sorted(seen.items()) if len(successors) > 1
    ]
    result = {
        "schema": "aura.finite_trace_model.v1",
        "trace_sha256": canonical_request_hash(body),
        "observed_state_actions": len(seen),
        "declared_state_actions": len(declared),
        "status": "unresolved" if missing or conflicts else "proved",
        "missing": missing,
        "conflicts": conflicts,
    }
    if spec.coverage == "reachable":
        result.update(coverage=spec.coverage, states_in_scope=len(scoped_states), states_in_inventory=len(spec.states))
    if missing or conflicts:
        if (next_observation := _next_observation(spec.start, scoped_states, seen)) is not None:
            result["next_observation"] = next_observation
    else:
        graph = {name: {**row.model_dump(exclude={"legal_actions"}), "transitions": {}}
                 for name, row in scoped_states.items()}
        for (state, action), successors in seen.items():
            graph[state]["transitions"][action] = next(iter(successors))
        world = FiniteObservationWorld.model_validate({"start": spec.start, "states": graph})
        if retained is not None and recheck_finite_abstraction(world, retained):
            result.update(abstraction=retained, reuse="rechecked")
        else:
            result["abstraction"] = abstract_finite_world(world)
            if retained is not None:
                result["reuse"] = "recomputed"
        result["world"] = world.model_dump(mode="json")
    return {**result, "receipt_sha256": canonical_request_hash(result)}
