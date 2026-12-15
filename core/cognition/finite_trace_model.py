"""Acquire a deterministic finite world from attributed transition observations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import FINITE_STATE_LIMIT, FiniteObservationWorld, abstract_finite_world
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
    show_certificate: bool = False


def learn_finite_trace(spec: FiniteTraceSpec) -> dict[str, Any]:
    """Check deterministic coverage and compile a world only when each choice is observed."""
    body = spec.model_dump(mode="json", exclude={"show_certificate"})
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
    if not missing and not conflicts:
        graph = {name: {**row.model_dump(exclude={"legal_actions"}), "transitions": {}}
                 for name, row in spec.states.items()}
        for (state, action), successors in seen.items():
            graph[state]["transitions"][action] = next(iter(successors))
        world = FiniteObservationWorld.model_validate({"start": spec.start, "states": graph})
        result.update(world=world.model_dump(mode="json"), abstraction=abstract_finite_world(world))
    return {**result, "receipt_sha256": canonical_request_hash(result)}
