"""Prove defensive strategies in finite games by computing a safety invariant."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from core.cognition.finite_state_abstraction import FiniteObservationWorld, FiniteStateObservation
from core.runtime.chat_delivery_journal import canonical_request_hash

Side = Literal["hers", "against"]
_SCHEMA = "aura.finite_nonloss.v1"


class FiniteNonLoss(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    side: Side


def outcome_attractor(
    states: dict[str, FiniteStateObservation], targets: set[str], *, choice: Literal["any", "all", "hers", "against"],
) -> tuple[dict[str, int], dict[str, str]]:
    """Prove entry into targets with existential, universal or player-owned choices."""
    order = dict.fromkeys(sorted(targets), 0)
    pending = deque(order)
    parents: dict[str, set[str]] = defaultdict(set)
    remaining: dict[str, int] = {}
    for name, row in states.items():
        successors = set(row.transitions.values())
        remaining[name] = len(successors)
        for successor in successors:
            parents[successor].add(name)
    policy = {}
    while pending:
        child = pending.popleft()
        for name in sorted(parents.get(child, ())):
            if name in order:
                continue
            remaining[name] -= 1
            selects = choice in ("any", states[name].owner)
            if selects or remaining[name] == 0:
                order[name] = len(order)
                pending.append(name)
                if selects:
                    policy[name] = min(action for action, target in states[name].transitions.items() if target == child)
    return order, policy


def _safety_invariant(states: dict[str, FiniteStateObservation], side: Side) -> set[str]:
    defeat = -1 if side == "hers" else 1
    bad = {name for name, row in states.items() if row.terminal == defeat}
    threatening = "against" if side == "hers" else "hers"
    return states.keys() - outcome_attractor(states, bad, choice=threatening)[0].keys()


def prove_finite_nonloss(spec: FiniteNonLoss) -> dict[str, Any]:
    states = spec.world.checked()
    invariant = _safety_invariant(states, spec.side)
    if spec.world.start not in invariant:
        return {"schema": _SCHEMA, "status": "unresolved", "defended_side": spec.side,
                "reason": "the supplied start is outside the defensive invariant"}
    # Carry only the part of the invariant reached by this strategy against
    # every opponent action. The checker has no dependency on the solver.
    selected = {}
    pending = [spec.world.start]
    admitted = {spec.world.start}
    while pending:
        name = pending.pop()
        row = states[name]
        edges = row.transitions
        if edges and row.owner == spec.side:
            action = min(action for action, target in edges.items() if target in invariant)
            selected[name] = action
            following = {edges[action]}
        else:
            following = set(edges.values())
        pending.extend(following - admitted)
        admitted.update(following)
    body = {
        "schema": _SCHEMA, "status": "proved", "defended_side": spec.side,
        "world_sha256": canonical_request_hash(spec.world.model_dump(mode="json")),
        "invariant": sorted(admitted), "policy": selected,
    }
    certificate = {**body, "receipt_sha256": canonical_request_hash(body)}
    if not recheck_finite_nonloss(spec, certificate):
        raise ValueError("the defensive invariant did not pass replay")
    return certificate


def recheck_finite_nonloss(spec: FiniteNonLoss, certificate: Mapping[str, Any]) -> bool:
    """Replay every permitted transition from the claimed invariant."""
    states = spec.world.checked()
    if (set(certificate) != {"schema", "status", "defended_side", "world_sha256", "invariant", "policy", "receipt_sha256"}
            or certificate["schema"] != _SCHEMA or certificate["status"] != "proved"
            or certificate["defended_side"] != spec.side
            or certificate["world_sha256"] != canonical_request_hash(spec.world.model_dump(mode="json"))):
        return False
    members, choices = certificate["invariant"], certificate["policy"]
    if (not isinstance(members, list) or any(type(name) is not str for name in members)
            or not isinstance(choices, dict) or any(type(action) is not str for action in choices.values())):
        return False
    invariant = set(members)
    if len(invariant) != len(members) or spec.world.start not in invariant or invariant - states.keys():
        return False
    defeat = -1 if spec.side == "hers" else 1
    required = {name for name in invariant if states[name].transitions and states[name].owner == spec.side}
    if choices.keys() != required:
        return False
    for name in invariant:
        row = states[name]
        edges = row.transitions
        if row.terminal == defeat:
            return False
        if name in required:
            if edges.get(choices[name]) not in invariant:
                return False
        elif set(edges.values()) - invariant:
            return False
    return certificate["receipt_sha256"] == canonical_request_hash({
        key: value for key, value in certificate.items() if key != "receipt_sha256"
    })
