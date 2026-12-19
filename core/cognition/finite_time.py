"""Compute possible successor families over many steps of a finite model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import FINITE_STATE_LIMIT, FiniteObservationWorld
from core.runtime.chat_delivery_journal import canonical_request_hash


class FiniteTime(BaseModel):
    """Follow all legal choices over a named horizon in a complete transition model."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    initial: list[str] | None = Field(default=None, min_length=1, max_length=FINITE_STATE_LIMIT)
    steps: int = Field(ge=0, lt=1 << 256)
    horizon: Literal["exactly", "within"] = "exactly"
    hold_terminal: bool = False
    max_work: int = Field(default=250_000, ge=1, le=2_000_000)


class _WorkBudgetExceededError(Exception):
    pass


def verify_first_arrivals(spec: FiniteTime, arrivals: dict[str, int]) -> bool:
    """Check the earliest possible times using only the declared edges and the proposed times."""
    if spec.horizon != "within":
        return False
    states = spec.world.checked()
    starts = set(spec.initial or [spec.world.start])
    if starts - states.keys() or set(arrivals) - states.keys():
        return False
    if any(type(step) is not int or not 0 <= step <= spec.steps for step in arrivals.values()):
        return False
    if {name for name, step in arrivals.items() if step == 0} != starts:
        return False

    # The exact predecessor edge witnesses a path of the stated length.
    # Closure over every earlier edge rules out an omitted or earlier arrival.
    witnessed = set(starts)
    for name, step in arrivals.items():
        if step == spec.steps:
            continue
        for child in states[name].transitions.values():
            child_step = arrivals.get(child)
            if child_step is None or child_step > step + 1:
                return False
            if child_step == step + 1:
                witnessed.add(child)
    return witnessed == arrivals.keys()


def advance_finite_time(spec: FiniteTime) -> dict[str, Any]:
    states = spec.world.checked()
    starts = set(spec.initial or [spec.world.start])
    if starts - states.keys():
        raise ValueError("each initial state must be observed in the transition model")

    # Successor composition cannot enter a component without a path from
    # the initial states. Build the relation on that closed set.
    reachable = set(starts)
    pending = list(starts)
    while pending:
        name = pending.pop()
        children = set(states[name].transitions.values()) - reachable
        reachable.update(children)
        pending.extend(children)
    names = tuple(sorted(reachable))
    indices = {name: index for index, name in enumerate(names)}

    def positions(mask: int) -> Iterator[int]:
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    horizon = spec.steps
    rows = tuple(sum(1 << indices[child] for child in set(states[name].transitions.values()))
                 | ((1 << index) if spec.hold_terminal and states[name].terminal is not None else 0)
                 for index, name in enumerate(names))
    population = sum(1 << indices[name] for name in starts)
    body: dict[str, Any] = {"schema": "aura.finite_time.v1", "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
                            "steps": str(spec.steps), "horizon": spec.horizon, "relation_states": len(names)}
    work = 0

    def follow(mask: int, relation: tuple[int, ...]) -> int:
        nonlocal work
        work += 1 + mask.bit_count()
        if work > spec.max_work:
            raise _WorkBudgetExceededError
        result = 0
        for index in positions(mask):
            result |= relation[index]
        return result

    squared = frontier_rounds = 0
    try:
        if spec.horizon == "within":
            # Only first arrivals can improve a shortest path. Once the
            # frontier empties, additional time cannot add destinations.
            frontier = population
            first_arrivals = dict.fromkeys(starts, 0)
            while horizon and frontier:
                frontier = follow(frontier, rows) & ~population
                population |= frontier
                frontier_rounds += 1
                first_arrivals.update(dict.fromkeys((names[index] for index in positions(frontier)), frontier_rounds))
                horizon -= 1
        else:
            while horizon and population:
                if horizon & 1:
                    population = follow(population, rows)
                horizon >>= 1
                if horizon and population:
                    composition: dict[int, int] = {}
                    for row in rows:
                        if row not in composition:
                            composition[row] = follow(row, rows)
                    following = tuple(composition[row] for row in rows)
                    squared += 1
                    if following == rows:
                        # Idempotence makes every remaining positive power equal.
                        population = follow(population, rows)
                        break
                    rows = following
    except _WorkBudgetExceededError:
        return {**body, "status": "unresolved", "reason": "reachability calculation exhausted its work budget",
                "work": spec.max_work}
    destinations = [names[index] for index in positions(population)]
    body.update(status="proved", destinations=destinations, reachable_states=len(destinations),
                squared_relations=squared, work=work)
    if spec.horizon == "within":
        body["frontier_rounds"] = frontier_rounds
        body["first_arrivals"] = first_arrivals
    return {**body, "receipt_sha256": canonical_request_hash(body)}
