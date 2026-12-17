"""Find necessary waypoints and verify whether a proposed subgoal can be bypassed."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    FiniteStateObservation,
    abstract_finite_outcomes,
    repair_finite_outcomes,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


class FiniteSubgoal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    goals: list[str] = Field(min_length=1, max_length=FINITE_STATE_LIMIT)
    waypoints: list[str] = Field(default_factory=list, max_length=FINITE_STATE_LIMIT)


def _paths(
    world: FiniteObservationWorld, goals: set[str], excluded: set[str],
) -> dict[str, tuple[str, str] | None]:
    parents: dict[str, tuple[str, str] | None] = {world.start: None}
    pending = [world.start]
    for name in pending:
        if name in goals:
            continue
        for action, target in sorted(world.states[name].transitions.items()):
            if target not in parents and target not in excluded:
                parents[target] = name, action
                pending.append(target)
    return parents


def _mandatory(
    world: FiniteObservationWorld, goals: set[str], reachable: dict[str, tuple[str, str] | None],
) -> list[str]:
    reached_goals = goals & reachable.keys()
    if not reached_goals:
        return []
    bits = {name: 1 << index for index, name in enumerate(reachable)}
    mask = (1 << len(bits)) - 1
    predecessors: dict[str, set[str]] = defaultdict(set)
    successors = {name: sorted(set(world.states[name].transitions.values())) if name not in goals else []
                  for name in reachable}
    for name, targets in successors.items():
        for target in targets:
            predecessors[target].add(name)
    dominators = dict.fromkeys(reachable, mask)
    dominators[world.start] = bits[world.start]
    queued = reachable.keys() - {world.start}
    pending = deque(name for name in reachable if name in queued)
    while pending:
        name = pending.popleft()
        queued.remove(name)
        remaining = mask
        for predecessor in predecessors[name]:
            remaining &= dominators[predecessor]
        remaining |= bits[name]
        if remaining != dominators[name]:
            dominators[name] = remaining
            for target in successors[name]:
                if target not in queued and target != world.start:
                    queued.add(target)
                    pending.append(target)
    for goal in reached_goals:
        mask &= dominators[goal]
    return sorted(name for name in reachable.keys() - goals - {world.start} if mask & bits[name])


def _goal_world(world: FiniteObservationWorld, goals: set[str], excluded: set[str]) -> FiniteObservationWorld:
    rows = {}
    for name, row in world.states.items():
        if name in goals or name in excluded or row.terminal is not None:
            row = FiniteStateObservation(observation=row.observation, owner=row.owner,
                                         terminal=1 if name in goals else 0)
        rows[name] = row
    return FiniteObservationWorld(start=world.start, states=rows)


def prove_finite_subgoals(spec: FiniteSubgoal) -> dict[str, Any]:
    world = spec.world
    states = world.checked()
    goals = set(spec.goals)
    excluded = set(spec.waypoints)
    if (goals | excluded) - states.keys() or goals & excluded or world.start in excluded:
        raise ValueError("waypoints and goals must be distinct declared states, and waypoints must follow the start")

    reachable = _paths(world, goals, set())
    bypass = _paths(world, goals, excluded) if excluded else reachable
    path = []
    reached_by_bypass = next((state for state in bypass if state in goals), None)
    if (name := reached_by_bypass) is not None:
        while (parent := bypass[name]) is not None:
            previous, action = parent
            path.append({"from": previous, "action": action, "to": name})
            name = previous
        path.reverse()

    source = _goal_world(world, goals, set())
    baseline = abstract_finite_outcomes(source)
    can_force = baseline["outcomes"][baseline["start_class"]][0] == 1
    body = {
        "schema": "aura.finite_subgoal.v1", "status": "proved",
        "input_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "can_force_goal": can_force,
        "reaches_goal": bool(goals & reachable.keys()),
        "mandatory_intermediate_states": _mandatory(world, goals, reachable),
        "baseline": baseline,
    }
    if excluded:
        restricted = _goal_world(world, goals, excluded)
        compared = repair_finite_outcomes(source, baseline, restricted)
        after = compared["certificate"]
        can_force_bypass = after["outcomes"][after["start_class"]][0] == 1
        body["waypoint_check"] = {
            "waypoints": sorted(excluded),
            "all_successful_paths_visit": bool(goals & reachable.keys()) and reached_by_bypass is None,
            "can_force_goal_while_avoiding": can_force_bypass,
            "necessary_to_guarantee_goal": can_force and not can_force_bypass,
            "bypass_path": path if reached_by_bypass is not None else None,
            "continuation_can_force_goal": {
                state: baseline["outcomes"][baseline["class_by_state"][state]][0] == 1 for state in sorted(excluded)
            },
            "bypass_proof": compared,
        }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
