"""Acquire a deterministic finite world from attributed transition observations."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Mapping
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    abstract_finite_world,
    recheck_finite_abstraction,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory


class StateObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observation: str = Field(max_length=256)
    owner: Literal["hers", "against"] = "hers"
    terminal: int | None = Field(default=None, ge=-1, le=1)
    legal_actions: list[str] | None = Field(default=None, max_length=32)


class ActionInventoryObservation(BaseModel):
    """One observation of a state's complete legal action inventory."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    state: str = Field(min_length=1, max_length=128)
    actions: list[str] = Field(max_length=32)


class TransitionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    before: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=128)
    after: str = Field(min_length=1, max_length=128)


class OutcomeInventoryObservation(BaseModel):
    """A complete observation of the possible successors of one action."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    state: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=128)
    successors: list[str] = Field(min_length=1, max_length=32)


class ActionRejectionObservation(BaseModel):
    """An environment explicitly reported that a choice was unavailable."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    state: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=128)


class ContradictoryTraceRead(BaseModel):
    """A read that disagrees with the recorded state or route."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    reason: str = Field(min_length=1, max_length=128)
    evidence: dict[str, Any]


class FiniteTraceSpec(BaseModel):
    """State readings, independently observed legal choices, and individual trials."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    start: str = Field(min_length=1, max_length=128)
    states: dict[str, StateObservation] = Field(max_length=FINITE_STATE_LIMIT)
    observations: list[TransitionObservation] = Field(max_length=4096)
    action_inventories: list[ActionInventoryObservation] = Field(default_factory=list, max_length=4096)
    outcome_inventories: list[OutcomeInventoryObservation] = Field(default_factory=list, max_length=4096)
    require_outcome_inventories: bool = False
    action_candidates: list[str] | None = Field(default=None, max_length=32)
    action_hints: dict[str, list[str]] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    unavailable_actions: list[ActionRejectionObservation] = Field(default_factory=list, max_length=4096)
    contradictory_read: ContradictoryTraceRead | None = None
    coverage: Literal["inventory", "reachable"] = "inventory"
    prior_certificate: dict[str, Any] | None = None
    show_certificate: bool = False
    show_policy: bool = False


def _reachable_states(
    start: str, choices: Mapping[str, set[str]], successors: Mapping[tuple[str, str], set[str]],
) -> set[str]:
    """Find the states reached by observations, including every conflicting successor."""
    reached = {start}
    pending = deque([start])
    while pending:
        state = pending.popleft()
        for action in choices.get(state, ()):
            for following in successors.get((state, action), ()):
                if following not in reached:
                    reached.add(following)
                    pending.append(following)
    return reached


def _next_observation(
    start: str, choices: Mapping[str, set[str]], successors: Mapping[tuple[str, str], set[str]],
    inventory_gaps: Mapping[str, str], untested: Mapping[str, frozenset[str]], inspected_controls: Collection[str],
    outcome_inventories: Mapping[tuple[str, str], set[frozenset[str]]],
    lacking_outcome_inventory: Collection[tuple[str, str]],
) -> dict[str, Any] | None:
    """Prefer observable stable routes, then shorter paths with equal branch counts."""
    route: dict[str, tuple[str, str] | None] = {start: None}
    route_cost = {start: (0, 0)}

    def describe(state: str, kind: str, action: str | None = None) -> dict[str, Any]:
        path = []
        cursor = state
        while (preceding := route[cursor]) is not None:
            before, step = preceding
            path.append({"before": before, "action": step, "after": cursor})
            cursor = before
        gap: dict[str, Any] = {"state": state, "path": list(reversed(path)), "kind": kind}
        if action is not None:
            gap["action"] = action
        if route_cost[state][0]:
            gap["conditional_route"] = True
        return gap

    order = count()
    pending = [((0, 0), next(order), start)]
    unclosed_inventory = None
    inspected_inventory = None
    while pending:
        cost, _, state = heappop(pending)
        if cost != route_cost[state]:
            continue
        if cost[0] and unclosed_inventory is not None and not unclosed_inventory.get("conditional_route"):
            return unclosed_inventory
        kind = inventory_gaps.get(state)
        if kind == "observe_actions":
            if state in untested:
                return describe(state, "probe_action", min(untested[state]))
            if state in inspected_controls:
                if inspected_inventory is None:
                    inspected_inventory = describe(state, kind)
            elif unclosed_inventory is None:
                unclosed_inventory = describe(state, kind)
        elif kind is not None:
            return describe(state, kind)
        for option in sorted(choices[state]):
            outcomes = successors.get((state, option), set())
            support = outcome_inventories.get((state, option))
            if support:
                if len(support) != 1 or not outcomes <= next(iter(support)):
                    return describe(state, "reconcile_outcomes", option)
                if outcomes != next(iter(support)):
                    gap = describe(state, "observe_outcome", option)
                    gap["unobserved_successors"] = sorted(next(iter(support)) - outcomes)
                    return gap
            elif (state, option) in lacking_outcome_inventory:
                return describe(state, "observe_outcome_inventory", option)
            elif len(outcomes) != 1:
                return describe(state, "reconcile" if outcomes else "observe", option)
            branches, depth = route_cost[state]
            next_cost = branches + (len(outcomes) > 1), depth + 1
            for following in sorted(outcomes):
                if following in route and next_cost >= route_cost[following]:
                    continue
                # Even a longer stable route can avoid a conditional replay.
                route[following] = state, option
                route_cost[following] = next_cost
                heappush(pending, (next_cost, next(order), following))
    return unclosed_inventory or inspected_inventory


def _action_set(actions: list[str]) -> frozenset[str]:
    members = frozenset(actions)
    if len(members) != len(actions) or any(not action or len(action) > 128 for action in members):
        raise ValueError("an action inventory contains invalid or repeated choices")
    return members


def _action_evidence(
    spec: FiniteTraceSpec, states: Collection[str],
    inventories: dict[str, set[frozenset[str]]], tried: Mapping[str, set[str]],
) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, frozenset[str]]]:
    candidates = _action_set(spec.action_candidates) if spec.action_candidates is not None else None
    hints = {name: _action_set(actions) for name, actions in spec.action_hints.items()}
    unavailable: dict[str, set[str]] = {}
    for row in spec.unavailable_actions:
        unavailable.setdefault(row.state, set()).add(row.action)

    gaps, disagreements, untested = {}, {}, {}
    for name in states:
        readings, accepted = inventories[name], tried[name]
        rejected = unavailable.get(name, set())
        declared_legal = accepted.union(*readings)
        outside = declared_legal - candidates if candidates is not None else set()
        overlap = declared_legal & rejected
        if (outside or overlap or len(readings) > 1
                or (readings and not accepted <= next(iter(readings)))):
            gaps[name] = "reconcile_actions"
            disagreements[name] = {
                "inventories": sorted(sorted(reading) for reading in readings),
                "tried_actions": sorted(accepted),
            }
            if outside:
                disagreements[name]["outside_candidate_set"] = sorted(outside)
            if overlap:
                disagreements[name]["also_reported_unavailable"] = sorted(overlap)
        elif not readings:
            remaining = candidates.difference(accepted, rejected) if candidates is not None else None
            if remaining is not None and not remaining:
                readings.add(frozenset(accepted))
            else:
                gaps[name] = "observe_actions"
                probes = remaining if remaining is not None else hints.get(name, frozenset()) - accepted - rejected
                if probes:
                    untested[name] = probes
    return gaps, disagreements, untested


def learn_finite_trace(
    spec: FiniteTraceSpec, *, inspected_controls: Collection[str] = (), memory: FiniteOutcomeMemory | None = None,
    retain_outcomes: bool = True,
) -> dict[str, Any]:
    """Compile deterministic observations and independently enumerated outcomes."""
    retained = spec.prior_certificate
    hidden_fields = {"show_certificate", "show_policy", "prior_certificate"}
    if not spec.action_inventories:
        hidden_fields.add("action_inventories")
    if not spec.outcome_inventories:
        hidden_fields.add("outcome_inventories")
    if not spec.require_outcome_inventories:
        hidden_fields.add("require_outcome_inventories")
    if spec.action_candidates is None:
        hidden_fields.add("action_candidates")
    if not spec.action_hints:
        hidden_fields.add("action_hints")
    if not spec.unavailable_actions:
        hidden_fields.add("unavailable_actions")
    if spec.contradictory_read is None:
        hidden_fields.add("contradictory_read")
    if spec.coverage == "inventory":
        hidden_fields.add("coverage")
    body = spec.model_dump(mode="json", exclude=hidden_fields)
    spec = FiniteTraceSpec.model_validate(body)
    state_ids = {spec.start, *spec.states, *(reading.state for reading in spec.action_inventories),
                 *(reading.state for reading in spec.unavailable_actions)}
    if not spec.action_hints.keys() <= spec.states.keys():
        raise ValueError("action hints must belong to observed states")
    for trial in spec.observations:
        state_ids.update((trial.before, trial.after))
    supports: dict[tuple[str, str], set[frozenset[str]]] = {}
    for inventory in spec.outcome_inventories:
        possible = _action_set(inventory.successors)
        supports.setdefault((inventory.state, inventory.action), set()).add(possible)
        state_ids.update((inventory.state, *possible))
    if len(state_ids) > FINITE_STATE_LIMIT:
        raise ValueError("the identified states exceed the finite model limit")
    inventories: dict[str, set[frozenset[str]]] = {name: set() for name in sorted(state_ids)}
    for name, row in spec.states.items():
        if not name or len(name) > 128:
            raise ValueError("the observation inventory contains an invalid state name")
        if row.terminal is not None:
            inventories[name].add(frozenset())
        if row.legal_actions is not None:
            if row.terminal is not None and row.legal_actions:
                raise ValueError("a terminal state cannot declare legal actions")
            inventories[name].add(_action_set(row.legal_actions))
    for inventory in spec.action_inventories:
        inventories[inventory.state].add(_action_set(inventory.actions))

    seen: dict[tuple[str, str], set[str]] = {}
    tried: dict[str, set[str]] = {name: set() for name in inventories}
    for reading in spec.observations:
        key = reading.before, reading.action
        tried[reading.before].add(reading.action)
        seen.setdefault(key, set()).add(reading.after)
    choices = {name: tried[name].union(*readings) for name, readings in inventories.items()}
    scoped_ids = state_ids
    if spec.coverage == "reachable":
        scoped_ids = _reachable_states(spec.start, choices, seen)
        seen = {key: value for key, value in seen.items() if key[0] in scoped_ids}
    undescribed = scoped_ids - spec.states.keys()
    described = sorted(scoped_ids - undescribed)
    inventory_gaps, disagreements, untested = _action_evidence(spec, described, inventories, tried)
    declared = {(name, action) for name in scoped_ids for reading in inventories[name] for action in reading}
    undeclared_support = sorted(key for key in supports if key[0] in scoped_ids and key not in declared)
    active_supports = {key: support for key, support in supports.items() if key[0] in scoped_ids and key in declared}
    lacking_outcome_inventory = declared - active_supports.keys() if spec.require_outcome_inventories else set()
    missing = sorted(declared - seen.keys())
    conflicts = [
        {"state": state, "action": action, "successors": sorted(successors)}
        for (state, action), successors in sorted(seen.items()) if len(successors) > 1 and (state, action) not in active_supports
    ]
    conflicting_supports = [
        {"state": state, "action": action, "inventories": sorted(sorted(row) for row in support),
         "observed": sorted(seen.get((state, action), ()))}
        for (state, action), support in sorted(active_supports.items())
        if len(support) != 1 or not seen.get((state, action), set()) <= next(iter(support))
    ]
    missing_outcomes = [
        {"state": state, "action": action, "successors": sorted(next(iter(support)) - seen.get((state, action), set()))}
        for (state, action), support in sorted(active_supports.items())
        if len(support) == 1 and not next(iter(support)) <= seen.get((state, action), set())
    ]
    unresolved = (missing or conflicts or inventory_gaps or undescribed or spec.contradictory_read
                  or undeclared_support or conflicting_supports or missing_outcomes or lacking_outcome_inventory)
    result = {
        "schema": "aura.finite_trace_model.v1",
        "trace_sha256": canonical_request_hash(body),
        "observed_state_actions": len(seen),
        "declared_state_actions": len(declared),
        "status": "unresolved" if unresolved else "proved",
        "missing": missing,
        "conflicts": conflicts,
    }
    if inventory_gaps:
        result.update(
            missing_action_inventories=sorted(name for name in inventory_gaps if name not in disagreements),
            conflicting_action_inventories=disagreements,
        )
    if spec.coverage == "reachable":
        result.update(coverage=spec.coverage, states_in_scope=len(scoped_ids), states_in_inventory=len(state_ids))
    if spec.contradictory_read is not None:
        result["contradictory_read"] = spec.contradictory_read.reason
    if spec.outcome_inventories:
        result.update(undeclared_outcome_inventories=undeclared_support,
                      conflicting_outcome_inventories=conflicting_supports, missing_outcomes=missing_outcomes)
    if spec.require_outcome_inventories:
        result.update(require_outcome_inventories=True, missing_outcome_inventories=sorted(lacking_outcome_inventory))
    if result["status"] == "unresolved":
        if undescribed:
            result["missing_state_observations"] = sorted(undescribed)
        if spec.contradictory_read is None:
            gaps = {**inventory_gaps, **dict.fromkeys(undescribed, "observe_state")}
            if (next_observation := _next_observation(spec.start, choices, seen, gaps, untested,
                                                      inspected_controls, active_supports,
                                                      lacking_outcome_inventory)) is not None:
                result["next_observation"] = next_observation
    else:
        graph = {name: {**spec.states[name].model_dump(exclude={"legal_actions"}), "transitions": {}}
                 for name in described}
        branches = []
        synthetic = 0
        for (state, action), successors in sorted(seen.items()):
            if len(successors) == 1:
                graph[state]["transitions"][action] = next(iter(successors))
                continue
            while (name := f"outcome:{synthetic}") in graph:
                synthetic += 1
            graph[state]["transitions"][action] = name
            graph[name] = {"observation": "environment chooses the outcome", "owner": "against",
                           "transitions": {f"outcome {index}": successor
                                           for index, successor in enumerate(sorted(successors), start=1)}}
            branches.append({"state": state, "action": action, "resolver": name, "successors": sorted(successors)})
        if branches:
            result["environment_choices"] = branches
        world = FiniteObservationWorld.model_validate({"start": spec.start, "states": graph})
        if retained is not None and recheck_finite_abstraction(world, retained):
            result.update(abstraction=retained, reuse="rechecked")
        else:
            result["abstraction"] = abstract_finite_world(world, memory=memory, retain_outcomes=retain_outcomes)
            if retained is not None:
                result["reuse"] = "recomputed"
        result["world"] = world.model_dump(mode="json")
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def winning_policy_diagram(receipt: Mapping[str, Any]) -> str | None:
    """Show one checked winning action per state and every possible response."""
    if receipt["status"] != "proved":
        return None
    world = receipt["world"]
    proof = receipt["abstraction"]
    start = world["start"]
    states = world["states"]
    classes = proof["class_by_state"]
    outcomes = proof["outcomes"]
    score, distance = outcomes[classes[start]]
    if score != 1 or not 0 < distance < 12:
        return None

    def can_write(label: str) -> bool:
        return (label.isprintable() and label == label.strip() and len(label.encode("utf-16-le")) <= 120
                and not any(character in label for character in '[];|`<>"') and "-->" not in label)

    ids = {start: "s0"}
    pending = deque([start])
    lines = ["flowchart TD"]
    edges = []
    environment_states = {branch["resolver"] for branch in receipt.get("environment_choices", ())}
    while pending:
        state_id = pending.popleft()
        state = states[state_id]
        label = state_id
        if state_id in environment_states:
            label = f"Environment choice ({state_id})"
        elif state["terminal"] is not None:
            label = f"{state_id} (goal)"
        elif state["owner"] == "against":
            label = f"{state_id} (other actor)"
        if not can_write(label):
            number = int(ids[state_id][1:]) + 1
            if state["terminal"] is not None:
                label = f"Goal {number}"
            elif state["owner"] == "against":
                label = f"Other actor at state {number}"
            else:
                label = "Start" if state_id == start else f"State {number}"
        lines.append(f"{ids[state_id]}[{label}]")
        if state["terminal"] is not None:
            continue
        transitions = state["transitions"]
        state_class = classes[state_id]
        actions = sorted(transitions) if state["owner"] == "against" else proof["optimal_actions"][state_class][:1]
        by_target: dict[str, list[str]] = {}
        for action in actions:
            by_target.setdefault(transitions[action], []).append(action)
        for target, choices in by_target.items():
            target_score, target_distance = outcomes[classes[target]]
            if target_score != 1 or not 0 <= target_distance < outcomes[state_class][1]:
                return None
            if target not in ids:
                ids[target] = f"s{len(ids)}"
                pending.append(target)
            edge_label = ", ".join(choices)
            if len(ids) > 12 or len(edges) == 24 or not can_write(edge_label):
                return None
            edges.append(f"{ids[state_id]} -->|{edge_label}| {ids[target]}")
    return "\n".join(lines + edges)
