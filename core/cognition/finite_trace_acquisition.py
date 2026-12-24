"""Acquire reachable behavior by querying a bounded, read-only simulation port."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import FiniteObservationWorld, FiniteStateObservation
from core.cognition.finite_trace_model import (
    ActionRejectionObservation,
    ContradictoryTraceRead,
    FiniteTraceSpec,
    OutcomeInventoryObservation,
    StateObservation,
    TransitionObservation,
    learn_finite_trace,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.observed_route_memory import ObservedRouteMemory, RankedRouteMemory


class FiniteTraceAcquisitionSpec(BaseModel):
    """A private simulator snapshot and the budget the observer may spend."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    reveal_action_inventories: bool = True
    separate_control_reads: bool = False
    history_depth: int | None = Field(default=None, ge=0, le=32)
    stop_at_success: bool = False
    observation_budget: int = Field(default=32, ge=1, le=128)
    transition_budget: int = Field(default=256, ge=0, le=4096)
    outcome_inventories: list[OutcomeInventoryObservation] = Field(default_factory=list, max_length=512)
    require_outcome_inventories: bool = False


@dataclass(frozen=True, slots=True)
class TraceVisit:
    state: str
    reading: StateObservation
    transitions: tuple[TransitionObservation, ...] = ()
    rejection: ActionRejectionObservation | None = None
    action_hints: tuple[str, ...] = ()
    outcome_inventory: OutcomeInventoryObservation | None = None
    prefix_action_hints: tuple[tuple[str, ...], ...] = ()

    def evidence(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "reading": self.reading.model_dump(mode="json"),
            "transitions": [row.model_dump(mode="json") for row in self.transitions],
            "rejection": self.rejection.model_dump(mode="json") if self.rejection is not None else None,
            **({"action_hints": self.action_hints} if self.action_hints else {}),
            **({"prefix_action_hints": self.prefix_action_hints} if self.prefix_action_hints else {}),
            **({"outcome_inventory": self.outcome_inventory.model_dump(mode="json")}
               if self.outcome_inventory is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class ConditionalTraceProbe:
    """Replay the observed prefix and stop before acting if a branch differs."""

    path: tuple[TransitionObservation, ...]
    action: str | None
    read_controls: bool


@dataclass(frozen=True, slots=True)
class PublicTraceRead:
    """The instrument's readings through the last reached state of a visit."""

    readings: tuple[StateObservation, ...]
    action_hints: tuple[str, ...] = ()
    rejected_action: str | None = None
    prefix_action_hints: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class PublicObservation:
    reading: StateObservation
    action_hints: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PublicHistoryInstrument:
    """Caller-owned reset, one observed trial, and an optional control read."""

    reset: Callable[[], PublicObservation]
    attempt: Callable[[str], tuple[bool, PublicObservation]]
    read_controls: Callable[[], PublicObservation] | None = None


class TraceReadStopped(ValueError):
    """The instrument could not obtain the expected reading."""

    def __init__(self, reason: str, evidence: dict[str, Any]) -> None:
        super().__init__(reason)
        self.evidence = evidence


def _merge_state_readings(previous: StateObservation | None, reading: StateObservation) -> StateObservation | None:
    """Keep a complete inventory when another instrument omits the field."""
    if reading.legal_actions is not None:
        reading = reading.model_copy(update={"legal_actions": sorted(reading.legal_actions)})
    if previous is None or previous == reading:
        return reading
    if previous.legal_actions is None and previous.model_copy(update={"legal_actions": reading.legal_actions}) == reading:
        return reading
    if reading.legal_actions is None and reading.model_copy(update={"legal_actions": previous.legal_actions}) == previous:
        return previous
    return None


def acquire_finite_trace(
    start: str,
    visit: Callable[[tuple[str, ...]], TraceVisit],
    *,
    observation_budget: int,
    transition_budget: int,
    action_candidates: list[str] | None = None,
    discover_controls: Callable[[tuple[str, ...]], TraceVisit] | None = None,
    history_depth: int | None = None,
    stop_at_success: bool = False,
    outcome_inventories: list[OutcomeInventoryObservation] | None = None,
    visit_conditional: Callable[[ConditionalTraceProbe], TraceVisit] | None = None,
    require_outcome_inventories: bool = False,
    read_outcome_inventory: Callable[[tuple[TransitionObservation, ...], str], TraceVisit] | None = None,
    memory: FiniteOutcomeMemory | None = None,
    route_memory: ObservedRouteMemory | RankedRouteMemory | None = None,
) -> dict[str, Any]:
    """Follow evidenced routes to acquire a missing reading, then verify the model.

    The port starts each visit in the same scoped snapshot. Each visited edge
    must carry its actual before and after state. A rejected action must name
    the observed state and attempted action. When given a complete candidate
    inventory, the learner can reconstruct local choices from those trials.
    A separately observed outcome inventory permits trials of varying results.
    The inventory instrument follows the checked prefix and only reads what
    the nominated action could do at its destination.
    A conditional port must compare each replayed transition with the
    requested prefix and return at the first unexpected successor.
    """
    if stop_at_success and (outcome_inventories or require_outcome_inventories):
        raise ValueError("branching acquisition requires the full reachable model")
    spec = FiniteTraceSpec(start=start, states={}, observations=[], coverage="reachable",
                           action_candidates=action_candidates, outcome_inventories=outcome_inventories or [],
                           require_outcome_inventories=require_outcome_inventories)
    cost = 0
    count = 0
    inspected_controls: set[str] = set()
    outcome_reads = 0
    reason = "observation_budget"
    model = None
    stopped_read = None
    reached = None
    for _ in range(observation_budget):
        model = learn_finite_trace(spec, inspected_controls=inspected_controls, memory=memory)
        if model["status"] == "proved":
            reason = "verified"
            break
        gap = model.get("next_observation")
        if gap is None or gap["kind"] in {"reconcile", "reconcile_actions", "reconcile_outcomes"}:
            reason = "conflicting_or_unreachable_observations"
            break
        if (route_memory is not None and stop_at_success and history_depth is not None
                and gap["kind"] in {"observe", "probe_action"} and not spec.unavailable_actions):
            gap = route_memory.suggest(
                spec, depth=history_depth, visits=observation_budget - count, transitions=transition_budget - cost,
            ) or gap
        inspect_controls = gap["kind"] == "observe_actions"
        conditional = bool(gap.get("conditional_route"))
        inventory_action = gap["action"] if gap["kind"] == "observe_outcome_inventory" else None
        reader = discover_controls if inspect_controls else visit
        if inventory_action is not None and read_outcome_inventory is None:
            reason = "outcome_inventory_needed"
            break
        if conditional and inventory_action is None and visit_conditional is None:
            reason = "conditional_route_requires_guarded_visit"
            break
        if (reader is None and not conditional) or (inspect_controls and gap["state"] in inspected_controls):
            reason = "control_inventory_needed"
            break
        expected_path = tuple(TransitionObservation.model_validate(edge) for edge in gap["path"])
        route = tuple(edge.action for edge in expected_path)
        action = gap.get("action") if gap["kind"] in {"observe", "probe_action", "observe_outcome"} else None
        steps = route + ((action,) if action is not None else ())
        if history_depth is not None and len(steps) > history_depth:
            reason = "history_depth"
            break
        if len(steps) > transition_budget - cost:
            reason = "transition_budget"
            break
        count += 1
        cost += len(steps)
        guarded = conditional or inventory_action is not None
        try:
            if inventory_action is not None:
                assert read_outcome_inventory is not None
                outcome_reads += 1
                reading = read_outcome_inventory(expected_path, inventory_action)
            elif conditional:
                assert visit_conditional is not None
                reading = visit_conditional(ConditionalTraceProbe(expected_path, action, inspect_controls))
            else:
                assert reader is not None
                reading = reader(steps)
        except TraceReadStopped as stop:
            reason, stopped_read = str(stop), stop.evidence
            break
        current = start
        rejection = reading.rejection
        traversed = len(reading.transitions)
        stopped_at_branch = (
            guarded and rejection is None and 0 < traversed <= len(route)
            and reading.transitions[:-1] == expected_path[:traversed - 1]
            and reading.transitions[-1].after != expected_path[traversed - 1].after
        )
        if (traversed > len(steps)
                or (reading.prefix_action_hints and len(reading.prefix_action_hints) != traversed)
                or (rejection is None and traversed != len(steps) and not stopped_at_branch)
                or (rejection is not None and (traversed == len(steps) or rejection.action != steps[traversed]))
                or any(trial.action != expected for trial, expected in zip(reading.transitions, steps, strict=False))):
            reason = "incomplete_visit"
            break
        for trial in reading.transitions:
            if trial.before != current:
                reason = "disconnected_visit"
                break
            current = trial.after
        if (reason == "disconnected_visit" or current != reading.state
                or (rejection is not None and rejection.state != current)):
            reason = "disconnected_visit"
            break
        changed_path = reading.transitions[:len(route)] != expected_path
        if guarded and changed_path and not stopped_at_branch:
            reason, stopped_read = "unguarded_conditional_visit", reading.evidence()
            break
        inventory = reading.outcome_inventory
        if inventory is not None and (
            inventory_action is None or rejection is not None or changed_path
            or inventory.state != gap["state"] or inventory.state != reading.state
            or inventory.action != inventory_action
            or len(set(inventory.successors)) != len(inventory.successors)
        ):
            reason, stopped_read = "unbound_outcome_inventory", reading.evidence()
            break
        if inventory_action is not None and not changed_path and inventory is None:
            reason = "outcome_inventory_needed"
            break
        if inspect_controls and not changed_path:
            inspected_controls.add(gap["state"])
        previous = spec.states.get(reading.state)
        merged = _merge_state_readings(previous, reading.reading)
        if merged is None:
            reason = "conflicting_state_reading"
            assert previous is not None
            stopped_read = {"state": reading.state, "earlier": previous.model_dump(mode="json"),
                            "later": reading.reading.model_dump(mode="json")}
            break
        evidence = list(dict.fromkeys(
            (edge.before, edge.action, edge.after) for edge in (*spec.observations, *reading.transitions)
        ))
        unavailable = list(spec.unavailable_actions)
        if rejection is not None and rejection not in unavailable:
            unavailable.append(rejection)
        hints = dict(spec.action_hints)
        visible_at = [(edge.before, observed) for edge, observed in
                      zip(reading.transitions, reading.prefix_action_hints, strict=False)]
        for state, observed in (*visible_at, (reading.state, reading.action_hints)):
            if observed:
                hints[state] = sorted(set(observed).union(hints.get(state, ())))
        spec = FiniteTraceSpec(
            start=start, states={**spec.states, reading.state: merged},
            action_candidates=spec.action_candidates, unavailable_actions=unavailable, action_hints=hints,
            outcome_inventories=spec.outcome_inventories if inventory is None else [*spec.outcome_inventories, inventory],
            require_outcome_inventories=spec.require_outcome_inventories,
            observations=[TransitionObservation(before=before, action=verb, after=after)
                          for before, verb, after in evidence],
            coverage="reachable",
        )
        if stopped_at_branch:
            continue
        if changed_path:
            reason = "changed_observed_path"
            break
        if route_memory is not None:
            route_memory.observe(merged)
        if (stop_at_success and rejection is None and reading.reading.terminal == 1
                and all(spec.states[edge.before].owner == "hers" for edge in reading.transitions)):
            if count == observation_budget or len(steps) > transition_budget - cost:
                reason = "success_replay_budget"
                break
            count += 1
            cost += len(steps)
            try:
                replay = visit(steps)
            except TraceReadStopped as stop:
                reason, stopped_read = str(stop), stop.evidence
                break
            if ((replay.state, replay.transitions, replay.rejection) != (reading.state, reading.transitions, reading.rejection)
                    or _merge_state_readings(merged, replay.reading) is None):
                reason = "success_did_not_repeat"
                stopped_read = {"actions": steps, "earlier": reading.evidence(), "later": replay.evidence()}
                break
            reached = {"actions": list(steps), "terminal_observation": reading.reading.observation, "reset_visits": 2}
            reason = "success_repeated"
            break
    if stopped_read is not None and reason in {"conflicting_state_reading", "public_reading_changed", "success_did_not_repeat"}:
        contradiction = ContradictoryTraceRead(reason=reason, evidence=stopped_read)
        spec = spec.model_copy(update={"contradictory_read": contradiction})
    if model is None or reason != "verified":
        model = learn_finite_trace(spec, inspected_controls=inspected_controls, memory=memory)
    if reason == "observation_budget" and model["status"] == "proved":
        reason = "verified"
    omit = {"show_policy"}
    if not spec.action_hints:
        omit.add("action_hints")
    if spec.contradictory_read is None:
        omit.add("contradictory_read")
    if not spec.require_outcome_inventories:
        omit.add("require_outcome_inventories")
    body = {
        "schema": "aura.finite_trace_acquisition.v1",
        "status": "proved" if reason in {"verified", "success_repeated"} else "unresolved",
        "termination": reason,
        "visits": count, "transitions_requested": cost,
        "observation_budget": observation_budget, "transition_budget": transition_budget,
        "trace": spec.model_dump(mode="json", exclude=omit), "model": model,
    }
    if discover_controls is not None or visit_conditional is not None:
        body["control_visits"] = len(inspected_controls)
    if spec.require_outcome_inventories:
        body["outcome_inventory_visits"] = outcome_reads
    if reached is not None:
        body["replayed_success"] = reached
    elif model["status"] == "unresolved" and (gap := model.get("next_observation")) is not None:
        body["next_observation"] = gap
    if stopped_read is not None:
        body["stopped_read"] = stopped_read
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def _simulator_outcomes(
    states: dict[str, FiniteStateObservation], inventories: Iterable[OutcomeInventoryObservation],
) -> dict[tuple[str, str], tuple[str, ...]]:
    outcomes = {}
    for inventory in inventories:
        state, action = inventory.state, inventory.action
        if state not in states or action not in states[state].transitions:
            raise ValueError("the simulator outcome inventory must name a legal action")
        members = tuple(inventory.successors)
        if len(set(members)) != len(members) or set(members) - states.keys():
            raise ValueError("the simulator outcome inventory needs distinct declared successors")
        if states[state].transitions[action] not in members:
            raise ValueError("the ordinary simulator successor must still be possible")
        if (state, action) in outcomes:
            raise ValueError("the simulator needs one outcome inventory per action")
        outcomes[state, action] = members
    return outcomes


def explore_finite_snapshot(spec: FiniteTraceAcquisitionSpec, *, memory: FiniteOutcomeMemory | None = None) -> dict[str, Any]:
    """Expose a static simulator through observations rather than its transition table."""
    states = spec.world.checked()
    outcomes = _simulator_outcomes(states, spec.outcome_inventories)
    if (outcomes or spec.require_outcome_inventories) and spec.history_depth is not None:
        raise ValueError("branching simulation requires identified states")
    if spec.separate_control_reads and (spec.reveal_action_inventories or spec.history_depth is None):
        raise ValueError("separate control reads require hidden inventories and a declared public history limit")
    if spec.stop_at_success and spec.history_depth is None:
        raise ValueError("replaying a successful route requires a declared public history limit")
    if spec.history_depth is not None:
        result = _explore_public_snapshot(spec, states, memory=memory)
        body = {key: value for key, value in result.items() if key != "receipt_sha256"}
        body.update(observation_source="supplied_simulator_snapshot",
                    snapshot_sha256=canonical_request_hash(spec.world.model_dump(mode="json")))
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    actions = None if spec.reveal_action_inventories else sorted({
        action for state in states.values() for action in state.transitions
    })

    cursors: dict[tuple[str, str], int] = {}

    def visit(
        steps: tuple[str, ...], *, expected_path: tuple[TransitionObservation, ...] = (),
    ) -> TraceVisit:
        state = spec.world.start
        transitions = []
        rejection = None
        for index, action in enumerate(steps):
            following = states[state].transitions.get(action)
            if following is None:
                rejection = ActionRejectionObservation(state=state, action=action)
                break
            key = state, action
            if (possible := outcomes.get(key)) is not None:
                cursor = cursors.get(key, 0)
                following = possible[cursor]
                cursors[key] = (cursor + 1) % len(possible)
            transition = TransitionObservation(before=state, action=action, after=following)
            transitions.append(transition)
            state = following
            if index < len(expected_path) and transition != expected_path[index]:
                break
        row = states[state]
        reading = StateObservation(observation=row.observation, owner=row.owner, terminal=row.terminal,
                                   legal_actions=sorted(row.transitions) if spec.reveal_action_inventories else None)
        return TraceVisit(state, reading, tuple(transitions), rejection)

    def visit_conditional(probe: ConditionalTraceProbe) -> TraceVisit:
        steps = tuple(edge.action for edge in probe.path)
        if probe.action is not None:
            steps += (probe.action,)
        return visit(steps, expected_path=probe.path)

    def read_outcomes(path: tuple[TransitionObservation, ...], action: str) -> TraceVisit:
        reading = visit(tuple(edge.action for edge in path), expected_path=path)
        if reading.transitions != path or reading.rejection is not None:
            return reading
        successor = states[reading.state].transitions.get(action)
        if successor is None:
            return reading
        possible = outcomes.get((reading.state, action), (successor,))
        return replace(reading, outcome_inventory=OutcomeInventoryObservation(
            state=reading.state, action=action, successors=list(possible),
        ))

    result = acquire_finite_trace(
        spec.world.start, visit, observation_budget=spec.observation_budget, transition_budget=spec.transition_budget,
        action_candidates=actions, outcome_inventories=None if spec.require_outcome_inventories else spec.outcome_inventories,
        visit_conditional=visit_conditional if outcomes else None,
        require_outcome_inventories=spec.require_outcome_inventories,
        read_outcome_inventory=read_outcomes if spec.require_outcome_inventories else None,
        memory=memory,
    )
    body = {key: value for key, value in result.items() if key != "receipt_sha256"}
    snapshot = spec.world.model_dump(mode="json")
    if outcomes:
        snapshot = {"world": snapshot, "outcome_inventories": [
            inventory.model_dump(mode="json") for inventory in spec.outcome_inventories
        ]}
    body.update(observation_source="supplied_simulator_snapshot", snapshot_sha256=canonical_request_hash(snapshot))
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def acquire_public_history(
    read: Callable[[tuple[str, ...]], tuple[StateObservation, ...] | PublicTraceRead] | None = None,
    *, observation_budget: int, transition_budget: int, history_depth: int, stop_at_success: bool = False,
    read_controls: Callable[[tuple[str, ...]], PublicTraceRead] | None = None,
    instrument: PublicHistoryInstrument | None = None,
    memory: FiniteOutcomeMemory | None = None,
    route_memory: ObservedRouteMemory | RankedRouteMemory | None = None,
) -> dict[str, Any]:
    """Construct states from observable action histories within a reset episode.

    A separate read can supply newly observed control candidates at a typed
    inventory gap. A stepwise instrument verifies each retained prefix before
    it sends the next action. The older batch input validates complete visits.
    """
    if (read is None) == (instrument is None) or (read_controls is not None and instrument is not None):
        raise ValueError("Acquisition needs exactly one observation interface.")
    histories: dict[tuple[str, ...], StateObservation] = {}
    instrument_activity = {
        "resets": 0, "control_reads": 0,
        "accepted_actions": 0, "rejected_actions": 0, "unconfirmed_actions": 0,
    }

    def name(path: tuple[str, ...]) -> str:
        return canonical_request_hash(path)

    def reconcile(path: tuple[str, ...], reading: StateObservation) -> None:
        previous = histories.get(path)
        merged = _merge_state_readings(previous, reading)
        if merged is None:
            assert previous is not None
            raise TraceReadStopped("public_reading_changed", {
                "actions": path, "earlier": previous.model_dump(mode="json"), "later": reading.model_dump(mode="json"),
            })
        histories[path] = merged

    def guarded_read(steps: tuple[str, ...], *, controls: bool) -> PublicTraceRead:
        assert instrument is not None
        instrument_activity["resets"] += 1
        sample = instrument.reset()
        reconcile((), sample.reading)
        readings = [sample.reading]
        prefix_hints = []
        action_hints = sample.action_hints
        for index, action in enumerate(steps):
            accepted, sample = instrument.attempt(action)
            if type(accepted) is not bool:
                instrument_activity["unconfirmed_actions"] += 1
                raise TraceReadStopped("unconfirmed_action_trial", {"actions": steps[:index], "action": action})
            instrument_activity["accepted_actions" if accepted else "rejected_actions"] += 1
            reached = steps[:index + int(accepted)]
            reconcile(reached, sample.reading)
            if not accepted:
                hints = tuple(sorted(set(action_hints).union(sample.action_hints)))
                return PublicTraceRead(tuple(readings), hints, action, tuple(prefix_hints))
            prefix_hints.append(action_hints)
            action_hints = sample.action_hints
            readings.append(sample.reading)
        if controls and instrument.read_controls is not None:
            instrument_activity["control_reads"] += 1
            sample = instrument.read_controls()
            reconcile(steps, sample.reading)
            readings[-1] = sample.reading
            action_hints = tuple(sorted(set(action_hints).union(sample.action_hints)))
        return PublicTraceRead(tuple(readings), action_hints, prefix_action_hints=tuple(prefix_hints))

    def visit(steps: tuple[str, ...], *, controls: bool = False) -> TraceVisit:
        if instrument is not None:
            observed = guarded_read(steps, controls=controls)
        else:
            assert read is not None
            observed = read_controls(steps) if controls and read_controls is not None else read(steps)
            if not isinstance(observed, PublicTraceRead):
                observed = PublicTraceRead(observed)
        readings = observed.readings
        completed = len(readings) - 1
        rejected = observed.rejected_action
        if not (
            (rejected is None and completed == len(steps))
            or (rejected is not None and 0 <= completed < len(steps) and steps[completed] == rejected)
        ):
            raise TraceReadStopped("incomplete_public_history", {"actions": steps, "readings": len(readings)})
        if instrument is None:
            for depth, reading in enumerate(readings):
                reconcile(steps[:depth], reading)
        reached = steps[:completed]
        state = name(reached)
        rejection = ActionRejectionObservation(state=state, action=rejected) if rejected is not None else None
        return TraceVisit(state, histories[reached], tuple(
            TransitionObservation(before=name(steps[:i]), action=action, after=name(steps[:i + 1]))
            for i, action in enumerate(reached)
        ), rejection, tuple(sorted(set(observed.action_hints))), prefix_action_hints=observed.prefix_action_hints)

    can_read_controls = read_controls is not None or (instrument is not None and instrument.read_controls is not None)
    result = acquire_finite_trace(name(()), visit, observation_budget=observation_budget,
                                  transition_budget=transition_budget, history_depth=history_depth,
                                  stop_at_success=stop_at_success,
                                  discover_controls=partial(visit, controls=True) if can_read_controls else None,
                                  memory=memory, route_memory=route_memory)
    body = {key: value for key, value in result.items() if key != "receipt_sha256"}
    body.update(state_representation="public_action_history", history_depth=history_depth,
                histories={name(path): list(path) for path in histories})
    if route_memory is not None:
        body["route_search"] = {"proposed": route_memory.proposed, "refuted": route_memory.refuted}
        if route_memory.rejoined:
            body["route_search"]["rejoined_probes"] = route_memory.rejoined
        if route_memory.expanded:
            body["route_search"]["expanded_probes"] = route_memory.expanded
        if route_memory.transferred:
            body["route_search"]["projected_probes"] = route_memory.transferred
        if route_memory.fallback_transferred:
            body["route_search"]["fallback_projected_probes"] = route_memory.fallback_transferred
    if instrument is not None:
        body["instrument_activity"] = instrument_activity
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def _explore_public_snapshot(
    spec: FiniteTraceAcquisitionSpec, states: dict[str, FiniteStateObservation], *, memory: FiniteOutcomeMemory | None,
) -> dict[str, Any]:
    state = spec.world.start

    def observe(*, controls: bool = False) -> PublicObservation:
        row = states[state]
        inventory = sorted(row.transitions) if spec.reveal_action_inventories else None
        reading = StateObservation(observation=row.observation, owner=row.owner, terminal=row.terminal, legal_actions=inventory)
        hints = tuple(sorted(row.transitions)) if not spec.reveal_action_inventories and (
            controls or not spec.separate_control_reads
        ) else ()
        return PublicObservation(reading, hints)

    def reset() -> PublicObservation:
        nonlocal state
        state = spec.world.start
        return observe()

    def attempt(action: str) -> tuple[bool, PublicObservation]:
        nonlocal state
        following = states[state].transitions.get(action)
        if following is not None:
            state = following
        return following is not None, observe()

    instrument = PublicHistoryInstrument(reset, attempt, partial(observe, controls=True) if spec.separate_control_reads else None)
    assert spec.history_depth is not None
    result = acquire_public_history(instrument=instrument, observation_budget=spec.observation_budget,
                                    transition_budget=spec.transition_budget, history_depth=spec.history_depth,
                                    stop_at_success=spec.stop_at_success, memory=memory)
    model = result["model"]
    if model["status"] != "proved" or result.get("replayed_success") is not None:
        return result

    learned = FiniteObservationWorld.model_validate(model["world"])
    proof = model["abstraction"]
    if (any(row.owner != "hers" for row in learned.states.values())
            or proof["outcomes"][proof["start_class"]][0] != 1):
        return result

    from core.cognition.observed_task_learning import ObservedTask, replay_observed_task

    # Only the simulator adapter checks its terminal state. Replay sees
    # fresh readings from the same port that was used to acquire the model.
    replay = replay_observed_task(
        ObservedTask(learned, proof), instrument, lambda: states[state].terminal == 1,
        max_actions=spec.history_depth,
    )
    body = {key: value for key, value in result.items() if key != "receipt_sha256"}
    body["checked_policy_replay"] = replay
    return {**body, "receipt_sha256": canonical_request_hash(body)}
