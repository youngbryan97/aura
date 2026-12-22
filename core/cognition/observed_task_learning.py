"""Learn from verified finite traces and check a policy against fresh observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from core.cognition.finite_state_abstraction import FiniteObservationWorld, recheck_finite_abstraction
from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation, learn_finite_trace
from core.runtime.chat_delivery_journal import canonical_request_hash


@dataclass(frozen=True, slots=True)
class ObservedTask:
    """A single-agent task induced from a closed set of measured trials."""

    world: FiniteObservationWorld
    certificate: dict[str, Any]

    @classmethod
    def from_trace(cls, trace: FiniteTraceSpec) -> ObservedTask:
        snapshot = trace.model_copy(deep=True)
        result = learn_finite_trace(snapshot)
        if result["status"] != "proved":
            raise ValueError("task learning requires a closed observed trace")
        world = FiniteObservationWorld.model_validate(result["world"])
        certificate = result["abstraction"]
        task = cls(world, certificate)
        task._checked_snapshot()
        return task

    def _checked_snapshot(self) -> tuple[FiniteObservationWorld, dict[str, Any]]:
        """Freeze the verified plan before asking any caller-owned instrument for a reading."""
        world = self.world.model_copy(deep=True)
        certificate = deepcopy(self.certificate)
        if not recheck_finite_abstraction(world, certificate):
            raise ValueError("task certificate did not replay against the observed world")
        if any(row.owner != "hers" for row in world.states.values()):
            raise ValueError("a single-agent task requires control of each step")
        return world, certificate


@dataclass(frozen=True, slots=True)
class ObservedEstimate:
    """Empirical value and support from distinct observed states."""

    mean: float
    samples: int


def fit_observed_task_evaluator(
    task: ObservedTask,
    features: Callable[[StateObservation], Hashable],
) -> dict[Hashable, ObservedEstimate]:
    """Fit a categorical outcome evaluator from a replayed proof and public readings."""
    world, certificate = task._checked_snapshot()
    samples: dict[Hashable, list[int]] = defaultdict(list)
    seen: set[tuple[Hashable, str, int]] = set()
    groups = certificate["class_by_state"]
    for name, state in world.states.items():
        if state.terminal is not None:
            continue
        reading = StateObservation(
            observation=state.observation, owner=state.owner, legal_actions=sorted(state.transitions),
        )
        key = features(reading)
        group = groups[name]
        row = key, reading.observation, group
        if row in seen:
            continue
        seen.add(row)
        samples[key].append(certificate["outcomes"][group][0])
    return {key: ObservedEstimate(sum(values) / len(values), len(values)) for key, values in samples.items()}


def replay_observed_task(
    task: ObservedTask,
    instrument: PublicHistoryInstrument,
    confirm_goal: Callable[[], bool],
    *,
    max_actions: int,
) -> dict[str, Any]:
    """Run a checked policy using a fresh reset. Stop at the first changed reading."""
    if type(max_actions) is not int or not 0 <= max_actions <= 512:
        raise ValueError("task replay requires a bounded action allowance")
    world, certificate = task._checked_snapshot()
    groups = certificate["class_by_state"]
    state = world.start
    executed: list[str] = []
    measured: list[dict[str, Any]] = []
    goal = certificate["outcomes"][groups[state]]

    def finish(reason: str) -> dict[str, Any]:
        body = {
            "status": "verified" if reason == "goal_confirmed" else "unresolved",
            "reason": reason, "actions": executed, "observations": measured,
            "certificate_sha256": certificate["receipt_sha256"],
        }
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    if goal[0] != 1 or goal[1] > max_actions:
        return finish("no_bounded_winning_policy")

    def matches(sample: PublicObservation) -> bool:
        reading = sample.reading
        measured.append(reading.model_dump(mode="json"))
        expected = world.states[state]
        return (
            (reading.observation, reading.owner, reading.terminal)
            == (expected.observation, expected.owner, expected.terminal)
            and (reading.legal_actions is None or set(reading.legal_actions) == expected.transitions.keys())
        )

    def matches_with_controls(sample: PublicObservation) -> bool:
        if not matches(sample):
            return False
        if (world.states[state].terminal is None and sample.reading.legal_actions is None
                and instrument.read_controls is not None):
            controls = instrument.read_controls()
            return matches(controls) and controls.reading.legal_actions is not None
        return True

    if not matches_with_controls(instrument.reset()):
        return finish("start_observation_changed")

    while world.states[state].terminal is None:
        action = certificate["optimal_actions"][groups[state]][0]
        accepted, sample = instrument.attempt(action)
        executed.append(action)
        state = world.states[state].transitions[action]
        if accepted is not True:
            measured.append(sample.reading.model_dump(mode="json"))
            return finish("action_or_observation_changed")
        if not matches_with_controls(sample):
            return finish("action_or_observation_changed")

    return finish("goal_confirmed" if confirm_goal() is True else "independent_goal_unconfirmed")
