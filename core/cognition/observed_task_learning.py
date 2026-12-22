"""Learn from verified finite traces and check a policy against fresh observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    recheck_finite_abstraction,
)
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


_FeatureClass = Annotated[str, Field(min_length=1, max_length=128)]


class ObservedTaskEvaluation(BaseModel):
    """Fit an evaluator from observed trials and a declarative observation projection."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    trace: FiniteTraceSpec
    feature_classes: dict[Annotated[str, Field(max_length=256)], _FeatureClass] = Field(max_length=FINITE_STATE_LIMIT)
    estimate: list[_FeatureClass] = Field(min_length=1, max_length=32)


def evaluate_observed_task(spec: ObservedTaskEvaluation) -> dict[str, Any]:
    """Report means with their support, grounded in a rechecked outcome certificate."""
    task = ObservedTask.from_trace(spec.trace)
    observed = {row.observation for row in task.world.states.values() if row.terminal is None}
    if spec.feature_classes.keys() != observed:
        raise ValueError("the projection must assign a class to each distinct nonterminal observation")
    fitted = fit_observed_task_evaluator(task, lambda reading: spec.feature_classes[reading.observation])
    body = {
        "schema": "aura.observed_task_estimates.v1", "status": "proved",
        "source_certificate_sha256": task.certificate["receipt_sha256"],
        "feature_projection_sha256": canonical_request_hash(spec.feature_classes),
        "estimates": {label: asdict(value) if (value := fitted.get(label)) is not None else None
                      for label in spec.estimate},
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}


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
            and (reading.legal_actions is None or sorted(reading.legal_actions) == sorted(expected.transitions))
        )

    def matches_with_controls(sample: PublicObservation) -> bool:
        if not matches(sample):
            return False
        if world.states[state].terminal is not None or sample.reading.legal_actions is not None:
            return True
        if instrument.read_controls is None:
            return False
        controls = instrument.read_controls()
        return matches(controls) and controls.reading.legal_actions is not None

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
