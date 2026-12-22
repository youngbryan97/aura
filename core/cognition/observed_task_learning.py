"""Learn from verified finite traces and check a policy against fresh observations."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    recheck_finite_abstraction,
)
from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation, learn_finite_trace
from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory


@dataclass(frozen=True, slots=True)
class ObservedTask:
    """A single-agent task induced from a closed set of measured trials."""

    world: FiniteObservationWorld
    certificate: dict[str, Any]
    _environment_resolvers: frozenset[str] = frozenset()

    @classmethod
    def from_trace(cls, trace: FiniteTraceSpec, *, memory: FiniteOutcomeMemory | None = None) -> ObservedTask:
        snapshot = trace.model_copy(deep=True)
        result = learn_finite_trace(snapshot, memory=memory)
        if result["status"] != "proved":
            raise ValueError("task learning requires a closed observed trace")
        world = FiniteObservationWorld.model_validate(result["world"])
        certificate = result["abstraction"]
        resolvers = frozenset(branch["resolver"] for branch in result.get("environment_choices", ()))
        task = cls(world, certificate, resolvers)
        task._checked_snapshot()
        return task

    def _checked_snapshot(self) -> tuple[FiniteObservationWorld, dict[str, Any]]:
        """Freeze the verified plan before asking any caller-owned instrument for a reading."""
        world = self.world.model_copy(deep=True)
        certificate = deepcopy(self.certificate)
        if not recheck_finite_abstraction(world, certificate):
            raise ValueError("task certificate did not replay against the observed world")
        resolvers = self._environment_resolvers
        if (resolvers != {name for name, row in world.states.items() if row.owner != "hers"}
                or world.start in resolvers
                or any(world.states[name].terminal is not None or len(world.states[name].transitions) < 2
                       or resolvers.intersection(world.states[name].transitions.values()) for name in resolvers)):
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
        if state.terminal is not None or name in task._environment_resolvers:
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


class ObservedTaskProjection(BaseModel):
    """One trace and the feature class assigned to each of its public readings."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    trace: FiniteTraceSpec
    feature_classes: dict[Annotated[str, Field(max_length=256)], _FeatureClass] | None = Field(
        default=None, max_length=FINITE_STATE_LIMIT,
    )

    def checked_task(
        self, *, memory: FiniteOutcomeMemory | None = None, fields: list[list[str]] | None = None,
    ) -> tuple[ObservedTask, dict[str, str]]:
        task = ObservedTask.from_trace(self.trace, memory=memory)
        observed = {row.observation for name, row in task.world.states.items()
                    if row.terminal is None and name not in task._environment_resolvers}
        if fields is not None:
            if self.feature_classes is not None:
                raise ValueError("use either feature fields or individual observation classes")
            return task, {reading: _project_fields(reading, fields) for reading in sorted(observed)}
        if self.feature_classes is None or self.feature_classes.keys() != observed:
            raise ValueError("the projection must assign a class to each distinct nonterminal observation")
        return task, self.feature_classes


class ObservedTaskEvaluation(ObservedTaskProjection):
    """Fit and optionally measure transfer to separately supplied observations."""

    estimate: list[_FeatureClass] | None = Field(default=None, min_length=1, max_length=32)
    feature_fields: list[Annotated[list[Annotated[str, Field(min_length=1, max_length=64)]],
                                   Field(min_length=1, max_length=6)]] | None = Field(
        default=None, min_length=1, max_length=8,
    )
    check_replay_policy: bool = False
    holdout: ObservedTaskProjection | None = None


def _project_fields(reading: str, fields: list[list[str]]) -> str:
    """Apply a fixed field projection with exact scalar identity and no fallback for missing fields."""
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate field")
        return values

    try:
        record = json.loads(reading, object_pairs_hook=unique)
        parts = []
        for path in fields:
            value = record
            for key in path:
                if not isinstance(value, dict):
                    raise ValueError("field path must descend through records")
                value = value[key]
            if type(value) not in (str, int, float, bool, type(None)):
                raise ValueError("feature fields must select scalar values")
            parts.append(value)
        label = json.dumps(parts, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if len(label) <= 128:
            return label
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise ValueError("the requested feature fields must select scalars in every observed record") from exc
    raise ValueError("a projected feature class exceeds the receipt limit")


def _holdout_evaluation(
    fitted: dict[Hashable, ObservedEstimate], task: ObservedTask, labels: dict[str, str],
) -> dict[str, Any]:
    world, proof = task._checked_snapshot()
    groups = proof["class_by_state"]
    # Keep each public reading and verified outcome class once. A hidden
    # distinction may give one public reading more than one checked value.
    readings = {(row.observation, groups[name]) for name, row in world.states.items()
                if row.terminal is None and name not in task._environment_resolvers}
    baseline = sum(value.mean * value.samples for value in fitted.values()) / max(
        1, sum(value.samples for value in fitted.values()),
    )
    errors = []
    baseline_errors = []
    unsupported = set()
    for observation, group in sorted(readings):
        label = labels[observation]
        estimate = fitted.get(label)
        if estimate is None:
            unsupported.add(label)
            continue
        value = proof["outcomes"][group][0]
        errors.append(abs(value - estimate.mean))
        baseline_errors.append(abs(value - baseline))
    return {
        "certificate_sha256": proof["receipt_sha256"],
        "feature_projection_sha256": canonical_request_hash(labels),
        "observations": len(readings),
        "scored": len(errors),
        "unsupported_classes": sorted(unsupported),
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        "baseline_mean_absolute_error": sum(baseline_errors) / len(baseline_errors) if baseline_errors else None,
    }


def evaluate_observed_task(spec: ObservedTaskEvaluation, *, memory: FiniteOutcomeMemory | None = None) -> dict[str, Any]:
    """Report means with their support, grounded in a rechecked outcome certificate."""
    fields = spec.feature_fields
    if fields is not None and len({tuple(path) for path in fields}) != len(fields):
        raise ValueError("feature field paths must be distinct")
    if fields is None and spec.estimate is None:
        raise ValueError("name the classes to estimate or specify feature fields")
    task, labels = spec.checked_task(memory=memory, fields=fields)
    held_task = held_labels = None
    if spec.holdout is not None:
        held_task, held_labels = spec.holdout.checked_task(fields=fields)
        if labels.keys() & held_labels.keys():
            raise ValueError("the holdout must use nonterminal readings absent from training")
    fitted = fit_observed_task_evaluator(task, lambda reading: labels[reading.observation])
    requested = spec.estimate if spec.estimate is not None else sorted(set(labels.values()))[:32]
    body = {
        "schema": "aura.observed_task_estimates.v1", "status": "proved",
        "source_certificate_sha256": task.certificate["receipt_sha256"],
        "feature_projection_sha256": canonical_request_hash(labels),
        "estimates": {label: asdict(value) if (value := fitted.get(label)) is not None else None
                      for label in requested},
    }
    if fields is not None:
        body["feature_fields"] = fields
        body["fitted_classes"] = len(fitted)
    if held_task is not None and held_labels is not None:
        body["holdout"] = _holdout_evaluation(fitted, held_task, held_labels)
    if spec.check_replay_policy:
        world, certificate = task._checked_snapshot()
        policy, reason = _observable_policy(world, certificate, task._environment_resolvers)
        start = (world.start,)
        body["replay_policy"] = {"status": reason, "worst_case_actions": policy.distance.get(start),
                                 "initial_action": policy.actions.get(start)}
    return {**body, "receipt_sha256": canonical_request_hash(body)}


type _PossibleStates = tuple[str, ...]
type _ReadingKey = tuple[str, str, int | None, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _ObservablePolicy:
    actions: dict[_PossibleStates, str]
    distance: dict[_PossibleStates, int]


def _observable_policy(
    world: FiniteObservationWorld, certificate: dict[str, Any], resolvers: frozenset[str],
) -> tuple[_ObservablePolicy, str]:
    """Solve the reachable sets of states consistent with each complete public reading."""
    empty = _ObservablePolicy({}, {})
    groups, outcomes, policy = (certificate[key] for key in ("class_by_state", "outcomes", "optimal_actions"))
    if outcomes[groups[world.start]][0] != 1:
        return empty, "no_winning_policy"
    if not resolvers:
        # Replay of an identified deterministic history needs no set search.
        return _ObservablePolicy(
            {(name,): policy[group][0] for name, group in groups.items()
             if outcomes[group][0] == 1 and world.states[name].terminal is None},
            {(name,): outcomes[group][1] for name, group in groups.items() if outcomes[group][0] == 1},
        ), "proved"

    from core.cognition.what_a_small_world_comes_to import worked_out_by_number

    keys: dict[str, _ReadingKey] = {
        name: (row.observation, row.owner, row.terminal, tuple(sorted(row.transitions)))
        for name, row in world.states.items() if name not in resolvers
    }
    start = (world.start,)
    names: dict[_PossibleStates, int] = {start: 0}
    pending = deque([start])
    # Each real action takes two edges. The intermediate node exposes all
    # possible next readings, including when there is only one. The solver's
    # distance therefore measures worst-case real action count without bias
    # toward actions that happen to report fewer kinds of reading.
    nodes: list[tuple[str, int | None, tuple[int, ...]]] = [("hers", None, ())]
    by_action: dict[_PossibleStates, dict[str, int]] = {}
    edge_count = 0
    inspected = 0
    while pending:
        possible = pending.popleft()
        _, _, terminal, actions = keys[possible[0]]
        choices = {}
        for action in actions:
            readings: dict[_ReadingKey, set[str]] = defaultdict(set)
            for name in possible:
                destination = world.states[name].transitions[action]
                for following in (world.states[destination].transitions.values()
                                  if destination in resolvers else (destination,)):
                    inspected += 1
                    if inspected > 262_144:
                        return empty, "observation_policy_budget"
                    readings[keys[following]].add(following)
            successors = []
            for reading in readings.values():
                group = tuple(sorted(reading))
                if group not in names:
                    names[group] = len(nodes)
                    nodes.append(("hers", None, ()))
                    pending.append(group)
                successors.append(names[group])
            edge_count += 1 + len(successors)
            if len(nodes) >= 8192 or edge_count > 32768:
                return empty, "observation_policy_budget"
            choices[action] = len(nodes)
            nodes.append(("against", None, tuple(successors)))
        nodes[names[possible]] = ("hers", terminal, tuple(choices.values()))
        by_action[possible] = choices

    solved = worked_out_by_number(len(nodes), nodes.__getitem__, lambda row: row[2],
                                  lambda row: row[1], lambda row: row[0])
    if not solved.complete or int(solved.forced[0]) != 1:
        return empty, "no_observation_compatible_winning_policy"

    distances = {}
    chosen = {}
    for possible, index in names.items():
        if int(solved.forced[index]) != 1:
            continue
        turns = int(solved.turns[index])
        if turns == 0:
            distances[possible] = 0
            continue
        # Recheck the selected edge against every possible next reading's
        # rank. A replay may take only actions with this strict descent.
        for action, relay in by_action[possible].items():
            successors = nodes[relay][2]
            if (int(solved.forced[relay]) == 1
                    and all(int(solved.forced[dest]) == 1 and 0 <= int(solved.turns[dest]) < turns
                            for dest in successors)
                    and max(int(solved.turns[dest]) for dest in successors) == turns - 2):
                chosen[possible] = action
                distances[possible] = turns // 2
                break
        else:
            return empty, "observation_policy_unconfirmed"
    return _ObservablePolicy(chosen, distances), "proved"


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
    resolvers = task._environment_resolvers
    possible = (world.start,)
    policy, reason = _observable_policy(world, certificate, resolvers)
    executed: list[str] = []
    measured: list[dict[str, Any]] = []
    resolved: list[dict[str, str]] = []
    ambiguity: list[dict[str, Any]] = []

    def finish(reason: str) -> dict[str, Any]:
        body = {
            "status": "verified" if reason == "goal_confirmed" else "unresolved",
            "reason": reason, "actions": executed, "observations": measured,
            "certificate_sha256": certificate["receipt_sha256"],
            **({"resolved_outcomes": resolved} if resolved else {}),
            **({"possible_outcomes": ambiguity} if ambiguity else {}),
        }
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    if reason not in {"proved", "no_winning_policy"}:
        return finish(reason)
    if policy.distance.get(possible, max_actions + 1) > max_actions:
        return finish("no_bounded_winning_policy")

    def matches(reading: StateObservation, name: str) -> bool:
        expected = world.states[name]
        return (
            (reading.observation, reading.owner, reading.terminal)
            == (expected.observation, expected.owner, expected.terminal)
            and (reading.legal_actions is None or sorted(reading.legal_actions) == sorted(expected.transitions))
        )

    def identify(sample: PublicObservation, candidates: _PossibleStates) -> _PossibleStates:
        reading = sample.reading
        measured.append(reading.model_dump(mode="json"))
        matching = tuple(name for name in candidates if matches(reading, name))
        if not matching:
            return ()
        if reading.legal_actions is None and reading.terminal is None:
            if instrument.read_controls is None:
                return ()
            controls = instrument.read_controls().reading
            measured.append(controls.model_dump(mode="json"))
            if controls.legal_actions is None:
                return ()
            matching = tuple(name for name in matching if matches(controls, name))
        return matching

    if not identify(instrument.reset(), possible):
        return finish("start_observation_changed")

    while policy.distance[possible] > 0:
        action = policy.actions[possible]
        accepted, sample = instrument.attempt(action)
        executed.append(action)
        if accepted is not True:
            measured.append(sample.reading.model_dump(mode="json"))
            return finish("action_or_observation_changed")
        destinations = {world.states[name].transitions[action] for name in possible}
        candidates = tuple(sorted({
            following for destination in destinations
            for following in (world.states[destination].transitions.values()
                              if destination in resolvers else (destination,))
        }))
        reached = identify(sample, candidates)
        if policy.distance.get(reached, max_actions + 1) >= policy.distance[possible]:
            return finish("action_or_observation_changed")
        if len(possible) == len(reached) == 1 and destinations & resolvers:
            resolved.append({"before": possible[0], "action": action, "after": reached[0]})
        elif len(reached) > 1 or len(possible) > 1:
            ambiguity.append({"before": list(possible), "action": action, "after": list(reached)})
        possible = reached

    return finish("goal_confirmed" if confirm_goal() is True else "independent_goal_unconfirmed")
