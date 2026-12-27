"""Learn from verified finite traces and check a policy against fresh observations."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations
from math import isfinite
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    recheck_finite_abstraction,
)
from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation, learn_finite_trace
from core.cognition.observed_task_numeric_projection import (
    NumericProjection, fit_checked_numeric_projection, measured_number,
)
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
    def from_trace(cls, trace: FiniteTraceSpec, *, memory: FiniteOutcomeMemory | None = None,
                   retain_outcomes: bool = True) -> ObservedTask:
        snapshot = trace.model_copy(deep=True)
        result = learn_finite_trace(snapshot, memory=memory, retain_outcomes=retain_outcomes)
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
        allow_missing_fields: bool = False, numeric: NumericProjection | None = None,
    ) -> tuple[ObservedTask, dict[str, str]]:
        task = ObservedTask.from_trace(self.trace, memory=memory)
        observed = _observed_readings(task)
        if fields is not None:
            if self.feature_classes is not None:
                raise ValueError("use either feature fields or individual observation classes")
            labels = {}
            for reading in sorted(observed):
                try:
                    labels[reading] = _project_fields(reading, fields, numeric=numeric)
                except _MissingFeatureError:
                    if not allow_missing_fields:
                        raise
            return task, labels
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
    discover_feature_fields: bool = False
    additional_training: list[FiniteTraceSpec] | None = Field(default=None, min_length=1, max_length=3)
    check_replay_policy: bool = False
    holdout: ObservedTaskProjection | None = None


def _observed_readings(task: ObservedTask) -> set[str]:
    return {row.observation for name, row in task.world.states.items()
            if row.terminal is None and name not in task._environment_resolvers}


class _MissingFeatureError(ValueError):
    """The observation did not establish a value for a selected field."""


def _structured_reading(reading: str) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate field")
        return values

    decoded = json.loads(reading, object_pairs_hook=unique)
    if not isinstance(decoded, dict):
        raise ValueError("feature fields require a structured observation")
    return decoded


def _record_identity(reading: str) -> str:
    return json.dumps(_structured_reading(reading), sort_keys=True, allow_nan=False)


def _label(parts: list[Any]) -> str:
    label = json.dumps(parts, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    if len(label) > 128:
        raise ValueError("a projected feature class exceeds the receipt limit")
    return label


def _project_fields(reading: str, fields: list[list[str]], *, numeric: NumericProjection | None = None) -> str:
    """Apply a fixed field projection with exact scalar identity and no fallback for missing fields."""
    try:
        record = _structured_reading(reading)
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
        if numeric is not None:
            value = measured_number(parts[0])
            if value is None:
                raise KeyError("numeric field unavailable")
            if not numeric.lower <= value <= numeric.upper:
                return "outside the measured numeric range"
            return _label([value > numeric.split])
        return _label(parts)
    except KeyError as exc:
        raise _MissingFeatureError(
            "the requested feature fields must select bounded scalars in every observed record"
        ) from exc
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("the requested feature fields must select bounded scalars in every observed record") from exc


def _scalar_fields(record: dict[str, Any], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    fields = {}
    for key, value in record.items():
        if not 0 < len(key) <= 64:
            continue
        path = (*prefix, key)
        if isinstance(value, dict) and len(path) < 6:
            fields.update(_scalar_fields(value, path))
        elif type(value) in (str, int, bool, type(None)) or (type(value) is float and isfinite(value)):
            if len(json.dumps(value, ensure_ascii=True)) <= 60:
                fields[path] = value
    return fields


def _training_measurements(task: ObservedTask) -> dict[str, tuple[int, ...]]:
    world, proof = task._checked_snapshot()
    classes: dict[str, set[int]] = defaultdict(set)
    for name, row in world.states.items():
        if row.terminal is None and name not in task._environment_resolvers:
            classes[row.observation].add(proof["class_by_state"][name])
    return {observation: tuple(proof["outcomes"][group][0] for group in sorted(groups))
            for observation, groups in sorted(classes.items())}


def _leave_reading_out_error(
    outcomes: dict[str, tuple[int, ...]], labels: dict[str, str],
) -> Fraction | None:
    totals = _outcome_totals(outcomes, labels)
    error_by_count: dict[int, int] = defaultdict(int)
    for reading, values in outcomes.items():
        total, count = totals[labels[reading]]
        # Remove all observations associated with this exact public reading,
        # including hidden states that were resolved only in the training trace.
        remaining = count - len(values)
        if not remaining:
            return None
        expected_numerator = total - sum(values)
        error_by_count[remaining] += sum(abs(value * remaining - expected_numerator) for value in values)
    return sum((Fraction(error, count) for count, error in error_by_count.items()), Fraction())


def _outcome_totals(outcomes: dict[str, tuple[int, ...]], labels: dict[str, str]) -> dict[str, tuple[int, int]]:
    totals: dict[str, tuple[int, int]] = {}
    for reading, values in outcomes.items():
        label = labels[reading]
        total, count = totals.get(label, (0, 0))
        totals[label] = total + sum(values), count + len(values)
    return totals


def _leave_trace_out_errors(
    traces: list[dict[str, tuple[int, ...]]], totals: dict[str, tuple[int, int]], labels: dict[str, str],
) -> list[Fraction] | None:
    errors = []
    for trace in traces:
        if not trace:
            return None
        remaining = {}
        for label, (total, count) in _outcome_totals(trace, labels).items():
            pooled_total, pooled_count = totals[label]
            if count == pooled_count:
                return None
            remaining[label] = Fraction(pooled_total - total, pooled_count - count)
        error = sum(abs(value - remaining[labels[reading]]) for reading, values in trace.items() for value in values)
        errors.append(error / sum(map(len, trace.values())))
    return errors


def _discover_fields(
    traces: list[dict[str, tuple[int, ...]]], outcomes: dict[str, tuple[int, ...]],
) -> tuple[list[list[str]], dict[str, str], dict[str, Any], NumericProjection | None]:
    if len(outcomes) < 2:
        raise ValueError("field discovery needs multiple distinct training readings")
    try:
        rows = {reading: _scalar_fields(_structured_reading(reading)) for reading in outcomes}
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("field discovery needs unambiguous structured training readings") from exc
    common = sorted(set.intersection(*(set(row) for row in rows.values())))
    varying = [field for field in common if len({_label([row[field]]) for row in rows.values()}) > 1]
    if len(varying) > 16:
        raise ValueError("field discovery exceeded its varying-field budget")
    count = sum(map(len, outcomes.values()))
    cross_trace = len(traces) > 1

    def errors(labels: dict[str, str]) -> list[Fraction] | None:
        if cross_trace:
            return _leave_trace_out_errors(traces, _outcome_totals(outcomes, labels), labels)
        error = _leave_reading_out_error(outcomes, labels)
        return [error / count] if error is not None else None

    baseline = errors(dict.fromkeys(outcomes, "all"))
    if baseline is None:
        raise ValueError("field discovery needs nonterminal training readings in each trace")
    best = sum(baseline)
    best_errors = baseline
    best_fields = None
    best_labels = {}
    numeric = None
    covered = None
    tried = 0
    for width in (1, 2):
        for fields in combinations(varying, width):
            labels = {reading: _label([row[field] for field in fields]) for reading, row in rows.items()}
            tried += 1
            candidate = errors(labels)
            if (candidate is not None and sum(candidate) < best
                    and all(error <= control for error, control in zip(candidate, baseline, strict=True))):
                best, best_fields, best_labels = sum(candidate), fields, labels
                best_errors = candidate
    if cross_trace:
        for field in varying:
            values = {reading: value for reading, row in rows.items()
                      if (value := measured_number(row[field])) is not None}
            if values.keys() != rows.keys():
                continue
            tried += 1
            fitted = fit_checked_numeric_projection(field, values, traces)
            if fitted is None:
                continue
            model, candidate, coverage = fitted
            if (sum(candidate) < best
                    and all(error <= control for error, control in zip(candidate, baseline, strict=True))):
                numeric = model
                covered = coverage
                best, best_fields, best_errors = sum(candidate), (field,), candidate
                best_labels = {reading: _label([value > model.split]) for reading, value in values.items()}
    if best_fields is None:
        raise ValueError("no supported field projection beat the training-mean control")
    discovery = {
        "candidate_projections": tried,
        "training_readings": len(outcomes),
    }
    if cross_trace:
        discovery["leave_trace_out"] = [
            {"observations": sum(map(len, trace.values())),
             **({"in_range_observations": covered[index]} if covered is not None else {}),
             "mean_absolute_error": float(error),
             "baseline_mean_absolute_error": float(control)}
            for index, (trace, error, control) in enumerate(zip(traces, best_errors, baseline, strict=True))
        ]
    else:
        discovery["leave_reading_out_mean_absolute_error"] = float(best_errors[0])
        discovery["leave_reading_out_baseline_mean_absolute_error"] = float(baseline[0])
    return [list(path) for path in best_fields], best_labels, discovery, numeric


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
    missing = 0
    for observation, group in sorted(readings):
        label = labels.get(observation)
        if label is None:
            missing += 1
            continue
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
        "missing_feature_observations": missing,
        "unsupported_classes": sorted(unsupported),
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        "baseline_mean_absolute_error": sum(baseline_errors) / len(baseline_errors) if baseline_errors else None,
    }


def evaluate_observed_task(spec: ObservedTaskEvaluation, *, memory: FiniteOutcomeMemory | None = None) -> dict[str, Any]:
    """Report means with their support, grounded in a rechecked outcome certificate."""
    fields = spec.feature_fields
    if fields is not None and len({tuple(path) for path in fields}) != len(fields):
        raise ValueError("feature field paths must be distinct")
    if spec.additional_training and not spec.discover_feature_fields:
        raise ValueError("additional training traces require field discovery")
    discovery = None
    numeric = None
    training_certificates = []
    if spec.discover_feature_fields:
        if spec.feature_classes is not None or fields is not None:
            raise ValueError("field discovery requires training readings without a supplied projection")
        task = ObservedTask.from_trace(spec.trace, memory=memory)
        tasks = [task, *(ObservedTask.from_trace(trace, retain_outcomes=False) for trace in spec.additional_training or ())]
        traces = [_training_measurements(training) for training in tasks]
        outcomes = {}
        seen = set()
        for trace in traces:
            if spec.additional_training:
                identities = {_record_identity(reading) for reading in trace}
                if len(identities) != len(trace) or identities & seen:
                    raise ValueError("training traces must use distinct nonterminal readings")
                seen.update(identities)
            outcomes.update(trace)
        fields, labels, discovery, numeric = _discover_fields(traces, outcomes)
        fitted = {label: ObservedEstimate(total / count, count)
                  for label, (total, count) in _outcome_totals(outcomes, labels).items()}
        training_certificates = [training.certificate["receipt_sha256"] for training in tasks]
    else:
        if fields is None and spec.estimate is None:
            raise ValueError("name the classes to estimate or specify feature fields")
        task, labels = spec.checked_task(memory=memory, fields=fields)
        fitted = fit_observed_task_evaluator(task, lambda reading: labels[reading.observation])
    held_task = held_labels = None
    if spec.holdout is not None:
        held_task, held_labels = spec.holdout.checked_task(fields=fields, allow_missing_fields=True, numeric=numeric)
        if fields is None:
            repeated = bool(labels.keys() & held_labels.keys())
        else:
            # Field projections have already validated these records. Layout
            # and key order cannot turn a training record into a fresh reading.
            training_records = {_record_identity(reading) for reading in labels}
            repeated = any(_record_identity(reading) in training_records for reading in _observed_readings(held_task))
        if repeated:
            raise ValueError("the holdout must use nonterminal readings absent from training")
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
    if discovery is not None:
        body["projection_discovery"] = discovery
    if numeric is not None:
        body["numeric_projection"] = {"split": str(numeric.split), "range": [str(numeric.lower), str(numeric.upper)]}
    if spec.additional_training:
        body["training_certificates"] = training_certificates
    if held_task is not None and held_labels is not None:
        body["holdout"] = _holdout_evaluation(fitted, held_task, held_labels)
    if spec.check_replay_policy:
        world, certificate = task._checked_snapshot()
        policy, reason = _observable_policy(world, certificate, task._environment_resolvers)
        start = (world.start,)
        body["replay_policy"] = {"status": reason, "worst_case_actions": policy.distance.get(start),
                                 "initial_action": policy.actions.get(start)}
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def describe_observed_task_evaluation(receipt: dict[str, Any]) -> tuple[str, str, str]:
    """Render the checked estimate and its scope without depending on cache state."""
    estimates = []
    paths = [
        " → ".join(json.dumps(key, ensure_ascii=False) for key in field)
        for field in receipt.get("feature_fields", ())
    ]
    numeric = receipt.get("numeric_projection")
    for name, row in receipt["estimates"].items():
        if row is None:
            # Unsupported requests can be arbitrary names, even when the
            # supported classes come from a structured projection.
            estimates.append(f"{json.dumps(name, ensure_ascii=False)} has no fitted estimate.")
            continue
        label = json.dumps(name, ensure_ascii=False)
        if numeric is not None:
            operator = ">" if json.loads(name)[0] else "≤"
            label = f"{paths[0]} {operator} {numeric['split']}"
        elif paths:
            label = ", ".join(
                f"{path} = {json.dumps(value, ensure_ascii=False)}"
                for path, value in zip(paths, json.loads(name), strict=True)
            )
        count = row["samples"]
        unit = "observation" if count == 1 else "observations"
        estimates.append(f"For {label}, the mean outcome was {row['mean']:.4g} across {count} {unit}.")
    detail = " ".join(estimates)
    if (discovery := receipt.get("projection_discovery")) is not None:
        detail += f" Training selected {', '.join(paths)} from {discovery['candidate_projections']} candidate projections."
        if numeric is not None:
            lower, upper = numeric["range"]
            detail += f" The numeric evaluator splits at {numeric['split']} within the observed range {lower} to {upper}."
        if (folds := discovery.get("leave_trace_out")) is not None:
            mean = sum(fold["mean_absolute_error"] for fold in folds) / len(folds)
            control = sum(fold["baseline_mean_absolute_error"] for fold in folds) / len(folds)
            detail += (f" Leaving each of {len(folds)} training traces out in turn gave mean error"
                       f" {mean:.4g}, compared with {control:.4g} for the training-mean control.")
            if all("in_range_observations" in fold for fold in folds):
                covered = sum(fold["in_range_observations"] for fold in folds)
                total = sum(fold["observations"] for fold in folds)
                detail += (f" The fitted rule covered {covered} of {total} validation observations."
                           " The remaining observations contributed the control error.")
        else:
            detail += (f" Leaving each reading out in turn gave error"
                       f" {discovery['leave_reading_out_mean_absolute_error']:.4g},"
                       f" compared with {discovery['leave_reading_out_baseline_mean_absolute_error']:.4g}"
                       " for the training-mean control.")
    if (held := receipt.get("holdout")) is not None:
        detail += f" Scored {held['scored']} of {held['observations']} held-out observations against checked outcomes."
        if held["scored"]:
            detail += (f" Mean absolute error was {held['mean_absolute_error']:.4g}."
                       f" The training-mean baseline had error {held['baseline_mean_absolute_error']:.4g}"
                       " on the same observations.")
        if missing := held.get("missing_feature_observations", 0):
            unit = "observation" if missing == 1 else "observations"
            detail += f" At least one chosen field was missing from {missing} held-out {unit}."
        if held["unsupported_classes"]:
            detail += " No training estimate covered " + ", ".join(map(json.dumps, held["unsupported_classes"])) + "."
    if (policy := receipt.get("replay_policy")) is not None:
        if policy["status"] == "proved":
            bound = policy["worst_case_actions"]
            first = policy["initial_action"]
            detail += f" A policy using only the observed readings needs at most {bound} actions."
            if first is not None:
                detail += f" Its first action is {json.dumps(first, ensure_ascii=False)}."
        elif policy["status"] == "observation_policy_budget":
            detail += " The search over possible states reached its work limit."
        else:
            detail += " The supplied model did not establish a winning policy using the available readings."
    return (
        "the observed trials",
        "empirical outcome estimates",
        f"{detail} The outcomes come from the rechecked transition model within the supplied scope.",
    )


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
