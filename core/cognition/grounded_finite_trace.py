"""Bind measured intervals or discover exact state signatures before checking a trace."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from core.cognition.finite_outcome_laws import (
    FiniteOutcomeLaw,
    FiniteOutcomeQuestion,
    prove_finite_outcome_law,
)
from core.cognition.finite_trace_model import (
    ActionInventoryObservation,
    ContradictoryTraceRead,
    FiniteTraceSpec,
    OutcomeInventoryObservation,
    StateObservation,
    TransitionObservation,
    learn_finite_trace,
)
from core.reasoning.observation_separation import minimum_observation_plan
from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

_Name = Annotated[str, Field(min_length=1, max_length=128)]
_Value = Annotated[int, Field(ge=-(1 << 63), lt=1 << 63)]
_Bounds = Annotated[list[_Value], Field(min_length=2, max_length=2)]
MeasurementIntervals = Annotated[dict[_Name, _Bounds], Field(min_length=1, max_length=16)]
RegionStatus = Literal["inside", "outside", "unresolved"]
_JOINT_AXIS_LIMIT = 4
_JOINT_INTERSECTION_LIMIT = 65_536


class StateAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    measurements: MeasurementIntervals
    reading: StateObservation


class CapturedMeasurement(BaseModel):
    """One instrumental capture, identified independently of its sequence label."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    surface: _Name
    epoch: _Name
    sequence: int = Field(ge=0, lt=1 << 63)
    capture_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    measurements: MeasurementIntervals
    layout_axes: list[_Name] | None = Field(default=None, min_length=1, max_length=16)
    controls: list[_Name] | None = Field(default=None, max_length=32)
    action_hints: list[_Name] = Field(default_factory=list, max_length=32)

    @field_validator("action_hints")
    @classmethod
    def _distinct_hints(cls, hints: list[str]) -> list[str]:
        if len(set(hints)) != len(hints):
            raise ValueError("the observed action hints repeat a choice")
        return hints

    @model_validator(mode="after")
    def _check_measurement_layout(self) -> CapturedMeasurement:
        if self.layout_axes is not None:
            axes = set(self.layout_axes)
            if len(axes) != len(self.layout_axes) or not self.measurements.keys() <= axes:
                raise ValueError("the measurement layout must declare each axis once and cover every reading")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, serialize: SerializerFunctionWrapHandler) -> dict[str, Any]:
        result = serialize(self)
        if not self.action_hints:
            result.pop("action_hints", None)
        if self.layout_axes is None:
            result.pop("layout_axes", None)
        return result


class MeasuredTrial(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    before: CapturedMeasurement
    after: CapturedMeasurement
    action: _Name


class GroundedFiniteTrace(BaseModel):
    """Observations with supplied anchors or exact state signatures learned from readings."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    anchors: dict[_Name, StateAnchor] | None = Field(default=None, min_length=1, max_length=128)
    starting_read: CapturedMeasurement
    trials: list[MeasuredTrial] = Field(max_length=512)
    state_reads: list[CapturedMeasurement] = Field(default_factory=list, max_length=512)
    repetitions: int = Field(default=2, ge=2, le=8)
    require_observed_controls: bool = False
    outcome_inventories: list[OutcomeInventoryObservation] = Field(default_factory=list, max_length=512)
    require_outcome_inventories: bool = False
    outcome: FiniteOutcomeQuestion | None = None
    outcome_region: MeasurementIntervals | None = None


def classify_measured_region(
    measurements: Mapping[str, list[int]], region: Mapping[str, list[int]],
) -> tuple[RegionStatus, list[str]]:
    """Return the deciding or unresolved axes of an interval containment test."""
    outside = []
    unresolved = []
    for axis, (lower, upper) in sorted(region.items()):
        observed = measurements.get(axis)
        if observed is None:
            unresolved.append(axis)
            continue
        lo, hi = observed
        if hi < lower or lo > upper:
            outside.append(axis)
        elif lo < lower or hi > upper:
            unresolved.append(axis)
    if outside:
        return "outside", outside
    if unresolved:
        return "unresolved", unresolved
    return "inside", []


def match_measured_anchors(
    anchors: Mapping[str, Mapping[str, list[int]]], measurements: Mapping[str, list[int]],
) -> tuple[str | None, list[str]]:
    """Find the compatible states and require containment to identify one."""
    candidates = sorted(name for name, bounds in anchors.items() if all(
        measurements[axis][1] >= lo and measurements[axis][0] <= hi
        for axis, (lo, hi) in bounds.items() if axis in measurements
    ))
    if len(candidates) == 1:
        name, = candidates
        if all(axis in measurements and lo <= measurements[axis][0] <= measurements[axis][1] <= hi
               for axis, (lo, hi) in anchors[name].items()):
            return name, candidates
    return None, candidates


def distinguish_anchors(
    anchors: Mapping[str, Mapping[str, list[int]]], measurements: Mapping[str, list[int]], candidates: list[str],
) -> tuple[list[str], dict[str, Any] | None]:
    """Find a bounded set of coordinates that narrows the compatible states."""
    if not candidates:
        return [], None
    if len(candidates) == 1:
        separating = [
            axis for axis, (lo, hi) in sorted(anchors[candidates[0]].items())
            if axis not in measurements or measurements[axis][0] < lo or hi < measurements[axis][1]
        ]
        return separating, None

    axes = sorted({axis for name in candidates for axis in anchors[name]})
    survivors = {}
    choices = []
    for axis in axes:
        left, right = measurements.get(axis, [-(1 << 63), (1 << 63) - 1])
        # Record membership changes only at interval endpoints, so the
        # possible readings need no enumeration over the coordinate range.
        events: dict[int, int] = defaultdict(int)
        events[left] = 0
        matching = 0
        for index, name in enumerate(candidates):
            flag = 1 << index
            if axis not in anchors[name]:
                matching |= flag
                continue
            lo, hi = anchors[name][axis]
            lo, hi = max(lo, left), min(hi, right)
            if lo <= hi:
                events[lo] ^= flag
                events[hi + 1] ^= flag
        masks = set()
        for point in sorted(events):
            if point > right:
                break
            matching ^= events[point]
            if matching:
                masks.add(matching)
        counts = [mask.bit_count() for mask in masks]
        if counts and min(counts) < len(candidates):
            survivors[axis] = masks
            choices.append((max(counts), min(counts), axis))
    if not choices:
        return [], None
    worst, best, axis = min(choices)
    recommendation = {"axis": axis, "max_compatible_anchors": worst, "requires_exact_reading": True}
    if worst == len(candidates):
        recommendation["min_compatible_anchors"] = best

    # Distinct features must be read in one capture. Counts are compatible
    # boxes under the recorded bounds, without assuming independence in the
    # world or assigning a probability to any particular reading.
    if worst > 1:
        joint, limited = _joint_anchor_read(survivors, worst)
        if joint is not None:
            recommendation["joint_measurement"] = joint
        if limited:
            recommendation["joint_search_limited"] = True
        ordered_axes = tuple(survivors)
        plan = minimum_observation_plan(len(candidates), tuple(survivors.values()))
        if (plan.first is not None and plan.worst_case_observations is not None
                and (joint is None or joint["max_compatible_anchors"] > 1
                     or plan.worst_case_observations < len(joint["axes"]))):
            recommendation["adaptive_measurement"] = {
                "first_axis": ordered_axes[plan.first],
                "worst_case_reads_to_isolate": plan.worst_case_observations,
                "requires_same_capture": True,
            }
    return list(survivors), recommendation


def _joint_anchor_read(survivors: Mapping[str, set[int]], worst_single: int) -> tuple[dict[str, Any] | None, bool]:
    prefixes = {(axis,): masks for axis, masks in survivors.items()}
    remaining = _JOINT_INTERSECTION_LIMIT
    recommendation = None
    best = (worst_single, 1, 0, ())
    for width in range(2, min(len(survivors), _JOINT_AXIS_LIMIT) + 1):
        combined: dict[tuple[str, ...], set[int]] = {}
        for axes in combinations(survivors, width):
            prior, final = prefixes[axes[:-1]], survivors[axes[-1]]
            remaining -= len(prior) * len(final)
            if remaining < 0:
                return recommendation, True
            masks = {joined for a in prior for b in final if (joined := a & b)}
            combined[axes] = masks
            if not masks:
                continue
            counts = [mask.bit_count() for mask in masks]
            score = (max(counts), width, min(counts), axes)
            if score < best:
                best = score
                recommendation = {
                    "axes": list(axes), "max_compatible_anchors": score[0], "min_compatible_anchors": score[2],
                    "requires_same_capture": True,
                }
                if score[0] == 1:
                    return recommendation, False
        prefixes = combined
    return recommendation, len(survivors) > _JOINT_AXIS_LIMIT


def _admit_recorded_trials(
    spec: GroundedFiniteTrace, scope: tuple[str, str],
) -> list[tuple[int, MeasuredTrial, str | None]]:
    """Check capture identity and chronology before letting a trial define state."""
    start = spec.starting_read
    captures = {start.sequence: start}
    capture_sequences = {start.capture_sha256: start.sequence}
    last_sequence = -1
    checked = []
    for number, trial in sorted(enumerate(spec.trials), key=lambda item: item[1].before.sequence):
        a, b = trial.before, trial.after
        if (a.sequence < start.sequence or not last_sequence <= a.sequence < b.sequence
                or (a.surface, a.epoch) != scope or (b.surface, b.epoch) != scope):
            checked.append((number, trial, "capture_scope_or_order"))
        elif any(captures.get(sample.sequence, sample) != sample for sample in (a, b)):
            checked.append((number, trial, "reconcile_capture"))
        elif a.capture_sha256 == b.capture_sha256 or any(
            capture_sequences.get(sample.capture_sha256, sample.sequence) != sample.sequence for sample in (a, b)
        ):
            checked.append((number, trial, "repeated_capture"))
        else:
            last_sequence = b.sequence
            capture_sequences.update((sample.capture_sha256, sample.sequence) for sample in (a, b))
            captures.update((sample.sequence, sample) for sample in (a, b))
            checked.append((number, trial, None))
    return checked


def _capture_layout(samples: list[CapturedMeasurement]) -> tuple[set[str], frozenset[str] | None]:
    axes = set().union(*(sample.measurements.keys() for sample in samples))
    layouts = {frozenset(sample.layout_axes) for sample in samples if sample.layout_axes is not None}
    if len(layouts) > 1:
        raise ValueError("captures in one scope must agree on their measurement layout")
    if layouts:
        layout, = layouts
        if not axes <= layout:
            raise ValueError("the observed axes disagree with the declared measurement layout")
        return axes, layout
    return axes, None


def _exact_state_signatures(
    samples: list[CapturedMeasurement], axes: set[str],
) -> dict[str, StateAnchor]:
    """Find complete point readings on the axes of the current capture layout."""
    if len(axes) > 16:
        raise ValueError("the observed state uses more than 16 axes")
    anchors: dict[str, StateAnchor] = {}
    for sample in samples:
        measurements = sample.measurements
        if measurements.keys() != axes or any(low != high for low, high in measurements.values()):
            continue
        identity = canonical_request_hash(measurements)
        key = f"observed:{identity}"
        if key not in anchors:
            anchors[key] = StateAnchor(measurements=measurements, reading=StateObservation(observation=key))
            if len(anchors) > 128:
                raise ValueError("the observed state signatures exceed the anchor limit")
    return anchors


def ground_finite_trace(spec: GroundedFiniteTrace, *, memory: FiniteOutcomeMemory | None = None) -> dict[str, Any]:
    """Admit only compelled anchor identities and repeated observed successors."""
    if spec.outcome_region is not None and (
        spec.outcome is None or spec.outcome.targets
        or any(lo > hi for lo, hi in spec.outcome_region.values())
    ):
        raise ValueError("an outcome region needs ordered bounds and an outcome question without named targets")
    scope = spec.starting_read.surface, spec.starting_read.epoch
    trials = _admit_recorded_trials(spec, scope)
    captures = {spec.starting_read.sequence: spec.starting_read}
    for _, trial, gap in trials:
        if gap is None:
            captures.update((sample.sequence, sample) for sample in (trial.before, trial.after))
    by_digest = {sample.capture_sha256: sample.sequence for sample in captures.values()}
    additional_reads = []
    read_gaps = []
    for number, sample in enumerate(spec.state_reads):
        if (sample.surface, sample.epoch) != scope or sample.sequence < spec.starting_read.sequence:
            read_gaps.append({"kind": "capture_scope_or_order", "state_read": number})
        elif sample.sequence in captures:
            if captures[sample.sequence] != sample:
                read_gaps.append({"kind": "reconcile_capture", "state_read": number})
        elif sample.capture_sha256 in by_digest:
            read_gaps.append({"kind": "repeated_capture", "state_read": number})
        else:
            captures[sample.sequence] = sample
            by_digest[sample.capture_sha256] = sample.sequence
            additional_reads.append((number, sample))
    samples = list(captures.values())
    observed_axes, layout = _capture_layout(samples)
    if spec.anchors is None:
        axes = set(layout) if layout is not None else observed_axes
        state_anchors = _exact_state_signatures(samples, axes)
    else:
        state_anchors = spec.anchors
        axes = set().union(*(anchor.measurements.keys() for anchor in state_anchors.values()))
        if layout is not None and not axes <= layout:
            raise ValueError("the supplied anchors need axes in the declared measurement layout")
    anchors = {name: anchor.measurements for name, anchor in state_anchors.items()}
    need_observed_controls = spec.require_observed_controls or spec.anchors is None
    control_reads: dict[str, dict[tuple[str, ...], set[int]]] = defaultdict(lambda: defaultdict(set))
    observed_hints: dict[str, set[str]] = defaultdict(set)

    def next_read(sample: CapturedMeasurement, candidates: list[str]) -> tuple[list[str], dict[str, Any] | None]:
        sample_axes, best = distinguish_anchors(anchors, sample.measurements, candidates)
        if spec.anchors is None:
            sample_axes = sorted(axis for axis in axes if axis not in sample.measurements
                                 or sample.measurements[axis][0] != sample.measurements[axis][1])
        return sample_axes, best

    def bound(sample: CapturedMeasurement) -> tuple[str | None, list[str]]:
        if sample.measurements.keys() - axes or any(lo > hi for lo, hi in sample.measurements.values()):
            raise ValueError("measurements need declared axes and ordered bounds")
        name, candidates = match_measured_anchors(anchors, sample.measurements)
        if name is not None and sample.action_hints:
            observed_hints[name].update(sample.action_hints)
        if name is not None and sample.controls is not None:
            actions = tuple(sorted(set(sample.controls)))
            if len(actions) != len(sample.controls):
                raise ValueError("the observed control inventory repeats a choice")
            control_reads[name][actions].add(sample.sequence)
        return name, candidates

    if any(lo > hi for bounds in anchors.values() for lo, hi in bounds.values()):
        raise ValueError("anchor intervals must be ordered")
    start, start_candidates = bound(spec.starting_read)
    gaps = []
    if start is None:
        sample_axes, next_measurement = next_read(spec.starting_read, start_candidates)
        gaps.append({"kind": "ground_start", "candidates": start_candidates,
                     "sample_axes": sample_axes,
                     **({"next_measurement": next_measurement} if next_measurement else {})})
    occurrences: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for number, trial, gap in trials:
        if gap is not None:
            gaps.append({"kind": gap, "trial": number})
            continue
        a, b = trial.before, trial.after
        before, from_candidates = bound(a)
        after, to_candidates = bound(b)
        if before is None or after is None:
            before_axes, before_measurement = next_read(a, from_candidates) if before is None else ([], None)
            after_axes, after_measurement = next_read(b, to_candidates) if after is None else ([], None)
            gaps.append({"kind": "ground_trial", "trial": number,
                         "before_candidates": from_candidates, "after_candidates": to_candidates,
                         "before_sample_axes": before_axes, "after_sample_axes": after_axes,
                         **({"before_next_measurement": before_measurement} if before_measurement else {}),
                         **({"after_next_measurement": after_measurement} if after_measurement else {})})
            continue
        occurrences[before, trial.action, after].append((a.sequence, b.sequence))
    gaps.extend(read_gaps)
    for number, sample in additional_reads:
        name, candidates = bound(sample)
        if name is None:
            axes_to_sample, best = next_read(sample, candidates)
            gaps.append({"kind": "ground_state_read", "state_read": number, "candidates": candidates,
                         "sample_axes": axes_to_sample, **({"next_measurement": best} if best else {})})
    successors: dict[tuple[str, str], set[str]] = defaultdict(set)
    observations = []
    for before, action, after in occurrences:
        successors[before, action].add(after)
    outcome_inventories: dict[tuple[str, str], set[frozenset[str]]] = defaultdict(set)
    for reading in spec.outcome_inventories:
        outcome_inventories[reading.state, reading.action].add(frozenset(reading.successors))
    inconsistent = set()
    for (before, action), results in sorted(successors.items()):
        inventory = outcome_inventories.get((before, action))
        if inventory:
            if len(inventory) != 1 or not results <= next(iter(inventory)):
                gaps.append({"kind": "reconcile_outcomes", "state": before, "action": action,
                             "inventories": sorted(sorted(row) for row in inventory), "successors": sorted(results)})
                inconsistent.add((before, action))
        elif len(results) > 1:
            ordered_results = sorted(results)
            witnesses = []
            for following in ordered_results[:2]:
                first, last = occurrences[before, action, following][0]
                witnesses.append({
                    "successor": following,
                    "before_sequence": first, "before_capture_sha256": captures[first].capture_sha256,
                    "after_sequence": last, "after_capture_sha256": captures[last].capture_sha256,
                })
            gaps.append({"kind": "reconcile_transition", "state": before, "action": action,
                         "successors": ordered_results, "witnesses": witnesses})
            inconsistent.add((before, action))
    for (before, action, after), samples in sorted(occurrences.items()):
        if (before, action) in inconsistent:
            continue
        # Neighboring transitions may share a boundary reading. An edge
        # needs disjoint capture pairs to count as independently repeated.
        last_used = -1
        independent = 0
        for first, last in samples:
            if first > last_used:
                independent += 1
                last_used = last
        if independent >= spec.repetitions:
            observations.append(TransitionObservation(before=before, action=action, after=after))
        else:
            gaps.append({"kind": "repeat_transition", "state": before, "action": action, "successor": after,
                         "observations": independent})

    attempted_actions: dict[str, set[str]] = defaultdict(set)
    for name, action, _ in occurrences:
        attempted_actions[name].add(action)
    inventories = []
    for name, choices in sorted(control_reads.items()):
        readings = set(choices)
        anchor = state_anchors[name].reading
        if anchor.terminal is not None:
            readings.add(())
        elif not need_observed_controls and anchor.legal_actions is not None:
            readings.add(tuple(sorted(anchor.legal_actions)))
        if len(readings) > 1 or any(not attempted_actions[name].issubset(options) for options in choices):
            gaps.append({
                "kind": "reconcile_controls", "state": name,
                "inventories": [list(options) for options in sorted(readings)],
                "tried_actions": sorted(attempted_actions[name]),
                "observed_inventories": [{"actions": list(options), "sequences": sorted(sequences)}
                                        for options, sequences in sorted(choices.items())],
            })
            continue
        (options, sequences), = choices.items()
        if len(sequences) >= spec.repetitions:
            inventories.append(ActionInventoryObservation(state=name, actions=list(options)))
    # A hint proposes a trial. An observed action, even one awaiting
    # repetition, should not be proposed again as an untried control.
    hints = {name: sorted(choices - attempted_actions[name]) for name, choices in sorted(observed_hints.items())
             if state_anchors[name].reading.terminal is None and choices - attempted_actions[name]}
    states = {
        name: anchor.reading.model_copy(update={"legal_actions": None}) if need_observed_controls else anchor.reading
        for name, anchor in state_anchors.items()
    }
    model = None
    if start is not None:
        contradictions = [gap for gap in gaps if gap["kind"] in {
            "reconcile_transition", "reconcile_controls", "reconcile_outcomes", "reconcile_capture",
        }]
        contradiction = ContradictoryTraceRead(
            reason="contradictory_grounding", evidence={"gaps": contradictions},
        ) if contradictions else None
        model = learn_finite_trace(FiniteTraceSpec(
            start=start, states=states, observations=observations, action_inventories=inventories, coverage="reachable",
            action_hints=hints,
            outcome_inventories=spec.outcome_inventories, require_outcome_inventories=spec.require_outcome_inventories,
            contradictory_read=contradiction,
        ), memory=memory if not gaps else None)
    body = {
        "schema": "aura.grounded_finite_trace.v1",
        "status": "proved" if not gaps and model is not None and model["status"] == "proved" else "unresolved",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json", exclude={
            field for field in ("outcome_inventories", "require_outcome_inventories", "state_reads", "outcome_region")
            if not getattr(spec, field)
        })),
        "capture_scope": {"surface": scope[0], "epoch": scope[1]},
        "grounding_gaps": gaps,
        "next_observation": gaps[0] if gaps else model.get("next_observation") if model else None,
        "model": model,
    }
    if spec.anchors is None:
        body["observed_state_signatures"] = anchors
    if spec.outcome is not None and body["status"] == "proved":
        assert model is not None
        # This is the checked reachable world, obtained from the readings.
        # Target identities outside that world need their own evidence.
        reachable_anchors = model["world"]["states"].keys() & state_anchors.keys()
        targets = set(spec.outcome.targets)
        if spec.outcome_region is not None:
            ambiguous = {}
            for name in sorted(reachable_anchors):
                relation, open_axes = classify_measured_region(anchors[name], spec.outcome_region)
                if relation == "unresolved":
                    ambiguous[name] = open_axes
                elif relation == "inside":
                    targets.add(name)
            if ambiguous:
                body.update(status="unresolved", next_observation={
                    "kind": "ground_outcome_region", "states": ambiguous,
                    "sample_axes": sorted({axis for axes in ambiguous.values() for axis in axes}),
                })
                return {**body, "receipt_sha256": canonical_request_hash(body)}
            body["outcome_region_targets"] = sorted(targets)
        absent = targets - reachable_anchors
        if absent:
            body.update(status="unresolved", next_observation={
                "kind": "ground_target", "states": sorted(absent),
            })
        else:
            question = FiniteOutcomeLaw.model_validate({
                **spec.outcome.model_dump(), "targets": sorted(targets) if spec.outcome_region is not None else spec.outcome.targets,
                "world": model["world"],
            })
            body["outcome"] = prove_finite_outcome_law(question)
    return {**body, "receipt_sha256": canonical_request_hash(body)}
