from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace

import pytest

from core.agency.measure_pixel_transitions import ground_pixel_transitions
from core.agency.pixels_inside_control_trials import (
    FrozenPixelFrame,
    PixelPress,
    ScheduledPixelPress,
)
from core.cognition.finite_trace_model import OutcomeInventoryObservation, StateObservation
from core.cognition.grounded_finite_trace import (
    CapturedMeasurement,
    GroundedFiniteTrace,
    MeasuredTrial,
    StateAnchor,
    ground_finite_trace,
)
from core.cognition.native_problem import work_out_native_problem


def _anchors():
    return {
        "ready": StateAnchor(measurements={"indicator": [0, 20]}, reading=StateObservation(observation="ready", legal_actions=["step"])),
        "finished": StateAnchor(measurements={"indicator": [230, 255]}, reading=StateObservation(observation="finished", terminal=1)),
    }


def _measurement(sequence, bounds):
    return CapturedMeasurement(
        surface="owned", epoch="one", sequence=sequence,
        capture_sha256=hashlib.sha256(str(sequence).encode()).hexdigest(),
        measurements={"indicator": bounds},
    )


@pytest.mark.asyncio
async def test_grounding_discovers_state_signatures_without_supplied_state_names():
    def capture(sequence, point, controls):
        return _measurement(sequence, [point, point]).model_copy(update={"controls": controls})

    start = capture(0, 12, ["advance"])
    end = capture(1, 34, [])
    repeat = MeasuredTrial(before=capture(2, 12, ["advance"]), after=capture(3, 34, []), action="advance")
    spec = GroundedFiniteTrace(starting_read=start, trials=[
        MeasuredTrial(before=start, after=end, action="advance"), repeat,
    ])
    proof = ground_finite_trace(spec)
    assert proof["status"] == "proved"
    world = proof["model"]["world"]
    next_state = world["states"][world["start"]]["transitions"]["advance"]
    assert proof["observed_state_signatures"][world["start"]] == {"indicator": [12, 12]}
    assert proof["observed_state_signatures"][next_state] == {"indicator": [34, 34]}
    assert all(state["terminal"] is None for state in world["states"].values())

    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": spec.model_dump(mode="json", exclude_none=True)})
    result = await work_out_native_problem(request, within_s=8)
    assert result is not None and result.complete
    assert result.receipt["worker_evidence"]["observed_state_signatures"] == proof["observed_state_signatures"]

    changed = repeat.model_copy(update={"after": capture(3, 50, [])})
    conflicting_spec = spec.model_copy(update={"trials": [spec.trials[0], changed]})
    contradictory = ground_finite_trace(conflicting_spec)
    assert contradictory["status"] == "unresolved"
    gap = contradictory["next_observation"]
    assert gap["kind"] == "reconcile_transition"
    assert {witness["successor"] for witness in gap["witnesses"]} == set(gap["successors"])
    assert {witness["before_capture_sha256"]: witness["after_capture_sha256"] for witness in gap["witnesses"]} == {
        start.capture_sha256: end.capture_sha256, changed.before.capture_sha256: changed.after.capture_sha256,
    }
    conflicting_request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                                       "inputs": conflicting_spec.model_dump(mode="json", exclude_none=True)})
    conflicting_answer = await work_out_native_problem(conflicting_request, within_s=8)
    assert conflicting_answer is not None and not conflicting_answer.complete
    assert "from the same measured state reached different successors" in conflicting_answer.text
    assert "0 → 1" in conflicting_answer.text and "2 → 3" in conflicting_answer.text

    blurred = start.model_copy(update={"measurements": {"indicator": [11, 13]}})
    unresolved = ground_finite_trace(spec.model_copy(update={"starting_read": blurred, "trials": [repeat]}))
    assert unresolved["status"] == "unresolved"
    assert unresolved["next_observation"]["sample_axes"] == ["indicator"]

    controls_unknown = repeat.model_copy(update={"after": capture(3, 34, None)})
    unresolved = ground_finite_trace(spec.model_copy(update={"trials": [spec.trials[0], controls_unknown]}))
    assert unresolved["status"] == "unresolved"
    assert unresolved["next_observation"]["kind"] == "observe_actions"
    extended = spec.model_copy(update={
        "trials": [spec.trials[0], controls_unknown], "state_reads": [capture(5, 34, [])],
    })
    settled = ground_finite_trace(extended)
    assert settled["status"] == "proved" and settled["model"]["observed_state_actions"] == 1
    duplicate = extended.model_copy(update={"state_reads": [end, end]})
    assert ground_finite_trace(duplicate)["status"] == "unresolved"
    foreign = capture(6, 34, []).model_copy(update={"epoch": "another"})
    rejected = ground_finite_trace(extended.model_copy(update={"state_reads": [foreign]}))
    assert rejected["next_observation"] == {"kind": "capture_scope_or_order", "state_read": 0}

    forged = capture(4, 99, []).model_copy(update={"capture_sha256": end.capture_sha256})
    repeated = ground_finite_trace(spec.model_copy(update={"trials": [
        *spec.trials, MeasuredTrial(before=capture(3, 34, []), after=forged, action="advance"),
    ]}))
    assert repeated["status"] == "unresolved"
    assert repeated["next_observation"]["kind"] == "repeated_capture"
    assert repeated["observed_state_signatures"] == proof["observed_state_signatures"]


@pytest.mark.asyncio
async def test_a_measured_goal_can_be_proved_without_naming_the_discovered_states():
    def sample(sequence, value):
        return _measurement(sequence, [value, value]).model_copy(update={"controls": ["advance"] if value == 12 else []})

    start = sample(0, 12)
    trace = GroundedFiniteTrace.model_validate({
        "starting_read": start,
        "trials": [
            MeasuredTrial(before=start, after=sample(1, 34), action="advance"),
            MeasuredTrial(before=sample(2, 12), after=sample(3, 34), action="advance"),
        ],
        "outcome": {"question": "force", "targets": []},
        "outcome_region": {"indicator": [30, 40]},
    })
    result = ground_finite_trace(trace)
    assert result["status"] == result["outcome"]["status"] == "proved"
    target, = result["outcome_region_targets"]
    assert result["observed_state_signatures"][target] == {"indicator": [34, 34]}

    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": trace.model_dump(mode="json", exclude_none=True)})
    reply = await work_out_native_problem(request, within_s=8)
    assert reply is not None and reply.complete
    assert reply.receipt["worker_evidence"]["outcome_region_targets"] == [target]

    missed = ground_finite_trace(trace.model_copy(update={"outcome_region": {"indicator": [40, 50]}}))
    assert missed["status"] == "proved" and missed["outcome"]["status"] == "refuted"
    assert missed["outcome_region_targets"] == []

    unknown = ground_finite_trace(trace.model_copy(update={"outcome_region": {"flow": [30, 40]}}))
    assert unknown["status"] == "unresolved"
    assert unknown["next_observation"]["sample_axes"] == ["flow"]
    assert "outcome" not in unknown


def test_a_goal_crossing_an_anchored_interval_requires_a_finer_state_observation():
    readings = [_measurement(sequence, bounds) for sequence, bounds in enumerate(
        [[0, 7], [240, 245], [0, 15], [232, 245]]
    )]
    trace = GroundedFiniteTrace.model_validate({
        "anchors": _anchors(),
        "starting_read": readings[0],
        "trials": [MeasuredTrial(before=readings[i], after=readings[i + 1], action="step") for i in (0, 2)],
        "outcome": {"question": "force", "targets": []},
        "outcome_region": {"indicator": [240, 255]},
    })
    result = ground_finite_trace(trace)
    assert result["model"]["status"] == "proved"
    assert result["status"] == "unresolved"
    assert result["next_observation"] == {
        "kind": "ground_outcome_region", "states": {"finished": ["indicator"]}, "sample_axes": ["indicator"],
    }


@pytest.mark.asyncio
async def test_grounded_trace_replays_the_same_native_outcome_proof_and_keeps_ambiguity_open():
    observations = [(0, 7), (3, 9), (240, 245), (0, 15), (232, 245)]
    readings = [_measurement(index, list(bounds)) for index, bounds in enumerate(observations)]
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step") for index in (1, 3)]
    spec = GroundedFiniteTrace(anchors=_anchors(), starting_read=readings[0], trials=trials)
    proof = ground_finite_trace(spec)
    assert proof["status"] == "proved"
    certificate = proof["model"]["abstraction"]
    assert certificate["outcomes"][certificate["start_class"]][0] == 1
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": spec.model_dump(mode="json")})
    result = await work_out_native_problem(request, within_s=8)
    assert result is not None and result.complete and result.receipt["worker_evidence"] == json.loads(json.dumps(proof))
    retimed = spec.model_copy(update={"starting_read": _measurement(5, [0, 7])})
    assert ground_finite_trace(retimed)["next_observation"]["kind"] == "capture_scope_or_order"

    for alternative, expected in (
        (_measurement(4, [3, 245]), "ground_trial"),
        (_measurement(4, [3, 12]), "reconcile_transition"),
        (readings[2], "capture_scope_or_order"),
        (readings[2].model_copy(update={"sequence": 4}), "repeated_capture"),
    ):
        modified = spec.model_copy(update={"trials": [trials[0], trials[1].model_copy(update={"after": alternative})]})
        stopped = ground_finite_trace(modified)
        assert stopped["status"] == "unresolved"
        assert stopped["next_observation"]["kind"] == expected
        assert stopped["model"]["status"] == "unresolved"
        if expected == "ground_trial":
            assert stopped["next_observation"]["after_sample_axes"] == ["indicator"]


@pytest.mark.asyncio
async def test_grounding_reuses_a_shared_boundary_across_different_transitions():
    anchors = _anchors()
    anchors["aligned"] = StateAnchor(
        measurements={"indicator": [40, 80]},
        reading=StateObservation(observation="aligned", legal_actions=["finish"]),
    )
    captured = [_measurement(index, bounds) for index, bounds in enumerate(
        [[4, 5], [45, 47], [230, 233], [3, 6], [51, 52], [238, 241]],
    )]
    trials = [
        MeasuredTrial(before=captured[index], after=captured[index + 1], action=action)
        for index, action in ((0, "step"), (1, "finish"), (3, "step"), (4, "finish"))
    ]
    spec = GroundedFiniteTrace(anchors=anchors, starting_read=captured[0], trials=trials)
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "grounded finite trace", "inputs": spec.model_dump(mode="json"),
    }), within_s=8)
    assert result is not None and result.complete
    proof = result.receipt["worker_evidence"]
    assert proof["model"]["world"]["states"]["ready"]["transitions"] == {"step": "aligned"}
    assert proof["model"]["world"]["states"]["aligned"]["transitions"] == {"finish": "finished"}

    # A different value at the exact same capture identity invalidates the sequence.
    trials[1] = trials[1].model_copy(update={
        "before": captured[1].model_copy(update={"measurements": {"indicator": [54, 56]}}),
    })
    conflicting = ground_finite_trace(spec.model_copy(update={"trials": trials}))
    assert conflicting["status"] == "unresolved"
    assert conflicting["next_observation"] == {"kind": "reconcile_capture", "trial": 1}
    assert conflicting["model"]["contradictory_read"] == "contradictory_grounding"


@pytest.mark.asyncio
async def test_repeating_the_same_result_cannot_supply_a_complete_outcome_inventory():
    captures = [_measurement(index, bounds) for index, bounds in enumerate(
        [[2, 6], [230, 232], [4, 5], [240, 246]],
    )]
    spec = GroundedFiniteTrace(
        anchors=_anchors(), starting_read=captures[0], require_outcome_inventories=True,
        trials=[MeasuredTrial(before=captures[index], after=captures[index + 1], action="step") for index in (0, 2)],
    )

    async def check(document):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "grounded finite trace", "inputs": document,
        }), within_s=8)

    document = spec.model_dump(mode="json")
    unresolved = await check(document)
    assert unresolved is not None and not unresolved.complete
    evidence = unresolved.receipt["worker_evidence"]
    assert evidence["next_observation"] == {
        "kind": "observe_outcome_inventory", "state": "ready", "action": "step", "path": [],
    }
    assert evidence["model"]["missing_outcome_inventories"] == [["ready", "step"]]
    assert "abstraction" not in evidence["model"]
    assert "full list of possible outcomes" in unresolved.text

    verified = await check({**document, "outcome_inventories": [
        {"state": "ready", "action": "step", "successors": ["finished"]},
    ]})
    assert verified is not None and verified.complete
    assert verified.receipt["worker_evidence"]["model"]["missing_outcome_inventories"] == []


def test_grounding_requires_disjoint_pairs_when_the_same_edge_repeats():
    anchors = {"ready": _anchors()["ready"]}
    captured = [_measurement(index, [index, index]) for index in range(4)]
    trials = [MeasuredTrial(before=a, after=b, action="step") for a, b in zip(captured, captured[1:], strict=False)]
    spec = GroundedFiniteTrace(anchors=anchors, starting_read=captured[0], trials=trials)
    overlapping = ground_finite_trace(spec.model_copy(update={"trials": trials[:2]}))
    assert overlapping["status"] == "unresolved"
    assert overlapping["next_observation"] == {
        "kind": "repeat_transition", "state": "ready", "action": "step", "successor": "ready", "observations": 1,
    }
    assert ground_finite_trace(spec)["status"] == "proved"


def test_grounded_model_distinguishes_assumed_from_independently_observed_legal_controls():
    readings = [_measurement(index, list(bounds)) for index, bounds in enumerate(
        [(0, 7), (3, 9), (240, 245), (0, 15), (232, 245)]
    )]
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step") for index in (1, 3)]
    spec = GroundedFiniteTrace(anchors=_anchors(), starting_read=readings[0], trials=trials, require_observed_controls=True)
    unknown = ground_finite_trace(spec)
    assert unknown["status"] == "unresolved" and unknown["next_observation"]["kind"] == "observe_actions"

    witnessed = [trial.model_copy(update={"before": trial.before.model_copy(update={"controls": ["step"]})})
                 for trial in trials]
    assert ground_finite_trace(spec.model_copy(update={"trials": witnessed}))["status"] == "proved"

    conflicts = spec.model_copy(update={"trials": witnessed, "starting_read": readings[0].model_copy(update={"controls": ["other"]})})
    ambiguous = ground_finite_trace(conflicts)
    assert ambiguous["status"] == "unresolved" and ambiguous["next_observation"]["kind"] == "reconcile_controls"


def test_grounded_variability_needs_an_inventory_and_repeated_captures_of_each_outcome():
    anchors = _anchors()
    anchors["stopped"] = StateAnchor(
        measurements={"indicator": [40, 80]}, reading=StateObservation(observation="stopped", terminal=-1),
    )
    readings = [_measurement(index, bounds) for index, bounds in enumerate(
        [[0, 7], [3, 9], [240, 245], [0, 15], [232, 245], [0, 15], [44, 51], [0, 15], [53, 59]],
    )]
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step")
              for index in (1, 3, 5, 7)]
    support = OutcomeInventoryObservation(state="ready", action="step", successors=["finished", "stopped"])
    spec = GroundedFiniteTrace(anchors=anchors, starting_read=readings[0], trials=trials, outcome_inventories=[support])
    valid = ground_finite_trace(spec)
    assert valid["status"] == "proved"
    certificate = valid["model"]["abstraction"]
    assert certificate["outcomes"][certificate["start_class"]][0] == -1

    fewer = ground_finite_trace(spec.model_copy(update={"trials": trials[:-1]}))
    assert fewer["status"] == "unresolved" and "abstraction" not in fewer["model"]
    assert fewer["next_observation"]["kind"] == "repeat_transition"
    assert fewer["next_observation"]["successor"] == "stopped"

    with_contradiction = ground_finite_trace(spec.model_copy(update={
        "trials": trials[:-1], "outcome_inventories": [support.model_copy(update={"successors": ["finished"]})],
    }))
    assert with_contradiction["next_observation"]["kind"] == "reconcile_outcomes"
    assert with_contradiction["model"]["contradictory_read"] == "contradictory_grounding"


@pytest.mark.parametrize(("controls", "expected"), [(None, "proved"), (["step"], "proved"),
                                                    ([], "unresolved"), (["alternate"], "unresolved")])
def test_a_single_contrary_inventory_cannot_disappear_under_a_repetition_requirement(controls, expected):
    readings = [_measurement(index, bounds) for index, bounds in enumerate(
        [[0, 7], [3, 9], [240, 245], [0, 15], [232, 245]],
    )]
    readings[0] = readings[0].model_copy(update={"controls": controls})
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step") for index in (1, 3)]
    proof = ground_finite_trace(GroundedFiniteTrace(anchors=_anchors(), starting_read=readings[0], trials=trials))
    assert proof["status"] == expected and proof["model"]["status"] == expected
    if expected == "unresolved":
        assert proof["next_observation"]["kind"] == "reconcile_controls"
        assert "abstraction" not in proof["model"]
        assert proof["next_observation"]["inventories"] == [controls, ["step"]]


def test_repeated_sensor_inventory_disagreement_does_not_admit_a_declared_policy():
    readings = [_measurement(index, bounds) for index, bounds in enumerate(
        [[0, 7], [3, 9], [240, 245], [0, 15], [232, 245]],
    )]
    readings[0] = readings[0].model_copy(update={"controls": ["alternate"]})
    for index in (1, 3):
        readings[index] = readings[index].model_copy(update={"controls": ["step"]})
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step") for index in (1, 3)]
    proof = ground_finite_trace(GroundedFiniteTrace(anchors=_anchors(), starting_read=readings[0], trials=trials))
    assert proof["status"] == "unresolved" and proof["next_observation"]["kind"] == "reconcile_controls"
    assert proof["model"]["status"] == "unresolved" and "abstraction" not in proof["model"]


@pytest.mark.asyncio
async def test_a_control_read_inconsistent_with_successful_trials_blocks_native_acquisition():
    readings = [_measurement(index, bounds) for index, bounds in enumerate(
        [[0, 7], [3, 9], [240, 245], [0, 15], [232, 245]],
    )]
    readings[0] = readings[0].model_copy(update={"controls": ["alternate"]})
    trials = [MeasuredTrial(before=readings[index], after=readings[index + 1], action="step") for index in (1, 3)]
    spec = GroundedFiniteTrace(anchors=_anchors(), starting_read=readings[0], trials=trials, require_observed_controls=True)
    proof = ground_finite_trace(spec)
    assert proof["next_observation"]["kind"] == "reconcile_controls"
    assert proof["next_observation"]["tried_actions"] == ["step"]
    assert proof["next_observation"]["observed_inventories"] == [{"actions": ["alternate"], "sequences": [0]}]
    assert proof["model"]["contradictory_read"] == "contradictory_grounding"
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "grounded finite trace", "inputs": spec.model_dump(mode="json"),
    }), within_s=8)
    assert result is not None and not result.complete
    assert result.receipt["worker_evidence"] == json.loads(json.dumps(proof))
    assert "reconcile controls" in result.text


def test_grounding_selects_the_exact_read_with_the_smallest_worst_case_ambiguity():
    anchors = {
        name: StateAnchor(measurements=coordinates, reading=StateObservation(observation=name, terminal=1))
        for name, coordinates in (
            ("a", {"signal": [0, 4], "phase": [0, 4], "volume": [1, 2]}),
            ("b", {"signal": [2, 8], "phase": [5, 8], "volume": [3, 4]}),
            ("c", {"signal": [6, 12], "phase": [9, 12]}),
        )
    }
    starting_read = _measurement(0, [0, 12]).model_copy(update={"measurements": {"signal": [0, 12]}})
    spec = GroundedFiniteTrace(anchors=anchors, starting_read=starting_read, trials=[])
    unresolved = ground_finite_trace(spec)
    assert unresolved["status"] == "unresolved"
    assert unresolved["next_observation"]["sample_axes"] == ["phase", "signal", "volume"]
    assert unresolved["next_observation"]["next_measurement"] == {
        "axis": "phase", "max_compatible_anchors": 1, "requires_exact_reading": True,
    }
    partial = starting_read.model_copy(update={"measurements": {"signal": [10, 10]}})
    only_c = ground_finite_trace(spec.model_copy(update={"starting_read": partial}))
    assert only_c["next_observation"]["candidates"] == ["c"]
    assert only_c["next_observation"]["sample_axes"] == ["phase"]
    assert "next_measurement" not in only_c["next_observation"]


@pytest.mark.asyncio
async def test_overlapping_anchors_can_still_yield_a_useful_observation():
    anchors = {
        "lower": {"signal": [0, 10], "static": [0, 15]},
        "upper": {"signal": [5, 15], "static": [0, 15]},
    }
    spec = GroundedFiniteTrace(
        anchors={name: StateAnchor(measurements=coords, reading=StateObservation(observation=name, terminal=1))
                 for name, coords in anchors.items()},
        starting_read=_measurement(0, [0, 15]).model_copy(update={"measurements": {"static": [1, 1]}}),
        trials=[],
    )
    gap = ground_finite_trace(spec)["next_observation"]
    assert gap["sample_axes"] == ["signal"]
    assert gap["next_measurement"] == {
        "axis": "signal", "max_compatible_anchors": 2, "min_compatible_anchors": 1,
        "requires_exact_reading": True,
    }
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": spec.model_dump(mode="json")})
    result = await work_out_native_problem(request, within_s=8)
    assert result is not None and not result.complete and "leave all 2" in result.text

    for point, status in ((3, "proved"), (7, "unresolved"), (13, "proved")):
        reading = spec.starting_read.model_copy(update={"measurements": {"static": [1, 1], "signal": [point, point]}})
        checked = ground_finite_trace(spec.model_copy(update={"starting_read": reading}))
        assert checked["status"] == status


def test_joint_reading_can_distinguish_states_that_either_axis_alone_leaves_ambiguous():
    from core.cognition.grounded_finite_trace import distinguish_anchors, match_measured_anchors

    anchors = {
        f"state-{x}-{y}": {"x": [x, x], "y": [y, y]}
        for x in (-5, 5) for y in (-7, 7)
    }
    ranges = {"x": [-5, 5], "y": [-7, 7]}
    chosen, candidates = match_measured_anchors(anchors, ranges)
    assert chosen is None and len(candidates) == 4
    axes, recommendation = distinguish_anchors(anchors, ranges, candidates)
    assert axes == ["x", "y"]
    assert recommendation["max_compatible_anchors"] == 2
    assert recommendation["joint_measurement"] == {
        "axes": ["x", "y"], "max_compatible_anchors": 1, "min_compatible_anchors": 1,
        "requires_same_capture": True,
    }
    assert match_measured_anchors(anchors, {"x": [-5, -5]}) == (None, ["state--5--7", "state--5-7"])
    assert match_measured_anchors(anchors, {"x": [-5, -5], "y": [-7, -7]}) == ("state--5--7", ["state--5--7"])

    # A state without an axis does not disappear merely because it could not
    # be measured there. This state could match along with every corner.
    anchors["unrestricted"] = {"constant": [3, 3]}
    _, candidates = match_measured_anchors(anchors, ranges)
    _, recommendation = distinguish_anchors(anchors, ranges, candidates)
    assert recommendation["joint_measurement"]["max_compatible_anchors"] == 2


@pytest.mark.asyncio
async def test_grounding_delivers_a_three_axis_read_that_no_pair_can_replace(monkeypatch):
    from itertools import product

    from core.cognition import grounded_finite_trace as grounding

    axes = ("phase", "signal", "volume")
    anchors = {
        "-".join(map(str, point)): StateAnchor(
            measurements={axis: [value, value] for axis, value in zip(axes, point, strict=True)},
            reading=StateObservation(observation=str(point), terminal=1),
        )
        for point in product((0, 1), repeat=len(axes))
    }
    spec = GroundedFiniteTrace(
        anchors=anchors,
        starting_read=_measurement(0, [0, 1]).model_copy(update={"measurements": {"signal": [0, 1]}}),
        trials=[],
    )
    finding = ground_finite_trace(spec)["next_observation"]["next_measurement"]
    assert finding["joint_measurement"]["axes"] == list(axes)
    assert finding["joint_measurement"]["max_compatible_anchors"] == 1
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(request, within_s=8)
    assert answer is not None and not answer.complete
    assert 'Exact readings of "phase", "signal" and "volume" in one capture' in answer.text
    assert "at most 1 candidate state" in answer.text

    monkeypatch.setattr(grounding, "_JOINT_INTERSECTION_LIMIT", 12)
    limited = ground_finite_trace(spec)["next_observation"]["next_measurement"]
    assert limited["joint_search_limited"]
    assert limited["joint_measurement"]["max_compatible_anchors"] == 2


@pytest.mark.asyncio
async def test_adaptive_same_capture_read_can_save_an_exact_measurement():
    from core.cognition.grounded_finite_trace import distinguish_anchors, match_measured_anchors

    axes = ("selector", "left", "right")
    rows = {name: {axis: [value, value] for axis, value in zip(axes, point, strict=True)}
            for name, point in {"a": (0, 0, 0), "b": (0, 1, 0), "c": (1, 0, 0), "d": (1, 0, 1)}.items()}
    anchors = {name: StateAnchor(measurements=row, reading=StateObservation(observation=name, terminal=1))
               for name, row in rows.items()}
    initial = _measurement(0, [0, 1]).model_copy(update={"measurements": {"selector": [0, 1]}})
    spec = GroundedFiniteTrace(anchors=anchors, starting_read=initial, trials=[])
    proof = ground_finite_trace(spec)
    assert proof["status"] == "unresolved"
    recommendation = proof["next_observation"]["next_measurement"]
    assert recommendation["joint_measurement"]["axes"] == ["left", "right", "selector"]
    assert recommendation["adaptive_measurement"] == {
        "first_axis": "selector", "worst_case_reads_to_isolate": 2, "requires_same_capture": True,
    }
    for selector, next_axis in ((0, "left"), (1, "right")):
        measured = {"selector": [selector, selector]}
        _, possible = match_measured_anchors(rows, measured)
        _, next_measurement = distinguish_anchors(rows, measured, possible)
        assert next_measurement["axis"] == next_axis
        assert next_measurement["max_compatible_anchors"] == 1
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "grounded finite trace",
                          "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(request, within_s=8)
    assert answer is not None and not answer.complete
    assert 'Starting with "selector"' in answer.text
    assert "from one capture would leave at most one compatible state" in answer.text


def test_scoped_pixel_trials_feed_the_transition_model_from_measured_pixels(monkeypatch):
    def frame(sequence, at, level):
        pixels = bytes([level]) * (24 * 24 * 3)
        return FrozenPixelFrame("owned", 1, sequence, at, at, at, "screenshot-bracket", 24, 24,
                                pixels, hashlib.sha256(pixels).hexdigest())

    start = frame(1, 4.0, 5)
    trials = [
        PixelPress(ScheduledPixelPress(index, "step", "discovery"), at + .1, at + .11, at + .5, at + .51, at - .01,
                   frame(index * 2 + 2, at, 5), frame(index * 2 + 3, at + .25, 242))
        for index, at in enumerate((5.0, 6.0))
    ]
    decoded = []
    original_rgb = FrozenPixelFrame.rgb

    def track_read(frame):
        decoded.append(frame.sequence)
        return original_rgb(frame)

    monkeypatch.setattr(FrozenPixelFrame, "rgb", track_read)
    regions = {"indicator": (2, 2, 18, 18, 0)}
    result = ground_pixel_transitions(start, trials, regions=regions, anchors=_anchors())
    assert result["model"]["status"] == "proved"
    assert decoded == [trials[0].before.sequence, trials[0].after.sequence]
    redelivered = ground_pixel_transitions(start, [
        trials[0], replace(trials[1], up_ack=trials[1].up_ack + .01),
    ], regions=regions, anchors=_anchors())
    assert redelivered["model"] == result["model"]
    assert redelivered["pixel_delivery"]["deliveries_sha256"] != result["pixel_delivery"]["deliveries_sha256"]
    assert redelivered["receipt_sha256"] != result["receipt_sha256"]
    discovered = ground_pixel_transitions(start, trials, regions=regions)
    assert discovered["status"] == "unresolved"
    assert discovered["model"]["observed_state_actions"] == 1
    assert discovered["next_observation"]["kind"] == "observe_actions"
    assert {tuple(reading["indicator"]) for reading in discovered["observed_state_signatures"].values()} == {
        (5, 5), (242, 242),
    }
    decoded.clear()
    exact_frames = ground_pixel_transitions(start, trials)
    assert decoded == []
    assert len(exact_frames["observed_state_signatures"]) == 2
    assert exact_frames["model"]["observed_state_actions"] == 1
    assert exact_frames["next_observation"]["kind"] == "observe_actions"
    assert exact_frames["capture_scope"]["epoch"] != discovered["capture_scope"]["epoch"]
    modified = bytearray(trials[-1].after.pixels)
    modified[-1] = 241  # outside the selected indicator region
    changed = replace(trials[-1].after, pixels=bytes(modified), digest=hashlib.sha256(modified).hexdigest())
    changed_runs = [trials[0], replace(trials[1], after=changed)]
    assert ground_pixel_transitions(start, changed_runs)["next_observation"]["kind"] == "reconcile_transition"
    assert ground_pixel_transitions(start, changed_runs, regions=regions)["model"]["observed_state_actions"] == 1
    with pytest.raises(ValueError, match="anchors require a measurement layout"):
        ground_pixel_transitions(start, trials, anchors=_anchors())
    forged = replace(trials[0].after, pixels=trials[0].before.pixels)
    with pytest.raises(ValueError, match="capture_values"):
        ground_pixel_transitions(start, [replace(trials[0], after=forged)], regions=regions, anchors=_anchors())
    with pytest.raises(ValueError, match="changed_capture"):
        ground_pixel_transitions(start, [replace(trials[0], after=replace(trials[0].after, epoch=2))],
                                 regions=regions, anchors=_anchors())
    replayed_press = replace(trials[0], before=replace(trials[0].before, sequence=6),
                             after=replace(trials[0].after, sequence=7))
    for press in (replayed_press, replace(replayed_press, schedule=trials[1].schedule)):
        with pytest.raises(ValueError, match="independent acknowledged inputs"):
            ground_pixel_transitions(start, [trials[0], press], regions=regions, anchors=_anchors())
    for opening, runs in (
        (frame(1, 5.15, 5), trials),
        (start, [trials[0], replace(trials[1], neutral_began=trials[0].up_ack - .01)]),
        (start, [trials[0], replace(trials[1], before=replace(trials[1].before, sequence=3))]),
    ):
        with pytest.raises(ValueError, match="independent acknowledged inputs"):
            ground_pixel_transitions(opening, runs, regions=regions, anchors=_anchors())


def test_window_measurements_leave_aliased_or_ocr_only_controls_unmeasured():
    from core.agency.measure_window_transitions import WindowMeasurement, discover_window_controls, measure_window
    from core.perception.element_inventory import ElementInventory, ScreenElement

    def element(identity, before, value, source="accessibility"):
        return ScreenElement(identity, "slider", "Volume", 0, 0, 30, 30, source, kind="slide",
                             value=value, before=(before,), in_view=True)

    readings = ElementInventory(elements=(
        element("a", "Input", "23.0"), element("b", "Output", "60.5"), element("c", "System", "90", "ocr"),
        element("d", "Trim", "-0.015"),
    ), app="Synthetic mixer", window="Controls")
    features = {
        "input": WindowMeasurement("slider", "Volume", under=("Input",)),
        "fractional_output": WindowMeasurement("slider", "Volume", under=("Output",)),
        "visible": WindowMeasurement("slider", "Volume", "visible", under=("Output",)),
        "ambiguous": WindowMeasurement("slider", "Volume"),
        "ocr": WindowMeasurement("slider", "Volume", under=("System",)),
    }
    measured = measure_window(readings, features, window_scope="scoped-owner", sequence=2)
    assert measured is not None and measured.measurements == {"input": [23, 23], "visible": [1, 1]}
    assert measured.controls is None
    discovery = discover_window_controls(readings, window_scope="scoped-owner")
    assert discovery is not None and len(measured.action_hints) == 3
    assert set(measured.action_hints) == {control.action_hint for control in discovery.controls}
    assert measured.layout_axes == sorted(features)
    partial = ground_finite_trace(GroundedFiniteTrace(starting_read=measured, trials=[]))
    assert partial["status"] == "unresolved" and partial["model"] is None
    assert partial["observed_state_signatures"] == {}
    assert partial["next_observation"]["sample_axes"] == ["ambiguous", "fractional_output", "ocr"]
    complete = measure_window(readings, {"input": features["input"]}, window_scope="scoped-owner", sequence=3)
    assert complete is not None
    trace = ground_finite_trace(GroundedFiniteTrace(starting_read=complete, trials=[]))
    assert trace["status"] == "unresolved" and trace["model"]["observed_state_actions"] == 0
    assert trace["next_observation"]["kind"] == "probe_action"
    assert trace["next_observation"]["action"] in measured.action_hints
    inconsistent = CapturedMeasurement.model_validate({
        **complete.model_dump(), "sequence": 4, "capture_sha256": "0" * 64, "layout_axes": ["input", "extra"],
    })
    with pytest.raises(ValueError, match="agree on their measurement layout"):
        ground_finite_trace(GroundedFiniteTrace(starting_read=complete, trials=[], state_reads=[inconsistent]))
    anchors = {
        "audible": StateAnchor(measurements={"input": [23, 23]},
                               reading=StateObservation(observation="audible", terminal=1)),
    }
    anchored = GroundedFiniteTrace(anchors=anchors, starting_read=complete, trials=[])
    assert ground_finite_trace(anchored)["status"] == "proved"
    with pytest.raises(ValueError, match="agree on their measurement layout"):
        ground_finite_trace(anchored.model_copy(update={"state_reads": [inconsistent]}))
    anchors["audible"] = StateAnchor(measurements={"elsewhere": [23, 23]}, reading=anchors["audible"].reading)
    with pytest.raises(ValueError, match="anchors need axes in the declared measurement layout"):
        ground_finite_trace(anchored.model_copy(update={"anchors": anchors}))
    assert measure_window(replace(readings, captured_at=0), features, window_scope="scoped-owner", sequence=3) is None
    assert measure_window(replace(readings, captured_at=time.time() + 60), features,
                          window_scope="scoped-owner", sequence=3) is None

    scaled = {
        "output_tenths": WindowMeasurement("slider", "Volume", under=("Output",), scale=10),
        "trim_hundredths": WindowMeasurement("slider", "Volume", under=("Trim",), scale=100),
    }
    measurement = measure_window(readings, scaled, window_scope="scoped-owner", sequence=4)
    assert measurement is not None
    assert measurement.measurements == {"output_tenths": [605, 605], "trim_hundredths": [-2, -1]}
    assert measurement.action_hints == measured.action_hints
    assert measurement.epoch != measure_window(
        readings, {**scaled, "trim_hundredths": replace(scaled["trim_hundredths"], scale=1000)},
        window_scope="scoped-owner", sequence=5,
    ).epoch


@pytest.mark.parametrize("case", [
    "grounded", "ambiguous", "private", "changed", "elsewhere", "reused", "unbound", "different_expected",
])
def test_window_grounding_uses_one_permitted_foreground_tree(monkeypatch, case):
    from core.agency.measure_window_transitions import WindowGroundingRequest, read_window_grounding
    from core.capabilities import window_server
    from core.perception import element_inventory
    from core.perception.element_inventory import ElementInventory, ScreenElement
    from core.runtime import process_identity
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.security import screen_capture_policy

    window = window_server.Window(10, "Instrument", 42, "Control panel", 0, 0, 600, 400, 0, True)
    scans = []

    def windows(*, on_screen_only):
        assert on_screen_only
        return [replace(window, number=11)] if case == "changed" and scans else [window]

    def read(one, *, within_s, exact_window):
        assert one == window and within_s < 1 and exact_window
        scans.append(one.number)
        knob = ScreenElement("slider", "slider", "Gain", 10, 10, 50, 20, "accessibility", kind="slide", value="4.0")
        return ElementInventory((knob,), app=window.owner, window=window.title)

    monkeypatch.setattr(window_server, "windows", windows)
    monkeypatch.setattr(process_identity, "_create_time", lambda _pid: (
        None if case == "unbound" else 222.0 if case == "reused" and scans else 111.0
    ))
    monkeypatch.setattr(element_inventory, "inventory_from_window", read)
    monkeypatch.setattr(screen_capture_policy, "evaluate_window_capture_admission", lambda *_:
                        screen_capture_policy.ScreenCaptureAdmission(case != "private",
                            screen_capture_policy.ScreenCaptureDenial.PRIVATE_VISIBLE if case == "private"
                            else screen_capture_policy.ScreenCaptureDenial.NONE, context_known=True))
    expected = canonical_request_hash({
        "scope": canonical_request_hash((42, 10, 222.0)), "app": window.owner, "window": window.title,
    })
    request = WindowGroundingRequest.model_validate_json(json.dumps({
        "schema": "aura.window_grounding.v1", "application": "Elsewhere" if case == "elsewhere" else "Instrument",
        "features": {"gain": {"role": "slider", "name": "Gain"}, "enabled": {"role": "checkbox", "name": "Power"}},
        "anchors": {"active": {"gain": [4, 4], **({"enabled": [1, 1]} if case == "ambiguous" else {})},
                    "idle": {"gain": [4, 4], "enabled": [0, 0]} if case == "ambiguous" else {"gain": [0, 3]}},
        **({"expected_surface": expected} if case == "different_expected" else {}),
    }))
    result = read_window_grounding(request)
    assert result.status == {"grounded": "grounded", "ambiguous": "anchor_unresolved", "private": "capture_refused",
                             "changed": "window_changed", "elsewhere": "window_not_in_front",
                             "reused": "window_changed", "unbound": "window_identity_unavailable",
                             "different_expected": "window_changed"}[case]
    assert scans == ([] if case in {"private", "elsewhere", "unbound", "different_expected"} else [window.number])
    assert result.anchor == ("active" if case == "grounded" else None)
    if case == "ambiguous":
        assert result.measurement is not None and result.measurement.measurements == {"gain": [4, 4]}
        assert result.candidates == ("active", "idle") and result.next_axis == "enabled"
    if case in {"private", "changed", "elsewhere", "reused", "unbound", "different_expected"}:
        assert result.measurement is None


def test_a_grounded_adversary_claim_checks_all_observed_choices():
    from core.cognition.finite_outcome_laws import FiniteOutcomeQuestion

    anchors = _anchors()
    anchors["ready"] = anchors["ready"].model_copy(update={
        "reading": StateObservation(observation="ready", owner="against", legal_actions=["step", "delay"]),
    })
    trials = [
        MeasuredTrial(
            before=_measurement(index * 2 + 1, [3, 7]),
            after=_measurement(index * 2 + 2, [240, 245] if action == "step" else [2, 6]),
            action=action,
        )
        for index, action in enumerate(("step", "step", "delay", "delay"))
    ]
    spec = GroundedFiniteTrace(
        anchors=anchors, starting_read=_measurement(0, [1, 4]), trials=trials,
        outcome=FiniteOutcomeQuestion(question="force", targets=["finished"]),
    )
    checked = ground_finite_trace(spec)
    assert checked["status"] == "proved" and checked["outcome"]["status"] == "refuted"
    assert checked["outcome"]["world_sha256"] == checked["model"]["abstraction"]["world_sha256"]
    missing_response = ground_finite_trace(spec.model_copy(update={"trials": trials[:2]}))
    assert missing_response["status"] == "unresolved" and "outcome" not in missing_response
    assert missing_response["next_observation"]["action"] == "delay"


def test_foreground_grounding_transfers_with_the_controls_across_display_origins(monkeypatch):
    from core.agency import measure_window_transitions as instrument
    from core.perception.element_inventory import (
        ElementInventory,
        ForegroundInventory,
        ScreenElement,
    )

    ruler = ScreenElement("ruler", "slider", "Origin", -99.5, 71.25, 20, 10, "accessibility", in_view=True)
    pointer = ScreenElement("pointer", "slider", "Handle", -102.25, 94.125, 12.5, 10, "accessibility", in_view=True)
    inventory = ElementInventory((ruler, pointer), app="Layout editor", window="Position test")
    request = instrument.WindowGroundingRequest.model_validate_json(json.dumps({
        "schema": "aura.window_grounding.v1", "application": "Layout editor",
        "features": {
            "horizontal": {"role": "slider", "name": "Handle", "property": "x", "scale": 4,
                           "relative_to": {"role": "slider", "name": "Origin"}},
            "vertical": {"role": "slider", "name": "Handle", "property": "y",
                         "relative_to": {"role": "slider", "name": "Origin"}},
            "horizontal_gap": {"role": "slider", "name": "Handle", "property": "x", "scale": 4,
                               "relative_to": {"role": "slider", "name": "Origin", "property": "right"}},
            "vertical_alignment": {"role": "slider", "name": "Handle", "property": "center_y", "scale": 8,
                                   "relative_to": {"role": "slider", "name": "Origin", "property": "bottom"}},
            "width": {"role": "slider", "name": "Handle", "property": "width", "scale": 2},
        },
        "anchors": {
            "aligned": {"horizontal": [-11, -11], "vertical": [22, 23], "width": [25, 25],
                        "horizontal_gap": [-91, -91], "vertical_alignment": [143, 143]},
            "reversed": {"horizontal": [11, 11], "vertical": [22, 23], "width": [25, 25],
                         "horizontal_gap": [-91, -91], "vertical_alignment": [143, 143]},
        },
    }))

    def observe(elements):
        observed = replace(inventory, elements=elements)
        monkeypatch.setattr(instrument, "read_foreground_inventory", lambda *_, **__:
                            ForegroundInventory("observed", inventory=observed, window_identity=(42, 25, 123.0)))
        return instrument.read_window_grounding(request)

    result = observe(inventory.elements)
    assert result.anchor == "aligned"
    assert result.measurement.measurements == {
        "horizontal": [-11, -11], "vertical": [22, 23], "width": [25, 25],
        "horizontal_gap": [-91, -91], "vertical_alignment": [143, 143],
    }
    shifted = observe(tuple(replace(element, x=element.x + 400, y=element.y - 300)
                            for element in inventory.elements))
    assert shifted.anchor == result.anchor and shifted.measurement.measurements == result.measurement.measurements
    assert shifted.measurement.epoch == result.measurement.epoch
    for invalid in ((replace(ruler, in_view=False), pointer), (replace(ruler, x=float("nan")), pointer),
                    (ruler, pointer, replace(ruler, element_id="duplicate")), (pointer,)):
        unresolved = observe(invalid)
        assert unresolved.anchor is None and unresolved.measurement.measurements == {"width": [25, 25]}

    absolute = instrument.measure_window(
        inventory, {"horizontal": replace(request.features["horizontal"], relative_to=None)},
        window_scope="owner", sequence=1,
    )
    assert absolute is not None and absolute.measurements == {"horizontal": [-409, -409]}
    assert absolute.epoch != result.measurement.epoch
    with pytest.raises(ValueError, match="same axis"):
        feature = request.features["horizontal_gap"]
        replace(feature, relative_to=replace(feature.relative_to, property="bottom"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("reference_visible", "factor"), [(True, 1), (True, 3), (False, 1)])
async def test_chat_reports_relative_window_grounding_from_the_owned_capture(monkeypatch, reference_visible, factor):
    from types import SimpleNamespace

    from chat_lane_support import patch_chat_lane

    from core.agency import measure_window_transitions as instrument
    from core.perception.element_inventory import (
        ElementInventory,
        ForegroundInventory,
        ScreenElement,
    )
    from interface.routes import chat

    marker = ScreenElement("position", "slider", "Marker", -45.0 * factor, 28, 10 * factor, 10, "accessibility", in_view=True)
    zero = ScreenElement("zero", "slider", "Origin", -61.0 * factor, 28, 10 * factor, 10, "accessibility", in_view=reference_visible)
    inventory = ElementInventory((marker, zero), app="Track editor", window="Position")
    captures = []

    def read(application, *, within_s):
        captures.append(application)
        return ForegroundInventory("observed", inventory=inventory, window_identity=(11, 50, 123.0))

    monkeypatch.setattr(instrument, "read_foreground_inventory", read)

    async def unexpected_generation(*_args, **_kwargs):
        pytest.fail("A scoped measurement must not depend on generated words.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", unexpected_generation)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", unexpected_generation)
    request = SimpleNamespace(client=SimpleNamespace(host="test"), headers={
        "X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true",
    })
    document = {
        "schema": "aura.window_grounding.v1",
        "application": "Track editor",
        "features": {"offset": {
            "role": "slider", "name": "Marker", "property": "x", "scale": 100, "normalize_by_reference": True,
            "relative_to": {"role": "slider", "name": "Origin", "property": "right"},
        }},
        "anchors": {"aligned": {"offset": [60, 60]}, "elsewhere": {"offset": [17, 19]}},
    }
    body = chat.ChatRequest(message=json.dumps(document), session_id="chat-window-relative")
    reply = await chat.api_chat(body, request, None, None)
    payload = json.loads(reply.body)
    if reference_visible:
        assert payload["status"] == "window_grounded", payload
        assert '"offset" = 3/5 (60 on the state comparison scale)' in payload["response"]
        assert '"aligned"' in payload["response"]
        observed = payload["data"]["window_observation"]
        assert observed["capture"]["measurements"] == {"offset": [60, 60]}
        assert observed["feature_scales"] == {"offset": 100}
    else:
        assert payload["status"] == "window_grounding_open", payload
        assert '"aligned"' not in payload["response"]
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert captures == ["Track editor"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reading,bounds,reference,expected,axes",
    [
        ("4.0", [4, 5], True, "inside", []),
        ("6.0", [4, 5], False, "outside", ["level"]),
        ("5.1", [4, 5], True, "unresolved", ["level"]),
        ("4.0", [4, 5], False, "unresolved", ["reference"]),
    ],
)
async def test_owner_chat_compares_a_fresh_window_to_an_unnamed_region(
    monkeypatch, reading, bounds, reference, expected, axes,
):
    from types import SimpleNamespace

    from chat_lane_support import patch_chat_lane

    from core.agency import measure_window_transitions as instrument
    from core.perception.element_inventory import ElementInventory, ForegroundInventory, ScreenElement
    from interface.routes import chat

    level = ScreenElement("level", "slider", "Level", 0, 0, 15, 20, "accessibility", kind="slide", value=reading)
    reference_control = ScreenElement("ref", "slider", "Reference", 0, 0, 15, 20, "accessibility", kind="slide", value="1")
    inventory = ElementInventory((level, reference_control) if reference else (level,), app="Mix desk", window="Live")
    reads = []

    def read(application, *, within_s):
        reads.append(application)
        return ForegroundInventory("observed", inventory=inventory, window_identity=(11, 50, 123.0))

    async def unexpected_generation(*args, **kwargs):
        pytest.fail("Region comparison reached model generation")

    monkeypatch.setattr(instrument, "read_foreground_inventory", read)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", unexpected_generation)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", unexpected_generation)
    http = SimpleNamespace(client=SimpleNamespace(host="test"), headers={
        "X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true",
    })
    document = {
        "schema": "aura.window_grounding.v1", "application": "Mix desk",
        "features": {
            "level": {"role": "slider", "name": "Level", "scale": 1},
            "reference": {"role": "slider", "name": "Reference"},
        },
        "outcome_region": {"level": bounds, "reference": [1, 1]},
    }
    body = chat.ChatRequest(message=json.dumps(document), session_id=f"window-region-{reading}-{reference}")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)

    resolved = expected != "unresolved"
    assert reply["status"] == ("window_region_observed" if resolved else "window_grounding_open")
    assert reply["live_turn_contract"]["semantic_completion_satisfied"] is resolved
    assert reply["live_turn_contract"]["model_generation_used"] is False
    observation = reply["data"]["window_observation"]
    assert observation["region_status"] == expected
    assert observation["region_axes"] == axes
    assert observation["anchor"] is None
    assert observation["capture"]["measurements"]["level"] == {
        "4.0": [4, 4], "5.1": [5, 6], "6.0": [6, 6],
    }[reading]
    assert reads == ["Mix desk"]


def test_thermal_relaxation_checks_weighted_conservation_and_swaps_the_reservoirs():
    from core.cognition.thermal_equilibration import ThermalEquilibration, check_thermal_equilibration

    inputs = dict(initial_kelvin=[300, 600], heat_capacity_j_per_k=[2, 1], retention=[1, 3], steps=2)
    result = check_thermal_equilibration(ThermalEquilibration(**inputs))
    assert result["equilibrium_kelvin"] == "400"
    assert result["total_model_energy_j"] == 1200
    assert result["states"][-1] == {
        "step": 2, "a_kelvin": "3500/9", "b_kelvin": "3800/9", "gap_kelvin": "100/3",
    }
    opposite = check_thermal_equilibration(ThermalEquilibration(**{
        **inputs, "initial_kelvin": [600, 300], "heat_capacity_j_per_k": [1, 2],
    }))
    assert opposite["equilibrium_kelvin"] == "400"
    assert opposite["states"][-1]["a_kelvin"] == result["states"][-1]["b_kelvin"]
    with pytest.raises(ValueError, match="positive"):
        ThermalEquilibration(initial_kelvin=[0, 300])


@pytest.mark.asyncio
async def test_owner_can_discover_window_controls_without_supplying_selectors(monkeypatch):
    from types import SimpleNamespace

    from chat_lane_support import patch_chat_lane

    from core.agency import measure_window_transitions as instrument
    from core.perception.element_inventory import ElementInventory, ForegroundInventory, ScreenElement
    from interface.routes import chat

    def element(identifier, name, *, under=(), visible=True, enabled=True, source="accessibility", value=""):
        return ScreenElement(identifier, "slider", name, 12, 12, 8, 8, source, kind="slide",
                             in_view=visible, enabled=enabled, before=under, value=value)

    elements = (
        element("a", "Level", under=("Input",), value="12"),
        element("b", "Level", under=("Output",), value="31"),
        element("c", "Duplicated", value="1"),
        element("d", "Duplicated", value="2"),
        element("e", "Hidden", visible=False),
        element("f", "Disabled", enabled=False),
        element("g", "OCR only", source="ocr"),
        element("h", "Account display", value="private value"),
        element("i", "Unknown visibility", visible=None, value="8"),
    )
    inventory = ElementInventory(elements, app="Audio workbench", window="Mixer")
    captures = []

    def read(application, *, within_s, admit_window=None):
        captures.append(application)
        if admit_window is not None and not admit_window((11, 50, 123.0), inventory.app, inventory.window):
            return ForegroundInventory("window_changed")
        return ForegroundInventory("observed", inventory=inventory, window_identity=(11, 50, 123.0))

    monkeypatch.setattr(instrument, "read_foreground_inventory", read)
    request = {"schema": "aura.window_grounding.v1", "application": "Audio workbench"}
    found = instrument.read_window_grounding(instrument.WindowGroundingRequest.model_validate(request)).discovery
    assert found is not None and found.unresolved_controls == 3
    first, second, unlabeled_value = found.controls
    assert first.selector.under == ("Input",) and second.selector.under == ("Output",)
    assert "value" in first.properties and "value" not in unlabeled_value.properties
    measurement = instrument.measure_window(inventory, {"input": instrument.WindowMeasurement(
        name=first.selector.name, role=first.selector.role, under=first.selector.under,
    )}, window_scope="mixer", sequence=1)
    assert measurement is not None and measurement.measurements == {"input": [12, 12]}

    async def forbid_model(*_args, **_kwargs):
        pytest.fail("Window discovery tried to use generated language or a generated action.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbid_model)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbid_model)
    http = SimpleNamespace(client=SimpleNamespace(host="test"), headers={
        "X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true",
    })
    utterances = (json.dumps(request), "Show me the visible controls in Audio workbench.")
    for index, asked in enumerate(utterances):
        body = chat.ChatRequest(message=asked, session_id=f"chat-window-discovery-{index}")
        result = json.loads((await chat.api_chat(body, http, None, None)).body)
        assert result["status"] == "window_controls_observed"
        assert result["live_turn_contract"]["model_generation_used"] is False
        assert result["live_turn_contract"]["semantic_completion_satisfied"] is False
        assert "Level (slider) under Input" in result["response"]
        assert "Level (slider) under Output" in result["response"]
        assert "visibility or a unique selector for 3 controls" in result["response"]
        visibility_observation = result["data"]["window_observation"]
        hints = visibility_observation["discovery"]["action_hints"]
        assert set(hints) == set(measurement.action_hints)
        assert hints[first.action_hint] == {"role": "slider", "name": "Level", "under": ["Input"], "kind": "slide"}
        assert all(feature["property"] == "visible" for feature in visibility_observation["repeat_request"]["features"].values())
        assert list(visibility_observation["capture"]["measurements"].values()) == [[1, 1]] * 3
        assert visibility_observation["capture"].get("controls") is None
        assert all(word not in result["response"] for word in (
            "private value", "Duplicated", "Hidden", "Disabled", "OCR only", "Unknown visibility",
        ))

    requested_features = {"input": {"role": first.selector.role, "name": first.selector.name, "under": first.selector.under}}
    for index, features in enumerate((requested_features, {
        **requested_features, "output": {"role": "slider", "name": "Level"},
        "reference": {"role": "slider", "name": "Absent reference"},
    })):
        asked = json.dumps({**request, "features": features})
        body = chat.ChatRequest(message=asked, session_id=f"chat-window-measurement-{index}")
        result = json.loads((await chat.api_chat(body, http, None, None)).body)
        assert result["status"] == ("window_grounding_open" if index else "window_measurement_observed")
        assert result["live_turn_contract"]["model_generation_used"] is False
        assert '"input" = 12' in result["response"]
        assert result["data"]["window_observation"]["capture"]["action_hints"] == measurement.action_hints
        assert ('could not uniquely measure "output"' in result["response"]) is bool(index)
        assert ('"reference"' in result["response"]) is bool(index)
        assert result["data"]["window_observation"].get("missing_axes", []) == (
            ["output", "reference"] if index else []
        )
        assert result["live_turn_contract"]["semantic_completion_satisfied"] is (not index)

    for anchors in (None, {"active": {"input": [12, 12]}}):
        features = {"reference": {"role": "slider", "name": "Absent reference"}}
        if anchors:
            features.update(requested_features)
        body = chat.ChatRequest(message=json.dumps({**request, "features": features, "anchors": anchors}),
                                session_id=f"chat-window-missing-{bool(anchors)}")
        result = json.loads((await chat.api_chat(body, http, None, None)).body)
        observation = result["data"]["window_observation"]
        assert observation["anchor"] == ("active" if anchors else None)
        assert bool(observation["capture"]) is bool(anchors)
        assert observation["missing_axes"] == ["reference"]
        assert 'could not uniquely measure "reference"' in result["response"]
        assert result["live_turn_contract"]["semantic_completion_satisfied"] is False

    for index, asked in enumerate((
        json.dumps({**request, "discover_values": True}),
        "Measure the visible numeric controls in Audio workbench.",
    )):
        body = chat.ChatRequest(message=asked, session_id=f"chat-window-automeasurement-{index}")
        result = json.loads((await chat.api_chat(body, http, None, None)).body)
        assert result["status"] == "window_measurement_observed"
        assert result["live_turn_contract"]["model_generation_used"] is False
        assert result["live_turn_contract"]["semantic_completion_satisfied"] is False
        assert '"Input / Level (slider)" = 12' in result["response"]
        assert '"Output / Level (slider)" = 31' in result["response"]
        assert "could not be identified uniquely" in result["response"]
        assert "Account display" not in result["response"]
    assert captures == ["Audio workbench"] * 9

    automatic = instrument.WindowGroundingRequest.model_validate({**request, "discover_values": True})
    before = instrument.read_window_grounding(automatic).measurement
    inventory = ElementInventory(tuple(reversed(elements)), app="Audio workbench", window="Mixer")
    after = instrument.read_window_grounding(automatic).measurement
    assert before is not None and after is not None
    assert before.measurements == after.measurements
    assert (before.surface, before.epoch) == (after.surface, after.epoch)
    assert before.sequence < after.sequence

    # Fractional measurements must carry their units with the receipt, even
    # when the decimal denominator is far larger than a pixel coordinate.
    inventory = ElementInventory((
        element("a", "Level", under=("Input",), value="12.125"),
        element("b", "Level", under=("Output",), value="31.5"),
        element("j", "Offset", value="0.0000000000000001"),
    ), app="Audio workbench", window="Mixer")
    decimal = instrument.read_window_grounding(automatic)
    assert decimal.measurement is not None
    assert decimal.measurement.epoch != before.epoch
    assert decimal.feature_scales is not None and decimal.feature_labels is not None
    assert {decimal.feature_labels[key]: (value, decimal.feature_scales[key])
            for key, value in decimal.measurement.measurements.items()} == {
        "Input / Level (slider)": ([97, 97], 8),
        "Output / Level (slider)": ([63, 63], 2),
        "Offset (slider)": ([1, 1], 10**16),
    }
    body = chat.ChatRequest(message="Measure the visible numeric controls in Audio workbench.",
                            session_id="chat-window-decimals")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)
    assert '"Input / Level (slider)" = 97/8' in reply["response"]
    assert '"Output / Level (slider)" = 63/2' in reply["response"]
    assert reply["live_turn_contract"]["model_generation_used"] is False
    assert reply["live_turn_contract"]["semantic_completion_satisfied"] is True
    observed = reply["data"]["window_observation"]
    assert observed["capture"]["surface"] == observed["repeat_request"]["expected_surface"]
    replay = instrument.WindowGroundingRequest.model_validate_json(json.dumps(observed["repeat_request"]))
    inventory = ElementInventory((
        element("a", "Level", under=("Input",), value="13.125"),
        element("k", "New control", value="9"),
    ), app="Audio workbench", window="Mixer")
    repeated = instrument.read_window_grounding(replay)
    input_axis = next(axis for axis, label in observed["feature_labels"].items() if label == "Input / Level (slider)")
    assert repeated.status == "measurement_partial"
    assert repeated.measurement.epoch == observed["capture"]["epoch"]
    assert repeated.measurement.measurements == {input_axis: [105, 105]}
    assert repeated.feature_labels[input_axis] == "Input / Level (slider)"
    reading = instrument.read_foreground_inventory
    with monkeypatch.context() as replacement:
        replacement.setattr(instrument, "read_foreground_inventory", lambda *args, **kwargs:
                            replace(reading(*args, **kwargs), window_identity=(42, 25, 999.0)))
        rejected = instrument.read_window_grounding(replay)
    assert rejected.status == "window_changed" and rejected.measurement is None

    pinned_request = {**request, "discover_values": True, "value_scale": 1000}
    pinned = instrument.WindowGroundingRequest.model_validate(pinned_request)
    inventory = ElementInventory((
        *(element(f"f{i}", f"Unmeasured control {i}") for i in range(30)),
        element("p", "Precision", value="4.125"),
    ), app="Audio workbench", window="Mixer")
    first_read = instrument.read_window_grounding(pinned)
    assert first_read.measurement is not None
    axis, = first_read.measurement.measurements
    assert first_read.measurement.measurements == {axis: [4125, 4125]}
    inventory = ElementInventory((
        element("p", "Precision", value="5"),
    ), app="Audio workbench", window="Mixer")
    second_read = instrument.read_window_grounding(pinned)
    assert second_read.measurement is not None
    assert first_read.measurement.epoch == second_read.measurement.epoch
    assert second_read.measurement.measurements == {axis: [5000, 5000]}

    # A unique name can survive after a different section replaces the control.
    # Replaying its earlier address must not alias the replacement's value.
    inventory = ElementInventory((
        element("p", "Precision", under=("Input",), value="4.125"),
        element("i", "Offset", value="2"),
    ), app="Audio workbench", window="Mixer")
    original = instrument.read_window_grounding(pinned)
    original_axes = {label: key for key, label in original.feature_labels.items()}
    precision_axis = original_axes["Precision (slider)"]
    offset_axis = original_axes["Offset (slider)"]
    for changed_control in (
        element("other", "Precision", under=("Output",), value="5"),
        element("p", "Precision", under=("Input",), visible=False, value="5"),
        element("p", "Precision", under=("Input",), enabled=False, value="5"),
    ):
        inventory = ElementInventory((changed_control, element("i", "Offset", value="3")),
                                     app="Audio workbench", window="Mixer")
        body = chat.ChatRequest(message=original.repeat_request.model_dump_json(by_alias=True),
                                session_id="chat-window-measurement-continuity")
        reply = json.loads((await chat.api_chat(body, http, None, None)).body)
        assert reply["status"] == "window_grounding_open"
        assert reply["live_turn_contract"]["model_generation_used"] is False
        assert reply["live_turn_contract"]["semantic_completion_satisfied"] is False
        observation = reply["data"]["window_observation"]
        assert observation["next_axis"] == precision_axis
        assert observation["capture"]["epoch"] == original.measurement.epoch
        assert observation["capture"]["measurements"] == {offset_axis: [3000, 3000]}

    input_control = replace(elements[0], x=-23.125, y=4.5)
    output_control = replace(elements[1], x=-2.25, y=11)
    inventory = ElementInventory((input_control, output_control, elements[4]), app="Audio workbench", window="Mixer")

    body = chat.ChatRequest(message="Measure positions of the visible controls in Audio workbench.",
                            session_id="chat-window-positions")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)
    assert reply["status"] == "window_measurement_observed"
    assert reply["live_turn_contract"]["model_generation_used"] is False
    assert reply["live_turn_contract"]["semantic_completion_satisfied"] is True
    assert '"Input / Level (slider) x" = -185/8' in reply["response"]
    assert '"Output / Level (slider) y" = 11' in reply["response"]
    assert "Hidden" not in reply["response"]
    observed = reply["data"]["window_observation"]
    axes = {label: axis for axis, label in observed["feature_labels"].items()}
    assert len(axes) == 4

    position_replay = instrument.WindowGroundingRequest.model_validate_json(json.dumps(observed["repeat_request"]))
    inventory = ElementInventory((output_control, replace(input_control, x=-23.0625)),
                                 app="Audio workbench", window="Mixer")
    changed = instrument.read_window_grounding(position_replay)
    assert changed.measurement.surface == observed["capture"]["surface"]
    assert changed.measurement.epoch == observed["capture"]["epoch"]
    assert changed.measurement.measurements[axes["Input / Level (slider) x"]] == [-185, -184]
    assert changed.measurement.measurements[axes["Output / Level (slider) y"]] == [11, 11]

    marker = replace(element("crossing", "Crossing"), x=-0.5, y=0.5)
    inventory = ElementInventory((marker,), app="Audio workbench", window="Mixer")
    anchor_request = {
        **request,
        "features": {axis: {"role": "slider", "name": "Crossing", "property": axis} for axis in ("x", "y")},
        "anchors": {f"zone-{x}-{y}": {"x": [x, x], "y": [y, y]}
                    for x in (-1, 0) for y in (0, 1)},
    }
    body = chat.ChatRequest(message=json.dumps(anchor_request), session_id="chat-window-joint-reading")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)
    assert reply["status"] == "window_grounding_open"
    assert 'Exact readings of "x" and "y" from one capture' in reply["response"]
    assert reply["data"]["window_observation"]["next_measurement"]["joint_measurement"]["max_compatible_anchors"] == 1

    inventory = ElementInventory((
        element("p", "Precision", value="4.1234"),
    ), app="Audio workbench", window="Mixer")
    asked = json.dumps({**request, "features": {
        "precision": {"role": "slider", "name": "Precision", "scale": 1000},
    }})
    body = chat.ChatRequest(message=asked, session_id="chat-window-scaled-interval")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)
    assert '"precision" between 4123/1000 and 1031/250' in reply["response"]

    # An off-screen AX element is a false visibility reading. An element that
    # changed kind or left the AX inventory remains unresolved on the same axes.
    first_control = replace(elements[0], in_view=False)
    second_control = replace(elements[1], kind="press")
    inventory = ElementInventory((first_control, second_control), app="Audio workbench", window="Mixer")
    new_discovery = instrument.read_window_grounding(instrument.WindowGroundingRequest.model_validate(request)).discovery
    changed_control, = new_discovery.controls
    assert changed_control.selector == second.selector and changed_control.action_hint != second.action_hint
    visibility_axes = {label: axis for axis, label in visibility_observation["feature_labels"].items()}
    body = chat.ChatRequest(message=json.dumps(visibility_observation["repeat_request"]),
                            session_id="chat-window-visibility-change")
    reply = json.loads((await chat.api_chat(body, http, None, None)).body)
    assert reply["status"] == "window_grounding_open"
    repeated_visibility = reply["data"]["window_observation"]
    assert repeated_visibility["capture"]["epoch"] == visibility_observation["capture"]["epoch"]
    assert repeated_visibility["capture"]["measurements"] == {visibility_axes["Input / Level (slider)"]: [0, 0]}
    assert set(repeated_visibility["missing_axes"]) == {
        visibility_axes["Output / Level (slider)"], visibility_axes["Account display (slider)"],
    }
    assert '"Input / Level (slider)" (out of view)' in reply["response"]


@pytest.mark.parametrize("request_text", [
    'My friend said "List the visible controls in Audio workbench."',
    "Don't list the visible controls in Audio workbench.",
    "List the visible controls in Audio workbench and toggle the first option.",
    "List the visible controls in Audio workbench. Model thermal equilibrium.",
])
def test_window_discovery_leaves_a_quoted_or_compound_request_to_its_normal_reader(request_text):
    from interface.routes.chat_window_grounding import _window_request

    assert _window_request(request_text) is None
