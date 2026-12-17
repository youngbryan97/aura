from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from core.agency.measure_pixel_transitions import ground_pixel_transitions
from core.agency.pixels_inside_control_trials import FrozenPixelFrame, PixelPress, ScheduledPixelPress
from core.cognition.finite_trace_model import StateObservation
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

    for alternative, expected in (
        (_measurement(4, [3, 245]), "ground_trial"),
        (_measurement(4, [3, 12]), "reconcile_transition"),
        (readings[2], "capture_scope_or_order"),
    ):
        modified = spec.model_copy(update={"trials": [trials[0], trials[1].model_copy(update={"after": alternative})]})
        stopped = ground_finite_trace(modified)
        assert stopped["status"] == "unresolved"
        assert stopped["next_observation"]["kind"] == expected
        assert stopped["model"]["status"] == "unresolved"


def test_scoped_pixel_trials_feed_the_transition_model_from_measured_pixels():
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
    regions = {"indicator": (2, 2, 18, 18, 0)}
    result = ground_pixel_transitions(start, trials, regions=regions, anchors=_anchors())
    assert result["model"]["status"] == "proved"
    with pytest.raises(ValueError, match="changed_capture"):
        ground_pixel_transitions(start, [replace(trials[0], after=replace(trials[0].after, epoch=2))],
                                 regions=regions, anchors=_anchors())
