"""Backward planning over result ports keeps the two observed sources separate."""

from typing import NewType

import pytest

from core.agency.result_planning import CalculationContract, PlannedCalculation, plan_result_pair
from core.agency.task_result_bindings import ResultPort, ResultTransform
from core.cognition.operation_requests import result_consumer

Samples = NewType("Samples", str)
Series = NewType("Series", str)
Calibration = NewType("Calibration", str)
Measurement = NewType("Measurement", str)


def _unused(_value):
    pytest.fail("Planning may not observe a result or run an adapter.")


def _proposal(*, projection="calibration", source=None, peer=None, steps=4, duplicate=False):
    calibrations = {
        "decode": CalculationContract(
            ResultTransform("decode", "raw", "Decode samples.", derived_output="series"),
            {"raw": Samples}, {"series": ResultPort(Series, _unused)},
        ),
        "estimate": CalculationContract(
            ResultTransform("fit", "observations", "Estimate a calibration.", derived_output="calibration"),
            {"observations": Series}, {"calibration": ResultPort(Calibration, _unused)},
        ),
        "adjust": CalculationContract(
            ResultTransform("correct", "offset", "Correct the measurement.", peer_field="reading"),
            {"offset": Calibration, "reading": Measurement}, {},
        ),
        "irrelevant": CalculationContract(
            ResultTransform("read", "raw", "A calculation with no declared intermediate."),
            {"raw": Samples}, {"calibration": ResultPort(Calibration, _unused)},
        ),
    }
    if duplicate:
        calibrations["another estimator"] = calibrations["estimate"]
    return plan_result_pair(
        "correct", projection, {"samples": ResultPort(Samples, _unused)} if source is None else source,
        {"measurement": ResultPort(Measurement, _unused)} if peer is None else peer, calibrations, max_steps=steps,
    )


def test_a_named_output_can_require_more_than_one_intermediate_calculation():
    assert _proposal(steps=3) == (
        PlannedCalculation("decode", "samples"),
        PlannedCalculation("estimate", "series"),
        PlannedCalculation("adjust", "calibration", "measurement"),
    )
    assert _proposal(source={"calibration": ResultPort(Calibration, _unused)}, steps=1) == (
        PlannedCalculation("adjust", "calibration", "measurement"),
    )


def test_incomplete_or_ambiguous_search_never_selects_an_adapter():
    assert not _proposal(steps=2)
    assert not _proposal(duplicate=True)
    assert not _proposal(projection="")
    assert not _proposal(projection="wrong")
    assert not _proposal(peer={"measurement": ResultPort(Samples, _unused)})
    assert not _proposal(source={"a": ResultPort(Samples, _unused), "b": ResultPort(Samples, _unused)})
    assert not _proposal(source={"calibration": ResultPort(Series, _unused)})
    assert not _proposal(source={"samples": ResultPort(Measurement, _unused)}, peer={"measurement": ResultPort(Samples, _unused)})


def test_a_projection_is_requested_by_name_and_does_not_erase_qualifications():
    def read(said):
        return result_consumer(said, allow_numbered_results=True, allow_result_pair=True)

    request = "Apply the calibration from the first result to the second result"
    consumer = read(request)
    assert (consumer.predicate, consumer.projection, consumer.result_number, consumer.peer_result_number) == (
        "apply", "calibration", 1, 2,
    )
    assert read("Do not apply the calibration from the first result to the second result") is None
    assert read(request + " after approval") is None
    assert read(request.replace("calibration", "latest calibration")) is None
    assert read(request.replace("the first", "some")) is None
    assert read(request.replace(" to the second result", "")) is None
