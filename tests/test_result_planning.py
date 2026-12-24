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


def test_both_sources_can_supply_a_named_calculation_without_aliasing():
    operations = {
        "decode": CalculationContract(
            ResultTransform("decode", "raw", "Decode samples.", derived_output="series"),
            {"raw": Samples}, {"series": ResultPort(Series, _unused)},
        ),
        "estimate": CalculationContract(
            ResultTransform("fit", "observations", "Estimate calibration.", derived_output="calibration"),
            {"observations": Series}, {"calibration": ResultPort(Calibration, _unused)},
        ),
        "compare": CalculationContract(
            ResultTransform("compare", "left", "Compare calibrations.", peer_field="right"),
            {"left": Calibration, "right": Calibration}, {},
        ),
    }
    def plan(bound=5, peer_projection="calibration"):
        return plan_result_pair("compare", "calibration", {"sample": ResultPort(Samples, _unused)},
                                {"peer_sample": ResultPort(Samples, _unused)}, operations,
                                max_steps=bound, peer_projection=peer_projection)

    assert plan() == (
        PlannedCalculation("decode", "sample"),
        PlannedCalculation("estimate", "series"),
        PlannedCalculation("decode", "peer_sample", source_index=1),
        PlannedCalculation("estimate", "series", source_index=1),
        PlannedCalculation("compare", "calibration", "calibration"),
    )
    assert not plan(bound=4)
    assert not plan(peer_projection="")
    operations["alternative estimate"] = operations["estimate"]
    assert not plan()


def test_both_projections_must_be_explicitly_requested_by_name():
    def read(said):
        return result_consumer(said, allow_numbered_results=True, allow_result_pair=True)

    phrase = "Compare the calibration from the first result with the calibration from the second result"
    request = read(phrase)
    assert (request.projection, request.peer_projection, request.result_number, request.peer_result_number) == (
        "calibration", "calibration", 1, 2)
    assert read(phrase.replace("with the calibration", "with the old calibration")) is None
    assert read(phrase + " after approval") is None


def test_a_second_way_that_is_too_long_still_leaves_two_ways():
    """Found by 30,000 random sets on 22 December 2026: three had a second consumer whose route did not fit the bound, and the first
    was taken as the only one."""
    def operations(*joins):
        return {
            "decode": CalculationContract(
                ResultTransform("decode", "raw", "Decode samples.", derived_output="series"),
                {"raw": Samples}, {"series": ResultPort(Series, _unused)},
            ),
            "estimate": CalculationContract(
                ResultTransform("fit", "observations", "Estimate calibration.", derived_output="calibration"),
                {"observations": Series}, {"calibration": ResultPort(Calibration, _unused)},
            ),
            "direct": CalculationContract(
                ResultTransform("fit", "raw", "Read a calibration off the samples.", derived_output="calibration"),
                {"raw": Samples}, {"calibration": ResultPort(Samples, _unused)},
            ),
        } | {
            name: CalculationContract(ResultTransform("compare", "left", "Compare.", peer_field="right"), {"left": left, "right": right}, {})
            for name, left, right in joins
        }

    def plan(bound, *joins):
        return [step.tool for step in plan_result_pair(
            "compare", "calibration", {"sample": ResultPort(Samples, _unused)}, {"peer_sample": ResultPort(Samples, _unused)},
            operations(*joins), max_steps=bound, peer_projection="calibration")]

    short, long = ("short", Calibration, Samples), ("long", Calibration, Calibration)
    assert plan(4, short) == ["decode", "estimate", "direct", "short"]
    assert plan(4, long) == [] and plan(5, long) == ["decode", "estimate", "decode", "estimate", "long"]
    assert plan(4, short, long) == plan(5, short, long) == []



def test_direct_text_comparison_requires_two_typed_sources_and_covers_the_whole_request():
    from core.cognition.operation_requests import read_text_source_comparison

    pair = ("file", "/tmp/a file.txt"), ("http", "https://example.org/record?filter=1")
    request = "Please compare the contents of file `/tmp/a file.txt` with the body at https://example.org/record?filter=1."
    assert read_text_source_comparison(request) == pair
    for outside in (
        "Don't " + request,
        "The user asked “" + request + "”",
        request + " Then send a copy.",
        request.replace("contents of file", "contents of URL"),
        request.replace("body at", "body at file"),
        request.replace("with the body at", "or the body at"),
        request.replace("with the body at", "with"),
    ):
        assert read_text_source_comparison(outside) is None
