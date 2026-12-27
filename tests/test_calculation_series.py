"""A governed calculation can pass values by reference, never reinterpret them as directions."""

import pytest
from pydantic import create_model, field_validator

from core.agency.calculation_values import calculation_port, checked_value
from core.agency.task_result_bindings import registered_result_port
from core.cognition.documented_composition import capture_computation, linked_computations, resolve_computation
from core.cognition.operation_requests import operation_clauses
from tests.test_documented_composition import JOIN, PAIR, Adjusted, Assortment, Total, catalog

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def test_capture_and_fork_without_mutable_aliases():
    tools = catalog(Adjusted, Total)
    clauses = operation_clauses(PAIR)
    source, end = linked_computations(clauses, tools)
    emitted = [7, -2, 7]
    observed, evidence = capture_computation(source, {"ok": True, "effect_verified": True, "value": emitted})
    emitted[0] = 99
    assert len(evidence) == 64 and observed == {"value": [7, -2, 7]}
    ready = resolve_computation(end, clauses.parts[1], [observed])
    assert ready.arguments == {"p": [7, -2, 7], "q": 3}
    ready.arguments["p"].clear()
    assert observed == {"value": [7, -2, 7]}
    # The ordinary text and action paths still do not accept vectors.
    assert registered_result_port(source.registration, "value").annotation != list[int]
    assert calculation_port(source.registration, "value").annotation == list[int]


@pytest.mark.parametrize("changed", [
    {"value": [1]}, {"value": [1] * 6}, {"value": [1, 2, False]}, {"value": [1, 2, 3.0]},
    {"value": [1, 2, "launch"]}, {"value": (1, 2, 3)}, {"effect_verified": False},
    {"value_truncated": True}, {"simulated": True}, {"truncated": True},
])
def test_invalid_source_value_is_never_observed(changed):
    source, _ = linked_computations(operation_clauses(PAIR), catalog(Adjusted, Total))
    with pytest.raises(ValueError):
        capture_computation(source, {"ok": True, "effect_verified": True, "value": [7, 4, 7]} | changed)


@pytest.mark.parametrize("kind,values", [
    (list[bool], [1, True]), (list[float], [1.0, 2]), (list[float], [float("nan")]),
    (list[int], [1] * 65), (list[str], ["4"]), (list[list[int]], [[1]]),
])
def test_no_coercion_or_unbounded_values(kind, values):
    with pytest.raises(ValueError):
        checked_value(kind, values)


@pytest.mark.parametrize("kind", [list[bool], list[float], list[str], list[list[int]], str, int])
def test_a_different_element_type_is_a_different_contract(kind):
    class Other(Adjusted):
        result_model = create_model("Output", value=(kind, ...))

    assert not linked_computations(operation_clauses(PAIR), catalog(Other, Total))


def test_receiver_constraints_are_checked_after_capture():
    clauses = operation_clauses(PAIR)
    source, end = linked_computations(clauses, catalog(Adjusted, Total))
    observed, _ = capture_computation(source, {"ok": True, "effect_verified": True, "value": [7, -2]})
    with pytest.raises(ValueError):
        resolve_computation(end, clauses.parts[1], [observed])


def test_a_before_validator_cannot_silently_reorder_the_source():
    class Ordered(Assortment):
        @field_validator("p", mode="before")
        @classmethod
        def sort_in_place(cls, values):
            values.sort()
            return values

    class SortedTotal(Total):
        input_model = Ordered

    clauses = operation_clauses(PAIR)
    _, end = linked_computations(clauses, catalog(Adjusted, SortedTotal))
    provided = [7, -2, 7]
    with pytest.raises(ValueError, match="exact values"):
        resolve_computation(end, clauses.parts[1], [{"value": provided}])
    assert provided == [7, -2, 7]


def test_first_use_can_resolve_a_catalog_entry_before_the_class_is_instantiated():
    from core.capability_engine import SkillMetadata
    from core.capability_engine_params import _a_model_from_a_schema

    tools = {cls.name: SkillMetadata(
        name=cls.name, description=cls.description, class_name=cls.__name__, module_path=cls.__module__,
        effect_scope=cls.effect_scope, schema_override=cls.input_model.model_json_schema(),
        output_model=_a_model_from_a_schema(cls.result_model.model_json_schema()),
    ) for cls in (Adjusted, Total)}
    clauses = operation_clauses(PAIR)
    start, end = linked_computations(clauses, tools)
    assert start.registration.skill_class is None and end.registration.instance is None
    tools[Total.name].instance = Total()
    assert resolve_computation(end, clauses.parts[1], [{"value": [3, 4, 5]}]).arguments == {"p": [3, 4, 5], "q": 3}
    tools[Total.name].output_model = _a_model_from_a_schema(Adjusted.result_model.model_json_schema())
    assert not linked_computations(clauses, tools)
    tools[Total.name].output_model = Total.result_model
    tools[Adjusted.name].schema_override = Total.input_model.model_json_schema()
    assert not linked_computations(clauses, tools)


@pytest.mark.parametrize("last", [
    "Then compute a parcel tally using the second result and the first result.",
    "Then compute a parcel tally using the first result and the second result.",
])
def test_unaddressed_references_follow_the_only_complete_type_assignment(last):
    asked = PAIR.replace(" as the base reading", "") + " " + last
    clauses = operation_clauses(asked)
    _, second, third = linked_computations(clauses, catalog(Adjusted, Total))
    assert second.inputs == (("p", 0, "value"),)
    assert set(third.inputs) == {("p", 0, "value"), ("q", 1, "amount")}
    resolved = resolve_computation(third, clauses.parts[2], [{"value": [5, 2, 9]}, {"amount": 7}])
    assert resolved.arguments == {"p": [5, 2, 9], "q": 7}


def test_ambiguous_unaddressed_results_cannot_choose_roles_by_order():
    asked = JOIN.replace(" as the base reading", "").replace(" as the group count", "")
    clauses = operation_clauses(asked)
    assert clauses is not None
    assert not linked_computations(clauses, catalog())
