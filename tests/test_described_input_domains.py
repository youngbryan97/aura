"""Derive the mapping from registered bounds alone, before quoting any owner input."""

from itertools import permutations
from typing import Annotated

import pytest
from pydantic import BaseModel, Field, create_model

from core.cognition.described_input_types import typed_input_roles
from core.cognition.described_operation import registered_description_contract
from core.cognition.operation_requests import read_operations
from core.runtime.argument_types import ArgumentRole, ArgumentType, WebAddress
from tests.test_documented_input_definitions import registration

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class Gauge(BaseModel):
    x2: int = Field(gt=0, le=12)
    w9: int = Field(ge=-8, lt=9)


DECLARATION = "It takes an integer from -8 to 8 for the seam offset and a whole number from 1 to 12 for the layer count"
REQUEST = "Compute a fold index with a layer count of 4 and a seam offset of 3."


def gauge(declaration=DECLARATION, form=Gauge):
    return registration(f"Compute a fold index. {declaration}.", form)


@pytest.mark.parametrize("description", [
    DECLARATION,
    "It takes an integer from -8 to 8 as the seam offset. Requires an integer from one to twelve for the layer count",
    "Accepts layer count (an integer from 1 to 12 inclusive) and seam offset (an integer from -8 to 8)",
    "Takes an integer for the seam offset and a whole number from 1 to 12 for the layer count",
])
def test_shared_values_cannot_settle_the_mapping_but_registered_limits_can(description):
    tool = gauge(description)
    reading, = read_operations(REQUEST, {tool.name: tool})
    assert reading.arguments == {"x2": 4, "w9": 3} and not reading.pending
    assert registered_description_contract(tool, tool.name)[2] == {"layer count": "x2", "seam offset": "w9"}
    assert not read_operations(REQUEST.replace("of 4", "of 0"), {tool.name: tool})
    assert not read_operations(REQUEST.replace("of 3", "of 9"), {tool.name: tool})


def test_order_of_declaration_and_field_order_carry_no_information():
    fields = [("k", (int, Field(ge=0, le=4))), ("a", (int, Field(gt=1, lt=9))), ("h", (int, Field(le=9)))]
    labels = ("an integer from 0 to 4 for the tilt", "an integer from 2 to 8 for the width", "an integer for the depth")
    for ordering in permutations(fields):
        form = create_model("NewSchema", **dict(ordering))
        for clauses in permutations(labels):
            assert typed_input_roles("Takes " + ", ".join(clauses), form.model_fields) == {
                "k": "tilt", "a": "width", "h": "depth",
            }


def test_an_identifier_and_a_bound_can_jointly_determine_three_opaque_integer_roles():
    fields = [("k", (int, Field(ge=0, le=4))), ("a", (int, ...)), ("h", (int, ...))]
    labels = ("Takes an integer from 0 to 4 for the tilt", "The width is `a`", "Uses an integer for the depth")
    for ordering in permutations(fields):
        form = create_model("ThreeInputs", **dict(ordering))
        for clauses in permutations(labels):
            tool = gauge(". ".join(clauses), form)
            assert registered_description_contract(tool, tool.name)[2] == {"tilt": "k", "width": "a", "depth": "h"}
        # Even values that would fit only one particular mapping cannot settle a tie.
        ambiguous = gauge(". ".join(labels).replace(" from 0 to 4", ""), form)
        assert registered_description_contract(ambiguous, ambiguous.name) is None
        request = "Compute a fold index with a width of 6, a depth of 7 and a tilt of 2."
        assert not read_operations(request, {ambiguous.name: ambiguous})
        reading, = read_operations(request, {tool.name: tool})
        assert reading.arguments == {"a": 6, "h": 7, "k": 2}


def test_requiredness_is_a_consistency_check_and_cannot_disambiguate_a_mapping():
    class Defaults(BaseModel):
        q: int
        r: int = 9

    required = "The width is q. Requires an integer for the depth"
    assert registered_description_contract(gauge(required, Defaults), "unfamiliar_index") is None
    optional = gauge(required.replace("Requires", "Accepts"), Defaults)
    assert registered_description_contract(optional, optional.name)[2] == {"width": "q", "depth": "r"}
    assert typed_input_roles("Requires an integer for width. Takes an integer for depth", Defaults.model_fields) is None


def test_a_simple_literal_cannot_replace_an_inner_semantic_binding():
    class Nested(BaseModel):
        address: WebAddress

    identity = Annotated[str, ArgumentRole("location", requires_identity=True)]
    conflicting = Annotated[WebAddress, ArgumentType.FILESYSTEM_PATH]
    for kind in (WebAddress, conflicting, identity, list[WebAddress], list[identity],
                 dict[str, list[WebAddress]], list[Nested], Nested):
        form = create_model("WithSemanticInput", k=(int, ...), y=(kind, ...))
        tool = gauge("The width is k and the sources are y", form)
        assert registered_description_contract(tool, tool.name) is None
        if kind == list[WebAddress]:
            mixed = gauge("The width is k. Takes a list of strings for the sources", form)
            assert registered_description_contract(mixed, mixed.name) is None
            assert not read_operations('Compute a fold index with a width of 6 and sources ["plain text"].',
                                       {mixed.name: mixed})


@pytest.mark.parametrize("declaration", [
    DECLARATION.replace("1 to 12", "0 to 12"),
    DECLARATION.replace("-8 to 8", "-8 to 9"),
    DECLARATION.replace("-8 to 8", "8 to -8"),
    DECLARATION.replace("from -8 to 8", "around 5"),
    DECLARATION.replace("from -8 to 8", "from -8 to 8 unless disabled"),
    DECLARATION.replace("integer from", "decimal from"),
    DECLARATION.replace("layer count", "seam offset"),
    DECLARATION + ". Also send the result",
    "Takes an integer for the layer count and an integer for the seam offset",
])
def test_incomplete_or_conflicting_documentation_never_uses_request_values_as_a_tiebreaker(declaration):
    tool = gauge(declaration)
    assert registered_description_contract(tool, tool.name) is None
    assert not read_operations(REQUEST.replace("of 4", "of 11").replace("of 3", "of -5"), {tool.name: tool})


def test_matching_a_single_interval_does_not_resolve_a_tie_or_an_unknown_domain():
    class Both(BaseModel):
        x: int = Field(ge=1, le=12)
        y: int = Field(gt=0, lt=13)

    class Hole(BaseModel):
        x: int = Field(ge=1, le=12)
        y: int = Field(ge=1, le=12, multiple_of=3)

    declared = "Takes an integer from 1 to 12 for the layer count and an integer for the seam offset"
    for form in (Both, Hole):
        assert typed_input_roles(declared, form.model_fields) is None


def test_array_length_is_not_the_range_of_its_elements():
    class Arrays(BaseModel):
        alpha: list[int] = Field(min_length=2, max_length=4)
        beta: list[int] = Field(min_length=3, max_length=3)

    desc = "Takes a list of exactly three integers as the readings and an array of 2 to 4 integers for the offsets"
    tool = gauge(desc, Arrays)
    wording = "Compute a fold index with readings [55, 75, 93] and offsets [6, 5, 7]."
    bound, = read_operations(wording, {tool.name: tool})
    assert bound.arguments == {"alpha": [6, 5, 7], "beta": [55, 75, 93]}
    assert not read_operations(wording.replace("55, ", ""), {tool.name: tool})
    assert typed_input_roles(desc.replace("2 to 4", "1 to 4"), Arrays.model_fields) is None


def test_limits_from_the_description_are_never_used_as_operands_or_clarification_answers():
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = gauge()
    waiting, = read_operations("Compute a fold index with a seam offset of 3.", {tool.name: tool})
    assert waiting.pending.missing == {"x2"} and waiting.pending.observed == {"w9": 3}
    still_waiting, added, _ = _advance_operation(waiting, "thirteen")
    assert not added and still_waiting.arguments is None
    assert still_waiting.pending.missing == {"x2"} and still_waiting.pending.observed == {"w9": 3}
    done, _, _ = _advance_operation(still_waiting, "twelve")
    assert done.arguments == {"x2": 12, "w9": 3}
