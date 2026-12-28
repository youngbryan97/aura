"""Marked numeric expressions keep their meaning across prose and typed tool inputs."""
from __future__ import annotations

from fractions import Fraction
from typing import Annotated, ClassVar

import pytest
from pydantic import BaseModel

from core.cognition.amounts_in_a_story import asked_of_amounts
from core.cognition.formal_quantities import in_numeric_prose, quantities
from core.cognition.reading_a_request import reading_of
from core.cognition.values_in_words import exact_in
from core.cognition.what_each_input_is import held_in
from core.engineering.units import QuantityInput
from core.runtime.what_is_wanted import Wanted
from tests.test_reading_a_request import pointing

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def test_scope_and_exactness_of_a_projected_operand():
    text = r"The rate is $\frac{3}{4}$. How much did they use?"
    projected = in_numeric_prose(text)
    assert projected and projected.text == "The rate is 3/4. How much did they use?"
    start = projected.text.index("3/4")
    form = projected.source_span(start, start + 3)
    assert form and text[slice(*form)] == r"$\frac{3}{4}$"
    assert projected.source_span(start + 2, start + 3) is None
    final = projected.source_span(projected.text.index("How"), len(projected.text))
    assert final and text[slice(*final)] == "How much did they use?"


@pytest.mark.parametrize("text, expected", [
    (r"Mia has $3^2$ shells. Theo has $2+5$ shells. How many shells do they have altogether?", "16"),
    (r"The red rope is $\frac{3}{2}$ times as long as the blue rope. The blue rope is 10 feet long. How long is the red rope?", "15"),
])
def test_stated_quantities_remain_linked_across_sentences(text, expected):
    read = asked_of_amounts(text)
    assert read and read.answers[0][1].startswith(expected)
    span, _ = read.answers[0]
    assert text[slice(*span)].startswith("How ") and text[slice(*span)].endswith("?")


@pytest.mark.parametrize("name", ["x", "a", r"\alpha"])
def test_a_formal_name_reaches_the_quantity_solver_through_a_story(name):
    text = (f"Rosa has ${name}$ cards. Jun has three times as many cards as Rosa. "
            f"Together they have 48 cards. What is the value of ${name}$?")
    read = asked_of_amounts(text)
    assert read and read.answers[0][1].startswith("12.")
    span, _ = read.answers[0]
    assert text[slice(*span)] == f"What is the value of ${name}$?"


@pytest.mark.parametrize("text", [
    "Rosa has $p$ cards. Jun has three times as many cards as Rosa. What is the value of $p$?",
    "Rosa has $p$ cards. Jun has three times as many cards as Rosa. Together they have 48 cards. What is the value of $q$?",
    "Rosa has $p$ cards and Jun has 4 cards. Together they have 2 cards. What is the value of $p$?",
    "Rosa has $p$ cards. Together Rosa and Jun have 48 cards. The answer must be $z$. What is the value of $p$?",
])
def test_a_story_does_not_invent_a_value_for_an_unresolved_formal_name(text):
    assert asked_of_amounts(text) is None


@pytest.mark.parametrize("goal, answer", [
    ("How many cards does Jun have?", "13."),
    ("What is the value of $x$?", "7."),
    ("What is the value of $2x$?", "14."),
])
def test_affine_operands_across_sentences(goal, answer):
    premise = "Rosa has $x+2$ cards. Jun has $2x-1$ cards. Together they have 22 cards. "
    read = asked_of_amounts(premise + goal)
    assert read and read.answers == (((len(premise), len(premise + goal)), answer),)


@pytest.mark.parametrize("expression", ["x^2", "x-x+2", "x^2-x^2+x", "x/0", "x+z", "2x-1"])
def test_incomplete_or_inconsistent_evidence_leaves_the_story_open(expression):
    text = (f"Rosa has ${expression}$ cards. Jun has $x+2$ cards. Together they have 23 cards. "
            "What is the value of $x$?")
    assert asked_of_amounts(text) is None


class _Familiarization(BaseModel):
    wanted: ClassVar = {"": Wanted("Someone wants a new set of samples reviewed.", ("samples",))}
    asked_for: ClassVar = {"samples": "How many samples should be reviewed?"}
    samples: int


@pytest.mark.parametrize("notation, pointed, expected", [
    ("$2+5$", "$2+5$", 7),
    (r"$\frac{6}{2}$", r"$\frac{6}{2}$", 3),
    ("$5/2$", "5", None),
    ("$6/0$", "6", None),
])
def test_unknown_tool_receives_a_whole_typed_quantity(notation, pointed, expected):
    said = f"Review {notation} samples."
    assert [item.value for item in quantities(said)] == [
        Fraction(expected) if expected is not None else Fraction(5, 2) if notation == "$5/2$" else None
    ]
    read = reading_of(said, {"review_samples": _Familiarization}, points=pointing({
        _Familiarization.wanted[""].sentence: (said, 8.0),
        _Familiarization.asked_for["samples"]: (pointed, 6.0),
    }))
    assert read is not None
    assert read.open == (() if expected is not None else ("samples",))
    assert read.given == ({"samples": expected} if expected is not None else {})


class _Travel(BaseModel):
    wanted: ClassVar = {"": Wanted("Someone wants to set the travel distance.", ("length",))}
    asked_for: ClassVar = {"length": "How far should it travel?"}
    length: Annotated[float, QuantityInput("m")]


@pytest.mark.parametrize("quantity, result", [
    ("$25+25$ cm", {"length": 0.5}),
    ("$25+25$cm", {"length": 0.5}),
    ("$25+25$ seconds", {}),
    ("$1/3$ m", {}),
    ("$2+3$ cm", {}),
])
def test_exact_typed_conversion_for_an_unfamiliar_interface(quantity, result):
    said = f"Set the travel distance to {quantity}."
    read = reading_of(said, {"travel": _Travel}, points=pointing({
        _Travel.wanted[""].sentence: (said, 8.0),
        _Travel.asked_for["length"]: (quantity, 6.0),
    }))
    assert read and read.given == result
    assert read.open == (() if result else ("length",))


def test_same_units_and_roles_have_their_own_source_spans():
    said = "Use $3+7$ cm and $10+2$ cm."
    numbers = [one for one in exact_in(said, held_in(said)) if one.sort == "number"]
    assert [(said[slice(*one.at)], one.measure.value, one.measure.unit) for one in numbers] == [
        ("$3+7$ cm", 10, "cm"), ("$10+2$ cm", 12, "cm"),
    ]


@pytest.mark.parametrize("said", [
    'He wrote "review $2+3$ samples".',
    'Review {"num":"$1+3$"}.',
    "Don't review $2+3$ samples.",
    "Review $x-x+2$ samples.",
    "Review ID$1+2$ samples.",
])
def test_formal_arguments_require_an_affirmed_whole_operand(said):
    assert not [one for one in exact_in(said, held_in(said)) if one.sort == "number"]
