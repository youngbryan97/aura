"""Named measurements and mathematical requests written for this reader."""
from __future__ import annotations

import pytest

from core.cognition.amounts_in_a_story import asked_of_amounts
from core.cognition.settled_from_the_words import AMOUNTS, asks_nothing_else, settled_parts

_COPPER = "The copper rod measures 3 meters."
_OAK = "The oak rod measures 80 centimeters."
_RODS = f"{_COPPER} {_OAK} "
_A = "the length of the copper rod"
_B = "the length of the oak rod"
_SUM = f"What is the sum of {_A} and {_B}?"


def _check(facts, question, expected):
    request = facts + question
    reply = asked_of_amounts(request)
    assert reply is not None
    assert reply.answers == (((len(facts), len(request)), expected),)


@pytest.mark.parametrize("facts", [_RODS, f"{_OAK} {_COPPER} "])
@pytest.mark.parametrize(("left", "right", "answer"), [(_A, _B, "8.36 m^2."), (_B, _A, "-8.36 m^2.")])
def test_order_of_operands_is_independent_of_the_order_of_the_facts(facts, left, right, answer):
    _check(facts, f"What is the difference between the squares of {left} and {right}?", answer)


@pytest.mark.parametrize(("question", "answer"), [
    (_SUM, "3.8 m."),
    (f"What is the arithmetic mean of {_A} and {_B}?", "1.9 m."),
    (f"What is the product of {_A} and {_B}?", "2.4 m^2."),
    (f"What is the ratio of {_A} to {_B}?", "3.75."),
    (f"What is the reciprocal of the reciprocal of {_B}?", "0.8 m."),
    (f"What is the ratio of {_A} to the ratio of {_A} to {_B}?", "0.8 m."),
    ("What is the sum of the reciprocals of the lengths of the copper rod and the oak rod?", "19/12 m^-1."),
    (f"What is the square of {_B}?", "0.64 m^2."),
    (f"What is the quotient of {_A} and {_A}?", "1."),
    (f"What is the difference between {_B} and {_B}?", "0 m."),
    ("What is the sum of the copper rod's length and the oak rod's length?", "3.8 m."),
    ("What is the difference between the squares of the lengths of the copper rod and the oak rod?", "8.36 m^2."),
    (f"What is {_A} plus {_B}?", "3.8 m."),
    (f"What is {_A} divided by {_B}?", "3.75."),
    (f"What is {_A} times {_B}?", "2.4 m^2."),
    (f"What is {_A} minus {_B}?", "2.2 m."),
])
def test_named_operands_reach_the_existing_mathematical_operations(question, answer):
    _check(_RODS, question, answer)


def test_the_same_holder_can_supply_two_properties():
    _check("The smooth plank is 2 meters long and 70 centimeters wide. ",
           "What is the product of the length of the smooth plank and the width of the smooth plank?", "1.4 m^2.")


def test_direct_questions_still_use_the_original_unit_even_when_the_holder_names_an_operation():
    _check("The square is 32 centimeters long. ", "What is the length of the square?", "32 centimeters.")
    _check(_RODS, f"What is {_A}?", "3 meters.")


def test_a_derived_quantity_keeps_its_equations_and_role():
    _check("The red rope is 25 centimeters longer than the blue rope. The blue rope is 2 meters long. ",
           "What is the quotient of the red rope’s length and the blue rope’s length?", "1.125.")


def test_dividing_across_dimensions_and_adding_mixed_scales():
    _check("The copper rod is 3 meters long. The short film is 28 minutes long. ",
           f"What is the ratio of {_A} to the duration of the short film?", "1/560 m s^-1.")
    _check("The grey bag weighs 2 kilograms. The green bag weighs 750 grams. ",
           "What is the mean of the weight of the grey bag and the weight of the green bag?", "1.375 kg.")


@pytest.mark.parametrize("request_text", [
    _RODS + _SUM.replace("copper rod", "rod"),
    _RODS + _SUM.replace("copper rod", "tin rod"),
    _RODS + _SUM.replace("length of the copper rod", "width of the copper rod"),
    _RODS + _SUM.replace("sum", "weighted mean"),
    _RODS + _SUM.replace("sum", "estimated sum"),
    _RODS + _SUM.replace("the sum", "not the sum"),
    _RODS + _SUM.replace("?", " in feet?"),
    _RODS + _SUM.replace("?", " and the cost?"),
    _RODS + "What is the sum of the lengths of the copper rod or the oak rod?",
    _RODS + "What is the sum of the lengths of the copper rod and the rod?",
    _RODS + "What is the sum of the lengths of the copper rod, the oak rod and the iron rod?",
    _RODS + _SUM + " Assume the first value was approximate.",
    _RODS + "One measurement is approximate. " + _SUM,
    _RODS.replace("3 meters", "about 3 meters") + _SUM,
    _RODS.replace("3 meters", "not 3 meters") + _SUM,
    _RODS.replace("3 meters", "3 kilograms") + _SUM,
    _RODS + "The copper rod is 4 meters long. " + _SUM,
    _RODS.replace("3 meters", "0 meters") + f"What is the quotient of {_A} and {_A}?",
    _RODS.replace("3 meters", "0 meters") + f"What is the quotient of {_B} and {_A}?",
    "The oak rod is 0 centimeters long. " + f"What is the reciprocal of the reciprocal of {_B}?",
    "The copper rod is 3 meters long. The oak rod is 0 centimeters long. "
    f"What is the ratio of {_A} to the ratio of {_A} to {_B}?",
    _RODS + f"What is the sum of {_A} and the square of {_B}?",
    "The copper rod is 3 meters long. The short film is 28 minutes long. "
    f"What is the sum of {_A} and the duration of the short film?",
    "The copper rod is 3 meters long. The short film is 28 minutes long. "
    f"What is the sum of {_A} and the length of the short film?",
    "The red rope is 250 centimeters shorter than the blue rope. The blue rope is 2 meters long. "
    "What is the sum of the red rope’s length and the blue rope’s length?",
])
def test_uncertain_unsafe_and_incomplete_claims_remain_open(request_text):
    assert asked_of_amounts(request_text) is None


def test_the_verified_measurement_reaches_the_public_reply():
    request = _RODS + f"What is the difference between the squares of {_A} and {_B}?"
    parts = settled_parts(request)
    assert [part.producer for part in parts] == [AMOUNTS.producer]
    assert asks_nothing_else(request, parts)
