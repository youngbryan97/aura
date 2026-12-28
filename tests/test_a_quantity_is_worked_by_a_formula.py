"""A question that gives quantities and asks for another is worked out by one of her reviewed formulas.

The formulas were in core/reasoning/computational_models.py with their units and references, and until 27 December 2026 no
question reached them. Her entailment reader is stood in for here by one that knows words only, so these tests say what the units
and the grammar settle. What the reader itself makes of a question was measured apart (see the commit).
"""
from __future__ import annotations

import pytest

from core.engineering.units import dimension_of, parse_quantity
from core.reasoning.worked_by_a_formula import (
    quantities_given,
    reviewed_relations,
    worked_by_a_formula,
)


def by_its_words(question: str, hypotheses: list[str]) -> list[float]:
    asked = question.lower()
    return [0.99 if one.removeprefix("The question asks for the ").rstrip(".") in asked else 0.01 for one in hypotheses]


@pytest.mark.parametrize(("said", "amount"), [
    ("What is the kinetic energy of a 0.2 kg stone thrown at 10 m/s?", "10 J"),
    ("A sled of 40 kg slides at 6 m/s. Calculate its kinetic energy.", "720 J"),
    ("What is the resistance of a lamp that draws 0.5 A from a 9 V battery?", "18 ohm"),
    ("What is the density of a 5 kg block with a volume of 0.002 m³?", "2500 kg/m^3"),
    ("What is the pressure of 3 mol of an ideal gas at 400 K in a 0.1 m^3 tank?", "99773.6 Pa"),
    ("What is the mechanical work of a 500 newton force over 4 meters, in kJ?", "2 kJ"),
])
def test_one_formula_works_out_what_is_asked(said, amount):
    came = worked_by_a_formula(said, by_its_words)
    assert came is not None and came.amount == amount
    assert came.where.startswith("https://") and came.scope.startswith("Worked out by ")


@pytest.mark.parametrize("said", [
    "What is the momentum of a 2 kg cart that moves at 3 m/s?",  # measured by no formula she has, though an energy fits
    "A 5 N force acts at right angles to a 2 m lever arm. What is the torque?",  # measured as work is, and not work
    "What is the kinetic energy of a 2 kg cart that moves at 3 m/s for 10 s?",  # a quantity that nothing uses
    "What is the final concentration when 50 mL of 6 mol/L acid is diluted to 300 mL?",  # which volume is which is not said
    "What is the kinetic energy of a cart that moves at 3 m/s?",
    "I ran 5 km in 30 min. What should I eat?",
    "What is the kinetic energy of a 2 kg cart at 3 m/s, and what is the density of a 5 kg block of 0.002 m^3?",
])
def test_nothing_is_worked_out_where_no_formula_is_the_one(said):
    assert worked_by_a_formula(said, by_its_words) is None


def test_the_reader_has_to_be_sure_and_may_be_missing():
    said = "How far does a 40 N force push a cart if it does 200 J of work?"
    assert worked_by_a_formula(said, lambda question, hypotheses: [0.4] * len(hypotheses)) is None
    assert worked_by_a_formula(said, lambda question, hypotheses: None) is None
    assert worked_by_a_formula(said, lambda question, hypotheses: [0.99] * len(hypotheses)).amount == "5 m"


def test_the_option_that_says_it_is_named():
    said = "What is the pressure when a force of 600 N acts on 0.03 m^2?\n(A) 18 Pa\n(B) 2000 Pa\n(C) 20000 Pa\n(D) 200 kPa"
    assert worked_by_a_formula(said, by_its_words).answer == "The pressure is 20000 Pa. That is option (C)."
    assert worked_by_a_formula(said.replace("20000", "21000"), by_its_words) is None


def test_units_are_read_as_people_write_them():
    given = quantities_given("It holds 2 liters at 3 kilograms per cubic meter, 5 m in 4 s, 9.8 m/s², 0.001 Pa s and 6.0 x 10^3 J.")
    assert [(one.written, one.measures) for one in given] == [
        ("2 liters", dimension_of("L")), ("3 kilograms per cubic meter", dimension_of("kg/m^3")), ("5 m", dimension_of("m")),
        ("4 s", dimension_of("s")), ("9.8 m/s²", dimension_of("m/s^2")), ("0.001 Pa s", dimension_of("Pa s")),
        ("6.0 x 10^3 J", dimension_of("J"))]
    assert given[-1].value == 6000


def test_a_raised_figure_is_a_power():
    assert dimension_of("m/s²") == dimension_of("m/s^2") and dimension_of("cm³") == dimension_of("cm^3")
    assert parse_quantity("2 cm³").value == pytest.approx(2e-6)


def test_each_formula_turned_round_gives_back_what_it_was_given():
    import sympy as sp

    relations = reviewed_relations()
    straight = {one.about: one for one in relations if one.target == "it"}
    assert len(relations) > 2 * len(straight)
    for one in relations:
        if one.target == "it":
            continue
        point = {name: 1.5 + 0.7 * n for n, name in enumerate(sorted({one.target, *one.inputs} - {"it"}))}
        whole = float(straight[one.about].expression.evalf(subs={sp.Symbol(k): v for k, v in point.items()}))
        back = float(one.expression.evalf(subs={sp.Symbol(k): v for k, v in {**point, "it": whole}.items() if k != one.target}))
        assert back == pytest.approx(point[one.target]), (one.about, one.target)
