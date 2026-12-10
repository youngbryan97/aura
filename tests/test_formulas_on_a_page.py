"""What a page says is worked out, and how (core/reasoning/formulas_on_a_page.py): its formulas, what their letters stand
for, and the worked examples that bear each one out. The pages here are written for the test."""
from __future__ import annotations

from core.reasoning.formulas_on_a_page import read_page

TRAPEZOID = """Area of a trapezoid
a = top side
b = bottom side
h = height
A = (a + b) × h / 2
Example: A = (a + b) × h / 2 = (4 + 6) × 3 / 2 = 15 cm²
"""

LOAN = r"""The present value of a series of payments is
\[ \mathit{PV}=\dfrac{\mathit{PMT}}{i}\left[1-\dfrac{1}{(1+i)^n}\right] \]
where
PV = present value
PMT = payment each period
i = interest rate per period
n = number of periods
Say you pay 250 a month for 48 months at 0.5% a month:
PMT = 250
n = 48
i = 0.005
PV = $10,645.08
"""


def test_a_formula_its_letters_and_a_worked_example_in_the_same_chain_are_read():
    page = read_page(TRAPEZOID, "a.example")
    area = next(f for f in page.formulas if f.target.name == "A" and f.inputs == ["a", "b", "h"])
    assert area.shown and area.shown[0][1] == 15.0, "(4 + 6) × 3 / 2 is written as the formula is, and comes to 15"
    assert page.meanings == {"a": "top side", "b": "bottom side", "h": "height"}


def test_a_worked_example_given_line_by_line_bears_out_the_formula_it_works():
    page = read_page(LOAN, "b.example")
    pv = next(f for f in page.formulas if f.target.name == "PV")
    assert pv.inputs == ["PMT", "i", "n"]
    assert pv.shown and abs(pv.shown[0][1] - 10645.08) < 0.01
    assert page.meanings["i"] == "interest rate per period"


def test_a_formula_that_comes_to_none_of_the_answers_is_not_borne_out():
    page = read_page(LOAN.replace("PV = $10,645.08", "PV = $9,000.00"), "b.example")
    assert not any(f.shown for f in page.formulas if f.target.name == "PV")


def test_a_page_with_no_formula_gives_none():
    page = read_page("How much you pay depends on many things, so ask a lender.", "c.example")
    assert page.formulas == [] and page.meanings == {}


def test_what_a_letter_is_said_to_equal_in_words_is_what_it_stands_for():
    from core.reasoning.formulas_on_a_page import said_in_words

    said = said_in_words("Use the formula V = 4/3 pi r^3, where V = volume of the sphere.", {"V", "r"})
    assert said["V"] == "volume of the sphere"
