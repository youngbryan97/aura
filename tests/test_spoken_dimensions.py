"""Dimension proofs keep obligations from arithmetic that disappears after reduction."""
import pytest

from core.cognition.mathematics_asked import read_mathematics
from core.cognition.measured_equations import asked_in_units

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("expression", [
    "$x$ plus $y$ minus $y$ plus $v$ times $y$",
    "the sum of $x$ and $y$ minus $y$ plus $v$ times $y$",
    "$x+y-y+v*y$",
    "$x$ plus ($y$ plus $x$ minus $x$) minus $y$ plus $v$ times $y$",
])
def test_units_are_checked_when_an_invalid_sum_later_cancels(expression):
    question = f"Let $x=4$ m. Let $y=5$ s. Let $v=x/y$. What is {expression} in m?"
    assert asked_in_units(question) is None
    assert read_mathematics(question) is None


@pytest.mark.parametrize("question,expected", [
    ("Let $x=4$ m. Let $y=5$ s. Let $v=x/y$. What is $x$ plus $v$ times $y$ in m?", "8 m."),
    ("What is 3 m plus 40 cm times 2 in m?", "19/5 m."),
    ("If $x=4$ m and $y=5$ m, what is $x$ plus $y$ minus $y$ in m?", "4 m."),
    ("If $y=50$ cm and $x=4$ m, what is $x$ plus $y$ minus $y$ in m?", "4 m."),
    ("What is (3 m plus 40 cm) times 2 in cm?", "680 cm."),
])
def test_well_typed_operations_keep_precedence_and_units(question, expected):
    result = asked_in_units(question)
    assert result and result.answers[0][1] == expected
