"""The numeric phrase grammar composes the same operations as written notation."""
from fractions import Fraction
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def evaluated(text):
    read = asked_in_numbers(words_of(text), text)
    result = read and come_to(read)
    return result and result[0]


@pytest.mark.parametrize("words,expected", [
    ("3 plus 4 times 5", "23"),
    ("3 plus 4 squared", "19"),
    ("10 minus 12 divided by 4", "7"),
    ("$3$ plus $4$ times $5$", "23"),
    ("9 minus 3 minus 1", "5"),
    ("5 times 4 plus 3 times 2", "26"),
    ("3 divided by 4 times 8", "6"),
    ("12 divided by 3 divided by 2", "2"),
    ("3 multiplied by 4 plus 7", "19"),
    ("twice 5 squared", "50"),
    ("20 percent of 15 plus 10", "13"),
    ("2 raised to the power of 3 plus 4", "12"),
    ("3 more than twice 7", "17"),
    ("2 times (4 plus 3)", "14"),
    ("two plus three times four", "14"),
    ("2 raised to (3 plus 4)", "128"),
    ("(9 divided by 3) plus 2 cubed", "11"),
    ("2 raised to 3 raised to 2", "512"),
])
def test_precedence_and_explicit_groups(words, expected):
    text = f"What is {words}?"
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_swapping_only_group_boundaries_changes_the_arithmetic():
    rng = Random(629538)
    for _ in range(10):
        a, b, c = rng.sample(range(2, 60), 3)
        plain = f"Find {a} plus {b} times {c}."
        grouped = f"Find ({a} plus {b}) multiplied by {c}."
        assert evaluated(plain) == str(a + b*c)
        assert evaluated(grouped) == str((a+b)*c)
        # Choose a numerator divisible by both denominators. Python's
        # rational arithmetic checks the association independently.
        n = a*b*c
        assert evaluated(f"Find {n} divided by {b} divided by {c}.") == str(Fraction(n, b) / c)


@pytest.mark.parametrize("text,expected", [
    ("If $x=4$, what is 2 times $x$ squared?", "32"),
    ("If $x=5$, what is 2 times ($x$ minus 2) squared?", "18"),
    ("If $x=0$, what is $x$ divided by $x$ plus 3?", None),
    ("If $x=2$, what is 5 divided by ($x$ minus 2) times 0?", None),
    ("If $x=0$, what is $x$ raised to ($x$ minus 1)?", None),
    ("What is 5 plus 2 divided by 0?", None),
    ("What is 2 times (4 plus 3?", None),
    ("What is 3 plus 4 and close the window?", None),
    ("What is the square of 3 plus 4?", None),
    ("What is the sum of 1 and 2 times 3?", None),
])
def test_symbol_binding_undefinedness_and_ambiguity(text, expected):
    assert evaluated(text) == expected


@pytest.mark.parametrize(("operand", "expected"), [
    ("$28d$", None),
    (r"$28\cdot d$", "9"),
    ("the three-digit number $28d$", "8"),
])
def test_a_declared_digit_does_not_silently_choose_a_notation(operand, expected):
    text = f"What is the largest digit $d$ for which {operand} is divisible by 6?"
    assert evaluated(text) == expected
