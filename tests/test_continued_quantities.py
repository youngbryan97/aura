"""A missing constituent has to come from the preceding mathematical question."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def answer(text):
    packet = read_mathematics(text)
    if packet is None:
        return None
    assert binds_to_its_words(packet)
    try:
        return work_out_mathematics(packet)[1]
    except ValueError:
        return None


@pytest.mark.parametrize("text, values", [
    ("If $x=2$, what is $x^3$? And if $x=4$? What if $x=-3$?", (8, 64, -27)),
    ("What is $2x$ if $x=5$? What if $x=9$?", (10, 18)),
    ("Let $y=3$. If $x=4$, what is $x+y$? And if $x=9$?", (7, 12)),
    ("What is the sum of $x$ and 7 when $x=8$? And when $x=3$?", (15, 10)),
    ("What is the sum of 9 and 5? The product? And of 8 and 7?", (14, 45, 56)),
    ("Let $p=3$ and $q=4$. What is their sum? Their product?", (7, 12)),
    ("What is the difference between 15 and 4? And between 9 and 6?", (11, 3)),
    ("What is the remainder when 19 is divided by 5? And when 21 is divided by 5?", (4, 1)),
    ("What is the area of a circle of radius 5? Its circumference?", (r"25 \pi", r"10 \pi")),
    ("The sum of two consecutive even integers is 46. What is the smaller number? The larger?", (22, 24)),
    ("What is $3+4$? $4+8$?", (7, 12)),
    ("If $x=2$, what is $x^2/x$? If $x=4$?", (2, 4)),
])
def test_only_the_new_constituent_changes(text, values):
    assert answer(text) == "\n".join(f"{i}. {value}" for i, value in enumerate(values, 1))


@pytest.mark.parametrize("text", [
    "What is $x^2$ if $x=5$? What if $y=9$?",
    "If $x=2$, what is $x^2/x$? And if $x=0$?",
    "If $x=2$, what is $x^2$? What if $x^2=16$ and $x=3$?",
    "If $x=2$, what is $x$? What if $x^2=9$?",
    "If $x=2$, what is $x$? What if $x=3$ and $y=4$?",
    "Let $x=2$. What is $x$? What if $x=7$?",
    "What is the sum of 3 and 5? And the product of?",
    "What is the sum of 3 and 5? And the product of 2 and 3 in a poem?",
    "What is the sum of 3 and 5? And delete that?",
    "What is the sum of 3 and 5? And not the product?",
    "What is the sum of 3 and 5? Of 2 and 6 and send an email?",
    "What is the product of 3 and 5? 16?",
    "The product?",
])
def test_an_incomplete_or_conflicting_question_never_returns_a_partial_answer(text):
    assert answer(text) is None


def test_changing_the_binding_matches_independent_evaluation():
    rng = Random(27297)
    for _ in range(12):
        symbol = rng.choice("abmnxy")
        first, second, third = rng.sample(range(1, 18), 3)
        a, b = rng.sample(range(2, 12), 2)
        expression = f"{a}{symbol}^2-{b}"
        prompt = (f"If ${symbol}={first}$, what is ${expression}$? "
                  f"And if ${symbol}={second}$? What if ${symbol}={third}$?")
        assert answer(prompt) == "\n".join(
            f"{i}. {a*x*x-b}" for i, x in enumerate((first, second, third), 1))
