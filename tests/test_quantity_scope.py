"""Distinguish an operation's inputs from separate things the speaker asks for."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question, expected", [
    ("What is the sum of the product of 4 and 5 and the product of 9 and 6?", "74"),
    ("What is the product of the sum of 4 and 7 and the difference between 9 and 6?", "33"),
    ("What is the sum of the product of $x$ and 3 and the product of $y$ and 4 if $x=2$ and $y=3$?", "18"),
    ("What are the square of 5, the cube of 2, and the reciprocal of 7?", r"25, 8, \frac{1}{7}"),
    ("Let $n=8$. Find its square, its cube and its reciprocal.", r"64, 512, \frac{1}{8}"),
    ("If $a=5$ and $b=7$, what is their product? And if $a=3$ and $b=11$?", "1. 35\n2. 33"),
    ("If $x=7$, what is its cube? And its square?", "1. 343\n2. 49"),
    ("What is the sum of 7 and 7? Their product?", "1. 14\n2. 49"),
    ("What is the sum of 4 and 5? The product of 2 and 3? Their difference?", "1. 9\n2. 6\n3. -1"),
    ("What is the product of 4 and 5, and their sum?", "20, 9"),
    ("What is the sum of the positive factors of 1?", "1"),
    ("What is the sum of the squares of the roots of $x^2-4=0$?", "8"),
    ("What is the sum of 4, 7 and 3?", "14"),
])
def test_question_scope_and_references_survive_worker_transport(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("question", [
    "What is the sum of 4 and 7 and the product of 9 and 6?",
    "If $p+q=9$, what is their sum?",
    "What are the square of 2 and the reciprocal of 0?",
    "What is the product of 5?",
    "What is the square of 7 and the cube of?",
    "What is the square of 7 and the cube of 3 and email it?",
    "If $x=3$, what are the square of $x$ and the cube of $y$?",
    "If $x=7$, what is their product?",
])
def test_no_split_when_incomplete_or_ambiguous(question):
    reading = asked_in_numbers(words_of(question), question)
    assert not reading or not come_to(reading)


def test_argument_grouping_moves_with_the_operator():
    rng = Random(921)
    for _ in range(10):
        a, b, c, d = rng.sample(range(2, 93), 4)
        for inner, outer, expected in [
            ("sum", "product", (a+b)*(c+d)),
            ("product", "sum", a*b + c*d),
        ]:
            question = f"What is the {outer} of the {inner} of {a} and {b} and the {inner} of {c} and {d}?"
            reading = asked_in_numbers(words_of(question), question)
            assert reading and come_to(reading)[0] == str(expected)
