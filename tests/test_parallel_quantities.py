"""A shared predicate binds separately to each subject in a series."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question,expected", [
    ("If $x$ is 4 and $y$ 5, what is $x+y$?", "9"),
    ("$a$ equals 4, $b$ 6, and $c$ 9. What is $ab+c$?", "33"),
    ("The sum of two numbers is 12 and their product 32. What is the sum of their squares?", "80"),
    ("The length of a rectangle is 10 and its width 4. What is its perimeter?", "28"),
    ("Let $m$ and $n$ be 4 and 7, respectively. What is $m-n$?", "-3"),
    ("Let $m$ denote four, $n$ six. Find their product.", "24"),
    ("Let $x$ be 2, $y$ 3 and $z$ 4. Find $xyz$.", "24"),
    ("What is $xy$ if $x$ is 7 and $y$ 6?", "42"),
    ("Let $a,b$ be integers. Their sum is 8 and their difference 2. Find $ab$.", "15"),
    ("If $x$ is 2, $y$ 5 and $z$ 7, what is their sum?", "14"),
    ("Let $x$ be a real number and $y$ an integer. If $x=3$ and $y=5$, find $x+y$.", "8"),
    ("The sum of two numbers is twenty, their difference six. Find the two numbers.", "13, 7"),
    ("Let $u$ denote 5, $v$ 9. Compute $uv$.", "45"),
])
def test_shared_predicate_survives_source_replay(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_reversing_the_order_of_mentions_preserves_the_equations():
    rng = Random(71431)
    for _ in range(12):
        x, y, z = rng.sample("bcmnuvwxy", 3)
        a, b, c = rng.sample(range(1, 99), 3)
        target = f"{x}^2+2{y}-{z}"
        for statement in (f"If ${x}$ is {a}, ${y}$ {b} and ${z}$ {c}",
                          f"If ${z}$ is {c} and ${x}$ {a} and ${y}$ {b}"):
            question = f"{statement}, what is ${target}$?"
            reading = asked_in_numbers(words_of(question), question)
            assert reading
            for way in reading.ways:
                assert len(way.relations) == 3
                assert {str(row.lhs): int(row.rhs) for row in way.relations} == {x: a, y: b, z: c}
            assert come_to(reading)[0] == str(a*a + 2*b - c)


@pytest.mark.parametrize("question", [
    "If $x$ is twice 3 and $y$ 4, what is $x+y$?",
    "If $x$ is not 3 and $y$ 4, what is $y$?",
    "If $x$ is greater than 3 and $y$ 4, what is $y$?",
    "If $x$ is 3 or $y$ 4, what is $x+y$?",
    "Let $a$ and $b$ be 3 and 4 and 5 respectively. What is $a+b$?",
    "If $a$ is 2, $b$ 3 and $a$ 5, what is $b$?",
    "Let $a$ be 4, $b$ 5 and send it. What is $ab$?",
    "Let $x$ be a real number and $y$ an integer. If $x=3$ and $y=1/2$, find $x+y$.",
    "If $x$ is 5 and $y$, what is $x$?",
    "If $x$ is 5 and $y$ 7, find $x+y$ and delete that.",
])
def test_no_partial_premise_or_implicit_change_in_relation(question):
    reading = asked_in_numbers(words_of(question), question)
    assert not reading or not come_to(reading)
