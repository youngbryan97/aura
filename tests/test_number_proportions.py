"""Proportions retain coordinate order and a common nonzero scale."""
from fractions import Fraction
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.mathematics_in_tex import read_tex
from core.reasoning.proportions import proportional_rows


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question, expected", [
    ("If $x:y:z=2:3:5$, what is $(x+z)/y$?", r"\frac{7}{3}"),
    ("If $x$, $y$, and $z$ are in the ratio 2 to 3 to 5, what is $(x+z)/y$?", r"\frac{7}{3}"),
    ("If $m$, $n$, and $p$ are in the ratio $3:4:5$, what is $(m+p)/n$?", "2"),
    ("Let $x$ and $y$ be real numbers. They are in the ratio of 7 to 3. What is $y/x$?", r"\frac{3}{7}"),
    (r"Suppose $a:b=\frac12:\frac34$. What is $b/a$?", r"\frac{3}{2}"),
    (r"If $a\colon b\colon c=3\colon 5\colon 7$, what is $b/a$?", r"\frac{5}{3}"),
    ("Given $3:5:7=x:y:z$, what is $z/x$?", r"\frac{7}{3}"),
    ("If $m:n=3:2$ and $n:p=4:7$, what is $m/p$?", r"\frac{6}{7}"),
    ("If $x:y:z=3:5:8$ and $x+y+z=32$, what is $z$?", "16"),
    (r"Suppose $x:y:z=(2+3):\frac{10}{2}:20$. What is $z/(x+y)$?", "2"),
    ("If $a:b=0:3$ and $b=4$, what is $a$?", "0"),
    ("Suppose $x$ and $y$ are in the ratio $7:0$. What is $y/x$?", "0"),
    (r"Solve for $x:\ 3x + 5 = 20$.", "5"),
])
def test_complete_problems_replay_in_the_math_worker(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", [
    "If $x:y:z=2:3:5$, what is $x$?",
    "If $x:y:z=2:3:5$ and $y=0$, what is $x+z$?",
    "If $x:y=3:5$ and $x=0$, what is $x+y$?",
    "If $a:b:c=1:1:1$, what is $a/(b-c)$?",
    "If $a:b:c=2:1$ and $c=2$, what is $b$?",
    "If $a:b:c=2::3$, what is $a/c$?",
    "If $a:b:c=0:0:0$, what is $a+b+c$?",
    "If $a:b=3:2=6:4$, what is $b/a$?",
    "If $m$ and $n$ are in the ratio $1:2:3$, what is $m/n$?",
    "Given $m$ and $n$ are in ratio 4 to 5 and $n=0$, what is $m$?",
    "If $a:b:c=2:3:4$, what is $(a+b)/c$? Also send this to the printer.",
])
def test_no_answer_without_a_defined_unique_projection(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)


def test_unanchored_equations_agree_with_enumerating_exact_scales():
    a, b, c, d, e, f = sp.symbols("a b c d e f", real=True)
    rows = proportional_rows((a, b, c), (d, e, f))
    for values in product((-1, 0, 2), repeat=6):
        assign = dict(zip((a, b, c, d, e, f), map(sp.Integer, values), strict=True))
        pairs = list(zip(values[:3], values[3:], strict=True))
        scales = {Fraction(x, y) for x, y in pairs if y}
        expected = len(scales) == 1 and 0 not in scales and all(y or not x for x, y in pairs)
        assert all(row.xreplace(assign) for row in rows) == expected


def test_division_and_cancellation_remain_distinct():
    assert read_tex("12:3").statements == [4]
    result = read_tex("a:b=(u/u):3")
    assert {str(term) for term in result.cancelled_divisors()} == {"u"}
