"""Check constraint scope, quantified names and integer projections independently."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import (
    binds_to_its_words,
    read_mathematics,
    work_out_mathematics,
)
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.bounded_integer_system import bounded_integer_points
from core.reasoning.numbers_that_fit import Things, Told


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question, result", [
    ("The numbers $j$ and $k$ are such that $j+k=11$. Find $3j+3k$.", "33"),
    ("Real numbers $j$ and $k$ are such that $j+k=11$ and $jk=28$. Find the sum of their squares.", "65"),
    ("Two reals $u$ and $v$ are such that $u+v=9$ and $u^3+v^3=189$. Compute $uv$.", "20"),
    ("If $a$, $b$, and $c$ are positive with $ab=6$, $ac=8$, and $bc=12$, what is $a+b+c$?", "9"),
    ("In the equation $x+y=9$, both $x$ and $y$ are positive integers. "
     "What is the sum of all possible values for $x$?", "36"),
    ("In the equation $1/x+1/y=1/4$, $x$ and $y$ are positive integers. "
     "What is the sum of all possible values of $x$?", "51"),
    ("How many ordered pairs of integers $(x,y)$ satisfy $xy-3x-2y=1$?", "4"),
])
def test_shared_modifier_coordinates_reach_the_whole_request(question, result):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == result


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", [
    "Real numbers $a$ and $b$ are such that $a=3$ and $c=4$. Find $a+c$.",
    "In the equation $u+v=9$, both $u$ and $w$ are positive integers. Find $u+v$.",
    "In the equation $x+y=9$, either $x$ or $y$ is an integer. Find $x+y$.",
    "Suppose $p$ and $q$ are positive with $pq=20$. What is $p+q$?",
    "How many ordered pairs of integers $(x,y)$ satisfy $xy-3x-2y=-6$?",
])
def test_incomplete_binding_and_unbounded_families_stay_open(question):
    parsed = asked_in_numbers(words_of(question), question)
    assert parsed is None or come_to(parsed) is None


def test_signed_product_projection_matches_exhaustive_search():
    # |BC-AD| <= 12, so |x| and |y| <= 14 for these non-degenerate systems.
    x, y = sp.symbols("x y")
    for a, b, c, d in product((-2, 1), (-2, 0, 1), (-1, 0, 2), (-3, 1, 4)):
        if a*d == b*c:
            continue
        relation = sp.Eq(a*x*y + b*x + c*y + d, 0)
        scope = Told(relations=[relation], things={x: Things(x), y: Things(y)})
        points = bounded_integer_points(scope, (y,))
        wanted = {(i, j) for i, j in product(range(-14, 15), repeat=2)
                  if a*i*j + b*i + c*j + d == 0}
        assert points is not None
        assert {(p[x], p[y]) for p in points} == wanted


def test_reciprocal_sum_excludes_common_pole_and_retains_negative_solutions():
    x, y = sp.symbols("x y")
    scope = Told(relations=[sp.Eq(1/x + 1/y, sp.Rational(1, 2))], things={x: Things(x), y: Things(y)})
    points = bounded_integer_points(scope, (x,))
    assert points is not None
    assert {(p[x], p[y]) for p in points} == {(-2, 1), (1, -2), (3, 6), (6, 3), (4, 4)}


def test_zero_product_has_no_divisor_certificate():
    x, y = sp.symbols("x y")
    scope = Told(relations=[sp.Eq((x + 1)*(y - 1), 0)], things={x: Things(x), y: Things(y)})
    assert bounded_integer_points(scope, (x,)) is None


def test_clearing_an_equation_never_discards_an_unrelated_undefined_condition():
    x, y = sp.symbols("x y")
    scope = Told([sp.Eq(x*y, 6), 1/(x-2) > 0], {x: Things(x), y: Things(y)})
    assert bounded_integer_points(scope, (x,)) is None
