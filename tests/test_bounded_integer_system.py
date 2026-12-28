"""Finite conclusions from exact bounds, with an independent enumeration oracle."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.bounded_integer_system import bounded_integer_points
from core.reasoning.numbers_that_fit import FURTHEST, Things, Told, _span, solutions


def test_affine_constraints_bound_all_axes_before_nonlinear_search():
    x, y, z = sp.symbols("x y z")
    indices = x, y, z
    domains = {letter: Things(letter, low=1) for letter in indices}
    for total in (7, 10, 16, 19):
        for threshold in (4, 9, 17):
            relations = [sp.Eq(x + 2*y + z, total), x + z < threshold, z >= y, x*z <= 24]
            actual = {tuple(point[letter] for letter in indices) for point in bounded_integer_points(Told(relations, domains), (z,))}
            expected = {(a,b,c) for a,b,c in product(range(1,total), repeat=3)
                        if a+2*b+c==total and a+c<threshold and c>=b and a*c<=24}
            assert actual == expected


def test_elimination_respects_linked_tests_and_divisibility():
    x, y, z = sp.symbols("x y z")
    domains = {x: Things(x, low=0, every=2), y: Things(y, low=1), z: Things(z, low=1)}
    system = Told([sp.Eq(3*x + y, 21), sp.Eq(y + z, 23)], domains, [(frozenset({x, z}), lambda point: point[x]*point[z] < 38)])
    assert {tuple(point[key] for key in (x,y,z)) for point in solutions(system, (y,))} == {(0,21,2),(2,15,8)}


def test_unknown_or_budgets_are_not_proof_of_absence():
    x, y = sp.symbols("x y")
    domains = {x: Things(x, low=0), y: Things(y, low=0)}
    assert bounded_integer_points(Told([x-y > 0], domains), (x,)) is None
    assert bounded_integer_points(Told([sp.Eq(x+y, 2**200)], domains), (x,)) is None
    assert _span(Told([sp.Eq(x+y, 4*FURTHEST)], domains), x) is None
    assert _span(Told([sp.Eq(x+y, 11)], domains), x) == (0, 11)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text, expected", [
    ("Three positive integers average 11 and have a product of 1320. What is their sum?", "33"),
    ("Let $x,y,z$ be positive integers with sum 8. Suppose $x<y<z$ and $xyz=12$. Find $z$.", "4"),
    ("Let $a,b,c$ be positive integers with sum 10. Suppose $ab=6$ and $a<b<c$. Find $c$.", "5"),
    (r"Let $x,y$ be positive integers with sum 3. Find $\frac{x-y}{x-y}$.", "1"),
    (r"Let $x,y$ be positive integers with sum 5 and product 6. What is their geometric mean?", r"\sqrt{6}"),
    (r"Let $x\in\mathbb{Z}$ and $-1<x<2$. Find $\frac{x-2}{x-2}$.", "1"),
])
def test_coupled_bounds_reach_the_native_math_reader(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
def test_one_undefined_integer_assignment_prevents_cancellation():
    text = r"Let $x,y$ be positive integers with sum 4. Find $\frac{x-y}{x-y}$."
    reading = asked_in_numbers(words_of(text), text)
    assert reading and come_to(reading) is None
