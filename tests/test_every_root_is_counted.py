"""The roots of an equation are all of its roots, the ones that are not real among them, and what a letter is stays a real number."""
import random

import pytest
import sympy as sp

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.numbers_that_fit import _so
from core.reasoning.over_every_root import over_every_root

x = sp.Symbol("x")


def _said(text: str) -> str | None:
    read = asked_in_numbers(words_of(text), text)
    came = come_to(read) if read is not None else None
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ("Solve for $t$: $(t-1)^3 = 27$.", "4"),
    ("What is $t$ if $t^3 = 64$?", "4"),
    ("What are the roots of $t^4 = 81$?", "-3, - 3 i, 3 i, 3"),
    ("Find the real roots of $t^4 = 81$.", "-3, 3"),
    ("Find the positive roots of $t^4 = 81$.", "3"),
    ("What is the greatest root of $t^4 = 81$?", "3"),
    ("Solve $t^4 = 81$. Enter all the solutions, separated by commas.", "-3, - 3 i, 3 i, 3"),
    ("Find the solutions to $3^t = 9$.", "2"),
])
def test_who_asks_for_the_roots_is_given_all_of_them(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("Find the sum of the squares of the roots of $t^3 + 4t + 7 = 0$.", "-8"),
    ("Find the sum of the reciprocals of the roots of $t^3 + 4t + 7 = 0$.", "- \\frac{4}{7}"),
    ("Compute the product of the roots of $t^3 - 6t^2 + 12t + 9 = 0$.", "-9"),
    ("Find the square of the sum of the roots of $t^3 - 5t^2 + 2 = 0$.", "25"),
    ("Find the sum of the real roots of $t^3 - 27 = 0$.", "3"),
])
def test_a_sum_over_the_roots_is_over_all_of_them(asked, said):
    assert _said(asked) == said


def test_the_coefficients_give_what_the_roots_themselves_would():
    draw = random.Random(27)
    for _ in range(40):
        gap = sum(draw.randint(-6, 6) * x**power for power in range(draw.randint(2, 6))) + draw.choice((1, 2, 3)) * x**6
        term = draw.choice((x, x**2, x**9, x**2 - 3 * x + 1, 1 / (x + 20), (x + 1) / (x**2 + 50)))
        came = [over_every_root(name, term, sp.Eq(gap, 0), x) for name in ("sum", "mean", "product")]
        if not sp.Poly(gap, x).is_sqf:
            assert came == [None] * 3
            continue
        at = [term.subs(x, root) for root in sp.Poly(gap, x).nroots(n=60, maxsteps=400)]
        for value, near in zip(came, (sum(at), sum(at) / 6, sp.prod(at)), strict=True):
            assert abs(sp.N(value - near, 40)) < sp.Float(10) ** -20 * (1 + abs(sp.N(value)))


@pytest.mark.parametrize(("term", "equation"), [
    (x, sp.Eq((x - 3) ** 2, 0)),                     # one root twice: once or twice is not said
    (x, sp.Eq(x**2, sp.Symbol("k"))),                # more letters than one
    (x, sp.Eq(2**x, 8)),                             # no polynomial
    (1 / (x - 1), sp.Eq(x**2 - 1, 0)),               # no value at a root
    (sp.sqrt(x), sp.Eq(x**2 - 5 * x + 6, 0)),        # no rational function
])
def test_what_the_coefficients_do_not_settle_is_left(term, equation):
    assert over_every_root("sum", term, equation, x) is None


def test_a_root_not_shown_to_be_one_is_not_taken_for_none():
    root = next(one for one in sp.roots(sp.Poly(x**3 + 4 * x + 7, x)) if not one.is_real)
    assert _so(sp.Eq(root**3 + 4 * root + 7, 0)) is not False
    assert _so(sp.Eq(root**3 + 4 * root + 8, 0)) is False
