"""Check the region and its boundaries independently of the language surface."""
from random import Random

import pytest
import sympy as sp

from core.reasoning.mathematics_in_tex import NotReadError, read_tex
from core.reasoning.real_condition import real_region

x, z = sp.symbols("x z")


def test_symbolic_alternatives_preserve_comparisons_and_grouping():
    (condition,) = read_tex(r"2\le x<5\quad\text{or}\quad x>10").statements
    assert real_region((condition,), x) == sp.Union(sp.Interval.Ropen(2, 5), sp.Interval.open(10, sp.oo))
    with pytest.raises(NotReadError):
        read_tex(r"x=2\text{ or }3")


def test_irrational_endpoints_are_checked_exactly():
    region = real_region((sp.Or(x**2 >= 2, sp.Eq(x, 0)),), x)
    assert region == sp.Union(sp.Interval(-sp.oo, -sp.sqrt(2)), sp.FiniteSet(0), sp.Interval(sp.sqrt(2), sp.oo))


def test_membership_agrees_with_direct_evaluation_across_generated_formulas():
    rng = Random(2663)
    for _ in range(32):
        a, b, c, d = rng.sample(range(-9, 12), 4)
        relation = sp.Or(sp.And((x - a)*(x - b) <= 0, x < c), sp.Eq(x, d))
        given = real_region((relation, x >= a - 1), x)
        assert given is not None
        for number in (sp.Rational(j, 2) for j in range(-24, 29)):
            expected = ((number - a)*(number - b) <= 0 and number < c or number == d) and number >= a - 1
            assert bool(given.contains(number)) == bool(expected)


def test_unresolved_roots_and_nonpolynomial_or_multivariate_conditions_decline():
    assert real_region((x**3 > 2,), x) is None
    assert real_region((sp.sin(x) < 0,), x) is None
    assert real_region((sp.Or(sp.Eq(x, 1), sp.Eq(z, 2)),), x) is None
    assert real_region(((1+(1+x)**12)**12 > 0,), x) is None
