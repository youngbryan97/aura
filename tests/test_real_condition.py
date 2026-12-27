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


def test_piecewise_range_and_domain_use_the_first_case_that_applies():
    from core.reasoning.piecewise_image import piecewise_image

    (form,) = read_tex(r"\begin{cases} 5 & x<2 \\ x+1 & x<4 \end{cases}").statements
    checked = piecewise_image(form, x)
    assert checked and checked.domain == sp.Interval.open(-sp.oo, 4)
    assert checked.image == sp.Interval(3, 5)
    for n in range(-8, 8):
        assert (form.subs(x, n) is not sp.nan) == bool(checked.domain.contains(n))
        if n < 4:
            assert checked.image.contains(form.subs(x, n)) is sp.true


def test_piecewise_image_preserves_unattained_endpoints_and_a_default_value():
    from core.reasoning.piecewise_image import piecewise_image

    (form,) = read_tex(r"\begin{cases} x^2 & \text{if } -2<x<2 \\ 8 & \text{otherwise} \end{cases}").statements
    checked = piecewise_image(form, x)
    assert checked and checked.domain == sp.S.Reals
    assert checked.image == sp.Union(sp.Interval.Ropen(0, 4), sp.FiniteSet(8))
    for source in (
        r"\begin{cases} \frac{x-1}{x-1} & x<0 \\ 1 & \text{otherwise} \end{cases}",
        r"\begin{cases} 1 & \text{otherwise} \\ 3 & x>0 \end{cases}",
        r"\begin{cases} 1 & x<0 \\ 3 & x>0 \end{pmatrix}",
        r"\begin{cases} 1 & x \\ 2 & x>0 \end{cases}",
    ):
        with pytest.raises(NotReadError):
            read_tex(source)
