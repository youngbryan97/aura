"""Exact integer optimization across bounded and unbounded feasible regions."""
from random import Random

import sympy as sp

from core.reasoning.integer_polynomial_extreme import polynomial_extreme

x = sp.Symbol("x")


def test_large_regions_require_only_their_endpoints_and_stationary_points():
    pivot = 10**24
    value = 19 - (2*x - (2*pivot+1))**2
    maximum = polynomial_extreme(value, x, (x > 6,), greatest=True)
    assert maximum and maximum.point == pivot and maximum.value == 18
    assert polynomial_extreme(value, x, (x > 6,), greatest=False) is None


def test_conditions_leave_holes_and_open_ends():
    feasible = sp.Or(sp.And(x > -7, x <= 1), sp.And(x >= 10, x < 20))
    value = (x - 6)**2
    minimum = polynomial_extreme(value, x, (feasible,), greatest=False)
    assert minimum and minimum.point == 10 and minimum.value == 16
    assert polynomial_extreme(value, x, (x > 1, x < 2), greatest=False) is None


def test_extreme_agrees_with_enumeration_on_unseen_quadratics_and_domains():
    rng = Random(20261227)
    for _ in range(48):
        lo, h1, h2, hi = sorted(rng.sample(range(-21, 30), 4))
        p, q, r = rng.sample(range(-8, 9), 3)
        value = p*x*x + q*x + r
        if not value.free_symbols:
            continue
        condition = (x >= lo, sp.Or(x <= h1, x >= h2), x < hi)
        scores = {n:p*n*n + q*n + r for n in range(lo, hi) if n <= h1 or n >= h2}
        for greatest in (False, True):
            worked = polynomial_extreme(value, x, condition, greatest=greatest)
            assert worked and worked.value == (max if greatest else min)(scores.values())
            assert scores[worked.point] == worked.value
