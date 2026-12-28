"""Use exact interval arithmetic to summarize large finite domains."""
from random import Random

import sympy as sp

from core.reasoning.integer_region import RemainderTest, integers_in_region, restrict_progression


def test_summary_matches_independent_enumeration_with_gaps_and_residue():
    rng = Random(3984)
    for _ in range(72):
        a, b, c, d = sorted(rng.sample(range(-40, 44), 4))
        step, residue = rng.randrange(1, 12), rng.randrange(-25, 26)
        domain = sp.Union(sp.Interval.Ropen(a, b), sp.Interval.Lopen(c, d))
        counted = integers_in_region(domain, step=step, residue=residue)
        expected = [n for n in range(a, d + 1) if (a <= n < b or c < n <= d) and (n-residue) % step == 0]
        assert counted.count == len(expected)
        assert counted.total == sum(expected)
        assert [counted.value_at(index) for index in range(counted.count)] == expected


def test_very_large_bounds_and_irrational_endpoints_use_closed_form():
    size = 10**30
    counted = integers_in_region(sp.Interval.open(sp.sqrt(2), size))
    assert counted.count == size - 2
    assert counted.total == (size - 1)*size//2 - 1
    assert counted.value_at(0) == 2
    assert counted.value_at(counted.count - 1) == size - 1
    assert integers_in_region(sp.S.Reals) is None


def test_intersecting_affine_restrictions_matches_all_points_in_a_signed_interval():
    rng = Random(7301)
    region = sp.Interval(-123, 137)
    for _ in range(240):
        restrictions = [(rng.randrange(-11, 12), rng.randrange(-20, 21), rng.randrange(1, 15))
                        for _ in range(rng.randrange(1, 6))]
        expected = [x for x in range(-123, 138)
                    if all((coefficient*x - target) % modulus == 0 for coefficient, target, modulus in restrictions)]
        for order in (restrictions, reversed(restrictions)):
            progression = (0, 1)
            for condition in order:
                progression = restrict_progression(*progression, *condition)
                if progression is None:
                    break
            if progression is None:
                assert not expected
            else:
                residue, step = progression
                summary = integers_in_region(region, residue=residue, step=step)
                assert summary.count == len(expected)
                assert summary.total == sum(expected)
                assert [summary.value_at(i) for i in range(summary.count)] == expected


def test_remainder_condition_keeps_the_coordinate_and_declines_unsupported_expressions():
    x, y = sp.symbols("x y")
    test = RemainderTest(7 - 2*x, 3, 6)
    assert test.affine_in(x) == (-2, 7)
    assert test({x: 2}) and not test({x: 3})
    for unsupported in (x / 2, x + y, x**2, sp.sin(x), (x + 1)**100000):
        assert RemainderTest(unsupported, 0, 4).affine_in(x) is None
