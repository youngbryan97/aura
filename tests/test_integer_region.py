"""Use exact interval arithmetic to summarize large finite domains."""
from random import Random

import sympy as sp

from core.reasoning.integer_region import integers_in_region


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
