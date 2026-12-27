"""Check the same normalization with algebra and repeated draws."""
from collections import Counter
from itertools import product
from random import Random

import sympy as sp

from core.cognition.polynomial_projections import expansion, independent_totals
from core.reasoning.coefficient_identity import verifies_coefficients


def test_floor_coefficients_agree_with_an_independent_polynomial_representation():
    rng = Random(8937)
    a, b, c = sp.symbols("alder beech cedar")
    for _ in range(50):
        pieces = (rng.sample(range(-9, 10), 5) for _ in range(2))
        terms = [sp.Rational(w, abs(s) + 1)*a + x*b + y*c + z for w,x,y,z,s in pieces]
        product_of_factors = (terms[0] ** 2 + b**3) * terms[1] ** 3
        computed = expansion(product_of_factors)
        assert computed
        independent = sp.Poly(product_of_factors, *computed.axes, domain=sp.QQ).as_dict()
        assert {p: sp.Rational(coefficient, computed.divisor) for p, coefficient in computed.entries} == independent
        corrupted = dict(computed.entries)
        first = next(iter(corrupted))
        corrupted[first] += 1
        assert not verifies_coefficients(product_of_factors, computed.axes, corrupted, computed.divisor)
        del corrupted[first]
        assert not verifies_coefficients(product_of_factors, computed.axes, corrupted, computed.divisor)
    assert not verifies_coefficients(a**2*b, (a, b), {(1, 2): 1}, 1)


def test_repeated_totals_match_enumeration_with_negative_and_repeated_outcomes():
    rng = Random(961)
    for _ in range(90):
        outcomes = tuple(rng.choices(range(-6, 7), k=rng.randrange(1, 7)))
        times = rng.randrange(1, 6)
        baseline = Counter(map(sum, product(outcomes, repeat=times)))
        assert independent_totals(outcomes, times) == baseline


def test_an_enormous_sample_space_does_not_require_a_list_of_its_sequences():
    counts = independent_totals((1, 2, 3, 4, 5, 6), 24)
    assert counts and len(counts) == 121 and sum(counts.values()) == 6**24
    assert counts[24] == counts[144] == 1
    assert counts[25] == counts[143] == 24
    assert independent_totals((1, 2**20), 10) is None
    assert independent_totals((1, 2), 1000000) is None
