"""A finite necessary domain for an integer-valued expression."""
from __future__ import annotations

import math
from typing import Any

from core.reasoning.integer_region import RemainderTest
from core.reasoning.numbers_that_fit import NoOneValueError, _bounded_substitution


def fraction_support(test: Any, letter: Any) -> set[int] | None:
    """Bound a whole coordinate when a rational operation must yield a whole number.

    With integer coefficients and a linear denominator ux+v, integrality
    implies that ux+v divides u**degree times P(-v/u). A nonzero constant
    therefore gives a finite list. The caller still replays the original
    test at every candidate, including its domain and any residue rule.
    """
    import sympy as sp

    if not isinstance(test, RemainderTest) or test.expression.free_symbols != {letter}:
        return None
    expression = test.expression
    if not any(power.exp.is_negative for power in expression.atoms(sp.Pow)):
        return None
    try:
        complexity = _bounded_substitution(expression)
    except NoOneValueError:
        return None
    if complexity > 64:
        return None
    numerator, denominator = sp.together(expression).as_numer_denom()
    if not numerator.is_polynomial(letter) or not denominator.is_polynomial(letter):
        return None
    p, q = (sp.Poly(term, letter) for term in (numerator, denominator))
    if q.degree() != 1 or not 0 <= p.degree() <= 6:
        return None
    coeffs = (*p.all_coeffs(), *q.all_coeffs())
    if not all(c.is_Rational and max(int(c.p).bit_length(), int(c.q).bit_length()) <= 128 for c in coeffs):
        return None
    scale = math.lcm(*(int(c.q) for c in coeffs))
    if scale.bit_length() > 128:
        return None
    u, v = (int(c * scale) for c in q.all_coeffs())
    degree = p.degree()
    result = abs(sum(int(c * scale) * (-v)**power * u**(degree-power) for (power,), c in p.terms()))
    if not 0 < result <= 10**8:
        return None
    candidates = set()
    for d in range(1, math.isqrt(result) + 1):
        if result % d:
            continue
        for value in (d, -d, result // d, -result // d):
            coordinate, rest = divmod(value - v, u)
            if not rest:
                candidates.add(coordinate)
    return candidates
