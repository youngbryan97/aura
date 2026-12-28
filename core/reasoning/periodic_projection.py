"""Project integer polynomials over complete residue classes.

For P with integer coefficients, x and x + k*m give the same P modulo m.
For P/d we keep classes modulo d*m and check integrality at every surviving
point. A representative must satisfy all the original domain restrictions.
"""
from __future__ import annotations

from itertools import product
from math import lcm, prod
from typing import Any

from core.reasoning.integer_region import RemainderTest
from core.reasoning.numbers_that_fit import NoOneValueError, Told, _bounded_substitution, _holds
from core.reasoning.real_condition import real_region


def _representatives(region: Any, period: int) -> tuple[int, ...] | None:
    """One actual integer per inhabited residue, including open and infinite ends."""
    import sympy as sp

    representatives = {}
    parts = region.args if isinstance(region, sp.Union) else (region,)
    for piece in parts:
        if piece is sp.S.EmptySet:
            continue
        if isinstance(piece, sp.FiniteSet):
            if any(x.is_integer is None for x in piece):
                return None
            values = (int(x) for x in piece if x.is_integer)
        elif isinstance(piece, sp.Interval):
            lo = None if piece.start == -sp.oo else int(sp.floor(piece.start)+1 if piece.left_open else sp.ceiling(piece.start))
            hi = None if piece.end == sp.oo else int(sp.ceiling(piece.end)-1 if piece.right_open else sp.floor(piece.end))
            if lo is None:
                lo = 0 if hi is None else hi-period+1
            values = range(lo, lo+period if hi is None else min(hi+1, lo+period))
        else:
            return None
        for value in values:
            if value.bit_length() > 256:
                return None
            representatives.setdefault(value % period, value)
    return tuple(representatives.values())


def _period(expression: Any, modulus: int) -> int | None:
    import sympy as sp

    # Validate growth before extracting the common denominator.
    _bounded_substitution(expression)
    if any(not (isinstance(node, (sp.Symbol, sp.Rational, sp.Add, sp.Mul))
                or isinstance(node, sp.Pow) and node.exp.is_Integer and node.exp >= 0)
           for node in sp.preorder_traversal(expression)):
        return None
    _, denominator = expression.as_numer_denom()
    if not denominator.is_Integer or denominator <= 0:
        return None
    return modulus * int(denominator)


def common_remainder(expression: Any, modulus: int, told: Told) -> int | None:
    """Return a unique residue only with exhaustive coverage and an inhabited domain."""
    import sympy as sp

    if (type(modulus) is not int or not 1 <= modulus <= 256 or not isinstance(expression, sp.Expr)
            or not expression.free_symbols <= told.things.keys() or not 1 <= len(told.things) <= 8):
        return None
    letters = tuple(told.things)
    constraints = {letter: [] for letter in letters}
    periods = dict.fromkeys(letters, 1)
    filters = [test for _, test in told.tests]
    for letter, axis in told.things.items():
        if (axis.letter != letter or not axis.whole or axis.goes_into is not None or axis.many is not None
                or any(row not in told.relations for row in axis.said)
                or axis.in_a_row or axis.listed is not None or type(axis.every) is not int or not 1 <= axis.every <= 256):
            return None
        periods[letter] = axis.every
        if axis.low is not None:
            constraints[letter].append(sp.Ge(letter, axis.low))
        if axis.high is not None:
            constraints[letter].append(sp.Le(letter, axis.high))
        filters.extend(axis.tests)
    for row in told.relations:
        if len(row.free_symbols) != 1 or not row.free_symbols <= told.things.keys():
            return None
        letter, = row.free_symbols
        constraints[letter].append(row)
    if len(filters) > 24 or not all(isinstance(test, RemainderTest) for test in filters):
        return None
    evaluations = [(expression, modulus), *((test.expression, test.modulus) for test in filters)]
    cost = 0
    try:
        for term, divisor in evaluations:
            if (type(divisor) is not int or divisor <= 0 or not term.free_symbols <= told.things.keys()
                    or (step := _period(term, divisor)) is None):
                return None
            cost += _bounded_substitution(term)
            for letter in term.free_symbols:
                periods[letter] = lcm(periods[letter], step)
                if periods[letter] > 256:
                    return None
    except NoOneValueError:
        return None

    axes = []
    for letter in letters:
        region = real_region(constraints[letter], letter) if constraints[letter] else sp.Interval(-sp.oo, sp.oo)
        if region is None or (values := _representatives(region, periods[letter])) is None:
            return None
        # A unary constraint holds or fails throughout a represented
        # class. Intersect it before taking a product of the domains.
        local = tuple(test for test in filters if test.expression.free_symbols == {letter})
        step = told.things[letter].every
        try:
            allowed = tuple(value for value in values if value % step == 0
                            and all(test({letter: sp.Integer(value)}) for test in local))
        except (ValueError, TypeError, ArithmeticError, NoOneValueError):
            return None
        if not allowed:
            return None
        axes.append(allowed)
    size = prod(map(len, axes))
    if size > 4096 or cost * size > 32768:
        return None
    result = None
    for values in product(*axes):
        point = dict(zip(letters, map(sp.Integer, values), strict=True))
        admitted = _holds(told, point)
        if admitted is None:
            return None
        if not admitted:
            continue
        value = expression.xreplace(point)
        if not value.is_Integer:
            return None
        residue = int(value) % modulus
        if result is not None and result != residue:
            return None
        result = residue
    return result
