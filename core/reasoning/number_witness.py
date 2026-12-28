"""Find and replay a simultaneous assignment under the stated number domains."""
from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from core.reasoning.numbers_that_fit import NoOneValueError, Told, _holds


def admits(told: Told, point: Mapping[Any, Any]) -> bool:
    """A point in an ambient field need not satisfy a problem's restrictions."""
    if not told.things.keys() <= point.keys():
        return False
    try:
        for name, domain in told.things.items():
            value = point[name]
            if name != domain.letter or not value.is_number or value.is_finite is not True:
                return False
            if domain.listed is not None and value not in domain.listed:
                return False
            if domain.every != 1 and (value / domain.every).is_integer is not True:
                return False
            if domain.goes_into is not None:
                top = domain.goes_into.subs(point)
                if value.is_zero is not False or (top / value).is_integer is not True:
                    return False
        return _holds(told, dict(point)) is True
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
        return False


def _small(value: Any) -> Fraction:
    if isinstance(value, (int, Fraction)):
        result = Fraction(value)
    elif getattr(value, "is_Rational", False):
        result = Fraction(int(value.p), int(value.q))
    else:
        raise NoOneValueError("not rational")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 256:
        raise NoOneValueError("outside the rational search")
    return result


def affine_point(told: Told) -> dict[Any, Any] | None:
    """Use the exact linear checker to locate a witness for an invariant.

    Project the rational relaxation, then branch on a fractional integer
    coordinate. Each branch excludes that point and preserves all integer
    solutions between the two branches. Only replay can establish existence.
    Search exhaustion never establishes inconsistency.
    """
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    from core.reasoning.linear_arithmetic import LinConstraint, rational_witness

    variables = set(told.things).union(*(row.free_symbols for row in told.relations))
    if not 1 <= len(variables) <= 8 or len(told.relations) > 24 or told.functions:
        return None
    symbols = tuple(sorted(variables, key=sp.default_sort_key))
    axes = {symbol: str(i) for i, symbol in enumerate(symbols)}
    rows: list[LinConstraint] = []
    integral = []
    try:
        for name, domain in told.things.items():
            if domain.whole:
                integral.append(axes[name])
            for limit, sign in ((domain.low, -1), (domain.high, 1)):
                if limit is not None:
                    rows.append(LinConstraint(((axes[name], Fraction(sign)),), sign * _small(limit)))
        for relation in told.relations:
            if not isinstance(relation, (sp.Eq, sp.Le, sp.Lt, sp.Ge, sp.Gt)):
                return None
            matrix, rhs = sp.linear_eq_to_matrix([relation.lhs - relation.rhs], symbols)
            signs = (1, -1) if isinstance(relation, sp.Eq) else ((1,) if isinstance(relation, (sp.Le, sp.Lt)) else (-1,))
            for sign in signs:
                coefficients = tuple((axes[symbol], sign * _small(value))
                                     for symbol, value in zip(symbols, matrix, strict=True) if value)
                rows.append(LinConstraint(coefficients, sign * _small(rhs[0]), isinstance(relation, (sp.Lt, sp.Gt))))
    except (NonlinearError, TypeError, ValueError):
        return None

    frontier = [tuple(rows)]
    for _ in range(32):
        if not frontier:
            break
        branch = frontier.pop()
        found = rational_witness(branch)
        if found is None:
            continue
        fractional = next((key for key in integral if key in found and found[key].denominator != 1), None)
        if fractional is not None:
            split = math.floor(found[fractional])
            for sign, bound in ((-1, -split - 1), (1, split)):
                frontier.append((*branch, LinConstraint(((fractional, Fraction(sign)),), Fraction(bound))))
            continue
        point = {name: sp.Rational(found.get(key, 0)) for name, key in axes.items()}
        if admits(told, point):
            return point
    return None
