"""Exact univariate rational equations over the complex numbers."""
from __future__ import annotations

from typing import Any

from core.reasoning.read_as_mathematics import NonRationalExpressionError, read_rational_expression

__all__ = ["solve_rational_equation"]


def solve_rational_equation(equation: str, unknown: str) -> Any:
    """Eliminate poles before solving, even where simplification cancels them."""
    import sympy as sp

    left, separator, right = equation.partition("=")
    first = read_rational_expression(left)
    second = read_rational_expression(right if separator else "0")
    variable = sp.Symbol(unknown)
    if (first.symbols | second.symbols) - {variable}:
        raise NonRationalExpressionError("the rational solver needs one unknown")

    def numerator(expression: Any) -> Any:
        value, _denominator = sp.together(expression).as_numer_denom()
        return sp.Poly(value, variable, domain=sp.QQ)

    exclusions = [numerator(value) for value in dict.fromkeys((*first.nonzero, *second.nonzero))]
    if any(poly.is_zero for poly in exclusions):
        return []
    exclusions = [poly for poly in exclusions if poly.degree() > 0]
    equation_poly = numerator(first.value - second.value)
    if equation_poly.is_zero:
        # Retain the domain as a constraint on one variable instead of
        # expanding all roots of each guard to describe its complement.
        constraints = sp.And(*(sp.Ne(poly.as_expr(), 0) for poly in exclusions))
        return sp.ConditionSet(variable, constraints, sp.S.Complexes)
    if equation_poly.degree() == 0:
        return []

    remaining = equation_poly.sqf_part()
    for exclusion in exclusions:
        remaining = remaining.exquo(remaining.gcd(exclusion))
    return remaining.all_roots()
