"""Exact real sets for Boolean combinations of univariate polynomial conditions.

Every atom has constant sign between consecutive real roots. Use exact
root counts to check coverage before testing the original atoms on each
open interval and at every boundary.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def bounded_polynomial(expression: Any, letter: Any) -> Any:
    """Check structure before expanding a small exact rational polynomial."""
    import sympy as sp

    def degree_bound(node: Any) -> int:
        if node == letter:
            return 1
        if isinstance(node, sp.Rational) and max(int(node.p).bit_length(), int(node.q).bit_length()) <= 128:
            return 0
        if isinstance(node, sp.Pow) and node.exp.is_Integer and 0 <= node.exp <= 12:
            degree = degree_bound(node.base) * int(node.exp)
        elif isinstance(node, (sp.Add, sp.Mul)):
            parts = tuple(map(degree_bound, node.args))
            degree = max(parts) if isinstance(node, sp.Add) else sum(parts)
        else:
            raise ValueError("not a rational polynomial")
        if degree > 12:
            raise ValueError("polynomial outside proof budget")
        return degree

    if expression.count_ops() > 48:
        raise ValueError("expression too large")
    degree_bound(expression)
    polynomial = sp.Poly(expression, letter, domain=sp.QQ)
    if any(max(int(c.p).bit_length(), int(c.q).bit_length()) > 256 for c in polynomial.all_coeffs()):
        raise ValueError("polynomial outside proof budget")
    return polynomial


def real_region(relations: Sequence[Any], letter: Any) -> Any | None:
    import sympy as sp

    if not isinstance(letter, sp.Symbol) or not 1 <= len(relations) <= 24:
        return None
    polynomials: dict[Any, Any] = {}
    budget = 96

    def collect(node: Any) -> None:
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("too many atoms")
        if node in (sp.true, sp.false):
            return
        if isinstance(node, (sp.And, sp.Or, sp.Not)):
            for child in node.args:
                collect(child)
            return
        if not isinstance(node, sp.Rel) or node.free_symbols - {letter}:
            raise ValueError("not a comparison in one real coordinate")
        if node in polynomials:
            return
        polynomials[node] = bounded_polynomial(node.lhs - node.rhs, letter)

    def true_at(node: Any, point: Any) -> bool:
        if node in (sp.true, sp.false):
            return bool(node)
        if isinstance(node, sp.And):
            return all(true_at(child, point) for child in node.args)
        if isinstance(node, sp.Or):
            return any(true_at(child, point) for child in node.args)
        if isinstance(node, sp.Not):
            return not true_at(node.args[0], point)
        return bool(node.func(sp.simplify(polynomials[node].as_expr().subs(letter, point)), 0))

    try:
        rows = tuple(map(sp.sympify, relations))
        for relation in rows:
            collect(relation)
        boundaries = set()
        for polynomial in polynomials.values():
            if polynomial.degree() <= 0:
                continue
            square_free = polynomial.sqf_part()
            real_count = square_free.count_roots(-sp.oo, sp.oo)
            roots = set(square_free.ground_roots())
            if real_count != len(roots) and square_free.degree() <= 2:
                roots = {root for root in sp.roots(square_free) if root.is_real is True}
            if real_count != len(roots):
                return None
            if any(sp.simplify(square_free.as_expr().subs(letter, root)) != 0 for root in roots):
                return None
            boundaries.update(roots)
            if len(boundaries) > 48:
                return None
        points = [-sp.oo, *sorted(boundaries), sp.oo]
        pieces = []
        for left, right in zip(points, points[1:], strict=False):
            if right.is_finite and all(true_at(row, right) for row in rows):
                pieces.append(sp.FiniteSet(right))
            middle = ((left + right) / 2 if left.is_finite and right.is_finite
                      else left + 1 if left.is_finite else right - 1 if right.is_finite else sp.S.Zero)
            if all(true_at(row, middle) for row in rows):
                pieces.append(sp.Interval.open(left, right))
        return sp.Union(*pieces)
    except (ArithmeticError, TypeError, ValueError, RecursionError, sp.PolynomialError,
            sp.polys.polyerrors.CoercionFailed):
        return None
