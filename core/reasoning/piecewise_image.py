"""Exact real domains and images of ordered polynomial branches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.reasoning.real_condition import bounded_polynomial, real_region


@dataclass(frozen=True)
class PiecewiseImage:
    domain: Any
    image: Any


def _polynomial_image(polynomial: Any, region: Any) -> Any:
    import sympy as sp

    if polynomial.degree() <= 0:
        return sp.FiniteSet(polynomial.as_expr())
    letter, = polynomial.gens
    roots = real_region((sp.Eq(polynomial.diff().as_expr(), 0, evaluate=False),), letter)
    if roots is None or roots is not sp.S.EmptySet and not isinstance(roots, sp.FiniteSet):
        raise ValueError("stationary points are unresolved")

    def at(endpoint: Any) -> Any:
        if endpoint in (-sp.oo, sp.oo):
            sign = sp.sign(polynomial.LC())
            if endpoint is -sp.oo and polynomial.degree() % 2:
                sign = -sign
            return sign * sp.oo
        return sp.simplify(polynomial.as_expr().subs(letter, endpoint))

    parts = region.args if isinstance(region, sp.Union) else (region,)
    images = []
    for part in parts:
        if isinstance(part, sp.FiniteSet):
            images.append(sp.FiniteSet(*(at(point) for point in part)))
            continue
        if not isinstance(part, sp.Interval):
            raise ValueError("unresolved branch region")
        breaks = sorted({part.start, part.end, *(root for root in roots if part.contains(root) is sp.true)})
        # Each open cell is continuous and strictly monotone because
        # its interior contains no stationary point.
        for start, end in zip(breaks, breaks[1:], strict=False):
            first, last = sorted((at(start), at(end)))
            if first == last:
                raise ValueError("an open monotone cell did not separate")
            images.append(sp.Interval.open(first, last))
        images.append(sp.FiniteSet(*(at(point) for point in breaks if part.contains(point) is sp.true)))
    return sp.Union(*images)


def piecewise_image(expression: Any, letter: Any, *, include_image: bool = True) -> PiecewiseImage | None:
    """Check which case owns each input, then take the union of its output regions."""
    import sympy as sp

    if not isinstance(expression, sp.Piecewise) or not 1 <= len(expression.args) <= 12:
        return None
    remaining = sp.S.Reals
    domains, images = [], []
    try:
        for formula, test in expression.args:
            condition = real_region((test,), letter)
            if condition is None:
                return None
            addressed = remaining.intersect(condition)
            remaining -= condition
            if addressed is sp.S.EmptySet:
                continue
            polynomial = bounded_polynomial(formula, letter)
            domains.append(addressed)
            if include_image:
                images.append(_polynomial_image(polynomial, addressed))
        return PiecewiseImage(sp.Union(*domains), sp.Union(*images) if include_image else None)
    except (ValueError, ArithmeticError, TypeError, sp.PolynomialError, sp.polys.polyerrors.CoercionFailed):
        return None
