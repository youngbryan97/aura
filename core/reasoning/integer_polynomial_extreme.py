"""Find attained integer extrema by partitioning at exact stationary points."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.reasoning.real_condition import bounded_polynomial, real_region


@dataclass(frozen=True)
class IntegerExtreme:
    point: int
    value: Any


def polynomial_extreme(
    expression: Any, letter: Any, relations: Sequence[Any], *, greatest: bool,
) -> IntegerExtreme | None:
    """Compare the integer ends of every monotone piece of the feasible region.

    Checking the integers next to each stationary point avoids walking
    the interval. An unbounded tail is settled from the leading term.
    """
    import sympy as sp

    try:
        polynomial = bounded_polynomial(expression, letter)
        if polynomial.degree() <= 0:
            return None
        stationary = sp.Eq(polynomial.diff().as_expr(), 0, evaluate=False)
        critical = real_region((stationary,), letter)
        if critical is not sp.S.EmptySet and not isinstance(critical, sp.FiniteSet):
            return None
        allowed = real_region(relations or (sp.true,), letter)
        if allowed is None or allowed is sp.S.EmptySet:
            return None
        leading = polynomial.LC()
        favorable = leading > 0 if greatest else leading < 0
        if allowed.sup is sp.oo and favorable:
            return None
        if allowed.inf is -sp.oo and (favorable if polynomial.degree() % 2 == 0 else not favorable):
            return None
        candidates = set()
        for part in allowed.args if isinstance(allowed, sp.Union) else (allowed,):
            if isinstance(part, sp.FiniteSet):
                candidates.update(int(n) for n in part if n.is_Integer)
                continue
            if not isinstance(part, sp.Interval):
                return None
            if part.start.is_finite:
                candidates.add(int(sp.floor(part.start) + 1 if part.left_open else sp.ceiling(part.start)))
            if part.end.is_finite:
                candidates.add(int(sp.ceiling(part.end) - 1 if part.right_open else sp.floor(part.end)))
        for root in critical:
            candidates.update((int(sp.floor(root)), int(sp.ceiling(root))))
        valid = [point for point in sorted(candidates) if allowed.contains(sp.Integer(point)) is sp.true]
        if not valid:
            return None
        best = (max if greatest else min)(valid, key=polynomial.eval)
        return IntegerExtreme(best, polynomial.eval(best))
    except (ArithmeticError, TypeError, ValueError, RecursionError, sp.PolynomialError,
            sp.polys.polyerrors.CoercionFailed):
        return None
