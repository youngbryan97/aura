"""Exact probabilities of affine events under uniform box sampling.

Partition the rectangle along the event's boundary lines. A cell has a
constant truth assignment in its interior, so overlaps and complements
are accounted for without double counting. Lines have measure zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Callable
from itertools import pairwise
from typing import Any

Point = tuple[Fraction, Fraction]
Polygon = tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class HalfPlane:
    x: Fraction
    y: Fraction
    offset: Fraction

    def side(self, point: Point) -> Fraction:
        return self.x*point[0] + self.y*point[1] + self.offset


def _area(polygon: Polygon) -> Fraction:
    return abs(sum((a[0]*b[1] - a[1]*b[0] for a, b in pairwise((*polygon, *polygon[:1]))), Fraction())) / 2


def _clip(polygon: Polygon, plane: HalfPlane, side: int) -> Polygon:
    """Include the boundary on both sides. Its contribution to area is zero."""
    kept = []
    for left, right in pairwise((*polygon[-1:], *polygon)):
        a, b = side*plane.side(left), side*plane.side(right)
        if (a < 0 < b) or (b < 0 < a):
            k = a / (a - b)
            kept.append((left[0] + k*(right[0]-left[0]), left[1] + k*(right[1]-left[1])))
        if b >= 0:
            kept.append(right)
    return tuple(kept)


def _rational(value: Any) -> Fraction:
    import sympy as sp

    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if not isinstance(value, sp.Rational):
        raise ValueError("uniform bounds and event coefficients must be exact rationals")
    return Fraction(int(value.p), int(value.q))


def uniform_affine_probability(
    variables: tuple[Any, ...],
    bounds: tuple[tuple[Any, Any], ...],
    event: Any,
    *,
    given: Any = True,
) -> Fraction:
    """Return the event's exact mass, or exact conditional mass when given."""
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    if (len(variables) not in (1, 2) or len(bounds) != len(variables) or
            len(set(variables)) != len(variables) or any(not isinstance(x, sp.Symbol) for x in variables)):
        raise ValueError("expected one or two distinct coordinates")
    intervals = tuple((_rational(low), _rational(high)) for low, high in bounds)
    if any(low >= high for low, high in intervals):
        raise ValueError("expected a nonempty uniform interval")
    (x0, x1), (y0, y1) = intervals if len(intervals) == 2 else (*intervals, (Fraction(0), Fraction(1)))
    planes: dict[HalfPlane, int] = {}

    def compiled(expr: Any, depth: int = 0) -> Callable[[int], bool]:
        if depth > 24:
            raise ValueError("the event exceeds the Boolean depth limit")
        if expr in (True, False):
            return lambda _: bool(expr)
        if isinstance(expr, (sp.And, sp.Or)):
            tests = tuple(compiled(part, depth + 1) for part in expr.args)
            reducer = all if isinstance(expr, sp.And) else any
            return lambda mask: reducer(test(mask) for test in tests)
        if isinstance(expr, sp.Not):
            inner = compiled(expr.args[0], depth + 1)
            return lambda mask: not inner(mask)
        if not isinstance(expr, sp.Rel) or expr.free_symbols - set(variables):
            raise ValueError("an event needs relations on the stated coordinates")
        try:
            row, rhs = sp.linear_eq_to_matrix([expr.lhs - expr.rhs], variables)
        except NonlinearError as error:
            raise ValueError("the event is not affine") from error
        a, b = _rational(row[0]), _rational(row[1]) if len(variables) == 2 else Fraction()
        c = -_rational(rhs[0])
        if not (a or b):
            holds = bool(expr.func(c, 0))
            return lambda _: holds
        if expr.rel_op in ("==", "!="):
            return lambda _: expr.rel_op == "!="
        if expr.rel_op in (">", ">="):
            a, b, c = -a, -b, -c
        # Normalize by a positive scale to share equivalent atoms.
        scale = abs(a or b)
        plane = HalfPlane(a/scale, b/scale, c/scale)
        if plane not in planes and len(planes) >= 16:
            raise ValueError("too many distinct boundary lines")
        index = planes.setdefault(plane, len(planes))
        return lambda mask: bool(mask & (1 << index))

    occurred, admitted = compiled(event), compiled(given)
    box: Polygon = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    cells = [(box, 0, _area(box))]
    for plane, index in planes.items():
        after = []
        for polygon, mask, area in cells:
            inside = _clip(polygon, plane, -1)
            outside = _clip(polygon, plane, 1)
            yes, no = _area(inside), _area(outside)
            if area != yes + no:
                raise ValueError("the event partition did not conserve area")
            if yes:
                after.append((inside, mask | (1 << index), yes))
            if no:
                after.append((outside, mask, no))
        cells = after
    retained = [(mask, area) for _, mask, area in cells if admitted(mask)]
    denominator = sum((area for _, area in retained), Fraction())
    if not denominator:
        raise ValueError("conditioning on a zero-measure event")
    return sum((area for mask, area in retained if occurred(mask)), Fraction()) / denominator
