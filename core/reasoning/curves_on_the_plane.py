"""Points, lines and the curves of the second degree on the plane, measured exactly from their equations.

A circle, an ellipse, a parabola and a hyperbola are read off their equation by completing the squares, with the axes of the plane as their
own: an equation with a term in xy is left alone. Every value that comes back is exact, and a curve that has no such thing gives None.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Curve", "area_within", "curve_of", "distance", "from_polar", "into_polar", "midpoint", "where_it_crosses"]


@dataclass(frozen=True)
class Curve:
    """What kind of curve an equation draws, and its measures by name. A name that several things share holds them all, in a tuple."""

    kind: str
    measures: dict[str, Any] = field(default_factory=dict)


def distance(first: Sequence[Any], second: Sequence[Any]) -> Any:
    import sympy as sp

    if len(first) != len(second):
        raise ValueError("the points do not lie in one space")
    return sp.sqrtdenest(sp.sqrt(sp.simplify(sum((one - other) ** 2 for one, other in zip(first, second, strict=True)))))


def midpoint(first: Sequence[Any], second: Sequence[Any]) -> tuple[Any, ...]:
    if len(first) != len(second):
        raise ValueError("the points do not lie in one space")
    return tuple((one + other) / 2 for one, other in zip(first, second, strict=True))


def area_within(corners: Sequence[Sequence[Any]]) -> Any | None:
    """The area of the figure with these corners, in the order they are given; of three points in space as well."""
    import sympy as sp

    if len(corners) < 3 or len({len(one) for one in corners}) != 1:
        return None
    if len(corners) == 3:
        one, two = (sp.Matrix([b - a for a, b in zip(corners[0], other, strict=True)]) for other in corners[1:])
        return sp.sqrtdenest(sp.sqrt(sp.simplify(one.dot(one) * two.dot(two) - one.dot(two) ** 2)) / 2)
    if len(corners[0]) != 2:
        return None
    sides = list(zip(corners, [*corners[1:], corners[0]], strict=True))
    turns = [sp.simplify((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) for (a, b), (_, c) in zip(sides, [*sides[1:], sides[0]], strict=True)]
    if not (all(one.is_positive for one in turns) or all(one.is_negative for one in turns)):
        return None  # taken in this order the sides could cross
    return sp.simplify(abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in sides)) / 2)


def from_polar(length: Any, angle: Any) -> tuple[Any, Any]:
    import sympy as sp

    return tuple(sp.simplify(sp.sqrtdenest(sp.expand(length * turn(angle)))) for turn in (sp.cos, sp.sin))  # type: ignore[return-value]


def into_polar(x: Any, y: Any) -> tuple[Any, Any] | None:
    """The length, and the angle from nought up to a whole turn. The point in the middle has no angle."""
    import sympy as sp

    if x == 0 and y == 0:
        return None
    angle = sp.simplify(sp.atan2(y, x))
    return distance((x, y), (0, 0)), sp.simplify(angle + 2 * sp.pi) if angle.is_negative else angle


def where_it_crosses(equation: Any, axis: Any, other: Any) -> tuple[Any, ...]:
    """The values of ``axis`` where ``other`` is nought."""
    import sympy as sp

    left = sp.together((equation.lhs - equation.rhs).subs(other, 0))
    if left.free_symbols - {axis}:
        return ()
    return tuple(sorted((one for one in sp.solve(left, axis) if one.is_real), key=sp.default_sort_key))


def curve_of(equation: Any, across: Any, up: Any) -> Curve | None:
    """The line or the curve that ``equation`` draws on the plane of ``across`` and ``up``."""
    import sympy as sp

    try:
        written = sp.Poly(sp.fraction(sp.together(equation.lhs - equation.rhs))[0], across, up)
    except sp.PolynomialError:
        return None
    if any(not one.is_number or not one.is_real for one in written.coeffs()):
        return None
    a, b, d, e, f = (written.coeff_monomial(one) for one in (across ** 2, up ** 2, across, up, 1))
    if written.total_degree() == 1:
        return Curve("line", {} if e == 0 else {"slope": -d / e}) if d != 0 or e != 0 else None
    if written.total_degree() != 2 or written.coeff_monomial(across * up) != 0:
        return None
    if a != 0 and b != 0:
        return _with_a_center(a, b, d, e, f)
    if a != 0 and e != 0:
        return _parabola(a, d, e, f, upright=True)
    return _parabola(b, e, d, f, upright=False) if b != 0 and d != 0 else None


def _parabola(square: Any, along: Any, out: Any, alone: Any, *, upright: bool) -> Curve:
    """out*v = -(square*u^2 + along*u + alone): u runs along the directrix and v away from it."""
    bend, tilt, rise = -square / out, -along / out, -alone / out
    middle = -tilt / (2 * bend)
    foot = rise - bend * middle ** 2
    reach = 1 / (4 * bend)

    def point(u: Any, v: Any) -> tuple[Any, Any]:
        return (u, v) if upright else (v, u)

    return Curve("parabola", {"vertex": point(middle, foot), "focus": point(middle, foot + reach), "directrix": ("up" if upright else "across", foot - reach)})


def _with_a_center(a: Any, b: Any, d: Any, e: Any, f: Any) -> Curve | None:
    import sympy as sp

    center = (-d / (2 * a), -e / (2 * b))
    left = d ** 2 / (4 * a) + e ** 2 / (4 * b) - f
    if left == 0:
        return None
    wide, high = sp.simplify(left / a), sp.simplify(left / b)  # (x - h)^2 / wide + (y - k)^2 / high = 1
    if not (wide.is_positive or high.is_positive):
        return None
    if wide == high:
        radius = sp.sqrt(wide)
        return Curve("circle", {"center": center, "radius": radius, "diameter": 2 * radius, "area": sp.pi * wide, "circumference": 2 * sp.pi * radius})
    if wide.is_positive and high.is_positive:
        long, short, lies = (wide, high, True) if (wide - high).is_positive else (high, wide, False)
        reach, half, kind = sp.sqrt(long - short), sp.sqrt(long), "ellipse"
        measures = {"major axis": 2 * half, "minor axis": 2 * sp.sqrt(short), "area": sp.pi * half * sp.sqrt(short)}
    else:
        lies = bool(wide.is_positive)
        long, short = (wide, -high) if lies else (high, -wide)
        reach, half, kind = sp.sqrt(long + short), sp.sqrt(long), "hyperbola"
        measures = {"transverse axis": 2 * half, "conjugate axis": 2 * sp.sqrt(short)}

    def both(by: Any) -> tuple[tuple[Any, Any], ...]:
        return tuple((center[0] + (way * by if lies else 0), center[1] + (0 if lies else way * by)) for way in (-1, 1))

    return Curve(kind, {"center": center, "eccentricity": sp.simplify(reach / half), "focus": both(reach), "vertex": both(half), **measures})
