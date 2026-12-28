"""A triangle worked out from the sides and angles that are known of it, exactly.

Two angles give the third. Three sides give every angle, two sides and the angle between them the third side, and a side with the angle
across from it every side whose angle is known (the laws of cosines and sines). Two sides and an angle that is not between them can fit two
triangles; where they do, nothing is said.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from core.reasoning.numbers_that_fit import NoOneValueError

__all__ = ["the_whole_triangle"]


def _simple(value: Any) -> Any:
    import sympy as sp

    return sp.radsimp(sp.simplify(value)) if value.is_number else sp.simplify(value)


def _angle_with(cosine: Any) -> Any:
    import sympy as sp

    cosine = _simple(cosine)
    if not cosine.is_number or not -1 < float(cosine) < 1:
        raise NoOneValueError("no triangle has these sides")
    return sp.acos(cosine)


def the_whole_triangle(sides: Mapping[str, Any], angles: Mapping[str, Any], alike: Collection[tuple[str, str]] = ()) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every side and angle that follows. A side is named by the vertex across from it, and ``alike`` holds the pairs of vertices with equal angles,
    whose sides across are equal too. NoOneValueError where no triangle is like that."""
    import sympy as sp

    a, t = dict(sides), dict(angles)
    names = "012"
    for _ in range(8):
        before = len(a) + len(t)
        for one, other in alike:
            for held in (a, t):
                if (one in held) != (other in held):
                    held[one if other in held else other] = held[other if other in held else one]
            third, = set(names) - {one, other}
            if third in t and one not in t:
                t[one] = t[other] = _simple((sp.pi - t[third]) / 2)
        if len(t) == 2:
            last, = set(names) - set(t)
            t[last] = _simple(sp.pi - sum(t.values()))
        if len(a) == 3:
            for one in names:
                if one not in t:
                    b, c = (a[each] for each in names if each != one)
                    t[one] = _angle_with((b ** 2 + c ** 2 - a[one] ** 2) / (2 * b * c))
        elif len(a) == 2:
            missing, = set(names) - set(a)
            b, c = a.values()
            if missing in t:
                a[missing] = _simple(sp.sqrt(sp.expand(b ** 2 + c ** 2 - 2 * b * c * sp.cos(t[missing]))))
            elif t:
                # An angle across from one of the two: the third side is a root of the law of cosines.
                one = next(iter(t))
                other, = set(a) - {one}
                side = sp.Symbol("side", positive=True)
                ways = [each for each in sp.solve(sp.Eq(a[one] ** 2, a[other] ** 2 + side ** 2 - 2 * a[other] * side * sp.cos(t[one])), side) if each.is_positive]
                if len(ways) == 1:
                    a[missing] = _simple(ways[0])
        for one in names:
            if one in a and one in t:
                for other in names:
                    if other in t and other not in a:
                        a[other] = _simple(a[one] * sp.sin(t[other]) / sp.sin(t[one]))
        if len(a) + len(t) == before:
            break
    if any(not one.is_extended_real or not float(one) > 0 for one in (*a.values(), *t.values())) or len(t) == 3 and abs(float(sum(t.values()) - sp.pi)) > 1e-9:
        raise NoOneValueError("no triangle has these parts")
    if any(one in held and other in held and _simple(held[one] - held[other]) != 0 for one, other in alike for held in (a, t)):
        raise NoOneValueError("what is told of the triangle does not agree")
    if len(a) == 3:
        for one in names:
            b, c = (a[each] for each in names if each != one)
            if one in t and abs(float(b ** 2 + c ** 2 - 2 * b * c * sp.cos(t[one]) - a[one] ** 2)) > 1e-6:
                raise NoOneValueError("what is told of the triangle does not agree")
    return a, t
