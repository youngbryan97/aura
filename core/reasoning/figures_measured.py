"""What geometry defines of figures: the measures each kind has, and what holds between them.

A figure is its measures, each a positive number that may not be known yet, and the equations they stand in. What is told of some of them settles
others. Angles are in radians, as in the rest of her mathematics."""
from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["CORNERS", "KINDS", "Figure", "figure_of", "worked_through"]

#: How many sides a figure of straight lines has, by its name.
CORNERS = {"triangle": 3, "quadrilateral": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10, "dodecagon": 12}

Rules = Callable[[Any, Mapping[str, Any]], Sequence[tuple[Any, Any]]]


def _circle(sp: Any, m: Mapping[str, Any]) -> Sequence[tuple[Any, Any]]:
    return (m["diameter"], 2 * m["radius"]), (m["circumference"], 2 * sp.pi * m["radius"]), (m["area"], sp.pi * m["radius"] ** 2)


def _triangle(sp: Any, m: Mapping[str, Any]) -> Sequence[tuple[Any, Any]]:
    a, b, c = m["side 1"], m["side 2"], m["side 3"]
    return ((m["area"], m["base"] * m["height"] / 2), (m["perimeter"], a + b + c), (16 * m["area"] ** 2, (a + b + c) * (-a + b + c) * (a - b + c) * (a + b - c)),
            (m["angle 1"] + m["angle 2"] + m["angle 3"], sp.pi))


#: Each kind of figure: its measures, and the equations that define them. A measure there are several of is numbered.
KINDS: dict[str, tuple[tuple[str, ...], Rules]] = {
    "circle": (("radius", "diameter", "circumference", "area"), _circle),
    "semicircle": (("radius", "diameter", "perimeter", "area"), lambda sp, m: (
        (m["diameter"], 2 * m["radius"]), (m["perimeter"], (sp.pi + 2) * m["radius"]), (m["area"], sp.pi * m["radius"] ** 2 / 2))),
    "square": (("side", "perimeter", "area", "diagonal"), lambda sp, m: (
        (m["perimeter"], 4 * m["side"]), (m["area"], m["side"] ** 2), (m["diagonal"], sp.sqrt(2) * m["side"]))),
    "rectangle": (("length", "width", "perimeter", "area", "diagonal"), lambda sp, m: (
        (m["perimeter"], 2 * (m["length"] + m["width"])), (m["area"], m["length"] * m["width"]), (m["diagonal"] ** 2, m["length"] ** 2 + m["width"] ** 2))),
    "parallelogram": (("base", "height", "area"), lambda sp, m: ((m["area"], m["base"] * m["height"]),)),
    "rhombus": (("side", "perimeter", "area", "diagonal 1", "diagonal 2"), lambda sp, m: (
        (m["perimeter"], 4 * m["side"]), (m["area"], m["diagonal 1"] * m["diagonal 2"] / 2), (4 * m["side"] ** 2, m["diagonal 1"] ** 2 + m["diagonal 2"] ** 2))),
    "trapezoid": (("base 1", "base 2", "height", "area"), lambda sp, m: ((m["area"], (m["base 1"] + m["base 2"]) * m["height"] / 2),)),
    "triangle": (("base", "height", "area", "perimeter", "side 1", "side 2", "side 3", "angle 1", "angle 2", "angle 3"), _triangle),
    "equilateral triangle": (("side", "height", "area", "perimeter"), lambda sp, m: (
        (m["perimeter"], 3 * m["side"]), (m["height"], sp.sqrt(3) * m["side"] / 2), (m["area"], sp.sqrt(3) * m["side"] ** 2 / 4))),
    "right triangle": (("leg 1", "leg 2", "hypotenuse", "area", "perimeter"), lambda sp, m: (
        (m["hypotenuse"] ** 2, m["leg 1"] ** 2 + m["leg 2"] ** 2), (m["area"], m["leg 1"] * m["leg 2"] / 2), (m["perimeter"], m["leg 1"] + m["leg 2"] + m["hypotenuse"]))),
    "cube": (("side", "volume", "surface area", "diagonal"), lambda sp, m: (
        (m["volume"], m["side"] ** 3), (m["surface area"], 6 * m["side"] ** 2), (m["diagonal"], sp.sqrt(3) * m["side"]))),
    "box": (("length", "width", "height", "volume", "surface area", "diagonal"), lambda sp, m: (
        (m["volume"], m["length"] * m["width"] * m["height"]),
        (m["surface area"], 2 * (m["length"] * m["width"] + m["length"] * m["height"] + m["width"] * m["height"])),
        (m["diagonal"] ** 2, m["length"] ** 2 + m["width"] ** 2 + m["height"] ** 2))),
    "sphere": (("radius", "diameter", "volume", "surface area"), lambda sp, m: (
        (m["diameter"], 2 * m["radius"]), (m["volume"], 4 * sp.pi * m["radius"] ** 3 / 3), (m["surface area"], 4 * sp.pi * m["radius"] ** 2))),
    "cylinder": (("radius", "diameter", "height", "volume", "surface area"), lambda sp, m: (
        (m["diameter"], 2 * m["radius"]), (m["volume"], sp.pi * m["radius"] ** 2 * m["height"]), (m["surface area"], 2 * sp.pi * m["radius"] * (m["radius"] + m["height"])))),
    "cone": (("radius", "diameter", "height", "slant height", "volume", "surface area"), lambda sp, m: (
        (m["diameter"], 2 * m["radius"]), (m["volume"], sp.pi * m["radius"] ** 2 * m["height"] / 3), (m["slant height"] ** 2, m["radius"] ** 2 + m["height"] ** 2),
        (m["surface area"], sp.pi * m["radius"] * (m["radius"] + m["slant height"])))),
}


@dataclass(frozen=True)
class Figure:
    kind: str
    measures: Mapping[str, Any]
    relations: tuple[Any, ...]
    #: The letters it is called by, where a text gives them: triangle ABC.
    called: str = ""

    def named(self, name: str) -> tuple[Any, ...]:
        """The measures that go by ``name``: one radius, two legs, three sides."""
        return tuple(letter for each, letter in self.measures.items() if each == name or each.rpartition(" ")[0] == name and each[-1].isdigit())


def figure_of(kind: str, mark: str) -> Figure | None:
    """A figure of which nothing is told yet. ``mark`` begins the names of its letters. A figure with equal sides goes by "regular" and its name."""
    import sympy as sp

    plain = kind.removeprefix("regular ")
    if kind in KINDS:
        names, rules = KINDS[kind]
    elif plain in CORNERS and plain not in ("triangle", "quadrilateral"):
        many = CORNERS[plain]
        names, rules = _of_corners(many, regular=plain != kind)
    else:
        return None
    measures = {name: sp.Symbol(f"{mark}{name.replace(' ', '')}", positive=True) for name in names}
    return Figure(kind, measures, tuple(sp.Eq(one, other, evaluate=False) for one, other in rules(sp, measures)))


def _of_corners(many: int, *, regular: bool) -> tuple[tuple[str, ...], Rules]:
    if not regular:
        angles = tuple(f"angle {one}" for one in range(1, many + 1)) if many < 10 else ()
        return angles, lambda sp, m: ((sum(m[one] for one in angles), (many - 2) * sp.pi),) if angles else ()
    return ("side", "perimeter", "area", "angle"), lambda sp, m: (
        (m["perimeter"], many * m["side"]), (m["area"], many * m["side"] ** 2 / (4 * sp.tan(sp.pi / many))), (m["angle"], (many - 2) * sp.pi / many))


def worked_through(relations: Sequence[Any], what: Any) -> Any:
    """``what`` with every letter put in that an equation with no other unknown gives one positive value, as often as that goes on."""
    import sympy as sp

    known: dict[Any, Any] = {}
    left = [one for one in relations if isinstance(one, sp.Eq)]
    going = True
    while going and what.free_symbols - known.keys():
        going = False
        for one in list(left):
            now = one.subs(known)
            if now in (sp.true, sp.false) or not (free := now.free_symbols):
                left.remove(one)
                continue
            if len(free) != 1:
                continue
            letter, = free
            found = {sp.simplify(value) for value in _roots(now, letter) if value.is_real is not False and not (letter.is_positive and value.is_positive is False)}
            left.remove(one)
            if len(found) == 1:
                known[letter] = found.pop()
                going = True
    if what.free_symbols - known.keys():
        # Several unknowns in several plain sums: angles in the ratio 2:3:4 that come to a half turn.
        plain = [now for one in left if isinstance(now := one.subs(known), sp.Eq) and (letters := sorted(now.free_symbols, key=str)) and sp.expand(now.lhs - now.rhs).is_polynomial(*letters)
                 and sp.Poly(now.lhs - now.rhs, *letters).total_degree() == 1]
        came = sp.solve(plain, sorted({letter for one in plain for letter in one.free_symbols}, key=str), dict=True) if plain else []
        if len(came) == 1:
            known |= {letter: value for letter, value in came[0].items() if not value.free_symbols}
    return sp.simplify(what.subs(known))


@functools.lru_cache(maxsize=512)
def _roots(equation: Any, letter: Any) -> tuple[Any, ...]:
    import sympy as sp

    try:
        return tuple(sp.solve(equation, letter))
    except NotImplementedError:
        return ()
