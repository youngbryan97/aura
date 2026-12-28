"""Angles between planes and vectors, triangles told of by their corners or by two sides and the angle between them, the circle that fits
inside a figure or goes round it, and the most that a measure of a figure can be.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from core.cognition.columns_rows_and_series import ColumnsRowsAndSeries
from core.cognition.words_of_numbers import Condition, State, Way, Word, is_value, which_end
from core.cognition.figures_told import in_these_units, is_a_unit
from core.reasoning.numbers_that_fit import NoOneValueError, Things

__all__ = ["AnglesAndCorners"]


def _area_between(corners: tuple[tuple[Any, ...], ...]) -> Any:
    import sympy as sp

    a, b, c = (sp.Matrix([*one, *([0] if len(one) == 2 else [])]) for one in corners)
    across = (b - a).cross(c - a)
    return sp.simplify(sp.sqrt(across.dot(across)) / 2)


def _open_beside_nought(_: Any) -> bool:
    """A length is more than nothing, which its lower bound leaves out."""
    return True


class AnglesAndCorners(ColumnsRowsAndSeries):
    """What is said and asked of angles, corners and the circles of a figure."""

    def measured_on_the_plane(self, at: int, state: State) -> Iterator[Way]:
        yield from super().measured_on_the_plane(at, state)
        yield from self._most_it_can_be(at, state)
        at += int(self.word(at).tag == "DT" or self.word(at).low == "its")
        yield from self._angle_between(at, state)
        yield from self._of_a_fitted_circle(at, state)
        yield from self._of_those_corners(at, state)

    def said_in_another_form(self, at: int, state: State) -> Iterator[Way]:
        yield from super().said_in_another_form(at, state)
        yield from self._by_its_corners(at, state)
        yield from self._across_a_circle(at, state)
        yield from self._two_sides_and_between(at, state)

    def how_many_parts(self, at: int, state: State) -> Iterator[Way]:
        """"how many square units are in the area of the triangle", "how many degrees are in the measure of angle P"."""
        yield from super().how_many_parts(at, state)
        at += int(self.word(at).low in ("square", "cubic"))
        unit = self.word(at).lemma
        if self.word(at).tag != "NNS" or not is_a_unit(unit) or not self.said(at + 1, "are", "in", "the"):
            return
        measured = 3 * int(self.word(at + 4).lemma == "measure" and self.said(at + 5, "of"))
        yield from self.value(at + 3 + measured, state if unit in ("unit", "degree") else in_these_units(state, unit))

    # ---- told

    def _by_its_corners(self, at: int, state: State) -> Iterator[Way]:
        """"a triangle has vertices at P, Q and R", "the vertices of a triangle are P, Q and R"."""
        if self.word(at).tag == "DT" and self.word(at + 1).lemma == "triangle" and self.word(at + 2).lemma == "have" and self.word(at + 3).low == "vertices":
            begins = at + 4
        elif self.said(at, "the", "vertices", "of") and self.word(at + 3).tag == "DT" and self.word(at + 4).lemma == "triangle" and self.word(at + 5).lemma == "be":
            begins = at + 6
        else:
            return
        yield from ((Condition(), then, replace(state, spoken=(*state.spoken, ("corners", corners)))) for corners, then in self._points(begins, 3) if len(corners[0]) in (2, 3))

    def _across_a_circle(self, at: int, state: State) -> Iterator[Way]:
        """"the endpoints of a diameter of a circle are P and Q"."""
        import sympy as sp

        if not (self.word(at).tag == "DT" and self.word(at + 1).low in ("endpoints", "ends") and self.said(at + 2, "of") and self.word(at + 3).tag == "DT"
                and self.word(at + 4).lemma == "diameter" and self.said(at + 5, "of")):
            return
        step = at + 6 + int(self.word(at + 6).tag == "DT")
        if self.word(step).lemma != "circle" or self.word(step + 1).lemma != "be":
            return
        across, up = sp.symbols("x y")
        for (one, other), then in self._points(step + 2, 2):
            if len(one) == 2:
                equation = sp.Eq((across - (one[0] + other[0]) / 2) ** 2 + (up - (one[1] + other[1]) / 2) ** 2, ((one[0] - other[0]) ** 2 + (one[1] - other[1]) ** 2) / 4)
                yield Condition(), then, replace(state, spoken=(*state.spoken, ("circle", (equation,))))

    def _two_sides_and_between(self, at: int, state: State) -> Iterator[Way]:
        """"in a triangle, two of the side lengths are 7 and 8, and the angle between them is 120 degrees"."""
        import sympy as sp

        fronted = self.said(at, "in") and self.word(at + 1).tag == "DT" and self.word(at + 2).lemma == "triangle"
        at += 3 + int(self.said(at + 3, ",")) if fronted else 0
        if self.word(at).low != "two":
            return
        at += 1
        at += 2 * int(self.said(at, "of", "the"))
        if self.word(at).low not in ("side", "sides"):
            return
        at += 1 + int(self.word(at + 1).lemma == "length")
        if not fronted:
            if not (self.said(at, "of") and self.word(at + 1).tag == "DT" and self.word(at + 2).lemma == "triangle"):
                return
            at += 3
        if self.word(at).lemma not in ("be", "have", "measure"):
            return
        at += 1 + int(self.word(at + 1).lemma in ("length", "measure"))
        for lengths, then, now in self.listed(at, state):
            if len(lengths) != 2 or not all(map(is_value, lengths)):
                continue
            step = then + int(self.said(then, ","))
            step += int(self.said(step, "and"))
            if not (self.word(step).tag == "DT" and self.word(step + 1).lemma == "angle" and self.said(step + 2, "between", "them") and self.word(step + 4).lemma in ("be", "measure")):
                continue
            for angle, end, last in self.one_number(step + 5, now):
                if is_value(angle) and angle.has(sp.pi):
                    one, other = lengths
                    third = sp.sqrt(sp.simplify(one ** 2 + other ** 2 - 2 * one * other * sp.cos(angle)))
                    yield Condition(), end, replace(last, spoken=(*last.spoken, ("third side", (third,))))

    # ---- asked

    def _of_those_corners(self, at: int, state: State) -> Iterator[Way]:
        held = dict(state.spoken)
        if self.word(at).lemma == "area" and "corners" in held:
            then = at + 1
            if self.said(then, "of") and self.word(then + 1).tag == "DT" and self.word(then + 2).lemma == "triangle":
                then += 3
            yield _area_between(held["corners"]), then, state
        step = at + 2 * int(self.word(at).lemma == "length" and self.said(at + 1, "of"))
        step += int(self.word(step).tag == "DT")
        if "third side" in held and self.said(step, "third", "side"):
            then = step + 2
            then += 3 if self.said(then, "of") and self.word(then + 1).tag == "DT" and self.word(then + 2).lemma == "triangle" else 0
            yield held["third side"][0], then, state

    def _angle_between(self, at: int, state: State) -> Iterator[Way]:
        """"the angle between the planes E1 and E2", "the angle between the vectors u and v"."""
        import sympy as sp

        at += int(self.word(at).low == "acute")
        if not (self.word(at).lemma == "angle" and self.said(at + 1, "between")):
            return
        at += 2 + int(self.word(at + 2).tag == "DT")
        at += int(self.word(at).low == "two")
        planes = self.word(at).lemma == "plane"
        if not planes and self.word(at).lemma != "vector":
            return
        rows = self.math(at + 1, state)
        then = at + 2
        if len(rows) == 1 and self.said(then, "and"):
            rows, then = [*rows, *self.math(then + 1, state)], then + 2
        if len(rows) != 2:
            return
        if planes:
            letters = sp.symbols("x y z")
            if not all(isinstance(one, sp.Eq) and (one.lhs - one.rhs).is_polynomial(*letters) and sp.Poly(one.lhs - one.rhs, *letters).total_degree() == 1 for one in rows):
                return
            ways = [sp.Matrix([sp.diff(one.lhs - one.rhs, letter) for letter in letters]) for one in rows]
        elif all(getattr(one, "is_Matrix", False) and one.shape[1] == 1 for one in rows) and rows[0].shape == rows[1].shape:
            ways = rows
        else:
            return
        sizes = [sp.sqrt(one.dot(one)) for one in ways]
        if 0 in sizes:
            return
        cosine = sp.radsimp(ways[0].dot(ways[1]) / (sizes[0] * sizes[1]))
        angle = sp.acos(abs(cosine) if planes else cosine)
        yield (angle * 180 / sp.pi if any(one.lemma == "degree" for one in self.words[then:]) else angle), then, state

    def _of_a_fitted_circle(self, at: int, state: State) -> Iterator[Way]:
        """"the radius of the circle inscribed in triangle ABC", "the area of the circle circumscribed about it"."""
        import sympy as sp

        name = self.word(at).lemma
        if name not in ("radius", "diameter", "area", "circumference") or not self.said(at + 1, "of") or self.word(at + 2).tag != "DT" or self.word(at + 3).lemma != "circle":
            return
        step = at + 4 + 2 * int(self.said(at + 4, "that", "is") or self.said(at + 4, "which", "is"))
        how = self.word(step).low
        if (how, self.word(step + 1).low) not in (("inscribed", "in"), ("circumscribed", "about"), ("circumscribed", "around")):
            return
        for figure, then, now in self.the_figure(step + 2, state):
            area, round_it, sides = figure.named("area"), figure.named("perimeter"), figure.named("side")
            if "triangle" in figure.kind and len(area) == len(round_it) == 1 and len(sides) == 3:
                size = 2 * area[0] / round_it[0] if how == "inscribed" else sp.Mul(*sides) / (4 * area[0])
                yield {"radius": size, "diameter": 2 * size, "area": sp.pi * size ** 2, "circumference": 2 * sp.pi * size}[name], then, now

    def _most_it_can_be(self, at: int, state: State) -> Iterator[Way]:
        """"the largest possible area of the rectangle": the most its measure can be with what is told of it."""
        import sympy as sp

        from core.reasoning.numbers_described import Told, known_outright, least_or_greatest

        if self.word(at).tag != "DT" or not (end := which_end(self.word(at + 1).low)):
            return
        step = at + 2 + int(self.word(at + 2).low == "possible")
        if step == at + 2 and self.word(at + 1).low not in ("maximum", "minimum"):
            return
        for size, then, now in self.measured(step, state) if self.word(step).tag == "DT" else self._undetermined(step, state):
            if not getattr(size, "is_Symbol", False):
                continue
            book = known_outright(now.told())
            if size in book:
                continue
            for figure in reversed(now.figures):
                made = next((row.rhs for row in figure.relations if isinstance(row, sp.Eq) and row.lhs == size), None)
                if made is None:
                    continue
                made = made.subs(book)
                free = made.free_symbols
                rows = [came for row in (*figure.relations, *now.relations) if isinstance(row, sp.Eq) and (came := row.subs(book)) not in (True, False)
                        and came.free_symbols and came.free_symbols <= free]
                rows = list(dict.fromkeys(rows))
                if len(free) == 2 and len(rows) == 1:
                    try:
                        yield least_or_greatest(made, Told(rows, {one: Things(one, whole=False, low=0, tests=(_open_beside_nought,)) for one in free}), greatest=end > 0), then, now
                    except NoOneValueError:
                        continue
                break

    def _undetermined(self, at: int, state: State) -> Iterator[Way]:
        """A measure named without its article: "(the largest possible) area of the rectangle"."""
        turned = type(self)([*self.words[:at - 1], Word("the", "the", "DT"), *self.words[at:]], self.functions)
        yield from turned.measured(at - 1, state)
