"""Points and curves asked about in words: "the distance between (2,1) and (5,5)", "the radius of the circle with equation ...", "(3, pi/2) in rectangular coordinates".

The words name a measure, the points or the curve it is of, and nothing else; what the measure comes to is worked out from the equation or the
points by `core/reasoning/curves_on_the_plane.py`. A sentence that says anything more is left alone.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from core.cognition.figures_and_sums import Figures
from core.cognition.words_of_numbers import OrderedNumbers, State, Way, Word, is_value, verb_is
from core.reasoning.curves_on_the_plane import Curve, area_within, curve_of, distance, from_polar, into_polar, midpoint, where_it_crosses

__all__ = ["CURVES", "OnThePlane"]

CURVES = frozenset({"line", "circle", "ellipse", "parabola", "hyperbola"})
_DRAWN = CURVES | {"graph", "curve", "equation", "region"}
_CORNERS = {"triangle": 3, "quadrilateral": 4, "square": 4, "rectangle": 4, "parallelogram": 4, "trapezoid": 4, "rhombus": 4, "pentagon": 5, "hexagon": 6}
_POINTS = frozenset({"point", "vertex", "corner", "endpoint", "coordinate"})


class OnThePlane(Figures):
    """What is asked of points and of the curves an equation draws."""

    def measured_on_the_plane(self, at: int, state: State) -> Iterator[Way]:
        """"the distance between A and B", "the x-intercept of the line ...", "the length of the major axis of the ellipse ..."."""
        at += int(self.word(at).tag == "DT")
        for end in range(at + 1, min(at + 6, len(self.words))):
            if self.word(end).low in ("of", "between", "from", "for"):
                yield from self._the_measure_named(self.words[at:end], end, state)
                break

    def _the_measure_named(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        head, before = run[-1], [one for one in run[:-1] if one.low not in ("-", "exact")]
        if head.lemma == "length" and not before and self.said(at, "of", "the") and self.word(at + 3).lemma == "axis" and self.said(at + 4, "of"):
            before, head, at = [self.word(at + 2)], self.word(at + 3), at + 4
        name = "-".join([*(one.tex.strip() if one.tag == "MATH" else one.low for one in before), head.lemma])
        if head.lemma == "distance" and not before and self.said(at, "between", "the") and self.said(at + 3, "of"):
            # "The distance between the foci of the ellipse ..."
            for curve, _, then, now in self._a_curve(at + 4, state):
                ends = curve.measures.get(self.word(at + 2).lemma) or curve.measures.get({"foci": "focus", "vertices": "vertex"}.get(self.word(at + 2).low, ""))
                if isinstance(ends, tuple) and len(ends) == 2 and isinstance(ends[0], tuple):
                    yield distance(*ends), then, now
        if head.lemma == "distance" and not before and self.word(at).low in ("between", "from"):
            for points, then in self._points(at + 1, 2, to=self.said(at, "from")):
                yield distance(*points), then, state
        elif head.lemma == "midpoint" and not before and self.said(at, "of"):
            for points, then in self._ends_of_a_segment(at + 1):
                yield OrderedNumbers(midpoint(*points)), then, state
        elif head.lemma == "length" and not before and self.said(at, "of"):
            for points, then in self._ends_of_a_segment(at + 1):
                yield distance(*points), then, state
        elif head.lemma == "area" and not before and self.said(at, "of"):
            yield from self._area_of_a_figure(at + 1, state)
        elif head.lemma in ("slope", "gradient") and not before and self.said(at, "of"):
            for (one, other), then in self._ends_of_a_segment(at + 1):
                if len(one) == 2 and one[0] != other[0]:
                    yield (other[1] - one[1]) / (other[0] - one[0]), then, state
        if self.word(at).low in ("of", "for"):
            for curve, equation, then, now in self._a_curve(at + 1, state):
                yield from self._of_the_curve(name, head, curve, equation, then, now)

    # ---- points

    def _a_point(self, at: int) -> tuple[Any, ...] | None:
        found = self.math(at, State())
        return found[0] if len(found) == 1 and isinstance(found[0], tuple) and all(map(is_value, found[0])) else None

    def _points(self, at: int, many: int, *, to: bool = False) -> Iterator[tuple[tuple[tuple[Any, ...], ...], int]]:
        """"(1,2) and (4,6)", "the points (1,2) and (4,6)", "the point (1,2) to the point (4,6)"."""
        found: list[tuple[Any, ...]] = []
        while len(found) < many:
            at += int(self.word(at).tag == "DT")
            at += int(self.word(at).lemma in _POINTS)
            at += int(self.said(at, "at"))
            if self.word(at).tag == "MATH" and len(several := self.math(at, State())) > 1 and all(isinstance(one, tuple) and all(map(is_value, one)) for one in several):
                found += several
                at += 1
            elif (one := self._a_point(at)) is not None:
                found.append(one)
                at += 1
            else:
                return
            if len(found) < many:
                step = at + int(self.said(at, ","))
                step += int(self.word(step).low in (("and", "to") if to else ("and",)))
                if step == at:
                    return
                at = step
        if len(found) == many and len({len(one) for one in found}) == 1:
            yield tuple(found), at

    def _ends_of_a_segment(self, at: int) -> Iterator[tuple[tuple[tuple[Any, ...], ...], int]]:
        """"the line segment whose endpoints are A and B", "the line through A and B", "the segment joining A to B"."""
        at += int(self.word(at).tag == "DT")
        begins = at
        while self.word(at).lemma in ("line", "segment"):
            at += 1
        if at == begins:
            return
        at += 2 if self.word(at).low in ("that", "which") and self.word(at + 1).tag.startswith("VB") and self.word(at + 1).lemma == "be" else int(self.word(at).low in ("that", "which"))
        if self.word(at).tag in ("VBG", "VBN", "VBZ", "NN", "JJ") and any(verb_is(self.word(at).lemma, one) for one in ("join", "connect", "pass", "contain", "go")):
            at += 1
            at += int(self.word(at).low in ("through", "by"))
        elif self.word(at).low in ("through", "between", "from"):
            at += 1
        elif self.word(at).low in ("with", "whose", "having") and self.word(at + 1).lemma == "endpoint":
            at += 2
            at += int(self.word(at).lemma == "be")
            at += int(self.said(at, "at"))
        else:
            return
        yield from self._points(at, 2, to=True)

    def _area_of_a_figure(self, at: int, state: State) -> Iterator[Way]:
        at += int(self.word(at).tag == "DT")
        many = _CORNERS.get(self.word(at).lemma)
        if many is None:
            return
        at += 1
        if self.word(at).low in ("with", "whose", "having") and self.word(at + 1).lemma in _POINTS:
            step = at + 2 + int(self.word(at + 2).lemma == "be")
            for points, then in self._points(step, many):
                if (area := area_within(points)) is not None:
                    yield area, then, state

    # ---- curves

    def _a_curve(self, at: int, state: State) -> Iterator[tuple[Curve, Any, int, State]]:
        """The curve that is spoken of, and its equation."""
        import sympy as sp

        across, up = sp.symbols("x y")
        for equation, then in self._equation_of_a_curve(at, state):
            curve = curve_of(equation, across, up) if equation.free_symbols <= {across, up} else None
            if curve is not None and all(self.word(step).lemma not in CURVES - {curve.kind} for step in range(at, then)):
                yield curve, equation, then, state

    def _equation_of_a_curve(self, at: int, state: State) -> Iterator[tuple[Any, int]]:
        """"the circle with equation E", "the ellipse E", "the graph of E", "the parabola whose equation is E"."""
        import sympy as sp

        begins, named = at, None
        if self.word(at).low in ("the", "this") and self.word(at + 1).lemma in CURVES:
            for said, found in reversed(state.spoken):
                if said == self.word(at + 1).lemma:
                    yield found[0], at + 2
                    break
        while at - begins < 9 and self.word(at).tag != "MATH":
            word = self.word(at)
            if word.lemma in CURVES:
                if named is not None:
                    return
                named = word.lemma
            elif not (word.lemma in _DRAWN or word.tag == "DT" or word.low in ("with", "whose", "of", "by", "is", "that", "has", ":", "having") or
                      word.tag in ("VBN", "VBG", "JJ") and any(verb_is(word.lemma, one) for one in ("give", "define", "describe", "graph", "enclose", "represent", "follow"))):
                return
            at += 1
        if at == begins:
            return
        found = self.math(at, state)
        if len(found) == 1 and isinstance(found[0], sp.Eq):
            yield found[0], at + 1

    def _of_the_curve(self, name: str, head: Word, curve: Curve, equation: Any, then: int, now: State) -> Iterator[Way]:
        import sympy as sp

        across, up = sp.symbols("x y")
        for axis, other in ((across, up), (up, across)):
            if name == f"{axis}-intercept":
                crossings = where_it_crosses(equation, axis, other)
                if crossings and (len(crossings) == 1 or head.tag == "NNS"):
                    yield (crossings[0] if len(crossings) == 1 else crossings), then, now
                return
        found = curve.measures.get(name.replace("-", " ")) if name != "directrix" else None
        if found is None:
            return
        if isinstance(found, tuple) and isinstance(found[0], tuple):
            if head.tag == "NNS":
                yield tuple(OrderedNumbers(one) for one in found), then, now
        elif isinstance(found, tuple):
            yield OrderedNumbers(found), then, now
        else:
            yield found, then, now

    # ---- a point under another name

    def _in_coordinates(self, at: int) -> tuple[str, int] | None:
        """"in rectangular coordinates", "to polar coordinates": which kind."""
        kind, step = self.word(at + 1).low, at + 2
        if self.word(at).low not in ("in", "to", "from", "into") or kind not in ("rectangular", "polar", "cartesian", "spherical", "cylindrical"):
            return None
        step += int(self.word(step).lemma in ("coordinate", "form"))
        return "rectangular" if kind == "cartesian" else kind, step

    def another_name_for_a_point(self, at: int, state: State) -> Iterator[Way]:
        """"the point P in polar coordinates to rectangular coordinates", "P from rectangular to polar"."""
        at += int(self.word(at).tag == "DT")
        at += int(self.word(at).lemma in _POINTS)
        point = self._a_point(at)
        if point is None:
            return
        at += 1 + int(self.said(at + 1, ","))
        if self.word(at).tag == "WDT" and self.word(at + 1).lemma == "be":
            at += 2
        first = self._in_coordinates(at)
        if first is None:
            return
        at = first[1] + int(self.said(first[1], ","))
        second = self._in_coordinates(at)
        if second is None:
            return
        came = _renamed(point, first[0], second[0])
        if came is not None:
            yield OrderedNumbers(came), second[1], state


def _renamed(point: tuple[Any, ...], here: str, there: str) -> tuple[Any, ...] | None:
    import sympy as sp

    if here == "polar" and there == "rectangular" and len(point) == 2:
        return from_polar(*point)
    if here == "rectangular" and there == "polar" and len(point) == 2:
        return into_polar(*point)
    if here == "cylindrical" and there == "rectangular" and len(point) == 3:
        return (*from_polar(*point[:2]), point[2])
    if here == "rectangular" and there == "cylindrical" and len(point) == 3 and (flat := into_polar(*point[:2])) is not None:
        return (*flat, point[2])
    if here == "spherical" and there == "rectangular" and len(point) == 3:
        length, turn, down = point
        return (*from_polar(length * sp.sin(down), turn), sp.simplify(length * sp.cos(down)))
    if here == "rectangular" and there == "spherical" and len(point) == 3 and (flat := into_polar(*point[:2])) is not None:
        length = distance(point, (0, 0, 0))
        return length, flat[1], sp.acos(sp.radsimp(point[2] / length))
    return None
