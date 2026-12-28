"""Lines and other graphs told of by what is so of them: "a line with slope 3 that passes through (1,2)", "line m has the equation E",
"the graph of E is a parabola with vertex V", "at what point does the line cross the y-axis".

A line that was told of is held by its equation, so everything that can be asked of an equation can be asked of it.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from core.cognition.angles_and_corners import AnglesAndCorners
from core.cognition.on_the_plane import CURVES
from core.cognition.words_of_numbers import Condition, OrderedNumbers, State, Way, is_value, verb_is
from core.reasoning.curves_on_the_plane import curve_of, where_it_crosses
from core.reasoning.forms_of_an_expression import roots_together, same_whatever_the_letters

__all__ = ["LinesToldOf"]

_GOES = ("pass", "go", "run", "contain", "include")


class LinesToldOf(AnglesAndCorners):
    """What is said and asked of lines."""

    def measured_on_the_plane(self, at: int, state: State) -> Iterator[Way]:
        yield from super().measured_on_the_plane(at, state)
        yield from self._its_own(at, state)
        yield from self._these_roots(at, state)

    def said_in_another_form(self, at: int, state: State) -> Iterator[Way]:
        yield from super().said_in_another_form(at, state)
        yield from self._a_line_is_told_of(at, state)
        yield from self._a_named_line(at, state)
        yield from self._its_equation(at, state)
        yield from self._with_its_vertex(at, state)
        yield from self._has_roots(at, state)

    # ---- which line

    def _goes_through_points(self, at: int) -> int | None:
        """Where the points begin that something "passes through", "contains", "goes through"."""
        at += int(self.word(at).low in ("that", "which"))
        if not (self.word(at).tag.startswith("VB") and any(verb_is(self.word(at).lemma, one) for one in _GOES)):
            return at + 1 if self.word(at).low == "through" else None
        return at + 1 + int(self.said(at + 1, "through"))

    def _what_the_line_is_like(self, at: int, state: State) -> Iterator[tuple[Any, int, State]]:
        """What a line is like, from its first property on: a slope and a point, or two points."""
        import sympy as sp

        across, up = sp.symbols("x y")
        slope, points = None, []
        while True:
            step = at + int(self.word(at).low in ("with", "has", "having"))
            step += int(self.word(step).tag == "DT")
            if slope is None and step > at and self.word(step).lemma in ("slope", "gradient"):
                step += 1 + int(self.said(step + 1, "of"))
                found = next(((one, then, now) for one, then, now in self.one_number(step, state) if is_value(one)), None)
                if found is None:
                    return
                slope, at, state = found
            elif not points and (begins := self._goes_through_points(at)) is not None:
                came = next((each for many in (2, 1) for each in self._points(begins, many) if all(len(one) == 2 for one in each[0])), None)
                if came is None:
                    return
                points, at = list(came[0]), came[1]
            else:
                return
            if len(points) == 2 and slope is None and points[0][0] != points[1][0]:
                slope = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0])
            if slope is not None and points:
                yield sp.Eq(up, sp.expand(slope * (across - points[0][0]) + points[0][1])), at, state
                return
            at += int(self.said(at, ","))
            at += int(self.said(at, "and"))

    def _equation_of_a_curve(self, at: int, state: State) -> Iterator[tuple[Any, int]]:
        yield from super()._equation_of_a_curve(at, state)
        begins = at + int(self.word(at).tag == "DT")
        if self.word(begins).lemma == "line" and self.word(begins).tag == "NN":
            yield from ((equation, then) for equation, then, _ in self._what_the_line_is_like(begins + 1, state))

    def _a_line_is_told_of(self, at: int, state: State) -> Iterator[Way]:
        if self.word(at).tag == "DT" and self.word(at + 1).lemma == "line":
            for equation, then, now in self._what_the_line_is_like(at + 2, state):
                yield Condition(), then, replace(now, spoken=(*now.spoken, ("line", (equation,))))

    def _a_named_line(self, at: int, state: State) -> Iterator[Way]:
        """"line m has the equation E"; "lines m and n meet at P"."""
        import sympy as sp

        if self.word(at).low not in ("line", "lines") or self.word(at + 1).tag != "MATH":
            return
        named = [one for one in self.math(at + 1, state) if getattr(one, "is_Symbol", False)]
        if len(named) != 1:
            return
        step = at + 2
        if self.word(at).low == "line" and self.word(step).lemma == "have":
            step += 1 + int(self.word(step + 1).tag == "DT")
            if self.word(step).lemma == "equation":
                found = self.math(step + 1, state)
                if len(found) == 1 and isinstance(found[0], sp.Eq):
                    yield Condition(), step + 2, replace(state, spoken=(*state.spoken, (f"line {named[0]}", (found[0],))))
        elif self.said(step, "and") and self.word(step + 1).tag == "MATH":
            named += [one for one in self.math(step + 1, state) if getattr(one, "is_Symbol", False)]
            held = [next((what[0] for said, what in reversed(state.spoken) if said == f"line {one}"), None) for one in named]
            step += 2
            if len(held) == 2 and None not in held and any(verb_is(self.word(step).lemma, one) for one in ("intersect", "meet", "cross")) and self.said(step + 1, "at"):
                step += 2 + int(self.word(step + 2).tag == "DT")
                step += int(self.word(step).lemma == "point")
                point = self._a_point(step)
                if point is not None and len(point) == 2:
                    across, up = sp.symbols("x y")
                    yield Condition(tuple(sp.Eq(one.lhs.subs({across: point[0], up: point[1]}), one.rhs.subs({across: point[0], up: point[1]}), evaluate=False) for one in held)), step + 1, state

    def _its_equation(self, at: int, state: State) -> Iterator[Way]:
        """"the equation of this line can be written in the form y = mx + b"."""
        import sympy as sp

        if not (self.word(at).tag == "DT" and self.word(at + 1).lemma == "equation" and self.said(at + 2, "of") and self.word(at + 3).low in ("this", "the")):
            return
        kind = self.word(at + 4).lemma
        held = next((what[0] for said, what in reversed(state.spoken) if said == kind and kind in CURVES), None)
        step = at + 5 + int(self.word(at + 5).tag == "MD")
        if held is None or self.word(step).lemma != "be" or not self._puts_in_a_form(self.word(step + 1)):
            return
        step += 2
        if not (self.word(step).low in ("in", "as") and self.word(step + 1).tag == "DT" and self.word(step + 2).lemma == "form"):
            return
        up = sp.Symbol("y")
        for other in self.math(step + 3, state):
            if isinstance(other, sp.Eq) and other.lhs == up and up not in other.rhs.free_symbols:
                ways = sp.solve(held, up)
                if len(ways) == 1 and (rows := same_whatever_the_letters(ways[0], other.rhs)) is not None:
                    yield Condition(rows), step + 4, state

    # ---- what is asked of it

    def _its_own(self, at: int, state: State) -> Iterator[Way]:
        """"its y-intercept", where a line or another curve was spoken of."""
        import sympy as sp

        if self.word(at).low != "its":
            return
        held = next(((said, what[0]) for said, what in reversed(state.spoken) if said in CURVES), None)
        curve = curve_of(held[1], *sp.symbols("x y")) if held is not None and held[1].free_symbols <= set(sp.symbols("x y")) else None
        if held is None or curve is None:
            return
        for end in range(at + 2, min(at + 6, len(self.words)) + 1):
            run = [one for one in self.words[at + 1:end] if one.low != "-"]
            if run[-1].tag in ("NN", "NNS"):
                name = "-".join([*(one.tex.strip() if one.tag == "MATH" else one.low for one in run[:-1]), run[-1].lemma])
                yield from self._of_the_curve(name, run[-1], curve, held[1], end, state)

    def where_it_is_met(self, at: int, state: State) -> Iterator[Way]:
        """"at what point does the line ... intersect the y-axis"."""
        import sympy as sp

        if not (self.said(at, "at", "what", "point") and self.word(at + 3).lemma == "do"):
            return
        for equation, then in self._equation_of_a_curve(at + 4, state):
            if not any(verb_is(self.word(then).lemma, one) for one in ("intersect", "meet", "cross", "hit")) or self.word(then + 1).tag != "DT":
                continue
            name = [one for one in self.words[then + 2:then + 5] if one.low != "-"]
            if len(name) < 2 or name[1].lemma != "axis":
                continue
            across, up = sp.symbols("x y")
            axis = {"x": across, "y": up}.get(name[0].tex.strip() if name[0].tag == "MATH" else name[0].low)
            met = where_it_crosses(equation, axis, up if axis == across else across) if axis is not None else []
            if met and len(met) == 1:
                yield ("value", OrderedNumbers((met[0], sp.Integer(0)) if axis == across else (sp.Integer(0), met[0]))), then + 4 + int(self.word(then + 3).low == "-"), state

    # ---- a parabola by its vertex, a quadratic by its roots

    def _with_its_vertex(self, at: int, state: State) -> Iterator[Way]:
        """"the graph of E is a parabola with vertex V which passes through P"."""
        import sympy as sp

        across, up = sp.symbols("x y")
        for equation, then in self._an_equation(at, state):
            if not (self.word(then).lemma == "be" and self.word(then + 1).tag == "DT" and self.word(then + 2).lemma == "parabola") or equation.lhs != up:
                continue
            then, rows, told = then + 3, [], 0
            while True:
                begins = then
                if self.word(then).low in ("with", "whose", "has", "having") and self.word(then + 1).lemma == "vertex":
                    then += 2 + int(self.word(then + 2).lemma in ("be", "at"))
                    point = self._a_point(then)
                    if point is None or len(point) != 2:
                        break
                    rows += [sp.Eq(equation.rhs.subs(across, point[0]), point[1], evaluate=False), sp.Eq(sp.diff(equation.rhs, across).subs(across, point[0]), 0, evaluate=False)]
                    then += 1
                elif (first := self._goes_through_points(then)) is not None:
                    came = next((each for many in (3, 2, 1) for each in self._points(first, many) if all(len(one) == 2 for one in each[0])), None)
                    if came is None:
                        break
                    rows += [sp.Eq(equation.rhs.subs(across, x), y, evaluate=False) for x, y in came[0]]
                    then = came[1]
                if then == begins:
                    break
                told += 1
                step = then + int(self.said(then, ","))
                step += int(self.said(step, "and"))
                if step == len(self.words) or self._goes_through_points(step) is None and self.word(step).low not in ("with", "whose", "has"):
                    break
                then = step
            if told:
                yield Condition(tuple(rows)), then, state

    def _has_roots(self, at: int, state: State) -> Iterator[Way]:
        """"the quadratic E has two real roots": the roots spoken of from here on."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        while self.word(at).lemma in ("quadratic", "polynomial", "equation", "function", "cubic", "expression"):
            at += 1
        found = self.math(at, state) if self.word(at).tag == "MATH" else []
        if len(found) != 1 or self.word(at + 1).lemma != "have":
            return
        equation = found[0] if isinstance(found[0], sp.Eq) else sp.Eq(found[0], 0, evaluate=False) if is_value(found[0]) else None
        many, step = self.number(at + 2)
        real = False
        while self.word(step).low in ("real", "distinct", "different", "complex"):
            real = real or self.word(step).low == "real"
            step += 1
        if equation is None or many is None or self.word(step).lemma not in ("root", "solution", "zero") or len(equation.free_symbols) != 1:
            return
        letter, = equation.free_symbols
        gap = equation.lhs - equation.rhs
        if not gap.is_polynomial(letter) or sp.degree(gap, letter) != many or many > 6:
            return
        names = tuple(sp.Symbol(f"n__{state.fresh + place}") for place in range(int(many)))
        rows = roots_together(equation, letter, names)
        if rows is not None:
            yield Condition(rows), step + 1, replace(state, fresh=state.fresh + int(many), spoken=(*state.spoken, ("root", names)))

    def _these_roots(self, at: int, state: State) -> Iterator[Way]:
        if self.word(at).low not in ("these", "the", "those", "its", "their"):
            return
        step = at + 1 + int(self.said(at + 1, "two"))
        if self.word(step).tag == "NNS" and self.word(step).lemma in ("root", "solution", "zero") and self.word(step + 1).low not in ("of", "to"):
            held = next((names for said, names in reversed(state.spoken) if said == "root"), None)
            if held is not None:
                yield held, step + 1, state
