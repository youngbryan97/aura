"""Graphs told of in words, and what is shared out in a ratio: "the graph of f has vertical asymptotes at x = a and x = b", "two numbers are in the
ratio 3 to 5 and their sum is 40", "how many four-digit integers can be formed from the digits 3, 3, 7 and 8".

Each sentence is read to its last word or not at all. What it names is worked out by `core/reasoning`.
"""
from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from core.cognition.in_another_form import InAnotherForm
from core.cognition.on_the_plane import CURVES
from core.cognition.words_of_numbers import (
    Condition,
    OrderedNumbers,
    State,
    Way,
    end_of_two,
    is_value,
    kind_named,
    verb_is,
    which_end,
)
from core.reasoning.curves_on_the_plane import curve_of
from core.reasoning.forms_of_an_expression import grows_past_every_bound

__all__ = ["GraphsAndShares"]


class GraphsAndShares(InAnotherForm):
    """What is said and asked of graphs, of ratios and of the digits a number is made from."""

    def measured_on_the_plane(self, at: int, state: State) -> Iterator[Way]:
        yield from super().measured_on_the_plane(at, state)
        yield from self._one_of_those(at, state)

    def said_in_another_form(self, at: int, state: State) -> Iterator[Way]:
        yield from super().said_in_another_form(at, state)
        yield from self._drawn_as(at, state)
        yield from self._where_it_shoots_up(at, state)
        yield from self._goes_through(at, state)
        yield from self._named_by_its_place(at, state)
        yield from self._where_they_meet(at, state)
        yield from self._only_a_function(at, state)
        yield from self._shared_out(at, state)

    def _drawn_as(self, at: int, state: State) -> Iterator[Way]:
        """"the graph of r = 4 cos θ is a circle": which curve is meant from here on."""
        import sympy as sp

        across, up = sp.symbols("x y")
        for equation, then in self._an_equation(at, state):
            if self.word(then).lemma != "be" or self.word(then + 1).tag != "DT":
                continue
            if (flat := _without_angles(equation)) is not None and (curve := curve_of(flat, across, up)) is not None and curve.kind == self.word(then + 2).lemma:
                yield Condition(), then + 3, replace(state, spoken=(*state.spoken, (curve.kind, (flat,))))

    def _where_it_shoots_up(self, at: int, state: State) -> Iterator[Way]:
        """"the graph of E has vertical asymptotes at x = a and x = b"."""
        import sympy as sp

        for equation, then in self._an_equation(at, state):
            if self.word(then).lemma != "have":
                continue
            then += 1 + int(self.word(then + 1).tag in ("DT", "CD"))
            if not (self.said(then, "vertical") and self.word(then + 1).lemma == "asymptote" and self.word(then + 2).low in ("at", ",")):
                continue
            places = grows_past_every_bound(equation.rhs, sp.Symbol("x")) if equation.lhs.is_Symbol or isinstance(equation.lhs, sp.core.function.AppliedUndef) else None
            rows, end = [], then + 3
            while self.word(end).tag == "MATH":
                rows += self.math(end, state)
                end += 1
                step = end + int(self.said(end, ","))
                step += int(self.said(step, "and"))
                end = step if self.word(step).tag == "MATH" else end
            if not rows or places is None or not all(isinstance(row, sp.Eq) and row.lhs == sp.Symbol("x") for row in rows) or len(rows) != len(places):
                continue
            if len(rows) == 1:
                yield Condition((sp.Eq(rows[0].rhs, places[0], evaluate=False),)), end, state
            else:
                yield Condition((sp.Or(*(sp.And(*(sp.Eq(row.rhs, one) for row, one in zip(rows, order, strict=True))) for order in itertools.permutations(places))),)), end, state

    def _an_equation(self, at: int, state: State) -> Iterator[tuple[Any, int]]:
        """"the graph of y = ...", "the equation ...", "a parabola with equation ..."."""
        import sympy as sp

        begins = at
        while at - begins < 6 and self.word(at).tag != "MATH":
            word = self.word(at)
            if not (word.tag in ("DT", "IN") or word.lemma in ("graph", "equation", "function", "curve", "parabola", "line", "circle", "quadratic", "linear") or word.tag == "VBN"):
                return
            at += 1
        found = self.math(at, state)
        if len(found) == 1 and isinstance(found[0], sp.Eq):
            yield found[0], at + 1

    def _goes_through(self, at: int, state: State) -> Iterator[Way]:
        """"a parabola with equation E passes through the points A and B", "the graph of E contains the point A"."""
        import sympy as sp

        across, up = sp.symbols("x y")
        for equation, then in self._an_equation(at, state):
            word = self.word(then)
            if not (word.tag.startswith("VB") and (any(verb_is(word.lemma, one) for one in ("pass", "go", "run")) and self.said(then + 1, "through") or verb_is(word.lemma, "contain"))):
                continue
            then += 1 + int(self.said(then + 1, "through"))
            for many in (1, 2, 3):
                for points, end in self._points(then, many):
                    if all(len(one) == 2 for one in points) and {across, up} <= equation.free_symbols:
                        yield Condition(tuple(sp.Eq(equation.lhs.subs({across: x, up: y}), equation.rhs.subs({across: x, up: y}), evaluate=False) for x, y in points)), end, state

    def _points_in_common(self, at: int, state: State) -> Iterator[Way]:
        """"how many points of intersection are there between the graphs of E and F"."""
        import sympy as sp

        if not (self.word(at).lemma == "point" and self.said(at + 1, "of", "intersection")):
            return
        at += 3
        at += 2 * int(self.word(at).lemma == "be" and self.said(at + 1, "there"))
        if self.word(at).low not in ("between", "of", "for"):
            return
        at += 1 + int(self.word(at + 1).tag == "DT")
        at += 2 * int(self.word(at).lemma in ("graph", "curve", "line") and self.said(at + 1, "of"))
        at += int(self.word(at).tag == "DT")
        at += int(self.word(at).low == "following")
        at += int(self.word(at).lemma in ("equation", "function", "graph", "curve"))
        at += int(self.word(at).low == ":")
        rows = self.math(at, state)
        if len(rows) == 1 and self.said(at + 1, "and"):
            rows, at = [*rows, *self.math(at + 2, state)], at + 2
        across = sp.Symbol("x", real=True)
        if len(rows) != 2 or not all(isinstance(one, sp.Eq) and one.lhs == sp.Symbol("y") and one.rhs.free_symbols <= {sp.Symbol("x")} for one in rows):
            return
        met = sp.solveset((rows[0].rhs - rows[1].rhs).subs(sp.Symbol("x"), across), across, sp.S.Reals)
        if isinstance(met, sp.FiniteSet) or met is sp.S.EmptySet:
            yield sp.Integer(len(met)), at + 1, state

    def _where_they_meet(self, at: int, state: State) -> Iterator[Way]:
        """"the lines E, F and G meet at the same point", "the graphs of E and F intersect at (a,b)"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        if self.word(at).tag != "NNS" or self.word(at).lemma not in (*CURVES, "graph", "curve"):
            return
        at += 1 + int(self.said(at + 1, "of")) + int(self.word(at + 1).low == "with" and self.word(at + 2).lemma == "equation") * 2
        rows: list[Any] = []
        while self.word(at).tag == "MATH":
            rows += self.math(at, state)
            step = at + 1 + int(self.said(at + 1, ","))
            step += int(self.said(step, "and"))
            at = step if self.word(step).tag == "MATH" else at + 1
        at += int(self.word(at).tag == "DT" and self.word(at).low == "all")
        if len(rows) < 2 or not all(isinstance(one, sp.Eq) for one in rows) or not any(verb_is(self.word(at).lemma, one) for one in ("intersect", "meet", "cross")):
            return
        at += 1
        if self.word(at).low not in ("at", "in"):
            return
        across, up = sp.symbols("x y")
        at += 1 + int(self.word(at + 1).tag == "DT")
        if self.word(at).low in ("same", "one", "single", "common") and self.word(at + 1).lemma == "point":
            place, end = (sp.Symbol("x_met"), sp.Symbol("y_met")), at + 2
        else:
            at += int(self.word(at).lemma == "point")
            found = self.math(at, state)
            if len(found) != 1 or not isinstance(found[0], tuple) or len(found[0]) != 2 or not all(map(is_value, found[0])):
                return
            place, end = found[0], at + 1
        yield Condition(tuple(sp.Eq(one.lhs.subs({across: place[0], up: place[1]}, simultaneous=True), one.rhs.subs({across: place[0], up: place[1]}, simultaneous=True), evaluate=False)
                              for one in rows)), end, state

    def _only_a_function(self, at: int, state: State) -> Iterator[Way]:
        """"f is a function and f^(-1) is the inverse of f": the names say as much already."""
        while self.word(at).tag == "MATH" and self.word(at + 1).low == "is" and self.word(at + 2).tag == "DT":
            step = at + 3
            while self.word(step).low in ("invertible", "one", "-", "to"):
                step += 1
            if self.word(step).lemma == "function":
                step += 1
            elif self.word(at).tex.replace(" ", "").endswith("^{-1}") and self.word(at + 3).lemma == "inverse":
                step = at + 4 + int(self.word(at + 4).lemma == "function")
                if not (self.said(step, "of") and self.word(step + 1).tag == "MATH" and self.word(at).tex.strip().startswith(self.word(step + 1).tex.strip())):
                    return
                step += 2
            else:
                return
            yield Condition(), step, state
            if not self.said(step, "and"):
                return
            at = step + 1

    def _shared_out(self, at: int, state: State) -> Iterator[Way]:
        """"Two complementary angles are in the ratio 4:1", "Three positive integers have a sum of 60 and are in the ratio 1:2:3"."""
        import sympy as sp

        begins = at + int(self.word(at).tag == "DT")
        many, step = self.number(begins)
        if self.word(begins).lemma == "pair" and self.said(begins + 1, "of"):
            many, step = sp.Integer(2), begins + 2
        if many is None or not many.is_Integer or not 2 <= many <= 6:
            return
        adds_to, whole = None, False
        while self.word(step).low in ("positive", "complementary", "supplementary", "natural", "whole"):
            adds_to = {"complementary": 90, "supplementary": 180}.get(self.word(step).low, adds_to)
            whole = whole or self.word(step).low != "positive"
            step += 1
        head = self.word(step).lemma
        if self.word(step).tag != "NNS" or (head == "angle") != (adds_to is not None) or head != "angle" and kind_named(head) not in ("integer", "number"):
            return
        names = tuple(sp.Symbol(f"n__{state.fresh + place}") for place in range(int(many)))
        now = replace(state, fresh=state.fresh + int(many), spoken=(*state.spoken, (head, names)))
        step += 1
        rows: list[Any] = [sp.Eq(sp.Add(*names), adds_to, evaluate=False)] if adds_to else []
        shared = False
        for _ in range(2):
            if self.word(step).lemma == "be" and (came := self._parts(step + 1)) is not None and len(came[0]) == len(names) and not shared:
                rows += [sp.Eq(one * came[0][0], names[0] * part, evaluate=False) for one, part in zip(names[1:], came[0][1:], strict=True)]
                step, shared = came[1], True
            elif self.word(step).lemma == "have" and self.word(step + 1).tag == "DT" and self.word(step + 2).lemma in ("sum", "product") and self.said(step + 3, "of"):
                total, then = self.number(step + 4)
                if total is None:
                    return
                rows.append(sp.Eq((sp.Add if self.word(step + 2).lemma == "sum" else sp.Mul)(*names), total, evaluate=False))
                step = then
            else:
                break
            if shared and len(rows) >= len(names):
                yield Condition(tuple(rows) + tuple(one > 0 for one in names)), step, now
            step += int(self.said(step, ","))
            step += int(self.said(step, "and"))

    def _parts(self, at: int) -> tuple[list[int], int] | None:
        """"in the ratio 4:1", "in a ratio of 7 to 2": the parts, and where the phrase ends."""
        if not (self.word(at).low == "in" and self.word(at + 1).tag == "DT" and self.word(at + 2).lemma == "ratio"):
            return None
        at += 3 + int(self.said(at + 3, "of"))
        if self.word(at).tag == "MATH" or re.fullmatch(r"\d+(?::\d+)+", self.word(at).low):
            written = re.sub(r"\\[,;!: ]|\s|\\text\{|[{}]", "", self.word(at).tex or self.word(at).low).replace("to", ":")
            return ([int(one) for one in written.split(":")], at + 1) if re.fullmatch(r"\d{1,6}(?::\d{1,6})+", written) else None
        parts = []
        while (came := self.number(at))[0] is not None and came[0].is_Integer:
            parts.append(int(came[0]))
            at = came[1]
            if self.word(at).low not in (":", "to"):
                break
            at += 1
        return (parts, at) if len(parts) > 1 else None

    def _one_of_those(self, at: int, state: State) -> Iterator[Way]:
        """"the smaller angle", "the least of these three integers", "the larger of the two": of the ones spoken of last."""
        import sympy as sp

        if self.word(at).tag != "DT" or not state.spoken:
            return
        end = which_end(self.word(at + 1).low) or end_of_two(self.word(at + 1).low)
        head, names = next(((said, held) for said, held in reversed(state.spoken) if len(held) > 1 and all(getattr(one, "is_Symbol", False) for one in held)), ("", ()))
        if not end or not names:
            return
        step = at + 2
        if self.said(step, "of", "the") or self.said(step, "of", "these"):
            step += 2
            many, then = self.number(step)
            step = then if many == len(names) else step
            step += int(self.word(step).lemma in (head, "number"))
        elif self.word(step).lemma in (head, "number"):
            step += 1
        else:
            return
        yield (sp.Max if end > 0 else sp.Min)(*names), step, state

    def _named_by_its_place(self, at: int, state: State) -> Iterator[Way]:
        """"the vertex of the parabola ... is (m,n)": each of its two numbers is the one written there."""
        import sympy as sp

        for one, then, now in self.measured_on_the_plane(at, state):
            if not isinstance(one, OrderedNumbers) or self.word(then).low != "is":
                continue
            for other in self.math(then + 1, now):
                if isinstance(other, tuple) and len(other) == len(one.coordinates) and all(map(is_value, other)):
                    yield Condition(tuple(sp.Eq(a, b, evaluate=False) for a, b in zip(other, one.coordinates, strict=True))), then + 2, now

    def _of_these_digits(self, at: int, state: State) -> Iterator[Way]:
        """"how many different four-digit integers can be formed using the digits 3, 3, 7 and 8", each of them used once."""
        import sympy as sp

        while self.word(at).low in ("different", "distinct", "positive", ","):
            at += 1
        many, then = self.number(at)
        if many is None or not self.said(then, "-", "digit"):
            return
        at = then + 2 + int(self.word(then + 2).low == "positive")
        if kind_named(self.word(at).lemma) not in ("integer", "number") or self.word(at + 1).tag != "MD" or not self.said(at + 2, "be"):
            return
        at += 3
        if not any(verb_is(self.word(at).lemma, one) for one in ("form", "make", "create", "write")):
            return
        at += 1
        if self.word(at).low not in ("using", "with", "from") or self.word(at + 1).tag != "DT":
            return
        at += 2 + int(self.word(at + 2).low in ("four", "three", "five", "six"))
        if self.word(at).lemma != "digit":
            return
        for digits, end, now in self.listed(at + 1, state):
            if len(digits) == many <= 9 and all(getattr(one, "is_Integer", False) and 0 <= one <= 9 for one in digits):
                yield sp.Integer(sum(order[0] != 0 for order in set(itertools.permutations(map(int, digits))))), end, now

    def _beyond_the_point(self, at: int, state: State) -> Iterator[Way]:
        """"how many zeros are there between the decimal point and the first nonzero digit of 7/400", "how many nonzero digits are to the right of the decimal point of N"."""
        import sympy as sp

        nonzero = self.word(at).low in ("nonzero", "non-zero") or self.said(at, "non", "-", "zero")
        at += (3 if self.said(at, "non", "-", "zero") else 1) if nonzero else 0
        noun = self.word(at).lemma
        if noun not in ("zero", "digit") or self.word(at + 1).lemma != "be":
            return
        at += 2 + int(self.said(at + 2, "there"))
        if noun == "zero" and self.said(at, "between", "the", "decimal", "point", "and", "the", "first"):
            at += 7
            step = 1 if self.word(at).low in ("nonzero", "non-zero") else 3 if self.said(at, "non", "-", "zero") else 0
            if not step or self.word(at + step).lemma != "digit" or self.word(at + step + 1).low not in ("of", "in"):
                return
            at += step + 2
        elif noun == "digit" and self.said(at, "to", "the", "right", "of", "the", "decimal", "point") and self.word(at + 7).low in ("of", "in"):
            at += 8
        else:
            return
        for one, then, now in self.value(at, state):
            if not getattr(one, "is_Rational", False) or one <= 0:
                continue
            if noun == "zero":
                if one < 1:
                    yield sp.Integer(next(at for at in range(400) if one * 10 ** (at + 1) >= 1)), then, now
                continue
            places = next((at for at in range(400) if (one * 10 ** at).is_Integer), None)
            if places is not None:
                written = str(int(one * 10 ** places)).zfill(places)[-places:] if places else ""
                yield sp.Integer(sum(each != "0" for each in written) if nonzero else places), then, now

    def how_many_parts(self, at: int, state: State) -> Iterator[Way]:
        """"how many vertical asymptotes does the graph of E have"."""
        import sympy as sp

        yield from super().how_many_parts(at, state)
        yield from self._beyond_the_point(at, state)
        yield from self._of_these_digits(at, state)
        yield from self._points_in_common(at, state)
        if self.said(at, "vertical") and self.word(at + 1).lemma == "asymptote" and self.word(at + 2).lemma == "do":
            for equation, then in self._an_equation(at + 3, state):
                places = grows_past_every_bound(equation.rhs, sp.Symbol("x"))
                if places is not None and self.word(then).lemma == "have":
                    yield sp.Integer(len(places)), then + 1, state


def _without_angles(equation: Any) -> Any | None:
    """r = a cos θ + b sin θ + c by x and y; an equation that has them already as it is."""
    import sympy as sp

    across, up, far, angle = sp.symbols("x y r theta")
    if equation.free_symbols <= {across, up}:
        return equation
    if equation.lhs != far or not equation.rhs.free_symbols <= {angle}:
        return None
    wide, high = sp.Dummy(), sp.Dummy()
    inside = sp.expand(equation.rhs).subs({sp.cos(angle): wide, sp.sin(angle): high})
    if angle in inside.free_symbols or not inside.is_polynomial(wide, high) or sp.Poly(inside, wide, high).total_degree() > 1:
        return None
    flat, rest = sp.Poly(inside, wide, high), sp.Poly(inside, wide, high).coeff_monomial(1)
    if rest != 0:
        return None if flat.total_degree() else sp.Eq(across ** 2 + up ** 2, rest ** 2)
    return sp.Eq(across ** 2 + up ** 2, flat.coeff_monomial(wide) * across + flat.coeff_monomial(high) * up)
