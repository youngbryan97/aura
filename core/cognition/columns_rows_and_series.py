"""Matrices, series and graphs told of in words: "the matrix that turns the plane by 30 degrees", "an infinite series with common ratio 1/4 and sum 40",
"the graph of f has vertical asymptotes at x = a and x = b", "x is doubled, then increased by 5, and the result is 11".

Each sentence is read to its last word or not at all. What it names is worked out by `core/reasoning`.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from core.cognition.graphs_and_shares import GraphsAndShares
from core.cognition.words_of_numbers import (
    Condition,
    State,
    Way,
    Word,
    is_value,
    kind_named,
    operation_named,
    verb_is,
)
from core.reasoning.numbers_that_fit import Things
from core.reasoning.turned_and_projected import onto, over, turn

__all__ = ["ColumnsRowsAndSeries"]

_SERIES = "infinite geometric series"
#: What an infinite geometric series is made of, by the names it goes by.
_OF_A_SERIES = {"first term": 0, "common ratio": 1, "ratio": 1, "sum": 2}


def _is_column(one: Any) -> bool:
    return bool(getattr(one, "is_Matrix", False)) and one.shape[1] == 1


class ColumnsRowsAndSeries(GraphsAndShares):
    """What is said and asked of matrices and of endless series."""

    def measured_on_the_plane(self, at: int, state: State) -> Iterator[Way]:
        yield from super().measured_on_the_plane(at, state)
        at += int(self.word(at).tag == "DT")
        yield from self._matrix_of_a_move(at, state)
        yield from self._projected(at, state)
        yield from self._between_planes(at, state)
        yield from self._undone_in_remainders(at, state)
        yield from self._part_of_a_series(at, state)

    def said_in_another_form(self, at: int, state: State) -> Iterator[Way]:
        yield from super().said_in_another_form(at, state)
        yield from self._apart(at, state)
        yield from self._true_of_every_one(at, state)
        yield from self._a_series_told_of(at, state)
        yield from self._done_in_turn(at, state)
        yield from self._shared_with_a_letter(at, state)
        yield from self._what_somebody_knows(at, state)

    def _what_somebody_knows(self, at: int, state: State) -> Iterator[Way]:
        """"Tom knows that 8 = 2^(r+1)", "It is given that ...", "We are told that ...": what is known is so."""
        for step in range(at + 1, min(at + 5, len(self.words) - 1)):
            word = self.word(step)
            if word.low == "that" and word.tag == "IN" and any(verb_is(self.word(step - 1).lemma, one) for one in ("know", "give", "tell", "note", "find", "see")):
                if self.word(step - 1).tag.startswith("VB") and all(one.tag in ("NNP", "PRP", "DT", "NN", "VBP", "VBZ", "VBD") for one in self.words[at:step - 1]):
                    yield from self.clauses(step + 1, state)
                return

    def what_if_there_is_none(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        """"If the inverse does not exist, then enter the zero matrix"."""
        import sympy as sp

        if state.asked is None or not self.said(at, "if") or self.word(at + 1).tag != "DT" or self.word(at + 2).lemma != "inverse":
            return
        at += 3
        if not (self.word(at).lemma == "do" and self.word(at + 1).low in ("not", "n't") and self.word(at + 2).lemma == "exist"):
            return
        at += 3 + int(self.said(at + 3, ","))
        at += int(self.said(at, "then"))
        if not any(verb_is(self.word(at).lemma, one) for one in ("enter", "write", "give", "answer", "state")):
            return
        at += 1 + int(self.word(at + 1).tag == "DT")
        if self.word(at).low == "zero" and self.word(at + 1).lemma == "matrix":
            what = state.asked[1]
            size = what[1] if isinstance(what, tuple) and what[:1] == ("no inverse",) else 0
            yield replace(state, asked=("value", sp.zeros(size, size))) if size else state, at + 2

    # ---- matrices

    def _matrix_of_a_move(self, at: int, state: State) -> Iterator[Way]:
        """"the matrix that corresponds to rotating about the origin by an angle of A counter-clockwise", "the matrix for reflecting over V"."""
        if self.word(at).lemma != "matrix":
            return
        at += 1
        if self.word(at).low in ("that", "which") and verb_is(self.word(at + 1).lemma, "correspond") or self.word(at).tag == "VBG" and verb_is(self.word(at).lemma, "correspond"):
            at += 1 + int(self.word(at).tag != "VBG")
        if self.word(at).low not in ("for", "to", "of"):
            return
        move, at = self.word(at + 1), at + 2
        if any(verb_is(move.lemma, one) for one in ("project", "reflect")):
            made = onto if verb_is(move.lemma, "project") else over
            if self.word(at).low in ("onto", "over", "across", "in", "about", "on"):
                at += 1 + 2 * int(self.said(at + 1, "the", "vector"))
                yield from ((made(one), at + 1, state) for one in self.math(at, state) if _is_column(one) and made(one) is not None)
        elif verb_is(move.lemma, "rotate"):
            angle, way, centre = None, 0, False
            while at < len(self.words):
                if self.said(at, "about", "the", "origin") or self.said(at, "around", "the", "origin"):
                    centre, at = True, at + 3
                elif self.word(at).tag == "MATH" and angle is None and len(found := self.math(at, state)) == 1 and is_value(found[0]):
                    angle, at = found[0], at + 1
                elif self.word(at).low in ("by", "through", "an", "angle", "of", "in", "the", "direction", "-") and not way:
                    at += 1
                elif (said := "".join(one.low for one in self.words[at:at + 3])).startswith("counter-clockwise"):
                    way, at = 1, at + 3
                elif said.startswith(("counterclockwise", "anticlockwise")):
                    way, at = 1, at + 1
                elif self.word(at).low == "clockwise":
                    way, at = -1, at + 1
                else:
                    break
            if angle is not None and way and centre:
                yield turn(way * angle), at, state

    def _projected(self, at: int, state: State) -> Iterator[Way]:
        """"the projection of V onto W"."""
        if self.word(at).lemma != "projection" or not self.said(at + 1, "of"):
            return
        for one, then, now in self._a_column(at + 2, state):
            if self.word(then).low in ("onto", "on"):
                for other, end, last in self._a_column(then + 1, now):
                    if one.shape == other.shape and (made := onto(other)) is not None:
                        yield made * one, end, last

    def _between_planes(self, at: int, state: State) -> Iterator[Way]:
        """"the distance between the planes E and F", where they never meet."""
        import sympy as sp

        if self.word(at).lemma != "distance" or not self.said(at + 1, "between", "the") or self.word(at + 3).lemma not in ("plane", "line") or self.word(at + 3).tag != "NNS":
            return
        if self.word(at + 4).tag != "MATH" or not self.said(at + 5, "and") or self.word(at + 6).tag != "MATH":
            return
        one, other = (self.math(step, state) for step in (at + 4, at + 6))
        axes = sp.symbols("x y z")[:3 if self.word(at + 3).lemma == "plane" else 2]
        if len(one) != 1 or len(other) != 1 or not all(isinstance(each, sp.Eq) for each in (*one, *other)):
            return
        rows = []
        for each in (*one, *other):
            gap = sp.expand(each.lhs - each.rhs)
            if not gap.free_symbols <= set(axes) or not gap.is_polynomial(*axes) or sp.Poly(gap, *axes).total_degree() != 1:
                return
            rows.append(([gap.coeff(axis) for axis in axes], gap.subs(dict.fromkeys(axes, 0))))
        (first, here), (second, there) = rows
        place = next(at for at, size in enumerate(first) if size != 0)
        by = second[place] / first[place]
        if by != 0 and all(sp.simplify(b - by * a) == 0 for a, b in zip(first, second, strict=True)):
            yield sp.Abs(there / by - here) / sp.sqrt(sum(size ** 2 for size in first)), at + 7, state

    def _a_column(self, at: int, state: State) -> Iterator[Way]:
        at += int(self.word(at).tag == "DT")
        at += int(self.word(at).lemma == "vector")
        yield from ((one, at + 1, state) for one in self.math(at, state) if _is_column(one))

    # ---- remainders

    def _undone_in_remainders(self, at: int, state: State) -> Iterator[Way]:
        """"the multiplicative inverse of 7 modulo 31"."""
        import sympy as sp

        while self.word(at).low in ("multiplicative", "modular"):
            at += 1
        if self.word(at).lemma != "inverse" or not self.said(at + 1, "of"):
            return
        for one, then, now in self.value(at + 2, state):
            if self.word(then).low in ("modulo", "mod"):
                for size, end, last in self.value(then + 1, now):
                    if getattr(one, "is_Integer", False) and getattr(size, "is_Integer", False) and size > 1 and sp.gcd(one, size) == 1:
                        yield sp.Integer(sp.mod_inverse(one, size)), end, last

    def _shared_with_a_letter(self, at: int, state: State) -> Iterator[Way]:
        """"the least common multiple of x, 6 and 15 is 90", "the greatest common divisor of that number and 18 is 6"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        begins = at
        while at - begins < 3 and self.word(at).low != "of":
            at += 1
        name = operation_named("_".join(one.low for one in self.words[begins:at])) if self.said(at, "of") and at > begins + 1 else None
        if name not in ("greatest common divisor", "least common multiple"):
            return
        shared: Any = sp.gcd if name == "greatest common divisor" else sp.lcm
        for members, then, now in self.listed(at + 1, state):
            letters = [one for one in members if getattr(one, "is_Symbol", False)]
            rest = [one for one in members if getattr(one, "is_Integer", False) and one > 0]
            if len(letters) != 1 or len(letters) + len(rest) != len(members) or not rest or self.word(then).low not in ("is", "equals"):
                continue
            for came, end, last in self.value(then + 1, now):
                if not getattr(came, "is_Integer", False) or came <= 0:
                    continue
                letter = letters[0]

                def fits(known: dict[Any, Any], letter: Any = letter, rest: list[Any] = rest, came: Any = came) -> bool:
                    value = known.get(letter)
                    return bool(getattr(value, "is_Integer", False) and value > 0 and shared([value, *rest]) == came)

                if letter in last.things:
                    held = last.things[letter]
                    held = replace(held, whole=True, tests=(*held.tests, fits), low=max(held.low or 1, 1))
                else:
                    held = Things(letter=letter, whole=True, tests=(fits,), low=sp.Integer(1), named_letter=True)
                if shared is sp.lcm:
                    held = replace(held, high=came if held.high is None else min(held.high, came))
                yield Condition(), end, replace(last, things={**last.things, letter: held})

    # ---- graphs

    def _apart(self, at: int, state: State) -> Iterator[Way]:
        """"the roots of x² + kx + 6 = 0 differ by 5"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        while self.word(at).low in ("two", "nonzero", "real"):
            at += 1
        if self.word(at).tag != "NNS" or self.word(at).lemma not in ("root", "solution") or self.word(at + 1).low not in ("of", "to"):
            return
        for equation, then in self._an_equation(at + 2, state):
            letter = sp.Symbol("x")
            gap = equation.lhs - equation.rhs
            if not gap.is_polynomial(letter) or sp.degree(gap, letter) != 2:
                continue
            if self.said(then, "are", "in", "the", "ratio") and (parts := re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", self.word(then + 4).tex or self.word(then + 4).text)):
                one, other = int(parts[1]), int(parts[2])
                a, b, c = sp.Poly(gap, letter).all_coeffs()
                yield Condition((sp.Eq(a * c * (one + other) ** 2, one * other * b ** 2, evaluate=False), sp.Ne(c, 0))), then + 5, state
            if not (verb_is(self.word(then).lemma, "differ") and self.said(then + 1, "by")):
                continue
            for size, end, now in self.value(then + 2, state):
                if is_value(size):
                    yield Condition((sp.Eq(sp.discriminant(gap, letter), size ** 2 * sp.Poly(gap, letter).LC() ** 2, evaluate=False),)), end, now

    def _true_of_every_one(self, at: int, state: State) -> Iterator[Way]:
        """"the equation E has infinitely many solutions": both sides are one expression."""
        import sympy as sp

        for equation, then in self._an_equation(at, state):
            if self.word(then).lemma != "have" or not self.said(then + 1, "infinitely", "many") or kind_named(self.word(then + 3).lemma) != "solution":
                continue
            end = then + 4 + int(self.word(then + 4).low in ("for", "in"))
            letter = sp.Symbol("x")
            if self.word(end).tag == "MATH" and len(named := self.math(end, state)) == 1 and named[0].is_Symbol:
                letter, end = named[0], end + 1
            gap = equation.lhs - equation.rhs
            if gap.is_polynomial(letter) and equation.free_symbols != {letter}:
                yield Condition(tuple(sp.Eq(one, 0, evaluate=False) for one in sp.Poly(gap, letter).all_coeffs())), end, state

    # ---- endless series

    def _a_series_told_of(self, at: int, state: State) -> Iterator[Way]:
        """"an infinite geometric series has common ratio 1/4 and sum 40"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        if " ".join(one.low for one in self.words[at:at + 3]) != _SERIES or self.word(at + 3).lemma not in ("have", "with"):
            return
        parts = sp.symbols("first_term common_ratio whole_sum")
        first, ratio, whole = parts
        rows, step = [sp.Eq(whole * (1 - ratio), first), ratio < 1, ratio > -1], at + 4
        while True:
            step += int(self.word(step).tag == "DT")
            size = next((size for size in (2, 1) if " ".join(one.low for one in self.words[step:step + size]) in _OF_A_SERIES), None)
            if size is None:
                return
            part = parts[_OF_A_SERIES[" ".join(one.low for one in self.words[step:step + size])]]
            found = next(((one, then, now) for one, then, now in self.one_number(step + size + int(self.said(step + size, "of")), state) if is_value(one)), None)
            if found is None:
                return
            rows.append(sp.Eq(part, found[0], evaluate=False))
            step, state = found[1], found[2]
            if self.said(step, ",", "and"):
                step += 2
            elif self.word(step).low in (",", "and"):
                step += 1
            else:
                break
        yield Condition(tuple(rows)), step, replace(state, spoken=(*state.spoken, (_SERIES, parts)))

    def _part_of_a_series(self, at: int, state: State) -> Iterator[Way]:
        """"the first term of the series", where one was told of; "the common ratio of this sequence", where its terms were."""
        for size in (2, 1):
            name = " ".join(one.low for one in self.words[at:at + size])
            if name in _OF_A_SERIES:
                end = at + size
                if self.said(end, "of") and self.word(end + 1).tag == "DT" and self.word(end + 2).lemma in ("series", "sequence", "progression"):
                    end += 3
                for said, parts in reversed(state.spoken):
                    if said == _SERIES:
                        yield parts[_OF_A_SERIES[name]], end, state
                        return
        if self.word(at).low == "common" and self.word(at + 1).lemma in ("ratio", "difference") and self.said(at + 2, "of") and state.row is not None:
            kind, _, by = state.row
            if self.word(at + 3).tag == "DT" and self.word(at + 4).lemma in ("sequence", "progression", "series") and kind == {"ratio": "geometric", "difference": "arithmetic"}[self.word(at + 1).lemma]:
                yield by, at + 5, state

    # ---- one thing done after another

    def _done_in_turn(self, at: int, state: State) -> Iterator[Way]:
        """"x is doubled, increased by 5, and then divided by 3, the result is 7"."""
        import sympy as sp

        for one, then, now in self.value(at, state):
            if not is_value(one) or getattr(one, "is_Matrix", False) or self.word(then).low != "is" or self.word(then + 1).tag not in ("VBN", "VBD", "JJ"):
                continue
            step, came, many = then + 1, one, 0
            while (done := self._done_to(came, step, now)) is not None:
                came, step, now = done
                many += 1
                step += int(self.said(step, ","))
                step += int(self.said(step, "and"))
                step += int(self.said(step, "then"))
                step += int(self.word(step).low == "is" and self.word(step + 1).tag in ("VBN", "VBD"))
            step += int(self.word(step).tag == "DT")
            if not many or self.word(step).lemma != "result" or self.word(step + 1).low not in ("is", "equals"):
                continue
            for other, end, last in self.value(step + 2, now):
                if is_value(other):
                    yield Condition((sp.Eq(came, other, evaluate=False),)), end, last

    def _done_to(self, one: Any, at: int, state: State) -> tuple[Any, int, State] | None:
        word: Word = self.word(at)
        if word.tag not in ("VBN", "VBD", "JJ"):
            return None
        alone: dict[str, Any] = {"double": 2 * one, "triple": 3 * one, "quadruple": 4 * one, "halve": one / 2, "square": one ** 2, "cube": one ** 3}
        for name, came in alone.items():
            if verb_is(word.lemma, name) and self.word(at + 1).low != "by":
                return came, at + 1, state
        for name, joins in (("increase", "by"), ("decrease", "by"), ("multiply", "by"), ("divide", "by"), ("add", "to")):
            if verb_is(word.lemma, name) and self.said(at + 1, joins):
                for other, then, now in self.one_number(at + 2, state):
                    if is_value(other) and not (name == "divide" and other == 0):
                        return {"increase": one + other, "decrease": one - other, "multiply": one * other, "divide": one / other, "add": one + other}[name], then, now
        return None
