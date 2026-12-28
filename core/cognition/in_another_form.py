"""An expression spoken of under another form, and what is asked of it there.

"x² + 6x can be written in the form a(x − h)² + k", "a and b are the roots of ...", "the inverse of f(x) = 7 − 2x", "how many one-fifths are in
7/10", "the 50th digit after the decimal point of 2/7". The words say which form and of what; `core/reasoning/forms_of_an_expression.py`
works it out.
"""
from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.on_the_plane import CURVES, OnThePlane
from core.cognition.words_of_numbers import ORDINALS, TESTS, Condition, NumberProperty, NumberSolutionSet, State, Way, Word, is_a_collection, is_value, kind_named, place_exponent, verb_is
from core.reasoning.forms_of_an_expression import digit_after_the_point, roots_together, same_whatever_the_letters, touching, turned_back
from core.reasoning.numbers_that_fit import Things

__all__ = ["InAnotherForm", "all_the_roots"]


def all_the_roots(names: Sequence[Any], found: Any) -> Condition | None:
    """That these names are the roots, all of them, of what ``found`` describes."""
    import sympy as sp

    if not isinstance(found, NumberSolutionSet) or found.direction or found.conditions.tests or len(found.conditions.relations) != 1:
        return None
    if found.domain.low is not None or found.domain.high is not None or not isinstance(found.conditions.relations[0], sp.Eq):
        return None
    if found.domain.tests:
        # "The two real roots of E": every one of them, where all its roots are real.
        gap = found.conditions.relations[0].lhs - found.conditions.relations[0].rhs
        if not all(isinstance(one, NumberProperty) and one.test is TESTS["real"] for one in found.domain.tests) or gap.free_symbols != {found.letter} or not gap.is_polynomial(found.letter):
            return None
        exact = sp.roots(sp.Poly(gap, found.letter))
        if sum(exact.values()) != sp.degree(gap, found.letter) or not all(one.is_real for one in exact):
            return None
    rows = roots_together(found.conditions.relations[0], found.letter, names)
    return None if rows is None else Condition(rows)


class InAnotherForm(OnThePlane):
    """What is said and asked of an expression by way of another form of it."""

    def said_in_another_form(self, at: int, state: State) -> Iterator[Way]:
        """"we express E in the form F", "E can be written in the form F", "the parabola C is tangent to the line L"."""
        begins = at
        if self.word(at).tag == "PRP":
            at += 1 + int(self.word(at + 1).tag == "MD")
            if not (self.word(at).tag.startswith("VB") and self._puts_in_a_form(self.word(at))):
                return
            for one, then, now in self.value(at + 1, state):
                if is_value(one):
                    yield from self._in_the_form(one, then, now)
            return
        if self.word(at).tag in ("VB", "NN", "NNP") and self._puts_in_a_form(self.word(at)):
            for one, then, now in self.value(at + 1, state):
                if is_value(one):
                    yield from self._in_the_form(one, then, now)
            return
        for one, then, now in self.value(begins, state):
            if not is_value(one):
                continue
            then += int(self.word(then).tag == "MD")
            if self.word(then).lemma == "be" and self._puts_in_a_form(self.word(then + 1)):
                yield from self._in_the_form(one, then + 2, now)
        yield from self._touching(begins, state)
        yield from self._two_lines(begins, state)
        yield from self._defined_by(begins, state)
        yield from self._a_curve_is_told_of(begins, state)

    def _two_lines(self, at: int, state: State) -> Iterator[Way]:
        """"the lines E1 and E2 are parallel", "the equations E1 and E2 have the same solution"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        head = self.word(at).lemma
        found = [*self.math(at + 1, state)]
        step = at + 2
        if len(found) == 1 and self.said(step, "and"):
            step += 1 + int(self.word(step + 1).tag == "DT") + int(self.word(step + 2).lemma == head)
            found += self.math(step, state)
            step += 1
        if head not in ("line", "equation") or len(found) != 2 or not all(isinstance(one, sp.Eq) for one in found):
            return
        if head == "equation":
            step += int(self.word(step).tag == "DT")
            if self.word(step).lemma in ("have", "share") and self.word(step + 1).tag == "DT" and self.word(step + 2).low in ("same", "common") and self.word(step + 3).lemma in ("solution", "root"):
                end = step + 4 + int(bool(letters := self.math(step + 4, state)) and all(one.is_Symbol for one in letters))
                yield Condition(tuple(found)), end, state
            return
        if self.word(step).lemma != "be" or self.word(step + 1).low not in ("parallel", "perpendicular"):
            return
        across, up = sp.symbols("x y")
        slopes = []
        for one in found:
            written = sp.expand(one.lhs - one.rhs)
            slopes.append((written.coeff(across, 1), written.coeff(up, 1)))
        (a, b), (c, d) = slopes
        yield Condition((sp.Eq(a * d - b * c if self.word(step + 1).low == "parallel" else a * c + b * d, 0, evaluate=False),)), step + 2, state

    def _defined_by(self, at: int, state: State) -> Iterator[Way]:
        """"the function f(x) is defined by f(x) = ...", "a function f has the property that ..."."""
        begins, named = at, False
        if verb_is(self.word(at).lemma, "define") and self.word(at).tag in ("VB", "NN", "NNP", "VBP"):
            # "Define the operation X as E", "Define E"
            at += 1 + int(self.word(at + 1).tag == "DT")
            if self.word(at).lemma in ("operation", "function"):
                at += 1 + int(self.word(at + 1).tag == "MATH")
                at += int(self.word(at).low in ("as", "by", "to", "such"))
                at += int(self.said(at, "be") or self.said(at, "that"))
            if self.word(at).tag == "MATH":
                yield from self.clause(at, state)
            return
        while at - begins < 5 and self.word(at).tag in ("DT", "NN", "JJ", "MATH", "NNP"):
            named = named or self.word(at).tag == "MATH" or self.word(at).lemma in ("function", "operation", "sequence")
            at += 1
        if not named or at == begins:
            return
        if self.word(at).lemma == "be" and self.word(at + 1).tag == "VBN" and any(verb_is(self.word(at + 1).lemma, one) for one in ("define", "give", "describe")) and self.word(at + 2).low in ("by", "as"):
            at += 3
            if self.word(at).tag == "DT" and self.word(at + 1).lemma in ("equation", "formula", "rule"):
                at += 2
        elif self.word(at).lemma == "have" and self.word(at + 1).tag == "DT" and self.word(at + 2).lemma == "property" and self.said(at + 3, "that"):
            at += 4
        else:
            return
        if self.word(at).tag == "MATH":
            yield from self.clause(at, state)

    def _a_curve_is_told_of(self, at: int, state: State) -> Iterator[Way]:
        """"the equation of a parabola is E", "a circle has equation E": which curve is meant from here on."""
        words = [self.word(step) for step in range(at, at + 7)]
        kinds = {one.lemma for one in words if one.lemma in CURVES}
        put = next((step for step in range(at + 2, min(at + 9, len(self.words))) if self.word(step).tag == "MATH"), None)
        if len(kinds) != 1 or put is None:
            return
        rest = [one for one in self.words[at:put] if one.lemma not in kinds and one.tag not in ("DT", "IN") and one.low not in ("whose", "with")]
        if not rest or any(one.lemma not in ("equation", "graph", "be", "have", "give", "describe", "by") for one in rest) or not {"be", "have"} & {one.lemma for one in rest}:
            return
        found = self.math(put, state)
        if len(found) == 1 and self.cond_of(found[0]) is not None:
            yield Condition(), put + 1, replace(state, spoken=(*state.spoken, (kinds.pop(), (found[0],))))

    @staticmethod
    def _puts_in_a_form(word: Word) -> bool:
        return any(verb_is(word.lemma, one) for one in ("write", "express", "rewrite", "factor", "put"))

    def _in_the_form(self, one: Any, at: int, state: State) -> Iterator[Way]:
        if not (self.word(at).low in ("in", "as") and self.word(at + 1).tag == "DT" and self.word(at + 2).lemma == "form"):
            if not (self.said(at, "as") and self.word(at + 1).tag == "MATH"):
                return
            step = at + 1
        else:
            step = at + 3 + int(self.said(at + 3, "of"))
        for other in self.math(step, state):
            if is_value(other) and (rows := same_whatever_the_letters(one, other)) is not None:
                yield Condition(rows), step + 1, state

    def _touching(self, at: int, state: State) -> Iterator[Way]:
        import sympy as sp

        for first, then in self._equation_of_a_curve(at, state):
            if not (self.word(then).lemma == "be" and self.word(then + 1).lemma == "tangent" and self.said(then + 2, "to")):
                continue
            for second, end in self._equation_of_a_curve(then + 3, state):
                for one, other in ((first, second), (second, first)):
                    if (rows := touching(one, other, *sp.symbols("x y"))) is not None:
                        yield Condition(rows), end, state
                        break

    def inverse_of(self, at: int, state: State) -> Iterator[Way]:
        """"the inverse of f(x) = 7 - 2x"."""
        import sympy as sp

        at += int(self.word(at).tag == "DT")
        at += int(self.word(at).lemma in ("function", "matrix"))
        for one in self.math(at, state):
            if getattr(one, "is_Matrix", False) and one.is_square:
                yield (one.inv() if one.det() != 0 else ("no inverse", one.shape[0])), at + 1, state
            if isinstance(one, sp.Eq) and isinstance(one.lhs, sp.core.function.AppliedUndef) and len(one.lhs.args) == 1 and one.rhs.free_symbols == {one.lhs.args[0]}:
                if (back := turned_back(one.rhs, one.lhs.args[0])) is not None:
                    yield back, at + 1, state

    def how_many_parts(self, at: int, state: State) -> Iterator[Way]:
        """"how many one-fifths are there in 7/10": the one divided by the other. "How many zeros are at the end of N": the tens that go into it."""
        import sympy as sp

        part, then = self.part(at)
        if part is not None and self.word(then).lemma == "be":
            step = then + 1 + int(self.said(then + 1, "there"))
            if self.said(step, "in"):
                for whole, end, now in self.value(step + 1, state):
                    if is_value(whole):
                        yield whole / part, end, now
        if self.word(at).lemma in ("number", "integer", "term", "element", "member") and self.word(at + 1).lemma == "be":
            # "How many numbers are in the list 3, 6, 9, ..., 60?"
            step = at + 2 + int(self.said(at + 2, "there"))
            if self.said(step, "in") and self.word(step + 1).tag == "DT":
                step += 2
                while self.word(step).tag in ("NN", "JJ") and (is_a_collection(self.word(step).lemma) or self.word(step).lemma in ("sequence", "arithmetic", "geometric")):
                    step += 1
                for values, end, now in self._written_out(step, state):
                    yield sp.Integer(len(values)), end, now
        begins = at
        while self.word(begins).low in ("different", "distinct"):
            begins += 1
        if self.word(begins).lemma == "prime" and self.word(begins + 1).lemma in ("be", "number", "factor"):
            step = begins + 1 + int(self.word(begins + 1).lemma != "be")
            step += int(self.word(step).lemma == "be")
            step += int(self.said(step, "there"))
            if self.said(step, "in", "the", "prime", "factorization", "of"):
                for whole, end, now in self.value(step + 5, state):
                    if is_value(whole) and whole.is_Integer and whole > 1:
                        yield sp.Integer(len(sp.primefactors(whole))), end, now
        if self.word(at).lemma in ("zero", "0"):
            step = at + 1 + int(self.word(at + 1).lemma == "be")
            step += int(self.said(step, "there"))
            if self.said(step, "at", "the", "end", "of"):
                for whole, end, now in self.value(step + 4, state):
                    if is_value(whole) and whole.is_Integer and whole != 0:
                        yield sp.Integer(min(sp.multiplicity(2, whole), sp.multiplicity(5, whole))), end, now

    def digit_beyond_the_point(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        """"the 50th digit to the right of the decimal point in the decimal representation of 2/7"."""
        import sympy as sp

        if len(run) == 1 and self.said(at, "in", "the") and (place := place_exponent(self.word(at + 2).lemma)) is not None:
            step = at + 3 + int(self.word(at + 3).lemma in ("place", "position", "column"))
            if self.word(step).low in ("of", "when", "in"):
                for value, then, now in self._decimal_operand(step + 1, state):
                    if not is_value(value) or not value.is_Rational:
                        continue
                    then += 2 if self.word(then).lemma == "be" and self._puts_in_a_form(self.word(then + 1)) else 0
                    if (self.word(then - 1).tag == "VBN" and self.word(then).low in ("in", "as")
                            and self.word(then + 1).lemma == "decimal" and self.word(then + 2).lemma in ("notation", "form")):
                        then += 3
                    if self.word(then).low in ("in", "as"):
                        # The complement could change the base of the
                        # number whose digit is being selected.
                        continue
                    if place < 0:
                        digit = digit_after_the_point(value, -place)
                    else:
                        digit = int(sp.floor(abs(value) / 10 ** place) % 10)
                    if digit is not None:
                        yield sp.Integer(digit), then, now
            return
        place = next((ORDINALS.index(one.low) + 1 if one.low in ORDINALS else int(match[1]) for one in run[:-1]
                      if one.low in ORDINALS or (match := re.fullmatch(r"(\d+)(?:st|nd|rd|th)", one.low))), None)
        if place is None or len([one for one in run if one.tag != "DT"]) != 2:
            return
        for said in (("to", "the", "right", "of"), ("after",), ("beyond",), ("past",), ("following",)):
            if self.said(at, *said, "the", "decimal", "point"):
                at += len(said) + 3
                break
        else:
            return
        at += int(self.said(at, ","))
        if self.word(at).low not in ("in", "of"):
            return
        for one, then, now in self._decimal_operand(at + 1, state):
            if (is_value(one) and self.word(then).low not in ("in", "as")
                    and (digit := digit_after_the_point(one, place)) is not None):
                yield sp.Integer(digit), then, now

    def _decimal_operand(self, at: int, state: State) -> Iterator[Way]:
        """The operand itself or the source of a named decimal representation."""
        start = at + int(self.word(at).tag == "DT")
        if self.word(start).lemma == "decimal":
            end = start + 1
            if self.word(end).lemma in ("representation", "expansion", "form", "equivalent"):
                end += 1
            if self.word(end).low in ("of", "for"):
                yield from self.value(end + 1, state)
        else:
            yield from self.value(at, state)

    def number_in_letters(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        """"the three-digit number 41n", "the number 2C4": each letter stands for a digit in its place."""
        import sympy as sp

        word = self.word(at)
        if word.tag != "MATH" or not any(one.lemma.endswith("digit") for one in run[:-1]):
            return
        figures = re.sub(r"\\(?:overline|underline|text|mathrm)|\{,\}|\\[,!;]|[\s{}]", "", word.tex)
        if not re.fullmatch(r"[0-9A-Za-z]{2,12}", figures) or figures.isdigit():
            return
        whole, things = sp.S.Zero, dict(state.things)
        for place, one in enumerate(figures):
            digit = sp.Integer(one) if one.isdigit() else sp.Symbol(one)
            whole += digit * 10 ** (len(figures) - 1 - place)
            if digit.is_Symbol:
                things[digit] = Things(digit, whole=True, low=sp.Integer(int(place == 0 or things.get(digit) is not None and things[digit].low == 1)), high=sp.Integer(9), named_letter=True)
        yield whole, at + 1, replace(state, things=things)

    def represented_by(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        """"the base-ten number represented by 524 in base 7", "the number given by E"."""
        if kind_named(run[-1].lemma) not in ("number", "integer") or self.word(at).tag != "VBN" or not self.said(at + 1, "by"):
            return
        if any(verb_is(self.word(at).lemma, one) for one in ("represent", "give", "express", "denote")):
            for one, then, now in self.value(at + 2, state):
                if is_value(one):
                    yield one, then, now
