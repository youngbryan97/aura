"""What a number is said to be like: divisible by another, a power of one, between two, having so many of something."""
from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

from core.cognition.number_projections import introduce
from core.cognition.operation_conditions import operation_condition
from core.cognition.what_a_number_has import WhatItHas
from core.cognition.what_numbers_come_to import the_pick
from core.cognition.words_of_numbers import (
    BOUNDS,
    PLACE,
    TESTS,
    Condition,
    NumberSolutionSet,
    PendingNumberOperation,
    State,
    Way,
    Word,
    divides,
    end_of_two,
    holds_where,
    is_a_collection,
    is_value,
    kind_named,
    member_of,
    moved_to,
    names_what_is_written,
    not_so,
    operation_named,
    remainder_holds,
    verb_is,
    which_end,
)
from core.reasoning.forms_of_an_expression import where_it_is_least
from core.reasoning.numbers_that_fit import Things

_PAIRS = {"both": "and", "either": "or", "neither": "nor"}


class Likenesses(WhatItHas):
    """What follows "is" in a sentence about a number."""

    def _coordinated(self, at: int, state: State, read: Callable[[int, State], Iterator[Way]], *,
                     operands: bool = False, prefix: str = "") -> Iterator[Way]:
        """Coordinate like constituents. A paired marker needs its matching connective.

        Neither branch may introduce declarations or change what a later phrase refers to. "A perfect square" uses up a name for the
        number it is the square of, which does neither.
        A bare numeric continuation belongs to the governing operation, e.g. "by 2 or 3".
        """
        marker = prefix or self.word(at).low
        paired = marker in _PAIRS
        join = _PAIRS.get(marker, "or")
        start = at + int(paired and not prefix)

        def rest(first: Condition, then: int) -> Iterator[Way]:
            comma = self.said(then, ",")
            step = then + int(comma)
            if operands and join == "or" and self.said(step, "and", "of"):
                # "Multiples of 5 and of 7"
                for other, end, last in read(step + 2, state):
                    if replace(last, fresh=state.fresh) == state and (other.relations or other.tests):
                        yield first + other, end, state
                return
            if operands and self.said(step, "but", "not"):
                # "Multiples of 3 or 5 but not 6"
                for other, end, last in read(step + 2 + int(self.said(step + 2, "of")), state):
                    if replace(last, fresh=state.fresh) == state and (other.relations or other.tests):
                        yield first + not_so(other), end, state
                return
            connected = self.said(step, join)
            if not connected and not (comma and (paired or operands)):
                return
            step += int(connected)
            if not operands and (self._is_figure(step) or self.word(step).tag == "MATH") and not (
                self._is_figure(start) or self.word(start).tag == "MATH"
            ):
                return
            for other, end, last in read(step, state):
                if replace(last, fresh=state.fresh) != state or not (other.relations or other.tests):
                    continue
                combined = first + other if join == "and" else first | other
                if connected:
                    yield not_so(combined) if join == "nor" else combined, end, state
                if not connected or self.said(end, join) or operands and self.said(end, "but", "not"):
                    yield from rest(combined, end)

        for first, then, now in read(start, state):
            if not paired:
                yield first, then, now
            if replace(now, fresh=state.fresh) == state and (first.relations or first.tests):
                yield from rest(first, then)

    def _divisibility(self, one: Any, at: int, state: State, *, reverse: bool = False, prefix: str = "") -> Iterator[Way]:
        if not is_value(one):
            return

        def operand(step: int, before: State) -> Iterator[Way]:
            if step > at + 1 and not reverse and self.said(step, "by"):
                step += 1
            for other, then, now in self.value(step, before):
                if is_value(other):
                    yield divides(one, other) if reverse else divides(other, one), then, now

        yield from self._coordinated(at, state, operand, operands=True, prefix=prefix)
        if not prefix and self.word(at).low not in _PAIRS:
            for others, then, now in self.listed(at, state):
                if len(others) > 1 and all(map(is_value, others)):
                    conditions = (divides(one, other) if reverse else divides(other, one) for other in others)
                    yield functools.reduce(lambda a, b: a + b, conditions), then, now

    def _going_into(self, one: Any, at: int, state: State) -> Iterator[Way]:
        """"divides both 84 and 126 evenly", "divides 60 without a remainder"."""
        while self.word(at).tag == "RB" and self.word(at).low not in _PAIRS and self.word(at).low not in ("not", "n't"):
            at += 1
        for condition, then, now in self._divisibility(one, at, state, reverse=True):
            if self.word(then).tag == "RB" and self.word(then).low not in ("not", "n't"):
                then += 1
            elif self.said(then, "without") or self.said(then, "with", "no"):
                step = then + (1 if self.said(then, "without") else 2)
                step += self.word(step).tag == "DT"
                then = step + 1 if operation_named(self.word(step).lemma) == "remainder" else then
            yield condition, then, now

    def _against(self, one: Any, word: Word, at: int, state: State) -> Iterator[Way]:
        import sympy as sp

        for other, then, now in self.value(at, state):
            if not (is_value(other) and is_value(one)):
                continue
            if verb_is(word.lemma, "equal"):
                yield Condition((sp.Eq(one, other, evaluate=False),)), then, now
                continue
            yield Condition((sp.Gt(one, other, evaluate=False),)), then, now
            if self.said(then, "by"):
                for gap, end, last in self.value(then + 1, now):
                    if is_value(gap):
                        yield Condition((sp.Eq(one - other, gap, evaluate=False),)), end, last

    def satisfied(self, at: int, state: State) -> Iterator[Way]:
        """An equation, an inequality or several that hold."""
        if self.word(at).low in ("this", "these") and state.relations and self.word(at + 1).tag in ("NN", "NNS") and (
                names_what_is_written(self.word(at + 1).lemma) or self.word(at + 1).lemma in ("condition", "inequality")):
            yield Condition(), at + 2, state  # what was said before, and is kept already
        while (word := self.word(at)).tag in ("DT", "CD", "PDT") or self.said(at, ":") or self.said(at, "of") or self._says_nothing(word) and word.tag == "JJ" \
                or word.tag in ("NN", "NNS", "VBG") and (names_what_is_written(word.lemma) or word.low == "following" or self.word(at + 1).tag == "MATH") or is_a_collection(word.lemma) and word.tag == "NN" \
                or word.tag == "NN" and self.said(at + 1, "of") and self.word(at + 2).tag == "NNS" and names_what_is_written(self.word(at + 2).lemma):
            if word.low in _PAIRS:
                break
            at += 1
        if self.word(at).low in _PAIRS or self.said(at + 1, "or") or self.said(at + 1, ",", "or"):
            def written(step: int, before: State) -> Iterator[Way]:
                if (condition := self._whole_cond(step, before)) is not None:
                    yield condition, step + 1, before

            yield from self._coordinated(at, state, written, operands=True)
            return
        cond = self._whole_cond(at, state)
        if cond is None:
            return
        at += 1
        yield cond, at, state
        while True:
            step = at + (1 if self.word(at).low in (",", "and", ";") else 0)
            step += 1 if step > at and self.said(step, "and") else 0
            other = self._whole_cond(step, state)
            if other is None:
                return
            cond, at = cond + other, step + 1
            yield cond, at, state

    def complement(self, one: Any, at: int, state: State, *, after_noun: bool = False) -> Iterator[Way]:
        """What something is said to be."""
        if isinstance(one, tuple) and len(one) == 2 and self.said(at, "both"):
            # The determiner can quantify the two subjects of a single predicate.
            yield from self._one_complement(one, at + 1, state, after_noun=after_noun)

        def part(step: int, before: State) -> Iterator[Way]:
            if self.word(step).low in ("not", "n't"):
                read = self.complement if self.word(step + 1).low in _PAIRS else self._one_complement
                for cond, then, now in read(one, step + 1, before, after_noun=after_noun):
                    if replace(now, fresh=before.fresh) == before and (cond.relations or cond.tests):
                        yield not_so(cond), then, now
            else:
                yield from self._one_complement(one, step, before, after_noun=after_noun)

        yield from self._coordinated(at, state, part)
        # "Either divisible by A or B" has one predicate and two operands.
        if self.word(at).low in _PAIRS and self.said(at + 1, "divisible", "by"):
            yield from self._divisibility(one, at + 3, state, prefix=self.word(at).low)

    def _one_complement(self, one: Any, at: int, state: State, *, after_noun: bool) -> Iterator[Way]:  # noqa: PLR0912
        import sympy as sp

        from core.language.quantity_relations import RELATIONS

        if isinstance(one, PendingNumberOperation):
            for target, stop, after in self.value(at, state):
                if (condition := operation_condition(one, target)) is not None:
                    yield condition, stop, after
            return
        if not is_value(one):
            if isinstance(one, tuple) and one and all(map(is_value, one)) and not after_noun:
                from core.cognition.number_proportions import stated_proportion

                word = self.word(at)
                yield from stated_proportion(self, one, at, state)
                if word.lemma == "inverse" and len(one) == 2:
                    from core.reasoning.matrix_conditions import matrix_condition

                    conditions = matrix_condition("inverse", *one)
                    if conditions is not None:
                        end = at + 1
                        if self.said(end, "of", "each", "other"):
                            end += 3
                        yield Condition(conditions), end, state
                if (word.low in BOUNDS or word.low in TESTS) and self.word(at + 1).tag not in ("NN", "NNS"):
                    yield functools.reduce(lambda a, b: a + b, (self._adjective_of(each, word.low) for each in one)), at + 1, state
                yield from self._each_is(one, at, state)
                if len(one) == 2 and all(getattr(each, "is_Matrix", False) for each in one) and one[0].shape == one[1].shape and word.lemma in ("orthogonal", "perpendicular"):
                    yield Condition((sp.Eq(one[0].dot(one[1]), 0, evaluate=False),)), at + 1, state
            return
        word = self.word(at)
        if word.low == "between" or word.low == "from":
            step = at + 1
            joins = ("and",) if word.low == "between" else ("to", "through")
            for low, then, now in self.term(step, state):
                if self.word(then).low in joins and is_value(low):
                    for high, end, last in self.term(then + 1, now):
                        if is_value(high):
                            inside = self.said(end, ",", "inclusive") or self.said(end, "inclusive")
                            closed = inside or word.low == "from"
                            relation = sp.Ge if closed else sp.Gt
                            cond = Condition((relation(one, low, evaluate=False), (sp.Le if closed else sp.Lt)(one, high, evaluate=False)))
                            yield cond, end + (2 if self.said(end, ",", "inclusive") else 1 if inside else 0), last
            return
        relations = {"==": sp.Eq, "<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}
        for said, (sign, _) in RELATIONS.items():
            words = said.split()
            if not self.said(at, *words) or after_noun and sign == "==" and words[0] == "exactly":
                continue
            step = at + len(words)
            if self.said(step, "or", "equal", "to"):
                step += 3
                sign = sign if sign.endswith("=") else sign + "="
            for other, then, now in self.value(step, state):
                if is_value(other):
                    yield Condition((relations[sign](one, other, evaluate=False),)), then, now
        if self.said(at + 1, "than") and (end := end_of_two(word.low)) and word.low not in ("more", "less", "greater", "fewer"):
            # "Bigger than 50"
            for other, then, now in self.value(at + 2, state):
                if is_value(other):
                    yield Condition((relations[">" if end > 0 else "<"](one, other, evaluate=False),)), then, now
        if word.low == "congruent" and self.said(at + 1, "to"):
            for left in self.math(at + 2, state):
                if isinstance(left, tuple) and left[:1] == ("residue",):
                    yield divides(left[2], one - left[1]), at + 3, state
            for left, then, now in self.term(at + 2, state):
                step = then + 1 if self.said(then, "(") else then
                if self.word(step).low in ("mod", "modulo") and is_value(left):
                    for by, end, last in self.term(step + 1, now):
                        if is_value(by) and (step == then or self.said(end, ")")):
                            yield divides(by, one - left), end + (step > then), last
        if at + 1 == len(self.words) and (end := which_end(word.low)) and len(one.free_symbols) == 1:
            # "For which positive n is E smallest?"
            letter, = one.free_symbols
            of = state.things.get(letter)
            if of is None or of.listed is None and of.every == 1 and not of.tests:
                where = where_it_is_least(one, letter, whole=of is not None and of.whole, low=of.low if of else None, high=of.high if of else None, greatest=end > 0)
                if where is not None:
                    yield Condition((sp.Eq(letter, where, evaluate=False),)), at + 1, state
        if word.low == "divisible" and self.said(at + 1, "by"):
            yield from self._divisibility(one, at + 2, state)
            return
        if after_noun:
            return
        if word.lemma == "multiple" and self.said(at + 1, "of"):
            yield from self._divisibility(one, at + 2, state)
        if word.low in BOUNDS or word.low in TESTS:
            if self.word(at + 1).tag not in ("NN", "NNS"):
                yield self._adjective_of(one, word.low), at + 1, state
        for other, then, now in self.value(at, state):
            if isinstance(other, NumberSolutionSet):
                # "x is a solution to ..." says of x what makes a solution.
                put = {other.letter: one}
                yield Condition(tuple(row.xreplace(put) for row in other.conditions.relations),
                                tuple((frozenset(one if name == other.letter else name for name in names), moved_to(test, other.letter, one)) for names, test in other.conditions.tests)
                                ) + member_of(one, replace(other.domain, letter=other.letter)), then, now
            elif isinstance(other, Things) and other.goes_into is not None and one.free_symbols and not one.is_Symbol:
                yield divides(one, other.goes_into), then, now
            elif isinstance(other, Things) and one.is_Symbol and not one.name.startswith(PLACE) and other.listed is None and one not in now.things and other.many in (None, 1):
                yield from self._declared_domain((one,), other, then, now)
            elif isinstance(other, Things):
                yield member_of(one, other), then, now
            elif isinstance(other, tuple) and other[:1] == ("pick",):
                yield Condition((sp.Eq(one, the_pick(other, now), evaluate=False),)), then, now
            elif is_value(other):
                yield Condition((sp.Eq(one, other, evaluate=False),)), then, now

    def _declared_domain(self, letters: tuple[Any, ...], domain: Things, at: int, state: State) -> Iterator[Way]:
        now = introduce(state, letters, domain)
        if now is None:
            return
        owner = letters if len(letters) > 1 else letters[0]
        yield Condition(), at, now
        yield from self.said_after(owner, at, now)
        for end, last in self._possessed_constraint(owner, at, now):
            yield Condition(), end, last

    def _each_is(self, letters: tuple[Any, ...], at: int, state: State) -> Iterator[Way]:
        """"a and b are positive integers whose sum is 9": what each of several letters is."""
        import sympy as sp

        readings = itertools.chain(self.value(at, state),
                                   ((values, then, now) for values, then, now in self.listed(at, state)
                                    if len(values) == len(letters) and all(map(is_value, values))))
        said = at
        while self.word(said).tag == "JJ" and self.word(said).low in TESTS:
            said += 1
        if self.word(said).lemma == "constant" and self.word(said).tag == "NNS":
            held = functools.reduce(lambda a, b: a + b, (self._adjective_of(each, word.low) for word in self.words[at:said] for each in letters), Condition())
            yield held, said + 1, state
        for other, then, now in readings:
            if isinstance(other, Things):
                yield from self._declared_domain(letters, other, then, now)
            elif isinstance(other, tuple) and len(other) == len(letters) and all(map(is_value, other)):
                end = then + int(self.said(then, ",", "respectively"))
                end += int(self.said(end, "respectively"))
                if end == then and not all(one.is_Symbol for one in letters):
                    # Without an alignment, assigning different right sides
                    # to collective properties would choose a reading.
                    continue
                yield Condition(tuple(sp.Eq(a, b, evaluate=False) for a, b in zip(letters, other, strict=True))), end, now

    @staticmethod
    def _adjective_of(one: Any, word: str) -> Condition:
        import sympy as sp

        if word in BOUNDS and word != "natural":
            sign = {"positive": sp.Gt, "negative": sp.Lt, "nonnegative": sp.Ge, "nonpositive": sp.Le}[word]
            return Condition((sign(one, 0, evaluate=False),))
        if word == "natural":
            return holds_where(one, lambda each: bool(each.is_Integer and each > 0))
        if word in ("even", "odd"):
            return remainder_holds(one, sp.Integer(2), sp.Integer(word == "odd"))
        return holds_where(one, TESTS[word])

    def clauses(self, at: int, state: State) -> Iterator[Way]:
        """One thing said to hold, and what is joined to it."""
        for condition, then, now in self._conjoined(at, state):
            yield condition, then, now
            following = then + int(self.said(then, ","))
            if not self.said(following, "or") or now != state or not (condition.relations or condition.tests):
                continue
            for other, end, last in self.clauses(following + 1, state):
                if last == state and (other.relations or other.tests):
                    yield condition | other, end, state

    def _conjoined(self, at: int, state: State) -> Iterator[Way]:
        readings = (self._coordinated(at, state, self.clause, operands=True)
                    if self.word(at).low in _PAIRS else self.clause(at, state))
        for cond, then, now in readings:
            yield cond, then, now
            if self.said(then, "for") or self.said(then, ",", "for"):
                for restriction, end, last in self.said_after(None, then, now):
                    yield cond + restriction, end, last
            step = then + (1 if self.word(then).low in (",", ";") else 0)
            step += 1 if self.word(step).low in ("and", "but") else 0
            step += 1 if step > then and self.word(step).low in ("if", "that", "where") else 0
            if step > then:
                for other, end, last in self._conjoined(step, now):
                    yield cond + other, end, last

    def domain_clause(self, at: int, state: State) -> Iterator[Way]:
        """A paired subject shares a single predicate, unlike two paired clauses."""
        if _PAIRS.get(self.word(at).low) == "and":
            for conditions, end, after in self.clause(at + 1, state):
                introduced = after.things.keys() - state.things.keys()
                if len(introduced) == 2 and after.spoken and set(after.spoken[-1][1]) == introduced:
                    yield conditions, end, after
        else:
            yield from self.clause(at, state)

    def _has_so_many_solutions(self, at: int, state: State) -> Iterator[Way]:
        """"The equation x^2 + kx + 9 = 0 has exactly one real solution": what that makes of its other letters, where it is of the second degree."""
        import sympy as sp

        while self.word(at).tag in ("DT", "JJ") or names_what_is_written(self.word(at).lemma) and self.word(at).tag == "NN":
            at += 1
        found = self.math(at, state)
        if len(found) != 1 or not isinstance(found[0], sp.Eq) or self.word(at + 1).lemma != "have":
            return
        step = at + 2 + (self.word(at + 2).low in ("exactly", "only"))
        many, then = (0, step + 1) if self.word(step).low == "no" else self.number(step)
        real = False
        while self.word(then).tag == "JJ":
            if self.word(then).low not in ("real", "distinct", "different"):
                return
            real = real or self.word(then).low == "real"
            then += 1
        if many not in (0, 1, 2) or kind_named(self.word(then).lemma) != "solution" or not real and many != 1:
            return
        letters = found[0].free_symbols
        letter = next((one for one in letters if str(one) == "x"), None)
        then += 1
        if self.word(then).low in ("in", "for") and len(named := self.math(then + 1, state)) == 1 and named[0] in letters:
            letter, then = named[0], then + 2
        if letter is None or len(letters) < 2 or not (gap := found[0].lhs - found[0].rhs).is_polynomial(letter) or sp.degree(gap, letter) != 2:
            return
        tells = sp.discriminant(gap, letter)
        first = sp.Poly(gap, letter).LC()
        told = (sp.Eq(tells, 0) if many == 1 else tells > 0 if many == 2 else tells < 0,)
        yield Condition(told if first.is_number else (*told, sp.Ne(first, 0))), then, state
