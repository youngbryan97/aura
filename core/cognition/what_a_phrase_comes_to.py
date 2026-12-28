"""What a phrase of mathematics comes to: "the sum of the positive factors of 48", "n leaves a remainder of 2 when divided by 5".

A question is read word by word to its last one. Her grammar says what part of speech a word is, WordNet says which operation or which kind
of number a noun names, and what is written in TeX is read by its own grammar (``core/reasoning/mathematics_in_tex.py``). A phrase is put
together from its parts: a kind of number takes on what is said of it, an operation takes what it is of, and a sentence says that something
holds or asks for something. Where a phrase can be put together in several ways, each is followed. The question is answered only where
every way that reads all of it comes to the same.

A word that nothing here takes leaves the whole question unread. The engines are in ``core/reasoning/numbers_described.py``.
"""
from __future__ import annotations

import functools
import itertools
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from core.cognition.figures_told import in_these_units, is_a_unit, measure_of_being
from core.cognition.numbers_in_a_row import form_a_row
from core.cognition.numeric_events import result_condition, result_role
from core.cognition.what_a_number_is_like import Likenesses
from core.cognition.what_numbers_come_to import answer_of, the_pick
from core.cognition.words_of_numbers import (
    Condition,
    LeftError,
    NumberSolutionSet,
    State,
    Way,
    Word,
    asks_for,
    definitions,
    is_value,
    kind_named,
    not_so,
    number_in,
    tex_of,
    verb_is,
    with_this,
    words_of,
)
from core.reasoning.numbers_that_fit import NoOneValueError, Things
from core.reasoning.tex_and_its_words import functions_named_in
from core.utils.english_cardinals import read_spoken_integer

logger = logging.getLogger(__name__)

__all__ = ["Word", "asked_in_numbers", "come_to", "words_of"]


#: The most ways of reading one question that are followed.
_WAYS = 400
_TRAILING_CASE_CONNECTIVES = frozenset({"if", "when", "given", "where", "for", "provided", "with"})


class _Sayings(Likenesses):
    """What a clause says of a number or of several."""

    # ---- what is said to hold

    def predicate(self, one: Any, at: int, state: State) -> Iterator[Way]:
        """What a verb and what follows it say of something."""
        for cond, then, now in self._coordinated(at, state, functools.partial(self._one_predicate, one)):
            yield cond, then, now
            if self.said(then, "and") or self.said(then, ",", "and") or self.said(then, "but"):
                step = then + (2 if self.said(then, ",") else 1)
                # In "divisible by 2, 3 and 5" the last number belongs to the others.
                listed = self._is_figure(then - 1) and self._is_figure(step)
                for other, end, last in itertools.chain(self.predicate(one, step, now), self.complement(one, step, now) if self.word(at).lemma == "be" and not listed else ()):
                    yield cond + other, end, last

    def _one_predicate(self, one: Any, at: int, state: State, *, modal: bool = False) -> Iterator[Way]:
        word = self.word(at)
        if word.tag in ("MD",) and word.low in ("can", "must", "will", "may"):
            modal = True
            at += 1
            word = self.word(at)
            if word.low in ("not", "n't"):
                # Keep the modal attached to its participle even under negation.
                for cond, then, now in self._one_predicate(one, at + 1, state, modal=True):
                    if now == state and (cond.relations or cond.tests):
                        yield not_so(cond), then, now
                return
        ways: Iterator[Way] = iter(())
        if word.lemma == "be" and self.word(at + 1).tag == "VBN" and any(verb_is(self.word(at + 1).lemma, each) for each in ("write", "express")) and self.word(at + 2).low in ("as", "in"):
            step = at + 5 if self.said(at + 2, "in", "the", "form") else at + 3
            if is_value(one):
                import sympy as sp

                ways = ((Condition((sp.Eq(one, other, evaluate=False),)), then, now) for other, then, now in self.value(step, state) if is_value(other))
        elif word.lemma == "be" and modal and verb_is(self.word(at + 1).lemma, "divide"):
            # "Can be divided evenly by both 6 and 8" says that they go into it.
            step = at + 2
            while self.word(step).tag == "RB" and self.word(step).low not in ("not", "n't"):
                step += 1
            if self.said(step, "by"):
                ways = self._divisibility(one, step + 1, state)
        elif word.lemma == "be":
            step = at + 1 + int(self.said(at + 1, "also"))
            ways = self.complement(one, step, state)
        elif word.lemma == "do" and self.word(at + 1).low in ("not", "n't"):
            ways = ((not_so(cond), then, now) for cond, then, now in self._one_predicate(one, at + 2, state)
                    if now == state and (cond.relations or cond.tests))
        elif word.lemma in ("have", "contain"):
            ways = self._having(one, at + 1, state)
        elif verb_is(word.lemma, "satisfy"):
            ways = self.satisfied(at + 1, state)
        elif verb_is(word.lemma, "equal") or verb_is(word.lemma, "exceed"):
            ways = self._against(one, word, at + 1, state)
        elif verb_is(word.lemma, "divide") and word.tag != "VBN":
            ways = self._going_into(one, at + 1, state)
        elif word.lemma == "leave":
            ways = self._leaving(one, at + 1, state)
        elif word.lemma in ("form", "make") and isinstance(one, tuple) and len(one) > 2 and all(map(is_value, one)):
            ways = ((form_a_row(one, row[0]), then, now) for row, then, now in self.the_row(at + 1, replace(state, row=None)))
        yield from ways
        if not modal and isinstance(one, tuple) and word.tag in ("VB", "VBP", "VBZ", "VBD", "NN", "JJ", "RB"):
            step = at + 1
            verb = word.lemma
            if self.word(step).tag == "RP":
                verb = f"{verb}_{self.word(step).lemma}"
                step += 1
            if role := result_role(verb, self.word(step).low):
                operation, governed = role
                for value, end, now in self.value(step + int(governed), state):
                    if condition := result_condition(operation, one, value):
                        yield condition, end, now

    # ---- clauses

    def _about_one_of_a_pair(self, at: int, state: State) -> Iterator[Way]:
        import sympy as sp

        if not self.said(at, "one") or not state.spoken or state.counterpart is not None:
            return
        _, pair = state.spoken[-1]
        if len(pair) != 2 or pair[0] == pair[1] or not all(map(is_value, pair)):
            return
        start = at + 1
        if self.said(start, "of"):
            ends = {end for values, end, now in self.noun_phrase(start + 1, state) if values == pair and now == state}
            if len(ends) != 1:
                return
            start = ends.pop()

        subject, counterpart = sp.Dummy("member"), sp.Dummy("counterpart")
        local = replace(state, counterpart=counterpart)
        for condition, stop, after in self.predicate(subject, start, local):
            if after != local or condition.tests or not condition.relations:
                continue
            first, second = ({subject: a, counterpart: b} for a, b in (pair, pair[::-1]))
            left = replace(condition, relations=tuple(row.xreplace(first) for row in condition.relations))
            right = replace(condition, relations=tuple(row.xreplace(second) for row in condition.relations))
            yield left | right, stop, state

    def clause(self, at: int, state: State) -> Iterator[Way]:
        from core.cognition.number_membership import bind_memberships, has_membership

        written = self.math(at, state)
        if has_membership(written):
            bound = bind_memberships(written, state, self.cond_of)
            if bound is not None:
                yield Condition(), at + 1, bound
                members = bound.spoken[-1][1]
                owner = members if len(members) > 1 else members[0]
                yield from self.said_after(owner, at + 1, bound)
                for end, last in self._possessed_constraint(owner, at + 1, bound):
                    yield Condition(), end, last
            return
        cond = self._whole_cond(at, state)
        if cond is not None:
            functions, rest = definitions(cond, state.functions)
            yield rest, at + 1, replace(state, functions={**state.functions, **functions})
        elif self.word(at).tag != "MATH":
            for each, then, now in self.satisfied(at, state):
                functions, rest = definitions(each, now.functions)
                yield rest, then, replace(now, functions={**now.functions, **functions})
        yield from self._has_so_many_solutions(at, state)
        yield from self._about_one_of_a_pair(at, state)
        yield from self.told_of_a_figure(at, state)
        # "X is divided by Y": the remainder and the quotient are of these.
        for (one, other), then, now in self._a_division(at, state):
            yield Condition(), then, replace(now, division=(one, other))
        if self.said(at, "there") and (self.word(at + 1).lemma == "be" or verb_is(self.word(at + 1).lemma, "exist")):
            for one, then, now in self.listed(at + 2, state):
                if all(is_value(each) for each in one):
                    yield Condition(), then, now
                    yield from self.said_after(one[0] if len(one) == 1 else one, then, now)
        if self.word(at).low == "we" and self.word(at + 1).lemma in ("have", "know"):
            yield from self.clause(at + (3 if self.said(at + 2, "that") else 2), state)
        for one, then, now in self.listed(at, state):
            one = one[0] if len(one) == 1 else one
            if isinstance(one, Things):
                one, now = self._as_letter(one, now)
            if isinstance(one, tuple) and one[:1] == ("the value",):
                one = one[1]
            if isinstance(one, tuple) and any(isinstance(each, str) for each in one):
                continue
            yield from self.predicate(one, then, now)


class _Reader(_Sayings):
    """One sentence: what it states, and what it asks for."""

    # ---- sentences

    def sentence(self, state: State) -> Iterator[State]:
        last = len(self.words)
        while last and self.words[last - 1].tag in (".", ":", ",") or last and self.words[last - 1].low in (".", "?", "!", ":"):
            last -= 1
        mine = _Reader(self.words[:last], self.functions)
        for came, at in itertools.chain(mine._asked(0, state), mine._stated(0, state)):
            if at == last:
                yield mine._keep_definedness(came, 0, last)
        # Conjunctions may be inside an operand. Only split when both
        # sides are independently complete requests, and retain both
        # interpretations for the agreement check.
        for i in range(1, last-1):
            if mine.word(i).tag != "CC" or mine.word(i).low != "and":
                continue
            end = i - int(mine.word(i-1).text == ",")
            part = _Reader(self.words[:end], self.functions)
            for first, stop in part._asked(0, state):
                if stop == end:
                    first = part._keep_definedness(first, 0, stop)
                    for second, final in mine._asked(i+1, first):
                        if final == last:
                            yield mine._keep_definedness(second, i + 1, final)
        if (state.asked and state.asked[0] == "value" and self.words[-1].text == "?"
                and mine.said(0, "and")):
            for value, stop, after in mine.value(1, state.next_question()):
                if stop == last and is_value(value):
                    yield mine._keep_definedness(replace(after, asked=("value", value)), 1, stop)

    def _keep_definedness(self, state: State, start: int, end: int) -> State:
        lost = tuple(divisor for word in self.words[start:end]
                     if word.tag == "MATH" and (part := tex_of(word.tex, self.functions))
                     for divisor in part.cancelled_divisors())
        if not lost:
            return state
        return replace(state, required_nonzero=tuple(dict.fromkeys((*state.required_nonzero, *lost))))

    def _stated(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        word = self.word(at)
        if word.low in ("suppose", "assume", "given", "if", "and", "also", "then"):
            at += 1
            if self.said(at, "that"):
                at += 1
        if word.low == "let":
            yield from self._let(at + 1, state)
            return
        yield from self.of_a_row(at, state)
        if self.said(at, "in"):
            for _, end, described in self.the_figure(at + 1, state):
                if self.said(end, ","):
                    for inside, then, now in self.clauses(end + 1, described):
                        yield now.holding(inside), then
            for _, end, new in self.the_row(at + 1, state):
                if self.said(end, ","):
                    for inside, then, now in self.clauses(end + 1, new):
                        yield now.holding(inside), then
        for cond, then, now in self.clauses(at, state):
            yield now.holding(cond), then

    def _let(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        import sympy as sp

        from core.cognition.number_membership import has_membership

        cond = self._whole_cond(at, state)
        if cond is not None or has_membership(self.math(at, state)):
            for each, then, now in self.clauses(at, state):
                declared = now.holding(each)
                if cond is not None and each.relations and not each.tests and all(
                    isinstance(row, sp.Eq) and row.lhs.is_Symbol and row.lhs not in row.rhs.free_symbols
                    for row in each.relations
                ):
                    names = tuple(row.lhs for row in each.relations)
                    if len(set(names)) == len(names) and not (set(names) & set().union(*(row.rhs.free_symbols for row in each.relations))):
                        declared = replace(declared, spoken=(*declared.spoken, ("number", names)))
                yield declared, then
        for letters, then, now in self.listed(at, state):
            if not all(getattr(each, "is_Symbol", False) for each in letters) or self.word(then).low != "be":
                continue
            step = then + 1
            for other, end, last in self.value(step, now):
                conds = Condition()
                after = last
                if isinstance(other, Things):
                    for condition, final, declared in self._declared_domain(letters, other, end, last):
                        yield declared.holding(condition), final
                    continue
                elif isinstance(other, tuple) and other[:1] == ("pick",):
                    conds = Condition((sp.Eq(letters[0], the_pick(other, after), evaluate=False),))
                elif isinstance(other, tuple) and len(other) == len(letters) and all(map(is_value, other)):
                    conds = Condition(tuple(sp.Eq(a, b, evaluate=False) for a, b in zip(letters, other, strict=True)))
                elif is_value(other) and len(letters) == 1:
                    conds = Condition((sp.Eq(letters[0], other, evaluate=False),))
                else:
                    continue
                after = replace(after, spoken=(*after.spoken, ("number", tuple(letters))))
                yield after.holding(conds), end
                for more, final, then_state in self.said_after(letters[0] if len(letters) == 1 else letters, end, after):
                    yield then_state.holding(conds + more), final

    def _asked(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        word = self.word(at)
        if word.low == "in":
            # A fronted complement still has to bind to a role in the
            # request. Reattach the entire constituent and check coverage.
            for cut in range(at + 2, len(self.words) - 1):
                if not self.said(cut, ","):
                    continue
                attached = _Reader((*self.words[cut + 1:], *self.words[at:cut]), self.functions)
                for requested, end, now in attached._request(0, state.next_question()):
                    if end == len(attached.words):
                        yield replace(now, asked=requested), len(self.words)
            return
        if word.low in ("if", "when", "given", "suppose", "for", "let", "and") or word.low == "then":
            begins = at + 1 + (1 if self.said(at + 1, "that") else 0)
            if word.low != "then":
                base = state.next_question() if word.low == "and" else state.opening_case()
                for cond, then, now in self.clauses(begins, base):
                    step = then + 1 if self.said(then, ",") else then
                    step = step + 1 if self.said(step, "then") else step
                    if step < len(self.words):
                        for requested, end in self._asked(step, now.holding(cond)):
                            yield (requested if word.low == "and" else requested.under_case(base)), end
                if word.low == "for":
                    yield from self._for_how_many(at + 1, state)
            else:
                yield from self._asked(begins, state)
            return
        if state.asked is not None and word.tag in ("VB", "NNP", "NN", "VBP"):
            yield from self._written_as(at, state)
            if any(one.lemma == "answer" for one in self.words[at:]):
                return
        context = state.next_question()
        for asked, then, now in self._request(at, context):
            came = replace(now, asked=asked)
            yield came, then
            if self.said(then, "in", "terms", "of") and asked[0] == "value":
                for letters, end, last in self.listed(then + 3, came):
                    if all(getattr(each, "is_Symbol", False) for each in letters):
                        yield replace(last, asked=("in terms of", asked[1], letters)), end
            stop = then + 1 if self.said(then, ",") and self.word(then + 1).low in ("as", "in") else then
            if self.word(stop).low in ("as", "in") and stop + 1 < len(self.words):
                for form, end, last in self._a_form(stop + 1, came):
                    yield replace(last, form=form), end
            if state.case_base is None:
                yield from self._qualified_after(then, came, context)
        if state.case_base is not None and any(word.low in _TRAILING_CASE_CONNECTIVES for word in self.words[at:]):
            base = state.opening_case()
            for asked, then, now in self._request(at, base):
                yield from self._qualified_after(then, replace(now, asked=asked), base)

    def _qualified_after(self, then: int, came: State, base: State) -> Iterator[tuple[State, int]]:
        """Attach the complete trailing condition to the question it qualifies."""
        step = then + 1 if self.said(then, ",") else then
        if self.word(step).low in _TRAILING_CASE_CONNECTIVES:
            step += 2 if self.said(step + 1, "that") else 1
            for cond, end, last in self.clauses(step, came):
                yield last.holding(cond).under_case(base), end

    def _for_how_many(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        """"For how many integers n is ...?", "For what value of x does ...?"."""
        count = self.said(at, "how", "many")
        begins = at + 2 if count else at + 1
        if not count and self.word(at).low not in ("what", "which"):
            return
        for one, then, now in self.noun_phrase(begins, state):
            letter = one.letter if isinstance(one, Things) else one[1] if isinstance(one, tuple) and one[:1] in (("values",), ("the value",)) else one
            if not getattr(letter, "is_Symbol", False):
                continue
            step = then + 1 if self.word(then).low in ("is", "are", "does", "do", "will") else then
            moved = [*self.words[:step]]
            verb = self.word(then)
            for cut in range(step + 1, len(self.words)):
                # The verb goes back to where it stands when nothing is asked.
                turned = _Reader([*self.words[step:cut], *([verb] if verb.lemma == "be" else []), *self.words[cut:]], self.functions)
                for cond, end, last in turned.clauses(0, now):
                    if end == len(turned.words):
                        after = last.holding(cond)
                        if isinstance(one, Things) and letter not in after.things:
                            after = replace(after, things={**after.things, letter: one})
                        yield replace(after, asked=("how many", ("values", letter, 0)) if count else ("value", letter)), len(self.words)
                if verb.lemma != "be":
                    break
            _ = moved

    def _request(self, at: int, state: State) -> Iterator[Way]:
        word = self.word(at)
        if self.said(at, "how", "many"):
            yield from self._how_many(at + 2, state)
            return
        if word.low == "how" and self.word(at + 2).lemma == "be" and (measure := measure_of_being(self.word(at + 1).low)):
            # "How long is one side?" asks for the length of it.
            asks = [Word(low, low, tag) for low, tag in (("the", "DT"), (measure, "NN"), ("of", "IN"))]
            turned = _Reader([*self.words[:at], *asks, *self.words[at + 3:]], self.functions)
            yield from ((("value", one), then, now) for one, then, now in turned.value(at, state))
            return
        if word.low == "what" and self.word(at + 1).lemma in ("do", "will", "would") and self.word(at + 2).tag == "PRP" and any(verb_is(self.word(at + 3).lemma, one) for one in ("get", "have", "obtain")) and self.word(at + 4).low in ("when", "if"):
            # "What do you get when you multiply 6 by 7?"
            for one, then, now in self.worked(at + 5, state):
                yield ("value", one), then, now
            return
        if word.low in ("what", "which"):
            if self.word(at + 1).lemma == "be":
                for one, then, now in self.value(at + 2, state):
                    yield ("value", one), then, now
            elif self.word(at + 1).tag in ("NN", "NNS", "JJ", "JJS", "CD", "JJR"):
                for one, then, now in self.noun_phrase(at + 1, state):
                    if isinstance(one, Things):
                        for cond, end, last in self.predicate(one.letter, then, now):
                            yield ("value", with_this(one, cond)), end, last
                yield from self._possessed_value(at + 1, state)
            return
        change = next((one for one in ("simplify", "expand", "factor", "solve", "convert", "express", "round") if verb_is(word.lemma, one)), None)
        step = at + 1
        if self.word(step).low == ":":
            step += 1
        if change == "solve":
            yield from self._to_solve(step, state)
            return
        if change in ("simplify", "expand", "factor"):
            for one, then, now in self.value(step, state):
                if is_value(one):
                    yield (change, one), then, now
            return
        if change in ("express", "convert"):
            for one, then, now in self.value(step, state):
                if is_value(one) and self.word(then).low in ("as", "to", "in"):
                    for form, end, last in self._a_form(then + 1, now):
                        yield ("value", one), end, replace(last, form=form)
            return
        if change is None and asks_for(word.lemma) or word.tag in ("VB", "VBP") and asks_for(word.lemma):
            for one, then, now in self.value(step, state):
                if not (isinstance(one, tuple) and one and self.cond_of(one[0])):
                    yield ("value", one), then, now

    def _possessed_value(self, at: int, state: State) -> Iterator[Way]:
        """In 'what degree does P have', P supplies the head's missing operand."""
        for cut in range(at + 1, min(len(self.words), at + 8)):
            if self.word(cut).lemma != "do" or self.word(cut).tag not in ("VBP", "VBZ"):
                continue
            for operand, end, now in self.value(cut + 1, state):
                if not is_value(operand) or self.word(end).lemma != "have":
                    continue
                for value, then, last in self._headed(self.words[at:cut], cut, now, (operand,), True, None):
                    if then == cut and (is_value(value) or isinstance(value, tuple) and all(map(is_value, value))):
                        yield ("value", value), end + 1, last

    def _how_many(self, at: int, state: State) -> Iterator[Way]:
        for one, then, now in self.noun_phrase(at, state):
            if isinstance(one, NumberSolutionSet) or isinstance(one, tuple) and one[:1] in (("values",), ("digits",)):
                yield ("how many", one), then, now
                if isinstance(one, tuple) and one[0] == "values" and one[1].is_Symbol:
                    for cond, end, last in self.predicate(one[1], then, now):
                        yield ("how many", one), end, last.holding(cond)  # "how many values of n satisfy n² < 50"
                continue
            things = one
            if getattr(one, "is_Symbol", False) and one in now.things:
                things = now.things[one]
            if not isinstance(things, Things):
                continue
            step = then + 2 if self.said(then, "are", "there") else then
            if then == len(self.words) or step == then and self.word(then).low in (",", "in"):
                yield ("how many", things), then, now
            if step > then:
                yield ("how many", things), step, now
                for full, end, last in self._said_on(things, step, now):
                    yield ("how many", full), end, last
            else:
                for cond, end, last in self.predicate(things.letter, then, now):
                    yield ("how many", with_this(things, cond)), end, last
                if self.word(then).low in ("does", "do") and (_is := True):
                    # "How many divisors does 60 have?"
                    for whose, end, last in self.value(then + 1, now):
                        if is_value(whose) and self.word(end).lemma == "have":
                            for again, stop, final in self._headed(self.words[at:then], then, last, (whose,), False, None):
                                if stop == then and (isinstance(again, Things) or isinstance(again, tuple) and again[:1] == ("digits",)):
                                    yield ("how many", again), end + 1, final

    def _to_solve(self, at: int, state: State) -> Iterator[Way]:
        letters: tuple[Any, ...] = ()
        if self.said(at, "for"):
            for one, then, now in self.value(at + 1, state):
                named = one if isinstance(one, tuple) else (one,)
                if all(getattr(each, "is_Symbol", False) for each in named):
                    letters = named
                    if then == len(self.words):
                        yield ("solve", letters), then, now
                    step = then
                    while self.word(step).low in (":", "in", "the", "equation", ",", "if", "given", "that", "inequality"):
                        step += 1
                    if self.said(step, "such", "that") or self.said(step, "so", "that"):
                        step += 2
                    if step > then:
                        for cond, end, last in itertools.chain(self.satisfied(step, now), self.clauses(step, now)):
                            yield ("solve", letters), end, last.holding(cond)
            return
        for cond, then, now in itertools.chain(self.satisfied(at, state), self.clauses(at, state)):
            free = set().union(*(one.free_symbols for one in cond.relations)) if cond.relations else set()
            if self.said(then, "for"):
                for one, end, last in self.value(then + 1, now):
                    if getattr(one, "is_Symbol", False):
                        yield ("solve", (one,)), end, last.holding(cond)
            elif len(free) == 1:
                yield ("solve", tuple(free)), then, now.holding(cond)

    # ---- how the answer is to be written

    def _written_as(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        """"Express your answer as a common fraction."."""
        step = at + 1
        if not any(verb_is(self.word(at).lemma, allowed) for allowed in ("write", "express", "give", "state", "report", "present", "enter")):
            return
        if self.word(step).tag == "PDT":
            step += 1
        if self.word(step).tag in ("PRP$", "DT"):
            step += 1
        while self.word(step).low in ("final", "numeric", "numerical", "exact"):
            step += 1
        noun = self.word(step)
        if noun.tag not in ("NN", "NNS") or not (kind_named(noun.lemma) in ("solution", "value") or noun.lemma in ("answer", "result")):
            return
        step += 1
        step += int(self.said(step, ",", "separated"))
        if self.said(step, "separated", "by", "commas"):
            if isinstance(what := state.asked[1], NumberSolutionSet) or state.asked[0] == "solve" or isinstance(what, tuple) and what[:1] == ("values",):
                every = state.every_root or noun.tag == "NNS" and kind_named(noun.lemma) == "solution"
                yield replace(state, form=state.form or ("plain", None), every_root=every), step + 3
            return
        if self.word(step).low not in ("as", "in", "to", "using"):
            return
        for form, then, now in self._a_form(step + 1, state):
            yield replace(now, form=form), then

    def _a_base(self, words: Sequence[Word], state: State) -> int | None:
        """"base 11", "base ten", "a base 10 integer"."""
        kept = [one for one in words if one.low not in ("-", "in") and kind_named(one.lemma) not in ("integer", "number")]
        if len(kept) != 2 or kept[0].lemma != "base":
            return None
        size, _ = number_in(kept, 1) if kept[1].tag != "MATH" else (None, 0)
        found = tex_of(kept[1].tex, self.functions) if kept[1].tag == "MATH" else None
        if found is not None and len(found.statements) == 1 and getattr(found.statements[0], "is_Integer", False):
            size = int(found.statements[0])
        size = size if size is not None else read_spoken_integer(kept[1].low)
        return size if size is not None and 2 <= size <= 36 else None

    def _a_form(self, at: int, state: State) -> Iterator[Way]:
        if self.word(at).tag in ("DT", "PRP$"):
            at += 1
        words = self.words[at:]
        if (of_base := self._a_base(words, state)) is not None:
            yield ("base", of_base), len(self.words), state
            return
        end = len(self.words)
        if not words or any(one.tag not in ("NN", "NNS", "NNP", "JJ", "JJS", "JJR", "VBN") for one in words):
            return
        nouns = {one.lemma for one in words}
        if len(words) <= 2 and is_a_unit(words[-1].lemma) and all(one.low in ("square", "cubic") for one in words[:-1]):
            unit = words[-1].lemma
            yield ("plain", None), end, state if unit == "degree" else in_these_units(state, unit)
        elif "mixed" in nouns and not nouns - {"mixed", "number", "fraction", "form"}:
            yield ("mixed", None), end, state
        elif "decimal" in nouns and not nouns - {"decimal", "number", "form", "expansion"}:
            yield ("decimal", None), end, state
        elif nouns & {"percent", "percentage"} and not nouns - {"percent", "percentage", "form"}:
            yield ("percent", None), end, state
        elif "interval" in nouns and not nouns - {"interval", "notation"}:
            yield ("interval", None), end, state
        elif nouns and not nouns - {"fraction", "common", "low", "term", "simple", "simplified", "form", "integer", "improper", "radical", "simplest", "number", "lowest", "reduced", "whole",
                                    "pair", "ordered", "triple", "exact", "notation", "comma"}:
            yield ("plain", None), end, state


# ---- the answer

@dataclass(frozen=True)
class InNumbers:
    """A question of numbers read to its last word: every way it was read."""

    ways: tuple[State, ...]
    text: str = ""


def selected_numbers(words: Sequence[Word], domain: tuple[int, ...]) -> frozenset[int] | None:
    """Ground a predicate on an explicitly supplied finite integer domain."""
    import sympy as sp

    from core.reasoning.numbers_that_fit import _holds

    if not 1 <= len(words) <= 64 or not 1 <= len(domain) <= 1024:
        return None
    referent = sp.Dummy("outcome")
    reader = _Reader(words, frozenset())
    readings = itertools.chain(reader.predicate(referent, 0, State()), reader.complement(referent, 0, State()))
    agreement = None
    try:
        for index, (condition, end, state) in enumerate(readings):
            if index >= 32:
                return None
            if end != len(words):
                continue
            statement = state.holding(condition).told()
            accepted = set()
            for number in domain:
                result = _holds(statement, {referent: sp.Integer(number)})
                if result is None:
                    return None
                if result:
                    accepted.add(number)
            selected = frozenset(accepted)
            if agreement is not None and agreement != selected:
                return None
            agreement = selected
    except (NoOneValueError, TypeError, AttributeError, ValueError, RecursionError):
        return None
    return agreement


def asked_in_numbers(sentences: Sequence[Sequence[Word]], text: str = "") -> InNumbers | None:
    """Every way ``sentences`` can be read to the last word as asking for something of numbers. None where there is none."""
    functions = functions_named_in(text)
    states = [State()]
    for words in sentences:
        found: list[State] = []
        for state in states:
            try:
                # One more derivation is evidence the frontier is incomplete.
                # A surviving prefix cannot establish unanimous agreement.
                found.extend(itertools.islice(_Reader(words, functions).sentence(state), _WAYS + 1 - len(found)))
                if len(found) > _WAYS:
                    return None
            except LeftError:
                return None
            except (NoOneValueError, TypeError, AttributeError, RecursionError):
                continue
        states = found
        if not states:
            return None
    states = [one for one in states if one.asked is not None]
    return InNumbers(tuple(states), text) if states else None


def come_to(read: InNumbers) -> tuple[str, str] | None:
    """The answer every reading comes to and how it was found. None where they part, or where one of them comes to nothing."""
    answers: set[tuple[str, ...]] = set()
    for state in read.ways:
        try:
            answer = tuple(answer_of(part, read.text) for part in (*state.earlier, state))
        except (NoOneValueError, NotImplementedError, TypeError, ValueError, AttributeError, ZeroDivisionError, KeyError, IndexError, OverflowError, RecursionError) as why:
            logger.debug("one way of reading it comes to nothing: %s", why)
            return None
        if not all(answer):
            return None
        answers.add(answer)
        if len(answers) > 1:
            return None
    if len(answers) != 1:
        return None
    outputs, = answers
    if len(outputs) > 1:
        return "\n".join(f"{i}. {s}" for i, s in enumerate(outputs, 1)), "The results are in question order."
    return outputs[0], "Every word of the question was read, and what it asks for was worked out exactly."
