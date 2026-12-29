"""What is said of a number beside its name: before it, after it, and what it is picked by."""
from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.figures_and_sums import Figures
from core.cognition.figures_told import FiguresTold
from core.cognition.number_projections import coordinate_names, introduce
from core.cognition.numbers_in_a_row import InARow
from core.cognition.words_of_numbers import (
    BOUNDS,
    ORDINALS,
    PLACE,
    TESTS,
    Condition,
    State,
    Way,
    Word,
    divides,
    holds_where,
    is_a_power,
    is_power_of,
    is_prime,
    is_value,
    kind_named,
    member_of,
    names_what_is_written,
    number_in,
    remainder_holds,
    verb_is,
    which_end,
    with_this,
)
from core.reasoning.numbers_described import digits_of, first_of
from core.reasoning.numbers_that_fit import NoOneValueError, Things, _fits
from core.reasoning.radix_projection import Occurrences

logger = logging.getLogger(__name__)


class SaidOfNumbers(InARow, FiguresTold, Figures):
    """What is said of a number that is named: "less than 50", "the smallest", "with three digits"."""

    if TYPE_CHECKING:
        def predicate(self, one: Any, at: int, state: State) -> Iterator[Way]: ...
        def complement(self, one: Any, at: int, state: State, *, after_noun: bool = False) -> Iterator[Way]: ...
        def satisfied(self, at: int, state: State) -> Iterator[Way]: ...
        def _having(self, one: Any, at: int, state: State) -> Iterator[Way]: ...
        def clauses(self, at: int, state: State) -> Iterator[Way]: ...
        def noun_phrase(self, at: int, state: State) -> Iterator[Way]: ...
        def _written_in_a_base(self, at: int, state: State) -> Iterator[Way]: ...
        @staticmethod
        def _says_nothing(word: Word) -> bool: ...

    def _only_adjectives(self, run: Sequence[Word]) -> Callable[[Things], Things] | None:
        kept = [one for one in run if not self._says_nothing(one) or one.low in TESTS or one.low in BOUNDS]
        if not kept:
            return None

        def put(things: Things) -> Things:
            for one in kept:
                things = self._adjective(things, one.low) or things
            return things
        return put

    def _described(self, run: Sequence[Word], kind: str, at: int, state: State, whose: tuple[Any, ...] | None, many: Any | None) -> Iterator[Way]:  # noqa: PLR0912
        import sympy as sp

        letter = sp.Symbol(f"{PLACE}{state.fresh}")
        state = replace(state, fresh=state.fresh + 1)
        named = [one for one in self.math(at, state)] if self.word(at).tag == "MATH" else []
        symbols = tuple(one for one in named if getattr(one, "is_Symbol", False))
        if named and len(symbols) == len(named):
            at += 1
            if run[-1].tag == "NNS" and len(symbols) == 1:
                symbols, at = coordinate_names(self, symbols, at, state)
        elif named and all(map(is_value, named)):
            return
        elif named:
            symbols = ()
            if not (len(named) == 1 and self.cond_of(named[0])):
                return
        else:
            symbols = ()
        if len(symbols) == 1 and (many is None or many == 1):
            letter = symbols[0]
        things: Things | None = Things(letter, named_letter=bool(symbols), whole=kind not in ("number",), many=int(many) if many is not None else None)
        if run[-1].lemma == "real":
            things = with_this(things, holds_where(letter, TESTS["real"]))
        pick: tuple[int, int] | None = None
        step = len(run) - 2
        words = [one for one in run[:-1]]
        at_word = 0
        square = kind in ("square", "cube")
        of_words: list[str] = []
        while at_word < len(words) and things is not None:
            word = words[at_word]
            # "three-digit", "2-digit"
            size, then = number_in(words, at_word)
            if size is not None:
                then = then + 1 if then < len(words) and words[then].low == "-" else then
                if then < len(words) and words[then].lemma == "digit":
                    things = things.also(low=10 ** (size - 1), high=10 ** size - 1, whole=True)
                    at_word = then + 1
                    continue
                if pick is None and things.many is None:
                    things = replace(things, many=size)
                    at_word = then
                    continue
                if pick is not None and pick[1] in (0, 1):
                    pick = pick[0], size
                    at_word = then
                    continue
                return
            if (end := which_end(word.low)) and pick is None:
                pick = end, things.many or 1
                things = replace(things, many=None)
            elif word.low in ORDINALS and pick is None and word.low == "first":
                pick = -1, 0
            elif word.low in ("consecutive", "successive"):
                things = replace(things, in_a_row=True)
            elif word.low in ("distinct", "different"):
                things = replace(things, distinct=True)
            elif word.low == "perfect" and (square or words[at_word + 1:] and words[at_word + 1].lemma in ("square", "cube")):
                pass
            elif word.lemma in ("square", "cube") and at_word + 1 <= len(words):
                things = self._power_of(things, 2 if word.lemma == "square" else 3)
            elif word.low == "proper" and kind == "divisor":
                of_words.append("proper")
            elif word.low == "common" and kind in ("divisor", "multiple"):
                of_words.append("common")
            elif word.low == "prime" and kind == "divisor":
                things = with_this(things, holds_where(letter, is_prime))
            elif (kind_too := kind_named(word.lemma)) in ("integer", "number", "prime") and word.tag in ("NN", "NNP", "JJ"):
                if kind_too == "prime":
                    things = with_this(things, holds_where(letter, is_prime)).also(low=2)
                things = replace(things, whole=things.whole or kind_too != "number")
            elif word.low in TESTS or not self._says_nothing(word):
                things = self._adjective(things, word.low)
            at_word += 1
        _ = step
        if things is None:
            return
        if pick == (-1, 0):
            pick = -1, things.many or 1
            things = replace(things, many=None)
        if kind == "prime":
            things = with_this(things, holds_where(letter, is_prime)).also(low=2)
        if square:
            things = self._power_of(things, 2 if kind == "square" else 3)
        for after, then, now in self._what_of(things, kind, tuple(of_words), at, state, whose):
            if kind == "digit" and len(symbols) == 1 and isinstance(after, Things):
                now = replace(now, digit_names=now.digit_names | {symbols[0].name})
            for full, end, last in self._said_on(after, then, now):
                yield from self._picked(run, full, pick, symbols, end, last)

    @staticmethod
    def _power_of(things: Things, by: int) -> Things:
        return with_this(things, holds_where(things.letter, lambda one: is_a_power(one, by))).also(low=0 if by == 2 else None, whole=True)

    @staticmethod
    def _adjective(things: Things, word: str) -> Things | None:
        """What one adjective says of numbers. None where it is not known to say anything of them."""
        if word.startswith("non") and word.replace("-", "") in BOUNDS:
            word = word.replace("-", "")
        if word in BOUNDS:
            low, high = BOUNDS[word]
            if not things.whole and word != "natural":
                sign = {"positive": lambda one: one > 0, "negative": lambda one: one < 0, "nonnegative": lambda one: one >= 0, "nonpositive": lambda one: one <= 0}[word]
                return with_this(things, holds_where(things.letter, lambda one: bool(sign(one)))).also(low=0 if low is not None else None, high=0 if high is not None else None)
            return things.also(low=low, high=high, whole=things.whole or word == "natural")
        if word in TESTS:
            whole = things.whole or word not in ("real", "rational")
            if word in ("even", "odd"):
                import sympy as sp

                condition = remainder_holds(things.letter, sp.Integer(2), sp.Integer(word == "odd"))
                return with_this(replace(things, stride=2), condition).also(whole=True)
            made = with_this(things, holds_where(things.letter, TESTS[word]))
            low = 2 if word == "prime" else 0 if word == "whole" else None
            return made.also(whole=whole, low=low)
        return None

    def _what_of(self, things: Things, kind: str, of_words: tuple[str, ...], at: int, state: State, whose: tuple[Any, ...] | None) -> Iterator[Way]:
        """What a multiple, a divisor, a digit or a power is one of."""
        import sympy as sp

        if kind not in ("multiple", "divisor", "digit", "power"):
            yield things, at, state
            return
        ways: Iterator[Way]
        if whose is not None:
            ways = iter([(whose, at, state)])
        elif self.word(at).low in ("of", "in"):
            ways = self.listed(at + 1, state)
            if kind == "digit" and things.many is None and not things.tests:
                for (_, one), then, now in self._written_in_a_base(at + 1, state):
                    if one.is_Integer and one > 0:
                        yield replace(things, listed=tuple(map(sp.Integer, digits_of(one, now.form[1])))), then, replace(now, form=state.form)
        elif kind == "digit":
            yield things.also(low=0, high=9), at, state
            return
        else:
            return
        for values, then, now in ways:
            if not all(map(is_value, values)):
                continue
            if len(values) > 1 and "common" not in of_words:
                continue
            if kind == "multiple":
                made = things
                for one in values:
                    made = with_this(made, divides(one, things.letter))
                if all(one.is_Integer and one > 0 for one in values):
                    made = replace(made, every=int(sp.ilcm(made.every, *values)))
                yield replace(made, whole=True), then, now
            elif kind == "divisor":
                made = things
                for one in values:
                    if len(values) == 1 and one.free_symbols:
                        made = replace(made, goes_into=one)
                    made = with_this(made, divides(things.letter, one))
                    if one.is_Integer and one != 0:
                        made = made.also(high=abs(one), low=None if things.high is not None and things.high < 0 else -abs(one))
                        if "proper" in of_words:
                            made = made.also(high=abs(one) - 1)
                        if made.listed is None and abs(one) < 10 ** 30:
                            made = replace(made, listed=tuple(side * each for each in sp.divisors(int(abs(one))) for side in (sp.Integer(1), sp.Integer(-1))))
                if things.low is None and things.high is None:
                    # Divisors are the positive ones where nothing else is said.
                    yield replace(made.also(low=1), whole=True), then, now
                    if "integer" not in of_words:
                        continue
                yield replace(made, whole=True), then, now
            elif kind == "digit" and len(values) == 1:
                if things.in_a_row or things.many is not None:
                    continue
                allowed = frozenset(i for i in range(10) if _fits(sp.Integer(i), things, {}))
                projection = Occurrences(allowed, things.distinct)
                if values[0].is_Integer:
                    symbols = projection.select(digits_of(values[0]))
                    yield replace(things, listed=tuple(map(sp.Integer, symbols))), then, now
                else:
                    yield ("digits", values[0], projection), then, now
            elif kind == "power" and len(values) == 1 and values[0].is_Integer and values[0] > 1:
                base = int(values[0])
                yield with_this(things, holds_where(things.letter, lambda one, base=base: is_power_of(one, base))).also(low=1), then, now

    def _said_on(self, things: Any, at: int, state: State) -> Iterator[Way]:
        """What is said of things after they are named, one saying after another."""
        yield things, at, state
        if not isinstance(things, Things):
            return
        for cond, then, now in self.said_after(things.letter, at, state):
            yield from self._said_on(with_this(things, cond), then, now)

    def said_after(self, one: Any, at: int, state: State) -> Iterator[Way]:
        """A clause or a phrase that says something of what stands before it."""
        begins = at + 1 if self.said(at, ",") else at
        word = self.word(begins)
        if word.low == "and" or word.low == "but":
            begins += 1
            word = self.word(begins)
        if word.low in ("that", "which", "who"):
            yield from self.predicate(one, begins + 1, state)
        elif self.said(begins, "such", "that") or self.said(begins, "so", "that"):
            yield from self.clauses(begins + 2, state)
        elif word.low == "for" and self.word(begins + 1).low in ("all", "every", "each", "any", "some"):
            for other, then, now in self.noun_phrase(begins + 1, state):
                if isinstance(other, Things) or is_value(other) and other.is_Symbol or isinstance(other, tuple) and all(getattr(each, "is_Symbol", False) for each in other):
                    yield Condition(), then, now if self.word(begins + 1).low == "some" else state
                    if self.said(then, "and") and (more := self.math(then + 1, now)) and all(getattr(each, "is_Symbol", False) for each in more):
                        yield Condition(), then + 2, state
        elif word.low in ("for", "at") and self.word(begins + 1).low in ("which", "whom"):
            yield from self.clauses(begins + 2, state)
        elif word.low == "where" or word.low in ("if", "when", "given") and self.word(begins + 1).tag == "MATH":
            yield from self.clauses(begins + (2 if self.said(begins + 1, "that") else 1), state)
        elif word.low == "with":
            yield from self._having(one, begins + 1, state)
            if self.word(begins + 1).tag == "MATH":
                yield from self.clauses(begins + 1, state)
        elif word.tag == "VBG" and verb_is(word.lemma, "satisfy"):
            yield from self.satisfied(begins + 1, state)
        elif word.tag == "MATH" and (cond := self._whole_cond(begins, state)) is not None and (
                begins == at or self.said(at, ",") and (self.said(begins + 1, ",") or begins + 1 == len(self.words))):
            yield cond, begins + 1, state  # "the integer n, 0 < n < 5, such that ..."
        elif word.low == "in" and self.word(begins + 1).tag == "DT" and self.word(begins + 2).tag in ("NN", "NNS") and (
                cond := self._whole_cond(begins + 3, state)) is not None and names_what_is_written(self.word(begins + 2).lemma):
            yield cond, begins + 4, state  # "the value of n in the equation n + 2 = 9"
        else:
            yield from self.complement(one, begins, state, after_noun=True)

    def _whole_cond(self, at: int, state: State) -> Condition | None:
        found = self.math(at, state)
        conds = [self.cond_of(one) for one in found]
        return functools.reduce(lambda a, b: a + b, conds) if conds and all(one is not None for one in conds) else None  # type: ignore[arg-type,return-value]

    def _picked(self, run: Sequence[Word], things: Any, pick: tuple[int, int] | None, symbols: tuple[Any, ...], at: int, state: State) -> Iterator[Way]:
        import sympy as sp

        head = run[-1].lemma
        if not isinstance(things, Things):
            if pick is None:
                yield things, at, state
            return
        if pick is not None:
            end, size = pick
            if things.whole and things.low is None and things.high is None and things.listed is None and any(one.low == "first" for one in run):
                things = things.also(low=1)  # "the first 20 odd numbers": there is a first only when counting up from one
            if size == 1 and not things.said and not things.named_letter:
                try:
                    yield first_of(things, 1, from_the_top=end > 0)[0], at, state
                    return
                except (NoOneValueError, TypeError, ValueError, AttributeError):
                    logger.debug("which one it is has to wait")
            yield ("pick", things, end, size), at, state
            return
        many = things.many or 0
        if things.in_a_row and many >= 2 and things.listed is None:
            first = symbols[0] if len(symbols) == many else things.letter
            row = tuple(first + things.stride * step for step in range(many))
            first_things = replace(things, letter=first, many=None)
            told = dict(state.things)
            if not things.tests and things.every == 1 and things.goes_into is None and things.stride >= 1:
                # For an increasing affine row a plain interval constrains
                # its first and last terms. Keep those bounds as data.
                last_step = (many - 1) * things.stride
                upper = things.high - last_step if things.high is not None else None
                told[first] = first_things.also(high=upper)
            else:
                told[first] = with_this(replace(first_things, tests=()), functools.reduce(lambda a, b: a + b, (member_of(one, replace(things, many=None)) for one in row)))
            now = replace(state, things=told, spoken=(*state.spoken, (head, row)))
            if len(symbols) == many:
                for letter, one in zip(symbols[1:], row[1:], strict=True):
                    now = replace(now, relations=(*now.relations, sp.Eq(letter, one)))
                    told[letter] = replace(things, letter=letter, many=None, tests=())
            yield row, at, now
            return
        if symbols and (len(symbols) == 1 or many in (0, len(symbols))) or many >= 2 and things.listed is None and run[-1].tag == "NNS":
            letters = symbols or tuple(sp.Symbol(f"{PLACE}{state.fresh + step}") for step in range(many))
            now = introduce(state, letters, things, head=head)
            if now is not None:
                yield (letters[0] if len(letters) == 1 else letters), at, replace(now, fresh=now.fresh + many)
            if len(symbols) == 1:
                yield things, at, state
            return
        yield things, at, state
