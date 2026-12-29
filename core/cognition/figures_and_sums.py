"""Numbers as they are written and said, and the sums of them: a term, a value, a list, a division."""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.figure_labels import bound_segments, named_corner
from core.cognition.what_numbers_come_to import the_pick
from core.cognition.words_of_numbers import (
    ORDINALS,
    Condition,
    NumberCollection,
    NumberSolutionSet,
    OrderedNumbers,
    PendingNumberOperation,
    State,
    Way,
    Word,
    divides,
    gone_on,
    is_value,
    operation_named,
    tex_of,
    verb_is,
)
from core.reasoning.numbers_that_fit import NoOneValueError, Things
from core.utils.english_cardinals import read_spoken_integer

if TYPE_CHECKING:
    from core.reasoning.mathematics_in_tex import Written


class Figures:
    """Numbers, letters and expressions, and what is put to them by the words between."""

    if TYPE_CHECKING:
        def noun_phrase(self, at: int, state: State) -> Iterator[Way]: ...

    def __init__(self, words: Sequence[Word], functions: frozenset[str]) -> None:
        self.words = words
        self.functions = functions

    def word(self, at: int) -> Word:
        return self.words[at] if at < len(self.words) else Word("", "", "END")

    def said(self, at: int, *forms: str) -> bool:
        return all(self.word(at + step).low == one for step, one in enumerate(forms))

    # ---- mathematics standing in the sentence

    def written(self, at: int, state: State) -> Written | None:
        """Use locally declared scalar factors only in the scope of a product."""
        word = self.word(at)
        factors = frozenset()
        if (at and re.search("[A-Z][A-Z]", word.tex) and not state.figures
                and operation_named(self.word(at-1).lemma) == "product"):
            factors = frozenset(letter.name for letter in state.things
                                if getattr(letter, "is_Symbol", False) and re.fullmatch("[A-Z]", letter.name))
        return tex_of(word.tex, self.functions.union(state.functions, state.function_parities), factors)

    def math(self, at: int, state: State) -> list[Any]:
        word = self.word(at)
        if word.tag != "MATH":
            return []
        if word.stands is not None:
            return [word.stands]
        if state.digit_names and re.fullmatch(r"[0-9A-Za-z]+", literal := word.tex.strip()):
            letters = {character for character in literal if character.isalpha()}
            if letters and letters <= state.digit_names and any(character.isdigit() for character in literal):
                # A bare numeral followed by a declared digit can mean a
                # product or a filled-in numeral. Neither is licensed alone.
                return []
        if state.collections:
            from core.cognition.number_collections import written_collection

            if (value := written_collection(word.tex, state)) is not None:
                return [value]
        found = self.written(at, state)
        if found is None:
            return named_corner(word.tex, state) if state.figures else []
        return [bound_segments(statement, state) for statement in found.statements] if state.figures else found.statements

    def cond_of(self, statement: Any) -> Condition | None:
        import sympy as sp

        if isinstance(statement, (sp.Rel, sp.And, sp.Or, sp.Not)):
            return Condition((statement,))
        if isinstance(statement, tuple) and statement and statement[0] == "mod":
            _, one, other, by = statement
            return divides(by, one - other)
        if isinstance(statement, tuple) and statement and all(isinstance(one, sp.Rel) or isinstance(one, tuple) and one[:1] == ("mod",) for one in statement):
            conds = [self.cond_of(one) for one in statement]
            return functools.reduce(lambda a, b: a + b, conds)  # type: ignore[arg-type]
        return None

    # ---- values: "three times the sum of 4 and x"

    def value(self, at: int, state: State) -> Iterator[Way]:
        """A value with the operations that follow it."""
        from core.cognition.spoken_arithmetic import extend

        for one, then, now in self.term(at, state):
            yield from extend(self, one, then, now)

    def one_number(self, at: int, state: State) -> Iterator[Way]:
        """A term that is reckoned with: a thing only described is a number that is not known yet."""
        for one, then, now in self.term(at, state):
            if isinstance(one, Things) and one.many in (None, 1) and one.listed is None:
                one, now = self._as_letter(one, now)
            elif isinstance(one, tuple) and one[:1] == ("pick",):
                try:
                    one = the_pick(one, now)  # "the largest prime below 20" is one number
                except (NoOneValueError, TypeError, ValueError, AttributeError):
                    continue
            if is_value(one):
                yield one, then, now

    def term(self, at: int, state: State) -> Iterator[Way]:  # noqa: PLR0912
        import sympy as sp

        from core.cognition.spoken_arithmetic import follows_value, operand

        word = self.word(at)
        if word.low == "(":
            for value, then, now in self.value(at + 1, state):
                if is_value(value) and self.said(then, ")"):
                    yield value, then + 1, now
            return
        if word.tag == "MATH":
            found = self.math(at, state)
            if len(found) == 1 and isinstance(found[0], NumberCollection):
                yield found[0], at + 1, state
                return
            if (len(found) == 1 and isinstance(found[0], tuple) and all(map(is_value, found[0]))
                    and any(each.free_symbols for each in found[0])):
                yield OrderedNumbers(found[0]), at + 1, state
                return
            if len(found) == 1 and is_value(found[0]):
                yield found[0], at + 1, state
                scalar = isinstance(found[0], sp.Expr)
                if scalar and found[0].is_number and (with_unit := self.unit_after(found[0], at + 1, state)) is not None:
                    yield with_unit
                if self.said(at + 1, "of"):
                    for other, then, now in operand(self, at + 2, state):
                        if is_value(other) and scalar and found[0].is_number:
                            yield found[0] * other, then, now
            elif found and (numbers := gone_on(found)) is not None:
                yield numbers, at + 1, state
            return
        many, then = self.number(at)
        if many is not None:
            yield many, then, state
            if (with_unit := self.unit_after(many, then, state)) is not None:
                yield with_unit
            if follows_value(self, then):
                return  # A stated operator cannot turn into part of a noun phrase.
        part, then = self.part(at)
        if part is not None:
            yield part, then, state
            after = then + 1 if self.said(then, "of") else then
            for other, end, now in operand(self, after, state):
                if is_value(other):
                    yield part * other, end, now
        times = {"twice": sp.Integer(2), "double": sp.Integer(2), "triple": sp.Integer(3), "thrice": sp.Integer(3), "half": sp.Rational(1, 2)}.get(word.low)
        if times is not None:
            after = at + 2 if self.said(at + 1, "of") else at + 1
            for other, end, now in operand(self, after, state):
                if is_value(other):
                    yield times * other, end, now
        yield from self.noun_phrase(at, state)

    def number(self, at: int) -> tuple[Any | None, int]:
        import sympy as sp

        word = self.word(at)
        if word.tag not in ("CD", "NN", "JJ", "LS", "NNP") and not word.text[:1].isdigit():
            return None, at
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+", word.text):
            return sp.Rational(word.text.replace(",", "")), at + 1
        spoken: list[str] = []
        best: tuple[Any | None, int] = (None, at)
        for step in range(at, min(at + 8, len(self.words))):
            spoken.append(self.words[step].low)
            written = " ".join(spoken).replace(" - ", "-")
            if (many := read_spoken_integer(written)) is not None:
                best = sp.Integer(many), step + 1
        return best

    def unit_after(self, value: Any, at: int, state: State) -> Way | None:
        return None

    def part(self, at: int) -> tuple[Any | None, int]:
        """A fraction said in words: "two-thirds", "one half"."""
        import sympy as sp

        many, then = self.number(at)
        if many is None or many > 99:
            return None, at
        then = then + 1 if self.said(then, "-") else then
        named = {**{one: k + 1 for k, one in enumerate(ORDINALS) if k > 1}, "half": 2, "halve": 2, "quarter": 4}
        size = named.get(self.word(then).low) or named.get(self.word(then).low.removesuffix("s"))
        return (sp.Rational(int(many), size), then + 1) if size else (None, at)

    def _is_figure(self, at: int) -> bool:
        word = self.word(at)
        return word.tag == "CD" or word.tag == "MATH" and word.tex.strip().isdigit()

    def worked(self, at: int, state: State, *, direct: bool = False) -> Iterator[Way]:
        """"Multiply X by Y", "adding X and Y", "you subtract X from Y": what is done to numbers, said as something somebody does."""
        at += 1 if self.said(at, "you") else 0
        word = self.word(at)
        tagged = word.tag in ("VB", "VBP", "VBG", "NN", "NNP")
        if not word.lemma or not (tagged or direct and word.tag == "RB" and self.word(at + 1).tag == "MATH"):
            return
        alone: dict[str, Callable[[Any], Any]] = {"double": lambda a: 2 * a, "triple": lambda a: 3 * a, "halve": lambda a: a / 2, "square": lambda a: a ** 2, "cube": lambda a: a ** 3}
        done = next((name for name in ("add", "subtract", "multiply", "divide", *alone) if verb_is(word.lemma, name)), None)
        if done is None:
            return
        literal = self.word(at + 1)
        if done not in alone and literal.tag == "MATH":
            from core.reasoning.mathematics_in_tex import NotReadError, read_tex

            try:
                written = read_tex(literal.tex.rstrip(" .,;?"), requested_operation=done,
                                   functions=self.functions.union(state.functions, state.function_parities))
            except NotReadError:
                pass
            else:
                if (len(written.statements) == 1 and not written.listed and not written.units
                        and not written.in_degrees and is_value(value := written.statements[0])):
                    yield value, at + 2, state
        for one, then, now in self.one_number(at + 1, state):
            if done in alone:
                yield alone[done](one), then, now
                continue
            joins = {"add": ("to", "and"), "subtract": ("from",), "multiply": ("by", "and"), "divide": ("by",)}[done]
            if self.word(then).low not in joins:
                continue
            for other, end, last in self.one_number(then + 1, now):
                if done == "divide" and other == 0:
                    continue
                if done == "divide":
                    yield one / other, end, last.requiring_nonzero(other)
                else:
                    yield one + other if done == "add" else other - one if done == "subtract" else one * other, end, last

    def _a_division(self, at: int, state: State, *, per_member: bool = False) -> Iterator[Way]:
        """Read the dividend and divisor, retaining a group for pointwise division."""
        def operand(value: Any) -> bool:
            if per_member:
                return isinstance(value, tuple) and 2 <= len(value) <= 16 and all(map(is_value, value))
            return is_value(value)

        if verb_is(self.word(at).lemma, "divide") and self.word(at).tag in ("VBG", "VB", "VBP") or self.said(at, "you") and verb_is(self.word(at + 1).lemma, "divide"):
            begins = at + 1 if self.word(at).low != "you" else at + 2
            for one, then, now in self.value(begins, state):
                if self.said(then, "by") and operand(one):
                    for other, end, last in self.value(then + 1, now):
                        if is_value(other):
                            yield (one, other), end, last
            return
        for one, then, now in self.term(at, state):
            if not operand(one) and (per_member or not isinstance(one, Things)):
                continue
            step = then + 1 if self.word(then).low in ("is", "are") else then
            if verb_is(self.word(step).lemma, "divide") and self.said(step + 1, "by"):
                for other, end, last in self.term(step + 2, now):
                    if is_value(other):
                        value, after = self._as_letter(one, last)
                        yield (value, other), end, after

    def _as_letter(self, one: Any, state: State) -> tuple[Any, State]:
        """A thing described, taken as one number that is spoken of from here on."""
        if not isinstance(one, Things):
            return one, state
        letter = one.letter
        return letter, replace(state, things={**state.things, letter: one}, spoken=(*state.spoken, ("number", (letter,))))

    def listed(self, at: int, state: State) -> Iterator[Way]:
        """Several values said one after another, or all of the things a phrase describes."""
        for one, then, now in self.value(at, state):
            if isinstance(one, tuple) and all(map(is_value, one)):
                yield one, then, now
                values: tuple[Any, ...] = one
            elif isinstance(one, Things):
                yield (one,), then, now  # "the first 20 positive integers" are one description too
                continue
            elif _can_be_a_list_item(one):
                values = (one,)
                yield values, then, now
            else:
                continue
            yield from self._more(values, then, now)

    def _more(self, values: tuple[Any, ...], at: int, state: State) -> Iterator[Way]:
        step = at
        if self.said(step, ","):
            step += 1
        if self.said(step, "and"):
            step += 1
        if step == at:
            return
        for one, then, now in self.value(step, state):
            if _can_be_a_list_item(one):
                yield (*values, one), then, now
                yield from self._more((*values, one), then, now)
            elif isinstance(one, tuple) and all(map(is_value, one)):
                yield (*values, *one), then, now


def _can_be_a_list_item(value: Any) -> bool:
    return (is_value(value) or isinstance(value, (PendingNumberOperation, NumberSolutionSet, NumberCollection))
            or isinstance(value, tuple) and value[:1] in (("pick",), ("values",), ("the value",), ("digits",)))
