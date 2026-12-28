"""The same thing asked in another order: "12 is what percent of 48?", "Simplify and write the result as a fraction: ...".

Each is put back into the order the rest of her reading knows, with every word of it kept, and is read there. A sentence that is read
as it stands is never put in another order."""
from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.figures_told import is_a_unit
from core.cognition.words_of_numbers import State, Way, Word, is_value, kind_named, names_what_is_written, verb_is, which_end
from core.reasoning.numbers_that_fit import Things

__all__ = ["InAnotherOrder", "is_an_instrument"]

_ASKING = ("what", "which")


@functools.lru_cache(maxsize=512)
def is_an_instrument(noun: str) -> bool:
    """Whether a noun names something people work with, by her dictionary: a calculator, a table, a computer."""
    from core.language.what_a_word_names import _nouns, is_a

    nouns = _nouns()
    return nouns is not None and any(is_a(one, "device") for one in nouns.senses(noun))


class InAnotherOrder:
    """Sentences whose words stand in another order than the one she reads them in."""

    if TYPE_CHECKING:
        words: Sequence[Word]
        functions: frozenset[str]

        def __init__(self, words: Sequence[Word], functions: frozenset[str]) -> None: ...
        def word(self, at: int) -> Word: ...
        def said(self, at: int, *forms: str) -> bool: ...
        def noun_phrase(self, at: int, state: State) -> Iterator[Way]: ...
        def _asked(self, at: int, state: State) -> Iterator[tuple[State, int]]: ...
        def _stated(self, at: int, state: State) -> Iterator[tuple[State, int]]: ...

    def turned(self, state: State) -> Iterator[State]:
        """Each way of reading the sentence once its words are put back in order."""
        orders: list[tuple[Word, ...]] = [tuple(self.words)]
        for words in orders:  # one that was turned may be turned again: "Without a calculator, simplify and write as a fraction: ..."
            here = type(self)(words, self.functions)
            for other in itertools.chain(here._without_the_means(), here._what_comes_after_a_colon(), here._the_question_first(), here._there_are(), here._equal_to_what(), here._what_it_is(), here._the_units_last(), here._as_a_decimal(), here._said_beside_it(), here._where_it_is_least()):
                if other not in orders and len(orders) < 12:
                    orders.append(other)
        for at, words in enumerate(orders):
            here = type(self)(words, self.functions)
            if at:
                yield from (came for came, end in itertools.chain(here._asked(0, state), here._stated(0, state)) if end == len(words))
            yield from here._asked_from_inside(state)

    def _without_the_means(self) -> Iterator[tuple[Word, ...]]:
        """"Without using a calculator, find ...": what it is worked out with is no part of what is asked."""
        for at, word in enumerate(self.words):
            if word.low != "without" or self.word(at + 1).tag != "VBG":
                continue
            end = at + 2 + int(self.word(at + 2).tag == "DT")
            if self.word(end).tag in ("NN", "NNS") and is_an_instrument(self.word(end).lemma):
                end += 1
                yield (*self.words[:at], *self.words[end + int(self.said(end, ",") and not at):])

    def _what_comes_after_a_colon(self) -> Iterator[tuple[Word, ...]]:
        """What a request is about, where it is written last: "Simplify completely: X", "Evaluate the infinite series: X"."""
        last = len(self.words) - 1
        if last < 2 or self.words[last].tag != "MATH" or not self.said(last - 1, ":"):
            return
        thing, before = self.words[last], self.words[1:last - 1]
        for at, word in enumerate(self.words[:last - 1]):
            if word.low == "following" and at and self.word(at - 1).tag == "DT":
                yield (*self.words[:at - 1], thing, *self.words[at + 1 + int(self.word(at + 1).tag in ("NN", "NNS")):last - 1])
        if before and before[0].tag == "DT" and before[-1].tag in ("NN", "NNS") and names_what_is_written(before[-1].lemma) and all(
                one.tag in ("DT", "JJ", "VBG", "NN") for one in before[:-1]):
            yield self.words[0], thing
        yield self.words[0], thing, *before

    def _said_beside_it(self) -> Iterator[tuple[Word, ...]]:
        """What is said beside the rest and changes nothing of it: "..., simplifying any fractions", "the sum of three numbers a, b and c"."""
        # "The coordinates of the center of circle M" are the center of the circle.
        bare: list[Word] = []
        for at, word in enumerate(self.words):
            if word.tag == "MATH" and at and self.word(at - 1).low == "circle" and re.fullmatch(r"\s*[A-Z]\s*", word.tex):
                bare[-1:] = [*([] if at > 1 and self.word(at - 2).tag == "DT" else [Word("the", "the", "DT")]), self.word(at - 1)]
            elif not (self.said(at, "the", "coordinates", "of") or any(at >= back and self.said(at - back, "the", "coordinates", "of") for back in (1, 2))):
                bare.append(word)
        if tuple(bare) != tuple(self.words):
            yield tuple(bare)
        for at, word in enumerate(self.words):
            if word.low == "," and self.word(at + 1).tag == "VBG" and verb_is(self.word(at + 1).lemma, "simplify") and self.word(at + 2).low in ("any", "all"):
                yield self.words[:at]
            if word.low == "a" and self.word(at + 1).lemma == "ratio" and self.word(at - 1).lemma == "have" and self.said(at + 2, "of"):
                yield (*self.words[:at - 1], Word("are", "be", "VBP"), Word("in", "in", "IN"), *self.words[at:])
            if word.low == "certain" and self.word(at - 1).tag == "DT":
                yield (*self.words[:at], *self.words[at + 1:])
            if word.lemma in ("measure", "length", "size") and self.said(at + 1, "of") and self.word(at - 1).tag == "DT" and self.word(at + 2).tag in ("DT", "PRP$", "CD"):
                # The measure of an angle is the angle, and the length of a side is the side.
                yield (*self.words[:at - 1], *self.words[at + 2:])
            if word.tag == "CD" and at:
                end = at + 1 + int(self.word(at + 1).low == "real")
                letters = [one for one in self.words[end + 1:end + 2 * 8] if one.tag == "MATH"]
                if self.word(end).tag == "NNS" and kind_named(self.word(end).lemma) == "number" and self.word(end + 1).tag == "MATH" and letters:
                    yield (*self.words[:at], *self.words[end + 1:])
            if not at and word.low == "for" and self.word(1).low in ("all", "each", "every", "any"):
                # "For each pair of real numbers a ≠ b, define ...": where it holds, which a value outside would show by having none.
                cut = next((step for step in range(2, len(self.words)) if self.said(step, ",") and verb_is(self.word(step + 1).lemma, "define")), None)
                if cut is not None:
                    yield self.words[cut + 1:]

    def _as_a_decimal(self) -> Iterator[tuple[Word, ...]]:
        """"When N is written as a decimal, how many zeros ...?" asks how many zeros ... of N."""
        if self.word(0).low not in ("when", "if"):
            return
        for at in range(2, len(self.words) - 6):
            if self.said(at, "is") and self.word(at + 1).tag == "VBN" and self.said(at + 2, "as", "a", "decimal") and self.said(at + 5, ","):
                yield (*self.words[at + 6:], Word("of", "of", "IN"), *self.words[1:at])

    def _the_units_last(self) -> Iterator[tuple[Word, ...]]:
        """"What is the volume, in cubic inches, of a cube ...?": the units it is to be told in go to the end."""
        for at in range(2, len(self.words) - 4):
            if self.said(at, ",", "in"):
                end = at + 2 + int(self.word(at + 2).low in ("square", "cubic"))
                if is_a_unit(self.word(end).lemma) and self.said(end + 1, ","):
                    yield (*self.words[:at], *self.words[end + 2:], *self.words[at + 1:end + 1])

    def _equal_to_what(self) -> Iterator[tuple[Word, ...]]:
        """"What is a equal to?" asks what a is."""
        for at, word in enumerate(self.words):
            if word.low == "what" and self.word(at + 1).lemma in ("be", "do") and self.word(len(self.words) - 1).low in ("to", "equal") and at + 4 <= len(self.words):
                ends = len(self.words) - 1 - int(self.said(len(self.words) - 2, "equal", "to"))
                if self.word(ends).low == "equal":
                    yield (*self.words[:at + 1], Word("is", "be", "VBZ"), *self.words[at + 2:ends])

    def _what_it_is(self) -> Iterator[tuple[Word, ...]]:
        """"What percent of 48 is 12?" asks it of 12: "12 is what percent of 48?". The two sides of "is" are one number."""
        if self.word(0).low in _ASKING and self.word(1).tag in ("NN", "NNS", "JJ"):
            for at in range(3, len(self.words) - 1):
                if self.word(at).lemma == "be" and self.word(at).tag in ("VBZ", "VBP"):
                    yield (*self.words[at + 1:], self.words[at], *self.words[:at])

    def _where_it_is_least(self) -> Iterator[tuple[Word, ...]]:
        """"What value of x gives the minimum value of E?", "E takes its least value at what value of x?": for what value of x is E least."""
        begins = next((at for at, word in enumerate(self.words) if word.low in ("what", "which")), None)
        if begins is None:
            return
        letter = next((at for at in range(begins + 1, min(begins + 7, len(self.words))) if self.word(at).tag == "MATH"), None)
        if letter is None or letter + 2 > len(self.words) or not self.said(letter - 1, "of") and self.word(letter - 1).tag not in ("NN", "NNS"):
            return
        rest = [one for one in self.words[letter + 1:] if one.tag not in ("DT", "MD", "PRP$", "IN", "TO")]
        written = [one for one in rest if one.tag == "MATH"]
        if len(written) != 1:
            return
        thing, = written
        rest.remove(thing)
        end = 0
        for one in rest:
            if direction := which_end(one.low) or next((way for verb, way in (("minimize", -1), ("maximize", 1)) if verb_is(one.lemma, verb)), 0):
                if end:
                    return
                end = direction
            elif not (one.lemma in ("be", "value", "expression", "function", "quantity", "do") or one.tag.startswith("VB") and any(
                    verb_is(one.lemma, verb) for verb in ("give", "yield", "produce", "have", "reach", "attain", "take", "achieve", "make", "result"))):
                return
        if end:
            asks = [Word("for", "for", "IN"), *self.words[begins:letter + 1], Word("is", "be", "VBZ"), thing]
            yield (*asks, Word("greatest", "great", "JJS") if end > 0 else Word("least", "little", "JJS"))

    def _the_question_first(self) -> Iterator[tuple[Word, ...]]:
        """"X is equal to 0 for what value of x?" asks what "for what value of x is X equal to 0?" does."""
        for at in range(2, len(self.words) - 1):
            if self.word(at).low in ("for", "at") and self.word(at + 1).low in _ASKING:
                told = self.words[:at - int(self.said(at - 1, ","))]
                yield (*self.words[at:], *told)

    def _there_are(self) -> Iterator[tuple[Word, ...]]:
        """"How many solutions are there to X?", "How many divisors does X have?": how many solutions of X, how many divisors of X."""
        if not self.said(0, "how", "many"):
            return
        for at in range(3, len(self.words) - 1):
            if self.word(at).lemma == "be" and self.said(at + 1, "there"):
                yield (*self.words[:at], *self.words[at + 2:])
                if self.said(at + 2, "for") and self.word(at + 3).tag == "MATH" and self.word(at + 4).low in ("in", "to"):
                    # "How many solutions are there for x in E?"
                    yield (*self.words[:at], Word("to", "to", "IN"), *self.words[at + 5:])
            if self.word(at).lemma == "do" and self.word(at).tag in ("VBZ", "VBP"):
                for end in range(at + 2, len(self.words)):
                    if self.word(end).lemma == "have":
                        yield (*self.words[:at], Word("of", "of", "IN"), *self.words[at + 1:end], *self.words[end + 1:])

    def _asked_from_inside(self, state: State) -> Iterator[State]:
        """"16 is 64% of what number?": the sentence tells of a number, and asks for it where it stands."""
        import sympy as sp

        for at, word in enumerate(self.words):
            if not at or word.low not in _ASKING or at == 1 and self.word(0).tag in ("IN", "TO"):
                continue
            noun = self.word(at + 1)
            found: list[tuple[Any, int, State]] = []
            behind = self.words[at + 2:]
            if noun.low in ("percent", "%", "percentage"):
                found = [(sp.Symbol(f"n__{state.fresh}"), at + 1, replace(state, fresh=state.fresh + 1))]
                behind = (Word("percent", "percent", "NN"), *behind)
            elif noun.low == "fraction" and self.said(at + 2, "of"):
                found = [(sp.Symbol(f"n__{state.fresh}"), at + 1, replace(state, fresh=state.fresh + 1))]
                behind = (Word("times", "time", "NNS"), *behind[1:])
            elif kind_named(noun.lemma) == "power":
                found = [(sp.Symbol(f"n__{state.fresh}"), at + 2, replace(state, fresh=state.fresh + 1))]
            else:
                for one, then, now in self.noun_phrase(at + 1, state):
                    if isinstance(one, Things) and one.listed is None and one.many in (None, 1) and self.word(then - 1).tag in ("NN", "MATH"):
                        found.append((one.letter, then, replace(now, things={**now.things, one.letter: one})))
            for letter, then, now in found:
                stands = Word(str(letter), str(letter), "MATH", stands=letter)
                whole = type(self)((*self.words[:at], stands, *(behind if then == at + 1 else self.words[then:])), self.functions)
                for came, end in whole._stated(0, now):
                    if end == len(whole.words) and is_value(letter):
                        yield replace(came, asked=("value", letter))
