"""Numbers that go on by a rule: "the 15th term of the arithmetic sequence 1, 4, 7, ...", "the second and fourth terms", "the common ratio".

A sequence is its first term and what is added, or multiplied by, from each term to the next. Where these are not told they are letters like any
other, and what is told of the terms settles them."""
from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import (
    PLACE,
    Condition,
    State,
    Way,
    Word,
    is_value,
    tex_of,
)
from core.utils.english_cardinals import read_spoken_ordinal

__all__ = ["InARow", "form_a_row"]

_ROWS = frozenset({"sequence", "progression", "series"})
_KINDS = frozenset({"arithmetic", "geometric"})
_DOTS = frozenset({"...", "…", "\\ldots", "\\dots", "\\cdots"})
#: More terms than this are not written out one by one.
_MOST = 2_000


def form_a_row(values: Sequence[Any], kind: str) -> Condition:
    """What holds of numbers that stand in such a sequence one after another."""
    import sympy as sp

    threes = zip(values, values[1:], values[2:], strict=False)
    return Condition(tuple(sp.Eq(b - a, c - b, evaluate=False) if kind == "arithmetic" else sp.Eq(b * b, a * c, evaluate=False) for a, b, c in threes))


class InARow:
    """Reads what is said of the terms of a sequence. It is part of the reader, whose words it reads."""

    if TYPE_CHECKING:
        words: Sequence[Word]

        def word(self, at: int) -> Word: ...
        def said(self, at: int, *forms: str) -> bool: ...
        def math(self, at: int, state: State) -> list[Any]: ...
        def number(self, at: int) -> tuple[Any | None, int]: ...
        def value(self, at: int, state: State) -> Iterator[Way]: ...

    def _ordinal(self, at: int) -> tuple[int, int] | None:
        word = self.word(at)
        if word.tag == "MATH":
            found = re.fullmatch(r"(\d{1,12})\s*\^?\s*\{?\s*\\?(?:text|mathrm|textrm)?\s*\{?\s*(st|nd|rd|th)\s*\}*", word.tex.strip())
            amount = read_spoken_ordinal(found[1] + found[2]) if found else None
            return (amount, at + 1) if amount else None
        for end in range(min(len(self.words), at + 6), at, -1):
            surface = [one.low for one in self.words[at:end]]
            if surface[0] == "-" or surface[-1] == "-" or any(a == b == "-" for a, b in zip(surface, surface[1:])):
                continue
            parts = [part for part in surface if part != "-"]
            if any(len(part) > 32 for part in parts):
                continue
            amount = read_spoken_ordinal("-".join(parts))
            if amount is not None and 1 <= amount <= 10**12:
                return amount, end
        return None

    def in_a_row(self, at: int, state: State) -> Iterator[Way]:
        """"The second and fourth terms", "the first ten terms", "the common difference": of the sequence that is named after it or was before."""
        step = at + 1 if self.word(at).tag == "DT" else at
        if self.word(step).lemma == "sum" and self.said(step + 1, "of", "the", "first") and self.word(step + 4).tag == "MATH" and self.word(step + 5).lemma == "term":
            # "The sum of the first n terms": as many as the letter says.
            found = self.math(step + 4, state)
            if len(found) == 1 and getattr(found[0], "is_Symbol", False):
                for (kind, first, by), then, now in self._of_which(step + 6, state):
                    much = found[0]
                    if kind == "arithmetic":
                        yield first * much + by * much * (much - 1) / 2, then, now
                    elif by != 1:
                        yield first * (1 - by ** much) / (1 - by), then, now
            return
        if self.word(step).low == "common" and self.word(step + 1).low in ("difference", "ratio"):
            kind = "arithmetic" if self.word(step + 1).low == "difference" else "geometric"
            for (of, _, by), then, now in self._of_which(step + 2, state):
                if of == kind:
                    yield by, then, now
            return
        places: list[int] = []
        while (position := self._ordinal(step)) is not None:
            place, step = position
            places.append(place)
            begins = step
            step += 1 if self.said(step, ",") else 0
            step += 1 if self.said(step, "and") else 0
            if step == begins:
                break
            if self.word(step).tag == "DT":
                step += 1
        if places == [1]:
            many, then = self.number(step)
            if many is not None and many.is_Integer and 1 < many <= _MOST:
                places, step = list(range(1, int(many) + 1)), then
        if not places or self.word(step).lemma != "term":
            return
        for row, then, now in self._of_which(step + 1, state):
            if row[0] == "geometric" and max(places) > _MOST:
                continue
            terms = tuple(_term(row, place) for place in places)
            yield (terms[0] if len(terms) == 1 else terms), then, now

    def _of_which(self, at: int, state: State) -> Iterator[tuple[tuple[str, Any, Any], int, State]]:
        if self.word(at).low in ("of", "in"):
            yield from self.the_row(at + 1, state)
        elif state.row is not None:
            yield state.row, at, state

    def the_row(self, at: int, state: State) -> Iterator[tuple[tuple[str, Any, Any], int, State]]:
        """The sequence a phrase names, and the state in which it is the one spoken of."""
        import sympy as sp

        first = self.word(at)
        step = at + 1 if first.tag == "DT" else at
        kinds = []
        while self.word(step).low in _KINDS or self.word(step).tag == "JJ" and self.word(step).low in ("infinite", "finite", "same"):
            kinds += [self.word(step).low] if self.word(step).low in _KINDS else []
            step += 1
        if self.word(step).lemma not in _ROWS or len(kinds) > 1:
            return
        step += 1
        kind = kinds[0] if kinds else ""
        if first.low in ("a", "an") and self.word(step).lemma in ("start", "begin") and self.word(step).tag.startswith("VB"):  # "A geometric sequence starts 16, -24, 36"
            step += 1 + int(self.said(step + 1, "with"))
        shown, then = self._shown(step, state)
        if shown:
            row = _by_its_terms(shown, kind)
            if row is not None:
                yield row, then, replace(state, row=row)
            return
        if state.row is not None and first.low in ("the", "this", "that") and kind in ("", state.row[0]):
            yield state.row, step, state
        elif kind and state.row is None:
            letters = tuple(sp.Symbol(f"{PLACE}{state.fresh + place}") for place in range(2))
            row = (kind, *letters)
            now = replace(state, row=row, fresh=state.fresh + 2)
            yield row, step, now
            if self.said(step, "of", "positive") and self.word(step + 2).lemma in ("number", "integer", "term"):
                yield row, step + 3, now.holding(Condition((letters[0] > 0, letters[1] > 0) if kind == "geometric" else (letters[0] > 0, letters[1] >= 0)))

    def _shown(self, at: int, state: State) -> tuple[list[Any], int]:
        """Terms written out one after another and going on with dots: "1, 4, 7, ..."."""
        step = at + 1 if self.word(at).low in (":", ",") else at
        terms: list[Any] = []
        while step < len(self.words):
            word = self.word(step)
            if word.low in _DOTS or word.tag == "MATH" and word.tex.strip().rstrip(".,") in _DOTS:
                return (terms, step + 1) if len(terms) > 1 else ([], at)
            if word.tag == "MATH" and "," in word.tex:
                bare = re.fullmatch(r"\s*(?:\\left\s*)?\\\{(.*?)(?:\\right\s*)?\\\}\s*[.,]?\s*", word.tex, re.S)  # a row written in braces
                pieces = [one.strip() for one in re.split(r",", bare[1] if bare else word.tex)]
                if pieces[-1].rstrip(".") not in _DOTS or terms or len(pieces) < 3:
                    return [], at
                for piece in pieces[:-1]:
                    read = tex_of(piece, frozenset())
                    if read is None or len(read.statements) != 1 or not is_value(read.statements[0]):
                        return [], at
                    terms.append(read.statements[0])
                return terms, step + 1
            found = self.math(step, state)
            many, then = self.number(step) if word.tag != "MATH" else (found[0] if len(found) == 1 and is_value(found[0]) else None, step + 1)
            if many is None:
                return [], at
            terms.append(many)
            step = then + 1 if self.said(then, ",") else then
        # The dots at the end of a sentence went with its last mark.
        return (terms, step) if len(terms) > 2 else ([], at)

    def of_a_row(self, at: int, state: State) -> Iterator[tuple[State, int]]:
        """"Consider the arithmetic sequence 1, 4, 7, ...", "An arithmetic sequence has first term 3 and common difference 4"."""
        import sympy as sp

        if self.word(at).tag in ("VB", "NN", "NNP") and self.word(at).lemma in ("consider", "take"):
            at += 1
        for _, then, now in self.the_row(at, state):
            yield now, then
            if self.word(then).lemma != "have" and self.word(then).low != "with":
                continue
            step, rules = then + 1, Condition()
            while True:
                came = next(((value, end) for value, end, _ in self.in_a_row(step, now) if is_value(value)), None)
                if came is None:
                    break
                value, end = came
                end += 1 if self.word(end).low in ("of", "equal", "is") else 0
                told = next(((other, stop) for other, stop, _ in self.value(end, now) if is_value(other)), None)
                if told is None:
                    break
                rules, step = rules + Condition((sp.Eq(value, told[0], evaluate=False),)), told[1]
                yield now.holding(rules), step
                more = step + (1 if self.said(step, ",") else 0)
                more += 1 if self.said(more, "and") else 0
                if more == step:
                    break
                step = more


def _term(row: tuple[str, Any, Any], place: int) -> Any:
    kind, first, by = row
    return first + (place - 1) * by if kind == "arithmetic" else first * by ** (place - 1)


def _by_its_terms(shown: Sequence[Any], kind: str) -> tuple[str, Any, Any] | None:
    """The sequence whose first terms these are. Two of them do not tell which kind it is."""
    import sympy as sp

    ways = []
    for each in ("arithmetic", "geometric"):
        if kind and each != kind or each == "geometric" and shown[0] == 0 or not kind and len(shown) < 3:
            continue
        row = (each, shown[0], sp.simplify(shown[1] - shown[0] if each == "arithmetic" else shown[1] / shown[0]))
        if all(sp.simplify(_term(row, place) - one) == 0 for place, one in enumerate(shown, 1)):
            ways.append(row)
    return ways[0] if ways else None
