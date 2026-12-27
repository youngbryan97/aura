"""A table that somebody says was written down wrongly, in whatever words: "I swapped the last two rows", "every price is 3 too high", "the
boxes were moved down by one". The mistake is undone, and what is asked is asked of the table as it was meant
(core/cognition/what_a_table_says.py).

A sentence of a mistake names lines of the table and an act. Lines are found by the names the table gives them or by their number, and the
act by what WordNet says its verb is. A sentence that leaves a word over which could change what was done leaves the whole of it open.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.language.a_table_in_text import Table, number_in, tables_in
from core.language.days_in_text import ordinal
from core.reasoning.a_table_put_right import rolled_back, turned

__all__ = ["PutRight", "asked_of_a_table_told_wrongly"]

Cells = list[list[str]]
_BACKWARDS = frozenset({"backwards", "backward", "reverse", "reversed"})


class _NotReadError(Exception):
    """A sentence of a mistake that was not read to its last word."""


@dataclass(frozen=True, slots=True)
class PutRight:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(frozen=True, slots=True)
class _Line:
    """A row or a column of the table, by its place among the others, and the words that name it."""

    by_row: bool
    at: int
    words: frozenset[int]


@functools.lru_cache(maxsize=512)
def _means(verb: str, *kinds: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb in kinds or an_act_of(verb, most=1, **dict.fromkeys(kinds, 0))


@functools.lru_cache(maxsize=512)
def _is_a(noun: str, *kinds: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    return noun in kinds or any(names_a_kind_of(noun, kind) for kind in kinds)


def _number(word: Any) -> int | None:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    return int(word.text) if word.text.isdigit() else two_digit_cardinal(word.lower_) if word.pos_ == "NUM" else None


def _lines_named(words: Sequence[Any], table: Table) -> list[_Line]:
    """The rows and columns a sentence names: by the head of a column, by the first cell of a row, or by their number."""
    names = [(tuple(re.findall(r"\w+", one.name.lower())), False, at) for at, one in enumerate(table.columns)]
    names += [(tuple(re.findall(r"\w+", row[0].lower())), True, at) for at, row in enumerate(table.rows)]
    found: list[_Line] = []
    taken: set[int] = set()
    lows = [one.lower_ for one in words]
    for parts, by_row, at in sorted(names, key=lambda one: -len(one[0])):
        for start in range(len(words) - len(parts) + 1):
            here = range(start, start + len(parts))
            if parts and not taken & set(here) and all(said in (part, part.rstrip("s"), f"{part}s") for said, part in zip(lows[start:], parts, strict=False)):
                taken |= set(here)
                found.append(_Line(by_row, at, frozenset(here)))
    for at, one in enumerate(words):
        if one.lemma_.lower() not in ("row", "column", "line"):
            continue
        by_row, many = one.lemma_.lower() != "column", len(table.rows) if one.lemma_.lower() != "column" else len(table.columns)
        before = [each for each in range(max(0, at - 5), at) if each not in taken]
        if at + 1 < len(words) and at + 1 not in taken and (number := _number(words[at + 1])) is not None and one.tag_ == "NN":
            found.append(_Line(by_row, number - 1, frozenset({at, at + 1})))
            continue
        if one.tag_ == "NNS" and at + 1 < len(words) and _number(words[at + 1]) is not None:  # "rows two and three"
            after = at + 1
            while after < len(words) and (_number(words[after]) is not None or lows[after] in ("and", ",")):
                if (number := _number(words[after])) is not None:
                    found.append(_Line(by_row, number - 1, frozenset({at, after})))
                after += 1
            continue
        told = [(each, many if lows[each] == "last" else ordinal(lows[each])) for each in before]
        numbers = [_number(words[each]) for each in before]
        if any(place for _, place in told):
            size = next((number for number in numbers if number), None)
            each, place = next((each, place) for each, place in told if place)
            if size and one.tag_ == "NNS":  # "the first two rows", "the last two rows"
                starts = many - size if lows[each] == "last" else 0
                found += [_Line(by_row, starts + step, frozenset({at, *before})) for step in range(size)]
            else:
                found += [_Line(by_row, place - 1, frozenset({at, each})) for each, place in told if place]
    return sorted(found, key=lambda one: min(one.words))


def _undo(words: Sequence[Any], table: Table, cells: Cells) -> Cells:
    """The cells as they were meant before what this sentence tells of."""
    lines = [one for one in _lines_named(words, table) if 0 <= one.at < (len(cells) if one.by_row else len(cells[0]))]
    said = {at for one in lines for at in one.words}
    acts = [one.lemma_.lower() for one in words if one.pos_ == "VERB" and one.i - words[0].i not in said]
    lows = [one.lower_ for one in words]
    numbers = [number for at, one in enumerate(words) if at not in said and (number := _number(one)) is not None]
    by_row = lines[0].by_row if lines else True
    if any(_means(act, "swap", "exchange", "interchange") for act in acts):
        if len(lines) != 2 or lines[0].by_row != lines[1].by_row or numbers:
            raise _NotReadError(lows)
        _over(words, said, ("swap", "exchange", "interchange", "write", "put"))
        side = cells if by_row else turned(cells)
        one, other = lines[0].at, lines[1].at
        side[one], side[other] = side[other], side[one]
        if not any(_is_a(each.lemma_.lower(), "row", "column", "line", "place", "position", "order") for each in words if each.pos_ == "NOUN"):
            # "Ana and Ben were swapped" speaks of what stands beside them: each has what stands with the other's name.
            side[one][0], side[other][0] = side[other][0], side[one][0]
        return side if by_row else turned(side)
    if _BACKWARDS & set(lows) or any(_means(act, "reverse") for act in acts):
        if numbers or lines and {one.at for one in lines} != {len(cells) - 1}:
            raise _NotReadError(lows)
        _over(words, said, ("reverse", "write", "put", "come"))
        return cells[::-1]
    way = next((one for one in ("up", "down", "left", "right") if one in lows), None)
    if way and any(_means(act, "move", "shift", "slide", "rotate") for act in acts):
        if len(lines) != 1 or len(numbers) > 1 or by_row != (way in ("left", "right")):
            raise _NotReadError(lows)
        _over(words, said, ("move", "shift", "slide", "rotate", "come", "go", "wrap"))
        side = cells if by_row else turned(cells)
        far = (numbers or [1])[0] * (1 if way in ("down", "right") else -1)
        side[lines[0].at] = rolled_back([side[lines[0].at]], [far])[0]
        return side if by_row else turned(side)
    if len(lines) == 1 and not by_row and (amount := _too_much(words, lows, said)) is not None:
        for row in cells:
            read = number_in(row[lines[0].at])
            if read is None:
                raise _NotReadError(lows)
            meant = amount(read[0])
            row[lines[0].at] = str(meant.numerator) if meant.denominator == 1 else f"{float(meant):.10g}"
        return cells
    raise _NotReadError(lows)


def _too_much(words: Sequence[Any], lows: Sequence[str], said: set[int]) -> Callable[[Fraction], Fraction] | None:
    """How to come back from what every value of a line was made to: "3 too high", "doubled"."""
    from core.language.what_a_word_names import opposites

    if any(one.lemma_.lower() in ("double", "triple", "halve") for one in words) and not any(_number(one) is not None for one in words):
        times = next(Fraction(2) if low.startswith("double") else Fraction(3) if low.startswith("triple") else Fraction(1, 2) for low in lows if low[:5] in ("doubl", "tripl", "halve"))
        _over(words, said, ("double", "triple", "halve"))
        return lambda value: value / times
    if "too" not in lows:
        return None
    at = lows.index("too")
    if at < 1 or at + 1 >= len(lows) or (number := next((number for each in words[max(0, at - 2):at] if (number := _number(each)) is not None), None)) is None:
        return None
    bound = lows[at + 1]
    above = bound in ("high", "large", "big", "much", "many", "great") or bool({"low", "small"} & set(opposites(bound)))
    below = bound in ("low", "small", "little", "few") or bool({"high", "large", "big"} & set(opposites(bound)))
    if above == below:
        return None
    _over(words, said | {at, at + 1}, ("be", "write", "record", "enter", "print", "list"))
    return lambda value: value - number if above else value + number


def _over(words: Sequence[Any], said: set[int], acts: Sequence[str]) -> None:
    """Raise where a word is left that could change what the sentence tells."""
    for at, one in enumerate(words):
        if at in said or one.is_punct or one.pos_ in ("DET", "ADP", "AUX", "PRON", "CCONJ", "PART", "NUM", "SPACE", "SCONJ") and one.dep_ != "neg":
            continue
        if one.pos_ in ("VERB", "ADJ", "NOUN", "ADV") and (_means(one.lemma_.lower(), *acts) or one.lower_ in _BACKWARDS | {"up", "down", "left", "right", "accidentally", "wrongly", "too", "first", "last"}):
            continue
        if one.pos_ in ("NOUN", "PROPN") and _is_a(one.lemma_.lower(), "mistake", "accident", "table", "value", "cell", "number", "column", "row", "line", "step", "place", "position", "entry", "top", "bottom", "end", "beginning", "order"):
            continue
        if one.pos_ == "ADJ" and one.lower_ in ("whole", "entire", "wrong", "other", "all", "every"):
            continue
        raise _NotReadError(one.text)


def _tells_a_mistake(words: Sequence[Any]) -> bool:
    lows = {one.lower_ for one in words}
    return "too" in lows or bool(_BACKWARDS & lows) or any(
        one.pos_ == "VERB" and _means(one.lemma_.lower(), "swap", "exchange", "interchange", "reverse", "move", "shift", "slide", "rotate", "double", "triple", "halve") for one in words)


def asked_of_a_table_told_wrongly(text: str) -> PutRight | None:
    """What ``text`` asks of a table that it says was written down wrongly, once the mistakes are undone, the last one first."""
    from core.cognition.what_a_table_says import asked_of_a_table
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if "?" not in text or len(tables := tables_in(text)) != 1:
        return None
    table, = tables
    start, stop = table.span
    if (document := parse(text[:start] + " ." + " " * (stop - start - 2) + text[stop:])) is None:
        return None
    sentences = [span for span in sentences_by_their_marks(document) if any(one.is_alpha for one in span)]
    told = [span for span in sentences if any(one.is_alpha for one in span) and "?" not in span.text and _tells_a_mistake(span)]
    if not told:
        return None
    cells = [list(row) for row in table.rows]
    try:
        for span in reversed(told):
            cells = _undo([one for one in span if not one.is_space], table, cells)
    except (_NotReadError, ValueError, ZeroDivisionError):
        return None
    meant = "\n".join(" | ".join(row) for row in ([one.name + (f" ({one.unit})" if one.unit else "") for one in table.columns], *cells))
    asks = [span for span in sentences if "?" in span.text]
    others = [span.text.strip(" .\n") + "." for span in sentences if span not in told and span not in asks]
    sheet = asked_of_a_table("\n".join([*others, "", meant, "", *(span.text.strip() for span in asks)]))
    if sheet is None or len(sheet.answers) != len(asks):
        return None
    return PutRight(tuple(((span.start_char, span.end_char), said) for span, (_, said) in zip(asks, sheet.answers, strict=True)),
                    "The table was put right first, and this is read from it as it was meant.")
