"""What is written exactly in a person's words: numbers with their units, JSON, headers, a month, one of a tool's options.

The reader of requests points at words (core/cognition/reading_a_request.py). What those words come to as a value is worked out
here, from the words alone, and nothing here knows which input a value is for.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable, Sequence
from email.parser import HeaderParser
from fractions import Fraction

from core.cognition.what_each_input_is import Held, _written_in, held_in
from core.engineering.units import UnitMagnitude
from core.language.english_grammar import parse
from core.runtime.named_referents import named_referents
from core.voice.duplex.spoken_form import two_digit_cardinal

__all__ = ["NEEDS_A_PLACE", "an_amount", "apart", "exact_in", "named_values", "of_the_options", "says_more_than_one_thing"]

#: What has to have a place of its own in whatever is asked for. A number may be part of the words instead: "the 1969 landing".
NEEDS_A_PLACE = frozenset({"web address", "email address", "file path", "quoted words", "data"})

#: A number written against its unit: "30s".
_WITH_ITS_UNIT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)([^\W\d_]+)(?!\w)")


def apart(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[1] <= second[0] or second[1] <= first[0]


def exact_in(said: str, held: Sequence[Held]) -> tuple[Held, ...]:
    """What is exact in the request, each once and in the order written, a number with its unit where it has one."""
    measured = [one for one in held if one.at is not None and (one.measure is not None or one.role_label)]
    exact = list(_data_in(said))
    data = [one.at for one in exact]
    for sort, value, start, end in _written_in(said):
        if not all(apart((start, end), at) for at in data):
            continue
        one = next((many for many in measured if many.sort == sort and many.at[0] == start
                    and (many.measure is not None or many.at[1] == end)), None) if sort == "number" else None
        exact.append(one or Held(value, sort, sort, "what was said", (start, end)))
    for run in _WITH_ITS_UNIT.finditer(said):
        if all(apart(run.span(), one.at) for one in exact) and (measure := _in_its_unit(run[1], run[2])) is not None:
            exact.append(Held(run[1], "number", "number", "what was said", run.span(), measure=measure))
    return tuple(sorted(exact, key=lambda one: one.at))


def says_more_than_one_thing(said: str) -> bool:
    """Whether it has more than one clause that stands by itself, whatever it quotes. Not on the event loop."""
    quoted = [one.at for one in exact_in(said, held_in(said)) if one.sort in NEEDS_A_PLACE]
    verbs = [word for word in parse(said) or () if word.pos_ in ("VERB", "AUX") and all(
        apart((word.idx, word.idx + len(word)), at) for at in quoted)]
    return sum(word.dep_ == "ROOT" or (word.dep_ == "conj" and word.head.dep_ in ("ROOT", "conj")) for word in verbs) > 1


def _data_in(said: str) -> Iterable[Held]:
    """Each run of JSON that is an object or a list."""
    at, decoder = 0, json.JSONDecoder()
    while (opens := re.compile(r"[\[{]").search(said, at)) is not None:
        try:
            value, at = decoder.raw_decode(said, opens.start())
        # not a failure: a bracket that opens no JSON is punctuation.
        except ValueError:
            at = opens.end()
            continue
        yield Held(value, "data", "data", "what was said", (opens.start(), at))


def _in_its_unit(number: str, unit: str) -> UnitMagnitude | None:
    try:
        return UnitMagnitude(Fraction(number), unit)
    # not a failure: letters that are no unit make no quantity.
    except (KeyError, ValueError, OverflowError):
        return None


def an_amount(words: str, at: tuple[int, int], held: Sequence[Held]) -> Held | None:
    """The amount in words that were pointed at; None where nobody can count it."""
    inside = [one for one in held if one.sort == "number" and one.at is not None and not apart(one.at, at)]
    if len(inside) == 1:
        return inside[0]
    number = None if inside else two_digit_cardinal(words) or _the_month(words)
    return None if number is None else Held(str(number), "number", "number", "what was said", at)


def _the_month(words: str) -> int | None:
    """Which month of the year ``words`` names."""
    for written in ("%B", "%b"):
        try:
            return time.strptime(words.strip(" .,;:!?"), written).tm_mon
        # not a failure: words that name no month are no number of one.
        except ValueError:
            continue
    return None


def named_values(words: str) -> dict[str, str] | None:
    """Names with a value each, as a header is written: "Accept: text/plain"."""
    return dict(HeaderParser().parsestr(words).items()) or None


def of_the_options(words: str, options: Iterable[str]) -> str | None:
    """Use one whole named option, or leave competing options unresolved."""
    labels = {option: (option.replace("_", " ").replace("-", " "),) for option in options}
    found = named_referents(words.replace("-", " ").replace("_", " "), labels)
    if len(found) > 1:
        return None
    return found[0] if found else words
