"""Rates and prices as a story tells them: "15 pages every day", "$18 an hour", "a book for $14 and a sandwich for $8", "9 plants in each row".

These read a run of words and say what goes with what. The story they are told in is kept by ``amounts_in_a_story``."""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

__all__ = ["bought_for", "in_each_of_them", "is_a_stretch", "rate_told", "stretches", "time_it_takes"]

Figure = Callable[[Any], Fraction | None]
_FOR_EACH = frozenset({"a", "an", "per", "every", "each"})


@functools.lru_cache(maxsize=256)
def is_a_stretch(word: str) -> bool:
    """Whether the noun is a length of time: an hour, a day, a week."""
    from core.language.what_a_word_names import first_sense_is_a

    return bool(first_sense_is_a(word, "time_unit", "time_period"))


def _noun(words: Sequence[Any]) -> str:
    return " ".join(one.lemma_.lower() for one in words if one.pos_ in ("NOUN", "PROPN", "ADJ"))


def rate_told(words: Sequence[Any], figure: Figure) -> tuple[Fraction, str, str] | None:
    """How much of what goes with one of what: "15 pages every day" is 15 pages with a day, "$18 an hour" is 18 of money with an hour."""
    if len(words) < 3 or words[-2].lower_ not in _FOR_EACH or not is_a_stretch(words[-1].lemma_.lower()):
        return None
    run = [one for one in words[:-2] if one.text != "$"]
    many = figure(run[0]) if run else None
    if many is None or any(one.pos_ not in ("NOUN", "PROPN", "ADJ") for one in run[1:]):
        return None
    money = len(run) < len(words) - 2 or len(run) == 2 and run[1].lower_ in ("dollars", "dollar")
    what = "money" if money else _noun(run[1:])
    return (many, what, words[-1].lemma_.lower()) if what else None


def stretches(words: Sequence[Any], figure: Figure, unit: str) -> Fraction | None:
    """How long in all, in ``unit``: "7 hours on Saturday and 5 hours on Sunday". None where anything else is told there."""
    whole, at = Fraction(0), 0
    while at < len(words):
        one = words[at]
        if (many := figure(one)) is not None and at + 1 < len(words) and words[at + 1].lemma_.lower() == unit:
            whole += many
            at += 2
        elif one.lower_ in ("and", "for", "on", "in") or one.pos_ in ("DET", "PUNCT") or one.pos_ in ("NOUN", "PROPN") and is_a_stretch(one.lemma_.lower()) or one.ent_type_ == "DATE":
            at += 1
        else:
            return None
    return whole or None


def bought_for(words: Sequence[Any], figure: Figure) -> list[tuple[Fraction, str, Fraction]] | None:
    """Each thing somebody got, and what was given for all of it: "a book for $14 and a sandwich for $8"."""
    found, at = [], 0
    while at < len(words):
        if words[at].lower_ in ("and", ",", "then", "also"):
            at += 1
            continue
        ends = next((place for place in range(at, len(words)) if words[place].lower_ == "for"), None)
        if ends is None or ends + 2 >= len(words) or words[ends + 1].text != "$" or (price := figure(words[ends + 2])) is None:
            return None
        thing = words[at:ends]
        many = figure(thing[0]) if thing else None
        many = Fraction(1) if many is None and thing and thing[0].lower_ in ("a", "an", "some", "the", "one", "his", "her", "their", "my") else many
        if many is None or not _noun(thing) or any(one.pos_ not in ("NOUN", "PROPN", "ADJ", "NUM", "DET", "ADP", "PRON") for one in thing):
            return None
        found.append((many, _noun([one for one in thing if figure(one) is None]), price))
        at = ends + 3
    return found or None


def in_each_of_them(words: Sequence[Any], figure: Figure) -> tuple[Sequence[Any], tuple[str, str, Fraction]] | None:
    """"4 rows of tomatoes with 9 plants in each row": the words before that, and how many of what each of what has."""
    at = next((at for at, one in enumerate(words) if one.lower_ in ("each", "every") and at + 1 < len(words) and words[at - 1].lower_ in ("in", "on")), None)
    begins = max((place for place in range(at or 0) if words[place].lower_ == "with"), default=None)
    if at is None or begins is None or at + 2 != len(words) or (many := figure(words[begins + 1])) is None:
        return None
    held, holds = _noun(words[begins + 2:at - 1]), words[at + 1].lemma_.lower()
    return (words[:begins], (holds, held, many)) if held and begins else None


def time_it_takes(words: Sequence[Any], figure: Figure, rates: dict[tuple[str, str], Any]) -> tuple[Fraction, str, str] | None:
    """"How long will it take her to finish a book of 240 pages?": how many of what, and in what stretch of time so many are done."""
    lows, lemmas = [one.lower_ for one in words], [one.lemma_.lower() for one in words]
    if lows[:1] != ["how"] or "take" not in lemmas or any(one.dep_ == "neg" for one in words):
        return None
    asked_in = lemmas[2] if lows[1] == "many" and len(lemmas) > 2 else "" if lows[1] == "long" else None
    figures = [(at, many) for at, one in enumerate(words) if (many := figure(one)) is not None]
    if asked_in is None or len(figures) != 1:
        return None
    at, many = figures[0]
    fits = [(unit, what) for unit, what in rates if at + 1 < len(words) and _noun(words[at + 1:at + 1 + len(what.split())]) == what and (not asked_in or asked_in == unit)]
    return (many, *fits[0]) if len(fits) == 1 else None
