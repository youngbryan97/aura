"""An amount as it is said: "3 more than Ann", "twice as many", "half of them"; and what a verb does to one."""
from __future__ import annotations

import functools
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from core.cognition.sentences_about_amounts import (
    _TIMES,
    _factor,
    _figure,
    _name,
    _NotReadError,
    _Said,
    _Story,
)

_MANY = frozenset({"many", "much"})
_WAYS_IN, _WAYS_OUT = frozenset({"on", "in", "into", "onto", "aboard"}), frozenset({"off", "out", "away"})


@functools.lru_cache(maxsize=1024)
def _deed(verb: str) -> int:
    """1 where a verb brings somebody something, -1 where it takes it from them, 0 where it does neither, or may do either."""
    from core.language.what_a_word_names import an_act_of

    if _is_having(verb):
        return 0
    takes = functools.partial(an_act_of, verb, most=1, sell=0, lose=0, eat=0, give=0, spend=0, discard=0, remove=0, use=0, donate=0, destroy=0, lend=0)
    brings = functools.partial(an_act_of, verb, most=1, get=0, make=0, create=0, buy=0, find=0, receive=0, collect=0, gather=0, gain=0)
    # What it usually means comes first. Beyond that, washing is a removing too, of dirt and not of cups.
    return bool(brings(usually=True)) - bool(takes(usually=True)) or int(bool(brings()) and not takes())


@functools.lru_cache(maxsize=256)
def _gets_or_removes(verb: str) -> bool:
    """Whether a verb may mean getting something and may mean removing it, as taking does."""
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=1, get=0) and an_act_of(verb, most=1, remove=0))


@functools.lru_cache(maxsize=256)
def _puts(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=1, put=0) or an_act_of(verb, most=0, usually=True, add=0))


def _comes_or_goes(verb: Any) -> int:
    """1 where those who do it are more afterwards ("got on", "arrived"), -1 where they are fewer ("got off", "left"), 0 elsewhere."""
    from core.language.what_a_word_names import an_act_of

    way = next((child.lower_ for child in verb.children if child.dep_ in ("prt", "prep") and child.lower_ in _WAYS_IN | _WAYS_OUT), "")
    names = [f"{verb.lemma_.lower()} {way}"] if way else []
    for name in [*names, verb.lemma_.lower()]:
        out = an_act_of(name, most=2, usually=True, leave=0, depart=0, exit=0)
        into = an_act_of(name, most=2, usually=True, arrive=0, enter=0, join=0, board=0)
        if out or into:
            return bool(into) - bool(out)
    # Where the usual meaning says neither, one of the others does, and the little word agrees: "got on".
    into, out = an_act_of(names[0], most=2, arrive=0, enter=0, join=0, board=0) if names else None, an_act_of(names[0], most=2, leave=0, depart=0, exit=0) if names else None
    return 1 if into and way in _WAYS_IN else -1 if out and way in _WAYS_OUT else 0


def _flat(words: Sequence[Any]) -> list[Any]:
    return [one for one in words if not one.is_punct and not one.is_space]


def _another(words: Sequence[Any], what: str, story: _Story, whose: str) -> sp.Expr:
    """The amount something is held against: "Theo", "Theo has", "pears", "twice Kim's age", "the number of boys"."""
    words = [one for one in words if one.lower_ != "there" and one.pos_ not in ("AUX", "PART", "DET", "PUNCT") or one.lower_ in _TIMES or one.lower_ in ("half", "that")]
    if not words:
        raise _NotReadError("nothing to hold it against")
    if words[0].lower_ == "that" and all(one.lower_ in _MANY for one in words[1:]):  # "twice that much"
        if story.last is None:
            raise _NotReadError("twice what")
        return story.last.comes_to
    if (found := _factor(words)) is not None:
        rest = words[found[1]:]
        if rest and rest[0].lower_ == "as":
            return _amount(words, what, story, whose).comes_to
        while rest and (rest[0].lower_ in ("as", "of", "the") or rest[0].lower_ in _MANY):
            rest = rest[1:]
        return sp.Rational(found[0]) * _another(rest, what, story, whose)
    words = [one for one in words if one.pos_ != "VERB" or one.dep_ == "amod"]
    if [one.lower_ for one in words] == ["them"]:  # "a third of them"
        of = _what_is_told(story)
        return story.has(story.holder(whose, of), of)
    if len(words) > 1 and words[0].tag_ == "PRP$" and whose and (name := _name(words[1:])) in story.counted:  # "half of her stickers"
        return story.has(whose, name)
    if len(words) > 1 and words[0].tag_ == "PRP$":
        words = words[1:]  # "his sister" goes by "sister"
    what = _verbed(story.verb, what, story)
    if len(words) == 1 and words[0].lower_ in ("he", "she"):  # "than she is"
        others = {one for one in story.subjects if one != whose}  # nobody is held against themselves
        if len(others) != 1:
            raise _NotReadError(f"which of {story.named}")
        return story.of(others.pop(), what)
    if len(words) > 2 and words[0].lemma_ in ("number", "amount") and words[1].lower_ == "of":
        return story.of("", _name(words[2:]))
    if any(one.pos_ not in ("NOUN", "PROPN", "ADJ", "NUM") for one in words) or not words:
        raise _NotReadError([one.text for one in words])
    holders = [one for one in words if one.dep_ == "poss"]
    if holders and words[-1] not in holders:
        return story.of(_name([one for one in words if one.i <= holders[-1].i]), words[-1].lemma_.lower())
    name = _name(words)
    if words[-1].tag_ == "NNS" and what.split("|")[0] in story.counted and name not in story.named:  # "twice as many apples as pears"
        story.counted.add(name)
        return story.of(whose, name)
    if name not in story.named:
        story.named.append(name)
    return story.of(name, what)


def _amount(words: Sequence[Any], what: str, story: _Story, whose: str) -> _Said:
    """What a run of words after a verb says an amount is."""
    words = _flat(words)
    while words and words[0].lower_ in ("exactly", "only", "just", "also", "now", "the", "about"):
        if words[0].lower_ == "about":
            raise _NotReadError("about")
        words = words[1:]
    if not words:
        raise _NotReadError("no amount")
    lows = [one.lower_ for one in words]
    times, after = _factor(words) or (Fraction(1), 0)
    if lows[after:after + 1] == ["as"]:
        # "three times as many shells as Theo", "a third as old as Mia"
        second = next((at for at in range(after + 2, len(lows)) if lows[at] == "as"), None)
        if second is None:
            raise _NotReadError(lows)
        between = words[after + 1:second]
        of = _name(between[1:]) if between[0].lower_ in _MANY else between[0].lemma_.lower() if len(between) == 1 else ""
        if between[0].lower_ in _MANY and between[0].lower_ == "many" and of:
            story.counted.add(of)
        what = of or what
        return _Said(sp.Rational(times) * _another(words[second + 1:], what, story, whose), what)
    if "than" in lows:
        # "8 fewer pages than Ana", "4 years older than twice Kim's age", "$5 more than the mug"
        than = lows.index("than")
        before = words[:than]
        more = next((at for at, one in enumerate(before) if one.lower_ in ("more", "fewer", "less") or one.tag_ in ("JJR", "RBR")), None)
        far = [number for one in before if (number := _figure(one)) is not None]
        if more is None or len(far) != 1:
            raise _NotReadError(lows)
        by, units = before[more], [one for one in before[:more] if _figure(one) is None and one.text != "$"]
        named = _name(before[more + 1:])
        less = by.lower_ in ("fewer", "less") or by.lower_ != "more" and _is_the_lower(by.lemma_.lower())
        if by.lower_ in ("more", "fewer") and named:
            story.counted.add(named)
        after_it = [one for one in words[than + 1:] if one.lower_ in _MANY]
        if not named and after_it and len(words) > words.index(after_it[0]) + 1 and (following := words[words.index(after_it[0]) + 1]).lower_ != "as":
            named = _name([following])  # "5 more than twice as many cards as Lee"
        of = named or (what if by.lower_ in ("more", "fewer", "less") else by.lemma_.lower())
        other = _another(words[than + 1:], of, story, whose)
        if len(units) > 1 and any(_is_a_unit(one.lemma_.lower()) for one in units):
            raise _NotReadError("unclear unit of comparison")
        if len(units) == 1 and "$" not in lows:
            gap = story.measured(whose, _verbed(story.verb, of, story), far[0], units[0])
            unit = ""
        else:
            gap = sp.Rational(far[0])
            unit = "$" if "$" in lows else " ".join(one.text for one in units)
        return _Said(other - gap if less else other + gap, of, unit)
    if after:
        rest = [one for one in words[after:] if one.lower_ not in ("of", "the")]
        if rest and rest[0].lower_ == "that" and story.last is not None:
            return _Said(sp.Rational(times) * _another(rest, what, story, whose), story.last.what, story.last.unit)
        mine = _what_is_told(story) if rest and rest[0].tag_ in ("PRP", "PRP$") else what
        return _Said(sp.Rational(times) * _another(rest, what, story, whose), mine)
    money = "$" in lows
    words = [one for one in words if one.text != "$"]
    named = story.read_formal_amount(words[0]) if words else None
    number = _figure(words[0]) if words and named is None else named
    if number is None:
        raise _NotReadError(lows)
    quantity = named if named is not None else sp.Rational(number)
    rest = [one for one in words[1:] if one.lower_ not in ("more", "another", "additional", "other", *_WAYS_OUT)]
    if [one.lower_ for one in rest] == ["of", "them"]:
        return _Said(quantity, _what_is_told(story))
    if rest and rest[0].lower_ in ("dollar", "dollars", "cent", "cents"):
        money, rest = rest[0].lemma_.lower() == "dollar", rest[1:]
    if rest and rest[-1].tag_ in ("JJ", "RB") and len(rest) == 2 and rest[0].pos_ == "NOUN":  # "12 years old", "5 feet long"
        if named is not None:
            raise _NotReadError("units of a named measure")
        of = rest[1].lemma_.lower()
        return _Said(story.measured(whose, _verbed(story.verb, of, story), number, rest[0]), of)
    if len(rest) == 3 and rest[1].lower_ == "of" and rest[0].tag_ == "NNS" and rest[2].pos_ == "NOUN":
        rest = rest[:1]  # "4 rows of tomatoes" are four rows
    if any(one.pos_ not in ("NOUN", "PROPN", "ADJ") for one in rest):
        raise _NotReadError(lows)
    if len(rest) == 1 and _is_a_unit(rest[0].lemma_.lower()):
        if named is not None:
            raise _NotReadError("units of a named measure")
        return _Said(story.measured(whose, _verbed(story.verb, what, story), number, rest[0]), what)
    if rest:
        story.counted.add(_name(rest))
    return _Said(quantity, _name(rest) or ("money" if money and not what else ""), "$" if money else "")


@functools.lru_cache(maxsize=256)
def _is_a_unit(word: str) -> bool:
    """Whether the word, as most often meant, is what things are measured in: a pound, a foot, a year."""
    from core.language.what_a_word_names import first_sense_is_a

    return word in ("foot", "yard", "pound", "stone") or bool(first_sense_is_a(word, "unit_of_measurement", "time_period"))


@functools.lru_cache(maxsize=256)
def _is_the_lower(word: str) -> bool:
    """Whether more of what the word says is less of what it measures: younger, shorter, lighter."""
    from core.language.what_a_word_names import opposites

    usual = {"old", "long", "tall", "heavy", "large", "big", "expensive", "wide", "deep", "fast", "high", "warm", "hot"}
    if word in usual:
        return False
    if usual & set(opposites(word) or ()):
        return True
    raise _NotReadError(word)


def _by_the_verb(verb: str) -> str:
    return {"cost": "cost", "weigh": "weight", "measure": "length"}.get(verb, "")


def _verbed(verb: str, what: str, story: _Story) -> str:
    """What an amount is of: what was counted, or what the verb measures; "it" where only a number was said of what was counted last."""
    if what and what in story.counted or verb not in ("be", "have") and not what and not _by_the_verb(verb) and (what := _what_is_told(story)) in story.counted:
        return what if _is_having(verb) else f"{what}|{verb}"
    return _by_the_verb(verb) or what or _what_is_told(story) if verb != "be" else what


@functools.lru_cache(maxsize=256)
def _is_having(verb: str) -> bool:
    return verb in ("be", "have", "hold", "own", "contain", "keep", "add", "total", "possess")


def _what_is_told(story: _Story) -> str:
    kinds = list(dict.fromkeys(what.split("|")[0] for _, what in story.amounts))
    return kinds[-1] if kinds else ""
