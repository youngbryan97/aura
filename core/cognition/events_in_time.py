"""What came first of the things a text tells of, however it says their order: "Lunch followed the race", "by the time lunch was served the
race had finished", "Ann arrived earlier than Bo but later than Cy", "the vote was in June and the debate in April".

It is read from how the sentence is built. A word that sets one time against another ("before", "earlier than", "follow") hangs on what
happened and has under it what that is held against, so each gives one pair of an earlier and a later happening. A date gives a place in time
of its own. What is asked is answered where the pairs settle it. The order of the sentences by itself is no order of the events, and a
sentence that speaks of an event and is not read leaves the question open.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.cognition.events_told import (
    _happens,
    _held_against,
    _NotReadError,
    _only_that_it_was,
    _same_act,
    _take,
    _Told,
    _within,
)
from core.cognition.words_of_numbers import ORDINALS

__all__ = ["Ordered", "asked_what_came_first"]


@dataclass(frozen=True, slots=True)
class Ordered:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def _named_in(words: Sequence[Any], told: _Told) -> list[int]:
    """The events whose words are in the question, by what tells them from the others."""
    lows = {one.lemma_.lower() for one in words} | {one.lower_ for one in words}
    shared = frozenset.intersection(*(one.nouns for one in told.events)) if len(told.events) > 1 else frozenset()
    from core.language.what_a_word_names import told_by_the_verb

    named = [at for at, one in enumerate(told.events) if (own := one.nouns - shared) and own & lows and not any(own & lows < (other.nouns - shared) & lows for other in told.events)]
    nouns = {one.lemma_.lower() for one in words if one.pos_ == "NOUN"} - frozenset().union(*(one.nouns for one in told.events))
    return named + [at for at, one in enumerate(told.events) if at not in named and one.verb and any(told_by_the_verb(one.verb, noun) for noun in nouns)]


def _nothing_else(words: Sequence[Any], told: _Told) -> None:
    """Refuse a question with something in it that nothing told so far is."""
    from core.language.what_a_word_names import names_a_kind_of, told_by_the_verb

    nouns = frozenset().union(*(one.nouns for one in told.events))
    acts = {one.verb for one in told.events if one.verb}
    for one in words:
        lemma = one.lemma_.lower()
        if lemma in nouns or one.lower_ in nouns or one.pos_ not in ("NOUN", "PROPN", "VERB", "ADJ") or lemma in ORDINALS or lemma in ("last", "early", "late", "recent", "final", "event", "thing", "one", "place", "most", "order"):
            continue
        if one.pos_ == "NOUN" and any(told_by_the_verb(each, lemma) for each in acts):
            continue
        if one.pos_ == "VERB" and (_only_that_it_was(lemma) or any(_same_act(lemma, each) for each in acts) or one.head.lemma_.lower() in nouns):
            continue
        if one.pos_ == "NOUN" and any(each.lower_ in ("which", "what") for each in one.children):
            # "Which disaster was the earliest?" asks of all of them, unless only some are that.
            if len({any(names_a_kind_of(noun, lemma) for noun in each.nouns) for each in told.events}) == 1:
                continue
        raise _NotReadError(one.text)


def _asked(words: Sequence[Any], told: _Told) -> int | bool:
    """The one event that is asked for, or whether it is so."""
    from core.language.what_a_word_names import degree_of

    if any(one.dep_ == "neg" for one in words):
        raise _NotReadError("not")
    _nothing_else(words, told)
    before, every = told.settled(), list(range(len(told.events)))
    for kind in (one.lemma_.lower() for one in words if one.pos_ == "NOUN" and any(each.lower_ in ("which", "what") for each in one.children)):
        if any(kind in one.nouns for one in told.events):
            # "Which dog barked first?" asks of dogs, and not of the dinner they barked before.
            every = [at for at in every if kind in told.events[at].nouns]
            if len(every) < 2:
                raise _NotReadError(kind)
    first = next(one for one in words if one.is_alpha)
    against = list(_held_against(words))
    if first.tag_ in ("VBD", "VBZ", "VBP") and len(against) == 1 and not any(one.lower_ == "or" for one in words):
        others = [at for at in _named_in([one for one in words if one.i in _within(against[0].whole)], told)]
        mine = [at for at in _named_in([one for one in words if one.i not in _within(against[0].whole)], told) if at not in others]
        if len(others) != 1 or len(mine) != 1:
            raise _NotReadError("which two")
        pair = (mine[0], others[0]) if against[0].earlier else (others[0], mine[0])
        if pair in before or pair[::-1] in before:
            return pair in before
        raise _NotReadError("open")
    named = _named_in(words, told)
    if first.lower_ == "who":
        every = [at for at in every if told.events[at].person]
        if len({frozenset(key for key in told.events[at].nouns if not _happens(key)) for at in every}) < len(every):
            raise _NotReadError("one person twice")
    if any(one.lower_ == "between" for one in words) and len(named) == 2:
        ends = named if tuple(named) in before else named[::-1]
        return _only([at for at in every if (ends[0], at) in before and (at, ends[1]) in before])
    if len(against) == 1 and len(named) == 1:
        # "What came right after the castle?": the nearest of those on that side, and so before all the others there.
        side = [at for at in every if ((at, named[0]) if against[0].earlier else (named[0], at)) in before]
        unsure = [at for at in every if at not in side and at != named[0] and (at, named[0]) not in before and (named[0], at) not in before]
        if unsure:
            raise _NotReadError("open")
        return _only([at for at in side if all(((other, at) if against[0].earlier else (at, other)) in before for other in side if other != at)])
    if against:
        raise _NotReadError("held against what")
    # "Who joined the club first?": the club is what all of them did, and names none.
    among = [at for at in named if at in every] if len(named) > 1 else every
    if len(among) < len(every) and not any(one.lower_ in ("or", "and", ":") for one in words):
        raise _NotReadError("of which")
    many = next((one for one in words if one.pos_ == "NUM"), None)
    if many is not None:
        from core.voice.duplex.spoken_form import two_digit_cardinal

        if (int(many.text) if many.text.isdigit() else two_digit_cardinal(many.lower_)) != len(among):
            raise _NotReadError(many.text)
    return _only([at for at in among if _place(words, degree_of)(sum((other, at) in before for other in among), sum((at, other) in before for other in among), len(among))])


def _place(words: Sequence[Any], degree_of: Any) -> Any:
    """Which place in the order is asked for: a test of how many come before and how many after."""
    lows = [one.lower_ for one in words]
    ends = {word for one in lows for word in (one, *(degree_of(one) or ()))}
    first, last = bool(ends & {"early"}) or "first" in ends, bool(ends & {"last", "late", "final", "recent"})
    at = next((ORDINALS.index(one) + 1 for one in lows if one in ORDINALS), None)
    if last and at is not None and at > 1:
        return lambda before, after, many: after == at - 1 and before == many - at
    if first == last and (at is None or at == 1):
        raise _NotReadError("which place")
    if at is not None and at > 1:
        return lambda before, after, many: before == at - 1 and after == many - at
    return (lambda before, after, many: after == many - 1) if first else (lambda before, after, many: before == many - 1)


def _only(found: Sequence[int]) -> int:
    if len(found) != 1:
        raise _NotReadError("not one")
    return found[0]


def _said(at: int, told: _Told, somebody: bool) -> str:
    """The words for an event that tell it from the others."""
    mine = told.events[at]
    others = [one.nouns for place, one in enumerate(told.events) if place != at]
    own = [text for key, text in mine.said if key and not any(key <= other for other in others)] or [text for _, text in mine.said]
    text = own[0]
    if text == "You":
        return "You did."
    return f"{text}."


@functools.lru_cache(maxsize=8)
def asked_what_came_first(text: str) -> Ordered | None:
    """Which event of ``text`` came first, last, in some place, or next to another; None where that is left open."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if text.count("?") != 1 or len(text) > 3_000 or (document := parse(text)) is None:
        return None
    told, asked = _Told(), None
    try:
        for sentence in sentences_by_their_marks(document):
            words = [one for one in sentence if not one.is_space]
            if not any(one.is_alpha for one in words):
                continue
            if sentence.text.rstrip().endswith("?"):
                asked = sentence
            elif asked is None:
                _take(words, told)
            else:
                return None
        if asked is None or len(told.events) < 2:
            return None
        words = [one for one in asked if not one.is_punct and not one.is_space]
        found = _asked(words, told)
    except _NotReadError:
        return None
    where = (asked.start_char, asked.end_char)
    if isinstance(found, bool):
        return Ordered(((where, "Yes." if found else "No."),), "What the text says of the two puts them in that order." if found else "What the text says of the two puts them the other way round.")
    return Ordered(((where, _said(found, told, any(one.lower_ == "who" for one in words))),), "The text says of each what it came before or after, and this follows from it.")
