"""When several people can all meet, over one day or several: whose time is taken when, what each would rather not, and how long it is to last.

``when_it_is_free`` reads one day. Here every stretch of time belongs to a day, and a day named once holds for the times that follow it ("on
Monday from 9 to 10, 1 to 2, Tuesday from 3 to 4"). What somebody is at takes that time. A meeting somebody will not have or would avoid
takes it as well. A sentence that names somebody, a day or a time and is not read leaves the question open, and so does anybody who is to be
there and of whom nothing is said.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.cognition.when_it_is_free import (
    FreeTime,
    Stretch,
    _how_long,
    _is_an_event,
    _joined,
    _NotFollowedError,
    _standing,
)
from core.language.days_in_text import WEEKDAYS
from core.language.times_of_day import DAY, Clock, clock_words, times_in

__all__ = ["asked_when_all_can"]

_DAY = re.compile(rf"\b(?:{'|'.join(WEEKDAYS)})\b", re.IGNORECASE)
_JOINS = re.compile(r"\s*(?:to|until|till|through|and|-|–|—)\s*", re.IGNORECASE)
_LEADS = re.compile(r"\b(after|before|until|till|from|since)\s*$", re.IGNORECASE)
#: What only ties days and times to each other or to the sentence, and is said by where they stand.
_TIES = re.compile(r"(?:[\s,]|\b(?:on|during|from|between|at|either|or|and|in)\b)*", re.IGNORECASE)
_TRAILS = re.compile(r"(?:[\s,]|\b(?:on|during|from|between|either|or|and)\b)+$", re.IGNORECASE)
_LABEL = re.compile(r"^\s*[A-Za-z]+\s*:\s*")
_DOUBTED = frozenset({"if", "unless", "whether", "maybe", "perhaps", "probably", "possibly", "sometimes", "usually", "often", "except", "might"})


@dataclass(slots=True)
class _When:
    """A stretch of one day, or of every day that is in question where no day is named with it."""

    day: str | None
    stretch: Stretch


@dataclass(slots=True)
class _Told:
    """One sentence: its words without its days and times, and those."""

    words: str
    whens: list[_When] = field(default_factory=list)
    ranges: int = 0


@dataclass(slots=True)
class _Asked:
    """What is to be found: for whom, how long, on which days, between which hours, and whether the earliest is wanted."""

    people: frozenset[str] = frozenset()
    minutes: int = 0
    days: tuple[str, ...] = ()
    hours: Stretch | None = None


def _sentences(text: str, times: Sequence[Clock]) -> list[tuple[int, int]]:
    """Where each sentence stands. A stop inside a time ends none."""
    marked = list(text)
    for one in times:
        for at in range(*one.span):
            if marked[at] == ".":
                marked[at] = "_"
    return [one.span() for one in re.finditer(r"[^.?!;\n]+[.?!;]*", "".join(marked)) if re.search(r"\w", one[0])]


def _taken_apart(sentence: str, times: Sequence[Clock]) -> _Told:
    """The days and times of a sentence, each time with the day it belongs to, and the words that are left."""
    marks: list[tuple[int, int, Any]] = [(*one.span(), one[0].lower()) for one in _DAY.finditer(sentence)]
    place = 0
    while place < len(times):
        one = times[place]
        other = times[place + 1] if place + 1 < len(times) else None
        if other is not None and _JOINS.fullmatch(sentence[one.span[1]:other.span[0]]) and one.minute < other.minute:
            marks.append((one.span[0], other.span[1], (one.minute, other.minute)))
            place += 2
            continue
        lead = _LEADS.search(sentence[:one.span[0]])
        if lead is None:
            raise _NotFollowedError("a time nothing leads up to")
        marks.append((lead.start(), one.span[1], (one.minute, DAY) if lead[1].lower() in ("after", "from", "since") else (0, one.minute)))
        place += 1
    told, left, at, day, bare = _Told(""), [], 0, None, False
    for start, stop, what in sorted(marks):
        between = sentence[at:start]
        if not _TIES.fullmatch(between):
            left.append(between)
        if isinstance(what, str):
            if bare:
                told.whens.append(_When(day, (0, DAY)))
            day, bare = what, True
        else:
            told.whens.append(_When(day, what))
            told.ranges += 1
            bare = False
        at = stop
    if bare:
        told.whens.append(_When(day, (0, DAY)))
    left.append(sentence[at:])
    told.words = " ".join(_TRAILS.sub("", " ".join(one.split())) for one in left if re.search(r"\w", one)).strip(" ,;.?!")
    return told


def _is_put_off(read: Any) -> bool | None:
    """Whether what a sentence says of a meeting is that it is not to be: denied, or avoided. None where it says both."""
    from core.language.what_a_word_names import an_act_of

    denied = sum(one.dep_ == "neg" for one in read)
    avoided = sum(one.pos_ == "VERB" and bool(an_act_of(one.lemma_.lower(), most=0, avoid=0)) for one in read)
    return None if denied + avoided > 1 else bool(denied + avoided)


def _speaks_of_meeting(read: Any) -> bool:
    return any(one.pos_ == "VERB" and one.lemma_.lower() == "meet" or one.pos_ == "NOUN" and one.lemma_.lower() == "meeting" for one in read)


def _wants_the_first(read: Any) -> bool:
    return any(one.lemma_.lower() in ("early", "soon") and one.tag_ in ("JJS", "RBS") or one.lower_ in ("earliest", "soonest") for one in read)


def _takes_none(read: Any) -> bool:
    """Whether it is said that somebody has nothing on: "no meetings"."""
    return any(one.lower_ == "no" and one.dep_ == "det" and _is_an_event(one.head.lemma_.lower()) for one in read)


def _is_the_task(read: Any, words: str) -> bool:
    """Whether a sentence asks for the meeting: it is told to do, or asks, and is not what somebody named would like."""
    subjects = [one for one in read if one.dep_ in ("nsubj", "nsubjpass") and one.head.dep_ == "ROOT"]
    if _is_to_be(read) and _how_long(words)[0]:
        return True  # "Ann and Raj have to meet for an hour"
    return "?" in words or not subjects or all(one.lower_ in ("you", "we", "i") for one in subjects)


def _is_to_be(read: Any) -> bool:
    """Whether a meeting is said to be needed or wanted: "they have to meet", "they need a meeting"."""
    return any(one.dep_ == "xcomp" and one.lemma_.lower() in ("meet", "find", "hold", "schedule", "arrange") and one.head.dep_ == "ROOT" for one in read) and _speaks_of_meeting(read)


def _people(read: Any) -> frozenset[str]:
    return frozenset(one.lower_ for one in read if one.pos_ == "PROPN")


def _clock(minute: int, halves: bool) -> str:
    return clock_words(minute) if halves else f"{minute // 60}:{minute % 60:02d}"


class _Reading:
    """What has been read so far of who is taken when."""

    def __init__(self) -> None:
        self.asked = _Asked()
        self.taken: list[tuple[frozenset[str], _When]] = []
        self.had: list[tuple[frozenset[str], _When]] = []
        self.spoken_of: set[str] = set()
        self.asks: tuple[int, int] | None = None
        self.last: tuple[frozenset[str], bool] | None = None

    def take_in(self, span: tuple[int, int], sentence: str, times: Sequence[Clock]) -> None:
        from core.language.english_grammar import parse

        told = _taken_apart(sentence, times)
        if not told.words:
            # "Not on Monday. Tuesday." goes on with what was said before it.
            if self.last is None:
                raise _NotFollowedError("days that nothing is said of")
            people, had = self.last
            (self.had if had else self.taken).extend((people, one) for one in told.whens)
            return
        read = parse(told.words)
        if read is None:
            raise _NotFollowedError("a sentence her grammar does not take")
        who = _people(read)
        standing = [state for one in read if (state := _standing(one.lower_)) is not None and one.pos_ == "ADJ"]
        if _is_the_task(read, sentence) and (told.whens or _how_long(told.words)[0] or "?" in sentence or _speaks_of_meeting(read) and who):
            self._ask(span, told, who)
            return
        if not who and not told.whens and not standing:
            if _wants_the_first(read) or not _speaks_of_meeting(read) or not _is_put_off(read):
                return
            raise _NotFollowedError("a meeting that is not to be")
        if any(one.lower_ in _DOUBTED for one in read) or len(set(standing)) > 1:
            raise _NotFollowedError("not said outright")
        self._state(told, read, who, standing)

    def _ask(self, span: tuple[int, int], told: _Told, who: frozenset[str]) -> None:
        minutes, _ = _how_long(told.words)
        hours = {one.stretch for one in told.whens if one.stretch != (0, DAY)}
        if minutes and self.asked.minutes not in (0, minutes) or len(hours) > 1 or hours and self.asked.hours:
            raise _NotFollowedError("two things are asked")
        self.asked = _Asked(self.asked.people | who, minutes or self.asked.minutes,
                            self.asked.days + tuple(dict.fromkeys(one.day for one in told.whens if one.day and one.day not in self.asked.days)),
                            next(iter(hours), self.asked.hours))
        self.asks = span

    def _state(self, told: _Told, read: Any, who: frozenset[str], standing: Sequence[bool]) -> None:
        put_off = _is_put_off(read)
        if put_off is None or put_off and (standing or not _speaks_of_meeting(read)):
            raise _NotFollowedError("a denial that is not read")
        self.spoken_of |= who
        if _takes_none(read) or standing[:1] == [True] and not told.whens:
            self.last = None
            return
        if not told.whens:
            if standing or put_off or not _wants_the_first(read):
                raise _NotFollowedError("somebody is spoken of, and no time")
            return
        if _speaks_of_meeting(read) and not put_off and not any(one.lemma_.lower() == "have" and one.pos_ in ("VERB", "AUX") for one in read) and not standing:
            raise _NotFollowedError("a wish for a time, and not against one")
        had = standing[:1] == [True]
        (self.had if had else self.taken).extend((who, one) for one in told.whens)
        self.last = who, had

    def left_on(self, day: str | None) -> list[Stretch]:
        """What is left of a day for everybody who is to be there."""
        there = lambda who: not who or not self.asked.people or bool(who & self.asked.people)  # noqa: E731
        left = [self.asked.hours or (0, DAY)]
        for name in {name for who, _ in self.had if there(who) for name in who}:
            hours = [one.stretch for who, one in self.had if name in who and one.day in (None, day)]
            left = [(max(a, c), min(b, d)) for a, b in left for c, d in hours if max(a, c) < min(b, d)]
        for start, stop in (one.stretch for who, one in self.taken if there(who) and one.day in (None, day)):
            left = [piece for a, b in left for piece in ((a, min(b, start)), (max(a, stop), b)) if piece[0] < piece[1]]
        return [one for one in _joined(left) if one[1] - one[0] >= self.asked.minutes]


def asked_when_all_can(text: str) -> FreeTime | None:
    """A time at which all who are to meet can, or None where that is not what ``text`` asks or something in it was not read."""
    times = times_in(text)
    if len(text) > 12_000 or len(times) < 2 or not _DAY.search(text):
        return None
    reading = _Reading()
    try:
        for start, stop in _sentences(text, times):
            sentence = text[start:stop]
            label = _LABEL.match(sentence)
            begins = start + (label.end() if label else 0)
            if not re.search(r"\w", text[begins:stop]) or sentence.rstrip().endswith(":") and not _DAY.search(sentence):
                continue
            here = [Clock((one.span[0] - begins, one.span[1] - begins), one.minute, one.half_said) for one in times if begins <= one.span[0] < stop]
            reading.take_in((begins, stop), text[begins:stop], here)
    except _NotFollowedError:
        return None
    asked = reading.asked
    if reading.asks is None or not asked.minutes or not asked.days or not reading.taken or asked.people - reading.spoken_of:
        return None
    halves = bool(re.search(r"\d\s*[ap]\.?\s?m\b", text, re.IGNORECASE))
    for day in sorted(asked.days, key=[one.lower() for one in WEEKDAYS].index):
        if left := reading.left_on(day):
            first = left[0][0]
            came = f"{day.capitalize()}, {_clock(first, halves)} - {_clock(first + asked.minutes, halves)}".rstrip(".") + "."
            return FreeTime([(reading.asks, came)], "Everything each of them has on was taken away, and what they would rather not. This is the first time left.")
    return FreeTime([(reading.asks, "There is no time when all of them can.")], "Everything each of them has on was taken away, and what they would rather not. Nothing long enough is left.")
