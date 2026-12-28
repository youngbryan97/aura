"""When several people can all meet, over one day or several: whose time is taken when, what each would rather not, and how long it is to last.

``when_it_is_free`` reads one day. Here every stretch of time belongs to a day, and a day named once holds for the times that follow it ("on
Monday from 9 to 10, 1 to 2, Tuesday from 3 to 4"). What somebody is at takes that time. A meeting somebody will not have or would avoid
takes it as well. A sentence that names somebody, a day or a time and is not read leaves the question open, and so does anybody who is to be
there and of whom nothing is said.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

from core.cognition.words_of_numbers import asks_for
from core.cognition.when_it_is_free import (
    FreeTime,
    _how_long,
    _is_an_event,
    _NotFollowedError,
    _standing,
    asked_when_free,
)
from core.language.days_in_text import WEEKDAYS
from core.language.times_of_day import DAY, Clock, clock_words, times_in
from core.language.told_and_asked import only_to_be_taken_in
from core.language.what_a_word_names import degree_of
from core.language.words_of_the_language import names_run_together
from core.reasoning.time_windows import Stretch, available_in

__all__ = ["asked_availability", "asked_when_all_can"]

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


@dataclass(slots=True)
class _Asked:
    """What is to be found: for whom, how long, on which days, between which hours, and whether the earliest is wanted."""

    people: frozenset[str] = frozenset()
    minutes: int = 0
    days: tuple[str, ...] = ()
    windows: tuple[_When, ...] = ()
    order: int = 0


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
    marks.sort()
    if marks and not isinstance(marks[0][2], str) and any(isinstance(mark[2], str) for mark in marks):
        return _days_follow_the_hours(sentence, marks)
    told, left, at, days, bare = _Told(""), [], 0, [], False
    for start, stop, what in marks:
        between = sentence[at:start]
        connected = bool(_TIES.fullmatch(between))
        if not connected:
            left.append(between)
        if isinstance(what, str):
            if bare and connected:
                days.append(what)
            else:
                if bare:
                    told.whens.extend(_When(day, (0, DAY)) for day in days)
                days, bare = [what], True
        else:
            told.whens.extend(_When(day, what) for day in days or [None])
            bare = False
        at = stop
    if bare:
        told.whens.extend(_When(day, (0, DAY)) for day in days)
    left.append(sentence[at:])
    told.words = " ".join(_TRAILS.sub("", " ".join(one.split())) for one in left if re.search(r"\w", one)).strip(" ,;.?!")
    return told


def _days_follow_the_hours(sentence: str, marks: Sequence[tuple[int, int, Any]]) -> _Told:
    """Bind suffix days locally, keeping the qualifier off unrelated ranges."""
    if any(not _TIES.fullmatch(sentence[previous[1]:mark[0]]) for previous, mark in zip(marks, marks[1:])):
        raise _NotFollowedError("the day scope changes inside the events")
    spans: list[Stretch] = []
    words = (_TRAILS.sub("", sentence[:marks[0][0]].rstrip()) + " " + sentence[marks[-1][1]:]).strip(" ,;.?!")
    told = _Told(words)
    for day_run, group in groupby(marks, lambda mark: isinstance(mark[2], str)):
        values = [value for _, _, value in group]
        if day_run:
            told.whens.extend(_When(day, stretch) for day in values for stretch in spans)
            spans = []
        else:
            spans.extend(values)
    if spans:
        raise _NotFollowedError("times are left without a day")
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


def _order_requested(read: Any) -> int:
    orders = set()
    for word in read:
        if word.dep_ == "amod" and word.head.lemma_.lower() == "time" and word.lower_ in ("first", "last"):
            orders.add(-1 if word.lower_ == "last" else 1)
        if word.tag_ in ("JJS", "RBS"):
            bases = degree_of(word.lower_) or frozenset()
            if bases & {"early", "soon"}:
                orders.add(1)
            if "late" in bases:
                orders.add(-1)
    if len(orders) > 1:
        raise _NotFollowedError("two time orders are requested")
    return next(iter(orders), 0)


def _asks_for_slot(read: Any) -> bool:
    """Bind the interrogative to a time, including an inverted copular subject."""
    queries = [word for word in read if word.tag_.startswith("W") and word.head.dep_ != "relcl"]
    if not queries:
        return _speaks_of_meeting(read) or any(
            word.lemma_.lower() == "time" and word.dep_ == "dobj" and asks_for(word.head.lemma_.lower())
            for word in read)
    if len(queries) != 1:
        return False
    query, = queries
    head = query.head
    if query.lower_ == "when" and head.dep_ == "ROOT":
        return head.lemma_.lower() == "meet" or any(
            word.lemma_.lower() == "meeting" or _standing(word.lemma_.lower()) is True
            for word in head.children)
    if query.lower_ not in ("what", "which"):
        return False
    if query.dep_ == "det" and head.lemma_.lower() == "time":
        return head.dep_ in ("attr", "nsubj", "dobj", "ROOT")
    return head.dep_ == "ROOT" and head.lemma_ == "be" and query.dep_ in ("attr", "nsubj") and any(
        word.lemma_.lower() == "time" and word.dep_ in ("attr", "nsubj") for word in head.children)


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

    def __init__(self, apart: Mapping[str, str]) -> None:
        self.apart = apart
        self.asked = _Asked()
        self.taken: list[tuple[frozenset[str], _When]] = []
        self.had: list[tuple[frozenset[str], _When]] = []
        self.spoken_of: set[str] = set()
        self.asks: tuple[int, int] | None = None
        self.last: tuple[frozenset[str], bool] | None = None
        self.question_seen = False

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
        told.words = re.sub(r"[^\W\d_]+", lambda one: self.apart.get(one[0], one[0]), told.words)
        read = parse(told.words)
        if read is None:
            raise _NotFollowedError("a sentence her grammar does not take")
        # Whoever was named once is the same person where the grammar takes the name for a thing.
        who = _people(read) | {one.lower_ for one in read if one.pos_ == "NOUN" and one.text[:1].isupper() and one.lower_ in self.asked.people}
        standing = [state for one in read if (state := _standing(one.lower_)) is not None and one.pos_ == "ADJ"]
        wants_slot = _asks_for_slot(read)
        if "?" in sentence:
            if self.question_seen or not wants_slot:
                raise _NotFollowedError("another question does not ask for this meeting")
            self.question_seen = True
            self._ask(span, told, who, _order_requested(read))
            return
        if _is_the_task(read, sentence) and (wants_slot or told.whens and _how_long(told.words)[0]):
            self._ask(span, told, who, _order_requested(read))
            return
        if not who and not told.whens and not standing:
            if not only_to_be_taken_in(read) and any(word.dep_ == "ROOT" and word.tag_ == "VB"
                   and not any(child.dep_ == "nsubj" for child in word.children) for word in read):
                raise _NotFollowedError("an additional request is not a time constraint")
            if _wants_the_first(read) or not _speaks_of_meeting(read) or not _is_put_off(read):
                return
            raise _NotFollowedError("a meeting that is not to be")
        if any(one.lower_ in _DOUBTED for one in read) or len(set(standing)) > 1:
            raise _NotFollowedError("not said outright")
        self._state(told, read, who, standing)

    def _ask(self, span: tuple[int, int], told: _Told, who: frozenset[str], order: int) -> None:
        minutes, _ = _how_long(told.words)
        windows = tuple(one for one in told.whens if one.stretch != (0, DAY))
        if (minutes and self.asked.minutes not in (0, minutes) or windows and self.asked.windows
                or order and self.asked.order not in (0, order)):
            raise _NotFollowedError("two things are asked")
        self.asked = _Asked(self.asked.people | who, minutes or self.asked.minutes,
                            self.asked.days + tuple(dict.fromkeys(one.day for one in told.whens if one.day and one.day not in self.asked.days)),
                            windows or self.asked.windows, order or self.asked.order)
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
        def participants(who: frozenset[str]) -> frozenset[str]:
            return who & self.asked.people if self.asked.people else who

        windows = [one.stretch for one in self.asked.windows if one.day in (None, day)] or [(0, DAY)]
        allowed: dict[str | None, list[Stretch]] = {}
        for who, when in self.had:
            for name in participants(who) if who else (None,):
                slots = allowed.setdefault(name, [])
                if when.day in (None, day):
                    slots.append(when.stretch)
        busy = (when.stretch for who, when in self.taken
                if (not who or participants(who)) and when.day in (None, day))
        return available_in(windows, allowed.values(), busy, duration=self.asked.minutes)


def asked_when_all_can(text: str) -> FreeTime | None:
    """A time at which all who are to meet can, or None where that is not what ``text`` asks or something in it was not read."""
    times = times_in(text)
    if len(text) > 12_000 or len(times) < 2 or not _DAY.search(text):
        return None
    reading = _Reading(names_run_together(text))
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
    if (reading.asks is None or not asked.minutes or not asked.days or not (reading.taken or reading.had)
            or asked.people - reading.spoken_of):
        return None
    halves = bool(re.search(r"\d\s*[ap]\.?\s?m\b", text, re.IGNORECASE))
    latest = asked.order < 0
    for day in sorted(asked.days, key=[one.lower() for one in WEEKDAYS].index, reverse=latest):
        if left := reading.left_on(day):
            first = left[-1][1] - asked.minutes if latest else left[0][0]
            came = f"{day.capitalize()}, {_clock(first, halves)} - {_clock(first + asked.minutes, halves)}".rstrip(".") + "."
            order = "last" if latest else "first"
            return FreeTime([(reading.asks, came)], f"All the busy times and stated restrictions were applied. This is the {order} time left.")
    return FreeTime([(reading.asks, "There is no time when all of them can.")], "Everything each of them has on was taken away, and what they would rather not. Nothing long enough is left.")


def asked_availability(text: str) -> FreeTime | None:
    """Use the same coverage and scheduling rules at both chat entry points."""
    return asked_when_free(text) or asked_when_all_can(text)
