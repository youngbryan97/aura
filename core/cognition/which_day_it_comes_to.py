"""Questions about days worked out on the calendar: "What was the date ten days ago?", "How many days are there between ...?", "What day of the
week is ...?".

A way of naming a day ("two weeks after the last day of May 2021", "the day before yesterday") is read as a day to start from and how far to
go from it. A sentence that says one day is another ("Yesterday was April 30, 2021") gives today, found by going the same way back. Where a
text says nothing of what today is, it is the day her own clock has. A sentence that speaks of days and is not read to its end leaves the
whole of it open, and so does a date in figures that could be two days, unless both come to the same.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import replace

from core.cognition.ways_a_day_is_named import (
    NEAR_DAYS,
    THE_DAY,
    DayPhrase,
    NotFollowedError,
    OnTheCalendar,
    the_one_day,
)
from core.cognition.what_is_said_of_today import BE, end_of, plainly, take_in
from core.language.days_in_text import MONTHS, WEEKDAYS, days_in
from core.language.options_offered import Offered, options_offered

__all__ = ["OnTheCalendar", "asked_of_days"]

_FORMAT = re.compile(r"\(?\b(?:in|using|as|with)?\s*(?:the\s+)?(?:format\s+)?(MM/DD/YYYY|DD/MM/YYYY|YYYY-MM-DD)(?:\s+format)?\)?", re.IGNORECASE)
_TOKEN = re.compile(r"\x00\d+\x00|\d+(?:st|nd|rd|th)\b|\d+|[a-z]+(?:-[a-z]+)*|'s|[?.,;:!]", re.IGNORECASE)


def _said_as(day: dt.date, how: str) -> str:
    shown = {"MM/DD/YYYY": "%m/%d/%Y", "DD/MM/YYYY": "%d/%m/%Y", "YYYY-MM-DD": "%Y-%m-%d"}.get(how.upper())
    # Years before 1000 are written without their zeros by strftime.
    return day.strftime(shown) if shown else f"{WEEKDAYS[day.weekday()].capitalize()}, {MONTHS[day.month - 1].capitalize()} {day.day}, {day.year}"


def _asked(words: Sequence[str], told: OnTheCalendar, how: str) -> tuple[str, str]:
    """What a question comes to, and the working."""
    stop, phrase = end_of(words), DayPhrase(words, told)
    words = words[:stop]
    if words[:2] == ["how", "many"]:
        return _how_long(words, phrase, told)
    if words and words[0] in BE:
        return _whether(words, phrase, told)
    at = 1 if words[:1] in (["what"], ["which"]) else 2 if words[:2] in (["on", "what"], ["on", "which"]) else 0
    if not at:
        raise NotFollowedError(words)
    rest = list(words[at:])
    # "What is today's date" and "what is the date today" are asked of the same day.
    if rest[-1:] == ["date"] and rest[-2:-1] == ["'s"]:
        rest = [*rest[:-2]]
        asks_weekday, start = False, 0
        rest = [one for one in rest if one not in BE] if rest[:1] and rest[0] in BE else rest
    else:
        names = [place for place, one in enumerate(rest[:4]) if one in THE_DAY]
        if not names or any(one not in {*BE, "the", "will", "would"} for one in rest[:names[0]]):
            raise NotFollowedError(words)
        start = names[0] + 1
        asks_weekday = rest[names[0]] == "weekday" or rest[start:start + 3] == ["of", "the", "week"] or rest[names[0]] == "day" and rest[start:start + 2] != ["of", "the"]
        start += 3 if rest[start:start + 3] == ["of", "the", "week"] else 0
        while start < len(rest) and rest[start] in {*BE, "will", "would", "it", "does", "did"}:
            start += 1
        while len(rest) > start and rest[-1] in {*BE, "on"}:
            rest.pop()
    inner = DayPhrase(rest, told)
    if told.weekday_only and not asks_weekday:
        raise NotFollowedError("only the day of the week is known")
    if start == len(rest) or len(rest) == start + 1 and rest[start] in NEAR_DAYS:
        if told.today is None:
            raise NotFollowedError("the clock is asked, and answers elsewhere")
    if start == len(rest):
        day = told.now()
    elif rest[start:] in (["then"], ["that"], ["that", "day"]) and told.then is None:
        raise NotFollowedError(words)
    else:
        day = the_one_day(inner.day(start), len(rest), told.now())
    if told.weekday_only:
        return f"{WEEKDAYS[day.weekday()].capitalize()}.", f"Today is {WEEKDAYS[told.now().weekday()].capitalize()}, and it is {abs((day - told.now()).days)} days from it."
    known = told.today is not None or told.then is not None or any(one.day for one in told.named)
    shown = [f"Today is {_said_as(told.now(), '')}."] if told.today is not None or not known else []
    shown += [f"The day asked about is {_said_as(day, '')}."] if asks_weekday or how else []
    shown += ["The month it falls in has no such day, so its last one is taken."] if told.shortened else []
    return (f"{WEEKDAYS[day.weekday()].capitalize()}." if asks_weekday else _said_as(day, how) + ("." if not how else "")), " ".join(shown)


def _how_long(words: Sequence[str], phrase: DayPhrase, told: OnTheCalendar) -> tuple[str, str]:
    """ "How many days are there between A and B", "until B", "since A", and "in February 2024"."""
    unit = words[2].removesuffix("s") if len(words) > 2 else ""
    at = 3
    while at < len(words) and words[at] in {*BE, "there", "it", "left", "remain", "remaining", "have", "has", "passed", "will", "do", "we", "i", "to", "go", "away", "more", "gone", "by"}:
        at += 1
    if unit not in ("day", "week", "month", "year") or at >= len(words) or told.weekday_only:
        raise NotFollowedError(words)
    join, now = words[at], told.now()
    if join == "ago" and at + 1 < len(words) and words[at + 1] in BE:
        join, at = "since", at + 1
    if join in ("between", "from"):
        halves = [(first, second) for first, where in phrase.day(at + 1) if phrase.low(where) in ("and", "to", "until", "till") for second, ends in phrase.day(where + 1) if ends == len(words)]
        found = {(one(now), other(now)) for one, other in halves}
    elif join in ("until", "till", "before", "since", "after"):
        found = {(now, day(now)) for day, ends in phrase.day(at + 1) if ends == len(words)}
    else:
        raise NotFollowedError(words)
    if len(found) != 1:
        raise NotFollowedError("no two days")
    (one, other), = found
    if join in ("until", "till", "before") and other < now and any(named.year is None for named in told.named):
        other = told.going(lambda _, day=other: day, 0, 12)(now)
    if join == "since" and other > now and any(named.year is None for named in told.named):
        other = told.going(lambda _, day=other: day, 0, -12)(now)
    if join in ("until", "till") and other < now or join == "since" and other > now:
        raise NotFollowedError("on the other side of today")
    early, late = sorted((one, other))
    apart = (late - early).days
    if unit in ("day", "week"):
        whole, over = divmod(apart, 7 if unit == "week" else 1)
    else:
        months = (late.year - early.year) * 12 + late.month - early.month
        whole, over = divmod(months, 12 if unit == "year" else 1)
        over += late.day != early.day
    if over:
        raise NotFollowedError("not a whole number")
    return f"{whole:,}.", f"From {_said_as(early, '')} to {_said_as(late, '')} it is {apart:,} days."


def _whether(words: Sequence[str], phrase: DayPhrase, told: OnTheCalendar) -> tuple[str, str]:
    """ "Is May 7, 2021 a Friday?", "Was it before ...?"."""
    now = told.now()
    for day, where in phrase.day(1):
        rest = [one for one in words[where:] if one not in ("a", "an", "on", "the")]
        if len(rest) == 1 and rest[0] in WEEKDAYS:
            came = day(now)
            return ("Yes." if WEEKDAYS[came.weekday()] == rest[0] else "No."), f"{_said_as(came, '')} is the day that is asked about."
        if rest[:1] in (["before"], ["after"], ["earlier"], ["later"]):
            other = the_one_day(phrase.day(where + (2 if words[where + 1:where + 2] == ["than"] else 1)), len(words), now)
            came = day(now)
            return ("Yes." if (came < other) == (rest[0] in ("before", "earlier")) and came != other else "No."), f"{_said_as(came, '')} and {_said_as(other, '')} are the two days."
    raise NotFollowedError(words)


def _leap_or_length(text: str) -> tuple[str, str] | None:
    """ "Is 2024 a leap year?" and "How many days are there in February 2023?", which are asked of a year or a month and of no day."""
    if one := re.fullmatch(r"\s*(?:is|was|will)\s+(?:the\s+year\s+)?(\d{4})\s+(?:be\s+)?a\s+leap\s+year\s*\?*\s*", text, re.IGNORECASE):
        leap = calendar.isleap(int(one[1]))
        return ("Yes." if leap else "No."), f"{one[1]} has {366 if leap else 365} days."
    if one := re.fullmatch(rf"\s*how\s+many\s+days\s+(?:are|were|does|did|will)\s*(?:there|be)?\s*(?:be\s+)?(?:in\s+)?(?:the\s+year\s+)?(?:({'|'.join(MONTHS)})(?:\s+(?:of\s+)?|\s*$|\s*\?))?(\d{{4}})?(?:\s+have)?\s*\?*\s*", text, re.IGNORECASE):
        month, year = one[1], int(one[2]) if one[2] else None
        if month and (year or month.lower() != "february"):
            return f"{calendar.monthrange(year or 2001, MONTHS.index(month.lower()) + 1)[1]}.", f"{month.capitalize()}{f' {year}' if year else ''} runs to that day."
        if year and not month:
            return f"{366 if calendar.isleap(year) else 365}.", f"{year} is {'a' if calendar.isleap(year) else 'no'} leap year."
    return None


def asked_of_days(text: str, *, clock: dt.date | None = None) -> OnTheCalendar | None:
    """What ``text`` asks of days, worked out on the calendar. ``clock`` is the day it is where the text does not say."""
    if (alone := _leap_or_length(text)) is not None:
        return OnTheCalendar([], answers=[((0, len(text)), alone[0])], how=alone[1])
    offered = options_offered(text)
    body = text if offered is None else text[:offered.span[0]] + " " * (offered.span[1] - offered.span[0]) + text[offered.span[1]:]
    how = _FORMAT.search(body)
    if how is not None:
        body = body[:how.start()] + " " * (how.end() - how.start()) + body[how.end():]
    named = days_in(body)
    if (how is not None and how[1].upper() != "YYYY-MM-DD") or offered is not None:
        # The figures are read the way the answer is to be written.
        turned = how is not None and how[1].upper() == "DD/MM/YYYY"
        named = [replace(one, month=one.number, number=one.month, other=None) if turned and one.other else replace(one, other=None) for one in named]
    from core.conversation.local_calendar import local_day

    told = OnTheCalendar(named, clock=clock or local_day())
    marked, at = "", 0
    for place, one in enumerate(named):
        marked += body[at:one.span[0]] + f"\x00{place}\x00" + " " * (one.span[1] - one.span[0] - len(f"\x00{place}\x00"))
        at = one.span[1]
    marked = plainly(marked + body[at:])
    if not named and not re.search(r"\b(?:today|tomorrow|yesterday|date|weekday|day of the week|ago|from now)\b", marked, re.IGNORECASE) or len(text) > 2000:
        return None
    try:
        for sentence in re.finditer(r"[^.?!\n]+[.?!]*", marked):
            words = [one.lower() for one in _TOKEN.findall(sentence[0].replace("’", "'").replace("(", ", ").replace(")", ","))]
            if not any(one[0].isalnum() or one[0] == "\x00" for one in words) or words in (["options", ":"], ["q", ":"]):
                continue
            if "?" in words:
                if words[0] in ("if", "suppose") and "," in words:
                    # "If today is Monday, what day is it ten days from now?"
                    if not take_in(words[1:words.index(",")], "", told):
                        return None
                    words = words[words.index(",") + 1:]
                    words = words[1:] if words[:1] == ["then"] else words
                came, told.how = _asked(words, told, how[1] if how is not None else "MM/DD/YYYY" if offered is not None else "")
                if offered is not None:
                    came = _offered_as(came, offered)
                told.answers.append((sentence.span(), came))
            elif told.answers or not take_in(words, sentence[0], told):
                return None
    except NotFollowedError:
        return None
    return told if told.answers else None


def _offered_as(came: str, offered: Offered) -> str:
    """The one option that is the day ``came`` names."""
    found = [one for one in offered.options if (days := days_in(one.says)) and days[0].day is not None and _said_as(days[0].day, "MM/DD/YYYY") == came or one.says.rstrip(" .").lower() == came.rstrip(".").lower()]
    if len(found) != 1:
        raise NotFollowedError("not one of the options")
    return f"({found[0].label}) {found[0].says.rstrip(' .')}."
