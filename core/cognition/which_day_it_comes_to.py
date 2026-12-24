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
    DAYS_AND_MONTHS,
    NEAR_DAYS,
    THE_DAY,
    Day,
    DayPhrase,
    NotFollowedError,
    OnTheCalendar,
    count_in_words,
    the_one_day,
)
from core.language.days_in_text import MONTHS, WEEKDAYS, days_in
from core.language.options_offered import Offered, options_offered

__all__ = ["OnTheCalendar", "asked_of_days"]

_BE = frozenset({"is", "was", "were", "be", "are", "'s", "falls", "fell", "fall", "falling"})
_FORMAT = re.compile(r"\(?\b(?:in|using|as|with)?\s*(?:the\s+)?(?:format\s+)?(MM/DD/YYYY|DD/MM/YYYY|YYYY-MM-DD)(?:\s+format)?\)?", re.IGNORECASE)
_TOKEN = re.compile(r"\x00\d+\x00|\d+(?:st|nd|rd|th)\b|\d+|[a-z]+(?:-[a-z]+)*|'s|[?.,;:!]", re.IGNORECASE)


def _end(words: Sequence[str]) -> int:
    stop = len(words)
    while stop and words[stop - 1] in "?.,!;:":
        stop -= 1
    return stop


def _is_said(words: Sequence[str], told: OnTheCalendar) -> bool:
    """Take in a sentence that says which day something is. False where it speaks of days in a way that is not read."""
    if ",which" in ",".join(words).replace(",,,", ","):
        # "The deadline is June 1, which is two days from now."
        cut = next(place for place, one in enumerate(words) if one == "which")
        return _is_said([one for one in words[:cut] if one != ","], told) and _is_said(["that", "day", *words[cut + 1:]], told)
    stop, phrase = _end(words), DayPhrase(words, told)
    at = next((place for place, one in enumerate(words[:stop]) if one in _BE), None)
    if at is not None and words[at + 1:stop] and words[stop - 1] in WEEKDAYS and stop - at in (2, 3) and words[at + 1] in ("a", words[stop - 1]) and told.today is None and not told.named:
        # Only the day of the week is told, so any such day will do.
        told.weekday_only = True
        some = dt.date(2001, 1, 1) + dt.timedelta(days=WEEKDAYS.index(words[stop - 1]))
        return _is_today(told, lambda today: the_one_day(phrase.day(0), at, today), lambda _: some)
    if at is not None:
        left = [one for one in words[:at] if one not in (",", "so", "and", "but", "if", "suppose", "date", "the", "'s")]
        right = at + 1
        ends_today = words[stop - 1] == "today" and stop - 1 > right
        if left in (["it"], ["today"], ["this"]) or left == [] and words[:at] and "date" in words[:at]:
            sides = phrase.day(right)
            for ends in ({stop, stop - 1} if ends_today and left == ["it"] else {stop}):
                if any(where == ends for _, where in sides):
                    return _is_today(told, lambda today: today, lambda today, ends=ends: the_one_day(sides, ends, today))
        before, after = phrase.day(0), phrase.day(right)
        if any(where == at for _, where in before) and any(where == stop for _, where in after):
            return _is_today(told, lambda today: the_one_day(before, at, today), lambda today: the_one_day(after, stop, today))
    return _day_beside(words[:stop], told) or _years_to_the_day(words[:stop], told) or _something_happened(words[:stop], told)


def _speaks_of_days(words: Sequence[str]) -> list[int]:
    return [at for at, one in enumerate(words) if one.startswith("\x00") or one in NEAR_DAYS or one.removesuffix("s") in DAYS_AND_MONTHS or one in WEEKDAYS or one in ("ago", "later", "earlier", "date")]


def _is_denied(sentence: str) -> bool:
    """Whether something in the sentence is said not to be so. True too while the grammar is loading, since nothing can be told then."""
    from core.language.english_grammar import parse

    read = parse(re.sub(r"\x00\d+\x00\s*", "May 1, 2001 ", sentence).strip())
    return read is None or any(one.dep_ == "neg" for one in read)


def _day_beside(words: Sequence[str], told: OnTheCalendar) -> bool:
    """ "Yesterday, May 2, 2020, we went to the lake": a near day with its date beside it, and no other day in the sentence."""
    speaks = _speaks_of_days(words)
    if len(speaks) != 2 or words[speaks[0]] not in NEAR_DAYS or [one for one in words[speaks[0] + 1:speaks[1]] if one != ","]:
        return False
    if words[speaks[1] - 1] != "," and any(one in _BE for one in words):
        return False
    date = DayPhrase(words, told).a_date(speaks[1])
    step = dt.timedelta(days=NEAR_DAYS[words[speaks[0]]])
    return date is not None and _is_today(told, lambda today: today + step, date)


def _years_to_the_day(words: Sequence[str], told: OnTheCalendar) -> bool:
    """ "Today is their tenth anniversary", of the day last spoken of."""
    from core.language.days_in_text import ordinal
    from core.language.what_a_word_names import names_a_kind_of

    speaks = _speaks_of_days(words)
    if told.then is None or told.today is not None or len(speaks) not in (1, 2) or "today" not in words or not names_a_kind_of(words[-1] if words[-1] != "today" else words[-2], "day_of_remembrance"):
        return False
    counted = [much for one in words if (much := ordinal(one) or _years_long(one))]
    if len(counted) != 1 or len(speaks) == 2:
        return False
    then = told.then
    return _is_today(told, lambda today: today, told.going(lambda _: then, 0, 12 * counted[0]))


def _years_long(word: str) -> int | None:
    """ "5-year" and "five-year"."""
    much, _, unit = word.partition("-")
    return count_in_words(much) if unit in ("year", "years") else None


def _is_today(told: OnTheCalendar, one: Day, other: Day) -> bool:
    """Find the day today has to be for ``one`` and ``other`` to be the same day, where one of them does not go by today."""
    tries = [dt.date(2000, 3, 14), dt.date(2003, 7, 9)]

    def fixed(day: Day) -> dt.date | None:
        try:
            found = {day(today) for today in tries}
        except NotFollowedError:
            return None
        return found.pop() if len(found) == 1 else None

    for known, goes in ((fixed(one), other), (fixed(other), one)):
        if known is not None and fixed(goes) is None:
            near = known + (tries[0] - goes(tries[0]))
            found = [day for step in range(-3, 4) if goes(day := near + dt.timedelta(days=step)) == known]
            if len(found) != 1 or told.today not in (None, found[0]):
                raise NotFollowedError("no one today")
            told.today = told.then = found[0]
            return True
    raise NotFollowedError("neither is a day of the calendar")


def _something_happened(words: Sequence[str], told: OnTheCalendar) -> bool:
    """A sentence in which something was on a day: the day is kept as the one spoken of. One in which so many days went by since moves today."""
    phrase = DayPhrase(words, told)
    speaks = _speaks_of_days(words)
    if not speaks:
        return not any(one in MONTHS for one in words)
    far = next(((far, at) for at in range(len(words)) if (far := phrase.how_far(at)) is not None), None)
    if far is not None and told.then is not None and far[1] == 0 and list(words[far[0][2]:]) in (
            ["have", "passed", "since", "then"], ["have", "gone", "by", "since", "then"], ["have", "passed", "since"], ["have", "passed"], ["has", "passed", "since", "then"], ["has", "passed"]):
        return _is_today(told, lambda today: today, told.going(lambda _, then=told.then: then, far[0][0], far[0][1]))
    for at in range(speaks[0] + 1):
        for day, stop in phrase.day(at):
            if all(place < stop for place in speaks) and all(place >= at for place in speaks):
                if (at == 0 or words[at - 1] in ("on", "since")) and stop == len(words) or words[at].startswith("\x00"):
                    told.then = day(told.today or told.clock or dt.date(2001, 1, 1)) if not words[at].startswith("\x00") or told.today or told.named[int(words[at].strip("\x00"))].year else None
                    return told.then is not None
    return False


def _said_as(day: dt.date, how: str) -> str:
    shown = {"MM/DD/YYYY": "%m/%d/%Y", "DD/MM/YYYY": "%d/%m/%Y", "YYYY-MM-DD": "%Y-%m-%d"}.get(how.upper())
    # Years before 1000 are written without their zeros by strftime.
    return day.strftime(shown) if shown else f"{WEEKDAYS[day.weekday()].capitalize()}, {MONTHS[day.month - 1].capitalize()} {day.day}, {day.year}"


def _asked(words: Sequence[str], told: OnTheCalendar, how: str) -> tuple[str, str]:
    """What a question comes to, and the working."""
    stop, phrase = _end(words), DayPhrase(words, told)
    words = words[:stop]
    if words[:2] == ["how", "many"]:
        return _how_long(words, phrase, told)
    if words and words[0] in _BE:
        return _whether(words, phrase, told)
    at = 1 if words[:1] in (["what"], ["which"]) else 2 if words[:2] in (["on", "what"], ["on", "which"]) else 0
    if not at:
        raise NotFollowedError(words)
    rest = list(words[at:])
    # "What is today's date" and "what is the date today" are asked of the same day.
    if rest[-1:] == ["date"] and rest[-2:-1] == ["'s"]:
        rest = [*rest[:-2]]
        asks_weekday, start = False, 0
        rest = [one for one in rest if one not in _BE] if rest[:1] and rest[0] in _BE else rest
    else:
        names = [place for place, one in enumerate(rest[:4]) if one in THE_DAY]
        if not names or any(one not in {*_BE, "the", "will", "would"} for one in rest[:names[0]]):
            raise NotFollowedError(words)
        start = names[0] + 1
        asks_weekday = rest[names[0]] == "weekday" or rest[start:start + 3] == ["of", "the", "week"] or rest[names[0]] == "day" and rest[start:start + 2] != ["of", "the"]
        start += 3 if rest[start:start + 3] == ["of", "the", "week"] else 0
        while start < len(rest) and rest[start] in {*_BE, "will", "would", "it", "does", "did"}:
            start += 1
        while len(rest) > start and rest[-1] in {*_BE, "on"}:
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
    while at < len(words) and words[at] in {*_BE, "there", "it", "left", "remain", "remaining", "have", "has", "passed", "will", "do", "we", "i", "to", "go", "away", "more", "gone", "by"}:
        at += 1
    if unit not in ("day", "week", "month", "year") or at >= len(words) or told.weekday_only:
        raise NotFollowedError(words)
    join, now = words[at], told.now()
    if join == "ago" and at + 1 < len(words) and words[at + 1] in _BE:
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
    marked += body[at:]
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
                    if not _is_said(words[1:words.index(",")], told):
                        return None
                    words = words[words.index(",") + 1:]
                    words = words[1:] if words[:1] == ["then"] else words
                came, told.how = _asked(words, told, how[1] if how is not None else "MM/DD/YYYY" if offered is not None else "")
                if offered is not None:
                    came = _offered_as(came, offered)
                told.answers.append((sentence.span(), came))
            elif told.answers or not _is_said(words, told) or _speaks_of_days(words) and _is_denied(sentence[0]):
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
