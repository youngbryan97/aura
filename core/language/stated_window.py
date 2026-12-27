"""The stretch of time a message says it is asking about.

LIVE, 2026-08-27: "of everything I've thrown at you in the last hour or so,
what did you actually do well?" came back with an activity log spanning several
days — 2048, a sliding puzzle, notes written to a Desktop — because the record
was read by COUNT and the window in the sentence was never read at all.

A stated window is a constraint like any other. Reading it in one place means
the activity record, the memory readers and anything else that reports history
bound themselves the same way, rather than each growing its own vocabulary of
"today" and "this morning".
"""

from __future__ import annotations

import re
from datetime import date

from dateutil.parser import parserinfo

__all__ = ["seconds_ahead", "seconds_named", "stretch_named", "describe_window", "named_calendar_month", "calendar_month_bounds"]

_ENGLISH_CALENDAR = parserinfo()


def named_calendar_month(word: str) -> int | None:
    """Resolve a calendar identity from one noun in an already bounded date."""
    return _ENGLISH_CALENDAR.month(word.removesuffix("."))


def calendar_month_bounds(year: int, month: int) -> tuple[date, date]:
    """Return the start and exclusive end of a calendar month."""
    start = date(year, month, 1)
    stop = date(year + (month == 12), month % 12 + 1, 1)
    return start, stop

_MINUTE = 60.0
_HOUR = 60 * _MINUTE
_DAY = 24 * _HOUR

#: Counts a person spells out.
_SPELLED = {
    "a": 1, "an": 1, "one": 1, "couple": 2, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "forty-five": 45, "sixty": 60, "ninety": 90,
}

_UNITS = {
    "second": 1.0, "seconds": 1.0, "sec": 1.0, "secs": 1.0,
    "minute": _MINUTE, "minutes": _MINUTE, "min": _MINUTE, "mins": _MINUTE,
    "hour": _HOUR, "hours": _HOUR, "hr": _HOUR, "hrs": _HOUR,
    "day": _DAY, "days": _DAY,
    "week": 7 * _DAY, "weeks": 7 * _DAY,
}

#: "in the last hour", "over the past twenty minutes", "in the last day or so".
_SPAN_RE = re.compile(
    r"\b(?:in|over|during|within|for)?\s*(?:the\s+)?"
    r"(?:last|past|previous|recent)\s+"
    r"(?:(\d{1,4})|([a-z]+(?:-[a-z]+)?))?\s*(?:of\s+)?"
    r"(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs|"
    r"day|days|week|weeks)\b",
    re.IGNORECASE,
)

_A_COUNT = rf"(?:(\d{{1,4}})|({'|'.join(sorted(_SPELLED, key=len, reverse=True))}))"
_A_UNIT = rf"({'|'.join(sorted(_UNITS, key=len, reverse=True))})"
#: "in ten minutes", "after an hour"; "ten minutes from now", "an hour later".
_AHEAD_RE = re.compile(rf"\b(?:in|after)\s+{_A_COUNT}\s+{_A_UNIT}\b|\b{_A_COUNT}\s+{_A_UNIT}\s+(?:from\s+now|later|on)\b", re.IGNORECASE)

#: Named stretches with an obvious length.
_NAMED = (
    (re.compile(r"\bjust\s+now\b", re.IGNORECASE), 5 * _MINUTE),
    (re.compile(r"\bthis\s+morning\b", re.IGNORECASE), 6 * _HOUR),
    (re.compile(r"\bthis\s+afternoon\b", re.IGNORECASE), 6 * _HOUR),
    (re.compile(r"\bthis\s+evening\b", re.IGNORECASE), 6 * _HOUR),
    (re.compile(r"\btonight\b", re.IGNORECASE), 8 * _HOUR),
    (re.compile(r"\btoday\b", re.IGNORECASE), _DAY),
    (re.compile(r"\bthis\s+session\b", re.IGNORECASE), 12 * _HOUR),
    (re.compile(r"\bthis\s+week\b", re.IGNORECASE), 7 * _DAY),
)


def seconds_named(text: object) -> float | None:
    """How far back this message is asking, in seconds, or None.

    None means the message named no window, which is different from naming a
    long one: a caller that reads history should keep its own default rather
    than being handed a made-up bound.
    """
    named = stretch_named(text)
    return named[0] if named is not None else None


def seconds_ahead(text: object) -> float | None:
    """How far ahead this message is asking, in seconds ("in ten minutes", "an hour from now"), or None."""
    for match in _AHEAD_RE.finditer(str(text or "")):
        digits, spelled, unit, digits_from_now, spelled_from_now, unit_from_now = match.groups()
        count = digits or digits_from_now or _SPELLED.get((spelled or spelled_from_now or "").lower(), 1)
        size = _UNITS.get((unit or unit_from_now).lower())
        if size and float(count) > 0:
            return float(count) * size
    return None


def stretch_named(text: object) -> tuple[float, tuple[int, int]] | None:
    """How far back this message is asking, in seconds, and where in it that is said. None as above."""
    body = str(text or "")
    if not body.strip():
        return None
    match = _SPAN_RE.search(body)
    if match:
        digits, spelled, unit = match.groups()
        size = _UNITS.get(unit.lower())
        if size:
            if digits:
                count = float(digits)
            elif spelled:
                count = float(_SPELLED.get(spelled.lower(), 0) or 0)
            else:
                count = 1.0
            if count > 0:
                return count * size, match.span()
    for pattern, span in _NAMED:
        if match := pattern.search(body):
            return span, match.span()
    return None


def describe_window(seconds: float | None) -> str:
    """The window as a person would say it, or "" when there is none."""
    if not seconds or seconds <= 0:
        return ""
    if seconds < _HOUR:
        return f"the last {int(round(seconds / _MINUTE))} minutes"
    if seconds < _DAY:
        hours = seconds / _HOUR
        return "the last hour" if abs(hours - 1) < 0.01 else f"the last {int(round(hours))} hours"
    days = seconds / _DAY
    return "the last day" if abs(days - 1) < 0.01 else f"the last {int(round(days))} days"

DEFAULT_RECENT_WINDOW_DAYS = 7


# An elliptical request for a public edition can omit the search verb.
# Restrict the implicit network read to a whole question with a closed
# subject. A free complement might name a private project or a person.
_EDITION = re.compile(
    r"(?:(?:any|is there any|are there any|what are|what(?: is|['’]s)(?: in)?) +)?"
    r"(?P<edition>(?:the +)?"
    r"(?:(?P<before>today['’]s|latest|recent|newest) +)?"
    r"(?:(?:top|world|international|national|science|business|sports|technology) +){0,2}"
    r"(?:headlines|news)(?: +(?P<after>today))?)", re.IGNORECASE | re.ASCII,
)


def public_edition(text: str, *, question: bool) -> tuple[str, int] | None:
    """Return the original edition phrase and the publication window it names."""
    if not isinstance(text, str) or len(text) > 180:
        return None
    phrase = text.strip()
    if question:
        if not phrase.endswith("?"):
            return None
        phrase = phrase[:-1].rstrip()
    match = _EDITION.fullmatch(phrase)
    if not match or not (match["before"] or match["after"]):
        return None
    if match["after"] and match["before"]:
        return None
    today = bool(match["after"]) or (match["before"] or "").casefold().startswith("today")
    return match["edition"], 1 if today else DEFAULT_RECENT_WINDOW_DAYS


def requests_recent_subject(topic: str) -> bool:
    """Identify a recency qualifier on the requested subject itself."""
    from core.language.english_grammar import parse

    if not isinstance(topic, str) or len(topic) > 2000:
        return False
    doc = parse(topic)
    if doc is None or len(sentences := list(doc.sents)) != 1:
        return False
    head = sentences[0].root
    if head.pos_ not in {"NOUN", "PROPN"}:
        return False
    return any(word.dep_ == "amod" and word.lower_ in {"latest", "recent", "newest"}
               and all(child.lower_ == "most" for child in word.children)
               for word in head.children)
