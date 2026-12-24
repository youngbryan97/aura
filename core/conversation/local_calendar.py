"""Ground local day names and check explicit, unquoted statements about this clock.

Only fixed Gregorian dates with unambiguous English names are in scope. Resolve
the day relative to the local civil date, including across a year boundary.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from core.conversation.quoted_speech_attribution import speaker_framing

_WEEK = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_MONTH = "January February March April May June July August September October November December".split()
_RELATIVE = {"yesterday": -1, "today": 0, "tonight": 0, "tomorrow": 1, "it": 0}
_FIXED = {(12, 25): "Christmas", (1, 1): "New Year's"}


def local_day() -> date:
    return datetime.now().astimezone().date()


def _occasion(day: date) -> str:
    if name := _FIXED.get((day.month, day.day)):
        return name + " Day"
    following = day + timedelta(days=1)
    if name := _FIXED.get((following.month, following.day)):
        return name + " Eve"
    return ""


def nearby_calendar(day: date) -> str:
    notes = []
    for offset, when in enumerate(("yesterday", "today", "tomorrow"), -1):
        other = day + timedelta(days=offset)
        if name := _occasion(other):
            notes.append(f"{name} falls on {_WEEK[other.weekday()]} {other.day} {_MONTH[other.month-1]} {other.year} ({when})")
    return ". ".join(notes)


# A whole, present-tense local attribution. No inferring a speaker's date
# from a mention, an open question, a clock in another place or a conditional.
_TIME = r"(?P<clock>\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?\s+on\s+)?"
_LINK = r"(?:'s|\s+(?:is|was|will be|falls(?: on)?))\s+"
_WHEN = r"today|tonight|tomorrow|yesterday"
_EVENT = r"(?:christmas|xmas)(?: (?:day|eve))?|new year'?s (?:day|eve)"
_DOW = "|".join(_WEEK)
_MON = "|".join(_MONTH)
_NUM = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = re.compile(
    rf"(?:(?P<weekday>{_DOW})(?:,? )?)?"
    rf"(?:(?:(?P<month>{_MON}) (?:the )?(?P<day>{_NUM})|"
    rf"(?:the )?(?P<first>{_NUM}) (?:of )?(?P<second>{_MON}))(?:,? (?P<year>\d{{4}}))?"
    rf"|(?P<event>{_EVENT}))?", re.I,
)
_DIRECT = re.compile(
    rf"(?:^|(?<=[.!?])[ \t])[ \t]*(?:(?P<when>it|{_WHEN})(?P<link>{_LINK})"
    rf"(?P<now>already |now )?{_TIME}(?P<name>[\w ,']{{3,52}})|"
    rf"(?P<reverse>{_EVENT}|{_DOW}){_LINK}(?P<relative>{_WHEN}))(?=[.!](?:\s|$)|$)",
    re.I | re.M,
)
_OTHER_FRAME = re.compile(
    r"\b(?:pretend|imagine|role[ -]?play|fiction(?:al)?|hypothetical(?:ly)?|suppose|translate|"
    r"rephrase|rewrite|quote|recite|(?:write|tell|draft|compose|continue)\b.{0,36}\b"
    r"(?:story|scene|poem|dialogue|lyrics|script|novel)|"
    r"(?:date|time|day|today|tomorrow|yesterday)\b.{0,24}\b(?:in|over in|for)\s+\w+)", re.I,
)


# A day the request brings with it. "If today is Monday, what day is tomorrow?" is about that Monday.
_NAMES_A_DAY = re.compile(
    rf"\b(?:{_DOW}|{_EVENT}|(?:{_MON}) (?:the )?{_NUM}|(?:the )?{_NUM} (?:of )?(?:{_MON})|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}})\b", re.I)
# One question about this clock: "What day is it?", "What's today's date?", "Is it Christmas Eve today?"
_ASKS_ABOUT_NOW = re.compile(
    rf"\s*(?:(?:hey|hi|so|and|ok(?:ay)?)[, ]+)?(?:what(?:'s| is)? (?:the |today's )?(?:day|date|time)(?: of the week)?(?: is it| is today| today| it is)?"
    rf"|what(?:'s| is) today|is (?:it|today|tonight|tomorrow) (?:already )?(?:{_DATE.pattern.replace('?P<', '?P<_')}))"
    r"(?: (?:today|tonight|tomorrow|now|right now|already))*\s*[?.!]*\s*", re.I)
_ASKS_WHEN = re.compile(r"\b(?:when|(?:what|which)(?:'s| is| was)? (?:the )?(?:day|date|holiday|night|evening))\b", re.I)


def _contradicts(name: str, day: date) -> bool:
    parts = _DATE.fullmatch(name.strip())
    if not parts:
        return False
    if weekday := parts["weekday"]:
        if weekday.lower() != _WEEK[day.weekday()].lower():
            return True
    if event := parts["event"]:
        normalized = event.lower().replace("xmas", "christmas").replace("years", "year's")
        return ("christmas day" if normalized == "christmas" else normalized) != _occasion(day).lower()
    if month := parts["month"] or parts["second"]:
        number = re.sub(r"\D", "", parts["day"] or parts["first"])
        return (month.lower(), int(number), int(parts["year"] or day.year)) != (
            _MONTH[day.month - 1].lower(), day.day, day.year,
        )
    return False


_DAY_REQUEST = re.compile(
    r"(?:what(?:'s| is) (?:today's|tomorrow's|yesterday's|the current) date"
    r"|what (?:day(?: of the week)?|date) (?:is|was) (?:it|today|tomorrow|yesterday)"
    r"(?: (?:today|tomorrow|yesterday|right now))?"
    r"|what(?:'s| is) (?:the )?date(?: (?:today|tomorrow|yesterday|right now))?"
    r"|what(?:'s| is) today)"
)
_DAY_CHECK = re.compile(
    rf"(?:(?:is|was) (?P<subject>it|{_WHEN}) (?:already )?(?P<name>.+?)"
    rf"(?: (?P<relative>{_WHEN}))?|will (?P<future>tomorrow) be (?P<future_name>.+))"
)


def read_local_calendar(request: str) -> tuple[str, date] | None:
    """Read whole questions about the host's civil day from one clock sample."""
    from core.language.formal_clauses import formal_clauses

    clauses = formal_clauses(request, limit=3)
    prepared = []
    for clause in clauses:
        words = clause.words.casefold().replace("’", "'")
        if clause.repairs or clause.ending not in {"?", ""}:
            return None
        if _DAY_REQUEST.fullmatch(words):
            days = re.findall(r"\b(today|tomorrow|yesterday)\b", words)
            if len(set(days)) > 1:
                return None
            prepared.append((days[0] if days else "today", ""))
        elif check := _DAY_CHECK.fullmatch(words):
            subject = check["subject"] or check["future"]
            relative = check["relative"]
            name = check["name"] or check["future_name"]
            if (subject not in {"it", relative} and relative is not None) or not _DATE.fullmatch(name):
                return None
            prepared.append((relative or subject, name))
        else:
            return None
    if not prepared:
        return None
    sample = local_day()
    sentences = []
    for when, name in prepared:
        day = sample + timedelta(days=_RELATIVE[when])
        date_text = f"{_WEEK[day.weekday()]}, {_MONTH[day.month - 1]} {day.day}, {day.year}"
        label = {"tomorrow": "Tomorrow's local date", "yesterday": "Yesterday's local date"}.get(when, "The local date")
        when_verb = "was" if when == "yesterday" else "is"
        prefix = ("No. " if _contradicts(name, day) else "Yes. ") if name else ""
        occasion = _occasion(day)
        suffix = f" That's {occasion}." if occasion else ""
        sentences.append(f"{prefix}{label} {when_verb} {date_text}.{suffix}")
    return " ".join(sentences), sample


def conflicts_with_local_calendar(reply: str, *, request: str = "", today: date | None = None) -> bool:
    if not re.search(r"\b(?:it['’]s|it is|today|tonight|tomorrow|yesterday)\b", reply, re.I):
        return False
    asked = request.replace("’", "'")
    about_now = bool(_ASKS_ABOUT_NOW.fullmatch(asked))
    if _OTHER_FRAME.search(asked) or (_NAMES_A_DAY.search(asked) and not about_now):
        return False
    visible = speaker_framing(reply).replace("’", "'").replace("*", "")
    base = today or local_day()
    for match in _DIRECT.finditer(visible):
        when = (match["relative"] or match["when"]).lower()
        if when == "it" and match["link"].strip().lower() not in {"is", "'s"}:
            continue
        # "It's Friday" answers for whatever was asked about: an appointment, an invoice, the second flight.
        # It is this clock with the hour, with "already", after a question about now, or as a holiday nobody asked the day of.
        unprompted = re.search(_EVENT, match["name"] or "", re.I) and not _ASKS_WHEN.search(asked)
        if when == "it" and not (about_now or match["clock"] or match["now"] or unprompted):
            continue
        day = base + timedelta(days=_RELATIVE[when])
        if _contradicts(match["reverse"] or match["name"], day):
            return True
    return False
