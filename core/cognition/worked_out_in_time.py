"""One question about time that is settled by working it out: how old somebody was, what day it is after so long, when something comes round
again, how long a thing took, what the clock says elsewhere, who comes first.

What a text says of time is found first (core/language/times_in_text.py) and stands in it as marks. What is left are plain words round the
marks, and they say what the marks are to each other: that somebody was born on one, that one is so long before another, that one is where a
thing began and one where it ended. Several ways of reading are tried, and an answer is given only where all that find one agree.
"""
from __future__ import annotations

import datetime as dt
import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from core.language.days_in_text import MONTHS, WEEKDAYS
from core.language.times_in_text import Spoken, times_in
from core.reasoning.moved_in_time import (
    DAY,
    day_moved,
    days_of_the_week_after,
    months_between,
    next_time,
    shown_as_clock,
)
from core.utils.english_cardinals import read_spoken_integer

__all__ = ["NO_ANSWER", "InTime", "Question", "answer_in_time", "asked_in_time"]

#: What a question may say is to be answered where there is no one answer.
NO_ANSWER = "\0none"
_ME = {"i": "i", "my": "i", "me": "i", "mine": "i"}
_THEY = frozenset({"he", "she", "they", "it", "his", "her", "their", "its", "him", "them"})


@dataclass(frozen=True, slots=True)
class Question:
    """A question with its times marked, and the parts of it that only say how to answer. ``said`` is in small letters."""

    text: str
    said: str
    times: tuple[Spoken, ...]
    how: str

    def of(self, kind: str) -> list[tuple[int, Spoken]]:
        return [(at, one) for at, one in enumerate(self.times) if one.kind == kind]

    def at(self, mark: str) -> Spoken:
        return self.times[int(re.sub(r"\D", "", mark))]


_MARK = {"day": "d", "clock": "c", "length": "l", "weekday": "w", "zone": "z"}
_D, _C, _L, _W, _Z = (rf"<{one}\d+>" for one in "dclwz")
_HOW = re.compile(
    r"\((?:for example|e\.?g\.?|answer in)[^()]*\)|\((?:in |both in )?(?:the )?[ymdh]+(?:[-/:][ymdhs]+)+(?: format)?\)|\b(?:in|as) (?:the )?[ymdh]+(?:[-/:][ymdhs]+)+ format\b|\bin the same format\b|\b(?:separated by ;)", re.IGNORECASE)
_TELLS_HOW = re.compile(
    r"^(?:your answer|the answer|eg\b|e\.g\.|for example|some examples|use the|report |the day should|the time should|both dates are|you can assume|the answer can|if (?:the (?:question|information|answer)|there (?:are|is) (?:no|more)|a (?:date|time|date/time)|the (?:end|start) time))", re.IGNORECASE)


def _read(text: str) -> Question:
    from core.runtime.structured_input import literal_sentence_segments

    told, how = [], []
    for sentence in literal_sentence_segments(re.sub(r"\bEg:\s*", "For example, ", " ".join(text.split()))):
        (how if _TELLS_HOW.match(sentence.strip()) else told).append(sentence.strip())
    body = " ".join(told)
    how += [one[0] for one in _HOW.finditer(body)]
    body = re.sub(r"\(\s*:?\s*\)", " ", _HOW.sub(" ", body))
    times, said, at = tuple(times_in(body)), "", 0
    for which, one in enumerate(times):
        said += body[at:one.span[0]] + f" <{_MARK[one.kind]}{which}> "
        at = one.span[1]
    return Question(body, " ".join((said + body[at:]).lower().replace("’", "'").split()), times, " ".join(how))


@functools.lru_cache(maxsize=512)
def _is_an_act(verb: str, *kinds: str) -> bool:
    """Whether the verb is one of ``kinds``, or can mean the same as one."""
    from core.language.what_a_word_names import _verbs as verbs

    return verb in kinds or any(not frozenset(kinds).isdisjoint(verbs().words_at(sense)) for sense in verbs().senses(verb))


@functools.lru_cache(maxsize=512)
def _verbs(said: str) -> tuple[str, ...]:
    from core.language.english_grammar import parse

    out = []
    for one in parse(re.sub(r"<\w+>", "then", said)) or ():
        if one.pos_ == "VERB":
            out += [one.lemma_.lower(), *(f"{one.lemma_.lower()}_{part.lower_}" for part in one.children if part.dep_ == "prt")]
    return tuple(out)


def _begins(verb: str) -> bool:
    return _is_an_act(verb, "start", "begin", "establish", "found", "send", "leave", "depart")


def _ends(verb: str) -> bool:
    return _is_an_act(verb, "finish", "end", "complete", "deliver", "arrive", "wrap", "land", "reach")


# ── what today is ────────────────────────────────────────────────────────


def _near(said: str) -> int | None:
    """How many days from today "the day after yesterday" is."""
    days = {"yesterday": -1, "today": 0, "tomorrow": 1, "now": 0}
    found = re.fullmatch(r"(?:the )?((?:day (?:after|before) )*)(yesterday|today|tomorrow|now)", said.strip())
    return None if found is None else days[found[2]] + found[1].count("after") - found[1].count("before")


def _today(question: Question) -> tuple[Spoken, int] | None:
    """What is told of today: the mark, and how many days after today it is."""
    near = r"((?:the )?(?:day (?:after|before) )*(?:yesterday|today|tomorrow))"
    for pattern in (rf"\b(?:the )?date (?:for|of) {near} (?:is|was) ({_D}|{_W})", rf"\b{near} (?:is|was) ({_D}|{_W})"):
        if found := re.search(pattern, question.said):
            away = _near(found[1])
            return None if away is None else (question.at(found[2]), away)
    if found := re.search(rf"\b(?:the )?(?:current|today's|present) (?:date|day) (?:is|was) ({_D}|{_W})", question.said):
        return question.at(found[1]), 0
    if re.search(r"\btoday\b", question.said) and (found := re.search(rf"\bthe date is ({_D})", question.said)):
        return question.at(found[1]), 0
    return None


def _now(question: Question) -> dt.date | None:
    told = _today(question)
    return None if told is None or told[0].day is None else told[0].day - dt.timedelta(days=told[1])


# ── how long since something began ───────────────────────────────────────


def _lived(question: Question) -> str | None:
    """Ages, and how long a thing has been going on: each comes from the day it began."""
    said, began = question.said, {}
    if len(question.times) > 3 or question.of("clock") or question.of("zone") or question.of("weekday"):
        return None
    who = r"(?:the )?([a-z]+)"
    for one in re.finditer(rf"\b{who} and {who} were born on ({_D}) and ({_D})", said):
        began[one[1]], began[one[2]] = question.at(one[3]).day, question.at(one[4]).day
    for one in re.finditer(rf"\b{who} was born on ({_D})", said):
        began.setdefault(_ME.get(one[1], one[1]), question.at(one[2]).day)
    for one in re.finditer(rf"\bbirth(?:date|day) of {who} (?:is|was) (?:on )?({_D})|\b([a-z]+)(?:'s)? birth(?:date|day) (?:is|was) (?:on )?({_D})", said):
        name = one[1] or one[3]
        began.setdefault(_ME.get(name, name), question.at(one[2] or one[4]).day)
    for one in re.finditer(rf"\b{who} (?:was|were|had been going on for|had been running for|had lasted) (?:exactly )?({_L}) (?:old )?on ({_D})", said):
        length, day = question.at(one[2]).length, question.at(one[3]).day
        if day is not None and not length[2]:
            began.setdefault(_ME.get(one[1], one[1]), day_moved(day, -length[0], -length[1]))
    if not began or None in began.values():
        return None

    def of(name: str) -> dt.date | None:
        name = _ME.get(name, name)
        return began.get(name) or (next(iter(began.values())) if name in _THEY and len(began) == 1 else None)

    unit = r"(day|week|month|year)s?"
    said = re.sub(rf"\bhow many {unit} (older|younger) (?:is|was) {who} than\b", r"how many \1s is \3 \2 than", said)
    if one := re.search(rf"\bhow many {unit} is {who} (older|younger) than {who}|\b{who} is m {unit} (older|younger) than {who}", said):
        measure, first, second = (one[1], one[2], one[4]) if one[1] else (one[6], one[5], one[8])
        start, end = of(first), of(second)
        if (one[3] or one[7]) == "younger":
            start, end = end, start
    elif one := re.search(rf"\bi am m {unit} old\b|\b(my|his|her|their|its) age in {unit}|\bage of {who} in {unit}|\bhow old (?:was|is|were) {who} in {unit}|\bhow many {unit} old (?:is|was) {who}|\bhow many {unit} had {who} been\b", said):
        measure = next(one[at] for at in (1, 3, 5, 7, 8, 10) if one[at])
        start = of(next((one[at] for at in (2, 4, 6, 9, 11) if one[at]), "i"))
        moment = re.search(rf"\bwhen {who} was ({_L}) old\b", said)
        on = re.search(rf"\bon ({_D})", said[one.start():])
        if moment and (born := of(moment[1])):
            length = question.at(moment[2]).length
            end = day_moved(born, length[0], length[1])
        else:
            end = question.at(on[1]).day if on else _now(question)
    else:
        return None
    if start is None or end is None or end < start:
        return None
    months = months_between(start, end)
    return str({"day": (end - start).days, "week": (end - start).days // 7, "month": months, "year": months // 12}[measure])


# ── so long before or after ──────────────────────────────────────────────


def _which_way(question: Question, mark: str) -> int:
    """1 where what is asked for lies after what is known by the length marked, -1 where before it, 0 where that is not told."""
    said = question.said
    if re.search(rf"{mark} (?:ago|before|earlier|prior|early|sooner)\b|\b(?:early|earlier) by {mark}", said):
        return -1
    if re.search(rf"{mark} (?:later|after|from (?:now|today|then)|hence)\b|\b(?:in|after) {mark}(?! (?:ago|before))|\bby {mark} (?:later|after)", said):
        return 1
    if re.search(rf"{mark} from (?:the )?(?:expiry|expiration|end|deadline)\b", said):
        return -1
    verbs = _verbs(next((one for one in re.split(r"(?<=[.?])\s+", said) if mark in one), said))
    if any(_is_an_act(one, "postpone", "delay", "extend") for one in verbs) or re.search(rf"{mark} (?:extension|delay)\b", said):
        return 1
    if "prepone" in verbs:
        return -1
    if re.search(rf"\b(?:moved|brought|pushed) (?:forward|ahead) by {mark}", said):
        return 1
    if re.search(rf"\btakes?|took\b.*{mark}", said) or any(_is_an_act(one, "last", "endure") for one in _verbs(_clause_of(said, mark))):
        # So long lies between a beginning and an end: which of them is known?
        known = next((one for one in re.split(r"(?<=[.?])\s+", said) if re.search(_D, one)), "")
        about = re.split(rf"\b(?:and|it) takes?\b|\band\b(?=[^.]*{mark})", known)[0]
        starts, stops = any(map(_begins, _verbs(about))), any(map(_ends, _verbs(about)))
        return 0 if starts == stops else 1 if starts else -1
    return 0


def _kept_yearly(question: Question) -> str | None:
    """ "In what year will they celebrate their 25th anniversary?" """
    found = re.search(r"\b(\d+)(?:st|nd|rd|th)? anniversary\b", question.said)
    days = [one.day for _, one in question.of("day")]
    if found is None or len(days) != 1 or days[0] is None or not re.search(r"\b(?:what|which) year\b", question.said):
        return None
    return str(days[0].year + (-1 if re.search(r"\bcelebrating\b.*\b(?:today|this year|now)\b", question.said) else 1) * int(found[1]))


def _moved(question: Question) -> str | None:
    """A day or a weekday so long before or after another."""
    lengths = question.of("length")
    known = [*question.of("day"), *question.of("weekday")]
    if len(lengths) != 1 or len(known) != 1 or question.of("clock") or re.search(r"\bevery <l", question.said):
        return None
    (which, length), (_, base) = lengths[0], known[0]
    months, days, seconds = length.length
    if seconds:
        return None
    way = _which_way(question, f"<l{which}>")
    told = _today(question)
    away = told[1] if told is not None else 0
    if not way:
        return None
    if base.kind == "weekday":
        return None if months or not re.search(r"\b(?:what|which) (?:day|weekday)\b", question.said) else WEEKDAYS[(base.weekday - away + way * days) % 7]
    if base.day is None:
        return NO_ANSWER
    came = day_moved(base.day - dt.timedelta(days=away), way * months, way * days)
    return str(came.year) if re.search(r"\b(?:what|which) year\b", question.said) else _said_like(question, came, base)


def _said_like(question: Question, day: dt.date, base: Spoken) -> str:
    """``day`` the way the question wants it: as its example is written, or as the days in it are."""
    shown = [one for one in times_in(question.how) if one.kind == "day" and one.like_it is not None]
    if shown and shown[0].like_it is not None:
        return shown[0].like_it(day)
    if re.search(r"\byyyy-mm-dd\b", question.how, re.IGNORECASE):
        return day.isoformat()
    return base.like_it(day) if base.like_it is not None else day.isoformat()


def _comes_round(question: Question) -> str | None:
    """ "Every 12 days ... The first was on ... When is the next?" """
    every = re.search(rf"\bevery ({_L})", question.said)
    days = question.of("day")
    if every is None or len(days) != 2 or not re.search(r"\bnext\b", question.said):
        return None
    now = _now(question)
    first = [one for _, one in days if one.day != now]
    months, count, seconds = question.at(every[1]).length
    if now is None or len(first) != 1 or first[0].day is None or first[0].day > now or seconds:
        return None
    return _said_like(question, next_time(first[0].day, months, count, now), first[0])


# ── how long it takes ────────────────────────────────────────────────────


def _lasting(question: Question) -> list[tuple[int, int]]:
    """The lengths under a day that are told, in seconds, with their places. "1:20:30" is one where it is no time of day."""
    lengths = [(at, one.length[2]) for at, one in question.of("length") if one.length[2] and not one.length[0] and not one.length[1]]
    return sorted([*lengths, *((at, one.seconds) for at, one in question.of("clock") if not one.marked)])


def _spelled(seconds: int | Fraction) -> str | None:
    try:
        return ", ".join(map(str, shown_as_clock(seconds)))
    except ValueError:
        return None


def _wants_a_time(question: Question) -> bool:
    """Whether what is asked for is a time: "how long" and "how many minutes" do, "how many miles" and "how fast" do not, nor does
    "at what speed"."""
    from core.cognition.which_of_the_kinds_it_is import one_of
    from core.language.what_a_word_names import first_sense_is_a
    from core.reasoning.worked_by_a_formula import named_in

    for sentence in re.split(r"(?<=[.?!])\s+", question.text):
        if sentence.endswith("?") and (what := named_in(sentence)) and first_sense_is_a(what, "rate", "distance"):
            return False

    for much, what in re.findall(r"\bhow (\w+)(?: (\w+))?", question.said):
        if much in ("many", "much"):
            if not (first_sense_is_a(what, "time", "time_unit", "time_period") or first_sense_is_a(one_of(what), "time_unit", "time_period")):
                return False
        elif much != "long":
            return False
    return True


def _taken_together(question: Question) -> str | None:
    """The mean of several lengths, and a length for more of the same at one pace."""
    held = _lasting(question)
    if not held or len(held) != len(question.times) or not _wants_a_time(question):
        return None
    if len(held) > 1:
        return _spelled(Fraction(sum(one for _, one in held), len(held))) if re.search(r"\b(?:average|mean)\b", question.said) else None
    if any(read_spoken_integer(word) not in (None, 1) for word in re.findall(r"(?<![<\w])[a-z]+(?![\w>])", question.said)):
        return None  # "three workers", "two and a half": a number is told that is not counted below
    (which, long), = held
    clauses = re.split(r"[,.?]\s+|\bif\b", re.sub(r"\b(?:location|part|step)\s+\d+", " ", question.said))
    counts = [(int(one) if one.isdigit() else 1, f"l{which}>" in clause or f"c{which}>" in clause) for clause in clauses for one in re.findall(r"(?<![<\w])(?:\d+|one)(?![\w>])", clause)]
    if len(counts) == 1 and not counts[0][1] and not re.search(r"\banother (?:\d+|one)\b", question.said):
        return _spelled(counts[0][0] * long)
    if len(counts) != 2 or counts[0][1] == counts[1][1]:
        return None
    done = next(many for many, beside in counts if beside)
    wanted = next(many for many, beside in counts if not beside)
    return _spelled(Fraction(long * wanted, done))


def _between_clocks(question: Question) -> str | None:
    """From when it started to when it ended, on the next day where that is the earlier hour."""
    clocks = question.of("clock")
    if len(clocks) != 2 or len(question.times) != 2 or not re.search(r"\bhow (?:long|much time)\b", question.said):
        return None
    ended = [at for at, _ in clocks if any(map(_ends, _verbs(_clause_of(question.said, f"<c{at}>"))))]
    if len(ended) != 1:
        return None
    start = next(one for at, one in clocks if at != ended[0])
    return _in_the_form_asked(question, (question.times[ended[0]].seconds - start.seconds) % DAY)


def _in_the_form_asked(question: Question, seconds: int) -> str | None:
    """A length as hours, minutes and seconds, in words where no form of answer is asked for."""
    if question.how or re.search(r"\bh+\b|\bformat\b|\banswer\b|\bseparated\b|hours, minutes", question.said):
        return _spelled(seconds)
    said = [f"{many} {unit}{'' if many == 1 else 's'}" for many, unit in zip(shown_as_clock(seconds), ("hour", "minute", "second"), strict=True) if many]
    return " and ".join(said) if len(said) < 3 else f"{said[0]}, {said[1]} and {said[2]}"


def _by_the_clock(question: Question) -> str | None:
    """The time so long after another, or before it: "leaves at 2:45 PM and the trip lasts 3 hours. When does it arrive?"."""
    clocks, lengths = question.of("clock"), [(at, one.length[2]) for at, one in question.of("length") if not one.length[0] and not one.length[1]]
    asked = next((one for one in reversed(re.split(r"(?<=[.?])\s+", question.said)) if one.endswith("?")), "")
    if len(clocks) != 1 or not lengths or len(clocks) + len(lengths) != len(question.times) or not re.search(r"\bwhat time\b|\bwhen\b|\b(?:latest|earliest|soonest)\b", asked):
        return None
    (at, clock), = clocks
    told = _verbs(_clause_of(question.said, f"<c{at}>"))
    begins, ends = any(map(_begins, told)), any(map(_ends, told))
    if not begins and re.search(rf"\b(?:be|get)\b[^.?]*<c{at}>", question.said):
        ends = True  # whoever has to be there at six has come by then
    wants_end, wants_start = any(map(_ends, _verbs(asked))), any(map(_begins, _verbs(asked)))
    if ends and not begins and re.search(r"\blatest\b", asked):
        wants_end, wants_start = False, True  # the latest one can get up, and still be there
    way = _which_way(question, f"<l{lengths[0][0]}>") if len(lengths) == 1 else 0
    if begins != ends and wants_end != wants_start:
        # From a beginning to an end the time goes on, and back from an end to a beginning.
        way = 0 if begins != wants_end else 1 if begins else -1
    if not way:
        return None
    came = (clock.seconds + way * sum(long for _, long in lengths)) % DAY
    hour, minute, second = shown_as_clock(came)
    tail = f":{second:02}" if second else ""
    if re.search(r"[ap]\.?m", question.text[slice(*clock.span)], re.IGNORECASE):
        return f"{hour % 12 or 12}:{minute:02}{tail} {'PM' if hour >= 12 else 'AM'}"
    # "7:05" is answered as it was said, and "07:05" too.
    return f"{hour:02}:{minute:02}{tail}" if re.match(r"0\d|1[3-9]|2\d", question.text[clock.span[0]:]) else f"{hour}:{minute:02}{tail}"


def _weekday_in_a_year_not_told(question: Question) -> str | None:
    """ "The store opened on Monday, May 1. What day of the week was May 13?": the same in every year, unless a leap day may lie between."""
    days = [(MONTHS.index(one["month"]) + 1, int(one["day"]), one.start()) for one in re.finditer(rf"\b(?P<month>{'|'.join(MONTHS)}) (?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?!,? \d{{4}})", question.said)]
    weekdays = question.of("weekday")
    if len(days) != 2 or len(weekdays) != 1 or len(question.times) != 1 or not re.search(r"\b(?:what|which) (?:day|weekday)\b", question.said):
        return None
    beside = [one for one in days if re.search(rf"<w{weekdays[0][0]}> ,? ?(?:the )?$|<w{weekdays[0][0]}> ,? ?(?:the )?", question.said[max(0, one[2] - 12):one[2]])]
    if len(beside) != 1:
        return None
    other = next(one for one in days if one != beside[0])
    apart = {(dt.date(year, *other[:2]) - dt.date(year, *beside[0][:2])).days % 7 for year in (2023, 2024)}
    return WEEKDAYS[(weekdays[0][1].weekday + apart.pop()) % 7].capitalize() if len(apart) == 1 else None


def _clause_of(said: str, mark: str) -> str:
    return next((one for one in re.split(r"[,.?]\s+|\band\b|\bif\b", said) if mark in one), said)


# ── what the clock says elsewhere ────────────────────────────────────────


def _elsewhere(question: Question) -> str | None:
    """A clock in one zone read in another, and how long a way takes from one to the other."""
    zones, clocks = question.of("zone"), question.of("clock")
    if len(zones) != 2 or not 1 <= len(clocks) <= 2 or len(zones) + len(clocks) != len(question.times):
        return None
    east = {at: one.seconds for at, one in zones}
    here = _zone_of_the_clock(question, clocks[0][0], [at for at, _ in zones])
    if here is None:
        return None
    there = next(at for at in east if at != here)
    first = clocks[0][1]
    if len(clocks) == 2 and clocks[1][1].marked:
        if not re.search(r"\b(?:duration|how long|time taken)\b", question.said):
            return None
        days, rest = divmod((clocks[1][1].seconds - east[there]) - (first.seconds - east[here]) + (0 if clocks[1][1].seconds - east[there] >= first.seconds - east[here] else DAY), DAY)
        return ", ".join(map(str, (days, *shown_as_clock(rest))))
    later = clocks[1][1].seconds if len(clocks) == 2 else 0
    if len(clocks) == 2 and not re.search(rf"<c{clocks[1][0]}> later\b", question.said):
        return None
    days, rest = divmod(first.seconds + later - east[here] + east[there], DAY)
    hour, minute, second = shown_as_clock(rest)
    shown = f"{hour:02}:{minute:02}" + (f":{second:02}" if second or any(one.whole for _, one in clocks) else "")
    return f"{f'{days:+d}' if days else 'same_day'}, {shown}"


def _zone_of_the_clock(question: Question, clock: int, zones: Sequence[int]) -> int | None:
    """Which zone a clock is told in: the one right after it, or that of the place it is said to be at."""
    said = question.said
    if beside := re.search(rf"<c{clock}> ,? ?<z(\d+)>", said):
        return int(beside[1])
    place = re.search(rf"()()<c{clock}> ?,? ([a-z])'s time", said) or re.search(rf"<c{clock}> ?,? in location ([a-z])\b()()|\blocation ([a-z])\b(?:(?! location ).)*? (?:is|at) <c{clock}>", said)
    if place is None:
        return None
    name = next(one for one in place.groups() if one)
    owns: dict[int, str] = {}
    for at in zones:
        before = said[:said.index(f"<z{at}>")]
        named = re.findall(r"\blocation ([a-z])\b|\bfor ([a-z]),", before)
        if named:
            owns[at] = named[-1][0] or named[-1][1]
    found = [at for at, one in owns.items() if one == name]
    return found[0] if len(found) == 1 and len(set(owns.values())) == 2 else None


# ── which weekday it can be ──────────────────────────────────────────────


def _hours_on(question: Question) -> str | None:
    """The day of the week so many hours after a moment of which the day is known, and perhaps the hour."""
    lengths, weekdays, clocks = question.of("length"), question.of("weekday"), question.of("clock")
    if len(lengths) != 1 or len(weekdays) != 1 or len(clocks) > 1 or question.of("day"):
        return None
    months, days, seconds = lengths[0][1].length
    if months or not seconds:
        return None
    if clocks:
        early, late = clocks[0][1].seconds, clocks[0][1].seconds + 1
    elif part := re.search(r"\b(before|after) (?:noon|midday)\b|\b(morning|afternoon)\b", question.said):
        early, late = (0, DAY // 2) if (part[1] or part[2]) in ("before", "morning") else (DAY // 2, DAY)
    else:
        early, late = 0, DAY
    way = -1 if re.search(rf"<l{lengths[0][0]}> (?:ago|before|earlier)", question.said) else 1
    found = sorted(WEEKDAYS[one] for one in days_of_the_week_after(weekdays[0][1].weekday, early, late, way * (days * DAY + seconds)))
    if re.search(r"\bdays? ?\(s\)|\bdays?s of\b|\bcould\b", question.said):
        return f"[{', '.join(found)}]"
    return found[0] if len(found) == 1 else NO_ANSWER


# ── who comes first ──────────────────────────────────────────────────────


def _moments(question: Question, said: str) -> list[tuple[dt.date | None, int]] | None:
    """Each time in a piece of text as a day and seconds, a clock belonging to the day before it."""
    out: list[tuple[dt.date | None, int]] = []
    for mark in re.findall(r"<[a-z]\d+>", said):
        one = question.at(mark)
        if one.kind == "day":
            if one.day is None:
                return None
            out.append((one.day, 0))
        elif one.kind == "clock":
            if out and out[-1][0] is not None and out[-1][1] == 0 and re.search(rf"<d\d+>\s*(?:at\s+)?{mark}", said):
                out[-1] = (out[-1][0], one.seconds)
            else:
                out.append((None, one.seconds))
        else:
            return None
    return out if len({day is None for day, _ in out}) == 1 else None


def _things_at(question: Question) -> tuple[dict[str, tuple[dt.date | None, int]], str] | None:
    """What is told to be at each time, by name, and the words that ask."""
    said = question.said
    if listed := re.search(r"(?:\bif )?((?:[a-z]+, )+(?:and )?[a-z]+) have their [a-z]+ at\b[^<]*?(?=(?:on|in|at)? ?<)(.*?) respectively\b[,.]?\s*(.*)$", said):
        names = [one for one in re.split(r",\s*(?:and\s+)?", listed[1]) if one]
        parts = [one for one in listed[2].split(";") if "<" in one]
        times = [_moments(question, one) for one in parts]
        if len(names) != len(times) or any(one is None or len(one) != 1 for one in times):
            return None
        return {name: one[0] for name, one in zip(names, times, strict=True) if one}, listed[3]
    found: dict[str, tuple[dt.date | None, int]] = {}
    asks = ""
    for sentence in re.split(r"(?<=[.?])\s+", said):
        if re.match(r"(?:please )?(?:arrange|order|sort|list|find|which|who|whose|put)\b", sentence):
            asks = sentence
        if asks or "<" not in sentence:
            continue
        plain = re.sub(r"^[a-z]+ (?:was|were|did|had)?\s*(?:also )?(?:did|was|were)?\s*(?:doing )?(?:some )?", "", sentence.rstrip("."))
        if both := re.fullmatch(r"([a-z -]+?) and ([a-z -]+?) (?=(?:on|at|in) <)(.*) respectively", plain):
            times = _moments(question, both[3])
            if times is None or len(times) != 2:
                return None
            found[both[1].strip()], found[both[2].strip()] = times
            continue
        for part in re.finditer(r"([a-z][a-z -]*?) (?=(?:on|at|in) <)((?:(?:on|at|in) )?<[a-z]\d+>(?: (?:at )?<c\d+>)?)", re.sub(r"\band (?=[a-z -]+ (?:on|at|in) <)", "; ", plain)):
            times = _moments(question, part[2])
            if times is None or len(times) != 1:
                return None
            found[part[1].strip()] = times[0]
    return (found, asks) if len(found) > 1 and asks else None


def _in_order(question: Question) -> str | None:
    """Things in the order they come, or those of them before or after a time, or the first or last."""
    told = _things_at(question)
    if told is None:
        return None
    things, asks = told
    if len({day is None for day, _ in things.values()}) != 1:
        return None
    key: Callable[[str], tuple[dt.date, int]] = lambda name: (things[name][0] or dt.date.min, things[name][1])  # noqa: E731
    if cut := re.search(r"\b(?:strictly )?(after|before) the cut[- ]?off\b[^<]*(<.*)$", asks):
        limits = _moments(question, cut[2])
        if limits is None or len(limits) != 1 or (limits[0][0] is None) != (next(iter(things.values()))[0] is None):
            return None
        limit = (limits[0][0] or dt.date.min, limits[0][1])
        return f"[{', '.join(sorted(name for name in things if (key(name) > limit if cut[1] == 'after' else key(name) < limit)))}]"
    if most := re.search(r"\b(?:is|was|are) (last|first|latest|earliest)\b", asks):
        best = (max if most[1] in ("last", "latest") else min)(map(key, things))
        return f"[{', '.join(sorted(name for name in things if key(name) == best))}]"
    way = re.search(r"\b(ascending|descending|chronological)\b", asks)
    if way is None or len(set(map(key, things))) != len(things):
        return None
    return f"[{', '.join(sorted(things, key=key, reverse=way[1] == 'descending'))}]"


@dataclass(frozen=True, slots=True)
class InTime:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def asked_in_time(text: str) -> InTime | None:
    """A request that is one question about time, or a row of them where each takes from the one before."""
    from core.cognition.one_answer_into_the_next import asked_in_a_row

    if (row := asked_in_a_row(text, answer_in_time)) is not None:
        return InTime(row.answers, row.how)
    if text.count("?") > 1 or len(text) > 3000 or re.search(r"\bquestion\s*1:", text, re.IGNORECASE) or (came := answer_in_time(text)) is None:
        return None
    start = len(text) - len(text.lstrip())
    return InTime((((start, len(text.rstrip())), came),), "It was worked out from the times that are told.")


# ── the one answer ───────────────────────────────────────────────────────

_WAYS = (_lived, _kept_yearly, _moved, _comes_round, _taken_together, _between_clocks, _by_the_clock, _weekday_in_a_year_not_told, _elsewhere, _hours_on, _in_order)


def answer_in_time(text: str) -> str | None:
    """What one question about time comes to, or None where it is not read or two ways of reading it differ."""
    question = _read(text)
    if not question.times or re.search(r"\bnot\b|n't\b", question.said):
        return None
    found = set()
    for way in _WAYS:
        try:
            came = way(question)
        except (ValueError, OverflowError, StopIteration):
            continue
        if came is not None:
            found.add(came)
    if len(found) != 1:
        return None
    said = found.pop()
    if said != NO_ANSWER:
        return said
    offered = re.search(r"\b(?:reply|answer|respond|say)(?: with)? \"?(unanswerable|unknown|none|not enough information)\b", f"{question.how} {question.text}", re.IGNORECASE)
    return offered[1].lower() if offered else None
