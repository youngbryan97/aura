"""How long a meeting can be at most, and how many such there are, from everybody's diary and what each of them allows or asks.

Each diary is a list of days with the times that are taken, or the only ones that are free. A sentence about a person is read for a measure of
time and what it is a measure of: how much of the meeting may be missed, how long it may be on some days, when it has to be over, how much
free time goes before it, what in the diary gives way. A part of it with no time in it ("she gets tired") is a reason and changes nothing; a part with a
time that is not understood leaves the whole of it open.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass

from core.language.days_in_text import WEEKDAYS
from core.reasoning.a_time_for_all import Diary, Span, longest_for_all

__all__ = ["LongestMeeting", "asked_for_the_longest"]


class _NotReadError(Exception):
    """A sentence with a time in it that nothing here followed."""


@dataclass(frozen=True, slots=True)
class LongestMeeting:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


_CLOCK = r"(\d{1,2})(?::(\d\d))?\s*(a\.?m\b\.?|p\.?m\b\.?)?"
_LONG = r"(\d+|an?|one|two|three|half an?)\s*(?:-\s*)?(minutes?|min|hours?|hrs?)\b"
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3}


def _clock(hour: str, minute: str | None, half: str | None, *, after: int = 0) -> int:
    """Minutes since midnight. "5" in a working day that starts at nine is five in the afternoon."""
    at = int(hour) * 60 + int(minute or 0)
    if half:
        at = at % 720 + (720 if half.lower().startswith("p") else 0)
    elif at < after and at + 720 < 24 * 60:
        at += 720
    if at > 24 * 60:
        raise _NotReadError(hour)
    return at


def _length(many: str, unit: str) -> int:
    each = 60 if unit.lower().startswith("h") else 1
    many = many.lower()
    return each // 2 if many.startswith("half") else each * (_NUMBERS.get(many) or int(many))


@functools.lru_cache(maxsize=512)
def _an_act(verb: str, *kinds: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb in kinds or an_act_of(verb, most=1, **dict.fromkeys(kinds, 0))


@functools.lru_cache(maxsize=512)
def _roots(clause: str) -> tuple[str, ...]:
    from core.language.english_grammar import parse

    return tuple(one.lemma_.lower() for one in parse(clause) or () if one.pos_ in ("VERB", "AUX"))


# ── the diaries ─────────────────────────────────────────────────────────


def _spans(said: str, opens: int, shuts: int) -> list[Span]:
    """ "from 9:00 to 9:30, anytime before 10:20, anytime after 13:20" """
    found = []
    for part in filter(None, (one.strip(" .") for one in re.split(r",\s*(?:and\s+)?|;|\s+and\s+", said))):
        if both := re.fullmatch(rf"(?:from\s+|between\s+)?{_CLOCK}\s*(?:to|until|till|-|–)\s*{_CLOCK}", part, re.IGNORECASE):
            found.append((_clock(both[1], both[2], both[3], after=opens), _clock(both[4], both[5], both[6], after=opens)))
        elif one := re.fullmatch(rf"(?:any\s?time\s+)?(before|until|till|after|from)\s+{_CLOCK}(?:\s+on)?", part, re.IGNORECASE):
            at = _clock(one[2], one[3], one[4], after=opens)
            found.append((opens, at) if one[1].lower() in ("before", "until", "till") else (at, shuts))
        elif re.fullmatch(r"(?:all|the whole|the entire)\s+day", part, re.IGNORECASE):
            found.append((opens, shuts))
        else:
            raise _NotReadError(part)
    if any(end < start for start, end in found):
        raise _NotReadError(said)
    return found


def _left(free: Sequence[Span], opens: int, shuts: int) -> list[Span]:
    """What is between the free times."""
    taken, reached = [], opens
    for start, end in sorted(free):
        if start > reached:
            taken.append((reached, start))
        reached = max(reached, end)
    return [*taken, (reached, shuts)] if reached < shuts else taken


def _a_day(line: str, opens: int, shuts: int) -> tuple[str, list[Span]] | None:
    """ "Monday: Booked at the following times: from 10:30 to 10:55" as what is taken on that day."""
    head = re.match(rf"\s*[-*•]?\s*({'|'.join(WEEKDAYS)})s?\s*:\s*(.*)$", line, re.IGNORECASE)
    if head is None:
        return None
    says, colon, times = head[2].rpartition(":") if not re.search(r":\s*(?:from|any|between|before|after|\d)", head[2]) else (*re.split(r":\s*(?=(?:from|any|between|before|after|all|\d))", head[2], maxsplit=1)[:1], ":", "")
    if colon and not times:
        times = re.split(r":\s*(?=(?:from|any|between|before|after|all|\d))", head[2], maxsplit=1)[1]
    words = (says if colon else head[2]).lower()
    free = bool(re.search(r"\b(?:free|available|open)\b", words))
    if free == bool(re.search(r"\b(?:booked|busy|taken|occupied|blocked|unavailable)\b", words)):
        raise _NotReadError(line)
    if not colon:
        if re.search(r"\d", words):
            raise _NotReadError(line)
        return head[1].lower(), [] if free else [(opens, shuts)]
    spans = _spans(times, opens, shuts)
    return head[1].lower(), _left(spans, opens, shuts) if free else spans


# ── what somebody allows or asks ─────────────────────────────────────────


@dataclass(slots=True)
class _Wish:
    """A sentence about one person, taken for its measures of time one after another."""

    said: str
    diary: Diary

    def take(self) -> None:
        said = re.sub(r"\((?:at most|up to|at least)\)", lambda one: one[0].strip("()"), self.said)
        clauses = [one for one in re.split(r"\s+(?:and|but|so)\s+(?=[a-z]+s\b(?!\s+(?:and|or)\b)|(?:the|their|her|his|they|she|he|we)\b)|;", said) if one.strip()]
        days = self._days(said)
        read = [self._one(clause, days) for clause in clauses]
        if not any(read):
            raise _NotReadError(self.said)

    @staticmethod
    def _days(said: str) -> frozenset[str]:
        return frozenset(day for day in WEEKDAYS if re.search(rf"\b{day}s?\b", said, re.IGNORECASE))

    def _one(self, clause: str, days: frozenset[str]) -> bool:
        """Whether the clause changed anything. A clause with a time in it has to."""
        plain = re.sub(r"\([^()]*\)", " ", clause)
        spans = list(re.finditer(rf"\bfrom\s+{_CLOCK}\s+(?:to|until|till)\s+{_CLOCK}", plain, re.IGNORECASE))
        lengths = list(re.finditer(rf"\b{_LONG}", plain, re.IGNORECASE))
        rest = re.sub(rf"\bfrom\s+{_CLOCK}\s+(?:to|until|till)\s+{_CLOCK}", " ", plain, flags=re.IGNORECASE)
        clocks = list(re.finditer(rf"\b(before|by|until|till|after|at|from)\s+{_CLOCK}(?!\s*(?:minutes?|hours?|min\b))", rest, re.IGNORECASE))
        if len(spans) + len(lengths) + len(clocks) != (1 if re.search(r"\d|\bhours?\b|\bminutes?\b", plain) else 0):
            raise _NotReadError(clause)
        if spans:
            return self._span(plain, spans[0], days)
        if lengths:
            return self._long(plain, lengths[0], days)
        return self._clocked(plain, clocks[0], days) if clocks else False

    def _span(self, said: str, found: re.Match[str], days: frozenset[str]) -> bool:
        opens = self.diary.day_starts
        start, end = _clock(found[1], found[2], found[3], after=opens), _clock(found[4], found[5], found[6], after=opens)
        if any(_an_act(verb, "clear", "cancel", "free", "reschedule") for verb in _roots(said)):
            def gives(day: str, span: Span) -> list[Span]:
                return [span] if days and day not in days else [(span[0], min(span[1], start)), (max(span[0], end), span[1])]
            self.diary.let_go.append(gives)
        elif any(_an_act(verb, "need", "require", "want", "take", "have") for verb in _roots(said)) and re.search(r"\b(?:break|lunch|rest|free|off|nap|appointment|errand)\b", said, re.IGNORECASE):
            taken = {day: list(spans) for day, spans in self.diary.taken.items()}
            for day in days or taken:
                taken.setdefault(day, []).append((start, end))
            self.diary.taken = taken
        else:
            raise _NotReadError(said)
        return True

    def _long(self, said: str, found: re.Match[str], days: frozenset[str]) -> bool:
        length = _length(found[1], found[2])
        after, before = said[found.end():], said[:found.start()]
        if apart := re.match(r"\s*(ahead of|behind|later than|earlier than)\b", after, re.IGNORECASE):
            self.diary.ahead += length if apart[1].lower() in ("ahead of", "later than") else -length
            return True
        most = bool(re.search(r"\b(?:at most|up to|no (?:longer|more) than|(?<!no )(?:shorter|less) than|a maximum of)\W*$", before, re.IGNORECASE) or re.match(r"\s*(?:long\s+)?or (?:less|shorter|under|fewer)\b", after, re.IGNORECASE))
        least = bool(re.search(r"\b(?:at least|no (?:shorter|less) than|(?<!no )(?:longer|more) than|a minimum of)\W*$", before, re.IGNORECASE) or re.match(r"\s*(?:long\s+)?or (?:more|longer|over)\b", after, re.IGNORECASE))
        if most == least:
            raise _NotReadError(said)
        verbs = _roots(said)
        if any(_an_act(verb, "miss", "skip") for verb in verbs) and most:
            where = re.search(r"\bthe (last|final|first|opening)\b", said, re.IGNORECASE)
            if where is None:
                self.diary.may_miss += length
            elif where[1].lower() in ("last", "final"):
                self.diary.may_miss_last = length
            else:
                self.diary.may_miss_first = length
        elif any(_an_act(verb, "clear", "cancel", "reschedule") for verb in verbs) and most:
            def gives(day: str, span: Span) -> list[Span]:
                return [span] if span[1] - span[0] > length or days and day not in days else []
            self.diary.let_go.append(gives)
        elif (side := re.search(r"\bfree (?:time )?(?:right |immediately )?(before|after) (?:the|a|any) meeting\b|\b(?:break|gap|rest) (before|after) (?:the|a|any) meeting\b", said, re.IGNORECASE)) and least:
            if (side[1] or side[2]).lower() == "before":
                self.diary.before = length
            else:
                self.diary.after = length
        elif re.search(r"\bmeetings?\b|\bthey\b|\bit\b", said, re.IGNORECASE) and re.match(r"\s*(?:long\b|or\b|$|[.,])", after, re.IGNORECASE):
            def held(day: str, start: int, end: int) -> bool:
                return bool(days) and day not in days or (end - start <= length if most else end - start >= length)
            self.diary.rules.append(held)
        else:
            raise _NotReadError(said)
        return True

    def _clocked(self, said: str, found: re.Match[str], days: frozenset[str]) -> bool:
        side, at = found[1].lower(), _clock(found[2], found[3], found[4], after=self.diary.day_starts)
        verbs = _roots(said)
        if side in ("until", "till") and any(_an_act(verb, "stay", "work", "remain") for verb in verbs):
            if days:
                raise _NotReadError(said)
            self.diary.until = max(at, self.diary.day_ends)
        elif side in ("at", "from") and any(_an_act(verb, "start", "come", "begin") for verb in verbs) and at < self.diary.day_starts:
            self.diary.from_ = at
        elif side in ("before", "by") and any(_an_act(verb, "end", "finish") for verb in verbs):
            self.diary.rules.append(lambda day, _, end: bool(days) and day not in days or end <= at)
        elif side == "after" and any(_an_act(verb, "start", "begin") for verb in verbs):
            self.diary.rules.append(lambda day, start, _: bool(days) and day not in days or start >= at)
        else:
            raise _NotReadError(said)
        return True


# ── the whole of it ─────────────────────────────────────────────────────


def _what_is_asked(asking: str) -> tuple[int, bool, str | None]:
    """How many minutes apart a meeting may start, whether the number of them is asked too, and what to say where there is none."""
    if not re.search(r"\blongest\s+(?:possible\s+)?meeting\b", asking, re.IGNORECASE):
        raise _NotReadError(asking)
    if re.search(r"\bstarts?\b[^.]*\bon the hour or (?:on )?(?:the )?half[- ]hour\b", asking, re.IGNORECASE):
        every = 30
    elif re.search(r"\bstarts?\b[^.]*\bon the hour\b", asking, re.IGNORECASE):
        every = 60
    elif found := re.search(rf"\bstarts?\b[^.]*\bevery {_LONG}", asking, re.IGNORECASE):
        every = _length(found[1], found[2])
    elif re.search(r"\bstarts?\b", asking, re.IGNORECASE):
        raise _NotReadError(asking)
    else:
        every = 5
    none = re.search(r"\bif X (?:is|=) 0,?\s*(?:then\s+)?(?:report|answer|say|write)\s+([^.]*)", asking, re.IGNORECASE)
    return every, bool(re.search(r"\bnumber of\b|\bhow many\b", asking, re.IGNORECASE)), none[1].strip(" \"'") if none else None


def asked_for_the_longest(text: str) -> LongestMeeting | None:
    """The length of the longest meeting everybody in ``text`` can be at, with the number of such meetings where that is asked."""
    if not re.search(r"\blongest\b", text, re.IGNORECASE) or not re.search(r"\bschedule\b", text, re.IGNORECASE):
        return None
    try:
        return _worked(text)
    except (_NotReadError, ValueError):
        return None


def _worked(text: str) -> LongestMeeting | None:
    hours = re.search(rf"^\s*(.*?)\s+work\s+from\s+{_CLOCK}\s+(?:to|until|till)\s+{_CLOCK}(.*)$", text, re.IGNORECASE | re.MULTILINE)
    asking = re.search(r"^.*\blongest\b.*$", text, re.IGNORECASE | re.MULTILINE)
    if hours is None or asking is None:
        return None
    opens = _clock(hours[2], hours[3], hours[4])
    shuts = _clock(hours[5], hours[6], hours[7], after=opens)
    names = [one.strip() for one in re.split(r",\s*(?:and\s+)?|\s+and\s+", hours[1]) if one.strip()]
    days = list(WEEKDAYS[:5]) if re.search(r"\bweekdays\b|\bMonday (?:to|through) Friday\b", hours[8], re.IGNORECASE) else []
    if len(names) < 2 or not days or not all(re.fullmatch(r"[A-Z][\w'-]*", name) for name in names):
        return None
    taken: dict[str, dict[str, list[Span]]] = {}
    wishes: list[tuple[str, str]] = []
    whose = None
    for line in text[hours.end():asking.start()].splitlines():
        if not line.strip():
            continue
        if (day := _a_day(line, opens, shuts)) is not None:
            if whose is None or day[0] in taken[whose] or day[0] not in days:
                raise _NotReadError(line)
            taken[whose][day[0]] = day[1]
        elif head := re.match(r"\s*(?:the\s+)?schedule\s+(?:for|of)\s+([A-Z][\w-]*)(?:'s)?\b.*:\s*$|\s*([A-Z][\w-]*)'s\s+schedule\b.*:\s*$", line, re.IGNORECASE):
            whose = head[1] or head[2]
            if whose not in names or whose in taken:
                raise _NotReadError(line)
            taken[whose] = {}
        else:
            who = re.match(r"\s*([A-Z][\w-]*)\s+(.*)$", line)
            if who is None or who[1] not in names:
                raise _NotReadError(line)
            wishes.append((who[1], who[2]))
    if set(taken) != set(names) or any(set(one) != set(days) for one in taken.values()):
        return None
    diaries = {name: Diary(opens, shuts, taken[name]) for name in names}
    for name, said in wishes:
        _Wish(said, diaries[name]).take()
    every, counted, none = _what_is_asked(asking[0])
    best, found = longest_for_all(list(diaries.values()), days, every)
    said = (none or ("0, 0" if counted else "0")) if not best else f"{best}, {len(found)}" if counted else str(best)
    first = f"{found[0][0].capitalize()} at {found[0][1] // 60}:{found[0][1] % 60:02}" if found else ""
    how = f"It can be {best} minutes long, for the first time on {first}." if best else "There is no time at which all of them can."
    return LongestMeeting(((asking.span(), said),), how)
