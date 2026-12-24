"""Times of the day as people write them: "9:30 a.m.", "noon", "14:05", and "from 9 to 11:30pm", where the second says which half of the
day both are in.

A bare number is a time only where the words round it make it one ("from 9 to 10:30", "until 5"), and which half of the day it is in is
then not said.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

__all__ = ["DAY", "HALF", "Clock", "clock_words", "times_in"]

HALF, DAY = 12 * 60, 24 * 60
_NAMED = {"midnight": 0, "noon": HALF, "midday": HALF}
_ONE = r"(?:noon|midday|midnight|\d{1,2}(?:[:.]\d{2})?(?:\s*(?:[ap]\.\s?m\.?|[ap]m)\b)?(?:\s*o[’']clock)?)"
_TIME = re.compile(rf"(?<![\w.:$€£/-]){_ONE}(?![\w%:/]|\.\d)", re.IGNORECASE)
_READ = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?\s*(?:([ap])\.?\s?m\.?)?(\s*o[’']clock)?", re.IGNORECASE)
_RANGE = re.compile(r"\s*(?:to|until|till|and|through|-|–|—)\s*", re.IGNORECASE)
#: What a bare number has to stand after to be a time of the day, and what may follow it.
_BEFORE = re.compile(r"\b(?:from|between|at|after|before|until|till|by|since|past|around)\s+$", re.IGNORECASE)
_AFTER = re.compile(r"\s*(?:$|[,;:?!)]|\.(?!\d)|(?:and|or|but|for|on|with|in|at|when|while|then|every|today|tomorrow|to|until|till|there|if)\b)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Clock:
    """A time of the day: where it is written, how many minutes after midnight, and whether it says which half of the day it is in."""

    span: tuple[int, int]
    minute: int
    half_said: bool = True


def _read(text: str, span: tuple[int, int]) -> Clock | None:
    written = text[slice(*span)].lower()
    if written in _NAMED:
        return Clock(span, _NAMED[written])
    found = _READ.fullmatch(written)
    if found is None:
        return None
    hour, minute, half = int(found[1]), int(found[2] or 0), found[3]
    if minute > 59 or hour > (12 if half or found[4] else 24) or half and not hour:
        return None
    if half:
        return Clock(span, hour % 12 * 60 + minute + (HALF if half == "p" else 0))
    # Thirteen and later, and hours with a nought before them, are only written on a clock of twenty-four.
    whole_day = hour > 12 or found[2] is not None and found[1].startswith("0")
    return Clock(span, (hour * 60 + minute) % DAY, whole_day)


def times_in(text: str) -> list[Clock]:
    """Every time of the day in ``text``, in order. One that does not say its half of the day takes it from the other end of its range."""
    hits = [one.span() for one in _TIME.finditer(text)]
    # "a.m." at the end of a sentence keeps its own full stop and leaves none for the sentence, which is as people write it.
    found: list[Clock] = []
    for place, span in enumerate(hits):
        one = _read(text, span)
        if one is None:
            continue
        if text[slice(*span)].isdigit():
            joined = place and _RANGE.fullmatch(text[hits[place - 1][1]:span[0]]) and any(earlier.span == hits[place - 1] for earlier in found)
            leads = place + 1 < len(hits) and _RANGE.fullmatch(text[span[1]:hits[place + 1][0]])
            if not (_BEFORE.search(text[:span[0]]) or joined or leads and re.search(r"[ap]\.?\s?m|:", text[slice(*hits[place + 1])], re.IGNORECASE)) or not (leads or _AFTER.match(text, span[1])):
                continue
        found.append(one)
    if any(one.half_said and one.minute not in (0, HALF) for one in found) and not re.search(r"\d\s*[ap]\.?\s?m\b", text, re.IGNORECASE):
        # One time written on a clock of twenty-four hours, and none with a half of the day, puts all of them on it.
        return [replace(one, half_said=True) for one in found]
    for place in range(len(found) - 1):
        one, other = found[place], found[place + 1]
        if one.half_said == other.half_said or not _RANGE.fullmatch(text[one.span[1]:other.span[0]]):
            continue
        if other.half_said:
            same = one.minute % HALF + (HALF if other.minute >= HALF else 0)
            found[place] = replace(one, half_said=True, minute=same if same < other.minute else (same - HALF) % DAY)
        else:
            same = other.minute % HALF + (HALF if one.minute >= HALF else 0)
            found[place + 1] = replace(other, half_said=True, minute=same if same > one.minute else (same + HALF) % DAY)
    return found


def clock_words(minute: int, *, halves: bool = True) -> str:
    """A time as it is said: "9:30 a.m.", "noon", or "9:30" where the half of the day was never said."""
    if halves and minute in (0, HALF, DAY):
        return "noon" if minute == HALF else "midnight"
    hour, past = divmod(minute % DAY, 60)
    shown = f"{hour % 12 or 12}" + (f":{past:02d}" if past else "")
    return shown + (f" {'a' if hour < 12 else 'p'}.m." if halves else "")
