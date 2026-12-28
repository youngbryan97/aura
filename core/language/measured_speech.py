"""Recognize explicit repairs without silently deleting source material.

The returned text has the original character coordinates. Only an initial
discourse marker or a complete local numeral replacement can be masked.
These edits carry no permission to take an action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_OPENING = re.compile(r"\s*(?:(?:okay|ok|hey|well|um|uh|so|right)\b[\s,–—]+){1,3}", re.I)


def _repair(number: str, following: str, *, preceding: str = r"(?<!\S)") -> re.Pattern[str]:
    return re.compile(
        rf"{preceding}(?P<old>{number})[ \t]*(?:—|–|,|\.{{3}})[ \t]*"
        r"(?:sorry,?[ \t]+(?:I[ \t]+meant[ \t]+)?|I[ \t]+mean[t]?[ \t]+|make[ \t]+that[ \t]+)"
        rf"(?P<new>{number})(?={following}|$)", re.I,
    )


_INTEGER = r"[+−-]?[0-9]{1,10}"
_EMBEDDED = _repair(_INTEGER, r"(?!\d)", preceding=r"(?<!\d)")
_REPAIR = _repair(_INTEGER, r"\s|[?.,;]")
_ASSIGNED_REPAIR = _repair(_INTEGER, r"\s|[?.,;]", preceding=r"(?:(?<!\S)|(?<=[:=]))")
_LIST_REPAIR = _repair(_INTEGER, r"\s|[?.,;\]]", preceding=r"(?:(?<!\S)|(?<=[\[,]))")
# Only a caller whose grammar consumes the entire unit may admit an
# attached suffix. Never split a scientific exponent, range or digit group.
_LENGTH_REPAIR = _repair(r"[0-9]{1,20}(?:\.[0-9]{1,20})?", r"\s|[?.,;]|[a-zµμ]{1,14}\b")


def contains_number_repair(text: str) -> bool:
    """Recognize a repair even beside delimiters, without permitting an edit there."""
    return _EMBEDDED.search(text) is not None


@dataclass(frozen=True, slots=True)
class AccountedSpeech:
    text: str
    # (start of replaced text, first kept character, end of replacement)
    repairs: tuple[tuple[int, int, int], ...]
    opening_end: int

    def evidence(self) -> dict:
        return {"opening_end": self.opening_end, "repairs": [list(span) for span in self.repairs]}


def measured_speech(
    text: str, *, punctuated_opening: bool = False, lengths: bool = False, lists: bool = False,
    assignments: bool = False,
) -> AccountedSpeech:
    if not 0 < len(text) <= 4096:
        raise ValueError("This request exceeds the reading budget.")
    start = _OPENING.match(text)
    opening_end = start.end() if start else 0
    if punctuated_opening and opening_end:
        # Keep a possible identifier such as Right in “Hey, Right has …”.
        separator = max(text.rfind(mark, 0, opening_end) for mark in ",–—")
        opening_end = separator + 1
    chars = list(text.replace("−", "-"))
    chars[:opening_end] = " " * opening_end
    repairs = []
    pattern = _LENGTH_REPAIR if lengths else _LIST_REPAIR if lists else _REPAIR
    if assignments:
        if lists or lengths:
            raise ValueError("Named integer assignments need a separate reading.")
        pattern = _ASSIGNED_REPAIR
    for correction in pattern.finditer(text, opening_end):
        first, last = correction.span("old")
        replacement, end = correction.span("new")
        if len(repairs) >= 4 or text[end:end + 1] in {".", ","} and text[end + 1:end + 2].isdigit():
            raise ValueError("The replacement number has no clear boundary.")
        if text[first:last] == text[replacement:end]:
            raise ValueError("The repair must state a distinct replacement.")
        repairs.append((first, replacement, end))
        chars[first:replacement] = " " * (replacement - first)
    return AccountedSpeech("".join(chars), tuple(repairs), opening_end)
