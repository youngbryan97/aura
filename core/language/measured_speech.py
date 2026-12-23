"""Recognize explicit repairs without silently deleting source material.

The returned text has the original character coordinates. Only an initial
discourse marker or a complete local numeral replacement can be masked.
These edits carry no permission to take an action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_OPENING = re.compile(r"\s*(?:(?:okay|ok|hey|well|um|uh|so|right)\b[\s,–—]+){1,3}", re.I)
_REPAIR = re.compile(
    r"(?<!\S)(?P<old>[+−-]?[0-9]{1,10})\s*(?:—|–|,|\.{3})\s*"
    r"(?:sorry,?\s+(?:I\s+meant\s+)?|I\s+mean[t]?\s+|make\s+that\s+)"
    r"(?P<new>[+−-]?[0-9]{1,10})(?=\s|[?.,;]|$)", re.I,
)


@dataclass(frozen=True, slots=True)
class AccountedSpeech:
    text: str
    # (start of replaced text, first kept character, end of replacement)
    repairs: tuple[tuple[int, int, int], ...]
    opening_end: int

    def evidence(self) -> dict:
        return {"opening_end": self.opening_end, "repairs": [list(span) for span in self.repairs]}


def measured_speech(text: str) -> AccountedSpeech:
    if not 0 < len(text) <= 4096:
        raise ValueError("This request exceeds the reading budget.")
    start = _OPENING.match(text)
    opening_end = start.end() if start else 0
    chars = list(text.replace("−", "-"))
    chars[:opening_end] = " " * opening_end
    repairs = []
    for correction in _REPAIR.finditer(text, opening_end):
        first, last = correction.span("old")
        replacement, end = correction.span("new")
        if len(repairs) >= 4 or text[end:end + 1] in {".", ","} and text[end + 1:end + 2].isdigit():
            raise ValueError("The replacement number has no clear boundary.")
        if text[first:last] == text[replacement:end]:
            raise ValueError("The repair must state a distinct replacement.")
        repairs.append((first, replacement, end))
        chars[first:replacement] = " " * (replacement - first)
    return AccountedSpeech("".join(chars), tuple(repairs), opening_end)
