"""Whole-message evidence for readers of small formal problems.

Splitting does not assign a role. Readers must consume every clause and
justify which distinct source field satisfies each required input.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import measured_speech

_END = re.compile(r"(?<!\d)\.|\.(?!\d)|[;?!\r\n]|\Z")


@dataclass(frozen=True, slots=True)
class Clause:
    words: str
    ending: str
    span: tuple[int, int]
    repairs: tuple[tuple[int, int, int], ...]


def formal_clauses(source: str, *, limit: int) -> tuple[Clause, ...]:
    """Keep source offsets across decimals, restarts and changed numbers."""
    try:
        speech = measured_speech(source)
    except ValueError:
        return ()
    if speech.opening_end and not source[:speech.opening_end].rstrip().endswith((",", "–", "—")):
        # An unpunctuated opener may instead be an operand or a name.
        return ()
    text = speech.text
    clauses = []
    start = speech.opening_end
    for boundary in _END.finditer(text):
        stop = boundary.start()
        raw = source[start:stop]
        if raw.strip():
            if len(clauses) >= limit:
                return ()
            span = (start + len(raw) - len(raw.lstrip()), start + len(raw.rstrip()))
            repairs = tuple(r for r in speech.repairs if start <= r[0] and r[2] <= stop)
            words = " ".join(text[start:stop].split())
            if not words:
                return ()
            clauses.append(Clause(words, boundary[0], span, repairs))
        elif boundary[0] not in {"", "\r", "\n"}:
            return ()
        start = boundary.end()
    return tuple(clauses)
