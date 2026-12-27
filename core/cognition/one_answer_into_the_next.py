"""Questions in a row where each takes numbers from the answer before: "Let the answer to Question1 be X. Question1: ... Let X' = X + 3. Use
it to solve Question2."

Each question is answered by itself, its answer is taken apart into the letters it is given, the letters are changed as told and put into the
next question. The last answer is the one that is asked for. One that cannot be answered leaves all that follow open.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from core.language.days_in_text import WEEKDAYS

__all__ = ["InARow", "asked_in_a_row"]

_NAMED = re.compile(r"\bLet the answer to Question\s*(\d+) be ([A-Z](?:\s*[-,/:]\s*[A-Z])*)\s*\.")
_CHANGED = re.compile(r"\b([A-Z]')\s*=\s*([A-Z])\s*([+-])\s*(\d+)")
_ON_A_DAY = re.compile(r"\b(?:let\s+)?([A-Z]') be the day of the week (\d+) days (after|before) ([A-Z])\b")
_USED = re.compile(r"\bUse (?:these values|this value|it|them) to (?:solve|answer) Question\s*\d+\s*\.")


@dataclass(frozen=True, slots=True)
class InARow:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def _taken(answer: str, letters: str) -> dict[str, int | str] | None:
    names = re.findall(r"[A-Z]", letters)
    if len(names) == 1 and answer.lower() in WEEKDAYS:
        return {names[0]: answer.lower()}
    values = re.findall(r"\d+", answer)
    return dict(zip(names, map(int, values), strict=True)) if len(values) == len(names) else None


def _changed(told: str, known: dict[str, int | str]) -> bool:
    """Work out the changed letters a piece of text gives. Whether every letter in it was known."""
    for one in _CHANGED.finditer(told):
        value = known.get(one[2])
        if not isinstance(value, int):
            return False
        known[one[1]] = value + (1 if one[3] == "+" else -1) * int(one[4])
    for one in _ON_A_DAY.finditer(told):
        value = known.get(one[4])
        if not isinstance(value, str):
            return False
        known[one[1]] = WEEKDAYS[(WEEKDAYS.index(value) + (1 if one[3] == "after" else -1) * int(one[2])) % 7]
    return True


def _put_in(question: str, known: dict[str, int | str]) -> str | None:
    def put(found: re.Match[str]) -> str:
        value = known.get(found[0])
        if value is None or isinstance(value, int) and value < 0:
            raise KeyError(found[0])
        # In a row of figures, as in a clock or a date, a number has two places.
        beside = question[found.end():found.end() + 1] in ":-/" or question[found.start() - 1:found.start()] in ":-/"
        return value.capitalize() if isinstance(value, str) else f"{value:02}" if beside else str(value)
    try:
        return re.sub(r"\b[A-Z]'(?!\w)", put, question)
    except KeyError:
        return None


def asked_in_a_row(text: str, answer: Callable[[str], str | None]) -> InARow | None:
    """The last answer of a row of questions, each answered by ``answer``."""
    starts = list(re.finditer(r"\bQuestion\s*(\d+):\s*", text))
    if len(starts) < 2 or [int(one[1]) for one in starts] != list(range(1, len(starts) + 1)):
        return None
    letters = {int(one[1]): one[2] for one in _NAMED.finditer(text)}
    known: dict[str, int | str] = {}
    said = ""
    for at, start in enumerate(starts):
        piece = text[start.end():starts[at + 1].start() if at + 1 < len(starts) else len(text)]
        first = min((one.start() for one in (_NAMED.search(piece), re.search(r"\bLet (?:[A-Z]' =|[A-Z]' be)", piece), _USED.search(piece)) if one is not None), default=len(piece))
        asked = _put_in(piece[:first], known)
        came = answer(asked) if asked is not None else None
        if came is None:
            return None
        said = came
        if at + 1 < len(starts):
            taken = _taken(came, letters.get(at + 1, ""))
            if taken is None:
                return None
            known |= taken
            if not _changed(piece[first:], known):
                return None
    return InARow((((starts[-1].start(), len(text.rstrip())), said),), f"The {len(starts)} questions were worked out one after another.")
