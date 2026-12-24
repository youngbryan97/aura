"""Bind whole-number readings in a speaker's repeated phrase to the observed roles."""

from __future__ import annotations

import re

from core.language.quantity_relations import require_point_observations
from core.learning.paired_wording import learn_wording
from core.learning.prose_observations import _INTEGER

_NUMBERS = re.compile(rf"(?<!\S){_INTEGER}(?=\s|,|$)")
_WORDS = re.compile(r"(?:[^\W\d_]|[ ,]|(?<=[^\W\d_])[-'’](?=[^\W\d_]))+")


def phrase_slots(text: str) -> tuple[tuple[str, ...], dict[str, tuple[int, int]]]:
    """Preserve the location of each value and the entire intervening wording."""
    if len(text) > 240 or not text.isprintable():
        raise ValueError("An observation needs a short complete phrase.")
    numbers = tuple(_NUMBERS.finditer(text))
    if len(numbers) < 2:
        raise ValueError("The phrase needs both the inputs and the result.")
    pieces = []
    cursor = 0
    for match in numbers:
        pieces.append(text[cursor:match.start()])
        cursor = match.end()
    pieces.append(text[cursor:])
    if (not any(c.isalpha() for c in text)
            or any(s and not _WORDS.fullmatch(s) for s in pieces)):
        raise ValueError("Unexpected material between the readings.")
    return tuple(pieces), {str(i): m.span() for i, m in enumerate(numbers, 1)}


def write_phrase(parts: tuple[str, ...], values: tuple[str, ...]) -> str:
    return parts[0] + "".join(v + part for v, part in zip(values, parts[1:], strict=True))


def phrase_mapping(
    roles: tuple[str, ...], parts: tuple[str, ...], pairs: list[tuple[tuple[int, ...], tuple[int, ...]]],
) -> tuple[tuple[str, str], ...]:
    """Relearn the wording from support only. Preserve the last paired event as a check."""
    if len(parts) != len(roles) + 1 or not all(isinstance(s, str) for s in parts):
        raise ValueError("The number of reading positions changed.")
    witnesses = []
    for full, compact in pairs:
        text = write_phrase(parts, tuple(map(str, compact)))
        measured, spans = phrase_slots(text)
        require_point_observations(text)
        if parts != measured or tuple(int(text[a:b]) for a, b in spans.values()) != compact:
            raise ValueError("The wording did not reproduce its readings.")
        # A sign is part of the measured value, even when absent in other rows.
        quoted = write_phrase(parts, tuple(f'"{v}"' for v in compact))
        witnesses.append((tuple(map(str, full)), quoted))
    frame = learn_wording(roles, witnesses)
    return tuple((str(i), role) for i, (_, role, _) in enumerate(frame.bindings, 1))
