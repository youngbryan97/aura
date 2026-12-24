"""Reversible English cardinal notation for closed measurement grammars.

Only the observation readers may separate two numbers at a preposition or
conjunction. Their grammars must consume the separator, both operands and
the complete source. An isolated value or an action argument cannot do so.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.utils.english_cardinals import spoken_integer_spans


@dataclass(frozen=True, slots=True)
class MeasurementText:
    text: str
    boundaries: tuple[int, ...] = ()

    def original(self, offset: int) -> int:
        if not self.boundaries:
            return offset
        position = self.boundaries[offset]
        if position < 0:
            raise ValueError("A measurement cuts through a spoken number.")
        return position

    def span(self, interval: tuple[int, int]) -> tuple[int, int]:
        start, end = interval
        return self.original(start), self.original(end)


_ASSIGNMENT = re.compile(r"(?:\b(?:is|are|was|were)\b|[:=])\s*$", re.I)


def measurement_text(source: str, *, named: bool = False) -> MeasurementText:
    """Expose digits to a parser and retain every original token boundary."""
    if len(source) > 4096:
        return MeasurementText(source)
    readings = spoken_integer_spans(source, measurement_separators=True)
    if not readings:
        return MeasurementText(source)
    pieces = []
    boundaries = []
    pos = 0
    for start, end, number in readings:
        # A label such as "sensor one" remains a name. The complete
        # assignment grammar will check bracket placement and item type.
        if named and not (_ASSIGNMENT.search(source, 0, start) or source.rfind("[", 0, start) > source.rfind("]", 0, start)):
            continue
        # Never fuse an independent sign, a decimal or fraction with a word.
        if (start and source[start - 1] in "+-−/" or pos > 0 and source[pos:start] == "."
                or start >= 2 and source[start - 1] == "." and source[start - 2].isdigit()
                or source[end:end + 1] == "/" or re.match(r"\.\d", source[end:end + 2])):
            raise ValueError("The spoken integer has an ambiguous boundary.")
        written = str(number)
        pieces.extend((source[pos:start], written))
        boundaries.extend(range(pos, start))
        boundaries.append(start)
        boundaries.extend([-1] * (len(written) - 1))
        pos = end
    if not pos:
        return MeasurementText(source)
    pieces.append(source[pos:])
    boundaries.extend(range(pos, len(source) + 1))
    return MeasurementText("".join(pieces), tuple(boundaries))
