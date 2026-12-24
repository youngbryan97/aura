"""Preserve the order and source boundaries of explicitly enumerated operands."""

from __future__ import annotations

import re

from core.cognition.what_each_input_is import Held

# A comma inside 1,000 cannot license two operands. A conjunction can
# close a list. It cannot silently turn a range or alternative into one.
_SEPARATOR = re.compile(r"(?:[ \t]*,[ \t]+(?:and[ \t]+)?|[ \t]+and[ \t]+)", re.I)
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]{0,17})")


def coordinated_operands(text: str, literals: tuple[Held, ...]) -> tuple[Held, ...]:
    """Group contiguous values for a second complete reading against a list schema."""
    if not 2 <= len(literals) <= 64 or any(
        item.at is None or item.outside or item.reference or item.measure is not None for item in literals
    ):
        return literals
    grouped = []
    i = 0
    while i < len(literals):
        first = literals[i]
        end = i + 1
        closed = False
        while end < len(literals) and not closed and literals[end].sort == first.sort:
            between = text[literals[end - 1].at[1]:literals[end].at[0]]
            if not _SEPARATOR.fullmatch(between):
                break
            closed = "and" in between.casefold()
            end += 1
        if end == i + 1 or first.sort not in {"number", "quoted words"}:
            grouped.append(first)
            i += 1
            continue
        run = literals[i:end]
        if first.sort == "number":
            if not all(isinstance(value.value, str) and _INTEGER.fullmatch(value.value) for value in run):
                return literals
            items = [int(value.value) for value in run]
        else:
            items = [value.value for value in run]
        grouped.append(Held(items, "data", "data", "what was said", (first.at[0], run[-1].at[1])))
        i = end
    return tuple(grouped)
