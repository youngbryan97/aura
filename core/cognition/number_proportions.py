"""Bind ordered values in a stated ratio to the shared proportion checker."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import Condition, State, Way, is_value, operation_named, tex_of
from core.reasoning.proportions import proportional_rows
from core.reasoning.tex_and_its_words import _split, ratio_coordinates

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


def stated_proportion(reader: _Reader, subjects: tuple[Any, ...], at: int, state: State) -> Iterator[Way]:
    """The nominal "ratio" gives each stated weight its declared position."""
    if not 2 <= len(subjects) <= 16 or not all(map(is_value, subjects)) or not reader.said(at, "in"):
        return
    head = at + 1 + int(reader.word(at + 1).tag == "DT")
    if operation_named(reader.word(head).lemma) != "ratio":
        return
    start = head + 1 + int(reader.said(head + 1, "of"))
    for weights, end, now in _weights(reader, start, state, len(subjects)):
        if not all(weight.is_number for weight in weights):
            continue
        try:
            yield Condition(proportional_rows(subjects, weights)), end, now
        except ValueError:
            continue


def _weights(reader: _Reader, at: int, state: State, width: int) -> Iterator[Way]:
    """Keep an ordered sequence of weights before compiling any equation."""
    word = reader.word(at)
    if word.tag == "MATH":
        tokens = _split(word.tex)
        parts, end = ratio_coordinates(tokens)
        if len(parts) > 1:
            if len(parts) == width and end == len(tokens):
                values = []
                for part in parts:
                    item = tex_of(" ".join(part), frozenset())
                    if (item is None or len(item.statements) != 1 or item.listed or item.in_degrees
                            or item.base or item.denominators or item.function_calls or not is_value(item.statements[0])):
                        return
                    values.append(item.statements[0])
                yield tuple(values), at + 1, state
            return

    def following(values: tuple[Any, ...], position: int, now: State) -> Iterator[Way]:
        if len(values) == width:
            yield values, position, now
            return
        if values and reader.word(position).low not in ("to", ":"):
            return
        start = position + int(bool(values))
        for number, end, after in reader.term(start, now):
            if is_value(number):
                yield from following((*values, number), end, after)

    yield from following((), at, state)
