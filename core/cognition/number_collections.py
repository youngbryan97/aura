"""Keep a named collection as a value with its own type and member scope."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from core.cognition.words_of_numbers import (
    NumberCollection,
    NumberSolutionSet,
    State,
    Way,
    is_a_collection,
    is_value,
    kind_named,
)
from core.reasoning.numbers_that_fit import Things

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


def declarations(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """Bind a name to a collection without binding it as a scalar variable."""
    import sympy as sp

    if reader.word(at + 1).low != "be":
        return
    name = reader.word(at).tex.strip()
    if not (len(name) == 1 and name.isascii() and name.isalpha()):
        return
    symbol = sp.Symbol(name)
    if (symbol in state.things or name in state.functions or symbol in state.collections
            or any(symbol in row.free_symbols for row in state.relations)):
        return
    head = at + 2
    head += int(reader.word(head).tag == "DT")
    noun = reader.word(head).lemma
    if not is_a_collection(noun):
        return
    member = head + 1
    explicit = reader.said(member, "of")

    def bind(now: State, members: object) -> State:
        collection = NumberCollection(members, noun == "set")
        return replace(now, collections={**now.collections, symbol: collection},
                       spoken=(*now.spoken, ("collection", (collection,))))

    # The existing reader knows list and set notation. Its output is a
    # collection even when it contains only one item.
    for values, end, now in reader._written_out(member, state):
        if all(map(is_value, values)):
            yield bind(now, values), end
    if not explicit:
        return
    for members, end, now in reader.value(member + 1, state):
        if isinstance(members, NumberSolutionSet) or isinstance(members, Things) and members.many is None:
            yield bind(now, members), end


def cardinalities(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    """Bind a count to a collection, preserving any restriction on its members."""
    if reader.word(at).lemma in ("cardinality", "size") and reader.said(at + 1, "of"):
        start = at + 2
    elif reader.word(at).tag == "NNS" and (kind_named(reader.word(at).lemma) in ("number", "integer")
            or reader.word(at).lemma in ("element", "member")):
        step = at + 1 + (2 if reader.said(at + 1, "are", "there") else 0)
        if reader.word(step).low not in ("in", "of"):
            return
        start = step + 1
    else:
        return
    for value, end, now in reader.value(start, state):
        if isinstance(value, NumberCollection):
            yield ("how many", value), end, now
