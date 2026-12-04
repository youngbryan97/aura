"""Recover the source of each output position across aligned examples."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


def positional_correspondences(
    transitions: Iterable[tuple[Sequence[Any], Sequence[Any]]],
) -> dict[int, tuple[int, ...]] | None:
    """Return determined widths, or None when evidence refutes pure addressing.

    A fixed source position must produce the observed output in every example
    at that width. Identical source columns leave a position ambiguous.
    Identical values within one example can still be distinguished by another.
    """
    inputs: dict[int, list[Sequence[Any]]] = defaultdict(list)
    outputs: dict[int, list[Sequence[Any]]] = defaultdict(list)
    for before, after in transitions:
        width = len(before)
        if width != len(after):
            return None
        if width:
            inputs[width].append(before)
            outputs[width].append(after)

    correspondences = {}
    try:
        for width, examples in inputs.items():
            sources: dict[tuple, list[int]] = defaultdict(list)
            for index, column in enumerate(zip(*examples, strict=True)):
                sources[tuple((type(value), value) for value in column)].append(index)
            possibilities = [
                sources.get(tuple((type(value), value) for value in column), [])
                for column in zip(*outputs[width], strict=True)
            ]
            if any(not options for options in possibilities):
                return None
            if all(len(options) == 1 for options in possibilities):
                correspondences[width] = tuple(options[0] for options in possibilities)
    except TypeError:
        # The addressing algebra compares atomic, hashable values.
        return None
    return correspondences
