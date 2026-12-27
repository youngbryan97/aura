"""Of the ways of hers that take a whole request exactly, those made for what it tells go first.

Two of them may read the same words. "Fen is older than Dita. Who is oldest?" is a set of comparisons to one engine and a line of
people to a reader, and both come to the same. That is no question for her whole mind, which would find nothing between them and leave
it open. An engine that has the request in a form of its own goes before a reader of words, and both go before one that reads any
question of a whole field. Between two of a kind her mind chooses, and every way that does not take the request exactly stays beside them.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar


class _Way(Protocol):
    @property
    def exact_input(self) -> bool: ...

    @property
    def input_form(self) -> Any: ...

    @property
    def of_a_whole_field(self) -> bool: ...


W = TypeVar("W", bound=_Way)


def _how_near(way: _Way) -> int:
    """How nearly ``way`` is made for the request: 0 for a form of its own, 1 for a reader of words, 2 for a whole field."""
    if way.of_a_whole_field:
        return 2
    return 0 if way.input_form is not None else 1


def made_for_it(ways: Sequence[W]) -> list[W]:
    """``ways`` without those that take the request exactly and stand behind another that does."""
    nearest = min((_how_near(way) for way in ways if way.exact_input), default=0)
    return [way for way in ways if not way.exact_input or _how_near(way) == nearest]
