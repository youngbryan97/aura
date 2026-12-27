"""An order nobody states, worked out from things that stand in it: shown "little brown jug" and "brown clay jug", little comes before clay.

Each example is a row of sorts. What stands before what in any of them is so for all, and what follows from two such facts is so too. A row
is in order where everything in it is known to stand as it does, and out of order where one pair of it is known to stand the other way.
Where the examples say too little of a row, it is left open.
"""
from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field

__all__ = ["Order"]


@dataclass(slots=True)
class Order:
    """``after`` holds, for each sort, those known to come after it."""

    after: dict[Hashable, set[Hashable]] = field(default_factory=dict)

    @classmethod
    def shown_by(cls, rows: Iterable[Sequence[Hashable]]) -> Order | None:
        """The order ``rows`` stand in; None where they stand in none, one row saying the opposite of another."""
        after: dict[Hashable, set[Hashable]] = {}
        for row in rows:
            for one in row:
                after.setdefault(one, set())
            for one, other in itertools.combinations(row, 2):
                if one != other:
                    after[one].add(other)
        for through in after:
            for one in after.values():
                if through in one:
                    one |= after[through]
        return None if any(one in later for one, later in after.items()) else cls(after)

    def keeps(self, row: Sequence[Hashable]) -> bool | None:
        """Whether ``row`` stands in this order; None where that is not known."""
        pairs = [(one, other) for one, other in itertools.combinations(row, 2) if one != other]
        if any(one in self.after.get(other, ()) for one, other in pairs):
            return False
        return True if all(other in self.after.get(one, ()) for one, other in pairs) else None

