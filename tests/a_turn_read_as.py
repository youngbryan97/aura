"""Hold a reading for a turn in a test, as her model's states would have given it."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from core.runtime import what_this_turn_asks as reading
from core.self import how_she_does_it as how


@contextmanager
def read_as(said: str, effect: str = "talk", *, asks_whether_she_can: tuple[str, ...] = ()) -> Iterator[str]:
    """``said`` read as asking for ``effect``, or as asking whether she can do what these skills do."""
    reading.hold(reading.Asked(said, effect, "talk" if effect == "talk" else "act", 0.9, 0.9, {effect: 0.9}))
    how.hold_ways([how.CAN + name for name in asks_whether_she_can])
    try:
        yield said
    finally:
        reading.clear()
        how.hold_ways(None)
