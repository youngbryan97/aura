"""How much room a timed look at a game is given to keep what it finds.

Her compiled search keeps every position it looks into, so that one met again by another road is not looked into
again (rust_extensions/aura_board_search, Table). Its room was 64 MB whatever the look: four million places, where a
look of a minute on a dozen threads goes through 400 to 700 million positions, and each place was written over a
hundred times before the look was done. MEASURED 12 December 2026 on one board to the same depth, fifty million
positions looked at: 56.0 s where the places were written over a hundred times, 27.7 s at a dozen times, 20.6 s at
once or twice.

The room is read off what her last looks did: how many positions a thread goes through in a second and keeps, and how
long this look is. It is given as far as the machine has memory to spare by the rule her optional work keeps to
(core/runtime/optional_compute.py), and let go when the game is left."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("Aura.RoomForALook")

__all__ = ["let_go", "megabytes_for", "noted"]

MEGABYTE = 1024 * 1024
#: Bytes a place in the table takes: a word of key and one of what is known.
PLACE = 16
#: What her search is given where nothing is known of her pace, or the machine has nothing to spare.
LEAST = 64

#: Positions kept in a second by one thread, as her last timed look went.
_KEPT_A_SECOND = 0.0


def noted(nodes: int, past_the_horizon: int, ms: int, threads: int) -> None:
    """What a timed look did: the positions it went through, those of them past its horizon (which are not kept), and
    the time and threads it had."""
    global _KEPT_A_SECOND
    if ms > 0 and nodes > past_the_horizon:
        _KEPT_A_SECOND = 1000.0 * (nodes - past_the_horizon) / ms / max(1, threads)


def megabytes_for(seconds: float, threads: int, *, observer: Any = None) -> int:
    """Room for what a look of ``seconds`` on ``threads`` threads will keep, in doublings of the least: halved for as
    long as the machine has not that much to spare."""
    from core.runtime.optional_compute import optional_headroom_reason

    wanted, room = _KEPT_A_SECOND * max(0.0, seconds) * max(1, threads) * PLACE / MEGABYTE, LEAST
    while room < wanted:
        room *= 2
    reserve = 2 * 1024 * MEGABYTE
    while room > LEAST and optional_headroom_reason(required_bytes=reserve + room * MEGABYTE, observer=observer):
        room //= 2
    return room


def let_go() -> None:
    """The game is left: what her looks kept of it is let go with it."""
    try:
        import aura_board_search

        aura_board_search.let_go_of_the_table()
    # not a failure: a build of the compiled search from before it could be asked keeps its least room.
    except (ImportError, AttributeError):
        logger.debug("the compiled search has no table to let go of")
