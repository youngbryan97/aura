"""How much room a timed look at a game is given to keep what it finds.

Her compiled search keeps every position it looks into, so that one met again by another road is not looked into
again (rust_extensions/aura_board_search, Table). Its room was 64 MB whatever the look: four million places, where a
look of a minute on a dozen threads goes through 400 to 700 million positions, and each place was written over a
hundred times before the look was done. MEASURED 12 December 2026 on one board to the same depth, fifty million
positions looked at: 56.0 s where the places were written over a hundred times, 27.7 s at a dozen times, 20.6 s at
once or twice.

The room is read off what her last looks did: how many positions a thread goes through in a second and keeps, and how
long this look is. How many is kept with what she has learned (``kept``), so her first look of a day knows it too. LIVE
21 December 2026 it was forgotten with each restart: her opening look of a game, 73 s over 700 million positions, had
64 MB, and every look after it 4 to 8 GB. It is given as far as the machine has memory to spare by the rule her optional work keeps to
(core/runtime/optional_compute.py), never more than it leaves, and let go when the game is left."""
from __future__ import annotations

import json
import logging
import math
from typing import Any

logger = logging.getLogger("Aura.RoomForALook")

__all__ = ["kept", "let_go", "megabytes_for", "noted"]

MEGABYTE = 1024 * 1024
#: Bytes a place in the table takes: a word of key and one of what is known.
PLACE = 16
#: What her search is given where nothing is known of her pace, or the machine has nothing to spare.
LEAST = 64

#: Positions kept in a second by one thread, as her last timed look went; None until it is read back.
_KEPT_A_SECOND: float | None = None
#: Where it is kept across restarts.
_KEPT_FOR, _KEPT_AS = "her own searches", "positions-kept-a-second"


def _kept_a_second() -> float:
    """Her pace: as her last look went, else as it was kept; 0.0 where she has never looked."""
    global _KEPT_A_SECOND
    if _KEPT_A_SECOND is None:
        _KEPT_A_SECOND = 0.0
        try:
            from core.runtime.what_she_learned import recall_beside

            pace = float(json.loads(recall_beside(_KEPT_FOR, _KEPT_AS) or b"0"))
            _KEPT_A_SECOND = pace if math.isfinite(pace) and pace > 0 else 0.0
        # not a failure: a pace that cannot be read back is measured again by her next look.
        except (OSError, TypeError, ValueError, KeyError) as why:
            logger.info("how fast she looks was not read back (%s)", why)
    return _KEPT_A_SECOND


def kept() -> None:
    """Her pace, kept with what she has learned. Called where a game of hers is kept, off the event loop."""
    if not _KEPT_A_SECOND:
        return
    try:
        from core.runtime.what_she_learned import remember_beside

        remember_beside(_KEPT_FOR, _KEPT_AS, json.dumps(round(_KEPT_A_SECOND, 1)).encode())
    # not a failure: a pace not kept is measured again by her next look.
    except OSError as why:
        logger.info("how fast she looks was not kept (%s)", why)


def noted(nodes: int, past_the_horizon: int, ms: int, threads: int) -> None:
    """What a timed look did: the positions it went through, those of them past its horizon (which are not kept), and
    the time and threads it had."""
    global _KEPT_A_SECOND
    if ms > 0 and nodes > past_the_horizon:
        _KEPT_A_SECOND = 1000.0 * (nodes - past_the_horizon) / ms / max(1, threads)


def held() -> int:
    """How many megabytes the table kept from her last look takes."""
    try:
        import aura_board_search

        return int(aura_board_search.room_of_the_table())
    # not a failure: a build of the compiled search from before it could be asked keeps what it has, and says nothing.
    except (ImportError, AttributeError):
        return 0


def megabytes_for(seconds: float, threads: int, *, observer: Any = None) -> int:
    """Room for what a look of ``seconds`` on ``threads`` threads will keep, in doublings of the least, and no less than
    the table kept from her last look has (``held``): halved for as long as it would take more than it leaves over what
    the host must keep free for her (core/runtime/optional_compute.py, the_hosts_floor_gb).

    Until 13 December 2026 the table kept was never made smaller, whatever this said. In a game that day her looks went
    through as little as a hundredth of their usual positions, with as many cores at work, for five to ten turns after
    each time her language model had come back beside it. That a table the host had to squeeze was why is likely and not
    shown: each look now says how many pages it waited for (core/agency/searching_by_kind.py, ``_used_so_far``).

    What it leaves is for what else of hers comes back while she looks, a model let go among it. LIVE 13 December 2026
    an ending of a few pieces, where a look goes through most, was given 16 GB with 2 left to everything else: her
    process tree stood at 54 GB, 13 over the count at which her watchdog ends her where the host has not its floor
    free. MEASURED the day before (above), a place written over a dozen times in place of twice costs a look a third
    more time, so half the room costs it about a tenth."""
    from core.runtime.optional_compute import optional_headroom_reason, the_hosts_floor_gb
    from core.runtime.resource_observation import get_resource_observer

    has = held()
    wanted, room = max(_kept_a_second() * max(0.0, seconds) * max(1, threads) * PLACE / MEGABYTE, has), LEAST
    while room < wanted:
        room *= 2
    observer = observer or get_resource_observer()
    try:
        host_gb = float(observer.memory(include_process_tree=False).total_bytes) / 1024**3
    # not a failure: a host whose memory cannot be read gives nothing to spare, by the rule below
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
        return LEAST
    floor = int(the_hosts_floor_gb(host_gb) * 1024 * MEGABYTE)
    while room > LEAST and optional_headroom_reason(required_bytes=floor + 2 * room * MEGABYTE, observer=observer,
                                                    held_bytes=has * MEGABYTE):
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
