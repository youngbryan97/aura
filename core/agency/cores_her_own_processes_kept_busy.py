"""How much of the machine's load is hers though not her own process's: work she gives to processes of its own.

She thinks with the cores nothing else is using, read off the machine's one-minute load average less her own share of it
(core/agency/playing_pieces_by_kind.py ``_cores_free``). Her own share was her own process's time alone. A lesson
gathered by eight processes (core/agency/lessons_in_processes_of_their_own.py) leaves most of eight in that average as it
ends, and the search after it would have taken them for somebody else's and thought with eight cores fewer.

The average forgets what it counted by the same share each second. So a core busy from one moment to another is still in
it, later, by the difference of two exponentials of how long ago each moment was, and when each piece of work began and
ended is all that need be kept.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass

from core.runtime.lockdep import checked_lock
from core.runtime.wall_clock import monotonic_time

__all__ = ["LOAD_SPAN_S", "keeping_busy", "of_the_load"]

#: The span the machine's load is averaged over, in seconds: its one-minute load average.
LOAD_SPAN_S = 60.0
#: Spans after which what is left of a core in the average is a thousandth of it.
FORGOTTEN_AFTER = 7.0


@dataclass
class _Busy:
    cores: int
    began: float
    ended: float | None = None


_KEPT_BUSY: list[_Busy] = []
_LOCK = checked_lock("agency.cores_her_own_processes_kept_busy")


@contextlib.contextmanager
def keeping_busy(cores: int) -> Iterator[None]:
    """While ``cores`` of the machine's are kept busy by processes of hers."""
    work = _Busy(max(0, int(cores)), monotonic_time())
    with _LOCK:
        _KEPT_BUSY.append(work)
    try:
        yield
    finally:
        work.ended = monotonic_time()


def of_the_load() -> float:
    """How many cores of the machine's one-minute load average are those her own processes kept busy."""
    now = monotonic_time()
    with _LOCK:
        _KEPT_BUSY[:] = [work for work in _KEPT_BUSY
                         if work.ended is None or now - work.ended < FORGOTTEN_AFTER * LOAD_SPAN_S]
        kept = list(_KEPT_BUSY)
    return sum(work.cores * (math.exp(-(now - (now if work.ended is None else work.ended)) / LOAD_SPAN_S)
                             - math.exp(-(now - work.began) / LOAD_SPAN_S)) for work in kept)
