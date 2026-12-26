"""When a process began, as the kernel wrote it down, whatever has happened to the clock since.

A process is known by its number and the moment it began, so that a number used again is not taken for the process that had
it first. psutil 7 moves that moment. It keeps the time the machine started, in whole seconds, from when it was imported, and
where the machine's start now reads a second or more away from that, it adds the difference to every process it is asked about.

LIVE 25 December 2026: at 17:09 the Mac put its clock forward by 0.07 s. Its start had read 34.94 s past the minute and now
read 35.01, a whole second more to psutil, so every process seemed to have begun a second later than was written down for it.
At 19:28 she looked at who held her model lanes, took her own process for one that had ended, dropped all six of its places,
and shut herself down in the middle of an answer.
"""

from __future__ import annotations

import sys
from typing import Any

__all__ = ["when_it_began"]

#: Where the kernel keeps the moment itself. Linux keeps ticks since it started, so there psutil's own sum is the only date.
_THE_KERNEL_KEEPS_THE_MOMENT = sys.platform == "darwin" or "bsd" in sys.platform


def when_it_began(process: Any) -> float:
    """The moment ``process`` (a ``psutil.Process``) began, in seconds since 1970. It reads the same for as long as the
    process runs, and in every process that asks."""
    kept = getattr(process, "_proc", None) if _THE_KERNEL_KEEPS_THE_MOMENT else None
    if kept is not None:
        try:
            return float(kept.create_time(monotonic=True))
        # not a failure: a psutil from before 7.1 takes no such word, and never moved the moment.
        except TypeError:
            return float(kept.create_time())
    return float(process.create_time())
