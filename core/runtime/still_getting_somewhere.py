"""Whether the work running here is still getting somewhere.

A timeout answers "has this taken too long". The question worth asking about
long work is different: has it stopped. LIVE 2026-09-20, at 09:27: a game she
had been asked to play until the 2048 tile was killed an hour in —
"Task computer_use timed out" — while it was landing a move every two
seconds and had climbed 32, 64, 128, 256. Nothing was wrong with it except
the clock.

The waiter opens a progress scope before starting the task. The child
inherits it and can report progress to the active scopes that enclose it.
Closing a scope restores the caller's earlier context and prevents late
reports from children of finished work from extending another deadline.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

__all__ = [
    "a_place_to_report_it",
    "it_got_somewhere",
    "Progress",
    "when_it_last_got_somewhere",
]


@dataclass(slots=True)
class Progress:
    parent: Progress | None
    last: tuple[float, str] | None = None
    active: bool = True

    @property
    def note(self) -> str:
        return self.last[1] if self.last is not None else ""


_GETTING_SOMEWHERE: ContextVar[Progress | None] = ContextVar(
    "aura_still_getting_somewhere", default=None
)


@contextmanager
def a_place_to_report_it() -> Iterator[Progress]:
    """Open a clock for this work and revoke its reporting scope on exit."""
    slot = Progress(parent=_GETTING_SOMEWHERE.get())
    token = _GETTING_SOMEWHERE.set(slot)
    try:
        yield slot
    finally:
        slot.active = False
        _GETTING_SOMEWHERE.reset(token)


def it_got_somewhere(note: str = "") -> bool:
    """Say the work running here just moved. False where nobody is listening."""
    slot = _GETTING_SOMEWHERE.get()
    if slot is None or not slot.active:
        return False
    at = time.monotonic()
    text = " ".join(str(note).split())[:160] if note else ""
    while slot is not None and slot.active:
        previous = slot.last
        if previous is None or at >= previous[0]:
            slot.last = (at, text or slot.note)
        slot = slot.parent
    return True


def when_it_last_got_somewhere(slot: Progress | None) -> float:
    """How long ago, in seconds, that slot last heard anything. Infinite for never."""
    last = slot.last if slot is not None else None
    return max(0.0, time.monotonic() - last[0]) if last is not None else float("inf")
