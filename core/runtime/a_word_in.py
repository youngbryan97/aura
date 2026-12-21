"""A word in while she acts: what somebody says to work of hers reaches what is acting for it, at its next step.

Work she was asked for is watched, spoken to, held, let go on and stopped at its bench (core/understanding/workbench.py).
Until 30 November 2026 nothing that acts on a page or a screen looked there. What was said to it while it acted was read
once the act had ended, and it could be neither held nor stopped.

What acts takes a word in before each step. Held, it waits here until it is let go on, and says as it waits that it is
held, so that no clock takes it for stuck. Stopped, it is told so, and ends with what it has done. What was said since it
last asked is its to go on with, where it can: what cannot use words leaves them for what comes after it. Nothing here
says what the words mean: that is for what is acting. Where it acts for no work, nothing can be said to it, and it goes
on.
"""
from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from core.runtime.still_getting_somewhere import it_got_somewhere

__all__ = ["AWord", "SpokenTo", "a_word_in", "spoken_to", "the_work_here"]

#: How often it is said of work that is held that it is, in seconds.
SAYS_IT_IS_HELD_S = 5.0


class SpokenTo(Protocol):
    """Work that somebody can speak to, hold, let go on and stop."""

    #: Whether it has no step of its own to stop at, and is ended where it is.
    ends_where_it_is: bool

    @property
    def stopped(self) -> bool: ...

    def heard(self) -> list[str]: ...

    async def until_let_go(self) -> None: ...


@dataclass(frozen=True)
class AWord:
    """What has come for work since it was last asked: what was said, and whether it was stopped."""

    said: tuple[str, ...] = ()
    stopped: bool = False

    def with_it(self, goal: str) -> str:
        """``goal`` as it stands once what was said is a part of it."""
        return "\n".join([goal, *(f"They have said since: {words}" for words in self.said)])


_FOR: contextvars.ContextVar[SpokenTo | None] = contextvars.ContextVar("aura_work_spoken_to", default=None)


@contextmanager
def spoken_to(work: SpokenTo) -> Iterator[None]:
    """What acts in here acts for ``work``."""
    token = _FOR.set(work)
    try:
        yield
    finally:
        _FOR.reset(token)


def the_work_here() -> SpokenTo | None:
    """The work that what runs here acts for, where it acts for any."""
    return _FOR.get()


async def a_word_in(*, hears: bool = True) -> AWord:
    """Wait while what this acts for is held, and then what has been said to it and whether it was stopped. What cannot
    use what is said asks without ``hears``, and leaves it."""
    work = _FOR.get()
    if work is None:
        return AWord()
    let_go = asyncio.ensure_future(work.until_let_go())
    try:
        while not (await asyncio.wait({let_go}, timeout=SAYS_IT_IS_HELD_S))[0]:
            it_got_somewhere("held by whoever it is for")
        await let_go
    finally:
        let_go.cancel()
    said = work.heard() if hears and not work.stopped else []
    return AWord(tuple(words for one in said if (words := " ".join(one.split()))), work.stopped)
