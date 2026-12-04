"""When a person who came to the machine has finished with it, so that work of hers on its screen goes on.

A person who takes the mouse while she is working on the screen has the screen while they use it, and she waits. A
moment's use is no reason to drop what she was doing. Bryan, 3 December 2026, after she left a game the moment he
touched the mouse: "My using the mouse/window for a sec isnt a reason to abandon an active task."

Nothing tells her that they have finished, only that the machine has gone quiet. A quiet shorter than the pauses they
took while still at it says nothing, so the longest pause seen is one bound. The other is how long they have been at it.
Someone who has used the machine for a minute is likelier still to be there after five quiet seconds than someone who
touched it once. Gott's delta-t argument (Nature, 1993) gives the length of a use seen so far as the even chance of how
much of it is still to come, so she waits for a quiet as long as their use was. The pauses are kept for the whole of
her task. A quiet she took for their leaving, and that they broke before she could act again, was a pause in their use
too, and it lengthens the next wait.

Nothing here knows what the work is or what the machine is: the reading of how long it has been quiet is given.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

__all__ = ["READS_EVERY_S", "TheirUse"]

#: How often the quiet is read while she waits: the resolution of every quiet measured here, not a length any wait is
#: held to.
READS_EVERY_S = 0.25


@dataclass
class TheirUse:
    """A person's use of the machine while one task of hers has its screen: the longest they went without touching it
    while still at it. One is kept for each task."""

    longest_pause_s: float = 0.0
    #: The quiet she last took for their leaving, until she acts again: broken before then, it was a pause.
    went_on_after_s: float | None = None

    def acted(self) -> None:
        """She acted on the screen after going on: the quiet she went on after held long enough for that."""
        self.went_on_after_s = None

    async def finished(self, quiet_for: Callable[[], float], *, until: float,
                       given_up: Callable[[], bool] | None = None, every_s: float = READS_EVERY_S,
                       clock: Callable[[], float] = time.monotonic,
                       sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> bool:
        """Wait while the person uses the machine. True once it has been quiet for as long as their use lasted and
        longer than any pause they took in it, False where ``given_up`` says the work is no longer to go on or the
        monotonic ``until`` passes first. ``quiet_for`` reads the seconds since a person last touched the machine."""
        if self.went_on_after_s is not None:
            # Back before she could act again: what she took for their leaving was a pause in their use.
            self.longest_pause_s = max(self.longest_pause_s, self.went_on_after_s)
            self.went_on_after_s = None
        quiet = quiet_for()
        began = clock() - quiet
        while clock() < until:
            if given_up is not None and given_up():
                return False
            now_quiet = quiet_for()
            if now_quiet < quiet:
                # Touched again: the quiet that ended was a pause in their use, at least as long as last read.
                self.longest_pause_s = max(self.longest_pause_s, quiet)
            quiet = now_quiet
            used_for = max(0.0, clock() - quiet - began)
            if quiet >= max(self.longest_pause_s, used_for, every_s):
                self.went_on_after_s = quiet
                return True
            await sleep(every_s)
        return False
