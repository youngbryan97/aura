"""What a call to the Mac's own libraries hands back is let go when the call is done.

Their results are often released "later": when the pool the calling thread has for them is emptied. A thread with a run
loop empties its pool each time round, and a thread of Python's has none, so what is put there stays until the thread
ends. LIVE 12 December 2026, 23 minutes after a start, her process held 165,656 readings of text in pictures of the
screen, none of them wanted any longer.
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

__all__ = ["let_go_when_done"]

P = ParamSpec("P")
R = TypeVar("R")


def let_go_when_done(call: Callable[P, R]) -> Callable[P, R]:
    """``call`` with a pool of its own, emptied as it returns. What it returns is to be Python's own, such as words and
    numbers read out of what the Mac gave: an object of the Mac's is let go with the rest."""

    @functools.wraps(call)
    def with_a_pool(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            import objc
        # not a failure: no Mac libraries on this machine, and nothing of theirs to let go.
        except ImportError:
            return call(*args, **kwargs)
        with objc.autorelease_pool():
            return call(*args, **kwargs)

    return with_a_pool
