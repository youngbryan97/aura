"""Where her hands are while she has turned aside from what they were on.

She can take something up in the middle of something else: look a thing up, think over how she goes about it, do a
thing of her own while a game waits for her (core/agency/in_the_middle_of_something.py). What she turned aside from may
hold her hands on the desktop, and it does not let go of them by waiting: the window, the place it was at, what it
last saw there are still its own. So whatever she takes up meanwhile is done with her hands still on it, and anything in
it that would use them on the desktop is told so and does not.

This is held per line of work (a context variable), not for the whole of her: work somebody asks of her while she has
turned aside runs in its own line, and is not refused for what another line is doing.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = ["on_what_she_turned_aside_from", "refused_while_turned_aside", "turned_aside_from"]

_ASIDE: ContextVar[str] = ContextVar("what her hands are on while she has turned aside from it", default="")


@contextmanager
def turned_aside_from(task: str) -> Iterator[None]:
    """Within it, her hands are on ``task``, which waits for her."""
    token = _ASIDE.set(task)
    try:
        yield
    finally:
        _ASIDE.reset(token)


def on_what_she_turned_aside_from() -> str:
    """What her hands are on, where she has turned aside from it in this line of work; "" where she has not."""
    return _ASIDE.get()


def refused_while_turned_aside() -> dict[str, object] | None:
    """What an act of her hands on the desktop answers where she has turned aside from what they are on; None where
    she has not, and the act goes ahead."""
    aside = _ASIDE.get()
    if not aside:
        return None
    return {"ok": False, "retryable": False,
            "error": f"Her hands are on {aside}, which waits for her: she turned aside from it, not away."}
