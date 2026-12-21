"""Whether work somebody asked her for is under way: what she does for herself waits for it.

A build takes her model and her machine for minutes. LIVE 24 November 2026 a game she had been asked for was being written
while she practised another game between turns in the same process, and the writing fell from 26 tokens a second to 8.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["WORK_ORIGIN", "begun", "ended", "goes_on_in", "the_applications_it_goes_on_in", "under_way"]

WORK_ORIGIN = "work_asked_for"

_UNDER_WAY: set[str] = set()
#: The applications she is at work in, each by how many pieces of work are in it.
_IN: Counter[str] = Counter()


def begun(work_id: str) -> None:
    _UNDER_WAY.add(str(work_id))


def ended(work_id: str) -> None:
    _UNDER_WAY.discard(str(work_id))


def under_way() -> bool:
    return bool(_UNDER_WAY)


@contextmanager
def goes_on_in(application: str) -> Iterator[None]:
    """She is at work in ``application`` for the length of this block. What it does then answers what she does in it: a
    game's other side thinks for as long as she does."""
    name = " ".join(str(application or "").split()).casefold()
    if name:
        _IN[name] += 1
    try:
        yield
    finally:
        if name:
            _IN[name] -= 1
            if _IN[name] <= 0:
                del _IN[name]


def the_applications_it_goes_on_in() -> frozenset[str]:
    """The applications somebody's work is going on in, by name; none where no such work is under way."""
    return frozenset(_IN) if _UNDER_WAY else frozenset()
