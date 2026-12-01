"""The time a situation gives her, and her share of it for the step in hand.

A task can come with an end: it must be done by then. A situation can show a clock: a game's, a timer's, a countdown on
a page. Either way the time left is shared among the steps she still expects to take, after what waiting on others and
handling each step have cost a step so far. A person given ten minutes for twenty questions does not spend five on the
first, and one who sees the timer reads it rather than guessing. Where an end and a clock both bind, the tighter is kept.

LIVE 30 November 2026 a game given fourteen minutes was played as if it had no limit, its turns a median 6.0 s and its
first 33 moves each way 820 s, and was stopped unfinished there with nothing of it kept.

Nothing here knows a game or an application: a clock is a time written as clocks write it, an end a moment, a step
whatever the task is made of.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = ["a_share_of_what_is_left", "clocks_shown", "seconds_written"]

#: A time as a clock writes it: minutes and seconds, with hours or tenths where it shows them.
_WRITTEN = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.(\d))?$")
#: The least share of a step: time to act at all.
LEAST_S = 0.2


def seconds_written(text: str) -> float | None:
    """The seconds a clock's text says, or None where the text is not a clock's."""
    found = _WRITTEN.match(str(text or "").strip())
    if found is None:
        return None
    hours, minutes, seconds, tenths = found.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(tenths or 0) / 10


def clocks_shown(regions: Iterable[Mapping[str, Any]]) -> list[tuple[float, float, float]]:
    """Every clock a reading of the screen shows: where it is (across, down) and the seconds it says."""
    shown = []
    for region in regions:
        seconds = seconds_written(region.get("text", ""))
        if seconds is not None:
            shown.append((float(region.get("center_x", region.get("x", 0.0)) or 0.0),
                          float(region.get("center_y", region.get("y", 0.0)) or 0.0), seconds))
    return shown


def a_share_of_what_is_left(left_s: float, steps_left: int, waits_s: Sequence[float] = (),
                            handling_s: Sequence[float] = ()) -> float | None:
    """Her share of ``left_s`` for this step: what is left, less what waiting on others (``waits_s``) and handling a
    step (``handling_s``) have each cost a step so far, for every step still to come, shared among them; at least
    ``LEAST_S``. None where what is left will not cover even the waiting and the handling: the end cannot be met
    however little she thinks, and holding her to it only takes what she needs to do the steps well. Held to such an
    end, a game she had never been told took no piece up to learn how it moves, and made 3 moves where she made 40."""
    steps = max(1, int(steps_left))
    waiting = statistics.median(waits_s) if waits_s else 0.0
    handling = statistics.median(handling_s) if handling_s else 0.0
    spare = float(left_s) - steps * (waiting + handling)
    if spare <= 0:
        return None
    return max(LEAST_S, spare / steps)
