"""She goes by two squares, over ice one square at a time, and comes to rest where something stops her: seldom a whole number of her steps on.
What she takes in of such a slide comes to an end."""
from __future__ import annotations

import signal

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.what_is_there import Act

WAYS = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}
COLOURS = {".": 0, "#": 5, "~": 3}
SHE = 8
PLACE = """
##########################
##########################
##......................##
##......................##
##......~~~~~~~~~~~##...##
##......~~~~~~~~~~~##...##
##.............##.......##
##.............##.......##
##......~~~~~~~~~~~~~...##
##......~~~~~~~~~~~~~...##
##......~~~~~~~~........##
##......~~~~~~~~........##
##......................##
##......................##
##......................##
##......................##
##......................##
##......................##
##########################
##########################
"""


class TookTooLong(BaseException):
    """Not one of the failures that a part of her is set right after."""


def _too_long(*_: object) -> None:
    raise TookTooLong


@pytest.fixture
def bell():
    before = signal.signal(signal.SIGALRM, _too_long)
    yield lambda seconds: signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, before)


def test_what_she_takes_in_of_it_comes_to_an_end(bell):
    base = np.array([[COLOURS[one] for one in row] for row in PLACE.split()])
    at = [2, 2]

    def part(down: int, across: int) -> np.ndarray:
        return base[down:down + 2, across:across + 2]

    def shown() -> np.ndarray:
        picture = base.copy()
        picture[at[0]:at[0] + 2, at[1]:at[1] + 2] = SHE
        return picture

    her, slid = WorldSeenInParts(keys=tuple(WAYS), presses=False), []
    her.see(shown(), 0)
    for key in "down down down up down down down up down up right right right up right".split():
        (down, across), was = WAYS[key], list(at)
        if (part(at[0] + 2 * down, at[1] + 2 * across) != COLOURS["#"]).all():
            at = [at[0] + 2 * down, at[1] + 2 * across]
            while (part(*at) == COLOURS["~"]).any() and (part(at[0] + down, at[1] + across) != COLOURS["#"]).all():
                at = [at[0] + down, at[1] + across]
        slid.append(abs(at[0] - was[0]) + abs(at[1] - was[1]))
        bell(30)
        her.acted(Act(key), shown(), 0, False)
        bell(0)
        assert (her.world.at[0], her.world.at[1]) == tuple(at)
    assert any(far > 2 and far % 2 for far in slid), "the world has to hold a slide that ends in part of a step"
