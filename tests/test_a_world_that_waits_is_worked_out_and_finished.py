"""A drawn world that stands still until she acts, and that nobody has explained, is worked out and finished.

LIVE 2026-12-24: at five such games her player for moving pages finished no stage of any. It waited for a still page to move,
timed its keys to it, and kept nothing of what a key had done. Each of the small worlds here has one kind of thing to be found
out: what a key does, what lets her in, what can be pushed or carried, what is dealt out by a press, what somebody else does.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from tests.fixtures.more_worlds_that_wait import MORE
from tests.fixtures.somebody_else_at_work import HandedOn
from tests.fixtures.still_more_worlds_that_wait import STILL_MORE
from tests.fixtures.worlds_that_wait import WORLDS
from tests.fixtures.yet_more_worlds_that_wait import YET_MORE

pytestmark = pytest.mark.unit

ALL = {**WORLDS, **MORE, **YET_MORE, **STILL_MORE, "handed on": HandedOn}
#: More acts than any of them has taken her, by a third.
MOST = 260


def _played(world, her, most=MOST):
    """The world played until it is won, nothing is left to try or the acts are used up, and the acts each stage ended at."""
    ends = []
    her.see(world.draw(), 0)
    while not world.won and world.acts < most:
        act = her.next()
        if act is None:
            break
        was = world.stage
        world.act(act.key, act.at)
        if world.stage != was:
            ends.append(world.acts)
        if world.won:
            break
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return ends


@pytest.mark.parametrize("name", list(ALL))
def test_every_stage_is_finished(name):
    world = ALL[name]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    ends = _played(world, her)
    assert len(ends) == len(world.maps), f"{len(ends)} of {len(world.maps)} at {ends}, last for: {her.why}"


@pytest.mark.parametrize("name", ["maze", "push", "carry", "gather", "order"])
def test_what_was_found_out_in_one_stage_is_not_found_out_again(name):
    """A stage is quicker for having played the one before it: the same map, met first and met with its rules known."""
    world = ALL[name]()
    twice = type(name, (type(world),), {"maps": (world.maps[0], world.maps[0])})()
    first, second = _played(twice, WorldSeenInParts(keys=twice.keys, presses=twice.presses))
    assert second - first <= first, (first, second)


def test_the_colours_are_nothing_to_go_by():
    """Every colour changed for another, it is played act for act the same."""
    other = np.array([3, 7, 1, 9, 12, 0, 15, 2, 14, 5, 4, 13, 10, 6, 11, 8], np.int16)

    def acts(dealt):
        world, her, done = ALL["push"](), None, []
        her = WorldSeenInParts(keys=world.keys, presses=world.presses)
        her.see(dealt[world.draw()], 0)
        while not world.won and world.acts < MOST:
            act = her.next()
            world.act(act.key, act.at)
            done.append((act.key, act.at))
            if not world.won:
                her.acted(act, dealt[world.draw()], world.stage, world.over)
        return done

    assert acts(np.arange(16, dtype=np.int16)) == acts(other)


def test_nothing_is_done_twice_before_all_of_it_has_been_done_once():
    """Every key once, every square once, and only then all of it once more: what never answered may yet."""
    her = WorldSeenInParts(keys=("up", "down", "left", "right"), presses=True)
    picture = np.zeros((8, 8), np.int16)
    picture[2:5, 2:5] = 5
    her.see(picture, 0)
    every = 4 + picture.size
    done = []
    for _act in range(every + 4):
        act = her.next()
        done.append((act.key, act.at))
        her.acted(act, picture, 0, False)
    assert len(set(done[:every])) == every and set(done[every:]) <= set(done[:every])
