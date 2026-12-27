"""No act in a world that waits is thought about for ever.

Both faults here were found on 27 December 2026 in a puzzle where one act of hers had been going for forty minutes.
"""
from __future__ import annotations

import signal
from collections import Counter

import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.the_rules_of_a_waiting_world import Shape, Standing
from core.agency.what_is_not_known_yet import LeftToVisit
from tests.fixtures.worlds_that_wait import WORLDS

A_TILE = Shape(tuple(((down, across), 3) for down in range(2) for across in range(2)))


class Trail(frozenset):
    """A trail that counts how often it is gone over."""

    gone_over = 0

    def __iter__(self):
        Trail.gone_over += 1
        return super().__iter__()


def _way_along(places):
    """How she stands after each step of a way on which every place closes behind her."""
    return [Standing(at, trail=Trail(places[:number])) for number, at in enumerate(places)]


def test_what_is_left_to_visit_is_told_without_going_over_the_whole_way_again():
    wanted = [(A_TILE, (0, 6)), (A_TILE, (0, 41)), (A_TILE, (10, 10))]
    way = _way_along([(0, across) for across in range(0, 60, 2)])
    left, was, Trail.gone_over = LeftToVisit(wanted, 2, 2), None, 0
    told = []
    for then in way:
        told.append(left.after(then, was))
        was = then
    assert told[2:4] == [(0, 1, 2), (1, 2)] and told[-1] == (2,)
    assert Trail.gone_over == 1


def test_it_tells_the_same_as_going_over_the_whole_way():
    wanted = [(A_TILE, (down, across)) for down in (0, 3, 7) for across in (1, 8, 20)]
    way = _way_along([(0, 0), (0, 2), (2, 2), (4, 2), (4, 4), (4, 6), (6, 6), (6, 8), (6, 10), (8, 10)])
    left, was = LeftToVisit(wanted, 2, 2), None
    for then in way:
        assert left.after(then, was) == LeftToVisit(wanted, 2, 2).after(then)
        was = then


def test_how_far_off_a_thing_is_counts_the_steps_between_and_none_where_she_is_on_it():
    left = LeftToVisit([(A_TILE, (0, 9))], 2, 2)
    assert left.far(Standing((0, 0)), 0) == 8 and left.far(Standing((0, 8)), 0) == 0


def test_a_key_that_leaves_her_where_she_is_carries_her_nowhere():
    world = WORLDS["slide"]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    for _act in range(40):
        act, stage = her.next(), world.stage
        world.act(act.key, act.at)
        if world.stage != stage or world.won:
            break
        her.acted(act, world.draw(), world.stage, world.over)
        if her.world.rules.slick and her.world.body is not None:
            break
    seen = her.world
    assert seen.rules.slick and seen.body is not None
    key = next(iter(seen.keys))
    seen.rules.slides.pop(key, None)
    seen.rules.steps[key] = Counter({(0, 0): 9})

    def too_long(*_):
        raise TimeoutError("it goes round for ever")

    before = signal.signal(signal.SIGALRM, too_long)
    signal.alarm(20)
    try:
        assert not seen._coming_onto(key) - seen.rules.slick - {seen.ground}
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
