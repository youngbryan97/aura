"""A key that does what a press there would, the ends of long things, orders that came to nothing, and which of two things is hers."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.a_key_does_what_a_press_does import nearest_first, what_she_is_on, without_her
from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.the_rules_of_a_waiting_world import Shape
from core.perception.a_picture_that_waits import patches, whole_things
from tests.fixtures.worlds_that_wait_the_fifth import FIFTH
from tests.fixtures.worlds_that_wait_the_sixth import SIXTH
from tests.fixtures.worlds_that_wait_the_tenth import Cursor, Sticks, Yard

pytestmark = pytest.mark.unit
#: The way each key takes her, a quarter round from its name.
ROUND = {"up": "left", "left": "down", "down": "right", "right": "up"}
RING = Shape(tuple(((down, across), 9) for down in range(4) for across in range(4) if down in (0, 3) or across in (0, 3)))
BLOCK = Shape(tuple(((down, across), 9) for down in range(2) for across in range(2)))


def _played(world, acts, ways=None, each=lambda her, act: None):
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while not world.won and world.acts < acts and (act := her.next()) is not None:
        each(her, act)
        world.act((ways or {}).get(act.key, act.key), act.at)
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return her


def test_a_frame_is_on_what_it_goes_round_and_anything_else_on_what_is_round_it():
    picture = np.zeros((8, 8), int)
    assert sorted(what_she_is_on(RING, (2, 2), picture)) == [(3, 3), (3, 4), (4, 3), (4, 4)]
    assert set(what_she_is_on(BLOCK, (0, 0), picture)) == {(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)}


def test_without_her_a_place_is_what_shows_within_her():
    picture = np.zeros((8, 8), int)
    picture[2:6, 2:6] = 9
    picture[3:5, 3:5] = 6
    seen = without_her(RING, (2, 2), picture)
    assert seen is not None and seen[1] == 6 and (seen[0][2:6, 2:6] == 6).all()
    picture[3, 3] = 7
    assert without_her(RING, (2, 2), picture) is None


def test_each_piece_is_come_to_once_the_nearest_first():
    assert list(nearest_first([(0, 9), (0, 3), (0, 9), (0, 1)], (0, 0), lambda at: at)) == [((0, 1), 1), ((0, 3), 1), ((0, 9), 2)]


def test_a_key_that_colours_what_she_is_on_makes_one_part_like_another():
    world = Cursor()
    her = _played(world, 45)
    assert world.won and her.world.as_a_press == "space"


def test_a_long_thing_has_two_ends_and_a_square_one_none():
    her = _played(Yard(), 1)
    picture = np.zeros((16, 16), int)
    picture[2:4, 1:9] = 7
    picture[8:12, 8:12] = 6
    long, square = sorted((patch for patch in patches(picture) if patch.colour), key=lambda patch: patch.top)
    assert her.world._ends_of(long) == [(3, 2), (3, 7)] or her.world._ends_of(long) == [(2, 2), (2, 7)]
    assert her.world._ends_of(square) == []


def test_ends_are_pressed_where_the_middle_does_nothing_and_no_more_once_they_have_not_answered():
    world = _played(Yard(), 1).world
    picture = np.zeros((16, 16), int)
    picture[2:4, 1:9] = 7
    long = next(patch for patch in patches(picture) if patch.colour)
    world.pressed.clear()
    world.pressed[long.kind] = Counter(went=1)
    assert not world._ends_may_tell(long)
    world.pressed[long.kind] = Counter(nothing=1)
    assert world._ends_may_tell(long)
    world.pressed["end", long.kind] = Counter(nothing=2)
    assert not world._ends_may_tell(long)
    world.pressed["end", long.kind] = Counter(nothing=2, went=1)
    assert world._ends_may_tell(long)


def test_no_order_of_bringing_that_came_to_nothing_is_done_over():
    done, stages = [], []

    def each(her, act):
        if act.key == "restart" and her.world.brought_there:
            done.append((her.world.stage_seen, *her.world.brought_there))
        stages.append(her.world.stage_seen)

    _played(Sticks(), 40, each=each)
    assert max(stages) == 1 and len(done) == len(set(done))


@pytest.mark.parametrize(("name", "acts"), [("follower", 60), ("shoots", 50)])
def test_the_one_that_answers_to_the_keys_is_hers_whatever_way_they_go(name, acts):
    world = {**FIFTH, **SIXTH}[name]()
    _played(world, acts, ROUND)
    assert world.won


def test_squares_of_one_colour_that_meet_at_a_corner_are_one_thing_and_of_two_colours_two():
    picture = np.array([[5, 0, 0, 7], [0, 5, 0, 0], [0, 0, 6, 0]])
    assert whole_things(picture, 0) == [{(0, 0): 5, (1, 1): 5}, {(0, 3): 7}, {(2, 2): 6}]
    assert whole_things(np.zeros((3, 3), int), 0) == []
