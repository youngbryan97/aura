"""What goes about by itself is followed by the shortest step, is gone when it is struck down wherever it stood, and is met where it will be."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_that_waits import WorldThatWaits
from core.agency.the_rules_of_a_waiting_world import Shape

pytestmark = pytest.mark.unit
MOVER = Shape(tuple(((down, across), 7) for down in range(2) for across in range(2)))
HERS = Shape(tuple(((down, across), 9 if down else 8) for down in range(2) for across in range(2)))
FLOOR = 3


def _drawn(movers, hers=(12, 12)):
    picture = np.zeros((16, 24), int)
    picture[:4, :4] = FLOOR
    picture[10:12, 18:22] = FLOOR
    for one in movers:
        picture[one[0]:one[0] + 2, one[1]:one[1] + 2] = 7
    for (down, across), colour in HERS.drawn:
        picture[hers[0] + down, hers[1] + across] = colour
    return picture


def _she_sees(movers):
    world = WorldThatWaits(keys=("up", "down", "left", "right", "space"))
    world.see(_drawn(movers), 0)
    world.body, world.at = HERS, (12, 12)
    for key, step in {"up": (-2, 0), "down": (2, 0), "left": (0, -2), "right": (0, 2)}.items():
        world.rules.steps[key][step] += 3
    world.things = [(MOVER, one) for one in movers]
    world.rules.alive.add(MOVER)
    return world


def test_where_one_is_struck_down_the_place_a_step_away_is_the_others():
    world = _she_sees([(6, 16), (6, 4)])
    world._look_again(_drawn([(6, 6)]))
    assert world.things == [(MOVER, (6, 6))]


def test_one_struck_down_on_a_marked_floor_is_gone_too():
    world = _she_sees([(2, 2)])
    world.still[:4, :4] = FLOOR
    world._look_again(_drawn([]))
    assert world.things == []


@pytest.mark.parametrize("been, then", [
    ([(4, 4), (6, 4), (4, 4)], [(4, 4), (6, 4), (4, 4)]),
    ([(4, 4), (4, 6)], [(4, 6), (4, 8), (4, 10)]),
    ([(4, 4)], [(4, 4), (4, 4), (4, 4)]),
])
def test_where_it_will_be_is_told_from_where_it_has_been(been, then):
    world = _she_sees([been[-1]])
    world.its_way.extend(been)
    assert world._where_it_will_be()[:3] == then


def test_she_turns_to_the_side_it_comes_by_and_presses_as_it_stands_there():
    world = _she_sees([(12, 20)])
    world.its_way.extend([(12, 22), (12, 20)])
    act = world._meet_it(MOVER, (12, 20), "space")
    assert act is not None and act.key == "right"
    world.at, world.facing, world.its_way = (12, 16), "right", type(world.its_way)([(12, 18)], 5)
    world.things = [(MOVER, (12, 18))]
    act = world._meet_it(MOVER, (12, 18), "space")
    assert act is not None and act.key == "space"


def test_one_marked_while_she_faces_it_is_still_that_one():
    world = _she_sees([(8, 12)])
    world.facing = "up"
    picture = _drawn([(10, 12)])
    picture[10, 12:14] = 14
    world._look_again(picture)
    assert world.things == [(MOVER, (10, 12))]


def test_what_is_marked_where_she_does_not_face_is_not_taken_for_it():
    world = _she_sees([(8, 12)])
    world.facing = "left"
    picture = _drawn([(10, 12)])
    picture[10, 12:14] = 14
    world._look_again(picture)
    assert (MOVER, (10, 12)) not in world.things
