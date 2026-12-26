"""Presses that are to come one after another, and what is learned from those that came to nothing."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.what_comes_after_what import ComesNext
from core.agency.what_is_in_hand import InHand
from tests.fixtures.worlds_that_wait_the_twenty_fourth import TWENTY_FOURTH

GROUND, TILE, MARK, OTHER, SIGN = 0, 10, 14, 9, 11
#: From the middle of a tile to that of the next.
WIDE = 6


def _board(marks, wide=40):
    """Tiles of five squares by the row and column they stand in, each with a mark on the side it is said to have it, or with none."""
    picture = np.full((wide, wide), GROUND, np.int16)
    for (row, column), side in marks.items():
        top, left = 1 + WIDE * row, 1 + WIDE * column
        picture[top:top + 5, left:left + 5] = TILE
        if side is not None:
            picture[top + 2, left + 2] = picture[top + 2 + side[0], left + 2 + side[1]] = MARK
    return picture


def _middle(row, column):
    return 3 + WIDE * row, 3 + WIDE * column


RIGHT, DOWN, LEFT = (0, 1), (1, 0), (0, -1)
MARKED = {(1, 1): RIGHT, (1, 2): DOWN, (2, 2): LEFT, (2, 1): None, (4, 4): None}


def _led_on(comes, was, now, at, new=True):
    comes.pressed(was, now, _middle(*at), _board(MARKED), GROUND, new, True)


def _nothing_came(comes, times):
    for number in range(times):
        comes.pressed("start", "start", (39, number), _board(MARKED), GROUND, False, True)


def test_a_mark_that_is_turned_points_as_far_round():
    comes = ComesNext()
    _nothing_came(comes, 3)
    _led_on(comes, "start", "one", (1, 1))
    assert not comes.is_pointed_at("one", _middle(1, 2))
    _led_on(comes, "one", "two", (1, 2))
    # A mark to the right was followed by what lay to the right. So one downwards is to be followed by what lies below.
    assert comes.is_pointed_at("two", _middle(2, 2)) and not comes.is_pointed_at("two", _middle(1, 1))
    assert comes.how_far_off("two", _middle(2, 2)) == 0
    assert not comes.marks_point
    _led_on(comes, "two", "three", (2, 2))
    assert comes.marks_point and comes.is_pointed_at("three", _middle(2, 1))


def test_where_every_press_leads_on_a_mark_says_nothing():
    comes = ComesNext()
    for number, at in enumerate(((4, 4), (2, 1), (1, 1), (1, 2), (2, 2))):
        _led_on(comes, number, number + 1, at)
    assert not comes.marks_point and not comes.is_pointed_at(5, _middle(2, 1))


def test_a_mark_that_misled_is_not_gone_by():
    comes = ComesNext()
    _nothing_came(comes, 3)
    _led_on(comes, "start", "one", (1, 1))
    _led_on(comes, "one", "two", (1, 2))
    comes.pressed("two", "two", _middle(2, 2), _board(MARKED), GROUND, False, True)
    assert not comes.is_pointed_at("two", _middle(2, 2)) and not comes.marks_point


def test_with_nothing_to_go_by_the_nearest_comes_first():
    comes = ComesNext()
    assert comes.how_far_off("start", _middle(1, 1)) == 0
    _led_on(comes, "start", "one", (4, 4))
    near, far = (comes.how_far_off("one", _middle(*at)) for at in ((2, 2), (1, 1)))
    assert 0 < near < far < comes.how_far_off("one", _middle(4, 4))


def test_what_was_only_let_go_of_there_is_not_brought_there_again():
    picture = np.full((30, 30), GROUND, np.int16)
    for (top, left), colour in {(2, 2): TILE, (2, 12): OTHER, (12, 2): TILE, (12, 12): OTHER}.items():
        picture[top:top + 5, left:left + 5] = colour
    taken = picture.copy()
    taken[3, 3] = SIGN
    nothing, hand = np.zeros(picture.shape, bool), InHand()

    def put_there(at):
        hand.pressed((4, 4), picture, taken, nothing, GROUND)
        gone = picture.copy()
        hand.pressed(at, taken, gone, nothing, GROUND)

    hand.pressed((4, 4), picture, taken, nothing, GROUND)
    hand.pressed((4, 4), taken, picture, nothing, GROUND)
    hand.pressed((4, 4), picture, taken, nothing, GROUND)
    hand.ended((4, 14), taken)
    assert hand.next(picture, GROUND, nothing) is not None
    put_there((4, 14))
    assert hand.let_go and hand.next(picture, GROUND, nothing) is None
    # In the next stage it may be otherwise.
    hand.ended(None, picture)
    assert hand.next(picture, GROUND, nothing) is not None


#: How many stages, and within how many acts. At first sight she ended 13 of these 21 stages. She does not end the last where water is to be
#: led by turning pipes. The seventh, of lamps, is in test_several_under_one_look.
MOST = {"sequel": (3, 50), "wherein": (3, 25), "pointed": (3, 95), "byheight": (3, 50), "watered": (2, 85), "asmany": (3, 15)}


@pytest.mark.parametrize("name", sorted(MOST))
def test_what_the_picture_says_of_the_next_press_is_gone_by(name):
    world, (stages, most) = TWENTY_FOURTH[name](), MOST[name]
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while not world.won and world.stage < stages and world.acts < most and (act := her.next()) is not None:
        world.act(act.key, act.at)
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    assert world.won or world.stage == stages, f"{name}: at stage {world.stage + 1} after {world.acts} acts"
