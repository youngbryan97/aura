"""What a key does to what is beside her and what it uses up, what a pushed thing comes out as, and what is walked, painted, joined or filled."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_way_over_all_of_it import lay_it_all_on, onto_them_all, over_all_of_it
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_a_thing_comes_out_as import ComesOutAs
from core.agency.what_fills_a_hollow import how_they_fill
from core.agency.what_her_walking_paints import Painting
from core.agency.what_she_does_beside import DoesBeside
from core.agency.what_turns_her_keys import WhatTurnsHerKeys, go_by, key_for
from core.agency.where_two_parts_differ import Differing

pytestmark = pytest.mark.unit

GROUND, PLANT, GROWN, MARK, WELL, FLOWER = 0, 3, 4, 7, 6, 5
SIZE = 2, 2
STEPS = ((-2, 0), (2, 0), (0, -2), (0, 2))


def _garden(plants, have, well=(8, 8)):
    """A place of 2 by 2, plants on it, a well, and a mark in the first row for each watering she has left."""
    picture = np.zeros((12, 12), int)
    for number in range(have):
        picture[0, 2 * number] = MARK
    for (down, across), look in plants.items():
        picture[down:down + 2, across:across + 2] = look
    picture[well[0]:well[0] + 2, well[1]:well[1] + 2] = WELL
    return picture


def _things(picture):
    there = picture != GROUND
    there[0] = False
    return there


def _taught():
    """One who has watered a plant once, ended a stage by watering a grown one, and been to the well."""
    does, still = DoesBeside(steps=STEPS), np.zeros((12, 12), bool)
    before, after = _garden({(4, 4): PLANT}, 2), _garden({(4, 4): GROWN}, 1)
    does.saw("space", before, after, (4, 2), SIZE, _things(before), still)
    before, after = _garden({(4, 4): GROWN}, 0), _garden({(4, 4): GROWN}, 3)
    does.saw("space", before, after, (8, 6), SIZE, _things(before), still)
    does.ends("space", after, (4, 2), SIZE, _things(after))
    return does


def _about():
    places = [(down, across) for down in range(2, 12, 2) for across in range(0, 12, 2)]
    return places


def _steps_from(picture):
    free = {at for at in _about() if not (picture[at[0]:at[0] + 2, at[1]:at[1] + 2] != GROUND).any()}
    return {at: [to for step in STEPS if (to := (at[0] + step[0], at[1] + step[1])) in free] for at in free}


def test_a_key_that_made_a_plant_grow_is_known_to_and_what_it_took():
    does = _taught()
    assert list(does.takes.values()) == [1]
    assert list(does.fills.values()) == [3]


def test_a_plant_is_watered_until_it_is_what_ended_the_last_stage():
    does, picture = _taught(), _garden({(4, 8): PLANT}, 2)
    place, key = does.next(picture, (4, 6), SIZE, ["space"], _things(picture), _steps_from(picture))
    assert (place, key) == ((4, 6), "space")


def test_with_nothing_left_to_do_it_with_she_goes_to_the_well_first():
    does, picture = _taught(), _garden({(4, 8): PLANT}, 0)
    place, _key = does.next(picture, (4, 6), SIZE, ["space"], _things(picture), _steps_from(picture))
    assert max(abs(place[0] - 8), abs(place[1] - 8)) == 2, "beside the well"


def test_what_a_key_is_not_known_to_end_is_not_gone_for():
    picture = _garden({(4, 8): PLANT}, 2)
    assert DoesBeside(steps=STEPS).next(picture, (4, 6), SIZE, ["space"], _things(picture), _steps_from(picture)) is None


def _block(colour, hole=False):
    return Shape(tuple(((down, across), colour) for down in range(3) for across in range(3) if not hole or (down, across) != (1, 1)))


def test_a_box_that_took_the_colour_of_one_pot_is_expected_to_take_that_of_another():
    comes = ComesOutAs()
    comes.saw(_block(2), _block(7, hole=True), _block(7))
    assert comes.would_be(_block(2), _block(8, hole=True)) == _block(8)
    assert comes.how_to_have(_block(8), [_block(2), _block(7, hole=True), _block(8, hole=True)]) == [(_block(2), _block(8, hole=True))]


def test_what_is_lit_only_for_as_long_as_it_lies_there_has_become_nothing_else():
    comes = ComesOutAs()
    comes.saw(_block(2), _block(7, hole=True), _block(9))
    comes.saw(_block(9), None, _block(2))
    assert comes.would_be(_block(2), _block(7, hole=True)) is None


def _row(many):
    """Places in a row, with a key each way."""
    return {at: {key: to for key, to in (("left", at - 1), ("right", at + 1)) if 0 <= to < many} for at in range(many)}


def test_every_place_is_walked_once_or_there_is_no_such_way():
    assert over_all_of_it(_row(4), 0) == ["right"] * 3
    assert over_all_of_it(_row(4), 1) is None


def test_the_whole_of_a_tail_is_brought_onto_what_is_marked():
    keys = lay_it_all_on(_row(6), 2, (0, 1, 2), frozenset({2, 3, 4}), False)
    assert keys == ["right", "right"]


def test_all_that_is_wanted_is_come_onto():
    assert onto_them_all(_row(5), 1, (), frozenset({3, 4}), False, False) == ["right"] * 3


def test_a_hollow_is_filled_by_the_pieces_that_fit_together_in_it():
    hollow = np.ones((3, 2), bool)
    pieces = [np.array([[1, 1], [1, 0]], bool), np.array([[0, 1], [1, 1]], bool)]
    found = how_they_fill(hollow, pieces)
    assert found is not None
    filled = np.zeros((3, 2), int)
    for number, (down, across) in found.items():
        filled[down:down + 2, across:across + 2] += pieces[number]
    assert (filled == 1).all()
    assert how_they_fill(hollow, pieces[:1]) is None


def test_a_walk_paints_what_is_shown_and_nothing_else():
    painting = Painting()
    painting.begin("red")
    painting.went("red", GROUND, 2, "red")
    way = painting.next(0, "red", _row(4), {0: 2, 1: 2, 2: 2, 3: GROUND}, dict.fromkeys(range(4), GROUND))
    assert way is not None
    at, floor = 0, dict.fromkeys(range(4), GROUND)
    for _key, to in way:
        floor[at], at = 2, to
    floor[at] = 2
    assert floor == {0: 2, 1: 2, 2: 2, 3: GROUND}


def test_what_turned_her_keys_about_turns_them_for_what_comes_after():
    turns = WhatTurnsHerKeys()
    turns.begins(0)
    turns.saw(1, "right", "right", None, True)
    turns.saw(2, "right", "right", b"round", True)
    turns.saw(3, "right", "left", None, True)
    turns.saw(4, "down", "up", None, True)
    assert go_by(turns.now, "right") == "left"
    assert key_for(turns.now, "up") == "down"
    assert b"round" in turns.by


def test_two_boards_that_differ_in_a_few_places_are_pressed_there():
    picture = np.zeros((14, 30), int)
    for left in (1, 16):
        picture[1:13, left:left + 12] = 1
        for down, across, colour in ((2, 2, 4), (2, 7, 5), (8, 2, 6)):
            picture[down:down + 2, left + across:left + across + 2] = colour
    picture[8:10, 24:26] = 9
    found = Differing().next(picture)
    assert found is not None
    presses, _why = found
    assert any(8 <= down < 10 and (24 <= across < 26 or 9 <= across < 11) for down, across in presses)


def test_two_halves_of_bare_ground_are_not_alike_for_having_little_in_them():
    picture = np.zeros((20, 40), int)
    picture[3:7, 4:8], picture[12:16, 28:32] = 4, 5
    assert Differing().next(picture) is None


def test_a_key_that_did_nothing_where_it_seemed_to_have_ended_a_stage_is_not_used_so_again():
    does, picture, still = _taught(), _garden({(4, 8): GROWN}, 2), np.zeros((12, 12), bool)
    assert does.next(picture, (4, 6), SIZE, ["space"], _things(picture), _steps_from(picture)) is not None
    does.saw("space", picture, picture, (4, 6), SIZE, _things(picture), still)
    assert does.next(picture, (4, 6), SIZE, ["space"], _things(picture), _steps_from(picture)) is None


def test_what_a_press_brought_and_another_left_as_it_was_goes_on_to_nothing():
    """A tile once turned over stays so: the look it has now is no step on the way round to the first."""
    from core.agency.what_is_to_be_copied import Copying

    covered, counts = np.full((9, 21), 0), np.zeros((9, 21), bool)
    for left in (1, 12):
        for number in range(4):
            down, across = 1 + 4 * (number // 2), left + 4 * (number % 2)
            covered[down:down + 3, across:across + 3] = 6
    turned = covered.copy()
    turned[1:4, 12:15] = 5
    copying = Copying()
    copying.pressed((2, 13), covered, turned, counts)
    assert copying.next(turned) is not None, "as far as is known a second press may bring the first look back"
    copying.pressed((2, 13), turned, turned, counts)
    assert copying.next(turned) is None
