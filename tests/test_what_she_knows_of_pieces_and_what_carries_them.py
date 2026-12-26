"""What a key makes of a thing, how things go together with that, which feet carry what, and how far off a thing is wanted."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.how_they_go_together import how_they_go_together, that_can_be_joined
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_else_it_becomes import OtherForms
from core.agency.what_goes_where_she_presses import Pressing
from core.agency.what_it_hangs_on import carried_by
from core.agency.what_presses_send import Goer
from core.agency.where_the_feet_go import Foot, feet_to_move
from core.perception.a_picture_that_waits import Change

pytestmark = pytest.mark.unit


def _drawn(*rows):
    """A thing of letters: ``a`` is what most of it is, ``j`` what it is joined by."""
    return Shape(tuple(((down, across), {"a": 6, "b": 7, "j": 3}[one]) for down, row in enumerate(rows) for across, one in enumerate(row) if one != "."))


def test_a_key_that_turns_a_thing_gives_it_no_other_form():
    forms, corner = OtherForms(), _drawn("aa", "a.", "aj")
    forms.saw(corner, corner.turned()[1])
    assert forms.known(corner) and not forms.many(corner)
    assert len(forms.ways(corner, turns=True)) == 4


def test_the_forms_of_a_thing_are_known_once_they_come_round():
    forms, short, longer, longest = OtherForms(), _drawn("aaj"), _drawn("aaaj"), _drawn("aaaaj")
    forms.saw(short, longer)
    forms.saw(longer, longest)
    assert not forms.known(longest)
    forms.saw(longest, longer)
    assert forms.known(short)
    assert forms.ways(short, turns=True) == [short, longer, longest]


def test_pieces_go_together_by_a_form_that_one_of_them_can_take():
    """Three parts to be joined by and two cannot all meet; with the longer form of the one they do."""
    forms = OtherForms()
    short, longer = _drawn("jaaj"), _drawn("jaaj", "a...", "a...", "j...")
    other, third = _drawn("jbb"), _drawn("bbj")
    pieces = [(other, (2, 20)), (third, (20, 2)), (short, (30, 30)), (_drawn("jbbbb"), (40, 4))]
    assert that_can_be_joined(pieces) == [0, 1, 2, 3]
    assert how_they_go_together(pieces, (64, 64), (1, 1), True) is None
    forms.saw(short, longer)
    whole = how_they_go_together(pieces, (64, 64), (1, 1), True, forms=forms)
    assert whole is not None and whole[2][0].outline == longer.outline


def test_a_body_is_carried_by_the_feet_that_it_lies_in_the_middle_of():
    feet = [(34.0, 37.0), (40.0, 52.0), (9.0, 34.0), (16.0, 14.0), (16.0, 39.0), (21.0, 23.0)]
    assert carried_by([(37.0, 44.0), (15.0, 27.0)], feet) == [frozenset({0, 1}), frozenset({2, 3, 4, 5})]


def test_where_a_foot_is_left_over_nothing_is_said_of_what_carries_what():
    assert carried_by([(37.0, 44.0)], [(34.0, 37.0), (40.0, 52.0), (0.0, 60.0)]) is None


def test_a_body_stops_on_no_place_where_a_part_of_it_may_come_to_lie_on_a_wall():
    """Halfway between two rows and two columns it may be drawn at any of four places, and one of them is shut."""
    free, rests = np.ones((40, 40), bool), np.ones((40, 40), bool)
    rests[10, 11] = False
    feet = [Foot((0.0, 0.0), 0.5, free.copy()), Foot((0.0, 20.0), 0.5, free.copy())]
    body, moved = (0.0, 10.0), feet_to_move((0.0, 10.0), (30, 20), feet, rests)
    assert moved
    at = [foot.at for foot in feet]
    for number, place in moved[:-1]:
        body = body[0] + (place[0] - at[number][0]) / 2, body[1] + (place[1] - at[number][1]) / 2
        at[number] = place
        assert all(rests[int(one(body[0])), int(two(body[1]))] for one in (np.floor, np.ceil) for two in (np.floor, np.ceil))


def _block(colour, side):
    return Shape(tuple(((down, across), colour) for down in range(side) for across in range(side)))


def test_a_press_that_moved_nothing_is_laid_to_the_foot_in_her_hand():
    """The foot that went last is another body's. What she has just taken hold of did not come, for the body would have come to lie on
    a wall there."""
    held, last, body = Goer([_block(5, 3)], (4, 4), pulled=True), Goer([_block(5, 3)], (30, 4), pulled=True), Goer([_block(8, 3)], (4, 10), share=0.5)
    body.along_with = {held}
    before = np.zeros((40, 40), np.int16)
    for goer, colour in ((held, 5), (last, 5), (body, 8)):
        for place in goer.squares:
            before[place] = colour
    before[16:19, :20] = 7
    press = Pressing()
    press.goers, press.going, press.taken, press.last = [held, last, body], (body, (30, 11)), held, last
    press.rests_on[0] = 3
    press.pressed((28, 5), before, before.copy(), Change(), 0)
    assert press.carried_off == {7} and all(goer is body for goer, _place in press.not_there)
    assert last.stayed_from == float("inf")
