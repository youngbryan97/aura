"""What a press sends a step, what it turns, a part that is to be made like another, a place larger than its view, and patterns taken for one."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.what_a_press_sends import Sending
from core.agency.what_is_to_be_copied import Copying
from core.agency.what_presses_turn import Turning
from core.perception.a_picture_that_waits import what_changed
from core.perception.what_has_been_seen import UNSEEN, Seen, the_dark, view_went
from core.perception.what_is_drawn_together import DrawnTogether, LaidAllOver

pytestmark = pytest.mark.unit


# Things a press sends

BUTTONS = (20, 4), (20, 24)


def _rail(knob, mark=18):
    """A knob on its rail, a button at either end, and a mark above the place it belongs at."""
    picture = np.zeros((32, 32), int)
    for down, across in BUTTONS:
        picture[down:down + 3, across:across + 3] = 6
    picture[20:23, knob:knob + 3] = 9
    picture[16:18, mark:mark + 3] = 4
    return picture


def _sent():
    """She has pressed the right button twice and the left one once."""
    sending, knob = Sending(), 8
    for (down, across), step in ((BUTTONS[1], 2), (BUTTONS[1], 2), (BUTTONS[0], -2)):
        before, after = _rail(knob), _rail(knob + step)
        sending.pressed((down + 1, across + 1), before, after, what_changed(before, after))
        knob += step
    return sending, knob


def test_how_many_presses_bring_a_thing_to_what_lies_beside_its_line_is_a_sum():
    sending, knob = _sent()
    presses, _why = sending.next(_rail(knob))
    assert len(presses) == (18 - knob) // 2 and {across > 20 for _down, across in presses} == {True}


def test_what_she_stood_a_thing_level_with_in_vain_is_not_done_again():
    sending, knob = _sent()
    assert sending.next(_rail(knob)) is not None and sending.next(_rail(knob)) is None


def test_a_press_that_changes_what_is_pressed_sends_nothing():
    sending, before = Sending(), _rail(8)
    after = _rail(10)
    after[20:23, 24:27] = 7
    sending.pressed((21, 25), before, after, what_changed(before, after))
    assert sending.sent == []


def _bar(knob):
    """A rail drawn in one colour, one square wide, with a knob of one square on it and a button at either end."""
    picture = np.zeros((16, 16), int)
    picture[5, 1:9], picture[5, [0, 9]], picture[5, knob] = 3, 6, 9
    return picture


@pytest.mark.parametrize("knob", [3, 4, 5, 7])
def test_a_knob_is_what_was_sent_wherever_on_its_rail_it_stood(knob):
    """From the middle, as much of the rail lies on the one side before the step as on the other after it, and seems to have gone there."""
    sending = Sending()
    for across, step in ((0, -1), (9, 1)):
        before, after = _bar(knob), _bar(knob + step)
        sending.pressed((5, across), before, after, what_changed(before, after))
        knob += step
    assert [(one.at, sorted(one.by.values())) for one in sending.sent] == [((5, knob), [(0, -1), (0, 1)])]


# Pieces a press turns

def _lamps(lit):
    picture = np.zeros((20, 20), int)
    for number, on in enumerate(lit):
        down, across = divmod(number, 3)
        picture[2 + down * 5:5 + down * 5, 2 + across * 5:5 + across * 5] = 8 if on else 5
    return picture


def _pressed(lit, number):
    """A press turns the lamp and those above, below and beside it."""
    down, across = divmod(number, 3)
    about = {(down, across), (down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)}
    return [on != (divmod(one, 3) in about) for one, on in enumerate(lit)]


def test_lamps_that_turn_those_beside_them_are_brought_to_one_colour_by_a_sum():
    turning, lit = Turning(), [False] * 9
    for number in (1, 3, 8):
        lit = _pressed(lit, number)
    nothing = np.zeros((20, 20), bool)
    for number in (4, 0):
        then = _pressed(lit, number)
        turning.pressed((3 + number // 3 * 5, 3 + number % 3 * 5), _lamps(lit), _lamps(then), nothing, 0)
        lit = then
    assert turning.holds and turning.onward == {5: 8, 8: 5}
    for _time in range(4):
        found = turning.next(_lamps(lit), 0)
        assert found is not None
        for down, across in found[0]:
            lit = _pressed(lit, (down - 2) // 5 * 3 + (across - 2) // 5)
        if len(set(lit)) == 1:
            break
    assert len(set(lit)) == 1


# A part that is to be made like another

def _two_parts(shown, own):
    """Two parts walled in alike, side by side, each of four by four places of two squares."""
    picture = np.full((12, 22), 5)
    for part, left in ((shown, 2), (own, 12)):
        picture[2:10, left:left + 8] = np.kron(np.array(part), np.ones((2, 2), int))
    return picture


SHOWN = [[0, 7, 0, 0], [0, 0, 0, 0], [0, 0, 7, 0], [0, 0, 0, 0]]


def test_the_part_that_answers_is_made_like_the_one_that_does_not():
    empty, copying = [[0] * 4 for _row in range(4)], Copying()
    one = [row[:] for row in empty]
    one[0][1] = 7
    before, after, nothing = _two_parts(SHOWN, empty), _two_parts(SHOWN, one), np.zeros((12, 22), bool)
    copying.pressed((2, 14), before, after, nothing)
    presses, _why = copying.next(after)
    assert [((down - 2) // 2, (across - 12) // 2) for down, across in presses] == [(2, 2)]


def test_where_a_press_changes_two_places_all_the_presses_are_worked_out_together():
    empty, copying = [[0] * 4 for _row in range(4)], Copying()
    two = [row[:] for row in empty]
    two[0][1], two[3][3] = 7, 7
    before = _two_parts(SHOWN, empty)
    copying.pressed((2, 14), before, _two_parts(SHOWN, two), np.zeros(before.shape, bool))
    assert not copying.holds, "it does not go piece by piece"
    presses, _why = copying.next(before)
    # The first and the second are wanted; the third takes back what the first brought besides.
    assert [((down - 2) // 2, (across - 12) // 2) for down, across in presses] == [(0, 1), (2, 2), (3, 3)]


# A place larger than what shows of it

def _wide_place():
    return np.random.default_rng(3).integers(1, 9, (20, 60)).repeat(1, axis=0)


def test_a_view_that_goes_along_is_told_from_one_that_stays():
    place = _wide_place()
    steps = [(0, 4), (0, -4), (4, 0), (-4, 0)]
    assert view_went(place[:, :20], place[:, 4:24], steps) == (0, 4)
    assert view_went(place[:, 4:24], place[:, :20], steps) == (0, -4)
    changed = place[:, :20].copy()
    changed[3:6, 3:6] = 0
    assert view_went(place[:, :20], changed, steps) is None


def test_what_has_gone_out_of_sight_is_kept_where_it_was():
    place = _wide_place()
    seen = Seen.begin(place[:, :20], None, 1)
    whole = seen.look(place[:, 4:24], (0, 4))
    down, across = seen.in_the_place((0, 0))
    assert (whole[down:down + 20, across - 4:across + 20] == place[:, :24]).all()
    assert (whole[:down] == UNSEEN).all() and seen.on_the_picture((down, across - 1)) is None and seen.on_the_picture((down, across)) == (0, 0)


def test_a_place_begun_again_is_as_it_was_first_seen():
    place = _wide_place()
    seen = Seen.begin(place[:, :20], None, 1)
    opened = place[:, :20].copy()
    opened[5:8, 5:8] = 0
    seen.look(opened)
    assert (seen.begin_again(place[:, :20])[20:40, 20:40] == place[:, :20]).all()


def test_a_light_that_goes_with_her_leaves_the_dark_behind():
    place = _wide_place()[:20, :20]
    down, across = np.ogrid[:20, :20]

    def lit(at):
        return np.where((abs(down - 10) <= 3) & (abs(across - at) <= 3), place, 0)

    assert the_dark(lit(8), lit(10), [(0, 2), (0, -2)]) == 0
    assert the_dark(place, place, [(0, 2)]) is None


# What is drawn together

def _tiles(but=None):
    """A floor of tiles of four squares, each with a dot, on which something of another colour lies."""
    tile = np.full((4, 4), 3)
    tile[1, 1] = 2
    picture = np.tile(tile, (8, 8))
    picture[12:16, 12:16] = 9
    if but is not None:
        picture[but] = 3
    return picture


def test_a_floor_laid_with_a_pattern_is_taken_for_one_colour():
    floor = LaidAllOver()
    floor.begins(_tiles())
    seen = floor.as_one(_tiles())
    assert set(np.unique(seen)) == {3, 9} and (seen == 9).sum() == 16 and floor.holds(_tiles())


def test_a_tile_that_lacks_its_dot_is_news():
    floor = LaidAllOver()
    floor.begins(_tiles())
    assert not floor.holds(_tiles(but=(5, 5)))


def test_a_dot_that_is_always_on_its_tile_says_nothing_until_it_goes():
    picture = np.zeros((24, 24), int)
    for down, across in ((3, 3), (3, 14), (14, 8)):
        picture[down:down + 5, across:across + 5] = 6
        picture[down + 2, across + 2] = 11
    together = DrawnTogether()
    together.begins(picture)
    assert set(np.unique(together.as_one(picture))) == {0, 6} and together.holds(picture)
    picture[5, 5] = 6
    assert not together.holds(picture) and set(np.unique(together.as_one(picture))) == {0, 6, 11}
