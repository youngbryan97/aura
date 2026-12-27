"""What goes as she goes, how near things have come to where they may be meant to be, and what a press is known to do."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.how_near_it_comes import HowNear
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_a_press_is_known_to_do import KnownPresses
from core.agency.what_goes_as_she_goes import GoesAsSheGoes
from core.perception.a_picture_that_waits import lies_on, patches

pytestmark = pytest.mark.unit


def _thing(rows, colour=None):
    """A thing drawn by rows of figures, a point where it is not."""
    return Shape.of({(down, across): colour or int(one) for down, row in enumerate(rows) for across, one in enumerate(row) if one != "."})[0]


HERS, IMAGE, POST = _thing(["22", "2."]), _thing(["33", ".3"]), _thing(["55", "55"])


def _went(goes, by, image, post=(9, 9), at=(4, 4), lies=(4, 14)):
    after = [(HERS, (at[0] + by[0], at[1] + by[1])), (IMAGE, (lies[0] + image[0], lies[1] + image[1])), (POST, post)]
    return goes.saw(HERS, by, [(HERS, at), (IMAGE, lies), (POST, post)], after)


# -- what goes as she goes -----------------------------------------------------------------------------------------------------------------


def test_a_mirror_image_tells_where_she_has_to_be_for_it_to_lie_there():
    goes = GoesAsSheGoes()
    assert _went(goes, (0, 1), (0, -1)) and _went(goes, (1, 0), (1, 0)) and not _went(goes, (0, 1), (0, -1))
    assert goes.those() == {IMAGE} and goes.with_what(IMAGE) == [HERS]
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (7, 10)) == ((7, 8), True)


def test_what_goes_twice_as_far_cannot_be_led_onto_an_odd_place():
    goes = GoesAsSheGoes()
    _went(goes, (0, 1), (0, 2))
    _went(goes, (1, 0), (2, 0))
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (8, 16)) == ((6, 5), True)
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (8, 17)) is None


def test_along_one_side_only_it_is_taken_as_near_as_that_goes():
    goes = GoesAsSheGoes()
    _went(goes, (0, 1), (0, -1))
    assert goes.side_not_gone(HERS, IMAGE) == 0
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (4, 11)) == ((4, 7), True)
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (6, 11)) == ((4, 7), False)


def test_what_was_only_kept_from_going_now_and_then_still_goes():
    goes = GoesAsSheGoes()
    for by in ((0, -1), (0, -1), (0, 0)):
        _went(goes, (0, 1), by)
    assert goes.where_she_has_to_be(HERS, (4, 4), IMAGE, (4, 14), (4, 12)) == ((4, 6), True)
    assert goes.where_she_has_to_be(HERS, (4, 4), POST, (9, 9), (4, 12)) is None and (HERS, POST) in goes.known


# -- how near it comes ---------------------------------------------------------------------------------------------------------------------


def _saw(near, states):
    for name, things in states.items():
        near.saw(name, things, np.zeros((20, 20), np.int16))


def test_the_state_with_a_thing_nearest_to_its_own_outline_is_gone_on_from():
    """A ring of the outline of what goes about lies still; the search goes first by nothing, and then by that."""
    near, ring = HowNear(), _thing(["78", "7."])
    _saw(near, {bytes([number]): [(HERS, (2, 2 + number)), (ring, (2, 12)), (POST, (9, 9))] for number in range(6)})
    states = [bytes([number]) for number in range(5)]
    near.cost(3)
    assert near.nearest(states) == {bytes([4])} and near.going_by[0] == "outline"
    near.cost(4)
    assert near.nearest(states) == set() and near.going_by is None


def test_one_that_has_been_moved_itself_marks_no_place_for_another_like_it():
    """Two alike, one of which lay still most of the time and was moved in the end: neither is where the other is to go."""
    near, other = HowNear(), _thing(["88", "8."])
    seen = {bytes([number]): [(HERS, (2, 2 + number)), (other, (2, 12)), (POST, (9, 9))] for number in range(6)}
    _saw(near, {**seen, bytes([6]): [(HERS, (2, 7)), (other, (2, 14)), (POST, (9, 9))]})
    near.cost(9)
    assert near.nearest(list(seen)) == set() and near.going_by is None


def test_a_stage_that_ended_where_it_was_nearest_lets_that_reading_go_first():
    near, ring = HowNear(), _thing(["78", "7."])
    _saw(near, {bytes([number]): [(HERS, (2, 2 + number)), (ring, (2, 12)), (POST, (9, 9))] for number in range(6)})
    near.ended(bytes([5]))
    assert near.ended_by["outline"] == 1
    near.begin()
    assert not near.stood and near.ended_by["outline"] == 1


def test_a_picture_that_shows_how_another_is_to_look_says_how_far_it_is():
    near, small, large = HowNear(), _thing(["121", "212", "121"]), _thing(["111", "111", "111"])
    for number in range(4):
        picture = np.zeros((20, 20), np.int16)
        picture[1:4, 1:4] = [[1, 2, 1], [2, 1, 2], [1, 2, 1]]
        picture[10:13, 10:13] = 1
        for down, across in ((0, 1), (1, 0), (1, 2), (2, 1))[:number]:
            picture[10 + down, 10 + across] = 2
        near.saw(bytes([number]), [(small, (1, 1)), (large, (10, 10))], picture)
    near.cost(1)
    assert near.nearest([bytes([number]) for number in range(4)]) == {bytes([3])} and near.going_by[0] == "look"


# -- what a press is known to do -----------------------------------------------------------------------------------------------------------


def _bridge(down, her=(9, 1), button=(1, 1)):
    picture = np.zeros((12, 12), np.int16)
    picture[button] = 7
    picture[5:7, 4:8] = 3 if down else 8
    picture[her] = 2
    return picture


def test_a_press_whose_part_looks_as_before_is_foretold_wherever_she_stands():
    known, at, nothing = KnownPresses(), (1, 1), np.zeros((12, 12), bool)
    assert not known.is_foretold(at, _bridge(False))
    known.pressed(at, _bridge(False), _bridge(True), nothing)
    assert known.is_foretold(at, _bridge(False, her=(9, 7))) and not known.is_foretold(at, _bridge(True, her=(9, 7)))
    known.pressed(at, _bridge(True), _bridge(False), nothing)
    assert known.is_foretold(at, _bridge(True, her=(8, 3)))
    # She stands on it herself: what comes of it then has not been seen.
    assert not known.is_foretold(at, _bridge(True, her=(5, 5)))


def test_a_press_that_came_to_two_things_is_not_foretold():
    known, at, nothing = KnownPresses(), (1, 1), np.zeros((12, 12), bool)
    known.pressed(at, _bridge(False), _bridge(True), nothing)
    known.pressed(at, _bridge(False), _bridge(False), nothing)
    assert not known.is_foretold(at, _bridge(False))
    known.begin()
    assert not known.seen and not known.is_foretold(at, _bridge(False))


def test_what_only_counts_is_no_part_of_what_a_press_does():
    known, at, counts = KnownPresses(), (1, 1), np.zeros((12, 12), bool)
    counts[11] = True
    before, after = _bridge(False), _bridge(True)
    after[11, 3] = 9
    known.pressed(at, before, after, counts)
    now = _bridge(False)
    now[11, :6] = 9
    assert known.is_foretold(at, now)


def test_what_a_piece_lies_on_is_the_colour_most_squares_round_it_are_of():
    picture = np.zeros((10, 10), np.int16)
    picture[2:8, 2:8] = 4
    picture[4:6, 4:6] = 9
    picture[0, 0] = 9
    on = {patch.middle: lies_on(patch, picture) for patch in patches(picture) if patch.colour == 9}
    assert set(on.values()) == {4, 0} and on[0, 0] == 0
