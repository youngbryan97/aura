"""A stage of another size, and a thing that lies partly off the picture, stop no part of hers that works something out from them."""
import numpy as np

from core.agency.what_is_made_of_a_part import MadeOfAPart
from core.agency.what_lies_there_then import _lies_at

PRESS = ("press", (1, 1))


def _with(size, colour):
    picture = np.zeros((size, size), np.int8)
    picture[4:6, 4:6] = colour
    return picture


def test_what_was_seen_in_a_smaller_stage_is_left_out_of_a_larger_one():
    made = MadeOfAPart()
    made.begin(_with(8, 0))
    made.saw(PRESS, _with(8, 0), _with(8, 3))
    made.begin(_with(12, 0))
    made.saw(PRESS, _with(12, 0), _with(12, 5))

    learned = made._of((4, 4, 2, 2), (0, 0, 2, 2), np.zeros((12, 12), bool))

    assert learned.told == len(made.seen) == 2
    assert {one.shape for one in learned.rests.values()} == {(12, 12)}


def test_a_part_shown_larger_than_what_is_left_of_the_picture_is_not_compared():
    made = MadeOfAPart()
    made.begin(_with(8, 0))
    made.saw(PRESS, _with(8, 0), _with(8, 3))
    shown = [((7, 7, 2, 2), np.full((2, 2), 3, np.int8), (0, 0, 2, 2))]

    assert made.next(_with(8, 0), np.zeros((8, 8), bool), shown) is None


def test_a_square_off_the_picture_is_not_there():
    there = np.ones((3, 3), bool)

    assert _lies_at(there, (2, 2))
    assert not any(_lies_at(there, place) for place in ((3, 0), (0, 3), (-1, 0), (0, -1)))
