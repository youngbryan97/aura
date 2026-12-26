"""What is only trim, what is missing in a row, where a place lies inside its frame, and which figures of a picture are one thing each."""
from __future__ import annotations

import numpy as np
import pytest

from core.perception.a_gap_in_a_row import gaps_in_rows
from core.perception.a_picture_that_waits import ground_of_the_place, the_place, whole_things
from core.perception.what_is_drawn_together import AsWholes
from core.perception.what_is_laid_in_cells import without_gaps
from core.perception.what_is_only_trim import OnlyTrim, the_view_went_on, without_small_marks

pytestmark = pytest.mark.unit


def _wire(gaps=()):
    picture = np.zeros((16, 40), int)
    for number in range(9):
        if number not in gaps:
            picture[9:11, 4 * number + 1:4 * number + 3] = 7
    return picture


def test_one_that_is_missing_in_a_row_of_like_marks_is_a_gap():
    assert gaps_in_rows(_wire(gaps=(4,)), 0) == [(9, 17, 2, 2)]
    assert gaps_in_rows(_wire(gaps=(2, 6)).T, 0) == [(9, 9, 2, 2), (25, 9, 2, 2)]


def test_a_row_with_nothing_missing_has_no_gap_nor_has_one_with_something_lying_there():
    assert gaps_in_rows(_wire(), 0) == []
    covered = _wire(gaps=(4,))
    covered[8:12, 16:20] = 5
    assert gaps_in_rows(covered, 0) == []


def test_marks_that_are_not_evenly_spaced_make_no_row():
    picture = np.zeros((16, 40), int)
    for across in (1, 6, 14, 31):
        picture[9:11, across:across + 2] = 7
    assert gaps_in_rows(picture, 0) == []


def test_small_marks_go_into_what_they_lie_in():
    picture = np.zeros((30, 30), int)
    picture[5:20, 5:20] = 4
    picture[8, 8] = picture[25, 25] = 9
    plain = without_small_marks(picture)
    assert set(np.unique(plain).tolist()) == {0, 4}
    assert plain[8, 8] == 4 and plain[25, 25] == 0


def test_the_ground_is_that_of_the_place_inside_its_frame():
    picture = np.full((40, 40), 5)
    picture[8:32, 8:32] = 0
    picture[12:16, 12:16] = 3
    assert ground_of_the_place(picture) == 0
    assert the_place(picture) == (8, 8, 32, 32)


def test_a_view_that_goes_on_is_told_from_one_that_stays():
    rng = np.random.default_rng(3)
    land = rng.integers(0, 6, (40, 60))
    assert the_view_went_on(land[:, 0:40], land[:, 4:44])
    still = land[:, 0:40].copy()
    still[4:8, 4:8] = 9
    assert not the_view_went_on(land[:, 0:40], still)


def _figure(kind):
    """Three figures of two colours each, five by five."""
    look = np.full((5, 5), 2)
    look[0, :] = look[4, :] = look[:, 0] = look[:, 4] = 3 + kind
    look[2, 1 + kind] = 9
    return look


def _board(kinds):
    picture = np.zeros((40, 40), int)
    for number, kind in enumerate(kinds):
        down, across = 3 + 9 * (number // 4), 3 + 9 * (number % 4)
        picture[down:down + 5, across:across + 5] = _figure(kind)
    return picture


def test_figures_that_are_there_over_and_over_are_one_thing_each_from_the_first_look():
    wholes = AsWholes()
    wholes.begins(_board([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]), 0)
    seen = wholes.seen(_board([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]), 0, None)
    looks = {tuple(sorted(set(thing.values()))) for thing in whole_things(seen, 0)}
    assert len(looks) == 3
    assert all(len(look) == 1 for look in looks)


def test_the_figures_of_a_board_fill_its_cells():
    picture = np.zeros((40, 40), int)
    for number in range(16):
        down, across = 4 + 8 * (number // 4), 4 + 8 * (number % 4)
        picture[down:down + 6, across:across + 6] = 3 + number % 3
    filled = without_gaps(picture, 0)
    assert (filled[4:36, 4:36] != 0).mean() > (picture[4:36, 4:36] != 0).mean()
    assert set(np.unique(filled).tolist()) == set(np.unique(picture).tolist())


def test_marks_that_never_change_are_trim_until_one_does():
    picture = np.zeros((40, 40), int)
    picture[10:30, 10:30] = 4
    for down in range(12, 30, 6):
        for across in range(12, 30, 6):
            picture[down, across] = 8
    trim = OnlyTrim()
    trim.begins(picture, 0, 4)
    assert trim.holds(picture, 0)
    assert set(np.unique(trim.without(picture, 0)).tolist()) <= {0, 4, 8}
