"""What a press writes is read from what it did, and the shortest run of presses to a shown look is worked out from that."""
from __future__ import annotations

from collections import Counter
from itertools import permutations

import numpy as np

from core.agency.a_world_that_waits import WorldThatWaits
from core.agency.what_a_press_writes import Writing, _comes
from core.agency.what_is_to_match import Area, Control, Matching
from core.perception.a_picture_that_waits import patches

GROUND, WALL, NONE = 0, 5, 1
#: Two frames with room for four cells of three by three: the upper one shows a row, the lower one is written in.
SHOWN, OWN, LEFT = 3, 13, 5


def _row(holds, buttons=((4, 24), (12, 24)), looks=(7, 8)):
    """A row shown, a row written in below it, and a button for each of two colours."""
    picture = np.full((32, 32), GROUND)
    for top, cells in zip((SHOWN, OWN), holds, strict=True):
        picture[top - 1:top + 4, LEFT - 1:LEFT + 13] = WALL
        for number, colour in enumerate(cells):
            picture[top:top + 3, LEFT + 3 * number:LEFT + 3 * number + 3] = colour
    for (across, down), colour in zip(buttons, looks, strict=True):
        picture[down:down + 3, across:across + 3] = colour
    return picture


class _PushesAlong:
    """Each button puts its colour in at the left, and what was there goes along by one."""

    def __init__(self, shown):
        self.shown, self.row, self.writing = shown, [NONE] * 4, Writing()

    def picture(self):
        return _row((self.shown, self.row))

    def press(self, at):
        before = self.picture()
        self.row = [int(before[at])] + self.row[:3]
        return self.writing.pressed(at, before, self.picture(), np.zeros(before.shape, bool))

    def next(self):
        return self.writing.next(self.picture(), self.picture())


FIRST, SECOND = (25, 5), (25, 13)


def test_a_row_that_is_pushed_along_is_filled_as_the_one_above_it_shows():
    world = _PushesAlong([7, 8, 8, 7])
    assert world.next() is None  # Nothing is known of either button yet.
    for at in (FIRST, SECOND, FIRST):
        world.press(at)
    way, why = world.next()
    assert why == "3 presses that write one part as another is"  # The 7 that stands first ends up last.
    assert not any([world.press(at) for at in way])  # Each press comes out as it was foretold.
    assert world.row == world.shown
    assert world.next() is None  # It is made, and is not made again.


def test_the_fewest_presses_are_taken():
    world = _PushesAlong([8, 7, 8, 7])
    for at in (FIRST, SECOND, FIRST):
        world.press(at)
    # The row holds 7 8 7 already: one more press makes it 8 7 8 7.
    assert world.next()[0] == [SECOND]


def test_a_press_that_comes_out_otherwise_than_foretold_is_told_and_the_rest_is_dropped():
    world = _PushesAlong([7, 8, 8, 7])
    for at in (FIRST, SECOND, FIRST):
        world.press(at)
    way, _why = world.next()
    before = world.picture()
    assert world.writing.pressed(way[0], before, before, np.zeros(before.shape, bool))
    assert not world.writing.foretold


def test_a_stray_square_spoils_no_reading():
    generator = np.random.default_rng(3)
    before = generator.integers(1, 6, (3, 10, 10))
    after = before.copy()
    after[:, :, 1:] = before[:, :, :-1]
    after[:, :, 0] = 9
    after[0, 4, 4], after[1, 4, 4] = 7, 8  # One square of a hundred does as it likes.
    comes = _comes(before, after)
    here = np.arange(100).reshape(10, 10)
    told = np.ones((10, 10), bool)
    told[4, 4] = False
    assert (comes.reshape(10, 10)[:, 1:][told[:, 1:]] == here[:, :-1][told[:, 1:]]).all()
    assert (comes.reshape(10, 10)[:, 0] == 100 + 9).all()


def test_what_follows_no_rule_is_not_read():
    generator = np.random.default_rng(4)
    before, after = generator.integers(1, 9, (2, 4, 10, 10))
    assert _comes(before, after) is None


class _Paints:
    """Buttons beside a square of three rows and three columns paint a whole row or a whole column over what was there."""

    ROWS, COLUMNS = {(14, 3): 0, (17, 3): 1, (20, 3): 2}, {(25, 8): 0, (25, 11): 1, (25, 14): 2}

    def __init__(self, shown):
        self.shown, self.holds, self.writing = np.array(shown), np.full((3, 3), NONE), Writing()

    def picture(self):
        picture = np.full((32, 32), GROUND)
        for left, holds in ((7, self.holds), (20, self.shown)):
            picture[12:23, left - 1:left + 10] = WALL
            picture[13:22, left:left + 9] = np.kron(holds, np.ones((3, 3), int))
        for places, colour in ((self.ROWS, 6), (self.COLUMNS, 9)):
            for down, across in places:
                picture[down, across] = colour
        return picture

    def press(self, at):
        before = self.picture()
        if at in self.ROWS:
            self.holds[self.ROWS[at]] = 6
        else:
            self.holds[:, self.COLUMNS[at]] = 9
        return self.writing.pressed(at, before, self.picture(), np.zeros(before.shape, bool))


def test_a_button_drawn_like_one_that_is_known_does_the_same_further_along():
    # The first row and the first column have been pressed; the middle ones have not, and are wanted.
    world = _Paints([[NONE, 9, NONE], [6, 9, 6], [NONE, 9, NONE]])
    lie = {patch.middle for patch in patches(world.picture())}
    assert lie >= {*world.ROWS, *world.COLUMNS}
    world.press((14, 3))
    world.press((25, 8))
    assert world.writing.next(world.picture(), world.picture()) is None  # What was written over cannot be had back from here.
    way, _why = world.writing.from_the_start(world.picture())
    assert way == [(17, 3), (25, 11)]  # The row first: the column lies over it.
    world.holds[:] = NONE
    assert not any([world.press(at) for at in way])
    assert (world.holds == world.shown).all()


def test_all_of_it_goes_when_a_stage_begins():
    world = _PushesAlong([7, 8, 8, 7])
    world.press(FIRST)
    world.writing.begin()
    assert world.next() is None and world.writing.from_the_start(world.picture()) is None


def _five_in_a_row_and_one_apart():
    """Five squares of one size beside one another, each of its own colour, and one like the third of them far from the rest."""
    picture = np.full((40, 40), GROUND)
    for number, colour in enumerate((2, 3, 4, 6, 7)):
        picture[30:33, 5 + 5 * number:8 + 5 * number] = colour
    picture[5:8, 33:36] = 4
    return picture


def _with_one_that_answered(at):
    player = WorldThatWaits(keys=(), presses=True)
    player.picture = player.still = _five_in_a_row_and_one_apart()
    player.buttons_at.add(at)
    player.answered_at.add(at)
    return player, [one for one in patches(player.picture) if one.colour != GROUND]


def test_what_stands_next_to_a_button_is_tried_before_what_is_drawn_like_it_far_away():
    player, choices = _with_one_that_answered((31, 11))
    assert player._next_to_one_that_answers(choices).middle in {(31, 6), (31, 16)}


def test_nothing_is_pressed_for_standing_next_to_another_where_a_press_can_lose_the_stage():
    player, choices = _with_one_that_answered((31, 11))
    player.lost_at[31, 26] = Counter({("a look",): 1})
    assert player._next_to_one_that_answers(choices) is None


def test_two_buttons_of_a_kind_are_always_taken_in_the_same_order():
    buttons = [Control((4, name), (20, across)) for name, across in (("round", 3), ("square", 9), ("round", 15), ("square", 21))]
    kept = []
    for order in permutations(buttons):
        area = Area((2, 2, 8, 26), {3})
        for one in order:
            area.by.add(one)
        kept.append(list(Matching(areas=[area])._controls(area, []).items()))
    assert all(one == kept[0] for one in kept)
