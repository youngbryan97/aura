"""What her player for worlds that wait learns of one, piece by piece: each rule told a few acts, and asked what it makes of them."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.how_another_goes import HowAnotherGoes
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_answers_as_one import AnswersAsOne
from core.agency.what_bears_her import Bearing
from core.agency.what_goes_by_the_clock import ByTheClock
from core.agency.what_opens_it import Taken, WhatOpensThem
from core.agency.what_two_alike_become import Becoming
from tests.fixtures.worlds_that_wait_dressed import Dressed
from tests.fixtures.worlds_that_wait_the_eighth import EIGHTH
from tests.fixtures.worlds_that_wait_the_fifth import FIFTH
from tests.fixtures.worlds_that_wait_the_ninth import NINTH
from tests.fixtures.worlds_that_wait_the_seventh import SEVENTH
from tests.fixtures.worlds_that_wait_the_sixth import SIXTH
from tests.fixtures.worlds_that_wait_the_tenth import TENTH

pytestmark = pytest.mark.unit

LATER = {**FIFTH, **SIXTH, **SEVENTH, **EIGHTH, **NINTH, **TENTH}
#: Those of the later sets that she finishes whole, and in few enough acts to be played here every time.
FINISHED = ("tumbled", "beams", "rolls", "blinks", "rises", "shoots", "belts", "oneway", "follower", "levers", "dig", "drops", "wind", "floats",
            "vault", "locks", "turned", "boots", "boxfall", "house", "works", "cellar", "woods", "opposite", "sentry", "tilts", "sorts", "toll", "weights",
            "cursor", "grows", "crew", "upside", "crush", "yard", "mixes")


def _played(world, most=260):
    """How many stages of it she finishes."""
    her, ends = WorldSeenInParts(keys=world.keys, presses=world.presses), 0
    her.see(world.draw(), 0)
    while not world.won and world.acts < most and (act := her.next()) is not None:
        was = world.stage
        world.act(act.key, act.at)
        ends += world.stage != was
        if world.won:
            break
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return ends


@pytest.mark.parametrize("name", FINISHED)
def test_the_later_worlds_are_finished(name):
    world = LATER[name]()
    assert _played(world) == len(world.maps)


@pytest.mark.parametrize("name", ["house", "opposite", "tilts", "locks"])
def test_another_drawing_of_the_same_world_is_finished_too(name):
    """Things of several colours on a floor with a pattern, in a frame, with a bar that grows shorter at every act."""
    world = Dressed(LATER[name]())
    assert _played(world) == len(world.maps)


def _thing(colour, tall=2, wide=2):
    return Shape(tuple(((down, across), colour) for down in range(tall) for across in range(wide)))


def test_a_press_on_a_mark_is_a_press_on_the_card_it_is_drawn_on():
    picture = np.zeros((12, 12), np.int16)
    picture[2:8, 2:8] = 4
    picture[4:6, 4:6] = 6
    after = np.where(picture == 4, 11, picture)
    cards = AnswersAsOne()
    assert cards.whole(picture, (4, 4), 0) is None
    assert cards.pressed((4, 4), picture, after, 0, 36)
    assert cards.whole(picture, (4, 4), 0).box == (2, 2, 8, 8)


def test_a_mark_that_answers_for_itself_is_no_part_of_a_card():
    picture = np.zeros((12, 12), np.int16)
    picture[2:8, 2:8] = 4
    picture[4:6, 4:6] = 6
    after = np.where(picture == 6, 11, picture)
    assert not AnswersAsOne().pressed((4, 4), picture, after, 0, 36)


def test_a_second_press_that_took_the_first_back_twice_is_foreseen():
    cards = AnswersAsOne()
    foreseen = [cards.came_of(*one, "coloured") for one in [("a", 1, "b"), ("b", 1, "a"), ("a", 2, "c"), ("c", 2, "a"), ("a", 3, "d")]]
    assert foreseen[-1] and not foreseen[0]
    cards.came_of("d", 3, "e", "coloured")
    assert not cards.came_of("e", 4, "f", "coloured")


def _by_the_clock(tries, moments):
    """A light that is on at every third act, on the squares she has to cross. In each try she is there as it goes on and loses."""
    clock = ByTheClock()
    for number in range(tries):
        clock.begin(_light(0), {(0, 0)}, again=number > 0)
        for moment in range(1, moments):
            lost = number > 0 and moment == 3
            clock.acted(_light(moment), {(2, 2)} if lost else {(0, moment % 2)}, set(), lost)
            if lost:
                break
    return clock


def _light(moment):
    picture = np.zeros((4, 4), np.int16)
    picture[2, 2] = 8 if moment % 3 == 0 else 0
    return picture


def test_what_comes_round_is_known_to_and_what_she_lost_on_is_kept_from_under_her():
    clock = _by_the_clock(tries=3, moments=12)
    assert clock.round() == 3 and clock.harms == set()
    clock.begin(_light(0), {(0, 0)}, again=True)
    perils, then, goes = clock.perils()
    assert clock.harms == {8} and then == 0 and goes[2, 2] and goes.sum() == 1
    assert [(2, 2) in at for at in perils] == [True, False, False]


def test_what_two_tries_show_otherwise_is_no_clock():
    clock = ByTheClock()
    for number, moment in ((0, 0), (1, 1)):
        clock.begin(_light(1), {(0, 0)}, again=number > 0)
        clock.acted(_light(moment), {(0, 0)}, set(), False)
    assert clock.loose[2, 2] and clock.loose.sum() == 1


def test_a_door_opens_by_what_was_taken_each_time_it_let_her_in():
    door, key, coin = _thing(6, 4, 4), _thing(6), _thing(11)
    opens = WhatOpensThem()
    without, with_it = Taken(Counter([coin]), Counter([key])), Taken(Counter([coin, key]), Counter())
    for taken in (without, with_it):
        opens.there_are(taken)
    opens.kept_her_out(door, without)
    assert opens.may_have_changed(door, with_it)
    opens.let_her_in(door, with_it)
    assert opens.lets_in(door, with_it) and opens.lets_in(door, without) is False


def test_what_comes_after_her_is_known_after_a_few_steps_of_it():
    seen, its, hers = HowAnotherGoes(), (0, 0), (6, 6)
    for step in ((0, 1), (1, 0), (0, 1), (-1, 0), (0, 1), (1, 0)):
        now = hers[0] + step[0], hers[1] + step[1]
        down, across = now[0] - its[0], now[1] - its[1]
        to = (its[0] + 1, its[1]) if abs(down) >= abs(across) else (its[0], its[1] + 1)
        seen.saw(its, to, hers, now, step, lambda _at: True)
        its, hers = to, now
    assert seen.way is not None and seen.way.rule.how == "to"


def test_she_falls_until_something_is_under_her_and_hops_only_from_there():
    falls = Bearing((1, 0), on=True)

    def free(at):
        return 0 <= at[0] < 5

    assert falls.goes((1, 0), (0, 1), free) == (4, 1)
    assert falls.goes((4, 0), (-1, 0), free) == (3, 0)
    assert falls.goes((2, 0), (-1, 0), free) == (4, 0)


def _with(*things):
    picture = np.zeros((16, 16), np.int16)
    for colour, side, down, across in things:
        picture[down:down + side, across:across + side] = colour
    return picture


def test_what_was_lost_of_what_is_to_be_made_is_noticed_and_comes_first_the_next_time():
    becoming, four = Becoming(), [(6, 1, 2, 2), (6, 1, 2, 6), (6, 1, 12, 2), (6, 1, 12, 12)]
    made = becoming.saw(_with(*four), _with((7, 2, 2, 4), *four[2:]), 0)
    assert [at for _kind, at in made] == [(2, 4)] and not becoming.lost
    becoming.saw(_with((7, 2, 2, 4), *four[2:]), _with((7, 2, 2, 4), four[2]), 0)
    assert becoming.lost == [(12, 12)]
    becoming.begin(ended=False)
    assert (12, 12) in becoming.to_bring_together(_with(*four), 0)[0][1:]
