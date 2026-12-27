"""A key that puts her back and leaves one like her: what is learned of it, and what it is good for."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.one_in_her_place import A_LITTLE_LATER, InHerPlace
from core.agency.the_rules_of_a_waiting_world import Shape
from tests.fixtures.worlds_that_wait_the_twenty_fifth import TWENTY_FIFTH

pytestmark = pytest.mark.unit

HERS = Shape.of({(0, 0): 2, (0, 1): 2, (1, 0): 2})[0]
BEGAN, PLATE, FAR = (1, 1), (1, 6), (5, 6)


def _picture(*others, hers=None):
    """An empty floor of zeros, with those that are left drawn in a colour of their own."""
    picture = np.zeros((9, 12), np.int16)
    for at, colour in [*((other, 7) for other in others), *([(hers, 2)] if hers else [])]:
        for place in HERS.squares(at):
            picture[place] = colour
    return picture


class _Goes:
    """She goes about, and every act is told as her player tells it."""

    def __init__(self) -> None:
        self.there, self.at = InHerPlace(), BEGAN

    def goes(self, *places, others=()):
        for to in places:
            self._acts("right", None, to, others)

    def presses(self, key="act", to=BEGAN, others=()):
        self._acts(key, None, to, others)

    def _acts(self, key, step, to, others):
        self.there.called_back = False
        self.there.set_her_back(key, step, self.at, to, BEGAN)
        self.there.saw(key, self.at, to, HERS, _picture(*others), _picture(*others, hers=to), 0)
        self.at = to


def _left_at_the_plate():
    she = _Goes()
    she.goes((1, 2), (1, 4), PLATE)
    she.presses()
    she.goes((2, 1), (3, 1))
    return she


# -- which key it is -----------------------------------------------------------------------------------------------------------------------


def test_a_key_that_only_puts_her_back_leaves_nobody():
    she = _left_at_the_plate()
    she.goes(*[(3, 2 + turn) for turn in range(2 + A_LITTLE_LATER)])
    assert she.there.sets_back == {"act"} and she.there.key is None and not she.there.due and not she.there.stand


def test_one_that_comes_to_stand_where_she_pressed_it_is_left_by_that_key():
    she = _left_at_the_plate()
    assert she.there.key is None and set(she.there.due) == {PLATE}
    she.goes((4, 1), others=[PLATE])
    assert she.there.key == "act" and set(she.there.stand) == {PLATE} and she.there.leaves_another()


def test_it_is_not_counted_on_before_it_has_gone_all_the_way_she_went():
    she = _left_at_the_plate()
    assert she.there.due[PLATE].took == 3
    she.goes((4, 1), others=[(1, 4)])
    assert not she.there.stand
    early = _Goes()
    early.goes(PLATE, (1, 8), PLATE)
    early.presses()
    early.goes((2, 1), others=[PLATE])
    assert not early.there.stand
    early.goes((3, 1), others=[(1, 8)])
    early.goes((4, 1), others=[PLATE])
    assert set(early.there.stand) == {PLATE}


def test_a_key_that_takes_her_elsewhere_at_another_time_does_not_put_her_back():
    she = _Goes()
    she.goes(PLATE)
    she.presses()
    she.goes(FAR)
    she.presses(to=(5, 1))
    assert not she.there.sets_back and she.there.not_so == {"act"} and not she.there.called_back


def test_the_ways_she_goes_are_never_taken_for_it():
    she = _Goes()
    she.goes(PLATE, BEGAN)
    assert not she.there.sets_back and not she.there.due


# -- several of them -----------------------------------------------------------------------------------------------------------------------


def test_those_that_stand_there_set_out_again_with_every_one_that_is_left():
    she = _left_at_the_plate()
    she.goes((4, 1), FAR, others=[PLATE])
    she.presses(others=[PLATE])
    assert list(she.there.due) == [PLATE, FAR] and she.there.due[PLATE].again and not she.there.due[FAR].again and not she.there.stand
    she.goes((2, 1), (3, 1), (3, 2), others=[PLATE])
    assert set(she.there.stand) == {PLATE} and she.there.left == {("act", 0): 1}
    she.goes((3, 3), (3, 4), others=[PLATE, FAR])
    assert set(she.there.stand) == {PLATE, FAR} and she.there.left == {("act", 0): 1, ("act", 1): 1}


def test_what_has_gone_from_there_stands_there_no_more():
    she = _left_at_the_plate()
    she.goes((4, 1), others=[PLATE])
    she.goes((5, 1))
    assert not she.there.stand and PLATE in she.there.just_now


# -- played --------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TWENTY_FIFTH))
def test_the_twenty_fifth_set_is_finished(name):
    world = TWENTY_FIFTH[name]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while not world.won and world.acts < 150 and (act := her.next()) is not None:
        world.act(act.key, act.at)
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    assert world.won
