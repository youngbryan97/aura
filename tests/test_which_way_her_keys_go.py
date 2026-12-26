"""Keys that go another way than they are named for, and what a loss says of the colours that go by the clock."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.what_goes_by_the_clock import ByTheClock
from core.agency.which_way_a_key_goes import WhichWayAKeyGoes
from tests.fixtures.worlds_that_wait import Door
from tests.fixtures.worlds_that_wait_the_ninth import Sentry, Toll
from tests.fixtures.worlds_that_wait_the_seventh import Boots

pytestmark = pytest.mark.unit
KEYS = ("up", "down", "left", "right")
#: The way each key takes her, a quarter round from its name.
ROUND = {"up": "left", "left": "down", "down": "right", "right": "up"}
STEP = {"up": (-4, 0), "down": (4, 0), "left": (0, -4), "right": (0, 4)}


def _after(ways, kind="a thing"):
    read = WhichWayAKeyGoes(KEYS)
    for key in KEYS:
        read.saw(key, [(kind, STEP[ways[key]])] if key in ways else [])
    return read


def test_the_ways_are_read_from_what_goes_at_each_key():
    read = _after(ROUND)
    assert read.goes == ROUND
    assert read.key("up") == "right" and read.named("right") == "up"


def test_keys_that_go_as_they_are_named_are_left_as_they_are():
    assert _after({key: key for key in KEYS}).goes == {}


def test_what_goes_the_same_way_at_every_key_answers_to_none():
    assert _after(dict.fromkeys(KEYS, "left")).goes == {}


def test_a_key_not_seen_to_go_is_taken_for_the_way_back_of_its_opposite():
    read = _after({"up": "left", "left": "down"})
    assert read.goes == ROUND and read.sure == {"up", "left"}


def test_a_key_that_did_nothing_where_its_way_was_open_is_for_another():
    seen = {"up": "left", "left": "up"}
    read = _after(seen)
    assert (read.goes["down"], read.goes["right"]) == ("right", "down")
    assert read.did_nothing(5, "down", {"right"})
    assert (read.goes["down"], read.goes["right"]) == ("down", "right")


def test_one_that_goes_otherwise_does_not_overturn_the_names_that_stand():
    read = _after({key: key for key in KEYS})
    for key, by in (("up", "down"), ("left", "right")):
        read.saw(key, [("another", STEP[by])])
    assert read.goes == {}


@pytest.mark.parametrize(("world", "acts"), [(Door, 90), (Toll, 110), (Boots, 80), (Sentry, 110)])
def test_a_world_is_finished_with_its_keys_a_quarter_round(world, acts):
    world = world()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while not world.won and world.acts < acts and (act := her.next()) is not None:
        world.act(ROUND.get(act.key, act.key), act.at)
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    assert world.won


def _tries():
    """A light that goes along a row of five and comes to her at the third act. She stands at the right end of it."""
    clock, hers = ByTheClock(), {(0, 4)}

    def picture(moment):
        row = np.zeros((2, 5), int)
        row[0, 2 + moment if moment else 2] = 7
        row[1, 0] = moment % 2 * 3
        return row

    clock.begin(picture(0), hers, again=False)
    clock.acted(picture(1), hers, hers, lost=False)
    clock.acted(picture(2), hers, hers, lost=True)
    clock.begin(picture(0), {(1, 4)}, again=True)
    for moment in (1, 2):
        clock.acted(picture(moment), {(1, 4)}, {(1, 4)}, lost=False)
    clock.begin(picture(0), hers, again=True)
    return clock


def test_what_alone_can_have_been_a_loss_is_known_to_harm_after_it():
    clock = _tries()
    perils = clock.perils()
    assert clock.harms == {7}
    assert perils is not None and (0, 4) in perils[0][2] and (0, 4) not in perils[0][1]


def test_what_the_clock_foretold_is_no_doing_of_hers():
    clock = _tries()
    shown = clock.at(1)
    assert (0, 3) in clock.foretold(np.where(shown < 0, 0, shown), 1)
