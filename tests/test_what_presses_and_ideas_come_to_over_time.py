"""What a press or an idea has come to is kept: which wait after having come to nothing, which come first, and what of a thing kept her out."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.a_world_that_waits import A_FEW, Act, WorldThatWaits
from core.agency.the_rules_of_a_waiting_world import Rules, Shape
from core.agency.what_lies_there_then import THING, Floor
from core.agency.what_stands_there import ANYWHERE

pytestmark = pytest.mark.unit

GROUND, PLATE, GATE, RED, BLUE = 0, 7, 9, 11, 6
HERE, THERE = (3, 3), (3, 9)


def _tiles(left=RED, right=BLUE):
    picture = np.full((12, 14), GROUND, np.int16)
    picture[2:5, 2:5], picture[2:5, 8:11] = left, right
    return picture


def _looking_at(picture):
    world = WorldThatWaits(keys=("up", "down", "left", "right"), presses=True)
    world.see(picture, 0)
    return world


def _likely(world, picture, rank, at):
    return world._as_it_has_answered(world.state(picture), rank, Act("press", at))


def test_a_place_is_the_less_likely_the_more_often_nothing_came_of_it():
    world = _looking_at(picture := _tiles())
    before = _likely(world, picture, 2, HERE)
    world.silent_at[HERE] += 3
    assert _likely(world, picture, 2, HERE) == before + 3 and _likely(world, picture, 2, THERE) == before


def test_a_place_that_has_answered_stays_likely():
    world = _looking_at(picture := _tiles())
    world.silent_at[HERE] += 3
    world.answered_at.add(HERE)
    assert _likely(world, picture, ANYWHERE, HERE) == 1


def test_a_press_that_lost_the_stage_comes_last_until_something_else_lies_there():
    world = _looking_at(picture := _tiles())
    world.answered_at.add(HERE)
    world.lost_at[HERE] = Counter({world._pressed_on(picture, HERE).kind: 2})
    assert _likely(world, picture, 1, HERE) == 3
    assert _likely(world, _tiles(left=BLUE), 1, HERE) == 1


def test_ideas_that_came_to_nothing_wait_until_as_much_has_been_spent_on_what_is_untried():
    world, idea = _looking_at(_tiles()), WorldThatWaits._press_what_is_new
    world.goes_in_vain[idea.__name__] = 2
    world.in_vain_by[idea.__name__] = A_FEW - 1
    assert not world._has_had_its_share(idea)
    world.in_vain_by[idea.__name__] = A_FEW
    assert world._has_had_its_share(idea)
    world.went_to_try = 1
    assert not world._has_had_its_share(idea)


def test_an_idea_that_has_cost_nothing_does_not_wait_for_those_that_have():
    world = _looking_at(_tiles())
    world.goes_in_vain["_go_everywhere"] = 2
    world.in_vain_by["_go_everywhere"] = 10 * A_FEW
    assert world._has_had_its_share(WorldThatWaits._go_everywhere) and not world._has_had_its_share(WorldThatWaits._press_what_is_new)


def test_what_a_stage_has_ended_by_may_cost_her_a_few_more():
    world, idea = _looking_at(_tiles()), WorldThatWaits._press_what_is_new
    world.ended_by = [idea.__name__]
    world.goes_in_vain[idea.__name__] = 2
    world.in_vain_by[idea.__name__] = A_FEW
    assert not world._has_had_its_share(idea)
    world.in_vain_by[idea.__name__] = A_FEW + 1
    assert world._has_had_its_share(idea)


def test_one_long_way_that_came_to_nothing_is_no_proof_against_an_idea():
    world, idea = _looking_at(_tiles()), WorldThatWaits._go_everywhere
    world.in_vain_by[idea.__name__], world.goes_in_vain[idea.__name__] = 10 * A_FEW, 1
    assert not world._has_had_its_share(idea)
    world.goes_in_vain[idea.__name__] = 2
    assert world._has_had_its_share(idea)


def _plate_and_gate():
    """A plate of three squares by three, a line of three, and a gate of three by three."""
    squares = {(down, across): PLATE for down in range(3) for across in range(3)}
    squares |= {(1, across): PLATE for across in range(3, 6)}
    return Shape.of(squares | {(down, across): GATE for down in range(3) for across in range(6, 9)})[0]


def test_two_that_a_line_joins_are_two_parts():
    parts = _plate_and_gate().at_the_ends_of_lines
    assert sorted(sorted(part)[0] for part in parts) == [(0, 0), (0, 6)] and all(len(part) == 9 for part in parts)


def test_a_block_and_a_block_with_a_line_that_leads_nowhere_are_one():
    block = {(down, across): PLATE for down in range(3) for across in range(3)}
    assert Shape.of(block)[0].at_the_ends_of_lines == () == Shape.of(block | {(1, 3): PLATE, (1, 4): PLATE})[0].at_the_ends_of_lines


def test_a_gate_that_kept_her_out_says_nothing_of_its_plate():
    kind, rules = _plate_and_gate(), Rules()
    rules.solid.add(kind)
    picture = np.full((5, 13), GROUND, np.int32)
    for place, colour in kind.squares((1, 2)).items():
        picture[place] = THING + 1
        assert colour in (PLATE, GATE)
    one = Shape.of({(0, 0): RED})[0]
    shut = Floor(picture, one, GROUND, rules, {THING + 1: kind})
    assert shut.opens((2, 9)) is False and shut.opens((2, 3)) is False
    rules.came_against_there[kind].add((1, 6))
    known = Floor(picture, one, GROUND, rules, {THING + 1: kind})
    assert known.opens((2, 9)) is False and known.opens((2, 3)) is None
