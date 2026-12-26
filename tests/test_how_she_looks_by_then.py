"""What makes her look otherwise on her way, and what that opens to her: known before she sets out.

LIVE 2026-12-26: she could be painted and then let in by a gate, and planned each by itself. Where what she goes on with ran out on the
way, she had no way of knowing it, and went the same way to the same end six times.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.how_a_waiting_world_goes import World
from core.agency.how_she_looks_by_then import makes_her_look, the_looks_of_hers
from core.agency.the_rules_of_a_waiting_world import Rules, Shape, Standing
from core.agency.what_lies_there_then import Floor
from core.agency.what_opens_it import Taken, WhatOpensThem
from tests.fixtures.worlds_that_wait_and_grow import GROWING
from tests.test_worlds_that_grow_with_every_stage import _of, _played

pytestmark = pytest.mark.unit


def _square(colour, dot=None):
    return Shape(tuple(((down, across), dot if dot is not None and (down, across) == (1, 1) else colour) for down in range(3) for across in range(3)))


PLAIN, PAINTED, PAD, COIN = _square(2), _square(2, 13), _square(13), _square(10)
GATE = 7

LEARNS = """
#########
#@..#...#
#...3.G.#
#.1.#...#
#########"""
FAR = """
############
#@........1#
#.##########
#.......3.G#
############"""


def _ways(world, now, onto):
    """The way that she would go onto those squares, in her head."""
    return world.way(now, ["up", "down", "left", "right"], lambda _was, then, _key, _sure: not onto.isdisjoint(world.hers(then)))


def test_she_goes_by_the_paint_and_on_through_what_it_opens_at_one_go():
    """The way out lies past a gate that lets her in painted and not as she is. She finds that out in the second stage, and from then on one
    plan holds the whole of it."""
    plans = []

    def each(her):
        if her.stage == 2 and her.at == her.first and her.body is not None:
            world, now, _numbers = her._world()
            out = {place for kind, at in her.things if at[1] > 45 and at[0] > 10 for place in kind.squares(at)}
            plans.append((len(world.wears), _ways(world, now, out)))

    ends, _her = _played(_of(LEARNS, FAR, FAR), 120, each)
    assert len(ends) == 3 and ends[2] - ends[1] <= 30
    looks, way = plans[0]
    assert looks == 2 and way is not None and way[-1][1].worn == 1


def test_a_thing_that_makes_her_look_otherwise_does_so_wherever_she_comes_onto_it():
    rules = Rules(kept_out=Counter({GATE: 1}), let_in=Counter({5: 3}))
    rules.changes_her[PAD] = PAINTED
    looked = {PAINTED: (Counter(), set(), Counter({GATE: 1}), set())}
    looks = the_looks_of_hers(rules, PLAIN, looked, {}, {}, [PAD, COIN])
    assert [one.shape for one in looks] == [PLAIN, PAINTED]
    assert looks[0].kept_out[GATE] and not looks[1].kept_out[GATE] and looks[1].let_in[GATE]
    there = makes_her_look(rules, looks, [(PAD, (10, 10)), (COIN, (20, 20))])
    assert there[10, 10] == there[8, 12] == 1 and (20, 20) not in there and (13, 10) not in there


def test_a_box_stays_in_her_way_once_she_is_painted():
    """She looks first whether she could come there were there nothing to shove. What she worked out so, painted, was then used with the box there."""
    rules = Rules(let_in=Counter({5: 9}), pushed={COIN})
    rules.changes_her[PAD] = PAINTED
    for key, step in {"left": (0, -3), "right": (0, 3)}.items():
        rules.steps[key][step] = 5
    picture = np.full((3, 21), 5)
    looks = the_looks_of_hers(rules, PLAIN, {}, {}, {}, [PAD])
    world = World(rules, Floor(picture, PLAIN, 5, rules), (COIN,), wears=looks, puts_on=makes_her_look(rules, looks, [(PAD, (0, 3))]))
    now = Standing((0, 0), "right", None, ((0, 9),))
    way = world.way_there(now, ("left", "right"), lambda _was, then, _key, _sure: then.at == (0, 12))
    assert way is not None and [then.things for _key, then in way] == [((0, 9),), ((0, 9),), ((0, 12),), ((0, 15),)]
    assert all(then.worn == 1 for _key, then in way)


def test_where_nothing_there_changes_her_there_is_but_the_look_she_has():
    rules = Rules()
    rules.changes_her[PAD] = PAINTED
    assert the_looks_of_hers(rules, PLAIN, {}, {}, {}, [COIN]) == () and the_looks_of_hers(rules, PAINTED, {}, {}, {}, [PAD]) == ()


def test_what_was_shut_to_her_for_want_of_something_may_go_by_her_colours():
    """It let her in once she had a coin and kept her out without one, both times in the same colours. In others that is an open question."""
    opens, had, not_had = WhatOpensThem(), Taken(Counter({COIN: 1}), Counter(), PLAIN.colours), Taken(Counter(), Counter({COIN: 1}), PLAIN.colours)
    opens.there_are(had)
    opens.let_her_in(PAD, had)
    opens.kept_her_out(PAD, not_had)
    assert opens.lets_in(PAD, had) is True and opens.lets_in(PAD, not_had) is False
    assert opens.lets_in(PAD, Taken(Counter(), Counter({COIN: 1}), PAINTED.colours)) is None


@pytest.mark.parametrize(("name", "most"), [("grown13", 200), ("grown14", 340), ("grown15", 390)])
def test_every_stage_is_ended_where_paint_gates_and_little_to_go_on_with_meet(name, most):
    """She was left in the last or the last but one of each, and did the same there until her acts were up."""
    world = GROWING[name]()
    assert len(_played(world, most)[0]) == len(world.maps)
