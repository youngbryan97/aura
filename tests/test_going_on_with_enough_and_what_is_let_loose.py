"""What she has to go on with runs down, what she lays down frees what it held, and two that look alike go two ways.

Each small map or picture here holds one reading she once had wrong in the worlds that grow with every stage.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_row_that_runs_down import RowThatRunsDown
from core.agency.a_world_that_waits import Act
from core.agency.how_she_goes_as_she_looks import GoesAsSheLooks
from core.agency.like_parts_that_meet import Meeting
from core.agency.one_round_of_them_all import the_shortest_round
from core.agency.the_rules_of_a_waiting_world import Shape
from tests.fixtures.worlds_that_wait_and_grow import GROWING
from tests.test_worlds_that_grow_with_every_stage import SHADES, _begun, _of, _played, _thing

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("name", "most"), [("grown7", 160), ("grown8", 170), ("grown9", 170), ("grows10", 110)])
def test_stages_she_never_ended_or_lost_again_are_ended(name, most):
    world = GROWING[name]()
    assert len(_played(world, most)[0]) == len(world.maps)


def _along(stands, place):
    """Along one line, a step an act."""
    way = 1 if place > stands else -1
    return [("on", at) for at in range(stands + way, place + way, way)]


def _round(start, places, end, fills=(), **left):
    return the_shortest_round(start, places, fills, _along, lambda leg: {at for _key, at in leg}, lambda stands: stands, lambda stands: abs(end - stands), **left)


def test_the_nearest_first_is_not_always_the_shortest_round():
    found = _round(0, [2, -3], 5)
    assert found.acts == 11 and found.first[-1][1] == -3


def test_a_round_goes_by_what_fills_it_where_it_would_run_out():
    assert _round(0, [6], 6, left=4, full=20) is None
    found = _round(0, [6], 6, fills=[-1], left=4, full=20)
    assert found.acts == 8 and found.first[-1][1] == -1
    assert _round(0, [6], 6, fills=[-1], left=9, full=20).acts == 6, "with enough left she does not turn aside"


def test_a_place_that_serves_is_gone_by_only_where_it_does():
    """Two is behind a wall for as long as she has not been at minus one, which opens it."""
    def way(stands, place):
        at, opened = stands
        if place == 2 and not opened:
            return None
        return [("on", (to, opened or to == -1)) for _key, to in _along(at, place)]

    def look(by):
        return the_shortest_round((0, False), [2], (), way, lambda leg: {at for _key, (at, _open) in leg}, lambda stands: stands, lambda _stands: 0, by=by)

    assert look(()) is None
    assert look((-1,)).acts == 4


def _row(there, wide=12):
    picture = np.zeros((4, wide), np.int16)
    picture[0, :] = 5
    picture[0, :there] = 13
    return picture


COUNTS = np.zeros((4, 12), bool)
COUNTS[0, :] = True


def test_how_many_acts_are_left_is_read_off_the_row():
    row = RowThatRunsDown()
    for there in (12, 11, 10):
        row.saw(_row(there), _row(there - 1), COUNTS)
    assert row.left(_row(9), COUNTS) == 9 and row.would_be(_row(9), COUNTS) == 12
    assert row.ran_out(_row(1), COUNTS) and not row.ran_out(_row(2), COUNTS)
    row.saw(_row(3), _row(12), COUNTS)
    assert row.filled


def test_a_row_that_ran_out_and_nothing_came_of_it_says_nothing():
    row = RowThatRunsDown()
    for there in (3, 2, 1):
        row.saw(_row(there), _row(there - 1), COUNTS)
    assert row.harmless and row.left(_row(5), COUNTS) is None


SHORT = """
##########
#@.....s.#
#........#
#........#
#......G.#
##########"""


def test_what_she_came_onto_as_it_ran_out_did_not_undo_her():
    world, seen = _begun(SHORT)
    world.fuels = (6,)
    world.begun()
    seen.see(world.draw(), 0)
    _goes(world, seen, *["right"] * 6)
    assert world.over
    switch = SHADES["s"]
    assert not any(switch in (what.colours if isinstance(what, Shape) else {what}) for what in seen.world.rules.deadly)


TWO_WAYS = """
##########
#.@......#
####.#####
#.m......#
#......n.#
#........#
#G.......#
##########"""


def test_two_that_look_alike_go_each_its_own_way():
    """One goes across and one down, and the last one seen was taken for how both go."""
    world, seen = _begun(TWO_WAYS)
    her, wide = _goes(world, seen, "right", "left"), world.wide
    going = [(kind, at) for kind, at in her.things if kind in her.rules.alive]
    assert len(going) == 2
    foretold = {frozenset(her._its_way(kind, at)[0][1]) for kind, at in going}
    world.act("right")
    there = [{(cell[0] * wide + down, cell[1] * wide + across) for down in range(wide) for across in range(wide)} for cell, _way in world.now.guards]
    assert all(any(squares <= cell for cell in there) for squares in foretold)


HELD = """
#########
#m.b.@..#
#.......#
#G......#
#########"""


def _goes(world, seen, *keys):
    for key in keys:
        world.act(key)
        seen.acted(Act(key), world.draw(), 0, world.over)
    return seen.world


def _held():
    """She stands beside the box, and shoved now it comes to lie against the guard, who has a wall behind it."""
    world, seen = _begun(HELD)
    her = _goes(world, seen, "up", "down", "up", "left")
    (box, _at), (guard, _there) = _thing(her, "b"), _thing(her, "m")
    her.rules.pushed.add(box)
    her.rules.deadly.add(guard)
    return world, seen, box, guard


def test_what_only_her_box_holds_is_loose_as_she_shoves_the_box_off():
    world, seen, _box, guard = _held()
    her = _goes(world, seen, "left")
    (_kind, on), (_guard, at) = _thing(her, "b"), _thing(her, "m")
    assert on == (at[0], at[1] + 5)
    assert guard.squares(on).keys() <= her._its_way(guard, at)[0][1]


def test_a_way_is_dropped_when_one_that_was_to_go_on_was_held():
    world, seen, _box, guard = _held()
    her = seen.world
    at = _thing(her, "m")[1]
    her.seen_going.add((guard, at))
    her.came_by[guard, at] = (0, 5)
    assert (guard, at) in her._to_go_on()
    her.plan.extend((Act("up"), her.at) for _act in range(2))
    _goes(world, seen, "left")
    assert _thing(her, "m")[1] == at and not her.plan


SHOVED = """
#########
#.@.b...#
#####.###
#......G#
#########"""


def test_going_nearer_without_a_way_she_shoves_nothing():
    """What she shoved on the way lay against the wall afterwards, where she could never bring it out again."""
    world, seen = _begun(SHOVED)
    her = _goes(world, seen, "left", "right", "right")
    box, _at = _thing(her, "b")
    beyond = her.at[0], her.at[1] + 100
    her.rules.pushed.add(box)
    act = her._bring_hers(lambda one, _things, _reach: [Meeting(one, beyond, 1.0, 0)], "nearer")
    assert act is None or act.key != "right"


def test_what_she_shoves_is_no_part_of_how_she_looks():
    """In new paint and with a box before her, she and the box were read as one look of hers."""
    def picture(her, box, paint):
        drawn = np.zeros((15, 40), np.int16)
        drawn[5:10, box:box + 5] = 3
        drawn[5:10, her:her + 5] = 2
        if paint:
            drawn[6:9, her + 1:her + 4] = paint
        return drawn

    def looks(others):
        read = GoesAsSheLooks()
        shape = Shape.of({(down, across): 2 for down in range(5) for across in range(5)})[0]
        read.now = read._number(shape, b""), (5, 5)
        read.saw("right", picture(5, 10, 0), picture(10, 15, 2), None, 0, None, None, others)
        return [len(look.drawn) for look in read.looks]

    box = Shape.of({(down, across): 3 for down in range(5) for across in range(5)})[0]
    assert max(looks(())) > 25
    assert max(looks((box,))) == 25


def test_a_box_is_nothing_to_go_and_stand_on():
    world, seen = _begun(SHOVED)
    her = _goes(world, seen, "left", "right")
    box, _at = _thing(her, "b")
    her.things = [(kind, at) for kind, at in her.things if kind == box]
    assert her._go_to_each_thing() is not None
    her.plan.clear()
    her.rules.pushed.add(box)
    assert her._go_to_each_thing() is None


OPEN = """
#########
#..k....#
#.@.....#
#...K.G.#
#########"""


def test_the_way_out_is_found_in_what_it_was_read_as_one_with():
    world, seen = _begun(OPEN)
    her = seen.world
    out, at = _thing(her, "G")
    post = Shape.of({(0, 0): SHADES["g"]})[0]
    beside = at[0], at[1] - 1
    picture = world.draw()
    picture[beside] = SHADES["g"]
    both, where = Shape.of({**out.squares(at), beside: SHADES["g"]})
    her.things = [(both, where) if kind == out else (kind, its) for kind, its in her.things]
    her.ended_on.append(frozenset({out}))
    her._what_ended_one_comes_to_show(picture)
    assert (out, at) in her.things and (post, beside) in her.things and (both, where) not in her.things


def test_a_world_with_two_stages_ends_on_the_same_way_out():
    ends, her = _played(_of(OPEN, OPEN), 60)
    assert len(ends) == 2 and ends[1] - ends[0] <= 8 and not her.rules.deadly
