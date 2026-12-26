"""In what order she takes things where one order spoils the stage, and what she learns of an act that was the end of her.

Each of these was found by playing made-up worlds nobody had looked at before.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.a_world_that_waits import Act
from core.agency.one_round_of_them_all import the_shortest_round
from core.perception.what_has_been_seen import the_dark
from tests.test_going_on_with_enough_and_what_is_let_loose import _goes
from tests.test_worlds_that_grow_with_every_stage import _begun, _of, _played, _thing

pytestmark = pytest.mark.unit

A_GUARD_AHEAD = """
########
#@m...##
##.....#
##....G#
########"""

A_PLATE_AND_A_BOX = """
#########
#@......#
#..b.p..#
#.......#
###g#####
#......G#
#########"""

THE_PLATE_IS_IN_THE_WAY = """
#########
#.......#
##..G..o#
#######g#
#...pb..#
#.o#....#
#..#.#@.#
#########"""

THE_SAME_WITH_A_GUARD = """
#########
#.......#
##..G..o#
#######g#
#...pb..#
#.o#.m..#
#..#.#@.#
#########"""


A_PIT_BEYOND_THE_ICE = """
########
#...G..#
###x####
#iii.b@#
#......#
########"""


A_WALL_AGAINST_ITS_LEVER = """
###########
#....#....#
##.#...#..#
##3#w######
#.G#s..@.1#
###########"""

A_PLATE_OF_ITS_COLOUR = """
###########
#.........#
#...p..b..#
#.....@.G.#
#####g#####
#.....o...#
###########"""


A_GATE_IN_A_GUARDS_WAY = """
###########
#..#......#
#..#...G..#
#..#####g##
#..p.n.b.m#
#..#......#
#@.#......#
###########"""

A_SLIDE_OF_ICE = """
#########
#.......#
#...@...#
####i####
####i####
####i####
#......G#
#########"""

A_GATE_AND_A_PLATE = """
###########
#.@..b.p..#
#.........#
########g##
#.G.......#
###########"""

A_LEVER_BEHIND_THE_PLATE = """
###########
#...#..#..#
#...#G.#..#
#####g#####
#.###w##.s#
#.b....p..#
#..@#..#..#
###########"""


A_GUARD_THAT_TURNS = """
#########
#..@....#
#.mb....#
#.......#
#......G#
#########"""


A_GUARD_BEHIND_A_BOX = """
#########
#...#...#
#.m.b...#
#...#...#
#..@...G#
#########"""


A_WAY_ROUND = """
#########
#..o....#
#.@.....#
#.......#
#...G...#
#########"""


A_LONG_HALL = """
#################
#@.....f.......G#
#################"""


def _in_order(ends_after):
    """Two places, a near one and a far one, each a way of its own length from wherever she stands."""
    long = {"near": 1, "far": 4}

    def way(stands, place):
        return [("go", stands)] * (long[place] - 1) + [("go", (*stands, place))]

    return the_shortest_round((), ["near", "far"], (), way, lambda leg: set(leg[-1][1]), lambda stands: stands, ends_after)


def test_a_round_after_which_she_can_still_get_out_goes_first():
    """No way out counted as no way to go, so the round that shut her in was the shortest."""
    found = _in_order(lambda stands: 9 if stands[0] == "far" else None)
    assert found.whole and found.first[-1][1] == ("far",) and found.acts == 14


def test_a_round_that_shuts_her_in_is_told_from_one_that_does_not():
    found = _in_order(lambda _stands: None)
    assert not found.whole and found.first[-1][1] == ("near",)


def test_what_once_went_ahead_of_her_by_itself_is_not_pushed():
    """It went the way she went as she came up behind it, and was planned with as a box from then on."""
    world, seen = _begun(A_GUARD_AHEAD)
    her = _goes(world, seen, "right", "right", "left")
    (guard,) = her.rules.alive
    her.rules.pushed.add(guard)
    her.rules.went_before_her[guard] = 1
    her._was_no_shove([guard])
    assert guard not in her.rules.pushed
    her.rules.pushed.add(guard)
    her.rules.went_before_her[guard] = 3
    her._was_no_shove([guard])
    assert guard in her.rules.pushed


def test_a_key_the_stage_was_lost_by_is_no_way_of_staying_there():
    """She came back to where she had stood, and took the key for one that does nothing."""
    world, seen = _begun(THE_PLATE_IS_IN_THE_WAY)
    her = _goes(world, seen, "up", "left", "right", "down")
    there, now, _numbers = her._world()
    assert there.after(now, "up")[0].at != now.at
    her.lost[her.state(her.picture), Act("up")] = 1
    there, now, _numbers = her._world()
    assert there.after(now, "up")[0] is now
    assert there.after(there.after(now, "left")[0], "up")[0] is not now


def test_what_holds_a_plate_down_is_not_shoved_off_to_see_it_swing():
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her = _goes(world, seen, "right", "down", "right", "right")
    plates = [(kind, at) for kind, at in her.things if ("laid", kind) in her.swings.kinds]
    assert plates and all(her._is_held_down(kind, at) for kind, at in plates)


@pytest.mark.parametrize("last", [THE_PLATE_IS_IN_THE_WAY, THE_SAME_WITH_A_GUARD])
def test_what_lies_beyond_the_box_is_fetched_before_the_box_is_laid_down(last):
    world = _of(A_PLATE_AND_A_BOX, last)
    ends, _her = _played(world, 160)
    assert len(ends) == 2


def test_she_does_not_lose_a_stage_the_same_way_over_and_over():
    world = _of(A_PLATE_AND_A_BOX, THE_SAME_WITH_A_GUARD)
    _ends, her = _played(world, 160)
    assert max(her.lost.values(), default=0) <= 1


def test_a_pit_she_slid_over_behind_the_box_was_filled_by_it():
    """She came two places on, over the ice and the filled pit, and took it that pits do her no harm."""
    world, seen = _begun(A_PIT_BEYOND_THE_ICE)
    her = _goes(world, seen, "left", "left", "down", "left")
    down, across = her.at
    pit = int(her.picture[down - 2 * her.hers.tall, across])
    her.rules.deadly.add(pit)
    her = _goes(world, seen, "up")
    assert her.at == (down - 2 * her.hers.tall, across)
    assert pit in her.rules.filled and pit in her.rules.deadly


def test_an_act_that_takes_her_nowhere_leaves_her_in_the_way_of_what_comes():
    world, seen = _begun(A_GUARD_AHEAD)
    her = _goes(world, seen, "right", "right", "left")
    there, now, _numbers = her._world()
    hers = frozenset(there.hers(now))
    assert replace(there, perils=(), round_from=0).may_stay(now)
    assert replace(there, perils=(hers, frozenset()), round_from=0).may_stay(now)
    assert not replace(there, perils=(frozenset(), hers), round_from=0).may_stay(now)


def test_what_is_held_where_the_clock_says_nothing_is_still_reckoned_with():
    """A box held a guard where it had never stopped before. The clock knew of the places it used to go to, and of no other."""
    world, seen = _begun(A_GUARD_AHEAD)
    her = _goes(world, seen, "right", "right", "left")
    ((guard, at),) = [(kind, at) for kind, at in her.things if kind in her.rules.alive]
    her.rules.deadly.add(guard)
    elsewhere, nowhere = frozenset({(0, 0)}), np.zeros(her.picture.shape, bool)
    told, first = her._foreseen_of_what_goes(((elsewhere, elsewhere), 0, nowhere))
    assert first == 0 and all(elsewhere <= there for there in told)
    assert guard.squares(at).keys() <= told[0]
    assert her._foreseen_of_what_goes(((elsewhere, elsewhere), 0, ~nowhere)) == ((elsewhere, elsewhere), 0)


def test_a_place_that_looks_like_one_that_let_her_in_is_taken_to_be_open():
    """She had gone through a gate held open, and in the next stage did not know whether one that looked just so would let her by."""
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her = _goes(world, seen, "right", "down", "up", "right")
    down, across = her.hers.tall, her.hers.wide
    ((plate, at),) = [(kind, at) for kind, at in her.things if at[0] == 2 * down and at[1] > 3 * across]
    there, now, _numbers = her._world()
    before = now._replace(at=(2 * down, at[1] - at[1] % across - across))
    assert plate not in her.rules.entered and not there.after(before, "right")[1]
    looks = there._looks_at((2 * down, before.at[1] + across))
    her.rules.onto[her.hers, looks] = True
    assert her._world()[0].after(before, "right")[1]
    her.rules.went_by((her.hers, looks, b""), "right", False)
    assert not her._world()[0].after(before, "right")[1]


def test_a_wall_that_opens_as_she_comes_onto_its_lever_is_nothing_she_took():
    """Lever and wall lay against each other and were read as one thing: she took it that she had it now, and began again for more of it."""
    world, seen = _begun(A_WALL_AGAINST_ITS_LEVER)
    her = _goes(world, seen, "left", "left", "left")
    assert her.swings.pieces and not her.rules.taken and not +her.took
    her = _goes(world, seen, "up", "up")
    assert her.at[0] < 3 * her.hers.tall and not her.rules.taken


def test_what_was_to_be_otherwise_from_the_beginning_is_tried_once_from_there():
    world, seen = _begun(A_WALL_AGAINST_ITS_LEVER)
    her = _goes(world, seen, "left", "left")
    assert her._again_once_if(lambda: True).key == "restart"
    assert her._again_once_if(lambda: True) is None
    her = _goes(world, seen, "right")
    assert her._again_once_if(lambda: False) is None
    assert her._again_once_if(lambda: True).key == "restart"


def test_a_plate_the_colour_of_a_gate_is_looked_at_before_the_box_is_shoved_into_a_wall():
    world, seen = _begun(A_PLATE_OF_ITS_COLOUR)
    # She has run against the gate, and the plate looks like it.
    _goes(world, seen, "right", "left", "left", "down")
    acts = 0
    while not world.won and acts < 60 and (act := seen.next()).key != "restart":
        world.act(act.key, act.at)
        if not world.won:
            seen.acted(act, world.draw(), world.stage, world.over)
        acts += 1
    assert world.won and acts <= 45


def test_the_guard_that_could_reach_her_ended_the_stage_and_not_the_gate_she_pushed_at():
    """She stood before a shut gate in the way of a guard, was met there, and feared the gate from then on and not the guard."""
    ends, her = _played(_of(A_GATE_IN_A_GUARDS_WAY), 90)
    assert ends and ends[0] <= 75
    guards = {kind for kind, _at in her.things if kind in her.rules.alive}
    assert guards and guards <= her.rules.deadly


def test_sliding_over_a_floor_is_told_from_a_hole_that_puts_her_down_elsewhere():
    world, seen = _begun(A_SLIDE_OF_ICE)
    her = _goes(world, seen, "left", "right", "up", "down", "down")
    assert not her.leads_to and not her.rules.sends


def test_a_box_that_would_shut_the_only_way_to_a_lever_waits_until_she_has_been_there():
    ends, _her = _played(_of(A_GATE_AND_A_PLATE, A_LEVER_BEHIND_THE_PLATE), 120)
    assert len(ends) == 2 and ends[1] - ends[0] <= 45


def test_a_step_that_may_come_to_nothing_is_not_taken_where_staying_would_be_the_end_of_her():
    """She went at a shut gate with a guard beside her, sure that it was open because one like it had been."""
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her = _goes(world, seen, "right", "down", "up", "right")
    down, across = her.hers.tall, her.hers.wide
    ((plate, at),) = [(kind, at) for kind, at in her.things if at[0] == 2 * down and at[1] > 3 * across]
    there, now, _numbers = her._world()
    before = now._replace(at=(2 * down, at[1] - at[1] % across - across))
    there = replace(there, perils=(frozenset(), frozenset(there.hers(before)), frozenset()), round_from=0)
    onto_it = before.at[0], before.at[1] + across
    assert there.after(before, "right")[0] is before
    assert replace(there, wary=False).after(before, "right")[0].at == onto_it
    her.rules.entered.add(plate)
    assert there.after(before, "right")[0].at == onto_it


def test_a_part_that_fails_beside_the_choice_costs_her_nothing(monkeypatch):
    """Weighing up what she had left failed in the middle of a game, and the game was over for her."""
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her, told = _goes(world, seen, "right", "down"), []
    monkeypatch.setattr(her, "tells", lambda fault, where: told.append((type(fault), where)))

    def fails(*_what):
        raise ValueError("out of step")

    monkeypatch.setattr(her, "_fill_up_first", fails)
    assert her.next() is not None and told == [(ValueError, "_fill_up_first")]
    chooses, told[:] = her._next, []

    def fails_once():
        if not told:
            raise ValueError("out of step")
        return chooses()

    monkeypatch.setattr(her, "_next", fails_once)
    assert her.next() is not None and told[0] == (ValueError, "choosing what to do")


def test_a_way_found_with_other_things_in_mind_is_reckoned_with_as_they_lie_now(monkeypatch):
    """The way was one for a thing she brings somewhere, and what can be moved had been counted otherwise for it."""
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her = _goes(world, seen, "right", "down", "up", "left")
    her.rules.pushed.add(_thing(her, "b")[0])
    _there, now, _numbers = her._world()
    assert now.things
    way = her._keys_that_go()[:1]
    her.sets_out_on = [(way[0], now._replace(things=()))]
    her.plan.clear()
    monkeypatch.setattr(type(her.running_down), "left", lambda *_a: 0)
    monkeypatch.setattr(type(her.running_down), "would_be", lambda *_a: 9)
    monkeypatch.setattr(her, "_where_it_is_filled", lambda: set(her._hers_then(now._replace(at=(0, 0)))))
    assert her._fill_up_first(Act(way[0]), "a look") == Act(way[0])


def test_a_guard_that_turned_where_nothing_shows_is_looked_for_where_it_turns():
    """It never went over the place a box had stood on. The box was long gone, and she kept out of its way there, act after act."""
    world, seen = _begun(A_GUARD_THAT_TURNS)
    her = _goes(world, seen, "down", "right", "right", "right", "right")
    kind, _at = _thing(her, "m")
    her.rules.deadly.add(kind)
    assert {(one, way) for one, _where, way in her.turned} == {(kind, (0, 5))}
    for key in ("up", "down", "up"):
        kind, at = _thing(her, "m")
        foreseen = her._its_way(kind, at)[0][1]
        _goes(world, seen, key)
        assert foreseen == frozenset(kind.squares(_thing(her, "m")[1]))


def test_where_a_box_lay_until_she_shoved_it_nothing_else_was():
    """What a guard would come onto once the box is gone was taken for a place it was at, and the box was not to be shoved off."""
    world, seen = _begun(A_GUARD_BEHIND_A_BOX)
    her = _goes(world, seen, "left", "right")
    (box, at), (guard, _where) = _thing(her, "b"), _thing(her, "m")
    her.rules.pushed.add(box)
    her.rules.deadly.add(guard)
    there, now, _numbers = her._world()
    there = replace(there, are_things=True, perils=(frozenset(), frozenset(box.squares(at)), frozenset(), frozenset()), round_from=0)
    before = now._replace(at=(at[0], at[1] - 5), moment=1)
    her.rules.met_where_it_was = True
    assert there.after(before, "right")[0].at == at
    elsewhere = before._replace(things=((at[0] + 10, at[1]),))
    assert there.after(elsewhere, "right")[0] is elsewhere


def test_what_stages_have_ended_without_is_not_taken_first():
    world, seen = _begun(A_WAY_ROUND)
    her = _goes(world, seen, "right", "up", "down", "down", "down")
    piece = _thing(_goes(*_begun(A_WAY_ROUND), "right"), "o")
    her.rules.taken.add(piece[0])
    her.left_lying.add(piece[0])
    assert her._take_them_all_and_end() is None


def test_what_is_left_is_known_at_every_act_after_it_was_filled():
    """The row filled up and then went on down. That was taken for a count going back, and for two acts she did not know what she had left."""
    world = type(_of(A_LONG_HALL))()
    world.map.fuel = 9
    world.now = world.now._replace(fuel=9)
    seen = WorldSeenInParts(keys=world.keys, presses=world.presses)
    seen.see(world.draw(), 0)
    seen.world.rules.steps["right"][0, 5] = 2
    left = []
    for _step in range(12):
        her = _goes(world, seen, "right")
        left.append(her.running_down.left(her.picture, her.counts))
    known = left[next(number for number, one in enumerate(left) if one is not None):]
    assert len(known) >= 5 and None not in known


def test_where_acts_are_short_the_way_need_not_be_the_careful_one(monkeypatch):
    world, seen = _begun(A_PLATE_AND_A_BOX)
    her = _goes(world, seen, "right", "down")
    monkeypatch.setattr(type(her.running_down), "left", lambda *_a: 3)

    def look():
        assert her._world()[0].wary is not her.in_haste
        her.plan.extend([("right", (0, 0))] * (1 if her.in_haste else 6))
        return Act("right" if her.in_haste else "up")

    assert her._in_time(look(), look) == Act("right") and len(her.plan) == 1 and not her.in_haste
    monkeypatch.setattr(type(her.running_down), "left", lambda *_a: 1)
    her.plan.clear()
    assert her._in_time(look(), look) == Act("up") and len(her.plan) == 6


def test_her_own_figure_is_no_light_that_goes_with_her():
    """She put down what she had carried and stepped away, and so looked otherwise than before: a lit part that had gone a step."""
    before = np.zeros((20, 20), np.int16)
    before[4:8, 4:8] = 9
    after = np.zeros_like(before)
    after[4:8, 8:12] = 7
    steps = [(0, 4)]
    assert the_dark(before, after, steps) == 0
    assert the_dark(before, after, steps, before == 9) is None


def test_a_floor_drawn_for_what_lies_about_now_is_not_taken_for_another(monkeypatch):
    """Thinking of the stage begun again, she was handed the floor as it lies now, on which what she was to take had no name."""
    world, seen = _begun(A_GATE_AND_A_PLATE)
    her = _goes(world, seen, "right")
    monkeypatch.setattr(type(her.swings), "drawn", lambda _self, picture, *_a: picture)
    shows = her.swings.now(her._but_for_her())
    now = her._floor_swung(shows, shows, [])[0]
    assert len(now.kinds) == len(her.things) > 1
    assert her._floor_swung(shows, shows, [])[0] is now
    her.things = her.things[:-1]
    assert len(her._floor_swung(shows, shows, [])[0].kinds) == len(her.things)
