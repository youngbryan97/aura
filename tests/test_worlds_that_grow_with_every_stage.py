"""Worlds that wait, where every stage keeps what the stage before was about and has one more thing in it.

What is asked is how many acts she needs, beside the fewest that would do. Each small map here holds one reading she once had wrong.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.a_world_that_waits import Act, WorldThatWaits
from core.agency.the_rules_of_a_waiting_world import Rules, Shape
from core.agency.what_is_there import End
from core.perception.what_has_been_seen import the_dark
from tests.fixtures.worlds_that_wait_and_grow import GROWING, Grows
from tests.fixtures.worlds_that_wait_the_fifteenth import GoesOn
from tests.fixtures.worlds_that_wait_the_seventeenth import Wraps

pytestmark = pytest.mark.unit

SHADES = {".": 0, "#": 5, "@": 2, "G": 12, "k": 8, "l": 9, "o": 10, "b": 3, "p": 4, "m": 6, "i": 1, "1": 13, "2": 14, "s": 7, "x": 11,
          "g": 4, "w": 7, "W": 7, "n": 6, "<": 3, "t": 9, "f": 13}


def _of(*maps):
    """A world of these stages, in the plain drawing."""
    return type("Small", (Grows,), {"maps": maps, "fuels": (0,) * len(maps), "fewest": (), "shades": SHADES, "wide": 5})()


def _played(world, most, each=None):
    """The acts at which each stage of it ended, and what plays it."""
    her, ends = WorldSeenInParts(keys=world.keys, presses=world.presses), []
    her.see(world.draw(), 0)
    while not world.won and world.acts < most and (act := her.next()) is not None:
        was = world.stage
        world.act(act.key, act.at)
        if world.stage != was:
            ends.append(world.acts)
        if world.won:
            break
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if each is not None:
            each(her.world)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return ends, her.world


@pytest.mark.parametrize(("name", "most"), [("grows1", 160), ("grows2", 190), ("grows3", 130), ("grows5", 150), ("grows6", 230), ("grows8", 200), ("grows9", 230), ("grows12", 160)])
def test_every_stage_is_ended_in_few_acts(name, most):
    world = GROWING[name]()
    assert len(_played(world, most)[0]) == len(world.maps)


HOLES = """
#########
#@..#...#
#...#.t.#
#.t.#...#
#...#..G#
#########"""


def test_where_a_hole_leads_is_reckoned_with_from_then_on():
    """She went into it, came out elsewhere, and took no way through it when she wanted to be there again."""
    led = []
    _ends, her = _played(_of(HOLES, HOLES), 60, lambda her: led.append(dict(her.leads_to)))
    there = next(found for found in led if found)
    assert ((15, 10), (10, 30)) in there.items() or ((10, 30), (15, 10)) in there.items()
    assert not her.rules.by_look.holds


PIT = """
########
#.@....#
#...b..#
#####x##
#####..#
#####.G#
########"""


def test_a_box_that_went_into_a_pit_has_swung_nothing():
    """What it filled had changed as she stepped, and was put down to where she had stepped: she went to and fro over that place."""
    _ends, her = _played(_of(PIT), 90)
    assert her.rules.filled == {SHADES["x"]} and not her.swings.brings


def test_an_exit_that_was_shut_until_something_was_taken_is_not_shut_for_its_colour():
    """The exit of a later stage is drawn without its bars, and had been taken for shut because the one with bars had kept her out."""
    rules = Rules()
    barred = Shape.of({(down, across): 12 if down in (0, 4) or across in (0, 4) else 5 for down in range(5) for across in range(5)})[0]
    plain = Shape.of({(down, across): 12 for down in range(5) for across in range(5)})[0]
    gem = Shape.of({(down, across): 8 for down in range(3) for across in range(3)})[0]
    rules.solid.add(barred)
    assert rules.lets_onto(plain) is False
    rules.opening.kept_her_out(barred, rules.taken_now)
    rules.opening.let_her_in(barred, rules.taken_now.and_so(Counter({gem: 1})))
    assert rules.opening.opened_by(barred)
    assert rules.lets_onto(plain) is None


GATE = """
########
#@..#..#
#...#.G#
#.s.#..#
#...w..#
########"""


def test_the_posts_of_an_open_gate_do_not_go_before_her():
    """Bare ground between them was as bare a step on, and that had been taken for the gate gone on."""
    pushed = []
    ends, her = _played(_of(GATE), 60, lambda her: pushed.append(set(her.rules.pushed)))
    assert len(ends) == 1 and not any(pushed)


def test_what_shows_on_her_from_where_she_stepped_is_hers_now():
    """She had to come against a paint gate many times before she knew that paint she had walked over long before had changed her."""
    paint = """
##########
#@..1....#
#........#
#.......3#
########.#
#G.......#
##########"""
    looks = []
    ends, her = _played(_of(paint), 80, lambda her: looks.append(her.body))
    assert len(ends) == 1 and her.rules.changes_her


def test_the_mark_of_what_is_hers_may_leave_nothing_behind():
    """A mark came to lie in another thing, and where she had stood there was only ground: that act taught her nothing, for reading it failed."""
    before = np.zeros((16, 16), dtype=int)
    before[2:5, 2:5], before[10:13, 10:13], before[11, 11] = 3, 4, 0
    her = WorldThatWaits(keys=("up", "down", "left", "right"), presses=False)
    her.see(before, 0)
    her.body, her.at = Shape.of({(down, across): 3 for down in range(2, 5) for across in range(2, 5)})
    ring = {(down, across): 4 for down in range(10, 13) for across in range(10, 13) if (down, across) != (11, 11)}
    her.things = [Shape.of(ring)]
    after = before.copy()
    after[2:5, 2:5], after[11, 11] = 0, 3
    her._is_marked_now(0, [(11, 11)], after)
    assert her.at == (10, 10) and her.body.colours == {3, 4}
    assert [at for _kind, at in her.things] == [(2, 2)]


GUARD = """
#######
#@....#
####.##
#....m#
#.#####
#G....#
#######"""


def test_a_guard_she_comes_behind_goes_on_by_itself():
    """It had gone a step on as she came to where it was, and she took it to be under her still, or to have been pushed."""
    pushed, stood = [], []

    def look(her):
        pushed.append(her.rules.alive & her.rules.pushed)
        stood.append([at for kind, at in her.things if kind in her.rules.alive])

    ends, _her = _played(_of(GUARD), 60, look)
    assert len(ends) == 1 and not any(pushed)
    assert all(len(at) == 1 for at in stood[3:])


DEADLY = """
#####
#@m.#
##.##
##G##
#####"""

BEHIND = """
########
#@.....#
######.#
#G....m#
########"""


def test_the_only_way_through_a_guard_is_tried_once():
    """It goes to and fro in the one row that leads to the end, and each can go on to where the other was."""
    world = _of(DEADLY, BEHIND)

    def knows_what_it_does(her):
        if world.stage == 1 and not her.rules.deadly:
            her.rules.deadly |= {kind for kind, _at in her.things if kind.colours == {SHADES["m"]}}

    ends, her = _played(world, 90, knows_what_it_does)
    assert len(ends) == 2 and her.rules.passes_them


def test_one_that_went_her_way_at_first_is_parted_from_her_as_it_goes_another():
    """The two took their first step together, and she held them for one body until something else parted them."""
    figures = []
    ends, _her = _played(_of(DEADLY, BEHIND), 40, lambda her: figures.append(her.body and her.body.colours))
    assert {SHADES["@"], SHADES["m"]} in figures and figures[-1] == {SHADES["@"]} and len(ends) == 2


def test_two_holes_of_a_kind_that_sent_her_lead_to_each_other_on_the_next_stage():
    begun = []
    world = _of(HOLES, HOLES)
    _ends, her = _played(world, 60, lambda her: begun.append((world.stage, dict(her.leads_to))))
    assert next(leads for stage, leads in begun if stage == 1) == {(15, 10): (10, 30), (10, 30): (15, 10)}
    assert set(her.rules.sends.values()) == {(0, 0)}


ICE = """
########
#.@bi..#
#....G.#
########"""


def test_a_box_taken_together_with_the_ice_it_stands_against_is_parted_from_it_as_it_goes():
    """It went onto the ice, so the ice was not as it had been, and the two stayed one thing to her."""
    world = _of(ICE)
    seen = WorldSeenInParts(keys=world.keys, presses=world.presses)
    seen.see(world.draw(), 0)
    her, before = seen.world, world.draw()
    box, ice = ({(down, across + at): before[down, across + at] for down in range(5, 10) for across in range(5)} for at in (15, 20))
    her.things = [Shape.of({**box, **ice})]
    world.act("right")
    her._part_what_went_in_part(set(box), (0, 5), before, world.draw())
    # What went is left for the look at what went with her.
    assert [frozenset(kind.colours) for kind, _at in her.things] == [frozenset(ice.values())]


ONCE = """
########
#...@..#
#......#
#......#
#...G..#
########"""


def test_what_let_her_in_once_and_has_stopped_her_ever_since_is_shut():
    """She had been put back to the start as she came against it, and read it as a way in."""
    world = _of(ONCE)
    seen = WorldSeenInParts(keys=world.keys, presses=world.presses)
    seen.see(world.draw(), 0)
    rules = seen.world.rules
    rules.let_in[SHADES["#"]] = 1
    for key in ("right", "right", "right", "right"):
        world.act(key)
        seen.acted(Act(key), world.draw(), 0, False)
    assert rules.opens(SHADES["#"], SHADES["."]) is False


def _begun(*maps):
    """The world, and what plays it, before the first act."""
    world = _of(*maps)
    seen = WorldSeenInParts(keys=world.keys, presses=world.presses)
    seen.see(world.draw(), 0)
    for key, step in (("up", (-5, 0)), ("down", (5, 0)), ("left", (0, -5)), ("right", (0, 5))):
        seen.world.rules.steps[key][step] = 2
    return world, seen


def _thing(her, letter):
    return next((kind, at) for kind, at in her.things if SHADES[letter] in kind.colours)


ROW = """
#########
#.b.m..@#
#.......#
#G......#
#########"""


def _a_guard(world, seen):
    """What plays it, once it has seen which thing is its own, and the guard."""
    for key in ("down", "up"):
        world.act(key)
        seen.acted(Act(key), world.draw(), 0, False)
    her = seen.world
    guard, at = _thing(her, "m")
    her.rules.alive.add(guard)
    her.rules.deadly.add(guard)
    her.seen_going.add((guard, at))
    return her, guard, at


def test_a_box_stands_in_the_way_of_a_guard_as_a_wall_does():
    her, guard, at = _a_guard(*_begun(ROW))
    box, where = _thing(her, "b")
    her.rules.gaits[guard] = (0, -5)
    # What can be moved is not in the picture of what stays.
    for place in box.squares(where):
        her.still[place] = her.ground
    beside, on_it = (frozenset(guard.squares((where[0], where[1] + across))) for across in (5, 0))
    assert on_it in her._its_way(guard, at)[0]
    her.rules.pushed.add(box)
    frames = her._its_way(guard, at)[0]
    assert beside in frames and on_it not in frames


def test_a_guard_that_turned_back_before_her_was_not_pushed():
    her, guard, at = _a_guard(*_begun(ROW))
    her.rules.gaits[guard] = (0, 5)
    her.rules.goes_its_own_way.add(guard)
    before_it, below_it = (frozenset(her.hers.squares((at[0] + down, at[1] + across))) for down, across in ((0, 5), (5, 0)))
    assert her._was_to_go_there(guard, at, (0, -5), before_it)
    assert not her._was_to_go_there(guard, at, (0, -5), below_it)


LEVER = """
#########
#@..#...#
#.s.w.G.#
#...#...#
#########"""


def test_a_gate_she_opens_from_elsewhere_is_known_to_open_otherwise():
    """She had been through it as it stood open, and went back to it shut to see whether it would let her in so too."""
    world, seen = _begun(LEVER)
    for key in ("down", "right"):
        world.act(key)
        seen.acted(Act(key), world.draw(), 0, False)
    head, now, _numbers = seen.world._world()
    before_it = now._replace(at=(10, 15))
    assert any(now.shows) and not head.opens_otherwise(before_it, "right")
    assert head.opens_otherwise(before_it._replace(shows=(0,) * len(now.shows)), "right")


BY_THE_PIT = """
########
#@.x...#
#......#
#...G..#
########"""


def test_a_step_onto_what_has_been_the_end_of_her_is_left_for_last():
    world, seen = _begun(BY_THE_PIT)
    her = seen.world
    pit, _at = _thing(her, "x")
    world.act("right")
    seen.acted(Act("right"), world.draw(), 0, False)
    here = her.state(her.picture)
    her.stood_in[here] = her.at, her.body
    assert not her._is_the_end_of_her(here, "right")
    her.rules.deadly.add(pit)
    assert her._is_the_end_of_her(here, "right") and not her._is_the_end_of_her(here, "down")
    her.rules.alive.add(pit)
    assert not her._is_the_end_of_her(here, "right")


HELD_UP = """
############
#@.b.w...G.#
#....#.....#
#.s..#.....#
############"""


def test_what_stopped_a_box_is_kept_by_how_it_looked_and_not_of_the_box():
    """The gate was shut. Once it is open the box goes through, and she had put down that it goes onto no such thing."""
    world, seen = _begun(HELD_UP)
    for key in ("right", "right", "right"):
        world.act(key)
        seen.acted(Act(key), world.draw(), 0, False)
    her = seen.world
    (box, at), = (thing for thing in her.things if thing[0] in her.rules.pushed)
    assert (her.at, at) == ((5, 15), (5, 20)) and (her.at, "right", None) not in her.stopped
    assert (at, "right", (box, (0, 0))) in her.stopped
    head, now, _numbers = her._world()
    assert head.after(now, "right")[0].things == now.things


def test_what_the_stage_was_not_for_is_not_begun_again_for():
    """The box lay on the one plate there is and the stage went on: laying it there in another way is no reason to begin again."""
    world, seen = _begun(ROW)
    seen.acted(Act("down"), (world.act("down"), world.draw())[1], 0, False)
    her = seen.world
    (box, at), (goal, _there) = _thing(her, "b"), _thing(her, "G")
    end = End(box, goal)
    her.things = [(goal, at) if kind == goal else (kind, where) for kind, where in her.things]
    her._bring(end)
    assert end in her.came_about


class Stars(GoesOn):
    """The way out counts once the star has been taken. On the second stage she comes by it first."""

    maps = ("......... ######### #@......# #.....G.# #.......# #########",
            "......... ######### #@.....G# #.##.#### #.##....# #.##.##s# #########")


def test_she_goes_back_to_the_way_out_once_something_has_changed():
    ends, _her = _played(Stars(), 60)
    assert len(ends) == 2 and ends[1] - ends[0] <= 35


def test_one_she_cannot_get_by_is_passed_to_where_she_has_not_been():
    """In the third stage it goes to and fro in the one corridor there is, and nothing beyond it is known to be of any use."""
    ends, _her = _played(GROWING["grows11"](), 70)
    assert len(ends) == 3


def test_what_one_that_goes_about_looks_like_beside_her_was_not_brought_about_by_her():
    """It went a step and looked otherwise there. That square was then one that acts of hers open and shut."""
    her, guard, at = _a_guard(*_begun(ROW))
    her.rules.gaits[guard] = (0, 5)
    stood, beside = list(her.things), set(guard.squares((at[0], at[1] + 5)))
    assert not her._beside_what_is_out_of_sight(stood)
    her.things.remove((guard, at))
    assert beside <= her._beside_what_is_out_of_sight(stood)
    her.things, stood = stood, list(her.things)
    assert beside <= her._beside_what_is_out_of_sight(stood)


def test_there_is_one_thing_at_a_place_and_not_two():
    """A box looks otherwise while something else has hold of it, and was still waited for once it lay there as it is."""
    _world, seen = _begun(ROW)
    her = seen.world
    (box, at), many = _thing(her, "b"), len(her.things)
    held = Shape(tuple((place, 9) for place, _colour in box.drawn))
    her.rules.pushed.add(box)
    her.things.append((held, at))
    her._one_look_at_a_place(her.picture)
    assert (held, at) in her.things, "a box that is put on a place for it leaves that place there"
    her.rules.pushed.add(held)
    her._one_look_at_a_place(her.picture)
    assert (held, at) not in her.things and (box, at) in her.things and len(her.things) == many


def test_a_key_that_sent_her_across_the_board_once_does_not_slide_her():
    """The first time she went by it she came out on the other side."""
    her, _guard, _at = _a_guard(*_begun(ROW))
    her.rules.slides["left"] = (0, 5)
    her.rules.carried_on[her.ground] = 60
    her.rules.steps["left"] = Counter({(0, 35): 1, (0, -5): 2})
    her._how_it_slides("left", (0, -5))
    assert "left" not in her.rules.slides


def test_what_a_light_has_left_as_it_was_does_not_make_the_ground_the_dark():
    """Something came to lie at the side of the largest thing there is, which stayed as it was."""
    before = np.zeros((40, 40), int)
    before[4:14, 4:36] = np.arange(32) % 3 + 1
    after = before.copy()
    after[4:14, 36:40] = 5
    assert the_dark(before, after, [(0, 4), (0, -4), (4, 0), (-4, 0)]) is None


def test_having_come_in_at_the_other_side_once_she_reckons_with_it():
    """She came to where she wanted to be over the edge, and went the long way about on the next stage as if there were none."""
    ends, her = _played(Wraps(), 60)
    assert len(ends) == 2 and ends[1] - ends[0] <= 14
    assert set(her.rules.goes_round) == {"up", "down", "left", "right"} and her.rules.round_by("up", (-4, 0), her.picture.shape) == (her.picture.shape[0], 0)


def test_one_that_has_stood_all_along_is_met_where_it_stands():
    """A box lay under it and a wall over it. She had it gone by the time she was there, and walked into it at one try after the other."""
    her, guard, at = _a_guard(*_begun(ROW))
    there = frozenset(guard.squares(at))
    her.rules.gaits[guard] = (0, 5)
    her.seen_going.clear()
    her.came_at.clear()
    her.stood_for.clear()
    frames, first = her._its_way(guard, at)
    assert not any(there <= frame for frame in frames[1:]), "one that has only been seen at the first act may be anywhere"
    her.stood_for[guard, at] = 20
    frames, first = her._its_way(guard, at)
    assert all(there <= frame for frame in frames) and there <= frames[first]


def test_where_a_key_has_taken_her_it_takes_her_again():
    """She thought to come to rest halfway, was carried past it, and set out for the same place three times."""
    her, _guard, _at = _a_guard(*_begun(ROW))
    was, went = her.at, (her.at[0] + 10, her.at[1])
    world, now, _numbers = her._world()
    assert world.after(now, "down")[0].at == (was[0] + 5, was[1])
    her.has_gone[her._as_all_else_stands()] = {(was, "down"): went}
    world, now, _numbers = her._world()
    assert world.after(now, "down")[0].at == went
    her.has_gone[her._as_all_else_stands()][was, "down"] = None
    world, now, _numbers = her._world()
    assert world.after(now, "down")[0].at == (was[0] + 5, was[1]), "a key that took her to two places from one is reckoned with as before"


def test_a_thing_is_brought_first_to_what_something_has_swung_a_gate_by():
    _world, seen = _begun("""
#########
#.b.p.s@#
#.......#
#G......#
#########""")
    her = seen.world
    for key in ("down", "up"):
        _world.act(key)
        seen.acted(Act(key), _world.draw(), 0, False)
    (box, _at), (plate, _there) = _thing(her, "b"), _thing(her, "p")
    her.rules.pushed.add(box)
    assert next(iter(her._ends())).to != plate
    her.swings.swung["laid", plate] = 1
    assert next(iter(her._ends())).to == plate


def test_a_lock_in_a_wall_is_shut_for_the_wall_in_it():
    """The key had the colour of the lock, and was left where it lay."""
    rules = Rules()
    lock = Shape((((0, 0), 5), ((0, 1), 8)))
    key = Shape((((0, 0), 8), ((1, 1), 8)))
    rules.solid.add(lock)
    rules.came_against[lock.colours].update({5, 8})
    assert rules.lets_onto(key) is False
    rules.kept_out[5] = 3
    assert rules.lets_onto(key) is None


def test_sliding_back_to_where_she_began_is_no_loss():
    ice = GROWING["grows11"].shades["i"]
    ends, her = _played(GROWING["grows11"](), 34)
    assert len(ends) == 1 and ice in her.rules.slick and ice not in her.rules.deadly
