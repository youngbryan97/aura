"""Where each mover can be and how soon, in any number of dimensions and on any network of places; and what that shows
before a move (core/cognition/where_each_can_be.py, core/cognition/where_forces_can_meet.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from core.cognition.where_each_can_be import (
    AROUND,
    Capability,
    directions,
    enough_to_know,
    field_of,
    overlay,
    shifted,
)
from core.cognition.where_forces_can_meet import (
    Mover,
    held_in_place,
    in_the_way,
    opened_by_moving,
    time_to_reach,
)

pytestmark = pytest.mark.unit


def test_ways_are_held_in_any_number_of_dimensions():
    assert directions(1).tolist() == [[1.0], [-1.0]]
    plane = directions(2)
    assert plane.shape == (AROUND, 2) and np.allclose(np.linalg.norm(plane, axis=1), 1.0)
    for axis in ([1, 0], [0, 1], [-1, 0], [0, -1]):
        assert np.isclose(plane @ np.array(axis, float), 1.0).any()
    space = directions(3)
    assert space.shape == (26, 3) and np.allclose(np.linalg.norm(space, axis=1), 1.0)
    assert directions(4).shape == (80, 4)
    larger = directions(40)
    assert larger.shape == (3200, 40)
    assert np.allclose(np.linalg.norm(larger, axis=1), 1.0)


def test_a_thing_seen_only_going_side_to_side_can_never_be_above():
    walker = Capability.seen([(60.0, 0.0), (-55.0, 0.0), (58.0, 1.5)], still_below=20.0)
    assert walker.share_along(0, 20.0) == 1.0 and walker.share_along(1, 20.0) == 0.0
    places = np.array([[100.0, 0.0], [0.0, -50.0], [5.0, 5.0], [-65.0, 0.0]])
    soonest = walker.soonest((0.0, 0.0), places, reach=(10.0, 10.0))
    assert soonest[0] == pytest.approx(90.0 / 60.0, rel=0.03)
    assert math.isinf(soonest[1])
    assert soonest[2] == 0.0
    assert soonest[3] == pytest.approx(55.0 / 55.0, rel=0.03)


def test_what_flies_every_way_reaches_every_way_and_what_stays_in_a_plane_does_not_leave_it():
    rng = np.random.default_rng(3)
    every_way = rng.normal(size=(400, 3))
    every_way = 50.0 * every_way / np.linalg.norm(every_way, axis=1, keepdims=True)
    flyer = Capability.seen(every_way)
    in_a_plane = Capability.seen(np.c_[every_way[:, :2], np.zeros(len(every_way))], still_below=1.0)
    up = np.array([[0.0, 0.0, 100.0]])
    assert flyer.soonest((0, 0, 0), up, (0, 0, 0))[0] == pytest.approx(2.0, rel=0.1)
    assert math.isinf(in_a_plane.soonest((0, 0, 0), up, (0, 0, 0))[0])
    assert in_a_plane.soonest((0, 0, 0), np.array([[100.0, 0.0, 0.0]]), (0, 0, 0))[0] == pytest.approx(2.0, rel=0.1)


def test_nothing_seen_is_no_capability():
    assert Capability.seen([]) is None


def test_a_field_keeps_only_what_can_be_reached_in_the_time_looked_at():
    runner = Capability.seen([(10.0,), (-10.0,)])
    places = {n: (float(n),) for n in range(-30, 31, 5)}
    field = field_of(runner, (0.0,), places, (0.0,), within=2.0)
    assert sorted(field) == [-20, -15, -10, -5, 0, 5, 10, 15, 20]
    assert field[20] == pytest.approx(2.0)


def test_who_is_first_where_and_what_she_can_count_on():
    line = {n: (float(n),) for n in range(11)}
    her = field_of(Capability.seen([(1.0,), (-1.0,)]), (0.0,), line, (0.0,), within=10.0)
    chaser = field_of(Capability.seen([(2.0,), (-2.0,)]), (10.0,), line, (0.0,), within=10.0)
    still = {9: 0.0}
    far = {}
    seen = overlay({"her": her}, {"her": 0}, {"chaser": chaser, "still": still, "far": far},
                   costly={"chaser"}, within=10.0)
    assert seen.first[0] == "her" and seen.first[10] == "chaser" and seen.first[9] == "still"
    # She is at 3 in three seconds; the chaser in three and a half.
    assert seen.margin[3] == pytest.approx(0.5) and seen.margin[4] == pytest.approx(-1.0)
    assert seen.clean == frozenset({0, 1, 2, 3})
    assert seen.safest() == 0
    assert seen.in_its_path == {"her": {"chaser": 5.0}}
    meeting = next(m for m in seen.meetings if m.theirs == "chaser")
    assert (meeting.place, meeting.hers_at, meeting.theirs_at, meeting.first) == (3, 3.0, 3.5, "hers")
    assert seen.out_of_reach == frozenset({"far"})


def _slides(stands_on):
    """A line of eight places; a mover slides along it either way until something stands in its way, and may end on
    what stands there."""
    def reach(mover, place, standing):
        found = []
        for step in (1, -1):
            there = place + step
            while 0 <= there < 8:
                found.append(there)
                if there in standing:
                    break
                there += step
        return found
    return reach


def test_what_stands_in_a_way_and_what_that_holds_or_opens():
    reach = _slides(None)
    theirs = Mover("their slider", 1, 0)
    small, big = Mover("small", 0, 3, worth=1.0), Mover("big", 0, 6, worth=9.0)
    assert in_the_way(theirs, reach, {0, 3, 6}) == {3: frozenset({4, 5, 6})}
    assert held_in_place([theirs, small, big], reach) == {"small": ("their slider", "big")}
    # Her own slider behind her own small one, theirs beyond: moving the small one opens her way onto theirs.
    mine, own, prize = Mover("my slider", 0, 0), Mover("own", 0, 2, worth=1.0), Mover("prize", 1, 5, worth=5.0)
    assert opened_by_moving([mine, own, prize], reach, side=0) == {"own": ("my slider", frozenset({"prize"}))}
    assert opened_by_moving([mine, own, prize], reach, side=1) == {}


def test_before_a_move_on_a_board_she_sees_what_holds_what_and_what_is_in_whose_path():
    from core.agency.pieces_by_their_kind import FIRST
    from core.agency.where_pieces_can_meet import what_she_sees_on_a_board
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    worth = {"P": 1.0, "N": 3.0, "B": 3.0, "R": 5.0, "Q": 9.0}
    # Their rook on e8 looks down the file at her knight on e4 and her king on e1; her rook on a1 is behind her bishop
    # on a4, and their queen stands on a8.
    position = from_fen("q3r2k/8/8/8/B3N3/8/8/R3K3 w - - 0 1")
    board = what_she_sees_on_a_board(CHESS, position, FIRST, horizon=2, worth=worth)
    knight, king, rook, bishop = (3, 4), (0, 4), (0, 0), (3, 0)
    their_rook, their_queen = (7, 4), (7, 0)
    assert board.held[knight] == (their_rook, king)
    assert board.opened[bishop] == (rook, frozenset({their_queen}))
    assert board.seen.in_its_path[knight][their_rook] == 1.0
    # Every square her king could step to in one move, and none of theirs could be on in one, is hers first.
    assert (1, 3) in board.seen.clean
    assert board.fields[knight][(5, 5)] == 1.0 and board.fields[knight][(7, 6)] == 2.0


def test_a_slow_walker_still_walks_far_along_its_ground():
    """A going too slow to tell from standing still is thinned before the hull is taken: thinning the hull's slow
    sides afterwards left a walker of 10 a second only the ground within a body of where it stood."""
    walker = Capability.seen([(10.0, 0.3), (-10.0, -0.2), (9.5, 0.0), (0.4, 0.1)], still_below=4.87)
    soonest = walker.soonest((0.0, 0.0), np.array([[50.0, 0.0], [-50.0, 0.0], [0.0, -50.0]]), reach=(5.0, 5.0))
    assert soonest[0] == pytest.approx(4.5, rel=0.05) and soonest[1] == pytest.approx(4.5, rel=0.05)
    assert soonest[2] > 100.0
    corners = walker.corners()
    assert corners[:, 0].max() == pytest.approx(10.0, rel=0.02) and corners[:, 0].min() == pytest.approx(-10.0, rel=0.02)
    assert np.abs(corners[:, 1]).max() < 0.5


def test_ways_read_from_a_few_goings_are_not_yet_known():
    assert enough_to_know(0.95) == 59
    few = Capability.seen([(10.0, 0.0)] * 6)
    many = Capability.seen([(10.0, 0.0)] * 59)
    assert not few.known(0.95) and many.known(0.95)
    assert Capability(directions(2), np.zeros(AROUND)).known(0.95)


def test_where_she_goes_keeps_the_most_ways_out_and_what_she_cannot_get_ahead_of():
    # Along a corridor of cells 0..6, she stands at 3 and goes one cell a second either way; a chaser stands at 0 and
    # goes one a second, rightwards only.
    hers = {(c,): abs(c - 3) * 1.0 for c in range(7)}
    chaser = {(c,): c * 1.0 for c in range(7)}
    ahead = shifted(hers, (3,))

    def onward(cell):
        return {there: when for there, when in ahead(cell).items() if 0 <= there[0] <= 6}

    seen = overlay({"her": hers}, {"her": (3,)}, {"chaser": chaser}, costly={"chaser"}, within=3.0, onward=onward)
    assert seen.if_it_stays("her") == 3.0
    assert seen.clean == frozenset({(2,), (3,), (4,), (5,), (6,)})
    # 4, 5 and 6 are out of its reach in the time; from 4 she can still make for 3, 5 and 6 before it.
    assert seen.ways_out[(4,)] == 4 and seen.ways_out[(6,)] == 3
    assert seen.safest() == (4,)
    assert seen.unavoidable == frozenset()
    # Twice as fast, it can be anywhere she can be within the time: nothing she does takes her out of its reach.
    faster = {(c,): c / 2.0 for c in range(7)}
    caught = overlay({"her": hers}, {"her": (3,)}, {"chaser": faster}, costly={"chaser"}, within=3.0)
    assert caught.unavoidable == frozenset({"chaser"})


def test_places_need_not_be_places_order_is_reachability_over_states():
    """A state is where one is and what one holds: a door that opens only to one holding its key makes the far room
    reachable by way of the key, and not by the door first. Nothing here is about rooms."""
    links = {"hall": {"store", "door"}, "store": {"hall"}, "door": {"hall", "beyond"}, "beyond": {"door"}}

    def reach(_mover, state, _standing):
        room, holding = state
        for there in links[room]:
            if there == "beyond" and not holding:
                continue
            yield (there, holding or there == "store")

    field = time_to_reach(Mover(name="her", side=0, at=("hall", False)), reach, (), horizon=6)
    assert ("beyond", False) not in field
    assert field[("beyond", True)] == 4.0
    assert field[("door", False)] == 1.0
