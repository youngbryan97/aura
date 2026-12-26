"""What can no more be undone, what a thing lay against, and what stands where once a wall has swung.

Each of these was found by playing made-up worlds nobody had looked at before.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.agency.a_row_that_runs_down import RowThatRunsDown
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_is_cut_off import CutOff
from core.agency.what_lies_there_then import THING
from core.agency.what_opens_it import Taken, WhatOpensThem
from core.perception.a_picture_that_waits import whole_things
from tests.test_going_on_with_enough_and_what_is_let_loose import _goes
from tests.test_worlds_that_grow_with_every_stage import SHADES, _begun, _of, _played

pytestmark = pytest.mark.unit

ON_A_PLATE = """
########
#......#
#..b...#
#..p...#
#....@G#
########"""

NEAR_A_CORNER = """
#######
#.....#
#.b.@.#
#.....#
####g##
#G...p#
#######"""

A_WALL_THAT_SWINGS = """
########
#.k..s.#
#.....@#
####w###
#.....G#
########"""

A_DOOR_AND_A_WALL_THAT_SWINGS = """
#########
#...k.K.#
#..@..#.#
#.....#s#
#..##w###
#G......#
#########"""

PLATE_AT_THE_CORNER_OF_ITS_GATE = """
#######
#...#.#
#.@.#.#
#...g.#
#..p#G#
#######"""

A_GUARD_BEHIND_THE_BOX = """
###########
#..#......#
#..#...G..#
#..#####g##
#..p.n.b.m#
#..#......#
#@.#......#
###########"""

A_PLATE_AND_A_BOX = """
#########
#@......#
#..b.p..#
#.......#
###g#####
#......G#
#########"""

THROUGH_A_ONE_WAY_SQUARE = """
############
#...#..#.@.#
#...#..#...#
#.G.#<b#.p.#
#...g......#
#...#..##..#
############"""

A_PILLAR = """
#######
#.....#
#@.#..#
#.....#
#....G#
#######"""


def _drawn(colour):
    return Shape(((((0, 0), colour), ((0, 1), colour))))


def _lies(her, letter):
    return [at for kind, at in her.things if SHADES[letter] in kind.colours]


def test_where_her_colours_tell_a_door_open_from_shut_nothing_she_took_opens_it():
    """She was painted and had been over a strip when it let her in, and neither when it kept her out. She went back for the strip."""
    door, strip = _drawn(6), _drawn(11)
    plain, painted = frozenset({2}), frozenset({2, 13})
    opens = WhatOpensThem()
    before, after = Taken(Counter(), Counter([strip]), plain), Taken(Counter([strip]), Counter(), painted)
    for taken in (before, after):
        opens.there_are(taken)
    opens.kept_her_out(door, before)
    opens.let_her_in(door, after)
    assert not opens.opened_by(door)
    opens.kept_her_out(door, Taken(Counter(), Counter([strip]), painted))
    assert opens.opened_by(door)


def test_what_a_thing_lay_against_stays_where_it_was_when_it_goes():
    """A box and the plate under it were drawn as one, and the plate was thought to go wherever the box went."""
    world, seen = _begun(ON_A_PLATE)
    assert any({SHADES["b"], SHADES["p"]} <= kind.colours for kind, _at in _goes(world, seen, "left").things)
    her = _goes(world, seen, "left", "up", "up")
    assert her.rules.pushed and all(SHADES["b"] in kind.colours and SHADES["p"] not in kind.colours for kind in her.rules.pushed)
    _goes(world, seen, "right")
    assert _lies(her, "p") == [(15, 15)] and all(at[0] < 10 for at in _lies(her, "b"))


def test_a_thing_shoved_where_it_cannot_come_out_again_is_worth_beginning_again_for():
    world, seen = _begun(NEAR_A_CORNER)
    her = _goes(world, seen, "right", "left", "left")
    assert her._begin_again_with_what_got_stuck() is None
    _goes(world, seen, "left")
    act = her._begin_again_with_what_got_stuck()
    assert act is not None and act.key == "restart"


def test_a_restart_she_only_thought_of_is_not_counted():
    """Four may be made on a stage, and all four had gone on ones she put off for something else."""
    world, seen = _begun(NEAR_A_CORNER)
    her = _goes(world, seen, "right", "left", "left", "left")
    her._again_as_this_came_to_nothing = lambda _could: setattr(her, "begun_again", her.begun_again + 1) or _RESTART
    begun = her.begun_again
    her._go_onto = lambda *_args, **_more: _ELSEWHERE
    assert her._begin_again_for_an_end() is _ELSEWHERE and her.begun_again == begun
    her._go_onto = lambda *_args, **_more: None
    assert her._begin_again_for_an_end() is _RESTART and her.begun_again == begun + 1


_RESTART, _ELSEWHERE = object(), object()


def test_two_that_meet_only_where_four_of_her_places_do_are_two():
    """A plate and the bars of the gate above it were of one colour and met at a corner, and a box was brought to the wrong place."""
    picture = np.zeros((8, 8), int)
    picture[4:, :4] = 3
    picture[5:7, 1:3] = 0
    picture[:4, 4] = 3
    assert len(whole_things(picture, 0)) == 1
    assert len(whole_things(picture, 0, ((4, 4), (4, 4)))) == 2
    # Drawn within one place, it is one however it meets itself.
    picture = np.zeros((8, 8), int)
    picture[0, 1] = picture[1, 2] = picture[2, 1] = 3
    assert len(whole_things(picture, 0, ((4, 4), (4, 4)))) == 1


def test_the_plate_is_a_thing_of_its_own_beside_its_gate():
    world, seen = _begun(PLATE_AT_THE_CORNER_OF_ITS_GATE)
    _goes(world, seen, "left", "right")
    her = seen.world
    assert her._her_places() == (her.at, (her.body.tall, her.body.wide))
    assert (20, 15) in [at for _kind, at in her._things_in(her.picture)]


def test_once_she_knows_that_it_counts_she_sees_what_had_filled_it_before():
    """She came onto what fills the row at her second act there, when nothing had told her yet that the row counts."""
    row, counts = RowThatRunsDown(), np.zeros((2, 9), bool)
    pictures = [np.zeros((2, 9), int) for _each in range(5)]
    for picture, many in zip(pictures, (8, 7, 7, 6, 5), strict=True):
        picture[0, :many] = 4
    for number, by in enumerate(([], ["more"], [], [])):
        if number == 3:
            counts[0, :8] = True
        row.saw(pictures[number], pictures[number + 1], counts)
        row.was_kept_up_by(by)
    assert row.fills == {"more"} and row.left(pictures[4], counts) == 5


def test_a_row_that_stays_now_and_then_tells_nothing_of_what_was_taken():
    row, counts = RowThatRunsDown(), np.zeros((2, 9), bool)
    pictures = [np.zeros((2, 9), int) for _each in range(6)]
    for picture, many in zip(pictures, (8, 7, 7, 7, 6, 5), strict=True):
        picture[0, :many] = 4
    for number, by in enumerate(([], ["a key"], [], [], [])):
        if number == 4:
            counts[0, :8] = True
        row.saw(pictures[number], pictures[number + 1], counts)
        row.was_kept_up_by(by)
    assert not row.fills


def test_each_thing_keeps_its_number_when_something_has_swung():
    """What she is to have taken by then is known by its number. Where the numbers had moved, a look of hers failed and was passed over."""
    world, seen = _begun(A_WALL_THAT_SWINGS)
    her = _goes(world, seen, "left", "right", "up", "left")
    assert her.swings.pieces
    shows = her.swings.now(her._but_for_her())
    for then in {shows, tuple(1 - one if one >= 0 else one for one in shows)}:
        floor, _looks = her._floor_swung(then, shows, [])
        assert all(floor.kinds[THING + number] == kind for number, (kind, _at) in enumerate(her.things))
        for place in zip(*np.nonzero(floor.picture >= THING), strict=True):
            number = int(floor.picture[place]) - THING
            assert number >= len(her.things) or place in her.things[number][0].squares(her.things[number][1])


def test_nothing_of_hers_fails_unseen_where_a_wall_swings():
    failed = []
    world = _of(A_WALL_THAT_SWINGS, A_DOOR_AND_A_WALL_THAT_SWINGS, A_DOOR_AND_A_WALL_THAT_SWINGS)
    ends, _her = _played(world, 160, lambda her: setattr(her, "tells", lambda fault, part: failed.append((part, repr(fault)))))
    assert not failed and len(ends) == 3


def test_a_piece_of_the_walls_is_not_tried_from_the_other_side():
    world, seen = _begun(A_PILLAR)
    her = _goes(world, seen, "right", "left", "left", "right", "right")
    pillar = next((kind for kind, at in her.things if at == (10, 15)), None)
    assert pillar is not None and not any(her._from_the_other_way(pillar, key) for key in her.keys)


def test_a_gate_that_goes_as_a_box_lies_on_its_plate_is_no_beam_cut_off():
    """The gate's colour was taken for something that runs over the floor, and neither gate nor plate was seen on the stages after."""
    before = np.zeros((9, 9), int)
    before[0, 0:3] = 5
    before[1, 0:3] = before[3, 0:3] = 4
    before[2, 0:3] = 4
    before[7, 4:7] = 4
    after = before.copy()
    after[2:4, 0:3] = 0
    after[7, 4:7] = 6
    source, box = _drawn_flat(5, 3), _drawn_flat(6, 3)
    cut = CutOff()
    cut.saw(before, after, [(box, (7, 4))], [(source, (0, 0)), (box, (7, 4))])
    assert not cut.runs_from
    # A beam that runs from the same thing down to the floor, with the box set down in it.
    before = np.zeros((9, 9), int)
    before[0, 0:3] = 5
    before[1:8, 1] = 4
    after = before.copy()
    after[4, 0:3] = 6
    after[5:8, 1] = 0
    cut.saw(before, after, [(box, (4, 0))], [(source, (0, 0)), (box, (4, 0))])
    assert set(cut.runs_from) == {4}


def _drawn_flat(colour, wide):
    return Shape(tuple(((0, across), colour) for across in range(wide)))


def test_a_box_is_shoved_when_nothing_that_goes_about_stands_behind_it():
    """A guard stood behind it both times she came against it, so it was taken for a wall and never brought to its plate."""
    world = _of(A_GUARD_BEHIND_THE_BOX)
    ends, _her = _played(world, 150)
    assert ends


def test_what_it_hangs_on_is_found_out_first():
    """The box goes onto the plate by a way through a one-way square alone, and that had kept her out from below."""
    world = _of(A_PLATE_AND_A_BOX, THROUGH_A_ONE_WAY_SQUARE)
    ends, _her = _played(world, 120)
    assert len(ends) == 2


def test_what_never_came_there_has_not_come_to_nothing():
    world, seen = _begun(NEAR_A_CORNER)
    her = _goes(world, seen, "right", "left", "left", "left")
    kind, at = next((kind, at) for kind, at in her.things if kind in her.rules.pushed)
    her.brought_there[:] = [(kind, (at[0] + 100, at[1]))]
    her._again_if = lambda _could: _RESTART
    her._again_as_this_came_to_nothing(lambda: True)
    assert not her.came_to_nothing
    her.brought_there[:] = [(kind, at)]
    her._again_as_this_came_to_nothing(lambda: True)
    assert her.came_to_nothing == {((kind, at),)}
