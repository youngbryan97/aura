"""What a world that waits shows in one place about another: marks that count her steps, what she has, a board drawn smaller or turned."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.what_counts_her_steps import WhatCountsHerSteps
from core.agency.what_is_shown_at_another_size import board_about, shown_elsewhere
from core.agency.what_is_to_be_copied import TURNS
from core.agency.what_she_does_there import COMING, DoesThere, look_at
from core.agency.what_she_has_shows_elsewhere import ShownElsewhere
from tests.fixtures.worlds_that_wait_the_twenty_second import TWENTY_SECOND

pytestmark = pytest.mark.unit

FULL, SPENT = 4, 5
HER, GROUND, THING = 2, 0, 7


def _played(world, most):
    """The acts at which each stage of it ended."""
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
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return ends


@pytest.mark.parametrize("name", ["magnified", "bursts", "sluices", "draws", "evens", "lighthouse"])
def test_worlds_she_had_not_met_are_finished(name):
    world = TWENTY_SECOND[name]()
    assert len(_played(world, 200)) == len(world.maps)


def test_what_she_carries_is_read_where_it_shows():
    """The first stage could not be ended while only her own look was read."""
    assert _played(TWENTY_SECOND["stacked"](), 60)[:1]


def _marks(spent, of=6):
    picture = np.zeros((8, 20), np.int16)
    for number in range(of):
        picture[1:3, 1 + 3 * number:3 + 3 * number] = SPENT if number >= of - spent else FULL
    return picture


def _strip(number):
    return {(FULL, SPENT): (1, 2, 1 + 3 * number, 2 + 3 * number)}


def test_marks_that_go_one_after_another_at_bare_steps_count_her_steps():
    counter = WhatCountsHerSteps()
    assert not counter.at_a_bare_step(_strip(5), _marks(1)).any()
    assert not counter.at_a_bare_step(_strip(4), _marks(2)).any()
    counts = counter.at_a_bare_step(_strip(3), _marks(3))
    assert np.array_equal(counts, _marks(0) == FULL)
    # Filled again, and going on after that, it is the same row.
    assert counter.is_the_row(SPENT, FULL) and counter.is_the_row(FULL, SPENT) and not counter.is_the_row(FULL, FULL)


def test_marks_that_go_here_and_there_count_nothing():
    counter = WhatCountsHerSteps()
    for spent, number in enumerate((5, 1, 3), 1):
        assert not counter.at_a_bare_step(_strip(number), _marks(spent)).any()
    assert not counter.ways


def test_a_way_known_to_count_is_kept_over_a_stage_and_the_marks_are_not():
    counter = WhatCountsHerSteps()
    for spent, number in enumerate((5, 4, 3), 1):
        counter.at_a_bare_step(_strip(number), _marks(spent))
    counter.begin()
    assert counter.ways and not counter.went


def test_what_goes_there_as_she_comes_and_comes_back_by_a_key_is_what_she_has():
    shows, bare, held = ShownElsewhere(), np.zeros((6, 6), np.int16), np.zeros((6, 6), np.int16)
    held[0, 1] = THING
    assert not shows.came_onto({(0, 1)}, bare, held) and shows.has(held) == b""
    assert shows.used({(0, 1)}, held, bare)
    assert shows.has(held) and shows.has(held) != shows.has(bare)


def test_what_changes_there_and_never_back_is_not_what_she_has():
    shows, bare, held = ShownElsewhere(), np.zeros((6, 6), np.int16), np.zeros((6, 6), np.int16)
    held[0, 1] = THING
    shows.came_onto({(0, 1)}, bare, held)
    assert not shows.used({(5, 5)}, held, bare)
    assert not shows.used(set(), held, held)
    assert shows.has(held) == b""


def test_coming_onto_a_thing_is_enough_where_that_takes_it_up():
    """Told one taking up and one setting down, she knows the next by its look: to come there is all it needs."""
    def drawn(her, things, has):
        picture = np.zeros((6, 8), np.int16)
        for at in things:
            picture[at] = THING
        picture[her] = HER
        picture[0, 7] = THING if has else GROUND
        return picture

    does, none, size = DoesThere(), np.zeros((6, 8), bool), (1, 1)
    first, second = (3, 2), (3, 5)
    pictures = [drawn((3, 1), {first, second}, False), drawn(first, {second}, True), drawn((3, 3), {second}, True)]
    does.begin(pictures[0], (3, 1), size, GROUND)
    does.saw("right", False, (3, 1), first, size, pictures[0], pictures[1], GROUND, none)
    does.saw("right", False, first, (3, 3), size, pictures[1], pictures[2], GROUND, none)
    down = drawn((3, 3), {second}, False)
    does.saw("space", True, (3, 3), (3, 3), size, pictures[2], down, GROUND, none)
    assert does.elsewhere.empty == {(0, 7): GROUND}
    on = drawn((3, 4), {second, (3, 3)}, False)
    does.saw("right", False, (3, 3), (3, 4), size, down, on, GROUND, none)
    took = drawn(second, {(3, 3)}, True)
    assert does.saw("right", False, (3, 4), second, size, on, took, GROUND, none), "she did not reckon with having it"
    assert any(key == COMING for key, _mine, _there in does.did)
    assert look_at(does.under, second, size) == look_at(np.zeros((1, 1), np.int16), (0, 0), size)


def _board(colours, cell, line, at, picture):
    for row, whole in enumerate(colours):
        for column, colour in enumerate(whole):
            top, left = at[0] + row * (cell + line), at[1] + column * (cell + line)
            picture[top:top + cell, left:left + cell] = colour


def test_a_board_is_found_in_a_picture_of_it_at_another_size():
    picture, wanted = np.zeros((40, 40), np.int16), [[3, 6, 3], [6, 3, 3], [3, 3, 6]]
    _board([[3] * 3] * 3, 6, 1, (15, 10), picture)
    _board(wanted, 2, 0, (2, 2), picture)
    board = board_about(picture, (17, 12), (6, 6), {3, 6})
    assert board is not None and board.colours.shape == (3, 3)
    assert [shown.tolist() for shown in shown_elsewhere(picture, board, {3, 6})] == [wanted]


def test_a_place_with_another_number_of_cells_shows_no_board():
    picture = np.zeros((40, 40), np.int16)
    _board([[3] * 3] * 3, 6, 1, (15, 10), picture)
    _board([[3, 6], [6, 3]], 3, 0, (2, 2), picture)
    board = board_about(picture, (17, 12), (6, 6), {3, 6})
    assert board is not None and not list(shown_elsewhere(picture, board, {3, 6}))


def test_a_part_may_be_shown_turned_or_mirrored_every_way_there_is():
    part = np.arange(6).reshape(2, 3)
    assert len({(turned(part).shape, turned(part).tobytes()) for turned in TURNS}) == 8
