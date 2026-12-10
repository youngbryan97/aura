"""Fields of arrival bent round what stops a mover, and what meeting one kind does to another's going
(core/cognition/round_what_stops_it.py, core/cognition/what_a_meeting_does_to_a_going.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from core.cognition.round_what_stops_it import blocked_by, cells_crossed, round_what_stops_it, time_to_cross
from core.cognition.what_a_meeting_does_to_a_going import MeetingsSeen, met_along
from core.cognition.where_each_can_be import directions

pytestmark = pytest.mark.unit

WAYS = directions(2)


def _inside(columns, rows):
    return lambda cell: 0 <= cell[0] < columns and 0 <= cell[1] < rows


def test_a_line_is_walked_cell_by_cell():
    traversed = [(0, 0), (1, 0), (2, 1), (3, 1)]
    assert cells_crossed((0.5, 0.5), (3.5, 1.5)) == traversed
    assert cells_crossed((3.5, 1.5), (0.5, 0.5)) == traversed[::-1]
    assert cells_crossed((1.5, 0.5), (1.0, 1.0)) == [(1, 0), (1, 1)]
    assert cells_crossed((0.5, 0.5, 0.5), (0.5, 0.5, 2.5)) == [(0, 0, 0), (0, 0, 1), (0, 0, 2)]


def test_open_ground_is_crossed_as_straight_as_the_hull_allows():
    field = round_what_stops_it(WAYS, np.ones(len(WAYS)), (10.5, 10.5), lambda c: False, 30.0, _inside(40, 30))
    assert field[(15, 10)] == pytest.approx(5.0, abs=1e-6)
    assert field[(14, 13)] == pytest.approx(time_to_cross(WAYS, np.ones(len(WAYS)), (4.0, 3.0)), abs=1e-6)


def test_a_wall_is_gone_round_and_what_is_shut_in_is_out_of_reach():
    wall = {(20, y) for y in range(25)}
    field = round_what_stops_it(WAYS, np.ones(len(WAYS)), (10.5, 10.5), wall.__contains__, 60.0, _inside(40, 30))
    round_its_end = math.hypot(20 - 10.5, 25 - 10.5) + math.hypot(25.5 - 20, 25 - 10.5)
    assert field[(25, 10)] == pytest.approx(round_its_end, rel=0.05)
    walled_off = round_what_stops_it(WAYS, np.ones(len(WAYS)), (5.5, 5.5), lambda c: c[0] == 30, 100.0, _inside(40, 30))
    assert (35, 15) not in walled_off and (29, 15) in walled_off


def test_what_only_falls_reaches_below_and_never_above():
    falls = np.maximum(WAYS @ np.array([0.0, 2.0]), 0.0) + 0.2 * np.abs(WAYS[:, 0])
    field = round_what_stops_it(WAYS, falls, (5.5, 5.5), lambda c: False, 5.0, _inside(40, 30))
    assert field[(5, 12)] == pytest.approx(3.5, abs=0.05) and (5, 2) not in field


def test_a_mover_touching_a_box_is_not_in_it():
    blocked = blocked_by([((50.0, 58.0), (100.0, 16.0))], (16.0, 16.0), (16.0, 16.0))
    # A mover of 16 standing on the box has its middle 16 above the box's: its cell is free, the box's are not.
    assert not blocked((3, 2)) and blocked((3, 3))


def test_what_meeting_a_kind_does_is_read_off_what_was_seen():
    seen = MeetingsSeen()
    for _ in range(9):
        seen.met("ball", "wall", 200.0, -190.0)
        seen.met("walker", "wall", 60.0, 0.0)
        seen.met("walker", "coin", 60.0, 60.0)
    assert seen.keeps("ball", "wall")[0] == pytest.approx(-0.95)
    assert seen.solid_to("walker") == {"wall": 0.0}
    assert "coin" not in seen.solid_to("walker")


def test_the_way_two_met_is_the_way_they_came_together():
    # Coming down onto a floor: apart along up and down a moment ago, overlapping along the floor all the while.
    assert met_along((50.0, 43.0), (16.0, 16.0), (0.0, 120.0), (60.0, 58.0), (100.0, 16.0), 1 / 30) == 1
    # Walking into a wall from the left.
    assert met_along((43.0, 50.0), (16.0, 16.0), (120.0, 0.0), (58.0, 50.0), (16.0, 60.0), 1 / 30) == 0
    # Touching all along is no meeting.
    assert met_along((50.0, 42.0), (16.0, 16.0), (30.0, 0.0), (60.0, 58.0), (100.0, 16.0), 1 / 30) is None


def test_observed_thin_box_blocks_the_whole_sweep_even_between_clear_cells():
    from core.cognition.swept_boxes import SweptBoxes

    wall = SweptBoxes([((1.0, 1.5), (0.01, 3.0))], (0.1, 0.1))
    assert wall.clear((0.5, 1.5), (0.5, 1.5))
    assert wall.clear((1.5, 1.5), (1.5, 1.5))
    assert not wall.clear((0.5, 1.5), (1.5, 1.5))
    assert not wall.clear((1.5, 1.5), (0.5, 1.5))
    field = round_what_stops_it(
        WAYS, np.ones(len(WAYS)), (0.5, 1.5), lambda cell: False,
        10.0, _inside(4, 3), geometry=wall,
    )
    assert (0, 2) in field
    assert (1, 1) not in field


def test_directionally_constrained_motion_does_not_need_to_reach_a_cell_center():
    right = np.maximum(WAYS @ np.array([2.0, 0.0]), 0.0)
    field = round_what_stops_it(WAYS, right, (0.8, 1.2), lambda cell: False, 2.0, _inside(5, 3))
    assert field[(3, 1)] == pytest.approx(1.5)
    assert set(cell[1] for cell in field) == {1}


def test_a_sweep_in_an_arbitrary_frame_distinguishes_tangency_and_penetration():
    from core.cognition.swept_boxes import SweptBoxes

    wall = SweptBoxes([((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))], (1.0, 1.0, 1.0))
    assert wall.clear((-5.0, 0.0, 1.5), (5.0, 0.0, 1.5))
    assert not wall.clear((-5.0, 0.0, 1.499), (5.0, 0.0, 1.499))
    assert wall.clear((-5.0, 0.0, 1.49), (5.0, 0.0, 2.0))


def test_ball_sweep_can_clear_a_corner_that_a_box_envelope_would_hit():
    from core.cognition.swept_boxes import SweptBoxes

    obstacles = [((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))]
    boxes = SweptBoxes(obstacles, (0.0, 0.0, 0.0))
    grown = SweptBoxes(obstacles, (1.0, 1.0, 1.0))
    assert not grown.clear((-3.0, 1.4, 1.4), (3.0, 1.4, 1.4))
    assert boxes.first_ball_entries((-3.0, 1.4, 1.4), (3.0, 1.4, 1.4), 0.5) == ()
    hit, = boxes.first_ball_entries((-3.0, 1.3, 1.3), (3.0, 1.3, 1.3), 0.5)
    assert hit.fraction == pytest.approx((2.0 - math.sqrt(0.25 - 2 * 0.09)) / 6.0)
    assert hit.normal[0] > 0 > hit.normal[1] and hit.normal[1] == pytest.approx(hit.normal[2])
    assert np.linalg.norm(hit.normal) == pytest.approx(1.0)
