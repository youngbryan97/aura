"""How far each kind gets in each span of time, and what it sends, learned from places seen over time in any number of
dimensions (core/cognition/what_each_was_seen_to_cover.py, core/cognition/where_each_can_be.py ``Ranges``)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from core.cognition.what_each_was_seen_to_cover import TravelSeen
from core.cognition.where_each_can_be import Capability, Ranges, directions

pytestmark = pytest.mark.unit

STEP = 1 / 30
WINDOWS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _round_trip(travel, kind, name, seconds, *, low=0.0, high=100.0, speed=50.0, start=0.0):
    """A walker that goes from ``low`` to ``high`` and back at ``speed``, over and over."""
    x, way = low, 1.0
    for step in range(int(seconds / STEP)):
        travel.saw(kind, name, start + step * STEP, (x, 0.0), (way * speed, 0.0))
        x += way * speed * STEP
        if not low <= x <= high:
            way, x = -way, min(max(x, low), high)


def test_a_walker_on_a_round_never_gets_further_than_its_round_however_long_it_goes():
    travel = TravelSeen()
    travel.ask(WINDOWS)
    for name in range(3):
        _round_trip(travel, "walker", name, 120.0)
    walker = travel.ranges(["walker"], mostly=0.95, ways=directions(2))
    right = int(np.argmax(walker.ways @ np.array([1.0, 0.0])))
    assert walker.support[0, right] == pytest.approx(12.5, rel=0.1)
    # Going at 50 a second for two seconds would be 100 and for four 200; its round is 100, and it takes four seconds.
    assert walker.support[3, right] <= 101.0 and walker.support[4, right] <= 1.0
    speed = Capability.seen([(50.0, 0.0), (-50.0, 0.0)], directions(2))
    places = np.array([[150.0, 0.0], [80.0, 0.0]])
    assert math.isinf(walker.soonest((0.0, 0.0), places, (1.0, 1.0))[0])
    assert speed.soonest((0.0, 0.0), places, (1.0, 1.0))[0] == pytest.approx(149.0 / 50.0, rel=0.03)
    assert walker.soonest((0.0, 0.0), places, (1.0, 1.0))[1] < 4.0
    assert walker.known(0.95)


def test_one_heading_left_gets_left_first():
    travel = TravelSeen()
    travel.ask(WINDOWS)
    _round_trip(travel, "walker", 1, 240.0)
    going_left = travel.ranges(["walker"], heading=(-1, 0), mostly=0.95, ways=directions(2))
    either = travel.ranges(["walker"], mostly=0.95, ways=directions(2))
    right = int(np.argmax(going_left.ways @ np.array([1.0, 0.0])))
    # A quarter of a second on, one going left is to the right of where it was only where it turned at the end of its
    # round: 2.5 at most, of the 12.5 either heading can go.
    assert going_left.support[0, right] <= 3.0 and either.support[0, right] >= 10.0


def test_a_hopper_gets_as_far_as_its_hops_and_pauses_take_it():
    travel = TravelSeen()
    travel.ask(WINDOWS)
    x, at = 0.0, 0.0
    for _hop in range(200):
        for _step in range(6):
            travel.saw("hopper", 1, at, (x, 0.0), (150.0, 0.0))
            x, at = x + 150.0 * STEP, at + STEP
        for _step in range(24):
            travel.saw("hopper", 1, at, (x, 0.0), (0.0, 0.0))
            at += STEP
    hopper = travel.ranges(["hopper"], ways=directions(2))
    right = int(np.argmax(hopper.ways @ np.array([1.0, 0.0])))
    # 30 a hop, a hop a second: about 30 in a second, where its speed says 150.
    assert hopper.support[2, right] == pytest.approx(30.0, abs=6.0)


def test_a_shot_is_seen_coming_out_of_what_sends_it_and_its_reach_ends_with_it():
    travel = TravelSeen()
    travel.ask(WINDOWS)
    at = 0.0
    for shot in range(80):
        travel.born("shot", "turret", (10.0, 0.0))
        x = 10.0
        for _step in range(int(0.6 / STEP)):
            travel.saw("shot", shot, at, (x, 0.0), (200.0, 0.0))
            x, at = x + 200.0 * STEP, at + STEP
    travel.born("spark")
    assert travel.sent_by(["turret"]) == {"shot": [(10.0, 0.0)] * 50}
    shot = travel.ranges(["shot"], ways=directions(2))
    right = int(np.argmax(shot.ways @ np.array([1.0, 0.0])))
    left = int(np.argmax(shot.ways @ np.array([-1.0, 0.0])))
    assert shot.support[0, right] == pytest.approx(50.0, rel=0.05)
    # It cannot hover: a quarter of a second on, it is not where it was.
    assert shot.support[0, left] < -40.0
    # It is gone within a second.
    assert np.isnan(shot.support[2:]).all()
    soonest = shot.soonest((0.0, 0.0), np.array([[100.0, 0.0], [-30.0, 0.0], [300.0, 0.0]]), (2.0, 2.0))
    assert soonest[0] == pytest.approx(98.0 / 200.0, rel=0.05)
    assert math.isinf(soonest[1]) and math.isinf(soonest[2])


def test_places_in_three_dimensions_are_read_the_same_way():
    travel = TravelSeen()
    travel.ask((0.5, 1.0))
    for step in range(int(60 / STEP)):
        t = step * STEP
        travel.saw("drone", 1, t, (20.0 * math.cos(t), 20.0 * math.sin(t), 5.0 * t), (0.0, 0.0, 5.0))
    drone = travel.ranges(["drone"], ways=directions(3))
    up = int(np.argmax(drone.ways @ np.array([0.0, 0.0, 1.0])))
    down = int(np.argmax(drone.ways @ np.array([0.0, 0.0, -1.0])))
    assert drone.support[1, up] == pytest.approx(5.0, rel=0.05) and drone.support[1, down] < 0.0


def test_between_two_spans_its_reach_grows_evenly_and_ends_where_nothing_lasted():
    ranges = Ranges(directions(1), np.array([1.0, 2.0]), np.array([[10.0, 0.0], [np.nan, np.nan]]), np.array([60, 0]))
    assert ranges.by(0.5).tolist() == [5.0, 0.0]
    assert np.isnan(ranges.by(1.5)).all()
    soonest = ranges.soonest((0.0,), np.array([[5.0], [10.0], [11.0]]), (0.0,))
    assert soonest[0] == pytest.approx(0.5) and soonest[1] == pytest.approx(1.0) and math.isinf(soonest[2])


def test_a_shot_not_yet_sent_is_seen_coming_out_of_its_sender():
    from core.agency.the_ways_each_can_go import what_she_sees

    travel = TravelSeen()
    travel.ask((0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2))
    at = 0.0
    for shot in range(80):
        travel.born(7, 5, (-12.0, 0.0))
        x = 288.0
        for _step in range(int(1.5 / STEP)):
            travel.saw(7, shot, at, (x, 100.0), (-200.0, 0.0))
            x, at = x - 200.0 * STEP, at + STEP
    physics = SimpleNamespace(travel=travel, alike_kinds=lambda kind: (kind,), looks={7: ((255, 0, 0), 16.0)},
                              goings=lambda kind: [])
    turret = SimpleNamespace(number=2, kind=5, x=300.0, y=100.0, w=20.0, h=20.0, vx=0.0, vy=0.0, moved=False)
    times = np.arange(1, 37) * STEP
    xs = np.full(len(times), 100.0)
    seen = what_she_sees((20.0, 20.0), (100.0, 100.0), times, [(xs, xs)], [turret], costly=[], physics=physics,
                         picture=(200, 400), costs=lambda kind: kind == 7)
    sent = ("sent by", 2, 7)
    assert sent in seen.in_its_path["her"]
    # Fired now, it is where she stands a second on: 188 away at 200 a second, less the two bodies.
    assert seen.in_its_path["her"][sent] == pytest.approx(0.78, abs=0.1)
