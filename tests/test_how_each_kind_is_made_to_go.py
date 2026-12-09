"""The programs games move things with, told apart by what each foretells of a kind against what is foretold now
(core/cognition/how_each_kind_is_made_to_go.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from core.cognition.how_each_kind_is_made_to_go import HowEachKindGoes, PulledAndSlowed, Seen, Track

pytestmark = pytest.mark.unit

STEP = 1 / 30
WINDOWS = (0.15, 0.3, 0.6, 1.2)


def _goes_on(start: Seen, after: np.ndarray) -> np.ndarray:
    """What is foretold now, in these tests: it goes on as it is going."""
    return start.place[None, :] + after[:, None] * start.going[None, :]


def _watch(told, kind, name, places, *, start=0.0, hers=None):
    """Feeds a mover's places, one a picture, with its going read from the last two."""
    for i in range(1, len(places)):
        going = (np.asarray(places[i]) - np.asarray(places[i - 1])) / STEP
        her = None if hers is None else (np.asarray(hers[i], dtype=float), (np.asarray(hers[i]) - np.asarray(hers[i - 1])) / STEP)
        told.saw(kind, name, Seen(start + i * STEP, np.asarray(places[i], dtype=float), going,
                                  None if her is None else her[0], None if her is None else her[1]), _goes_on)


def _round(seconds, low=50.0, high=150.0, speed=60.0):
    x, way, places = low, 1.0, []
    for _ in range(int(seconds / STEP)):
        places.append((x, 100.0))
        x += way * speed * STEP
        if x >= high or x <= low:
            way, x = -way, min(max(x, low), high)
    return places


def test_a_walker_on_a_round_is_foretold_turning_back_where_it_turned_before():
    told = HowEachKindGoes(WINDOWS, still_below=5.0)
    _watch(told, "walker", 1, _round(60.0))
    assert told.chosen("walker").name == "turns back at its ends"
    # Going right at 140, its turning place at 150 is 10 ahead: a second on it is 50 back the other way.
    now = Seen(100.0, np.array([140.0, 100.0]), np.array([60.0, 0.0]))
    ahead = told.ahead("walker", 1, now, np.array([1.0]))
    assert ahead[0, 0] == pytest.approx(100.0, abs=3.0)


def test_what_goes_on_as_it_is_going_keeps_what_is_foretold_now():
    told = HowEachKindGoes(WINDOWS, still_below=5.0)
    for name in range(30):
        _watch(told, "shot", name, [(10.0 + 200.0 * STEP * i, 50.0 + name) for i in range(40)], start=name * 2.0)
    assert told.chosen("shot") is None


def test_a_pull_and_a_drag_are_found_together():
    pull, drag = np.array([0.0, 300.0]), 1.5
    tracks = []
    for thrown in range(4):
        track, place, going = Track(1000), np.array([0.0, 0.0]), np.array([120.0 + 20 * thrown, -200.0])
        for i in range(60):
            track.add(Seen(i * STEP, place.copy(), going.copy()), 1.0)
            going = going + (pull - drag * going) * STEP
            place = place + going * STEP
        tracks.append(track)
    fitted = PulledAndSlowed()
    fitted.learn(tracks, 1.0)
    assert fitted.pull == pytest.approx(pull, abs=6.0) and fitted.drag == pytest.approx(drag, abs=0.1)


def test_what_goes_round_a_cycle_is_foretold_from_its_last_one():
    told = HowEachKindGoes(WINDOWS, still_below=5.0)
    places = [(200 + 60 * math.cos(2 * math.pi * i * STEP / 2.0), 150 + 60 * math.sin(2 * math.pi * i * STEP / 2.0))
              for i in range(int(40 / STEP))]
    _watch(told, "platform", 1, places)
    chosen = told.chosen("platform")
    assert chosen is not None and chosen.name == "repeats" and chosen.cycle == pytest.approx(2.0, abs=0.05)


def test_one_that_comes_for_her_is_foretold_coming_for_her():
    told = HowEachKindGoes(WINDOWS, still_below=5.0)
    for name in range(12):
        her = [(300.0 + 40.0 * math.sin(i * STEP), 200.0) for i in range(90)]
        place, places = np.array([20.0 * name, 0.0]), []
        for i in range(90):
            places.append(tuple(place))
            way = np.asarray(her[i]) - place
            place = place + way / np.linalg.norm(way) * 80.0 * STEP
        _watch(told, "chaser", name, places, start=name * 4.0, hers=her)
    assert told.chosen("chaser").name in ("comes for where she is", "comes for where she will be")


def test_the_programs_are_written_for_any_number_of_dimensions():
    told = HowEachKindGoes(WINDOWS, still_below=5.0)
    places = [(0.0, 0.0, 20.0 + 10.0 * (abs(((i * STEP * 30.0) % 60.0) - 30.0))) for i in range(int(60 / STEP))]
    _watch(told, "lift", 1, places)
    assert told.chosen("lift") is not None
