"""In a world that does not wait: where she and each thing can be over the moment, and what she does with it
(core/agency/the_ways_each_can_go.py)."""
from __future__ import annotations

import math
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from core.agency.imagining_ahead import best_plan
from core.agency.the_ways_each_can_go import (
    STILL_BELOW,
    a_safer_place,
    capability_of,
    said_of,
    swerve_shares,
    what_she_sees,
)
from core.agency.what_meeting_things_does import AVOID

pytestmark = pytest.mark.unit


class _Seen(SimpleNamespace):
    def where_at(self, after):
        return self.x + self.vx * after, self.y + self.vy * after


class _Physics:
    """What her physics keeps of each kind's goings."""

    def __init__(self, goings):
        self._goings = goings

    def goings(self, kind):
        return list(self._goings.get(kind, []))

    def fastest(self, kind):
        speeds = sorted(math.hypot(*g) for g in self._goings.get(kind, []))
        return speeds[int(len(speeds) * 0.95)] if len(speeds) >= 5 else 0.0

    def gravity(self, kind):
        return 0.0, 0.0


ALONG_THE_GROUND = [(150.0, 1.0), (-150.0, -2.0), (140.0, 0.0), (-145.0, 1.5), (150.0, 0.5), (-150.0, 0.0)]


def test_what_a_kind_has_been_seen_to_do_is_the_ways_it_can_go():
    physics = _Physics({3: ALONG_THE_GROUND, 4: ALONG_THE_GROUND * 5 + [(9000.0, 0.0)]})
    walker = capability_of(physics, 3)
    assert walker.share_along(0, STILL_BELOW) == 1.0 and walker.share_along(1, STILL_BELOW) == 0.0
    # A going far beyond what its kind mostly does is taken for a misreading.
    assert capability_of(physics, 4).support.max() == pytest.approx(150.0, rel=0.01)
    assert capability_of(physics, 9) is None
    assert STILL_BELOW == pytest.approx(4.87, abs=0.01)
    shares = swerve_shares(physics, [SimpleNamespace(kind=3), SimpleNamespace(kind=9)])
    assert shares.tolist() == [[1.0, 0.0], [1.0, 1.0]]


def _jump(after):
    return 0.0, -max(0.0, 400.0 * after - 500.0 * after * after) if after < 0.8 else 0.0


def _choosing(walker, physics):
    mine = _Seen(number=0, kind=0, x=200.0, y=280.0, w=30.0, h=20.0, vx=0.0, vy=0.0, moved=False)
    return SimpleNamespace(
        mine=mine, ways={"left": (-60.0, 0.0), "right": (60.0, 0.0)}, moves=SimpleNamespace(shape=(300, 400)),
        others=lambda: [walker], stance=lambda thing: AVOID, physics=physics, caution=1.0, response_s=0.0,
        lifts=["up"], press_paths=lambda key: _jump if key == "up" else None, rest=(0.0, 0.0), barred=None,
        meeting=SimpleNamespace(), swerve=lambda thing: 300.0, answer_s=lambda: 0.25)


def test_a_thing_that_cannot_go_up_cannot_swerve_up_into_a_jump_over_it():
    """It runs at her too fast to get out of the way of, and passes under her while she is in the air."""
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-400.0, vy=0.0, moved=True)
    over = best_plan(_choosing(walker, _Physics({3: ALONG_THE_GROUND})), "", (None, None))
    assert over.costs == 0 and over.plan.presses
    # Not knowing which ways it goes, its swerve could take it anywhere: no jump over it is clear of that.
    unknown = best_plan(_choosing(walker, _Physics({})), "", (None, None))
    assert not (unknown.costs == 0 and unknown.plan.presses)


def test_what_she_sees_from_every_way_she_imagines():
    walker = _Seen(number=3, kind=3, x=300.0, y=280.0, w=24.0, h=20.0, vx=-150.0, vy=0.0, moved=True)
    imagined = best_plan(_choosing(walker, _Physics({3: ALONG_THE_GROUND})), "", (None, None))
    seen = imagined.seen
    here = (200 // 30, 280 // 20)
    assert seen.hers[here] == 0.0
    # Her jumps take her up a few cells; the walker can be in none of them.
    high = [cell for cell in seen.hers if cell[1] <= here[1] - 3]
    assert high and all(math.isinf(seen.margin[cell]) for cell in high)
    assert 3 in seen.in_its_path["her"] and seen.in_its_path["her"][3] < 1.0
    assert seen.out_of_reach == frozenset()
    said = said_of(seen, lambda number: f"thing {number}")
    assert said["could_be_where_she_is"] == {"thing 3": round(seen.in_its_path["her"][3], 2)}


def test_what_could_be_nowhere_she_can_concerns_her_not():
    walker = _Seen(number=3, kind=3, x=60.0, y=40.0, w=24.0, h=20.0, vx=150.0, vy=0.0, moved=True)
    times = np.arange(1, 11) * 0.1
    paths = [(200.0 + 60.0 * times, np.full(len(times), 280.0))]
    seen = what_she_sees((30.0, 20.0), (200.0, 280.0), times, paths, [walker], costly=[3],
                         physics=_Physics({3: ALONG_THE_GROUND}))
    assert seen.out_of_reach == frozenset({3}) and not seen.in_its_path


def test_in_something_s_path_she_makes_for_where_she_has_stood_that_it_reaches_last():
    walker = _Seen(number=3, kind=3, x=60.0, y=280.0, w=24.0, h=20.0, vx=150.0, vy=0.0, moved=True)
    times = np.arange(1, 11) * 0.1
    paths = [(200.0 + way * times, np.full(len(times), 280.0)) for way in (-60.0, 0.0, 60.0)]
    seen = what_she_sees((30.0, 20.0), (200.0, 280.0), times, paths, [walker], costly=[3],
                         physics=_Physics({3: ALONG_THE_GROUND}))
    assert "her" in seen.in_its_path
    stood = deque([(250.0, 280.0), (150.0, 280.0)])
    safer = a_safer_place(seen, (30.0, 20.0), stood)
    assert safer is not None and safer[0] > 200.0
    # Never having stood anywhere further from it, she has nowhere safer to make for.
    assert a_safer_place(seen, (30.0, 20.0), deque([(150.0, 280.0)])) is None
    assert a_safer_place(None, (30.0, 20.0), stood) is None
