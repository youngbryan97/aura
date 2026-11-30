"""What she turns to, how well she tells how long it takes, and what she does on her own time are faculties she can see,
each measured by what came of it and unknown where nothing has.

A review of her code by ChatGPT that Bryan passed on (29 November 2026, points 2 and 32). How long a way takes is told
with those cut off before they were done, which had been counted as done when they were.
"""
from __future__ import annotations

import asyncio
import random

import pytest

from core.agency import where_she_falls_short as short
from core.agency.what_she_does_next import Done
from core.cognition import invoking_herself as invoking
from core.cognition.invoking_herself import AWay, Concern, done_by
from core.metacognition.faculty_model import FacultyRegistry

pytestmark = pytest.mark.unit


@pytest.fixture
def kept(monkeypatch):
    import core.runtime.what_she_learned as learned

    held: dict[str, dict] = {}

    def change(name, how, then=None):
        changed = how(dict(held.get(name) or {}))
        if changed is not None:
            held[name] = changed

    monkeypatch.setattr(learned, "change", change)
    monkeypatch.setattr(learned, "recall", lambda name: held.get(name))
    return held


# ── how long it takes, with those cut off ───────────────────────────────────


def test_with_none_cut_off_it_is_the_share_that_were_done_by_then():
    pick = random.Random(3)
    for _ in range(50):
        took = [(float(pick.randrange(1, 30)), True) for _ in range(pick.randrange(1, 20))]
        for has in (0.5, 5.0, 12.0, 40.0):
            assert done_by(took, has) == pytest.approx(sum(seconds <= has for seconds, _done in took) / len(took))


def test_it_is_as_kaplan_and_meier_worked_it_out():
    """Worked by hand: at 2, one of five is done; at 5, one of the three still going; at 9, the one that is left."""
    took = [(2.0, True), (3.0, False), (5.0, True), (6.0, False), (9.0, True)]
    for has, still_going in ((1.0, 1.0), (2.0, 4 / 5), (4.0, 4 / 5), (5.0, 4 / 5 * 2 / 3), (8.0, 4 / 5 * 2 / 3), (9.0, 0.0)):
        assert done_by(took, has) == pytest.approx(1.0 - still_going)
    assert done_by([], 5.0) == 0.0


def test_one_cut_off_is_not_taken_to_be_done_a_moment_later(kept):
    kept[invoking.KEPT] = {"slow": [[10.0, 0]] * 8}
    assert invoking._chance_in_time("slow", 10.0) == pytest.approx(1 / 10), "in ten seconds it never has been"
    assert invoking._chance_in_time("slow", 11.0) is None, "of eleven, nothing says"
    kept[invoking.KEPT] = {"slow": [[10.0, 0]] * 8 + [[60.0, 1]]}
    assert invoking._chance_in_time("slow", 30.0) == pytest.approx(1 / 3) and invoking._chance_in_time("slow", 90.0) > 0.5


def test_what_was_kept_before_is_still_read(kept):
    kept[invoking.KEPT] = {"a way": [3.0, 4.0, 50.0]}
    assert invoking._chance_in_time("a way", 10.0) == pytest.approx(3 / 5) and invoking._chance_in_time("another", 10.0) is None


def test_it_is_nearer_the_truth_than_counting_those_cut_off_as_done():
    """Of ways that take different times, each given up on at a time of its own, how many are done in 30 seconds."""
    pick, off_by, was_off_by = random.Random(11), [], []
    for _ in range(300):
        typical = pick.uniform(10.0, 60.0)
        truth = 1.0 - 2.718281828 ** (-30.0 / typical)
        took = []
        for _ in range(20):
            seconds, given_up = pick.expovariate(1.0 / typical), pick.uniform(5.0, 45.0)
            took.append((min(seconds, given_up), seconds <= given_up))
        off_by.append(abs(done_by(took, 30.0) - truth))
        was_off_by.append(abs(sum(seconds <= 30.0 for seconds, _done in took) / len(took) - truth))
    assert sum(off_by) / len(off_by) < 0.7 * sum(was_off_by) / len(was_off_by)


# ── how well she tells it ───────────────────────────────────────────────────


def _turn_to(monkeypatch, kept, takes_s: float, has_s: float):
    async def invoke(_concern):
        await asyncio.sleep(takes_s)
        return "done"

    way = AWay("a way", "for it", invoke)

    async def considered(concern, offered=(), **_how):
        return way, None

    monkeypatch.setattr(invoking, "considered", considered)
    return asyncio.run(invoking.invoked(Concern("x", "a kind", "a task", has_s=has_s, private=True)))


def test_what_she_took_to_be_the_chance_is_kept_beside_whether_it_was_in_time(monkeypatch, kept):
    _turn_to(monkeypatch, kept, 0.0, 2.0)
    assert invoking.FORETOLD_KEPT not in kept and invoking.how_far_off_she_tells_time() is None, "the first time she had no view"
    _turn_to(monkeypatch, kept, 0.0, 2.0)
    assert kept[invoking.FORETOLD_KEPT]["told"] == [[pytest.approx(2 / 3, abs=1e-3), 1]]
    cut_off = _turn_to(monkeypatch, kept, 5.0, 0.2)
    assert cut_off.found is None and [done for _seconds, done in kept[invoking.KEPT]["a way"]] == [1, 1, 0]
    told = kept[invoking.FORETOLD_KEPT]["told"]
    assert len(told) == 2 and told[1][1] == 0
    assert invoking.how_far_off_she_tells_time() == pytest.approx(sum((chance - came) ** 2 for chance, came in told) / 2)


def test_how_far_off_she_is_is_none_before_any_and_a_quarter_for_one_in_two(kept):
    assert invoking.how_far_off_she_tells_time() is None
    kept[invoking.FORETOLD_KEPT] = {"told": [[0.5, 0], [0.5, 1]]}
    assert invoking.how_far_off_she_tells_time() == pytest.approx(0.25)
    kept[invoking.FORETOLD_KEPT] = {"told": [[1.0, 1], [0.0, 0]]}
    assert invoking.how_far_off_she_tells_time() == 0.0


# ── as faculties ────────────────────────────────────────────────────────────


def _declared() -> FacultyRegistry:
    registry = FacultyRegistry()
    invoking.declare_what_she_does_faculties(registry)
    return registry


def _readings(registry: FacultyRegistry) -> dict[str, float | None]:
    return {metric.metric_id: metric.read().value for faculty in registry.all() for metric in faculty.metrics}


def test_where_nothing_has_come_of_anything_each_is_unknown_and_not_nothing(monkeypatch, kept):
    monkeypatch.setattr(short, "_now", list)
    assert _readings(_declared()) == {"ways_that_came_to_it": None, "how_far_off_she_tells_time": None, "acts_that_got_somewhere": None,
                                      "sorts_of_act_short_in_nothing": None, "expected_nearer_than_the_average": None}


def test_each_is_measured_by_what_came_of_it(monkeypatch, kept):
    kept[invoking.CAME_TO] = {"a task": {"a way": [1, 1, 0]}, "another": {"a way": [0]}}
    kept[invoking.FORETOLD_KEPT] = {"told": [[0.9, 1]]}
    done = ([Done(float(i), "carry_on", "", "", 0.0, 1.0, -1.0, 0.0, -0.9) for i in range(8)]
            + [Done(50.0 + i, "make", "", "", 0.5, 1.0, 0.4, 0.3, -0.9) for i in range(2)]
            + [Done(90.0, "objective", "", "", 0.0, 1.0, -1.0, 0.0)])
    monkeypatch.setattr(short, "_now", lambda: [one for one in short.outcomes_of(done) if one.kind not in short.NOT_HERS_TO_BETTER])
    read = _readings(_declared())
    assert read["ways_that_came_to_it"] == 0.5 and read["how_far_off_she_tells_time"] == pytest.approx(0.01)
    assert read["acts_that_got_somewhere"] == pytest.approx(0.2), "setting out is its steps'"
    # Going on falls short and making does not. Her expectation was nearer for the two makings, of ten.
    assert read["sorts_of_act_short_in_nothing"] == 0.5 and read["expected_nearer_than_the_average"] == pytest.approx(0.2)


def test_her_model_of_herself_has_them_and_what_cannot_be_measured_is_still_unknown():
    from core.metacognition.default_faculties import ensure_default_faculties, reset_default_faculties_for_test

    reset_default_faculties_for_test()
    registry = ensure_default_faculties()
    assert {"turning_to_herself", "acting_on_her_own_time", "deciding_with_her_whole_mind"} <= {one.faculty_id for one in registry.all()}
    # Judging one way's time is not reasoning about time, and neither of these has anything that measures it.
    assert {"temporal_reasoning", "reasoning"} <= set(registry.assess().blind_spots())
