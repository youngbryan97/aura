"""She thinks on while another pass is likely to change her answer, as her own passes have shown it.

Her compiled search, given a time it means to take, decided when to stop by a rule set by hand: so much more time for
each change of its best move, so much for a falling score. Whether another depth changes the answer can be learned
from her own searches instead: each completed depth is a case, with how often the answer has changed lately, how long
it has held, how far the judgement just fell, how deep it is, and whether the next depth changed it
(core/cognition/when_more_thought_changes_the_answer.py). The fitted curve reaches the search as habits, and a soft
time is spent by it: steady decisions give their time to unsteady ones.
"""
from __future__ import annotations

import json
import math
import random

import pytest

from core.cognition.when_more_thought_changes_the_answer import (
    ENOUGH_CASES,
    ENOUGH_TIMED,
    WhenMoreThoughtChanges,
    cases_from,
)


def test_each_pass_but_the_first_and_last_is_a_case_with_whether_the_next_changed_the_answer() -> None:
    passes = [(1, 30, False, 1), (2, 40, True, 2), (3, -60, False, 4), (4, -50, True, 9), (5, -50, False, 20)]
    cases = cases_from(passes, margin=50)
    assert [c[-1] for c in cases] == [0, 1, 0]
    changes, held, fell, depth, share, _ = cases[1]
    # Depth 3: the change at depth 2 has faded by half, the answer has held one pass, the judgement fell two margins.
    assert (changes, held, fell, depth) == (0.5, 1.0, 2.0, 3.0)
    # A search that did not say how its work was shared leaves that sign unknown.
    assert math.isnan(share)


def test_a_pass_that_counts_its_work_by_answer_gives_the_share_that_went_to_the_one_it_gave() -> None:
    passes = [(1, 30, False, 1, 0.3), (2, 40, True, 2, 0.4), (3, 45, False, 4, 0.9), (4, 44, False, 9, 0.95)]
    assert [c[4] for c in cases_from(passes, margin=50)] == [0.4, 0.9]
    # A share that is no share (outside nought to one, or not a number) is unknown, not a sign.
    assert math.isnan(cases_from([(1, 0, False, 1, 1.5), (2, 0, False, 2, "x"), (3, 0, True, 3, None)], 50)[0][4])


def test_a_curve_is_fitted_only_on_enough_cases_and_reads_unsteadiness_as_it_was() -> None:
    rng = random.Random(5)
    record = WhenMoreThoughtChanges()
    record.cases = [(1.0, 0.0, 0.0, 8.0, 1)] * 10
    assert not record.fit()
    cases = []
    for _ in range(ENOUGH_CASES * 4):
        changes, held = rng.random() * 2, float(rng.randint(0, 6))
        chance = 0.6 if changes > 1 else 0.1 if held >= 3 else 0.25
        cases.append((changes, held, rng.uniform(-1, 1), float(rng.randint(3, 14)), int(rng.random() < chance)))
    record.cases = cases
    assert record.fit()
    assert record.chance(1.8, 0, 0, 8) > record.mean > record.chance(0.0, 6, 0, 8)
    assert set(record.as_habits()) == {"flip_mean", "flip_level", "flip_changes", "flip_held", "flip_fell",
                                       "flip_depth"}


def _cases_where_the_share_decides(rng: random.Random, n: int) -> list[tuple]:
    """Passes whose next pass changes the answer by how much of their work went to it, and by nothing else."""
    cases = []
    for _ in range(n):
        share = rng.random()
        chance = 0.45 if share < 0.4 else 0.05
        cases.append((rng.random() * 2, float(rng.randint(0, 6)), rng.uniform(-1, 1), float(rng.randint(3, 14)),
                      share, int(rng.random() < chance)))
    return cases


def test_a_curve_reads_an_answer_that_took_nearly_all_of_a_pass_as_settled() -> None:
    record = WhenMoreThoughtChanges(cases=_cases_where_the_share_decides(random.Random(7), ENOUGH_CASES * 4))
    assert record.fit()
    assert record.chance(1.0, 2, 0, 8, share=0.2) > record.mean > record.chance(1.0, 2, 0, 8, share=0.9)
    assert record.as_habits()["flip_share"] < 0


def test_a_record_kept_before_the_share_was_counted_is_read_back_and_fitted_as_before() -> None:
    rng = random.Random(5)
    old = []
    for _ in range(ENOUGH_CASES * 4):
        changes, held = rng.random() * 2, float(rng.randint(0, 6))
        chance = 0.6 if changes > 1 else 0.1 if held >= 3 else 0.25
        old.append([round(changes, 3), held, 0.0, 8.0, int(rng.random() < chance)])
    record = WhenMoreThoughtChanges.from_bytes(json.dumps({"cases": old}).encode())
    assert record.weights is not None and "flip_share" not in record.as_habits()
    # Too few new cases with the share: the curve is still fitted on all, without it.
    record.cases += _cases_where_the_share_decides(rng, ENOUGH_CASES // 2)
    assert record.fit() and "flip_share" not in record.as_habits()
    # Enough: the curve is fitted on the cases that counted it, and kept with it.
    record.cases += _cases_where_the_share_decides(rng, ENOUGH_CASES * 4)
    assert record.fit() and record.as_habits()["flip_share"] < 0
    again = WhenMoreThoughtChanges.from_bytes(record.as_bytes())
    assert again.as_habits() == pytest.approx(record.as_habits(), rel=1e-2)


def _a_decision(rng: random.Random, stops, deepest: int = 60) -> list[tuple]:
    """A decision thought about pass by pass, each pass taking a third longer than the one before, and changing the
    answer less often the deeper it goes; it ends where ``stops`` says, given its passes so far, or at ``deepest``."""
    passes, at = [], 0.004 * rng.uniform(0.5, 2.0)
    for depth in range(1, deepest + 1):
        at *= 1.33 * rng.uniform(0.9, 1.1)
        passes.append((depth, 0, depth > 1 and rng.random() < 0.4 * math.exp(-depth / 9), at * 1000.0, 0.5))
        if depth > 1 and stops(passes):
            break
    return passes


def _spent_by(habits: dict, meant: float, most: float):
    """The compiled search's rule for a time it means to take, read from its habits."""
    from core.cognition.when_more_thought_changes_the_answer import signs_of

    curve = WhenMoreThoughtChanges(weights=tuple(habits[f"flip_{k}"] for k in ("level", "changes", "held", "fell",
                                                                              "depth")))
    return lambda passes: passes[-1][3] / 1000.0 >= min(
        meant * curve.chance(*signs_of(passes, 1.0)) / habits["flip_mean"], most)


def _practised(rng: random.Random, decisions: int, deepest: int) -> WhenMoreThoughtChanges:
    """A record holding ``decisions`` of practice, each looking ``deepest`` passes deep and given no time."""
    record = WhenMoreThoughtChanges()
    for _ in range(decisions):
        record.passed(_a_decision(rng, lambda _passes: False, deepest), 1.0)
    return record


def test_decisions_given_a_time_take_it_on_average_whatever_she_practised_before() -> None:
    """LIVE 18 December 2026: 67 seconds meant, 5 taken, after practice searches ten deep filled her record."""
    meant, most = 30.0, 90.0
    taken = {}
    for practice in (8, 30):
        rng = random.Random(11)
        record = _practised(rng, 900, practice)
        # What she has been given a time for so far ended at all sorts of times, as the old level left them.
        for _ in range(ENOUGH_TIMED * 3):
            ended = rng.uniform(0.5, 40)
            record.passed(_a_decision(rng, lambda p, at=ended: p[-1][3] / 1000.0 >= at), 1.0, meant)
        assert record.fit()
        stops = _spent_by(record.as_habits(meant, most), meant, most)
        spent = [min(most, _a_decision(rng, stops)[-1][3] / 1000.0) for _ in range(400)]
        taken[practice] = sum(spent) / len(spent)
        # Steady decisions still give their time to unsteady ones.
        assert max(spent) > 2 * min(spent)
        by_every_pass = _spent_by(record.as_habits(), meant, most)
        before = [_a_decision(rng, by_every_pass)[-1][3] / 1000.0 for _ in range(400)]
        if practice == 8:
            assert sum(before) / len(before) < meant / 3, "the failure this is for no longer shows"
    assert all(abs(spent - meant) < 0.25 * meant for spent in taken.values()), taken


def test_the_level_follows_the_time_meant_and_not_the_times_it_was_learned_at() -> None:
    rng = random.Random(3)
    record = _practised(rng, 300, 12)
    for given in (4.0, 40.0):
        for _ in range(ENOUGH_TIMED * 2):
            record.passed(_a_decision(rng, lambda p, at=given: p[-1][3] / 1000.0 >= at), 1.0, given)
    assert record.fit()
    for meant in (4.0, 20.0, 60.0):
        stops = _spent_by(record.as_habits(meant, 3 * meant), meant, 3 * meant)
        spent = [min(3 * meant, _a_decision(rng, stops)[-1][3] / 1000.0) for _ in range(300)]
        assert 0.7 * meant < sum(spent) / len(spent) < 1.35 * meant


def test_a_search_given_a_time_has_no_curve_until_enough_have_been_given_one() -> None:
    rng = random.Random(4)
    record = _practised(rng, 300, 12)
    assert record.fit() and record.as_habits()
    for _ in range(ENOUGH_TIMED - 1):
        record.passed(_a_decision(rng, lambda p: len(p) >= 20), 1.0, 10.0)
    # The rule set by hand spends the time she means to take, where the curve cannot yet say what does.
    assert record.as_habits(10.0, 30.0) == {}
    record.passed(_a_decision(rng, lambda p: len(p) >= 20), 1.0, 10.0)
    assert record.as_habits(10.0, 30.0)


def test_decisions_given_a_time_are_kept_and_read_back_with_the_rest() -> None:
    rng = random.Random(6)
    record = _practised(rng, 300, 14)
    for _ in range(ENOUGH_TIMED):
        record.passed(_a_decision(rng, lambda p: len(p) >= 18), 1.0, 12.0)
    assert record.fit()
    again = WhenMoreThoughtChanges.from_bytes(record.as_bytes())
    assert len(again.timed) == ENOUGH_TIMED
    assert again.as_habits(12.0, 36.0) == pytest.approx(record.as_habits(12.0, 36.0), rel=0.05)


def test_passes_that_say_nothing_of_when_they_ended_are_not_kept_as_timed() -> None:
    record = WhenMoreThoughtChanges()
    record.passed([(1, 0, False), (2, 0, True), (3, 0, False)], 1.0, 5.0)
    record.passed([(1, 0, False, 30), (2, 0, True, 20), (3, 0, False, 40)], 1.0, 5.0)
    assert not record.timed
    record.passed([(1, 0, False, 10), (2, 0, True, 20), (3, 0, False, 40)], 1.0, 5.0)
    given, passes = record.timed[0]
    assert given == 5.0 and [one[-1] for one in passes] == [0.02, 0.04]


#: A quiet position, and another: a search keeps its table for the next of the same game, so a test that must start
#: from nothing looks at a position no other test here looks at.
QUIET = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -"
ANOTHER_QUIET = "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq -"


def _searched_for(habits: dict, at: str = QUIET) -> int:
    from dataclasses import replace

    from core.agency.searching_by_kind import first_weights, search
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    weights = replace(first_weights(CHESS), habits=habits)
    return search(CHESS, from_fen(at), seconds=2.0, soft=0.5, weights=weights).ms


def test_the_compiled_search_spends_its_soft_time_by_the_chance_another_depth_changes_its_answer() -> None:
    pytest.importorskip("aura_board_search")
    steady = {"flip_mean": 0.2, "flip_level": -12.0, "flip_changes": 0.0, "flip_held": 0.0, "flip_fell": 0.0,
              "flip_depth": 0.0}
    unsteady = {**steady, "flip_level": 12.0}
    assert _searched_for(steady) < 250
    assert _searched_for(unsteady) > 1500


def test_the_compiled_search_stops_sooner_where_its_answer_took_nearly_all_of_its_work() -> None:
    engine = pytest.importorskip("aura_board_search")
    if "flip_share" not in json.loads(engine.habits_as_set()):
        pytest.skip("a build of the compiled search from before it counted its work by answer")
    flat = {"flip_mean": 0.2, "flip_level": 0.0, "flip_changes": 0.0, "flip_held": 0.0, "flip_fell": 0.0,
            "flip_depth": 0.0}
    assert _searched_for({**flat, "flip_share": -60.0}, at=ANOTHER_QUIET) < 250
    assert _searched_for({**flat, "flip_share": 60.0}, at=ANOTHER_QUIET) > 1500


def test_every_board_search_adds_its_passes_to_her_record() -> None:
    pytest.importorskip("aura_board_search")
    from core.agency.searching_by_kind import search
    from core.cognition.when_more_thought_changes_the_answer import kept
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS

    before = len(kept().cases)
    timed = len(kept().timed)
    search(CHESS, CHESS.the_start(), seconds=5.0, nodes=200_000)
    assert len(kept().cases) > before
    # One given no time of its own says nothing of how long one takes; one given a time is kept with it.
    assert len(kept().timed) == timed
    search(CHESS, CHESS.the_start(), seconds=1.5, soft=0.5)
    assert len(kept().timed) == timed + 1 and kept().timed[-1][0] == 0.5


def test_a_look_ahead_in_a_world_whose_answer_has_held_gives_its_time_back(monkeypatch) -> None:
    """The same curve, kept for her looks ahead in a world she acts in: where another level is unlikely to change what
    she would do, she stops looking and acts; where nothing has been learned yet, she looks as deep as the clock
    lets her finish."""
    from core.agency.looking_ahead import look_ahead
    from core.cognition import when_more_thought_changes_the_answer as thought
    from core.perception.how_it_moves import HowItMoves, shifted_and_combined
    from tests.test_looking_as_far_ahead_as_there_is_time_for import (  # noqa: F401
        CORNER,
        MOVES,
        knows,
    )

    model = HowItMoves()
    state = CORNER
    for move in ("left", "up", "right", "down", "left", "up"):
        after = shifted_and_combined(state, move)
        model.watched(state, move, after)
        state = after
    looked: list[list] = []
    monkeypatch.setattr(thought, "noted", lambda passes, margin, what=thought.BOARD_SEARCHES: looked.append(passes))
    steady = WhenMoreThoughtChanges(weights=(-12.0, 0.0, 0.0, 0.0, 0.0), mean=0.2)
    monkeypatch.setitem(thought._KEPT, thought.LOOKS_AHEAD, steady)
    look_ahead(model, CORNER, MOVES, toward="256", budget_s=2.0)
    monkeypatch.setitem(thought._KEPT, thought.LOOKS_AHEAD, WhenMoreThoughtChanges())
    look_ahead(model, CORNER, MOVES, toward="256", budget_s=2.0)
    held, unlearned = looked
    assert len(held) == 2
    assert len(unlearned) > 2
