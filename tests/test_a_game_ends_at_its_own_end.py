"""A game ends at its own end, or where it stops going on, and her turns keep her own pace to the end.

LIVE 17 December 2026, against Stockfish at full strength (15 s a move, tablebases, 16 threads): she held a level game
for 36 moves, then her share of each turn fell from 45 s to 0.3 s as the hour her task had left ran down, and the move
that lost was made on one second. Nothing measured how long a game's moves take, so a game's end was a flat hour away,
and each of Stockfish's answers was taken from her pace as well.
"""
from __future__ import annotations

import time

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.runtime import watched_goal
from core.runtime.watched_goal import (
    PURSUIT_CEILING_S,
    UNTIL_IT_IS_MET_CYCLES,
    a_cycle_took,
    a_move_of_a_game_took,
    seconds_a_cycle,
    seconds_a_move_of_a_game,
    time_until_met,
)
from tests.test_a_game_begun_within_her_budget_is_played_out import _a_game, _Expecting


@pytest.fixture(autouse=True)
def unmeasured(tmp_path, monkeypatch):
    """A machine that has measured neither a pursuit's cycle nor a game's move, in memory or on disk."""
    monkeypatch.setattr(watched_goal, "_MEASURED_AT", tmp_path / "cycle.json")
    monkeypatch.setitem(watched_goal._A_CYCLE, "seconds", 0.0)
    monkeypatch.setitem(watched_goal._A_MOVE, "seconds", 0.0)


def test_a_game_s_moves_set_how_long_it_may_take_to_come_to_its_end() -> None:
    assert time_until_met() == PURSUIT_CEILING_S
    a_move_of_a_game_took(45.6)
    assert time_until_met() == pytest.approx(UNTIL_IT_IS_MET_CYCLES * 45.6)
    # The next run reads it, and a pursuit's cycle measured beside it is kept beside it.
    watched_goal._A_MOVE["seconds"] = 0.0
    a_cycle_took(4.5)
    watched_goal._A_CYCLE["seconds"] = 0.0
    watched_goal._A_MOVE["seconds"] = 0.0
    assert seconds_a_cycle() == pytest.approx(4.5)
    assert seconds_a_move_of_a_game() == pytest.approx(45.6)
    assert time_until_met() == pytest.approx(UNTIL_IT_IS_MET_CYCLES * 45.6)


def test_a_whole_run_written_down_before_is_no_move_of_a_game(tmp_path) -> None:
    (tmp_path / "cycle.json").write_text('{"seconds": 874.941}')
    assert seconds_a_move_of_a_game() == 0.0
    assert seconds_a_cycle() == 0.0
    a_move_of_a_game_took(float("nan"))
    assert seconds_a_move_of_a_game() == 0.0


@pytest.mark.asyncio
async def test_their_answers_are_not_taken_from_her_pace() -> None:
    """Her pace is an hour of her own over the 57 moves she expects, less what handling a move costs her; the same
    whether they answer at once or take 33 s."""
    shares = []
    for answered_in in (None, 15.0, 33.0):
        game = _a_game()
        game.handling_s[:] = [2.0, 2.0]
        game.answers_s[:] = [] if answered_in is None else [answered_in] * 4
        share, on_her_clock = await playing._time_for_a_move(None, _Expecting(57), 10, 4.0, game, paced_s=3600.0)
        assert on_her_clock
        shares.append(share)
    assert shares == pytest.approx([(3600.0 - 57 * 2.0) / 57] * 3)


async def _shares_through_a_game(monkeypatch, ends_in: float, moves: int, pair_s: float) -> list[float]:
    """Her share at each of ``moves`` turns of a game whose task ends ``ends_in`` after it began, each move of hers
    and its answer taking ``pair_s``: as 17 December went, Stockfish 15 s a move, her pace about 45 s."""
    now = [1000.0]
    monkeypatch.setattr(playing, "monotonic_time", lambda: now[0])
    game = _a_game()
    game.handling_s[:] = [3.0]
    game.answers_s[:] = [15.0]
    ends_at = now[0] + ends_in
    shares = []
    for made in range(moves):
        share, _ = await playing._time_for_a_move(None, _Expecting(moves), made, 4.0, game, ends_at=ends_at,
                                                  paced_s=3600.0)
        shares.append(share)
        now[0] += pair_s
    return shares


@pytest.mark.asyncio
async def test_with_its_end_where_its_moves_put_it_her_share_does_not_slide(monkeypatch) -> None:
    # An end an hour away, as nothing measured put it: her share slides as it nears, as it did on 17 December.
    slid = await _shares_through_a_game(monkeypatch, time_until_met(), 57, 63.0 + 18.0)
    assert slid[40] < 0.5 * slid[0]
    # The moves of that game measured: its end is where 2000 of them put it, and her share holds to the last move.
    a_move_of_a_game_took(3556.0 / 78)
    held = await _shares_through_a_game(monkeypatch, time_until_met(), 57, 63.0 + 18.0)
    assert min(held) == pytest.approx(max(held))
    assert held[0] == pytest.approx((3600.0 - 57 * 3.0) / 57)


def test_a_side_silent_for_longer_than_any_answer_has_left_the_game() -> None:
    game = _a_game()
    now = time.monotonic()
    game.waiting_since = now - 10_000.0
    # A side that has never answered is the start not yet confirmed: that is judged elsewhere.
    assert not playing._they_stopped_answering(game, now)
    game.theirs = 30
    game.longest_answer_s = 33.0
    game.waiting_since = now - 329.0
    assert not playing._they_stopped_answering(game, now)
    game.waiting_since = now - 330.0
    assert playing._they_stopped_answering(game, now)
    # However quickly they have answered, a silence shorter than the least she waits is not taken for leaving.
    game.longest_answer_s = 0.5
    game.waiting_since = now - (playing.NO_ANSWER_AFTER_S - 1.0)
    assert not playing._they_stopped_answering(game, now)


@pytest.mark.asyncio
async def test_a_stretch_of_play_records_what_a_move_of_it_took(monkeypatch) -> None:
    from core.skills import screen_pursuit_board_of_pieces as boards
    from tests.test_a_practice_game_her_time_ran_out_on_is_put_away import _a_board

    window = _a_board(monkeypatch, [])
    real = playing.play_pieces_by_kind
    came: list[dict] = []
    recorded: list[float] = []

    async def play(*args, seconds: float, **kwargs):
        ended = await real(*args, seconds=min(seconds, 3.0), **kwargs)
        came.append(ended)
        return ended

    monkeypatch.setattr(playing, "play_pieces_by_kind", play)
    monkeypatch.setattr(watched_goal, "a_move_of_a_game_took", recorded.append)
    began = time.monotonic()
    await boards.played_a_board_of_pieces(window.owner, began + 2.0, {}, finishes_at=began + 600.0)
    took = time.monotonic() - began
    assert came and came[0].get("moves", 0) > 0
    assert len(recorded) == 1
    assert 0.0 < recorded[0] <= took / came[0]["moves"]


def test_a_stretch_with_no_move_of_hers_measures_nothing() -> None:
    watched_goal.a_stretch_of_play_took(120.0, 0)
    assert seconds_a_move_of_a_game() == 0.0
    watched_goal.a_stretch_of_play_took(120.0, 4)
    assert seconds_a_move_of_a_game() == pytest.approx(30.0)
