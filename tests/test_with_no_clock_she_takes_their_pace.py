"""With no clock to share, she takes as long as the other side does, and never less than she would alone
(core/agency/playing_pieces_by_kind.py)."""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit


def _game(answers):
    learned = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, CHESS.start)
    game = playing._Game(learned=learned, believed=CHESS.the_start())
    game.answers_s = list(answers)
    return game


def test_before_they_answer_she_takes_what_she_was_given() -> None:
    assert playing._their_pace(_game([]), 4.0) == 4.0


def test_once_they_have_answered_she_takes_the_middle_of_their_times() -> None:
    assert playing._their_pace(_game([5.0, 9.0, 4.0]), 4.0) == 5.0
    assert playing._their_pace(_game([5.0, 7.0]), 4.0) == 6.0


def test_a_game_with_no_clock_shown_gives_her_their_pace() -> None:
    async def no_clock_shown():
        return None

    rehearsing = playing._Rehearsing(None)
    share, on_clock = asyncio.run(playing._time_for_a_move(no_clock_shown, rehearsing, 3, 4.0, _game([6.0, 6.5, 5.5])))
    assert (share, on_clock) == (6.0, False)
    share, on_clock = asyncio.run(playing._time_for_a_move(None, rehearsing, 3, 4.0, _game([6.0])))
    assert (share, on_clock) == (6.0, False)


def test_a_game_paced_only_by_her_own_share_is_looked_at_unhurried() -> None:
    """Her pace, or the end of the task she plays in, makes her share of a turn count as on her clock, but no clock the
    game shows runs: her looks are unhurried, and give back what they do not need. A clock the game shows makes them
    hurried."""
    async def no_clock_shown():
        return None

    async def a_minute_shown():
        return 60.0

    class _Expecting:
        """A rehearsal whose games have run 120 moves."""

        def moves_left(self, made: int) -> int:
            return 60 - made

    rehearsing = _Expecting()
    paced = _game([6.0])
    share, on_clock = asyncio.run(playing._time_for_a_move(no_clock_shown, rehearsing, 3, 4.0, paced, paced_s=3600.0))
    assert on_clock and playing._looks_unhurried(paced, on_clock)
    shown = _game([6.0])
    _share, on_clock = asyncio.run(playing._time_for_a_move(a_minute_shown, rehearsing, 3, 4.0, shown, paced_s=3600.0))
    assert on_clock and not playing._looks_unhurried(shown, on_clock)
    ending = _game([6.0])
    _share, on_clock = asyncio.run(playing._time_for_a_move(
        no_clock_shown, rehearsing, 3, 4.0, ending, ends_at=playing.monotonic_time() + 600.0, paced_s=3600.0))
    assert on_clock and playing._looks_unhurried(ending, on_clock)
    alone = _game([6.0])
    _share, on_clock = asyncio.run(playing._time_for_a_move(None, rehearsing, 3, 4.0, alone))
    assert not on_clock and playing._looks_unhurried(alone, on_clock)


def test_a_side_that_answers_fast_does_not_hurry_her() -> None:
    """Without a clock a slow turn costs her nothing: their quick answers leave her her own time to think."""
    assert playing._their_pace(_game([1.2, 1.6, 1.4]), 4.0) == 4.0
    share, on_clock = asyncio.run(playing._time_for_a_move(None, playing._Rehearsing(None), 3, 4.0, _game([1.5])))
    assert (share, on_clock) == (4.0, False)


def test_with_no_clock_a_look_whose_answer_will_not_settle_may_go_on_as_long_as_she_would_wait() -> None:
    assert playing._the_most_a_look_may_take(4.0, False, None) == max(3 * 4.0, playing.NO_ANSWER_AFTER_S)
    # On her clock, held to what the clock allows.
    assert playing._the_most_a_look_may_take(4.0, True, 100.0) == min(playing.SPENDS_AT_MOST * 4.0,
                                                                       playing.LEFT_AT_MOST * 100.0)


def test_a_slow_answer_does_not_unstart_a_confirmed_game() -> None:
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS

    game = playing._Game(learned=HowThePiecesMove.from_the_start(8, 8, dict(CHESS.start)),
                         believed=CHESS.the_start())
    now = game.waiting_since + playing.NO_ANSWER_AFTER_S + 1
    assert game.start_still_unconfirmed(now)
    game.theirs = 1
    assert not game.start_still_unconfirmed(now)


def _rehearsed(plies: int):
    from types import SimpleNamespace

    return playing._Rehearsing(SimpleNamespace(lengths=[plies]))


def test_a_task_that_must_end_is_her_clock_where_the_game_shows_none(monkeypatch) -> None:
    """LIVE 30 November 2026 a practice game given fourteen minutes thought as if it had none and was stopped unfinished
    at its 33rd move: the task's end is shared among the moves still to come, after their answers and her handling."""
    monkeypatch.setattr(playing, "monotonic_time", lambda: 1000.0)
    game = _game([10.0, 12.0, 11.0])
    game.handling_s = [4.0, 5.0, 6.0]
    # Games here run 80 plies: at her 10th move, 30 of hers are still to come, each costing 16 s besides thinking.
    share, on_clock = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 10, 4.0, game, ends_at=1000.0 + 600.0))
    assert on_clock and share == pytest.approx((600.0 - 30 * 16.0) / 30)
    # With little to spare, she moves at once.
    share, _ = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 10, 4.0, game, ends_at=1000.0 + 486.0))
    assert share == 0.2
    # With less left than their answers and her handling will take, the end cannot be met: she is not held to it, and
    # plays at her own pace.
    share, on_clock = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 10, 4.0, game, ends_at=1000.0 + 100.0))
    assert (share, on_clock) == (playing._their_pace(game, 4.0), False)


def test_where_the_game_shows_a_clock_the_tighter_of_it_and_the_task_is_kept(monkeypatch) -> None:
    monkeypatch.setattr(playing, "monotonic_time", lambda: 1000.0)

    async def three_minutes():
        return 180.0

    game = _game([1.0])
    game.handling_s = [1.0]
    share, on_clock = asyncio.run(playing._time_for_a_move(three_minutes, _rehearsed(80), 10, 4.0, game,
                                                           ends_at=1000.0 + 3600.0))
    assert on_clock and share == pytest.approx(180.0 / 30)
    share, _ = asyncio.run(playing._time_for_a_move(three_minutes, _rehearsed(80), 10, 4.0, game,
                                                    ends_at=1000.0 + 120.0))
    assert share == pytest.approx((120.0 - 30 * 2.0) / 30)


def test_she_tells_the_time_a_clock_writes_wherever_it_is_shown() -> None:
    from core.cognition.the_time_she_is_given import clocks_shown, seconds_written

    assert seconds_written("2:45") == 165 and seconds_written("1:02:03") == 3723 and seconds_written("0:09.4") == 9.4
    assert seconds_written("Move 12") is None and seconds_written("12") is None
    shown = clocks_shown([{"text": "2:45", "center_x": 0.9, "center_y": 0.8}, {"text": "Resign", "center_y": 0.5},
                          {"text": "3:00", "center_x": 0.9, "center_y": 0.1}])
    assert shown == [(0.9, 0.8, 165.0), (0.9, 0.1, 180.0)]


def test_a_game_kept_to_go_on_with_keeps_its_pace_with_no_end(monkeypatch) -> None:
    """A game kept to go on with after the end of her time gives that end no say in her turns: they keep the pace the
    game was begun at. LIVE 7 December 2026 a practice game held to the end of her 14 minutes had her share fall from
    13 s a move to 0.2 s."""
    monkeypatch.setattr(playing, "monotonic_time", lambda: 1000.0)
    game = _game([10.0, 12.0, 11.0])
    game.handling_s = [4.0, 5.0, 6.0]
    # 80 plies a game: 40 of hers expected, each costing her 5 s of handling besides thinking, in a pursuit paced at
    # 1200 s. Their answers, 11 s a move, are their time and are not taken from hers.
    share, on_clock = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 0, 4.0, game, paced_s=1200.0))
    assert on_clock and share == pytest.approx((1200.0 - 40 * 5.0) / 40)
    # Later in the game, with no end given, the share holds where an end close by would have squeezed it.
    later, _ = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 36, 4.0, game, paced_s=1200.0))
    assert later == pytest.approx(share)
    squeezed, _ = asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 36, 4.0, game, ends_at=1000.0 + 600.0,
                                                       paced_s=1200.0))
    assert squeezed < share
    # With neither an end nor a pace, the game keeps their pace, as before.
    assert asyncio.run(playing._time_for_a_move(None, _rehearsed(80), 10, 4.0, game)) == (
        playing._their_pace(game, 4.0), False)
