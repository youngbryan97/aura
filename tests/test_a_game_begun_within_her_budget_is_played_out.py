"""A game she began within a watched goal's budget is played to its own end; none is begun after it
(core/runtime/watched_goal.WatchedGoal.finishing_seconds).

LIVE 5 December 2026, 17:10 UTC: "Play a game against Stockfish" named no end, so the goal had the hour a request with
no end is given, and the game was left at move 101 with every move landing: "the game stopped before its end: out of
time (after 101 move(s))". The budget is when she stops beginning things. What ends a game she began is its own end,
their silence, the board going out of sight or somebody coming to the machine.
"""
from __future__ import annotations

import json
import time

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.runtime import watched_goal
from core.runtime.watched_goal import PURSUIT_CYCLES, read_watched_goal, time_until_met
from core.skills import screen_pursuit_board_of_pieces as boards
from tests.test_a_practice_game_her_time_ran_out_on_is_put_away import _a_board

OPEN = "keep playing 2048 and work out how it moves"


@pytest.fixture(autouse=True)
def _a_measured_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr(watched_goal, "_MEASURED_AT", tmp_path / "cycle.json")
    monkeypatch.setitem(watched_goal._A_CYCLE, "seconds", 0.0)
    watched_goal.a_cycle_took(14.0)


def test_a_goal_with_no_end_still_stops_beginning_at_its_budget() -> None:
    watched = read_watched_goal(OPEN)
    assert watched is not None
    assert watched.max_seconds == pytest.approx(PURSUIT_CYCLES * 14.0)
    target = watched.as_target()
    assert target["max_seconds"] == pytest.approx(PURSUIT_CYCLES * 14.0)
    assert target["finishing_seconds"] == pytest.approx(time_until_met())
    assert target["finishing_seconds"] > target["max_seconds"]


def test_every_hand_off_allows_what_was_begun_to_finish() -> None:
    from core.skills.computer_use import ComputerUseSkill
    from core.skills.desktop_task import DesktopTaskSkill

    finishing = time_until_met()
    assert DesktopTaskSkill.timeout_for({"objective": OPEN}) > finishing
    steps = DesktopTaskSkill()._derive_single_objective_steps(OPEN, None)
    step = next(step for step in steps if step.action == "pursue_on_screen")
    target = json.loads(step.target)
    assert target["finish_by"] - time.monotonic() == pytest.approx(finishing, abs=5.0)
    assert target["deadline_at"] < target["finish_by"]
    assert ComputerUseSkill._pursuit_budget_s({"target": json.dumps(target)}) == pytest.approx(finishing)


def test_a_target_that_says_nothing_of_finishing_keeps_its_budget() -> None:
    from core.skills.computer_use import ComputerUseSkill

    assert ComputerUseSkill._pursuit_budget_s({"target": json.dumps({"max_seconds": 900.0})}) == 900.0


@pytest.mark.asyncio
async def test_the_hand_off_gives_the_pursuit_its_finishing_time(monkeypatch) -> None:
    from core.skills.computer_use import ComputerUseSkill

    given: dict = {}

    async def pursue_on_screen(**kwargs):
        given.update(kwargs)
        return {"ok": True, "outcome": "done", "moves": []}

    monkeypatch.setattr("core.skills.screen_pursuit.pursue_on_screen", pursue_on_screen)
    finish_by = time.monotonic() + 7200.0
    await ComputerUseSkill()._pursue_on_screen(json.dumps({"goal": OPEN, "max_seconds": 60.0, "finish_by": finish_by}))
    assert given["finish_by"] == finish_by and given["max_seconds"] == 60.0


@pytest.mark.asyncio
async def test_a_game_begun_before_the_budget_runs_out_is_given_until_it_finishes(monkeypatch) -> None:
    window = _a_board(monkeypatch, [])
    real = playing.play_pieces_by_kind
    given: list[float] = []

    async def play(*args, seconds: float, **kwargs):
        given.append(seconds)
        return await real(*args, seconds=min(seconds, 0.5), **kwargs)

    monkeypatch.setattr(playing, "play_pieces_by_kind", play)
    now = time.monotonic()
    came = await boards.played_a_board_of_pieces(window.owner, now + 2.0, {}, finishes_at=now + 600.0)
    assert came is not None
    assert given and given[0] > 590.0, "the game's time runs to when what she began may finish, not to the budget"


@pytest.mark.asyncio
async def test_no_game_is_begun_once_the_budget_has_run_out(monkeypatch) -> None:
    window = _a_board(monkeypatch, [])
    now = time.monotonic()
    assert await boards.played_a_board_of_pieces(window.owner, now - 1.0, {}, finishes_at=now + 600.0) is None


class _Expecting:
    """A rehearsal that expects a game of ``moves`` moves of hers, and none left once she has made them."""

    def __init__(self, moves: int) -> None:
        self.moves = moves

    def moves_left(self, made: int) -> int:
        return max(1, self.moves - made)


def _a_game() -> playing._Game:
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.pieces_by_their_kind import FIRST, Position
    from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

    learned = HowThePiecesMove.from_the_start(8, 8, dict(NOBODYS_GAME.start))
    return playing._Game(learned=learned, believed=Position(cells=dict(NOBODYS_GAME.start), turn=FIRST))


@pytest.mark.asyncio
async def test_a_paced_game_shares_one_pursuits_time_not_the_end_it_may_run_to() -> None:
    """A game may run on to an end weeks away; its turns are not shared out of that."""
    game = _a_game()
    far = time.monotonic() + time_until_met()
    share, on_her_clock = await playing._time_for_a_move(None, _Expecting(60), 0, 4.0, game, ends_at=far,
                                                         paced_s=3600.0)
    assert on_her_clock and share == pytest.approx(60.0, rel=0.01)


@pytest.mark.asyncio
async def test_a_paced_game_keeps_its_pace_when_it_runs_longer_than_she_expected() -> None:
    """LIVE 5 December 2026 her share fell from 47 s to 0.3 s as the hour ran out, and she played her last forty
    moves on 0.3 s each. Paced, the share at her 59th move is the share at her first, less what handling a move costs
    her: their answers are their time."""
    game = _a_game()
    far = time.monotonic() + time_until_met()
    rehearsing = _Expecting(60)
    first, _ = await playing._time_for_a_move(None, rehearsing, 0, 4.0, game, ends_at=far, paced_s=3600.0)
    game.answers_s[:] = [1.0, 1.0]
    game.handling_s[:] = [9.0, 9.0]
    late, _ = await playing._time_for_a_move(None, rehearsing, 59, 4.0, game, ends_at=far, paced_s=3600.0)
    assert late == pytest.approx((3600.0 - 60 * 9.0) / 60, rel=0.01)
    assert late > 0.8 * first


@pytest.mark.asyncio
async def test_an_end_that_is_near_still_shortens_a_paced_turn() -> None:
    game = _a_game()
    near = time.monotonic() + 30.0
    share, _ = await playing._time_for_a_move(None, _Expecting(60), 0, 4.0, game, ends_at=near, paced_s=3600.0)
    assert share < 1.0


@pytest.mark.asyncio
async def test_every_game_begun_is_paced_by_a_game_s_own_time(monkeypatch) -> None:
    window = _a_board(monkeypatch, [])
    real = playing.play_pieces_by_kind
    given: list = []

    async def play(*args, seconds: float, **kwargs):
        given.append(kwargs.get("paced_s"))
        return await real(*args, seconds=min(seconds, 0.5), **kwargs)

    monkeypatch.setattr(playing, "play_pieces_by_kind", play)
    now = time.monotonic()
    await boards.played_a_board_of_pieces(window.owner, now + 2.0, {}, finishes_at=now + 600.0)
    assert given == [pytest.approx(watched_goal.time_for_a_game())]


def test_a_game_s_pace_is_not_a_pursuit_s_cycles(tmp_path, monkeypatch) -> None:
    """How long a desktop pursuit's cycles have been measured taking changes the time a pursuit is given, and not the
    time a game is paced over."""
    paced = watched_goal.time_for_a_game()
    for cycle in (0.5, 14.0, 875.0):
        monkeypatch.setattr(watched_goal, "_MEASURED_AT", tmp_path / f"cycle-{cycle}.json")
        monkeypatch.setitem(watched_goal._A_CYCLE, "seconds", 0.0)
        watched_goal.a_cycle_took(cycle)
        assert watched_goal.time_for_a_game() == paced
    assert paced >= watched_goal.time_for()
