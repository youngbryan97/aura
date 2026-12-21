"""A judgement that moves far more than a turn moves it is read against the board before she acts on it
(core/agency/her_judgement_as_it_goes.py, core/agency/playing_pieces_by_kind.py).

LIVE 15 to 17 December 2026, in three of her eight costliest moves against Stockfish at full strength her judgement
jumped by 7 to 8.5 in one turn where the game had not moved: the board had been read wrongly, explained by moves that fit
the wrong reading, and agreed with her record from then on. Her own look at the board as it stood chose well each time.
The board here is the one of tests/test_a_piece_that_took_is_read_with_the_side_she_saw.py: their queen took her pawn
on the square beside her king, and its look was unread there.
"""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency.her_judgement_as_it_goes import HerJudgement
from core.agency.how_the_pieces_move import moves_seen
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move
from tests.test_a_piece_that_took_is_read_with_the_side_she_saw import (
    HER_PAWN,
    STEPS_OUT,
    TAKES_THE_PAWN,
    THEIR_QUEEN,
    _against_her_board,
    _as_she_read_it,
    _game,
)

STEADY = [0.0, 0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.0, -0.1, 0.3, 0.2, -0.2]


def _judged(values: list[float]) -> HerJudgement:
    judgement = HerJudgement("a task")
    for value in values:
        judgement.read(value, 0.0)
    return judgement


def test_a_judgement_that_rises_far_has_moved_far_and_is_no_surprise() -> None:
    judgement = _judged(STEADY)
    reading = judgement.read(8.5, 0.0)
    assert reading.moved_far and not reading.surprise


def test_a_judgement_that_falls_far_has_moved_far_and_surprised_her() -> None:
    judgement = _judged(STEADY)
    reading = judgement.read(-7.0, 0.0)
    assert reading.moved_far and reading.surprise


def test_a_judgement_that_moves_as_this_task_moves_it_has_not_moved_far() -> None:
    judgement = _judged(STEADY)
    assert not judgement.read(0.4, 0.0).moved_far
    # Too few steps say nothing of how far a step moves it.
    assert not _judged([0.0, 0.1]).read(9.0, 0.0).moved_far


def test_a_judgement_taken_back_leaves_the_task_as_it_stood() -> None:
    judgement = _judged(STEADY)
    kept = (list(judgement.unsteadiness), list(judgement.falls), judgement.last)
    judgement.read(8.5, 3.0)
    judgement.taken_back()
    assert (judgement.unsteadiness, judgement.falls, judgement.last) == kept
    first = HerJudgement("a task")
    first.read(1.0, 0.5)
    first.taken_back()
    assert (first.unsteadiness, first.falls, first.last) == ([], [], None)


def _misread_followed() -> playing._Game:
    """Her king stepped out, their queen took her pawn, and the board was explained by a move of hers outside her
    rules: the queen gone, the square beside her king still hers. It is what her record held before the fix of 17
    December, and what any other misreading that fits a move would leave."""
    game = _game()
    read = _as_she_read_it()
    shown = _against_her_board(game, read)
    wrong = moves_seen(game.believed, shown, FIRST, game.learned.family())
    assert wrong is not None and wrong[0] != STEPS_OUT
    game.followed_last, game.followed_sent = list(wrong), None
    game.followed_from = (len(game.earlier), len(game.played), game.believed)
    for move in wrong:
        game.follow(move)
    assert THEIR_QUEEN not in game.believed.cells and game.believed.cells[HER_PAWN][0] == FIRST
    return game


def test_the_change_read_with_the_sides_the_board_shows_is_her_move_and_the_queen_taking() -> None:
    game = _misread_followed()
    read = _as_she_read_it()
    # Read against her record, the board agrees with it: only the sides it shows do not.
    assert playing._agrees(_against_her_board(game, read), game.believed.cells)
    again = playing._the_last_change_read_with_its_sides(game, read)
    assert again == [STEPS_OUT, TAKES_THE_PAWN]
    playing._followed_again(game, again)
    assert game.believed.cells[HER_PAWN] == (SECOND, "Q") and THEIR_QUEEN not in game.believed.cells
    assert game.believed.turn == FIRST and len(game.earlier) == 2 and len(game.played) == 2
    assert game.theirs == 1 and game.followed_last == again


def test_a_change_the_board_bears_out_is_not_read_again() -> None:
    game = _game()
    game.followed_last, game.followed_sent = [STEPS_OUT, TAKES_THE_PAWN], STEPS_OUT
    game.followed_from = (len(game.earlier), len(game.played), game.believed)
    for move in game.followed_last:
        game.follow(move)
    assert playing._the_last_change_read_with_its_sides(game, _as_she_read_it()) is None


def test_no_reading_again_makes_her_move_another_than_the_one_the_board_showed_made() -> None:
    game = _misread_followed()
    game.followed_sent = Move((0, 6), (0, 7))
    assert playing._the_last_change_read_with_its_sides(game, _as_she_read_it()) is None


def test_a_record_changed_since_those_moves_is_not_read_again() -> None:
    game = _misread_followed()
    game.earlier.append(game.believed)
    assert playing._the_last_change_read_with_its_sides(game, _as_she_read_it()) is None


def test_taking_back_a_rejected_read_is_idempotent_and_does_not_mutate_a_saved_sample() -> None:
    judgement = _judged(STEADY)
    archive = judgement.as_memory()
    restored = HerJudgement.from_memory("a task", "original", archive)
    restored.taken_back()
    assert restored.as_memory() == archive
    judgement.read(9.0, 3.0)
    assert archive == restored.as_memory()
    judgement.taken_back()
    judgement.taken_back()
    assert judgement.as_memory() == archive


@pytest.mark.asyncio
async def test_rejected_measurement_cannot_reward_a_previous_choice_or_open_a_pause(monkeypatch) -> None:
    from core.agency import in_the_middle_of_something as decisions
    from core.agency.in_the_middle_of_something import Paused

    rewarded, pause = AsyncMock(), AsyncMock(return_value=None)
    monkeypatch.setattr(decisions, "came_of_it", rewarded)
    monkeypatch.setattr(decisions, "at_a_pause", pause)
    judgement = _judged(STEADY)
    before = judgement.as_memory()
    previous = Paused("a task", "inspection", "used an instrument")
    judgement.went_on_with(previous, judgement.last, 0.0)

    read, opened = await judgement.at_a_judgement(
        8.5, 0.5, has_s=5.0, of_s=10.0, situation="after an inspection",
        confirm=lambda observed: not observed.moved_far,
    )
    assert read.moved_far and opened is None
    rewarded.assert_not_awaited()
    pause.assert_not_awaited()
    assert judgement.as_memory() == before
    assert judgement.waiting[0] is previous

    await judgement.at_a_judgement(0.0, 0.5, has_s=5.0, of_s=10.0, situation="after rereading")
    rewarded.assert_awaited_once()
    pause.assert_awaited_once()


@pytest.mark.asyncio
async def test_board_turn_requires_the_rereading_before_deliberating(monkeypatch) -> None:
    from core.agency import in_the_middle_of_something as decisions
    from core.agency.searching_by_kind import Found

    game = _misread_followed()
    game.judgement = _judged(STEADY)
    trusted = game.judgement.as_memory()
    pause = AsyncMock()
    monkeypatch.setattr(decisions, "at_a_pause", pause)
    move = Found(STEPS_OUT, 8.5, 12, 100, [], unsteady=0)
    assert await playing._at_her_turn(
        game, move, 5.0, 30.0, None, lambda _: None,
        confirm_position=lambda: playing._the_last_change_read_with_its_sides(game, _as_she_read_it()) is None,
    ) is move
    assert game.judgement.as_memory() == trusted
    pause.assert_not_awaited()
