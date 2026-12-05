"""A board shown among words where a board has taken no move each time she sat down at it, and never taken one, is not
sat down at again: the way on is looked for instead (core/skills/screen_pursuit_board_of_pieces.py).

LIVE 5 December 2026 she spent thirty seconds before every game at the board En Croissant's setup form shows, a picture
of where the game will begin, before she pressed "Start game". Within one pursuit she knew it took no move; the next
pursuit did not.
"""
from __future__ import annotations

import asyncio
import time

import pytest

import core.skills.screen_pursuit_board_of_pieces as board

pytestmark = pytest.mark.unit

APP = "a board app"
SETUP = ("New Game", "+", "Black", "Human", "Engine", "Stockfish", "Time Settings", "Unlimited", "Time", "Depth",
         "Number of threads", "Size of Hash", "Start game", "Player", "Opponent")
GAME = ("Player vs Engine", "Aura", "Stockfish", "Moves", "Resign", "Offer Draw", "Engine Log", "Analyze",
        "Starting Position", "1.", "Nf3", "Nf6")


def test_how_often_a_board_among_the_same_words_took_no_move_is_kept() -> None:
    for _ in range(2):
        board._noted_what_the_board_did(APP, SETUP, took=False)
    assert board._what_boards_did_among(APP, SETUP) == (2, 0)
    # A setting read otherwise is the same surface.
    assert board._what_boards_did_among(APP, (*SETUP[:-1], "Opponents")) == (2, 0)
    assert board._what_boards_did_among(APP, GAME) == (0, 0)
    assert board._what_boards_did_among("another app", SETUP) == (0, 0)


def test_a_board_that_took_moves_there_once_is_still_sat_at() -> None:
    board._noted_what_the_board_did(APP, GAME, took=False)
    board._noted_what_the_board_did(APP, GAME, took=False)
    board._noted_what_the_board_did(APP, GAME, took=True)
    assert board._what_boards_did_among(APP, GAME) == (2, 1)


def _a_look(words: tuple[str, ...]) -> dict:
    return {"window_number": 7, "layout": [{"text": word, "center_x": 0.5, "center_y": 0.1} for word in words]}


def test_where_a_board_never_took_a_move_she_looks_for_the_way_on_instead(monkeypatch) -> None:
    from core.capabilities import window_server

    looked_for_a_window: list[str] = []
    monkeypatch.setattr(window_server, "window_of", lambda app: looked_for_a_window.append(app))
    for _ in range(board.REFUSED_TO_BELIEVE):
        board._noted_what_the_board_did(APP, SETUP, took=False)
    keep: dict = {}
    came = asyncio.run(board.played_a_board_of_pieces(APP, time.monotonic() + 60, keep, seen=_a_look(SETUP)))
    assert came is None and looked_for_a_window == []
    assert keep["board_would_not_take"] and keep["board_refused_with_words"] == SETUP


def test_once_is_not_yet_the_surface(monkeypatch) -> None:
    from core.capabilities import window_server

    looked_for_a_window: list[str] = []
    monkeypatch.setattr(window_server, "window_of", lambda app: looked_for_a_window.append(app))
    board._noted_what_the_board_did(APP, SETUP, took=False)
    keep: dict = {}
    asyncio.run(board.played_a_board_of_pieces(APP, time.monotonic() + 60, keep, seen=_a_look(SETUP)))
    assert looked_for_a_window == [APP], "the board is looked at"
    assert "board_would_not_take" not in keep
