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


#: The setup form as a smaller window shows it: too little of it in the same words to be known as the same surface.
SMALLER = ("New Game", "+", "White", "Player", "Time", "Start game", "Starting Position", "Colour", "Rated", "Clock",
           "Variant")


def _start_game_leads_on(monkeypatch) -> None:
    from core.skills import screen_pursuit_what_a_control_led_to as led

    monkeypatch.setattr(led, "transitions_known_here",
                        lambda app, present: {"Start game": ("Resign",)} if "Start game" in present else {})


def test_a_form_met_at_another_size_is_known_by_its_words_and_what_leads_on_comes_first(monkeypatch) -> None:
    from core.capabilities import window_server

    looked_for_a_window: list[str] = []
    monkeypatch.setattr(window_server, "window_of", lambda app: looked_for_a_window.append(app))
    _start_game_leads_on(monkeypatch)
    board._noted_what_the_board_did(APP, SETUP, took=False)
    board._noted_what_the_board_did(APP, GAME, took=True)
    assert board._what_boards_did_among(APP, SMALLER) == (0, 0)
    keep: dict = {}
    assert asyncio.run(board.played_a_board_of_pieces(APP, time.monotonic() + 60, keep, seen=_a_look(SMALLER))) is None
    assert looked_for_a_window == [] and keep["board_would_not_take"]
    # Pressed already, whatever came of it, and the board is met.
    keep = {"ways_on_taken": ["Start game"]}
    asyncio.run(board.played_a_board_of_pieces(APP, time.monotonic() + 60, keep, seen=_a_look(SMALLER)))
    assert looked_for_a_window == [APP]


def test_a_game_in_play_is_not_taken_for_a_form(monkeypatch) -> None:
    from core.skills import screen_pursuit_what_a_control_led_to as led

    # A control that leads somewhere from a game's own screen is no reason to leave the game.
    monkeypatch.setattr(led, "transitions_known_here", lambda app, present: {"Analyze": ("Report",)})
    board._noted_what_the_board_did(APP, SETUP, took=False)
    board._noted_what_the_board_did(APP, GAME, took=True)
    assert board._no_game_is_on_yet(APP, (*GAME[:6], "7.", "Bb5", "O-O", "Kh8"), []) == ""
    assert board._no_game_is_on_yet(APP, SMALLER, []) == "Analyze"


def test_the_look_taken_after_a_press_is_the_one_its_board_is_played_from(monkeypatch) -> None:
    came: list[tuple] = []

    async def played(target_app, ends_at, keep, seen=None, *, finishes_at=0.0, **_):
        came.append((target_app, seen, finishes_at, dict(keep)))
        return {"ended": "drawn", "moves": 3}

    monkeypatch.setattr(board, "played_a_board_of_pieces", played)
    keep = {"board_left_until": time.monotonic() + 8.0, "board_looked_for_at": time.monotonic(),
            "board_refused_with_words": SETUP, "ways_on_taken": ["Start game"]}
    fresh = _a_look(GAME)
    got = asyncio.run(board.the_board_a_press_brought(APP, 50.0, dict(keep), fresh, finishes_at=60.0))
    assert got == {"ended": "drawn", "moves": 3}
    assert came == [(APP, fresh, 60.0, {"ways_on_taken": ["Start game"]})]
    # What is laid over the board is dealt with first.
    assert asyncio.run(board.the_board_a_press_brought(APP, 50.0, dict(keep), {**fresh, "laid_over": True})) is None
    assert len(came) == 1


def test_a_task_plays_the_board_its_press_brought_before_it_looks_again() -> None:
    from screen_pursuit_support import pursuit_source

    source = pursuit_source()
    press, looked, played = (source.index(one) for one in (
        "if await took_a_way_on(target_app or", "fresh = await looked_at_as_it_happens(", "await the_board_a_press_brought("))
    assert press < looked < played < source.index('"surface": "a way on taken"')
