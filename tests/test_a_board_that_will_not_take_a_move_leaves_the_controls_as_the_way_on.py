"""A board of pieces that would not take a move has not answered her, so the controls around it are the way on.

LIVE 23 November 2026: En Croissant showed a game already over, at its start position. She sat down at its board
sixteen times in four and a half minutes, found it would not take a move each time, and never pressed "New Game": the
way on is pressed where nothing she did answered, and a key of hers had done something there earlier.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.skills.screen_pursuit import a_board_waited_on, nothing_has_answered


def test_a_board_that_would_not_take_a_move_a_moment_ago_has_not_answered() -> None:
    did = SimpleNamespace(did_something={"press up": True})
    assert nothing_has_answered({"board_left_until": time.monotonic() + 5}, did)


def test_otherwise_what_she_did_decides() -> None:
    assert not nothing_has_answered({}, SimpleNamespace(did_something={"press up": True}))
    assert nothing_has_answered({}, SimpleNamespace(did_something={}))
    assert not nothing_has_answered({"board_left_until": time.monotonic() - 1},
                                    SimpleNamespace(did_something={"press up": True}))


def test_it_has_not_answered_until_it_takes_a_move() -> None:
    # LIVE 23 November 2026: the eight seconds a board is left for ran out, her keys counted as answers again, and the
    # way on was not tried a second time; "New Game" stood next after a label she had pressed.
    did = SimpleNamespace(did_something={"press up": True})
    assert nothing_has_answered({"board_would_not_take": True, "board_left_until": time.monotonic() - 1}, did)


def test_a_board_that_would_not_take_a_move_is_waited_on_not_tried_with_keys_after_its_wait_runs_out() -> None:
    # LIVE 26 November 2026: her model took eleven seconds over which control to press, the eight-second wait ran out,
    # and she pressed the up arrow at a finished game.
    assert a_board_waited_on({"board_would_not_take": True, "board_left_until": time.monotonic() - 1})
    assert a_board_waited_on({"board_left_until": time.monotonic() + 5})
    assert not a_board_waited_on({"board_left_until": time.monotonic() - 1})


def test_a_board_that_would_not_take_a_move_is_not_sat_at_again_on_the_same_screen(monkeypatch) -> None:
    """The same words on the screen, with nothing pressed between, are the same screen: a board that would not take a
    move on it will not now. LIVE 26 November 2026 she sat down at a finished game's board four times in two minutes,
    twenty seconds a time, before pressing "New Game"."""
    import asyncio

    import core.skills.screen_pursuit_board_of_pieces as board_of_pieces
    import core.skills.screen_pursuit_on_a_page as on_a_page

    monkeypatch.setattr(on_a_page, "on_her_page", lambda: None)
    looked_for: list[str] = []

    def window_of(app, **_kwargs):
        looked_for.append(app)

    monkeypatch.setattr("core.capabilities.window_server.window_of", window_of)
    seen = {"window_number": 7, "layout": [{"text": "New Game"}, {"text": "Black wins"}]}
    keep = {"board_would_not_take": True, "board_refused_with_words": ("New Game", "Black wins")}
    assert asyncio.run(board_of_pieces.played_a_board_of_pieces("En Croissant", time.monotonic() + 60, keep, seen)) \
        is None
    assert looked_for == [], "the same screen is not sat at again"
    changed = {"window_number": 7, "layout": [{"text": "Start game"}, {"text": "Stockfish"}]}
    asyncio.run(board_of_pieces.played_a_board_of_pieces("En Croissant", time.monotonic() + 60, keep, changed))
    assert looked_for == ["En Croissant"], "a screen that changed is looked at again"


@pytest.mark.parametrize("since, sat_at", [
    ({"ways_on_answered": ["Play"], "filled_in_after": 1}, False),
    ({"ways_on_answered": ["Play", "Start game"], "filled_in_after": 1}, True),  # a way on has answered since
    ({"ways_on_answered": ["Play"], "filled_in_after": 1, "way_on_found_nothing": True}, True),  # nothing else is left
    ({"ways_on_answered": ["Play"]}, True),
])
def test_a_setting_filled_in_beside_a_board_does_not_make_it_another_board(monkeypatch, since, sat_at) -> None:
    """LIVE 13 December 2026 she set "Depth" on the form that sets up a game, which scrolled for it, and sat down at the
    form's own picture of a board for 17 s before looking for the way on."""
    import asyncio

    import core.skills.screen_pursuit_board_of_pieces as board_of_pieces
    import core.skills.screen_pursuit_on_a_page as on_a_page

    monkeypatch.setattr(on_a_page, "on_her_page", lambda: None)
    looked_for: list[str] = []
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda app, **_kwargs: looked_for.append(app))
    keep = {"board_would_not_take": True, "board_refused_with_words": ("White", "Human", "Start game"), **since}
    scrolled = {"window_number": 7, "layout": [{"text": "Depth"}, {"text": "24"}, {"text": "Start game"}]}
    asyncio.run(board_of_pieces.played_a_board_of_pieces("En Croissant", time.monotonic() + 60, keep, scrolled))
    assert bool(looked_for) is sat_at


def _window(*labels: str) -> dict:
    return {
        "ok": True,
        "window_number": 7,
        "layout": [
            {"text": label, "center_x": 0.5, "center_y": 0.1 * index}
            for index, label in enumerate(labels, start=1)
        ],
    }


@pytest.mark.parametrize("words", ("Your turn", "Previous game: Red wins", "Red wins if Blue passes"))
def test_a_restart_control_alone_does_not_establish_a_result(words):
    from core.skills.screen_pursuit_bearings import a_finished_board_is_showing

    assert not a_finished_board_is_showing(_window("New Game", words))


@pytest.mark.asyncio
async def test_the_finished_board_is_left_without_probing_for_a_move(monkeypatch):
    from core.skills import screen_pursuit_board_of_pieces as board_of_pieces
    from core.skills import screen_pursuit_on_a_page as on_a_page

    monkeypatch.setattr(on_a_page, "on_her_page", lambda: None)
    looked_for = AsyncMock()
    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", looked_for)
    keep = {}
    seen = _window("New Game", "Red wins")
    assert await board_of_pieces.played_a_board_of_pieces("Logic Board", time.monotonic() + 5, keep, seen) is None
    looked_for.assert_not_awaited()
    assert keep["board_would_not_take"]


@pytest.mark.asyncio
async def test_a_fresh_game_takes_the_restart_control_before_trying_settings(monkeypatch):
    from core.skills import screen_pursuit_a_way_on as way_on
    from core.skills import screen_pursuit_on_a_page as on_a_page

    seen = _window("New Game", "Red wins", "Rating")
    monkeypatch.setattr(on_a_page, "on_her_page", lambda: None)
    monkeypatch.setattr(way_on, "_a_reading", AsyncMock(return_value=seen))
    pressed = AsyncMock(return_value=True)
    monkeypatch.setattr(way_on, "_pressed", pressed)
    settings = AsyncMock()
    monkeypatch.setattr("core.skills.screen_pursuit_a_setting.set_what_the_goal_sets", settings)
    keep = {}
    assert await way_on.took_a_way_on("Logic Board", "Play a fresh game at full strength.", keep,
                                    nothing_answered=True, seen=seen)
    assert pressed.await_args.args[0]["text"] == "New Game"
    settings.assert_not_awaited()
