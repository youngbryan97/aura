"""A game of her practice that her time ran out on is put away as a finished one is
(core/skills/screen_pursuit_board_of_pieces.py).

LIVE 29 November 2026 a practice game left half played at 13:31 was still open at 17:34, its board showing where it
began, and the next practice game spent its 14 minutes finding no move on it and no way on to another.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.skills import screen_pursuit as pursuit
from core.skills import screen_pursuit_board_of_pieces as boards
from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME
from tests.test_she_learns_a_game_of_pieces import _learned_by_playing


def _a_board(monkeypatch, closed: list[str]):
    app = BoardApplication(NOBODYS_GAME, seed=5)
    rules = _learned_by_playing(NOBODYS_GAME, plies=180, seed=1)
    window = SimpleNamespace(owner="Fixture Board", pid=40, number=50, bounds=(0, 0, app.wide, app.tall))
    monkeypatch.setattr(boards, "_SUSPENDED_GAMES", {})
    monkeypatch.setattr(boards, "_ACTIVE_GAMES", set())
    monkeypatch.setattr(boards, "_what_she_kept", lambda _app: {"rules": rules})
    monkeypatch.setattr(boards, "_keep_what_she_learned", lambda *args: None)
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.25)
    monkeypatch.setattr(playing, "_the_most_a_look_may_take", lambda *_args: 0.25)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda *args: None)
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda _app: window)
    monkeypatch.setattr("core.capabilities.window_server.seconds_since_someone_touched_it", lambda: 10_000.0)

    async def pixels(_window):
        return await app.look()

    async def click(x, y, **_kwargs):
        return await app.click(x, y)

    async def ready(*_args):
        return None

    async def close_app(name):
        closed.append(name)
        return SimpleNamespace(success=True)

    async def words(_app):
        return "Fixture board"

    async def no_result(*_args, **_kwargs):
        return "", ""

    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", pixels)
    monkeypatch.setattr("core.skills.screen_pursuit_surface.click_normalized", click)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(_ensure_input_target=ready, close_app=close_app))
    monkeypatch.setattr(boards, "_her_clock", ready)
    monkeypatch.setattr(boards, "the_words_in", words)
    monkeypatch.setattr(boards, "what_the_window_says_of_the_end", no_result)
    monkeypatch.setattr(pursuit, "_tell", lambda *a, **k: None)
    return window


@pytest.mark.asyncio
@pytest.mark.parametrize("practice", [True, False])
async def test_her_time_running_out_puts_away_a_practice_game_and_keeps_one_asked_for(monkeypatch, practice) -> None:
    closed: list[str] = []
    window = _a_board(monkeypatch, closed)
    marked = FOR_HER_PRACTICE.set(practice)
    try:
        came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {})
    finally:
        FOR_HER_PRACTICE.reset(marked)
    assert came is not None and came["ended"] == "out of time"
    if practice:
        assert closed == [window.owner] and came["closed"] is True
        assert not boards._SUSPENDED_GAMES and "resume_target" not in came
    else:
        # A game somebody asked for is kept to be gone on with, as before.
        assert closed == [] and came.get("resume_target") == window.owner


@pytest.mark.asyncio
@pytest.mark.parametrize("practice", [True, False])
async def test_a_practice_pursuit_begins_from_its_application_as_it_opens(monkeypatch, practice) -> None:
    """LIVE 29 November 2026 a game left half played when someone came to the machine was still open at the next
    practice game. A pursuit somebody asked for meets the application as it stands, as before."""
    closed: list[str] = []

    async def close_app(name):
        closed.append(name)
        return SimpleNamespace(success=True)

    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(close_app=close_app))
    marked = FOR_HER_PRACTICE.set(practice)
    try:
        from core.skills.screen_pursuit_a_setting import her_practice_begins_from_the_opening

        began = await her_practice_begins_from_the_opening("A Board App")
    finally:
        FOR_HER_PRACTICE.reset(marked)
    assert began is practice and closed == (["A Board App"] if practice else [])
    import inspect

    assert "her_practice_begins_from_the_opening(target_app)" in inspect.getsource(pursuit.pursue_on_screen)
