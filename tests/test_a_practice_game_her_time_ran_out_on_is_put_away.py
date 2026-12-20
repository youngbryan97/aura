"""A game of her practice that her time ran out on is put away as a finished one is, where the board shows a clock; with
none it is kept to go on with in her next practice game (core/skills/screen_pursuit_board_of_pieces.py).

LIVE 29 November 2026 a practice game left half played at 13:31 was still open at 17:34, its board showing where it
began, and the next practice game spent its 14 minutes finding no move on it and no way on to another.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.skills import retained_board_session as checkpoints
from core.skills import screen_pursuit as pursuit
from core.skills import screen_pursuit_board_of_pieces as boards
from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME
from tests.test_she_learns_a_game_of_pieces import _learned_by_playing


def _a_board(monkeypatch, closed: list[str], root=None):
    # The other side leaves the game going: one it had ended, in five runs of thirty, was no game to go on with.
    app = BoardApplication(NOBODYS_GAME, seed=5, leaves_it_going=True)
    if root is not None:
        # Kept games are written under a root of the test's own, by a window whose process began at a time of its own.
        monkeypatch.setattr(checkpoints, "state_root", lambda: root)
        monkeypatch.setattr("core.runtime.process_identity.capture_identity",
                            lambda _window: SimpleNamespace(create_time=1000.0))
    rules = _learned_by_playing(NOBODYS_GAME, plies=180, seed=1)
    window = SimpleNamespace(owner="Fixture Board", pid=40, number=50, bounds=(0, 0, app.wide, app.tall), app=app)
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
async def test_her_time_running_out_puts_away_a_practice_game_on_a_clock_and_keeps_one_asked_for(
        monkeypatch, tmp_path, practice) -> None:
    closed: list[str] = []
    window = _a_board(monkeypatch, closed, tmp_path)

    async def a_clock(*_args):
        return 600.0

    monkeypatch.setattr(boards, "_her_clock", a_clock)
    marked = FOR_HER_PRACTICE.set(practice)
    try:
        came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {})
    finally:
        FOR_HER_PRACTICE.reset(marked)
    assert came is not None and came["ended"] == "out of time"
    if practice:
        # On a clock, the game's own time runs on without her: it is put away.
        assert closed == [window.owner] and came["closed"] is True
        assert not boards._SUSPENDED_GAMES and "resume_target" not in came
    else:
        # A game somebody asked for is kept to be gone on with, as before.
        assert closed == [] and came.get("resume_target") == window.owner


@pytest.mark.asyncio
@pytest.mark.parametrize("practice", [True, False])
async def test_a_finished_game_on_the_users_board_leaves_the_application_open(monkeypatch, tmp_path, practice):
    from core.agency.board_execution_account import observed_board_account
    from core.interiority.service import InteriorityService
    from core.together import as_it_goes

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    interior = InteriorityService()
    monkeypatch.setattr("core.interiority.service.get_interiority", lambda: interior)
    monkeypatch.setattr(as_it_goes, "_lands", lambda _state: None)

    async def no_conversation(*_args):
        return None

    monkeypatch.setattr(as_it_goes.AsItGoes, "_with", no_conversation)
    closed: list[str] = []
    window = _a_board(monkeypatch, closed, tmp_path)

    async def finish(*_args, goes, **_kwargs):
        goes(theirs="last move", chance_before=0.7, chance_now=0.25)
        goes(ended="drawn", chance_before=0.25, chance_now=0.5)
        return {"ended": "drawn", "moves": 12, "theirs": 12, "acts": {"done": 12},
                "read_from_the_window": "Draw"}

    monkeypatch.setattr(playing, "play_pieces_by_kind", finish)
    marked = FOR_HER_PRACTICE.set(practice)
    try:
        came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {})
    finally:
        FOR_HER_PRACTICE.reset(marked)

    assert came is not None and came["ended"] == "drawn"
    assert checkpoints.kept_for(window.owner.casefold()) is None
    assert closed == ([window.owner] if practice else [])
    assert (came.get("closed") is True) is practice
    if practice:
        assert "ending_appraisal" not in came
    else:
        appraisal = came["ending_appraisal"]
        terminal_event = interior.last_frame().event
        assert appraisal["event_id"] == terminal_event.event_id and terminal_event.summary == "drawn"
        assert appraisal["goal_change"] == pytest.approx(0.25)
        assert "better than my last recorded estimate" in observed_board_account(came)["paragraphs"][1]
        assert len(observed_board_account({**came, "ending_appraisal": {**appraisal, "ended": "won"}})
                   ["paragraphs"]) == 1


@pytest.mark.asyncio
async def test_a_practice_game_with_no_clock_is_kept_at_the_end_of_her_time_to_go_on_with(monkeypatch,
                                                                                          tmp_path) -> None:
    """LIVE 7 December 2026 a practice game against Stockfish, level after 35 moves, was hurried to the end of her 14
    minutes: her share fell from 13 s a move to 0.2 s, and on half a second she lost the ending. A board with no clock
    loses nothing by waiting, so the game is kept, its setting with it, and gone on with in her next practice game."""
    closed: list[str] = []
    window = _a_board(monkeypatch, closed, tmp_path)
    keep = {"settings_set": {"the other player's strength": "4"}}
    stop = asyncio.Event()
    answering = asyncio.create_task(window.app.answers(stop))
    marked = FOR_HER_PRACTICE.set(True)
    try:
        # Longer than a turn's share (playing.THINKS_S, where she has rehearsed nothing), so a few turns fit in it.
        came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 8, keep)
    finally:
        FOR_HER_PRACTICE.reset(marked)
    assert came is not None and came["ended"] == "out of time" and came["on_a_clock"] is False
    assert came["moves"] >= 1
    assert closed == [] and "closed" not in came
    playing = boards._SUSPENDED_GAMES[window.owner.casefold()]
    # It moved on in this stretch, so going on with it is the game it was (core/executive/her_own_passes.py).
    assert playing.kept_for == {"target_app": window.owner, "app_key": window.owner.casefold(), "practice": True,
                                "settings_set": {"the other player's strength": "4"}, "moved_on": True}
    # Her next practice game finds it, while its window is open, and goes on with it at the setting it was begun at:
    # in hand, or as written where she was started again between the two.
    assert boards.a_practice_game_kept(window.owner)["settings_set"] == {"the other player's strength": "4"}
    boards._SUSPENDED_GAMES.clear()
    assert boards.a_practice_game_kept(window.owner)["settings_set"] == {"the other player's strength": "4"}
    again: dict = {}
    marked = FOR_HER_PRACTICE.set(True)
    try:
        resumed = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 8, again, resume=True)
    finally:
        FOR_HER_PRACTICE.reset(marked)
        stop.set()
        await answering
    assert resumed is not None and resumed.get("moves_before_resume") == came["moves"]
    assert resumed["moves"] > came["moves"] and resumed["settings_set"] == {"the other player's strength": "4"}


def test_the_strength_a_form_showed_goes_with_the_game_kept() -> None:
    shown = {"the other player's strength": "24"}
    playing = SimpleNamespace(kept_for={})
    boards._what_it_was_begun_for(playing, None, {"settings_shown": shown}, "A Board App", "a board app")
    assert playing.kept_for["settings_shown"] == shown
    again: dict = {}
    boards._what_it_was_begun_for(playing, playing, again, "A Board App", "a board app")
    assert again == {"settings_shown": shown}


@pytest.mark.asyncio
async def test_a_kept_practice_game_whose_window_has_gone_is_let_go(monkeypatch, tmp_path) -> None:
    closed: list[str] = []
    window = _a_board(monkeypatch, closed, tmp_path)
    marked = FOR_HER_PRACTICE.set(True)
    try:
        await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 8, {})
    finally:
        FOR_HER_PRACTICE.reset(marked)
    assert boards._SUSPENDED_GAMES
    # The application was quit and opened again: another window, another game.
    monkeypatch.setattr("core.capabilities.window_server.window_of",
                        lambda _app: SimpleNamespace(owner=window.owner, pid=41, number=51, bounds=window.bounds))
    assert boards.a_practice_game_kept(window.owner) is None
    assert not boards._SUSPENDED_GAMES and boards.a_practice_game_kept(window.owner) is None
    assert checkpoints.kept_for(window.owner.casefold()) is None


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
