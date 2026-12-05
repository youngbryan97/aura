from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.agency.pieces_by_their_kind import SECOND, moves
from core.resilience.cognitive_governor import CognitiveGovernor
from core.skills import screen_pursuit as pursuit
from core.skills import screen_pursuit_board_of_pieces as boards
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME
from tests.test_she_learns_a_game_of_pieces import _learned_by_playing


@pytest.mark.asyncio
async def test_a_stopped_turn_resumes_only_on_the_same_observed_board(monkeypatch) -> None:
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

    async def pixels(_window):
        return await app.look()

    async def click(x, y, **_kwargs):
        return await app.click(x, y)

    async def ready(*_args):
        return None

    async def words(_app):
        return "Fixture board"

    async def no_result(*_args, **_kwargs):
        return "", ""

    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", pixels)
    monkeypatch.setattr("core.skills.screen_pursuit_surface.click_normalized", click)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(_ensure_input_target=ready))
    monkeypatch.setattr(boards, "_her_clock", ready)
    monkeypatch.setattr(boards, "the_words_in", words)
    monkeypatch.setattr(boards, "what_the_window_says_of_the_end", no_result)

    confirmed = asyncio.Event()
    recovery = asyncio.Event()
    simulating_recovery = False
    lose_next_read = False
    elapsed = 0.0
    monotonic = playing.monotonic_time
    seen_still = playing._seen_still
    monkeypatch.setattr(playing, "monotonic_time", lambda: monotonic() + elapsed)

    async def transient_capture_loss(*args, **kwargs):
        nonlocal lose_next_read
        if lose_next_read:
            lose_next_read = False
            recovery.set()
            return None
        return await seen_still(*args, **kwargs)

    monkeypatch.setattr(playing, "_seen_still", transient_capture_loss)

    def tell(line, **_kwargs):
        nonlocal elapsed, lose_next_read
        if line.startswith("I played"):
            if simulating_recovery and not recovery.is_set():
                elapsed += playing.NO_ANSWER_AFTER_S + 1
                lose_next_read = True
                return
            confirmed.set()

    monkeypatch.setattr(pursuit, "_tell", tell)
    governor = CognitiveGovernor()

    async def interrupt_after_a_move(*, resume: bool = False):
        async def play():
            return await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 150, {}, resume=resume)

        async def desktop_step():
            return await governor.execute_safely("computer use", play)

        confirmed.clear()
        turn = asyncio.create_task(governor.execute_safely("desktop task", desktop_step))
        witness = asyncio.create_task(confirmed.wait())
        try:
            done, _ = await asyncio.wait((turn, witness), timeout=12, return_when=asyncio.FIRST_COMPLETED)
            assert witness in done, turn.result() if turn.done() else app.made
        finally:
            witness.cancel()
            turn.cancel()
            await asyncio.gather(turn, witness, return_exceptions=True)

    await interrupt_after_a_move()
    retained = boards._SUSPENDED_GAMES[window.owner.casefold()].session.game
    assert boards._ACTIVE_GAMES == set()
    assert retained.made == 1 and len(retained.played) == 1 and retained.believed.turn == SECOND
    assert retained.did.as_record()["done"] == 1

    clicks = app.clicks
    window.number += 1
    assert await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {}, resume=True) is None
    window.number -= 1
    held = app.position
    app.position = app.family.the_start()
    rejected = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {}, resume=True)
    assert rejected["ended"] == "resume unavailable" and app.clicks == clicks

    app.position = held
    app.make(moves(app.family, app.position)[0])
    simulating_recovery = True
    # Supply the opponent's reply after the capture gap. The original
    # session should continue far enough to record another physical act.
    async def answer_after_gap():
        await recovery.wait()
        if app.position.turn == SECOND:
            app.make(moves(app.family, app.position)[0])

    answering = asyncio.create_task(answer_after_gap())
    try:
        await interrupt_after_a_move(resume=True)
    finally:
        answering.cancel()
        await asyncio.gather(answering, return_exceptions=True)
    assert recovery.is_set()
    assert retained.made == 3 and retained.theirs == 2
    assert len(retained.played) == len(app.made) == 5
    assert retained.did.as_record()["done"] == 3
