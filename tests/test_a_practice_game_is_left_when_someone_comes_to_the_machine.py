"""A game of her own practice is left the moment someone touches the machine, and her own hands never read as
someone (core/agency/playing_pieces_by_kind.py, core/capabilities/host_automation.py).

Bryan, 27 November 2026, gave her practice games the desktop "while nobody has been at the machine for a quarter of an
hour". A game takes up to 14 minutes; a person who sits down in it should have the screen back, not find her clicks
fighting theirs. Her clicks, keys and scrolls through her host automation were not noted as hers, so the time since a
person touched the machine was reset by her own setting of a form.
"""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit


def test_a_game_is_left_where_the_screen_is_no_longer_hers(monkeypatch) -> None:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 1.0)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    said: list[str] = []

    def still_hers() -> bool:
        # Someone sits down after her second move.
        return len(app.made) < 2

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=30.0, say=said.append,
                                                     thinks_s=0.1, still_hers=still_hers)
        finally:
            stop.set()
            await answering

    came = asyncio.run(run())
    assert came["ended"] == "someone came to the machine"
    # Nothing of hers after someone sat down. Their answer, made as they sat down, is counted where she read it before
    # she looked whether the screen was still hers, and not where she looked first: either is the game as it went.
    assert came["moves"] == 1 and came["theirs"] in (0, 1)
    assert any("left the screen to them" in line for line in said)


def test_her_own_hands_on_the_desktop_never_read_as_someone(monkeypatch) -> None:
    import core.capabilities.window_server as window_server
    from core.capabilities.host_automation import AutomationReceipt, HostAutomationProvider

    monkeypatch.setattr(window_server, "_HER_OWN_LAST", [0.0])

    class _Quartz:
        kCGEventSourceStateHIDSystemState = kCGAnyInputEventType = 0

        @staticmethod
        def CGEventSourceSecondsSinceLastEventType(state, kind):
            return 0.2

    monkeypatch.setattr(window_server, "_quartz", lambda: _Quartz)
    # Input 0.2 s ago, none of it hers: someone.
    assert window_server.seconds_since_someone_touched_it() == pytest.approx(0.2)
    provider = HostAutomationProvider()
    provider._mark_her_hand(AutomationReceipt(action="click", target="(10, 10)", adapter="pyautogui", success=True))
    # Her click just now: the latest input could have been hers, and nobody else has touched it since.
    assert window_server.seconds_since_someone_touched_it() == float("inf")
    monkeypatch.setattr(window_server, "_HER_OWN_LAST", [0.0])
    provider._mark_her_hand(AutomationReceipt(action="click", target="(10, 10)", adapter="pyautogui", success=False))
    assert window_server.seconds_since_someone_touched_it() == pytest.approx(0.2)


def test_a_press_held_back_for_someone_leaves_the_game_rather_than_failing_it(monkeypatch) -> None:
    """Someone sits down as she makes her move, after she looked whether the screen was still hers. Her press is held
    back for them, which is no press of hers missing the window: the game is left to them as it stands, kept to go on
    from, and never given up as a move she could not send. LIVE 7 December 2026 a practice game 40 moves in was ended
    as "I couldn't send the move to the game window." when a person came to the machine at the end of her time."""
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 1.0)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    said: list[str] = []
    sat_down = [False]

    async def click(x_share: float, y_share: float) -> bool:
        # As her pursuit's press does: held back while someone has the machine and is not done with it.
        if len(app.made) >= 2:
            sat_down[0] = True
        return False if sat_down[0] else await app.click(x_share, y_share)

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, click, seconds=30.0, say=said.append,
                                                     thinks_s=0.1, still_hers=lambda: not sat_down[0])
        finally:
            stop.set()
            await answering

    came = asyncio.run(run())
    assert came["ended"] == "someone came to the machine"
    assert came["moves"] == 1
    assert any("left the screen to them" in line for line in said)
    assert not any("couldn't send" in line for line in said)
