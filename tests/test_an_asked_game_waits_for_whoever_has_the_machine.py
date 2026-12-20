"""A game somebody asked her to play waits for whoever has the machine, and her window is brought forward the other way
the window system offers when the first is refused (core/skills/screen_pursuit_board_of_pieces.py,
core/capabilities/host_automation.py).

LIVE 7 December 2026, 00:29-00:31 local: asked in chat to play Stockfish in En Croissant, she could not bring the game
forward while Safari, then Claude, then Chrome was in front. Her first move was tried twice and the game was left:
"I couldn't send the move to the game window." Her own practice already waited for a person to finish with the machine;
a game somebody asked for gave up instead.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest


from core.capabilities.host_automation import AutomationReceipt, HostAutomationProvider
from core.skills import screen_pursuit_board_of_pieces as boards
from tests.test_a_practice_game_her_time_ran_out_on_is_put_away import _a_board


@pytest.mark.asyncio
async def test_an_asked_game_waits_while_someone_else_holds_the_front(monkeypatch) -> None:
    window = _a_board(monkeypatch, [])
    reads = [0]

    def seconds_since_someone_touched_it() -> float:
        # Someone uses another application for the first few reads, then leaves the machine.
        reads[0] += 1
        return 0.05 if reads[0] <= 4 else 10_000.0

    async def ensure(_app, _action):
        if reads[0] <= 4:
            return SimpleNamespace(error="'Fixture Board' is not frontmost ('Claude' is)")
        return None

    async def close_app(_name):
        return SimpleNamespace(success=True)

    monkeypatch.setattr("core.capabilities.window_server.seconds_since_someone_touched_it",
                        seconds_since_someone_touched_it)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(_ensure_input_target=ensure, close_app=close_app))
    came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 4, {})
    assert came is not None
    assert reads[0] > 4, "she waited for them"
    assert came["moves"] >= 1, came


@pytest.mark.asyncio
async def test_board_focus_is_requested_only_after_recent_person_input_has_paused(monkeypatch):
    window = _a_board(monkeypatch, [])
    reads = 0
    focus_requests = []

    def seconds_since_someone_touched_it():
        nonlocal reads
        reads += 1
        return 0.05 if reads <= 4 else 10_000.0

    async def ensure(*_args):
        focus_requests.append(reads)
        return None  # Focus would have been taken even while the person was typing.

    monkeypatch.setattr("core.capabilities.window_server.seconds_since_someone_touched_it",
                        seconds_since_someone_touched_it)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(_ensure_input_target=ensure))
    came = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 4, {})
    assert came is not None and came["moves"] >= 1
    assert focus_requests and min(focus_requests) > 4


class _Provider(HostAutomationProvider):
    def __init__(self) -> None:
        self.raised: list[str] = []

    async def focus_app(self, app_name: str) -> AutomationReceipt:  # type: ignore[override]
        self.raised.append(app_name)
        return AutomationReceipt(action="focus_app", target=app_name, adapter="applescript", success=True)


@pytest.mark.parametrize(
    ("answer", "tried_again"),
    [
        ({"ok": False, "error": "application_activation_not_observed", "session_locked": False}, True),
        ({"ok": False, "error": "application_activation_not_observed", "session_locked": True}, False),
        ({"ok": False, "error": "application_not_running"}, False),
    ],
)
def test_a_refused_activation_is_tried_the_other_way_only_when_it_could_take(monkeypatch, answer, tried_again) -> None:
    import asyncio

    import core.security.native_desktop_bridge as bridge

    monkeypatch.setattr(bridge, "invoke_native_desktop_bridge", lambda *args, **kwargs: dict(answer))
    provider = _Provider()
    receipt = asyncio.run(provider._activate_input_target("en-croissant"))
    assert provider.raised == (["en-croissant"] if tried_again else [])
    assert receipt.success is tried_again
