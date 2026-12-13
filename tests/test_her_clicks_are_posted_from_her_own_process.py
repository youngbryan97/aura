"""Her clicks are posted through Quartz from her own process, and cliclick is the way only where that cannot be done
(core/capabilities/window_server.post_click, HostAutomationProvider.click_at).

LIVE 5 December 2026, game 6 against Stockfish: each of her 338 clicks started cliclick as a process of its own, a
median of 0.95 s a click and 384 s of the game, and a sample of her process that morning caught a thread of hers forking
it.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from core.capabilities import host_automation, window_server


def _a_quartz(*, makes_events: bool = True):
    posted: list = []
    quartz = types.SimpleNamespace(
        kCGMouseButtonLeft=0, kCGMouseButtonRight=1, kCGEventMouseMoved=5,
        kCGEventLeftMouseDown=1, kCGEventLeftMouseUp=2, kCGEventRightMouseDown=3, kCGEventRightMouseUp=4,
        kCGMouseEventClickState=1, kCGHIDEventTap=0, posted=posted,
    )
    quartz.CGEventCreateMouseEvent = lambda _source, kind, at, which: (
        {"kind": kind, "at": at, "which": which, "fields": {}} if makes_events else None)

    def set_field(event, field, value):
        event["fields"][field] = value

    quartz.CGEventSetIntegerValueField = set_field
    quartz.CGEventSetFlags = lambda event, flags: event.update(flags=flags)
    quartz.CGEventPost = lambda tap, event: posted.append((tap, event))
    return quartz


def test_a_click_is_the_pointer_moved_there_then_one_press_and_let_go() -> None:
    quartz = _a_quartz()
    window_server._HER_OWN_LAST[0] = 0.0
    assert window_server._post_click(quartz, 120.0, 340.0, "left") is True
    kinds = [event["kind"] for _tap, event in quartz.posted]
    assert kinds == [quartz.kCGEventMouseMoved, quartz.kCGEventLeftMouseDown, quartz.kCGEventLeftMouseUp]
    assert all(event["at"] == (120.0, 340.0) for _tap, event in quartz.posted)
    assert [event["fields"].get(quartz.kCGMouseEventClickState) for _tap, event in quartz.posted[1:]] == [1, 1]
    assert window_server._HER_OWN_LAST[0] > 0.0, "what her hands post is noted as hers, not a person's"


def test_a_right_click_presses_the_right_button() -> None:
    quartz = _a_quartz()
    assert window_server._post_click(quartz, 1.0, 2.0, "right") is True
    assert [event["kind"] for _tap, event in quartz.posted][1:] == [quartz.kCGEventRightMouseDown,
                                                                     quartz.kCGEventRightMouseUp]
    assert {event["which"] for _tap, event in quartz.posted} == {quartz.kCGMouseButtonRight}


def test_nothing_is_posted_where_quartz_makes_no_event() -> None:
    quartz = _a_quartz(makes_events=False)
    assert window_server._post_click(quartz, 1.0, 2.0, "left") is False
    assert quartz.posted == []


def test_no_test_posts_a_real_click(_no_test_moves_the_real_pointer) -> None:
    assert window_server.post_click(10, 20) is False
    assert _no_test_moves_the_real_pointer.posted_clicks == [(10, 20, "left")]


def test_a_click_posted_from_her_process_starts_no_other(monkeypatch) -> None:
    clicked: list = []
    monkeypatch.setattr(window_server, "post_click", lambda x, y, button="left": clicked.append((x, y, button)) or True)

    def no_process():
        raise AssertionError("a click posted through Quartz started a process")

    monkeypatch.setattr(host_automation, "get_subprocess_gateway", no_process)
    receipt = asyncio.run(host_automation.HostAutomationProvider().click_at(300, 400))
    assert receipt.success and receipt.adapter == "quartz"
    assert clicked == [(300, 400, "left")]


def test_where_quartz_cannot_click_cliclick_does(monkeypatch) -> None:
    spawned: list = []

    class _Done:
        returncode = 0

        async def communicate(self):
            return b"", b""

    class _Gateway:
        async def spawn_async(self, argv, **_kwargs):
            spawned.append(argv)
            return _Done()

    monkeypatch.setattr(host_automation, "get_subprocess_gateway", lambda: _Gateway())
    receipt = asyncio.run(host_automation.HostAutomationProvider().click_at(300, 400))
    assert receipt.success and receipt.adapter == "cliclick"
    assert spawned == [["cliclick", "c:300,400"]]


@pytest.mark.parametrize("button", ["left", "right"])
def test_the_button_asked_for_is_the_one_posted(monkeypatch, button) -> None:
    clicked: list = []
    monkeypatch.setattr(window_server, "post_click", lambda x, y, b="left": clicked.append(b) or True)
    asyncio.run(host_automation.HostAutomationProvider().click_at(1, 1, button=button))
    assert clicked == [button]
