"""Her actions on the desktop are shown as hers: her neuron where she acts, her hue at the screen's edges, and her name
with what she is doing; and the motions a person watches, a drag and a scroll, are made as a hand makes them.

Bryan, 22 November 2026, during her chess against Stockfish: "why isnt her icon the mouse clicker? Was the case for
the YouTube demo. Should expand to all computer use. Same with the 'Aura is using the computer' tag ... And the
highlighted borders? ... helps denote what she is doing vs what im doing". The launcher showed them only for actions
it made itself through its bridge; her clicks in an application were made by another tool and were not shown.

Bryan, 6 December 2026: "scrolling on a page. and dragging. and of course aura's pointer overlay, the "aura is using
the computer" tag, the computer highlight, the smoothness and quickness with actually using the computer". A press
made through an application's own tree did not move the pointer, and was shown nowhere; a drag was three points and a
scroll whole lines at once.
"""
from __future__ import annotations

import asyncio
import types

import pytest

import core.capabilities.her_hand_on_the_desktop as hand
from core.capabilities import window_server
from core.capabilities.host_automation import AutomationReceipt, HostAutomationProvider

#: The posting itself, taken before any test puts its stand-in over it (tests/conftest.py).
POST_SCROLL, POST_DRAG = window_server.post_scroll, window_server.post_drag_delivery


@pytest.fixture
def told(monkeypatch) -> list[dict]:
    notes: list[dict] = []
    monkeypatch.setattr(hand, "_tell", notes.append)
    return notes


def _logged(host: HostAutomationProvider, *receipts: AutomationReceipt) -> None:
    for receipt in receipts:
        host._log_receipt(receipt)
    assert hand.settled()


def test_a_click_she_made_is_shown_with_the_application_she_is_using(told) -> None:
    host = HostAutomationProvider()
    host._acting_in = "En Croissant"
    _logged(host, AutomationReceipt(action="click", target="10,10", adapter="cliclick", success=True))
    assert [(n["act"], n["stage"], n["activity"]) for n in told] == [("click", "completed", "clicking in En Croissant")]
    # Done, with no place said: the launcher draws her neuron where the system's pointer is after it.
    assert "x" not in told[0]


def test_what_failed_what_is_not_her_hand_and_what_the_launcher_made_itself_are_not_told(told) -> None:
    host = HostAutomationProvider()
    _logged(host,
            AutomationReceipt(action="click", target="10,10", adapter="cliclick", success=False),
            AutomationReceipt(action="get_frontmost_window_context", target="x", adapter="applescript", success=True),
            AutomationReceipt(action="click", target="10,10", adapter="resident_native_bridge", success=True))
    assert told == []


def test_keys_typing_and_scrolling_are_her_hand_too(told) -> None:
    host = HostAutomationProvider()
    _logged(host, *(AutomationReceipt(action=action, target="", adapter="applescript", success=True)
                    for action in ("hotkey", "hotkeys", "type_text", "scroll")))
    assert [n["activity"] for n in told] == ["pressing keys", "pressing keys", "typing", "scrolling"]


def test_the_application_named_for_an_action_is_the_one_she_is_using(monkeypatch) -> None:
    import core.capabilities.host_automation as host_automation

    monkeypatch.setattr(host_automation, "_owner_of_the_front_window", lambda: "Some App")
    host = HostAutomationProvider()
    assert asyncio.run(host._refuse_if_not_frontmost("Some App", "click_at")) is None
    assert host._acting_in == "Some App"


def test_an_act_is_shown_where_it_is_made_as_it_begins_and_the_notes_keep_their_order(told) -> None:
    hand.shown("press", "started", at=(120.0, 340.0), name="  New\nGame ", using="en-croissant")
    hand.shown("press", "completed", at=(120.0, 340.0), using="en-croissant")
    hand.shown("drag", "started", at=(10, 20), to=(30, 40))
    assert hand.settled()
    assert [(n["stage"], n.get("x"), n.get("y")) for n in told] == [
        ("started", 120.0, 340.0), ("completed", 120.0, 340.0), ("started", 10.0, 20.0)]
    assert told[0]["activity"] == "pressing New Game in en-croissant"
    assert (told[2]["to_x"], told[2]["to_y"], told[2]["glide"]) == (30.0, 40.0, hand.GLIDE_S)


def test_a_hand_moves_slow_at_each_end_and_quick_in_the_middle_one_step_a_frame() -> None:
    points = hand.path((0.0, 0.0), (100.0, -50.0), seconds=0.25, per_second=120)
    assert len(points) == 30 and points[-1] == (100.0, -50.0)
    steps = [b[0] - a[0] for a, b in zip([(0.0, 0.0), *points], points, strict=False)]
    assert all(step > 0 for step in steps)
    # The minimum-jerk path: the first and last steps the smallest, the middle one the largest.
    assert steps[0] < steps[5] < steps[14] and steps[-1] < steps[-6] < steps[15]
    assert hand.smooth(0.5) == pytest.approx(0.5) and hand.smooth(-1) == 0.0 and hand.smooth(2) == 1.0


class _Quartz(types.SimpleNamespace):
    """The calls of Quartz a drag and a scroll make, recorded."""

    def __init__(self, *, refuse_after: int | None = None) -> None:
        names = ("kCGEventMouseMoved", "kCGEventLeftMouseDown", "kCGEventLeftMouseDragged", "kCGEventLeftMouseUp",
                 "kCGMouseButtonLeft", "kCGMouseEventClickState", "kCGHIDEventTap", "kCGScrollEventUnitPixel",
                 "kCGScrollWheelEventIsContinuous")
        super().__init__(**{name: name for name in names})
        self.posted: list[tuple] = []
        self.refuse_after = refuse_after

    def CGEventCreateMouseEvent(self, _source, kind, point, _button):  # noqa: N802
        if self.refuse_after is not None and len(self.posted) >= self.refuse_after and kind != "kCGEventLeftMouseUp":
            raise ValueError("refused")
        return [kind, point]

    def CGEventCreateScrollWheelEvent(self, _source, _units, _wheels, down, across):  # noqa: N802
        return ["scroll", (across, down)]

    def CGEventSetFlags(self, _event, _flags):  # noqa: N802
        return None

    def CGEventSetIntegerValueField(self, _event, _field, _value):  # noqa: N802
        return None

    def CGEventPost(self, _tap, event):  # noqa: N802
        self.posted.append(tuple(event))


def test_a_scroll_comes_to_the_distance_asked_with_nothing_lost_to_rounding(monkeypatch) -> None:
    quartz = _Quartz()
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    steps = hand.path((0.0, 0.0), (0.0, -203.0), per_second=60)
    assert POST_SCROLL((500.0, 400.0), steps, between_s=0.0)
    moved, *wheel = quartz.posted
    assert moved == ("kCGEventMouseMoved", (500.0, 400.0))
    assert sum(down for _kind, (_across, down) in wheel) == -203
    assert len(wheel) <= len(steps)


def test_a_drag_is_pressed_carried_through_every_point_and_let_go_however_it_ends(monkeypatch) -> None:
    quartz = _Quartz()
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    route = [(10.0, 10.0), *hand.path((10.0, 10.0), (90.0, 50.0), per_second=60)]
    assert POST_DRAG(route, between_s=0.0) is window_server.DragDelivery.POSTED
    kinds = [kind for kind, _point in quartz.posted]
    assert kinds[:2] == ["kCGEventMouseMoved", "kCGEventLeftMouseDown"] and kinds[-1] == "kCGEventLeftMouseUp"
    assert kinds.count("kCGEventLeftMouseDragged") == len(route) - 1
    assert quartz.posted[-1][1] == (90.0, 50.0)
    # Refused part of the way: the button is still let go.
    quartz = _Quartz(refuse_after=4)
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    assert POST_DRAG(route, between_s=0.0) is window_server.DragDelivery.INTERRUPTED
    assert quartz.posted[-1][0] == "kCGEventLeftMouseUp"


def test_her_scroll_is_made_in_the_pixels_a_line_of_the_wheel_is_or_in_pixels_asked(monkeypatch, told) -> None:
    monkeypatch.setattr("core.runtime.proof_policy.proof_run_active", lambda: False)
    monkeypatch.setattr("core.capabilities.host_automation.proof_run_active", lambda: False)
    monkeypatch.setattr(window_server, "pixels_per_line", lambda: 10.0)
    asked: list[tuple] = []
    monkeypatch.setattr(hand, "scrolled", lambda at, across, down, **_k: asked.append((at, across, down)) or True)
    host = HostAutomationProvider()
    assert asyncio.run(host.scroll(dy=-3, at=(5, 6))).adapter == "quartz"
    assert asyncio.run(host.scroll(dy=-893, pixels=True)).adapter == "quartz"
    assert asked == [((5, 6), 0.0, -30.0), (None, 0, -893)]


def test_a_control_out_of_view_is_scrolled_to_by_the_wheel_over_what_holds_it(monkeypatch, told) -> None:
    from core.perception import what_a_window_offers as offers

    window = types.SimpleNamespace(left=0, top=33, width=1000, height=685, owner="en-croissant", pid=41)
    card, area = object(), object()
    uppermost = {"pid": 41}
    monkeypatch.setattr(offers, "_uppermost_at", lambda pid, _point: pid == uppermost["pid"])
    frames = {id(card): [((100.0, 785.0), (300.0, 200.0))], id(area): [((0.0, 33.0), (1000.0, 2000.0))]}
    monkeypatch.setattr(offers, "_frame_of", lambda e: frames[id(e)][-1])
    monkeypatch.setattr(offers, "_holder_that_scrolls", lambda e: area)
    wheeled: list[tuple] = []

    def scrolled(at, across, down, **_k):
        wheeled.append((at, across, down))
        frames[id(card)].append(((100.0, 785.0 + down), (300.0, 200.0)))
        return True

    monkeypatch.setattr(hand, "scrolled", scrolled)
    assert offers._scrolled_by_the_wheel(window, card)
    # Its middle (885) brought to the middle of the window's part of what holds it (375.5); nothing across.
    assert wheeled == [((500.0, 375.5), 0.0, pytest.approx(-509.5))]
    assert hand.settled() and [n["stage"] for n in told] == ["completed"]
    # One wholly in view is not scrolled; nor one whose window another covers where the wheel would turn.
    frames[id(card)] = [((100.0, 785.0), (300.0, 200.0))]
    uppermost["pid"] = 99
    assert not offers._scrolled_by_the_wheel(window, card) and len(wheeled) == 1
    frames[id(card)] = [((100.0, 100.0), (300.0, 200.0))]
    uppermost["pid"] = 41
    assert not offers._scrolled_by_the_wheel(window, card) and len(wheeled) == 1


def test_where_the_wheel_moves_nothing_the_application_is_asked_to_scroll_it(monkeypatch) -> None:
    services = pytest.importorskip("ApplicationServices")
    from core.perception import what_a_window_offers as offers

    asked: list[str] = []
    monkeypatch.setattr(offers, "element_at", lambda _w, _at: "card")
    monkeypatch.setattr(offers, "_scrolled_by_the_wheel", lambda _w, _e: False)
    monkeypatch.setattr(services, "AXUIElementPerformAction", lambda e, action: asked.append(action) or 0)
    assert offers.scroll_into_view(object(), (0, 1))
    assert asked == ["AXScrollToVisible"]


def test_a_press_through_the_tree_is_shown_at_the_control_as_it_begins_and_once_done(monkeypatch, told) -> None:
    import core.skills.screen_pursuit_a_way_on as way_on

    window = types.SimpleNamespace(number=7, bounds=(0, 0, 1000, 700), owner="en-croissant")
    monkeypatch.setattr(window_server, "window_of", lambda *_a, **_k: window)
    monkeypatch.setattr(window_server, "front_owner", lambda: "en-croissant")
    monkeypatch.setattr("core.perception.what_a_window_offers.element_at", lambda _w, _at: "tab")
    monkeypatch.setattr("core.perception.what_a_window_offers.name_of", lambda _e, _read: "New Game")
    monkeypatch.setattr("core.perception.what_a_window_offers.middle_of", lambda _e: (60.0, 49.0))
    monkeypatch.setattr("core.skills.their_player._read", lambda _e, _a: "AXButton")
    monkeypatch.setattr(way_on, "_how_it_is_acted_on", lambda _e: "press")
    monkeypatch.setattr(way_on, "_pressed_or_chosen", lambda _e, _press: True)
    region = {"at": [0, 1, 0], "role": "AXButton", "name": "New Game"}
    assert way_on._press_where_the_tree_has_it(7, "en-croissant", [0, 0, 1000, 700], region)
    assert hand.settled()
    assert [(n["act"], n["stage"], n["x"], n["y"]) for n in told] == [
        ("press", "started", 60.0, 49.0), ("press", "completed", 60.0, 49.0)]
    assert told[0]["activity"] == "pressing New Game in en-croissant"


def test_the_launcher_draws_her_neuron_where_the_act_says_gliding_as_her_browser_does() -> None:
    from pathlib import Path

    launcher = Path("scripts/AuraLauncher.swift").read_text(encoding="utf-8")
    browser = Path("core/perception/browser_presence.js").read_text(encoding="utf-8")
    # Where the act is made, where the note says; the system's pointer only where it says nothing.
    assert 'bridgePoint(payload, "x", "y") ?? CGEvent(source: nil)?.location' in launcher
    assert 'let toward = bridgePoint(payload, "to_x", "to_y")' in launcher
    # One glide for her neuron in her browser, on the desktop, and for her hand's drags and scrolls, on one curve.
    assert "transition:transform .32s cubic-bezier(.2,.8,.2,1)" in browser
    assert "desktopGlide: TimeInterval = 0.32" in launcher and hand.GLIDE_S == 0.32
    assert "CAMediaTimingFunction(controlPoints: 0.2, 0.8, 0.2, 1)" in launcher
    # A ring where a press lands, once it has, for each act that lands somewhere.
    assert "if pressed { showDesktopRipple(at: pointer) }" in launcher
    assert 'desktopPresses: Set<String> = ["click", "press", "choose"]' in launcher
    assert {"click", "press", "choose"} <= set(hand._DOING)
