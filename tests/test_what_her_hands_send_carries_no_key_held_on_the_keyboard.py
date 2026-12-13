"""Each event her hands post carries the keys it names and none that happens to be held on the keyboard
(core/capabilities/window_server.py, hands.py, HostAutomationProvider).

LIVE 13 December 2026 something lay on the Mac's Command key from 12:54. The "24" she typed for the other player's
strength went as two shortcuts, the field kept the 4 it had, and the game Bryan asked for did not begin.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from core.capabilities import host_automation, window_server

pytestmark = pytest.mark.unit

COMMAND, SHIFT = 0x00100000, 0x00020000
POST_CHORD, POST_TEXT, POST_CLICK = window_server.post_chord, window_server.post_text, window_server._post_click


class _Keyboard(types.SimpleNamespace):
    """The calls of Quartz her hands make, on a keyboard where ``held`` is held: an event made carries it, as the
    system's do, until it is told what it carries."""

    LAYOUT = {0: "q", 12: "a"}  # a layout that is not the one the codes are named for

    def __init__(self, held: int = COMMAND) -> None:
        names = ("kCGEventMouseMoved", "kCGEventLeftMouseDown", "kCGEventLeftMouseUp", "kCGMouseButtonLeft",
                 "kCGMouseEventClickState", "kCGHIDEventTap", "kCGScrollEventUnitLine")
        super().__init__(**{name: name for name in names}, held=held, posted=[])

    def CGEventCreateKeyboardEvent(self, _source, code, down):  # noqa: N802
        return {"code": code, "down": down, "flags": self.held}

    def CGEventCreateMouseEvent(self, _source, kind, at, _button):  # noqa: N802
        return {"kind": kind, "at": at, "flags": self.held}

    def CGEventCreateScrollWheelEvent(self, *_how):  # noqa: N802
        return {"kind": "scroll", "flags": self.held}

    def CGEventSetFlags(self, event, flags):  # noqa: N802
        event["flags"] = flags

    def CGEventSetIntegerValueField(self, _event, _field, _value):  # noqa: N802
        return None

    def CGEventKeyboardSetUnicodeString(self, event, length, text):  # noqa: N802
        event["text"], event["length"] = text, length

    def CGEventKeyboardGetUnicodeString(self, event, _most, _length, _text):  # noqa: N802
        printed = self.LAYOUT.get(event["code"], "")
        return len(printed), printed

    def CGEventPost(self, _tap, event):  # noqa: N802
        self.posted.append(event)


@pytest.fixture
def keyboard(monkeypatch) -> _Keyboard:
    quartz = _Keyboard()
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    monkeypatch.setattr(window_server, "_HER_OWN_LAST", [0.0])
    return quartz


def test_what_she_types_is_typed_though_a_key_is_held(keyboard) -> None:
    assert POST_TEXT("24")
    assert [(event["text"], event["down"]) for event in keyboard.posted] == [("2", True), ("2", False), ("4", True),
                                                                            ("4", False)]
    assert {event["flags"] for event in keyboard.posted} == {0}
    assert window_server._HER_OWN_LAST[0] > 0.0, "what she typed is noted as hers, not a person's"


def test_a_character_of_two_units_is_said_to_be_two(keyboard) -> None:
    assert POST_TEXT("\U0001d11e")
    assert [event["length"] for event in keyboard.posted] == [2, 2]


@pytest.mark.parametrize("text", ["", "a line\nand another", "\x1b"])
def test_what_is_no_run_of_printed_characters_is_left_to_the_other_way(keyboard, text) -> None:
    assert not POST_TEXT(text) and not keyboard.posted


def test_a_shortcut_carries_the_keys_it_names_and_no_other(keyboard) -> None:
    keyboard.held = COMMAND | SHIFT
    assert POST_CHORD("a", ("command",)) and POST_CHORD("tab") and POST_CHORD("left", ("shift",))
    sent = [(event["code"], event["flags"]) for event in keyboard.posted if event["down"]]
    assert sent == [(12, COMMAND), (48, 0), (123, SHIFT | window_server._ARROW_FLAGS)]


def test_a_shortcut_whose_key_the_layout_has_not_is_left_to_the_other_way(keyboard) -> None:
    # Sent by its place on another layout, "command a" would be "command q" here.
    assert not POST_CHORD("z", ("command",)) and not POST_CHORD("a", ("a key nobody has",))
    assert not keyboard.posted


def test_a_click_is_a_click_though_a_key_is_held(keyboard) -> None:
    assert POST_CLICK(keyboard, 10.0, 20.0, "left")
    assert len(keyboard.posted) == 3 and {event["flags"] for event in keyboard.posted} == {0}


def test_hands_that_hold_a_key_carry_that_one_alone(keyboard) -> None:
    from core.capabilities.hands import DesktopSink

    hands = DesktopSink()
    assert hands.key("shift", True) and hands.key("w", True) and hands.click("left", 1.0, 2.0) and hands.scroll(0, 1)
    assert {event["flags"] for event in keyboard.posted} == {SHIFT}
    del keyboard.posted[:]
    assert hands.key("shift", False) and hands.key("w", False)
    assert {event["flags"] for event in keyboard.posted} == {0}


class _Hands(host_automation.HostAutomationProvider):
    def __init__(self, fronts=()) -> None:
        self.logged: list = []
        self.fronts = iter(fronts)

    async def _ensure_input_target(self, expect_app, action):
        return None

    async def _refuse_if_not_frontmost(self, expect_app, action):
        return next(self.fronts, None)

    def _log_receipt(self, receipt) -> None:
        self.logged.append(receipt)


def _no_script(monkeypatch, ran: list) -> None:
    async def run(script, timeout=5.0):  # noqa: ASYNC109 - the runner's own signature
        ran.append(script)
        return host_automation.AutomationReceipt(action="", target="", adapter="applescript", success=True, result="2")

    monkeypatch.setattr(host_automation.AppleScriptRunner, "run", staticmethod(run))


def test_her_typing_and_her_shortcuts_start_no_program_where_they_can_be_posted(monkeypatch) -> None:
    ran: list = []
    _no_script(monkeypatch, ran)
    sent: list = []
    monkeypatch.setattr(window_server, "post_text", lambda text: sent.append(text) or True)
    monkeypatch.setattr(window_server, "post_chord", lambda key, held=(): sent.append((key, list(held))) or True)
    hands = _Hands()
    typed = asyncio.run(hands.type_text("24", use_clipboard=False))
    chosen = asyncio.run(hands.hotkey("command", "a"))
    walked = asyncio.run(hands.hotkeys(["up", "left"]))
    assert sent == ["24", ("a", ["command"]), ("up", []), ("left", [])] and not ran
    assert [receipt.adapter for receipt in (typed, chosen, walked)] == ["quartz"] * 3
    assert typed.success and chosen.success and walked.success and walked.evidence["keys_sent"] == 2


def test_where_they_cannot_be_posted_they_go_the_way_they_went(monkeypatch) -> None:
    ran: list = []
    _no_script(monkeypatch, ran)
    hands = _Hands()
    assert asyncio.run(hands.type_text("24", use_clipboard=False)).adapter == "applescript"
    assert asyncio.run(hands.hotkey("command", "a")).success and asyncio.run(hands.hotkeys(["up", "left"])).success
    assert len(ran) == 3


def test_keys_stop_where_another_window_comes_in_front(monkeypatch) -> None:
    sent: list = []
    monkeypatch.setattr(window_server, "post_chord", lambda key, held=(): sent.append(key) or True)
    receipt = asyncio.run(_Hands(fronts=[None, "another is in front"]).hotkeys(["up", "left", "down"], expect_app="A"))
    assert sent == ["up", "left"] and not receipt.success
    assert receipt.evidence == {"keys_sent": 2, "keys_asked": 3}
