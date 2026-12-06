"""Every use of the screen's controls reads them from the window's whole tree: the inventory a click is resolved
against, the answer to what can be pressed, and the text of every screen snapshot.

The inventory was the controls System Events finds directly in a window, and an application drawn as a web page keeps
every control inside a group: in En Croissant it found none. The snapshot's text was "entire contents of frontApp as
string", which System Events cannot make, and it was empty on every snapshot. Read 6 December 2026: the tree gives
En Croissant's cards, System Settings' sidebar and panes, and Finder's sidebar, each with what it holds and whether
it is in view.
"""
from __future__ import annotations

import pytest

from core.perception import element_inventory as inventory_module
from core.perception.element_inventory import elements_from_offered, inventory_from_elements, resolve_action_target
from core.perception.what_a_window_offers import CHOOSE, PRESS, TYPE, Offered

WINDOW = (0.0, 0.0, 1000.0, 700.0)

CARD = Offered(kind=PRESS, name="Play", before=("Recent", "Play Chess", "Play against an engine or a friend"),
               box=(0.1, 0.3, 0.4, 0.34), role="AXButton", described="button", at=(0, 3, 2), shown=True)
SIDES = Offered(kind=CHOOSE, name="Player", value="Human", options=("Human", "Engine"),
                option_boxes=((0.5, 0.2, 0.7, 0.25), (0.7, 0.2, 0.9, 0.25)), option_at=((0, 8, 0), (0, 8, 1)),
                option_described=("radio button", "radio button"), box=(0.5, 0.2, 0.9, 0.25), role="AXRadioGroup",
                described="radio group", shown=True)
DEPTH = Offered(kind=TYPE, name="Depth", value="4", box=(0.5, 1.2, 0.7, 1.25), role="AXTextField",
                described="text field", at=(0, 9), shown=False)
GONE = Offered(kind=PRESS, name="Resign", box=(0.1, 0.9, 0.2, 0.95), role="AXButton", described="button",
               enabled=False, shown=True)


def test_each_control_is_an_element_with_what_it_holds_and_whether_it_is_in_view() -> None:
    play, human, engine, depth, resign = elements_from_offered([CARD, SIDES, DEPTH, GONE], WINDOW, app="en-croissant")
    assert (play.function(), play.before, play.at) == ("press Play", ("Play Chess", "Play against an engine or a friend"),
                                                       (0, 3, 2))
    assert (play.x, play.y, play.width) == pytest.approx((100.0, 210.0, 300.0))
    # Each option of a choice is an element of its own, said under what the choice is called.
    assert (human.role, human.function(), human.value, human.before, human.at) == (
        "radio button", "choose Human", "chosen", ("Player",), (0, 8, 0))
    assert (engine.function(), engine.value) == ("choose Engine", "")
    assert (depth.function(), depth.value, depth.in_view) == ("type into Depth", "4", False)
    assert not resign.interactable
    lines = inventory_from_elements([play, human, depth]).render()
    assert "press Play under 'Play Chess' / 'Play against an engine or a friend'" in lines
    assert "holding '4', out of view" in lines


def test_the_inventory_is_read_from_the_tree_and_from_the_window_where_the_tree_cannot_be_had(monkeypatch) -> None:
    from_the_tree = inventory_from_elements(elements_from_offered([CARD], WINDOW), app="en-croissant")
    monkeypatch.setattr(inventory_module, "_from_the_tree", lambda _app: from_the_tree)
    assert inventory_module.build_inventory("en-croissant") is from_the_tree
    monkeypatch.setattr(inventory_module, "_from_the_tree", lambda _app: None)
    monkeypatch.setattr("core.perception.screen_blueprint.read_window_elements", lambda _app: {
        "ok": True, "app": "Mail", "elements": [{"role": "button", "name": "Send", "x": 1, "y": 2, "w": 9, "h": 9}]})
    assert [e.function() for e in inventory_module.build_inventory("Mail").interactable] == ["press Send"]


@pytest.fixture
def a_window(monkeypatch):
    scrolled: list[tuple[int, ...]] = []
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda _app, **_k: object())
    monkeypatch.setattr("core.perception.what_a_window_offers.scroll_into_view",
                        lambda _window, at: scrolled.append(at) or True)
    monkeypatch.setattr(inventory_module, "SCROLLED_IN_S", 0.0)
    return scrolled


def test_a_control_out_of_view_is_brought_into_view_before_it_is_aimed_at(monkeypatch, a_window) -> None:
    reads = iter([[DEPTH], [Offered(**{**DEPTH.__dict__, "box": (0.5, 0.4, 0.7, 0.45), "shown": True})]])
    monkeypatch.setattr(inventory_module, "build_inventory",
                        lambda _app: inventory_from_elements(elements_from_offered(next(reads), WINDOW)))
    _inventory, resolution = inventory_module.resolved_in_view("en-croissant", "Depth")
    assert a_window == [(0, 9)]
    assert resolution.resolved and resolution.element.in_view is True
    assert resolution.element.y == pytest.approx(280.0)


def test_a_control_that_does_not_come_into_view_is_refused(monkeypatch, a_window) -> None:
    monkeypatch.setattr(inventory_module, "build_inventory",
                        lambda _app: inventory_from_elements(elements_from_offered([DEPTH], WINDOW)))
    _inventory, resolution = inventory_module.resolved_in_view("en-croissant", "Depth")
    assert not resolution.resolved and "still out of view" in resolution.reason
    # One in view is resolved as it is, with nothing scrolled.
    a_window.clear()
    inventory = inventory_from_elements(elements_from_offered([CARD], WINDOW))
    assert resolve_action_target(inventory, "Play").resolved
    assert inventory_module.resolved_in_view("en-croissant", "Play", inventory=inventory)[1].resolved
    assert a_window == []


@pytest.mark.asyncio
async def test_a_snapshot_says_the_front_windows_controls(monkeypatch) -> None:
    import core.security.screen_capture_policy as policy
    from core.perception.screen_perception import ScreenPerception

    async def allowed():
        return policy.ScreenCaptureAdmission(allowed=True, authority="test")

    async def summary(_self):
        return {"active_app": "en-croissant", "window_title": "En Croissant", "accessibility_text": ""}

    monkeypatch.setattr(policy, "evaluate_screen_capture_admission_async", allowed, raising=False)
    monkeypatch.setattr(ScreenPerception, "_frontmost_accessibility_summary", summary)
    monkeypatch.setattr(inventory_module, "build_inventory",
                        lambda app: inventory_from_elements(elements_from_offered([CARD], WINDOW), app=app))
    snapshot = await ScreenPerception().capture(save_screenshot=False)
    assert "press Play under 'Play Chess'" in snapshot.accessibility_text
    assert snapshot.text_hash
