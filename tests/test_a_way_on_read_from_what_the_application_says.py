"""The controls a way on and a setting are found among are those the window's application says it has, where it says
them, and the pixels' reading of the same places is not read again.

Read from the pixels, a card was joined to the heading under it by how near its words stood (LIVE 5 December 2026), a
row cut in half read "Depul" "44" for "Depth" "24" (LIVE 27 November 2026), and En Croissant's setup form showed no
sign of the other player's settings scrolled under its "Start game" button. The application's tree names each.
"""
from __future__ import annotations

import asyncio
import types
from dataclasses import asdict

import core.skills.screen_pursuit_a_setting as a_setting
import core.skills.screen_pursuit_a_way_on as way_on
from core.perception.what_a_window_offers import CHOOSE, PRESS, TYPE, Offered


def _card(heading: str, line: str, button: str, left: float, *, shown: bool | None = True) -> dict:
    return asdict(Offered(kind=PRESS, name=button, before=(heading, line),
                          before_boxes=((left, 0.20, left + 0.2, 0.23), (left, 0.24, left + 0.25, 0.27)),
                          box=(left, 0.30, left + 0.3, 0.34), role="AXButton", at=(0, 3, int(left * 10)), shown=shown))


def _reading(offered: list[dict], layout: list[dict]) -> dict:
    return {"ok": True, "layout": layout, "bounds": [0, 0, 1000, 700], "window_number": 7, "offered": offered}


def _words(*runs: tuple[str, float, float]) -> list[dict]:
    return [{"text": words, "center_x": x, "center_y": y} for words, x, y in runs]


def test_a_card_the_tree_gives_is_one_control_whatever_is_drawn_near_it() -> None:
    reading = _reading(
        [_card("Play Chess", "Play against an engine or a friend", "Play", 0.1),
         _card("Puzzles", "Train your chess skills", "Train", 0.5, shown=False)],
        # The pixels read the card's words (one wrongly), and the heading of the panel just under it.
        _words(("Plav Chess", 0.2, 0.215), ("Play", 0.25, 0.32), ("Recent Files", 0.2, 0.36)))
    controls = [[r["text"] for r in control] for control in way_on._controls(way_on._regions(reading))]
    assert ["Play Chess", "Play against an engine or a friend", "Play"] in controls
    assert ["Recent Files"] in controls
    # A card scrolled out of view is not one a person sees to press; the pixels' misreading of the card is not read.
    assert not any("Train" in run or "Plav Chess" in run for control in controls for run in control)
    pressed = [r for r in way_on._regions(reading) if r.get("native_button")]
    assert [(r["text"], r["at"], r["role"]) for r in pressed] == [("Play", [0, 3, 1], "AXButton")]


def test_each_option_of_a_choice_is_a_control_said_with_its_label_and_its_heading() -> None:
    sidebar = asdict(Offered(kind=CHOOSE, name="sidebar", options=("Recents", "Documents"),
                             option_boxes=((0.0, 0.1, 0.1, 0.14), (0.0, 0.2, 0.1, 0.24)),
                             option_at=((0, 0, 0), (0, 0, 3)), option_before=((), ("Favorites",)),
                             box=(0.0, 0.1, 0.1, 0.9), role="AXOutline", shown=True))
    controls = [[r["text"] for r in control] for control in way_on._controls(way_on._regions(_reading([sidebar], [])))]
    assert sorted(controls) == [["sidebar", "Favorites", "Documents"], ["sidebar", "Recents"]]


def test_a_number_the_tree_gives_is_read_as_it_gives_it_and_the_pixels_there_are_not() -> None:
    depth = asdict(Offered(kind=TYPE, name="Depth", value="24", box=(0.5, 0.40, 0.7, 0.45), at=(0, 9), shown=True))
    threads = asdict(Offered(kind=CHOOSE, name="Number of threads", value="4", options=("1", "2", "4", "8"),
                             option_boxes=tuple((0.5 + 0.05 * i, 0.5, 0.55 + 0.05 * i, 0.54) for i in range(4)),
                             box=(0.5, 0.5, 0.7, 0.54), at=(0, 11), shown=True))
    below = asdict(Offered(kind=TYPE, name="Size of Hash", value="16", box=(0.5, 1.2, 0.7, 1.25), at=(0, 13),
                           shown=False))
    reading = _reading([depth, threads, below], _words(("Depul", 0.3, 0.425), ("44", 0.6, 0.425)))
    beside = a_setting.numbers_beside_labels(reading)
    assert {label: [n["text"] for n in numbers] for label, numbers in beside.items()} == {
        "Depth": ["24"], "Number of threads": ["1", "2", "4", "8"]}
    further, _boxes = a_setting._numbers_the_tree_gives(reading, out_of_view=True)
    assert [(label, numbers[0]["text"], numbers[0]["at"]) for label, numbers in further.items()] == [
        ("Size of Hash", "16", [0, 13])]
    duplicate = {**depth, "at": (1, 9), "shown": False}
    ambiguous = _reading([depth, duplicate], _words(("Depth", 0.3, 0.425), ("24", 0.6, 0.425)))
    assert "Depth" not in a_setting.numbers_beside_labels(ambiguous)
    assert not a_setting._numbers_the_tree_gives(ambiguous, out_of_view=True)[0]["Depth"]


def test_a_control_the_tree_gives_is_pressed_through_it_first_and_with_the_pointer_the_next_time(monkeypatch) -> None:
    through, pointer = [], []
    monkeypatch.setattr(way_on, "_press_where_the_tree_has_it", lambda *a: through.append(a[3]["text"]) or True)
    monkeypatch.setattr(way_on, "_press_native_button", lambda *a: through.append("pixels") or True)
    monkeypatch.setattr("core.runtime.proof_policy.proof_run_active", lambda: False)

    async def click(x, y, **_k):
        pointer.append((x, y))
        return True

    monkeypatch.setattr("core.skills.screen_pursuit_surface.click_normalized", click)
    region = {"text": "New Game", "x": 0.1, "y": 0.07, "native_button": True, "at": [0, 1, 0], "name": "New Game"}
    reading = _reading([], [])
    assert asyncio.run(way_on._touch_control(region, reading, "app", retry=False))
    assert (through, pointer) == (["New Game"], [])
    # LIVE 6 December 2026 En Croissant took the press of a tab through its tree and did not change tabs.
    assert asyncio.run(way_on._touch_control(region, reading, "app", retry=True))
    assert (through, pointer) == (["New Game"], [(0.1, 0.07)])


def test_the_careful_reading_carries_what_the_tree_gives(monkeypatch) -> None:
    import numpy as np

    window = types.SimpleNamespace(bounds=(0, 0, 100, 80), number=7, pid=1, owner="app")
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda app, **_k: window)

    async def pixels_of(_window):
        return np.zeros((80, 100, 4), np.uint8)

    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", pixels_of)
    monkeypatch.setattr("core.perception.what_the_pixels_show.recognize_text",
                        lambda _image: [{"text": "Play", "center_x": 50, "center_y": 40}])
    monkeypatch.setattr(way_on, "_name_native_buttons", lambda _window, _layout: None)
    monkeypatch.setattr(way_on, "_boxed", lambda _pixels, _layout: None)
    given = [Offered(kind=PRESS, name="Play", box=(0.4, 0.4, 0.6, 0.6), at=(0, 1), shown=True)]
    monkeypatch.setattr("core.perception.what_a_window_offers.offered_in", lambda _window, **_k: given)
    reading = asyncio.run(way_on._its_own_pixels_read("app"))
    assert reading["offered"] == [asdict(given[0])]
    assert [r["text"] for r in way_on._regions(reading)] == ["Play"]


def test_a_row_is_chosen_where_it_cannot_be_pressed(monkeypatch) -> None:
    import pytest

    services = pytest.importorskip("ApplicationServices")
    done = []
    monkeypatch.setattr(services, "AXUIElementCopyActionNames", lambda e, _n: (0, e["actions"]))
    monkeypatch.setattr(services, "AXUIElementIsAttributeSettable", lambda e, _a, _n: (0, e["selectable"]))
    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", lambda e, a, v: done.append((e["name"], a, v)) or 0)
    press = lambda e: done.append((e["name"], "AXPress")) or True  # noqa: E731
    assert way_on._pressed_or_chosen({"name": "Play", "actions": ["AXPress"], "selectable": False}, press)
    assert way_on._pressed_or_chosen({"name": "Documents", "actions": ["AXShowMenu"], "selectable": True}, press)
    assert not way_on._pressed_or_chosen({"name": "Text", "actions": [], "selectable": False}, press)
    assert done == [("Play", "AXPress"), ("Documents", "AXSelected", True)]


def test_what_the_window_holds_out_of_view_is_looked_for_where_nothing_in_view_leads_on(monkeypatch) -> None:
    """LIVE 6 December 2026 En Croissant's start page held its "Puzzles" card cut off at the foot of the window."""
    reading = _reading(
        [_card("Play Chess", "Play against an engine or a friend", "Play", 0.1),
         _card("Import Game", "Import a game from a PGN", "Import", 0.5),
         _card("Puzzles", "Train your chess skills", "Train", 0.2, shown=False)], [])
    brought: list[list[int]] = []
    monkeypatch.setattr(way_on, "brought_into_view", lambda _n, _app, _b, at: brought.append(list(at)) or True)
    monkeypatch.setattr(way_on, "what_each_says_it_does",
                        lambda act, controls: [0.9 if any(r["text"] == "Train" for r in c) else 0.0 for c in controls])
    keep: dict = {}
    assert asyncio.run(way_on._a_way_on_further_down("en-croissant", "train my chess skills", [0.05, 0.0], reading,
                                                     keep))
    assert brought == [[0, 3, 2]]
    # Brought into view once in a pursuit; not again.
    assert not asyncio.run(way_on._a_way_on_further_down("en-croissant", "train my chess skills", [0.05, 0.0],
                                                         reading, keep))
    # Where nothing out of view stands out over what is in view, nothing is scrolled.
    monkeypatch.setattr(way_on, "what_each_says_it_does", lambda act, controls: [0.0 for _c in controls])
    assert not asyncio.run(way_on._a_way_on_further_down("en-croissant", "play", [0.9, 0.0], reading, {}))
    assert brought == [[0, 3, 2]]
