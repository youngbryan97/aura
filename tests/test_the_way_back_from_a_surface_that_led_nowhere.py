"""Where a press of hers brought a surface on which nothing leads on, she goes back to the one it left by an item in the
application's menus named as that surface was named (core/skills/screen_pursuit_the_way_back.py).

LIVE 5 December 2026 at En Croissant's start page, shown under "New Tab", she pressed "Train" for "start a fresh game of
chess" and was left in puzzle training. For five minutes she pressed what had come with it: "Streak", "Clear Session",
"0.0s", "Get a Hint". The File menu holds "New Tab".
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_the_way_back as way_back
from core.skills.screen_pursuit_what_a_control_led_to import noted

pytestmark = pytest.mark.unit

APP = "a board app"
HOME = ["New Tab", "Play Chess", "Play against an engine or a friend", "Play", "Analysis Board", "Open",
        "Puzzles", "Train your chess skills", "Train", "Import Game", "Import", "Recent Files"]
PUZZLES = ["* Puzzle Training", "Select database", "Streak", "Get a Hint", "View Solution", "Rating", "Accuracy"]
MENUS = [("File", "New Tab"), ("File", "Open File"), ("File", "Import…"), ("Edit", "Undo"),
         ("View", "Reload")]


def _layout(labels: list[str]) -> list[dict]:
    # Each a control of its own: a row apart, further than the words of one card are.
    return [{"text": text, "center_y": 0.03 + 0.1 * (i % 9), "center_x": 0.2 + 0.3 * (i // 9)}
            for i, text in enumerate(labels)]


@pytest.fixture
def app(monkeypatch):
    screen = {"labels": list(PUZZLES)}
    chosen: list[list[str]] = []

    async def read_screen(_app, over=None):
        return {"layout": _layout(screen["labels"]), "bounds": [0, 0, 1000, 800], "window_number": 7}

    class Host:
        async def menu_items(self, _app):
            return SimpleNamespace(success=True, result=list(MENUS))

        async def menu_select(self, _app, path):
            chosen.append(list(path))
            if path == ["File", "New Tab"]:
                screen["labels"] = list(HOME)
            return SimpleNamespace(success=True)

    async def no_window(_app):
        return None

    async def no_click(*_args, **_kwargs):  # the real desktop is never pressed in a test
        chosen.append(["a click"])
        return False

    monkeypatch.setattr("core.skills.screen_pursuit_surface.click_normalized", no_click)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation", lambda: Host())
    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    monkeypatch.setattr(way_back, "SHOWS_IN_S", 0.0)
    return screen, chosen, read_screen


def _she_pressed_train_from_home() -> None:
    noted(APP, HOME, "Train", PUZZLES)


def test_the_press_that_brought_what_is_shown_is_known_from_her_record() -> None:
    _she_pressed_train_from_home()
    found = way_back.what_brought_this(APP, PUZZLES)
    assert found is not None and found[0] == "Train"
    assert "New Tab" in found[1] and "Streak" not in found[1]


def test_nothing_is_known_to_have_brought_a_surface_she_never_reached_by_a_press() -> None:
    _she_pressed_train_from_home()
    assert way_back.what_brought_this(APP, ["Inbox", "Compose", "Sent"]) is None


def test_she_goes_back_by_the_menu_item_named_as_the_surface_she_left(app) -> None:
    screen, chosen, read_screen = app
    _she_pressed_train_from_home()
    keep: dict = {"last_control_transition": "Train"}
    reading = asyncio.run(read_screen(APP))
    assert asyncio.run(way_back.took_the_way_back(APP, keep, reading, read_screen, True))
    assert chosen == [["File", "New Tab"]]
    assert screen["labels"] == HOME
    assert keep["ways_back_tried"] == ["File > New Tab"]
    assert keep["last_control_transition"] == "File > New Tab"


def test_an_item_she_has_seen_bring_that_surface_back_is_pressed_whatever_it_is_called(app) -> None:
    """LIVE 21 December 2026 her record held "File > New Tab" bringing the start page back, and what took her from it
    was not kept as having taken "New Tab" away, so no item had the name she looked for and she gave up."""
    screen, chosen, read_screen = app
    noted(APP, HOME[1:], "Train", PUZZLES)
    keep: dict = {"last_control_transition": "Train"}
    reading = asyncio.run(read_screen(APP))
    assert not asyncio.run(way_back.took_the_way_back(APP, dict(keep), reading, read_screen, True))

    noted(APP, PUZZLES, "View > Reload", PUZZLES[:-1])
    noted(APP, ["Inbox", "Compose"], "File > New Tab", HOME)
    assert way_back.brought_it_back(way_back._what_each_brings(APP, MENUS), HOME[1:]) == [("File", "New Tab")]
    assert asyncio.run(way_back.took_the_way_back(APP, keep, reading, read_screen, True))
    assert chosen == [["File", "New Tab"]] and screen["labels"] == HOME


def test_where_she_does_not_know_how_she_came_here_an_item_that_brings_what_was_asked_is_pressed(app, monkeypatch) -> None:
    from tests.test_a_way_on_drawn_to_be_pressed_is_taken_before_words_set_among_others import _words_in_common

    screen, chosen, read_screen = app
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    screen["labels"] = ["Databases", "Add a database to get started", "No databases installed", "Search"]
    noted(APP, ["Inbox", "Compose"], "File > New Tab", HOME)
    reading = asyncio.run(read_screen(APP))
    # Nothing it brings means this more than what is here does.
    assert not asyncio.run(way_back.took_the_way_back(APP, {}, reading, read_screen, True, "search the databases"))
    assert chosen == []
    assert asyncio.run(way_back.took_the_way_back(APP, {}, reading, read_screen, True, "Play Chess against an engine"))
    assert chosen == [["File", "New Tab"]] and screen["labels"] == HOME


def test_a_way_back_is_tried_once_and_one_that_asks_for_more_is_not_tried(app) -> None:
    screen, chosen, read_screen = app
    _she_pressed_train_from_home()
    keep: dict = {"ways_back_tried": ["File > New Tab"]}
    reading = asyncio.run(read_screen(APP))
    assert not asyncio.run(way_back.took_the_way_back(APP, keep, reading, read_screen, True))
    # "Import" was on the surface she left, but the menu's "Import…" asks for a file before it does anything.
    assert chosen == []


def test_where_nothing_leads_on_the_way_on_goes_back_before_pressing_what_came_with_it(app, monkeypatch) -> None:
    """The pursuit's own look for a way on, at puzzle training with "Train" pressed in it: back by "New Tab", not
    "Streak"."""
    from tests.test_a_way_on_drawn_to_be_pressed_is_taken_before_words_set_among_others import (
        _words_in_common,
    )

    screen, chosen, read_screen = app
    _she_pressed_train_from_home()
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    monkeypatch.setattr("core.skills.screen_pursuit.read_screen", read_screen)
    monkeypatch.setattr("core.skills.screen_pursuit._tell", lambda line: None)
    keep = {"last_control_transition": "Train", "ways_on_answered": ["* Puzzle Training"]}
    reading = asyncio.run(read_screen(APP))
    pressed = asyncio.run(way_on._a_way_on_pressed(APP, "start fresh chess game versus engine", keep,
                                                   reading, read_screen, True))
    assert pressed and chosen == [["File", "New Tab"]]
