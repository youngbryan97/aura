"""Asked to do something in an application, she presses the control whose words mean it, not the arrow keys.

LIVE 20 November 2026 she opened En Croissant on its start page of cards ("Play Chess: play against an engine or a
friend", "Analysis Board", "Puzzles"...), took the grid for a board, pressed arrows at it and gave up. The encoder here
is a stand-in that counts shared words, so the test is of the choosing, not of a model.
"""
from __future__ import annotations

import asyncio
import re

import numpy as np
import pytest

import core.skills.screen_pursuit as pursuit
import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_surface as surface

#: The start page as her reading gave it, 20 November 2026 (shares of the window).
START_PAGE = [
    ("En Croissant", 0.16, 0.06), ("New Tab", 0.14, 0.10),
    ("Play Chess", 0.31, 0.26), ("Play against an engine or a friend", 0.31, 0.29), ("Play", 0.31, 0.35),
    ("Analysis Board", 0.73, 0.26), ("Analyze a game or position", 0.73, 0.29), ("Open", 0.73, 0.35),
    ("New Repertoire", 0.31, 0.53), ("Build and practice your opening repertoire", 0.31, 0.56), ("Create", 0.31, 0.62),
    ("Import Game", 0.73, 0.53), ("Import a game from a PGN", 0.73, 0.56), ("Import", 0.73, 0.62),
    ("Puzzles", 0.31, 0.80), ("Train your chess skills", 0.31, 0.83), ("Train", 0.31, 0.89),
]
ASKED = "Open En Croissant and play a game of chess against Stockfish. Tell me each move as you go."


def _words_in_common(texts):
    vocabulary = sorted({w for t in texts for w in re.findall(r"[a-z]+", t.lower())})
    return [[float(w in re.findall(r"[a-z]+", t.lower())) + 1e-3 for w in vocabulary] for t in texts]


@pytest.fixture
def screen(monkeypatch):
    layout = [{"text": t, "center_x": x, "center_y": y} for t, x, y in START_PAGE]
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        if pressed[-1] == "Play":
            layout[:] = [{"text": "Start game", "center_x": 0.75, "center_y": 0.5}]
        return True

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(pursuit, "_tell", lambda line: None)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)

    async def no_window(_app):  # the real desktop is never read in a test
        return None

    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    return pressed


def test_the_card_that_means_what_was_asked_is_pressed(screen):
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert screen[-1] == "Play"
    assert all(text.startswith("Play") for text in screen)


def test_nothing_is_pressed_once_what_she_does_has_changed_the_screen(screen):
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=False))
    assert screen == []


def test_a_surface_of_controls_is_pressed_by_meaning_whatever_her_keys_did_before(screen):
    """LIVE 20 November 2026 her record of En Croissant said her keys had done something there, so nothing on its
    start page was pressed and she tried the arrow keys on it. What the window shows now decides, not that record."""
    seen = {"ok": True, "window_number": 7,
            "layout": [{"text": t, "center_x": x, "center_y": y} for t, x, y in START_PAGE]}
    keep: dict = {}
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=False, seen=seen))
    assert screen[-1] == "Play" and keep["surface_is_controls"] and not keep["way_on_found_nothing"]


def test_numbered_tiles_with_a_button_are_a_world_not_a_surface_of_controls():
    tiles = [{"text": t} for t in ("2", "4", "8", "2", "16", "4", "32", "Score 120", "New Game")]
    assert not way_on._a_surface_of_controls(tiles)
    assert way_on._a_surface_of_controls([{"text": t} for t, _, _ in START_PAGE])


def test_a_world_her_keys_answer_in_is_left_to_her_keys(screen):
    seen = {"ok": True, "window_number": 7, "layout": [{"text": t} for t in ("2", "4", "8", "16", "New Game")]}
    keep: dict = {}
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=False, seen=seen))
    assert screen == [] and not keep["surface_is_controls"]


def test_the_name_of_the_application_she_is_in_is_no_way_on(screen):
    asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert "En Croissant" not in screen


def test_a_control_stands_out_only_when_it_leads_by_more_than_the_rest_trail():
    assert way_on._stands_out([0.86, 0.78, 0.72, 0.68]) == 0
    assert way_on._stands_out([0.50, 0.49, 0.45, 0.40]) is None
    assert np.isclose(len(way_on._controls([{"text": "a", "x": 0.3, "y": 0.2}, {"text": "b", "x": 0.31, "y": 0.25},
                                            {"text": "c", "x": 0.7, "y": 0.2}])), 2)


#: The game's setup page as she read it, 20 November 2026.
SETUP_PAGE = [
    ("En Croissant", 0.13, 0.02), ("New Game", 0.18, 0.06), ("White", 0.63, 0.13), ("Human", 0.65, 0.19),
    ("Black", 0.87, 0.13), ("Engine", 0.84, 0.19), ("Player", 0.58, 0.26), ("Time Settings", 0.74, 0.31),
    ("Time", 0.64, 0.37), ("Unlimited", 0.84, 0.37), ("Increment", 0.78, 0.43), ("Start game", 0.76, 0.49),
    ("Starting Position", 0.62, 0.56),
]


def test_where_nothing_stands_out_what_her_presses_have_shown_decides_and_her_model_is_not_asked(monkeypatch, screen):
    """"Start game" is not about chess against an engine, and is what starts one. Where nothing stands out by meaning,
    the press is one her own presses have shown leads toward what was asked; where none has, nothing is pressed. Her
    model once named "Start game" here, and pressing what it named was her model acting for her hands."""
    from core.skills.screen_pursuit_what_a_control_led_to import noted

    layout = [{"text": t, "center_x": x, "center_y": y} for t, x, y in SETUP_PAGE]
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        layout[:] = [{"text": "Resign", "center_x": 0.6, "center_y": 0.5}]
        return True

    async def no_model(*_args, **_kwargs):
        raise AssertionError("her model is not asked which control to press")

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr(way_on, "_stands_out", lambda scores: None)
    monkeypatch.setattr("core.cognition.what_things_are.asked_patiently", no_model)
    keep: dict = {}
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert pressed == []
    # A press of hers on this page, another time: "Start game" brought a game of chess against Stockfish under way.
    noted("en-croissant", [t for t, _, _ in SETUP_PAGE], "Start game",
          ["a game of chess against Stockfish", "Resign", "Analyze"])
    keep["way_on_looked_at"] = -1e9
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert pressed == ["Start game"]


def test_where_the_way_on_does_not_answer_the_next_best_is_not_pressed(monkeypatch, screen):
    """LIVE 21 November 2026 "Play Chess" did not answer a press made as the screen was unlocked, and with it set aside
    "Puzzles: Train your chess skills" stood out and was pressed. The next best is another act, not a way on."""
    layout = [{"text": t, "center_x": x, "center_y": y} for t, x, y in START_PAGE]
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def a_press_that_does_nothing(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        return True

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(surface, "click_normalized", a_press_that_does_nothing)
    monkeypatch.setattr(way_on, "LOOKED_EVERY_S", 0.0)
    keep: dict = {}
    for _ in range(4):
        assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert pressed and all(text.startswith("Play") for text in pressed), pressed
    assert keep["ways_on_taken"].count(keep["ways_on_taken"][0]) == way_on.PRESSES_OF_A_WAY_ON


@pytest.mark.parametrize("comes_back", [True, False])
def test_a_press_refused_before_it_is_made_is_not_one_she_made(monkeypatch, screen, comes_back):
    """LIVE 19 December 2026 another application stood in front as she pressed "Start game". The press was refused, counted
    all the same, and the board behind the form was taken for a game she had begun."""
    front = ["another"]

    async def click(x, y, *, expect_app="", **_kwargs):
        if front[0] != expect_app:
            return False
        screen.append("pressed")
        return True

    async def brought_back(app):
        if comes_back:
            front[0] = app
        return comes_back

    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.skills.screen_pursuit_looking._bring_the_thing_back_to_the_front", brought_back)
    monkeypatch.setattr(way_on, "LOOKED_EVERY_S", 0.0)
    keep: dict = {}
    for _ in range(4):
        asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert bool(screen) == comes_back and bool(keep["ways_on_taken"]) == comes_back
    # One that cannot be made at all is not tried for ever.
    assert len(keep.get("ways_on_refused", [])) == (0 if comes_back else way_on.PRESSES_OF_A_WAY_ON)


def test_a_mixed_surface_uses_what_previously_worked_before_reopening_it(monkeypatch, screen):
    from core.skills.screen_pursuit_what_a_control_led_to import noted, transitions_known_here

    app, goal = "studio", "Publish the finished recording"
    before = ["New recording", "Audio devices", "Channel settings", "Send", "1", "2", "3", "4", "5", "6"]
    after = ["Recording published", "Open publication", "Edition number"]
    noted(app, before, "New recording", before)
    for _ in range(3):
        noted(app, before, "Send", after)
        noted(app, ["Home", "Open editor", "My recordings"], "Open editor", before)
    assert not transitions_known_here(app, ["Send", "Help", "Exit"])
    assert set(transitions_known_here(app, before)) == {"Send"}

    def reading(labels):
        return {"ok": True, "window_number": 7,
                "layout": [{"text": label, "x": 0.05 + i * 0.09, "y": 0.5} for i, label in enumerate(labels)]}

    current = reading(before)
    assert not way_on._a_surface_of_controls(current["layout"])
    pressed = []

    async def touch(region, *_args, **_kwargs):
        pressed.append(region["text"])
        current.update(reading(after if region["text"] == "Send" else before))
        return True

    async def read(*_args, **_kwargs):
        return current.copy()

    def meaning(texts):
        scores = {goal: 1.0, "New recording": 0.7, "Send": 0.3, "Recording published": 0.9}
        return [[score, (1 - score ** 2) ** 0.5] for score in (scores.get(word, 0.1) for word in texts)]

    monkeypatch.setattr(way_on, "_a_reading", read)
    monkeypatch.setattr(way_on, "_touch_control", touch)
    monkeypatch.setattr("core.language.what_she_is_asked_to_do.the_parts_that_ask_her", lambda said: [said])
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", meaning)
    keep = {"board_would_not_take": True, "board_kinds_unresolved": True, "ways_on_taken": ["New recording"],
            "last_control_transition": "Open editor"}
    assert asyncio.run(way_on.took_a_way_on(app, goal, keep, nothing_answered=True, seen=current))
    assert pressed == ["Send"]
    assert keep["surface_is_controls"]
    keep.update(board_kinds_unresolved=True, way_on_looked_at=-1e9)
    assert not asyncio.run(way_on.took_a_way_on(app, goal, keep, nothing_answered=True, seen=current))
    assert pressed == ["Send"]
    assert not keep["surface_is_controls"]


def test_a_retry_uses_the_matching_native_control_when_the_pointer_did_not_change_the_view(monkeypatch):
    from types import SimpleNamespace
    import sys

    from core.capabilities import window_server
    from core.skills import their_player

    receipt = []
    window = SimpleNamespace(number=7, owner="Example", pid=5, bounds=(32, 48, 800, 600))
    element = {"AXRole": "AXButton", "AXTitle": "Continue", "AXEnabled": True}

    def hit_test(pid, x, y, out):
        assert (pid, x, y) == (5, 432, 348)
        return 0, element

    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(
        AXUIElementCopyElementAtPosition=hit_test, AXUIElementCreateApplication=lambda pid: pid,
    ))
    monkeypatch.setattr(window_server, "window_of", lambda *args, **kwargs: window)
    monkeypatch.setattr(window_server, "front_owner", lambda: window.owner)
    monkeypatch.setattr(their_player, "_read", lambda node, name: node.get(name))
    monkeypatch.setattr(their_player, "press", lambda node: receipt.append("native") or True)

    async def pointer(*args, **kwargs):
        receipt.append("pointer")
        return True

    monkeypatch.setattr(surface, "click_normalized", pointer)
    region = {"x": 0.5, "y": 0.5, "text": "Continue"}
    reading = {"window_number": 7, "bounds": window.bounds}

    assert asyncio.run(way_on._touch_control(region, reading, "Example", retry=False))
    assert asyncio.run(way_on._touch_control(region, reading, "Example", retry=True))
    element["AXRole"] = "AXStaticText"
    assert asyncio.run(way_on._touch_control(region, reading, "Example", retry=True))
    assert receipt == ["pointer", "native", "pointer"]


def test_a_missing_read_after_a_press_cannot_verify_a_change(monkeypatch):
    async def touch(*args, **kwargs):
        return True

    async def lost_read(*args, **kwargs):
        return None

    monkeypatch.setattr(way_on, "_touch_control", touch)
    monkeypatch.setattr(way_on, "_a_reading", lost_read)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    region = {"x": 0.5, "y": 0.5, "text": "Continue"}

    assert not asyncio.run(way_on._pressed(region, [region], "Example", {}, {}, None, True))


def test_a_symbol_needs_a_native_button_before_it_is_offered_to_the_planner(monkeypatch):
    from core.skills import their_player

    start_tab = {"AXHelp": "Open a new tab"}
    monkeypatch.setattr(way_on, "_native_button_at", lambda _window, x, y: start_tab if x == 0.2 else None)
    monkeypatch.setattr(their_player, "_read", lambda node, name: node.get(name))
    layout = [
        {"text": "+", "center_x": 0.2, "center_y": 0.1},
        {"text": "×", "center_x": 0.5, "center_y": 0.4},
        {"text": "4", "center_x": 0.6, "center_y": 0.5},
        {"text": "Starting Position", "center_x": 0.7, "center_y": 0.5},
    ]
    way_on._name_native_buttons(object(), layout)
    assert [r["text"] for r in way_on._regions({"layout": layout})] == ["Open a new tab", "Starting Position"]
