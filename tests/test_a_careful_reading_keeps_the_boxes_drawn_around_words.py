"""The careful reading of a window keeps the box drawn around each run of words, so the heading of a panel under a card is
not read as part of the card.

LIVE 5 December 2026 at En Croissant's start page the window's own pixels were read with no boxes. "Recent Files", the
heading of the panel under the "Play Chess" card, was near enough to the card's "Play" button to be joined to it, the
card said four things where a card says at most three, and it was no longer weighed as a thing to press. She pressed
"Train" on the "Puzzles" card for "play a game of chess against Stockfish".
"""
from __future__ import annotations

import asyncio
import types

import numpy as np

import core.skills.screen_pursuit_a_way_on as way_on

WIDE, TALL = 1400, 900
BACK, CARD, BUTTON, PANEL = (30, 30, 30), (55, 55, 55), (90, 70, 50), (50, 50, 50)


def _start_page() -> np.ndarray:
    """Two cards, each with its button, and a panel under them, drawn as En Croissant draws its start page."""
    picture = np.zeros((TALL, WIDE, 4), np.uint8)
    picture[:, :, :3] = BACK
    picture[:, :, 3] = 255

    def fill(left, top, right, bottom, colour):
        picture[int(top * TALL):int(bottom * TALL), int(left * WIDE):int(right * WIDE), :3] = colour

    for left in (0.03, 0.23):
        fill(left, 0.08, left + 0.18, 0.28, CARD)
        fill(left + 0.01, 0.23, left + 0.17, 0.26, BUTTON)
    fill(0.03, 0.30, 0.97, 0.55, PANEL)
    return picture


#: Where the words are read, in pixels, as the reader gives them.
WORDS = [
    ("Play Chess", 0.12, 0.15), ("Play against an engine or a friend", 0.12, 0.17), ("Play", 0.12, 0.245),
    ("Puzzles", 0.32, 0.15), ("Train your chess skills", 0.32, 0.17), ("Train", 0.32, 0.245),
    ("Recent Files", 0.073, 0.31 + 0.02),
]


def _read_this(monkeypatch, picture):
    window = types.SimpleNamespace(bounds=(0, 0, WIDE, TALL), number=7, pid=1, owner="en-croissant")
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda app, **_k: window)

    async def pixels_of(_window):
        return picture

    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", pixels_of)
    monkeypatch.setattr("core.perception.what_the_pixels_show.recognize_text", lambda _image: [
        {"text": text, "center_x": x * WIDE, "center_y": y * TALL} for text, x, y in WORDS])
    monkeypatch.setattr(way_on, "_name_native_buttons", lambda _window, _layout: None)


def test_the_heading_of_the_panel_under_a_card_is_not_part_of_the_card(monkeypatch) -> None:
    _read_this(monkeypatch, _start_page())
    reading = asyncio.run(way_on._its_own_pixels_read("en-croissant"))
    controls = [[r["text"] for r in control] for control in way_on._controls(way_on._regions(reading))]
    assert ["Play Chess", "Play against an engine or a friend", "Play"] in controls
    assert ["Recent Files"] in controls


def test_each_card_is_a_box_of_its_own_to_press(monkeypatch) -> None:
    _read_this(monkeypatch, _start_page())
    reading = asyncio.run(way_on._its_own_pixels_read("en-croissant"))
    controls = way_on._controls(way_on._regions(reading))
    boxed = {" ".join(r["text"] for r in control) for control in controls if way_on._a_box_of_its_own(control, controls)}
    assert {"Play Chess Play against an engine or a friend Play", "Puzzles Train your chess skills Train"} <= boxed


def test_without_the_boxes_the_heading_was_joined_to_the_card(monkeypatch) -> None:
    """The defect itself, kept as it was: the same words with no boxes join the heading to the card."""
    _read_this(monkeypatch, _start_page())
    monkeypatch.setattr(way_on, "_boxed", lambda _pixels, _layout: None)
    reading = asyncio.run(way_on._its_own_pixels_read("en-croissant"))
    controls = [[r["text"] for r in control] for control in way_on._controls(way_on._regions(reading))]
    assert ["Play Chess", "Play against an engine or a friend", "Play", "Recent Files"] in controls
