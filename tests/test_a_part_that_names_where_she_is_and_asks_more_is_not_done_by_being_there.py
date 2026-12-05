"""A part of what she was asked that names the application she is in, and asks something done there, is not done by
her being in it.

LIVE 5 December 2026, 03:57 local: asked "Please start a fresh game of chess in En Croissant against Stockfish at its
highest strength, and play it through to the end", she reached En Croissant's New Game setup, White her and Black
Stockfish, with "Start game" under them. The first part named En Croissant, so it was set aside as done, and every
control was weighed against "play it through to the end" alone: she pressed "Unlimited", which was already chosen, and
then the window's own zoom button. The encoder here counts shared words, so the test is of the choosing, not of a
model.
"""
from __future__ import annotations

import asyncio
import re

import pytest

import core.skills.screen_pursuit as pursuit
import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_surface as surface
from core.language.what_she_is_asked_to_do import asks_only_to_be_in

ASKED = ("Please start a fresh game of chess in En Croissant against Stockfish at its highest strength, and play it "
         "through to the end.")

#: The New Game setup as it was on the screen at 03:58 (shares of the window).
SETUP = [
    ("New Game", 0.07, 0.045), ("White", 0.63, 0.10), ("Human", 0.59, 0.14), ("Engine", 0.69, 0.14),
    ("Aura", 0.54, 0.19), ("Time Settings", 0.63, 0.23), ("Time", 0.58, 0.26), ("Unlimited", 0.69, 0.26),
    ("Black", 0.87, 0.10), ("Human", 0.82, 0.14), ("Engine", 0.93, 0.14), ("Stockfish", 0.80, 0.19),
    ("Time Settings", 0.87, 0.23), ("Time", 0.82, 0.26), ("Unlimited", 0.92, 0.26), ("Depth", 0.79, 0.32),
    ("24", 0.89, 0.32), ("Engine Settings", 0.87, 0.36), ("Number of threads", 0.80, 0.40), ("1", 0.89, 0.40),
    ("2", 0.91, 0.40), ("4", 0.94, 0.40), ("8", 0.96, 0.40), ("Size of Hash", 0.79, 0.43),
    ("Start game", 0.75, 0.49), ("Starting Position", 0.58, 0.55),
]


@pytest.mark.parametrize("asked,name,only", [
    ("open En Croissant", "en-croissant", True),
    ("go to Safari", "Safari", True),
    ("can you bring up Spotify", "Spotify", True),
    ("start a fresh game of chess in En Croissant against Stockfish", "en-croissant", False),
    ("use Keynote to make a slide about cats", "Keynote", False),
    ("search Safari for the weather in Boston", "Safari", False),
    ("check my calendar in Google Calendar", "Google Calendar", False),
])
def test_being_in_it_is_all_that_is_asked_only_where_nothing_else_is_acted_on(asked, name, only) -> None:
    assert asks_only_to_be_in(asked, name) is only


def test_a_name_found_only_inside_another_word_or_nowhere_cannot_be_read() -> None:
    assert asks_only_to_be_in("play chess against Stockfish", "en-croissant") is None


def test_the_part_that_asks_for_a_new_game_is_still_to_do_where_she_is_in_the_application() -> None:
    """The choosing above was weighed against this list, and live it held only the second part."""
    acts = way_on._acts_still_to_do(ASKED, "en-croissant")
    assert len(acts) == 2 and "start a fresh game" in acts[0] and acts[1] == "play it through to the end", acts
    assert way_on._acts_still_to_do("Open En Croissant and play a game against Stockfish", "en-croissant") == [
        "play a game against Stockfish"]


def _words_in_common(texts):
    vocabulary = sorted({w for t in texts for w in re.findall(r"[a-z]+", t.lower())})
    return [[float(w in re.findall(r"[a-z]+", t.lower())) + 1e-3 for w in vocabulary] for t in texts]


@pytest.fixture
def setup_screen(monkeypatch):
    # Each label in a box of its own, as the window's own pixels read them: the setup's toggles and its button are drawn.
    layout = [{"text": t, "center_x": x, "center_y": y, "within": [x - 0.03, y - 0.012, x + 0.03, y + 0.012]}
              for t, x, y in SETUP]
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        return True

    async def no_window(_app):  # the real desktop is never read in a test
        return None

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(pursuit, "_tell", lambda line: None)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    return pressed


def test_at_a_game_set_up_and_not_started_she_presses_start_game(setup_screen) -> None:
    asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert setup_screen and setup_screen[-1] == "Start game", setup_screen
