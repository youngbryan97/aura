"""A way through an application by what its controls led to when she pressed them
(core/skills/screen_pursuit_what_a_control_led_to.py).

Bryan, 30 November 2026: at a game under way in En Croissant, pressing "Resign" would have let her start a new one, and
she went on trying a move on a board that took none. A control that has brought what was asked is pressed; failing
that, one that came when what was asked went away, since what came with a beginning is how it is ended. Her model is
never asked. The encoder here counts shared words, so the tests are of the choosing, not of a model.
"""
from __future__ import annotations

import asyncio
import re

import pytest

import core.skills.screen_pursuit as pursuit
import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_surface as surface
from core.skills.screen_pursuit_what_a_control_led_to import a_way_through, labels_to_weigh, noted

APP = "a board app"
SETUP = ["New Game", "White", "Black", "Time", "Start game"]
UNDER_WAY = ["Opponent", "Resign", "Analyze", "Engine Log"]
MEANS = {"Start game": 0.7, "New Game": 0.6, "Opponent": 0.3, "Resign": 0.1, "Analyze": 0.1, "Engine Log": 0.1,
         "White": 0.2, "Black": 0.2, "Time": 0.1, "Saved": 0.1}


def test_a_control_that_has_brought_what_was_asked_is_the_way_through() -> None:
    noted(APP, UNDER_WAY, "Resign", SETUP)
    assert a_way_through(APP, UNDER_WAY, MEANS)[0] == "Resign"
    assert "Start game" in labels_to_weigh(APP, UNDER_WAY)


def test_where_she_has_not_seen_the_way_a_control_that_came_when_what_was_asked_went_is_tried() -> None:
    # Pressing what starts it took it away and brought what belongs to the game under way.
    noted(APP, SETUP, "Start game", UNDER_WAY)
    found = a_way_through(APP, UNDER_WAY, MEANS)
    assert found is not None and found[0] in {"Opponent", "Resign", "Analyze", "Engine Log"}
    # Pressed, and it brought something else: it does not end what began, and the next is tried.
    noted(APP, UNDER_WAY, found[0], ["Saved"])
    second = a_way_through(APP, UNDER_WAY, MEANS)
    assert second is not None and second[0] != found[0]


def test_nothing_she_has_seen_says_a_way_where_what_was_asked_is_on_the_screen_already() -> None:
    noted(APP, SETUP, "Start game", UNDER_WAY)
    assert a_way_through(APP, SETUP, MEANS) is None
    assert a_way_through("an app never pressed", UNDER_WAY, MEANS) is None


def _words_in_common(texts):
    vocabulary = sorted({w for t in texts for w in re.findall(r"[a-z]+", t.lower())})
    return [[float(w in re.findall(r"[a-z]+", t.lower())) + 1e-3 for w in vocabulary] for t in texts]


@pytest.fixture
def a_game_under_way(monkeypatch):
    """A window showing a game under way, where pressing "Resign" brings back the setup with "Start game"."""
    places = {"BLACK Stockfish": (0.8, 0.1), "Resign": (0.7, 0.5), "Analyze": (0.8, 0.5), "Engine Log": (0.9, 0.5),
              "Moves": (0.8, 0.7), "Hungarian Opening": (0.7, 0.6)}
    layout = [{"text": t, "center_x": x, "center_y": y} for t, (x, y) in places.items()]
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        if pressed[-1] == "Resign":
            layout[:] = [{"text": t, "center_x": 0.6 + 0.05 * i, "center_y": 0.4} for i, t in enumerate(SETUP)]
        return True

    async def no_window(_app):
        return None

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(pursuit, "_tell", lambda line: None)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    assert not hasattr(way_on, "_her_understanding"), "her model does not name the control to press"
    return pressed


def test_at_a_game_under_way_she_ends_it_by_what_came_when_it_began_and_her_model_is_not_asked(
        a_game_under_way) -> None:
    pressed = a_game_under_way
    # Earlier she began a game here: "Start game" went, and these came with the game.
    noted("en-croissant", SETUP, "Start game", ["BLACK Stockfish", "Resign", "Analyze", "Engine Log", "Moves"])
    # And she has pressed these two at a game under way before; neither brought "Start game" back.
    noted("en-croissant", ["Resign", "Analyze", "Engine Log"], "Analyze", ["Analysis"])
    noted("en-croissant", ["Resign", "Analyze", "Engine Log"], "Engine Log", ["Log"])
    keep = {"ways_on_answered": ["BLACK Stockfish"]}
    asked = "Open En Croissant and play a game of chess against Stockfish."
    # What came with the game is tried a look at a time: one that changes nothing is spent, and the next is tried.
    for _look in range(3):
        keep["way_on_looked_at"] = -1e9
        if asyncio.run(way_on.took_a_way_on("en-croissant", asked, keep, nothing_answered=True)):
            break
    assert pressed[-1] == "Resign" and set(pressed) <= {"Resign", "Moves"}
    # The next time, she knows: pressing it brought back what starts a game.
    noted("en-croissant", ["BLACK Stockfish", "Resign", "Analyze", "Engine Log", "Moves"], "Resign", SETUP)
    found = a_way_through("en-croissant", ["BLACK Stockfish", "Resign", "Analyze", "Engine Log", "Moves"],
                          {"Start game": 0.7, "New Game": 0.6, "Resign": 0.1, "Moves": 0.1})
    assert found is not None and found[0] == "Resign" and "has brought" in found[1]



def test_route_chains_only_observed_surfaces_and_keeps_conflicts_open():
    from core.runtime.principal_context import relational_principal_scope
    from core.skills.screen_pursuit_what_a_control_led_to import routes_from

    app = "Example task client"
    library = ["Open", "Library", "Help"]
    index = ["Browse", "Index", "Help"]
    destination = ["Edit metadata", "Help"]
    unrelated = ["Open", "Personal archive", "Help"]

    with relational_principal_scope("owner"):
        noted(app, library, "Open", index)
        noted(app, index, "Browse", destination)
        assert routes_from(app, library, ())["Edit metadata"] == (2, {"Open"})
        assert a_way_through(app, library, {"Edit metadata": 1.0})[0] == "Open"
        assert not routes_from(app, unrelated, ())
        assert not routes_from(app, library, {"Open"})

        noted(app, library, "Open", unrelated)
        assert not routes_from(app, library, ())

    with relational_principal_scope("guest"):
        assert not routes_from(app, library, ())


def test_equally_short_paths_report_both_first_controls():
    from core.skills.screen_pursuit_what_a_control_led_to import routes_from

    start = ["First", "Second"]
    left, right, end = ["From left"], ["From right"], ["Finish"]
    noted(APP, start, "First", left)
    noted(APP, start, "Second", right)
    noted(APP, left, "From left", end)
    noted(APP, right, "From right", end)
    assert routes_from(APP, start, ())["Finish"] == (2, {"First", "Second"})
    assert a_way_through(APP, start, {"Finish": 1.0}) is None
