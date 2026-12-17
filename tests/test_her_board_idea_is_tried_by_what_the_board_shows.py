"""An idea of hers about a kind on a board she has learned is tried by what the board shows after it (F26,
core/agency/trying_on_her_board.py). Her library tries an idea about what she knows; a board has no
library, so what it held as the idea was kept is kept with it, and after she has played and kept the board again, the
idea is ranked against everything else the board could have shown and had not."""
from __future__ import annotations

import os
import random

import pytest

from core.agency import trying_on_her_board as on_her_board
from core.agency import what_she_imagines as imagining
from core.agency.what_she_imagines import Held, Imagined
from core.runtime import what_she_learned

RULES = {
    "rows": 8, "columns": 8,
    "seen": {
        "0": {"-1,0": {"offered": [1, 2, 3], "withheld": [], "took": 2}, "0,1": {"offered": [1], "withheld": [], "took": 0}},
        "1": {"-1,0": {"offered": [1], "withheld": [], "took": 0}},
    },
    "becomes": {"1": ["0"]},
    "passes": ["1"],
    "crosses": {"0": "1"},
}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    monkeypatch.setattr(imagining, "_WORLDS_READ", {})
    assert what_she_learned.remember("a board", {"rules": RULES})
    name = what_she_learned.named("a board")
    os.utime(tmp_path / f"{name}.json", (5_000.0, 5_000.0))
    return name, tmp_path


def _kept(board, *proposes):
    name, _ = board
    held = Held(imagining.worlds(()))
    spark = ("board", f"{name}/1")
    return {"spark": list(spark), "proposes": [list(link) for link in proposes],
            "then": on_her_board.board_then(held, spark)}


def _played_again(board, seen_of_kind_1):
    name, folder = board
    rules = {**RULES, "seen": {**RULES["seen"], "1": seen_of_kind_1}}
    assert what_she_learned.remember("a board", {"rules": rules})
    os.utime(folder / f"{name}.json", (6_000.0, 6_000.0))
    imagining._WORLDS_READ.clear()


def test_what_the_board_held_is_kept_with_an_idea_about_a_kind_on_it(board):
    name, _ = board
    held = Held(imagining.worlds(()))
    then = on_her_board.board_then(held, ("board", f"{name}/1"))
    assert then["at"] == 5_000.0
    assert [f"{name}/0", "steps", "0,1"] in then["seen"] and [f"{name}/1", "becomes", f"{name}/0"] in then["seen"]

    for seed in range(40):
        ideas = imagining.imagine(held, imagined := Imagined(), random.Random(seed), spark=("board", f"{name}/1"), room=8)
        if ideas:
            break
    assert ideas and all(kept["then"]["at"] == 5_000.0 for kept in imagined.ideas.values())


def test_nothing_is_known_until_the_board_is_kept_again(board):
    kept = _kept(board, ("steps", "0,1"))
    assert on_her_board.can_be_tried(kept, ())
    came = on_her_board.tried(kept, (), 1.0, random.Random(0), read_board=imagining._a_board)
    assert came == {"unknown": "her board has not been kept again since the idea"}


def test_a_step_the_board_then_shows_the_kind_take_is_borne_out(board):
    kept = _kept(board, ("steps", "0,1"))
    _played_again(board, {"-1,0": {"offered": [1], "withheld": [], "took": 0},
                          "0,1": {"offered": [1], "withheld": [], "took": 1}})
    came = on_her_board.tried(kept, (), 1.0, random.Random(0), read_board=imagining._a_board)
    assert came["borne out"] and came["rank"] == 1.0 and came["each"] == {"steps: 0,1": 1.0}


def test_a_step_never_shown_while_something_else_was_is_not_borne_out(board):
    kept = _kept(board, ("steps", "0,1"))
    _played_again(board, {"-1,0": {"offered": [1, 2], "withheld": [], "took": 0}})
    came = on_her_board.tried(kept, (), 1.0, random.Random(0), read_board=imagining._a_board)
    assert not came["borne out"] and came["rank"] < 0.5 and came["against"] > 1


def test_a_board_kept_again_in_a_time_not_to_be_read_is_not_read(board):
    name, folder = board
    kept = _kept(board, ("steps", "0,1"))
    _played_again(board, {"0,1": {"offered": [1], "withheld": [], "took": 1}})
    os.utime(folder / f"{name}.json", (6_500.0, 6_500.0))
    window = ((6_000.0, 7_000.0),)
    assert not on_her_board.can_be_tried(kept, window)
    assert on_her_board.tried(kept, window, 1.0, random.Random(0), read_board=imagining._a_board) == {
        "unknown": "her board was last kept in a time not to be read"}


def test_a_board_idea_is_offered_to_be_tried(board, monkeypatch):
    imagined = Imagined(times=1)
    kept = _kept(board, ("steps", "0,1"))
    imagined.ideas["an idea"] = {**kept, "ways": ["like it"], "reached": [1], "holds": 0.5, "chance": 0.1}
    monkeypatch.setattr(imagining, "load", lambda: imagined)
    monkeypatch.setattr(imagining, "_times", lambda: ())
    offered = {option.id for option in imagining.ideas_to_take_up()}
    assert "try:an idea" in offered


def test_her_ideas_about_a_board_are_measured_as_the_board_tries_them(board, monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[1] / "tools" / "measure_her_imagining.py"
    spec = importlib.util.spec_from_file_location("measure_her_imagining", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    held = Held(imagining.worlds(()))
    monkeypatch.setattr(imagining, "what_she_holds", lambda: SimpleNamespace(held=held, unread=set()))

    result = tool.measure_boards(0)
    assert result["boards"] == 1 and result["links"] == sum(len(e.links) for e in held.elements.values())
    ways = [label for label in result["ranks"] if label in imagining.WAYS]
    assert ways and all(f"at random, as many as {way}" in result["ranks"] and f"most common, as many as {way}"
                        in result["ranks"] for way in ways)
    assert all(0.0 <= row["mean rank"] <= 1.0 for row in result["ranks"].values())
