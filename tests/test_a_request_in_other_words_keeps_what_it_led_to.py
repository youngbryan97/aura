"""What came of her choices in a situation is heard in situations like it, each as nearly as it is like this one
(core/cognition/a_decision_asked_of_her_mind.py), and where two controls mean what was asked as nearly as each other,
her sense of the words speaks for both (core/skills/screen_pursuit_a_way_on.py).

LIVE 5 December 2026 at En Croissant's start page she was asked "Please start a fresh game of chess in En Croissant
against Stockfish", a little differently worded from the request before. "Puzzles: Train your chess skills" and "Play
Chess: Play against an engine or a friend" both meant it 0.85 nearly. She had pressed "Play Chess" 27 times for "Play a
game against the other player" and 26 times it led on, but her memory was kept by the exact words of each request, and
the words spoke for "Puzzles" alone. She pressed it and spent five minutes in puzzle training.
"""
from __future__ import annotations

import asyncio
import re
import zlib

import numpy as np
import pytest

import core.cognition.a_decision_asked_of_her_mind as mind
from core.cognition.a_decision_asked_of_her_mind import Asked

pytestmark = pytest.mark.unit

PUZZLES = "Puzzles Train your chess skills Train"
PLAY = "Play Chess Play against an engine or a friend Play"
WAY_ON = "which control leads on to what was asked"


def _by_shared_words(texts):
    """A stand-in encoder: each text as the words it has, each word at a place of its own, so texts that share words
    are alike and every call reads into the same space."""
    out = []
    for text in texts:
        vector = [0.0] * 4096
        for word in set(re.findall(r"[a-z]+", text.lower())):
            vector[zlib.crc32(word.encode()) % 4096] = 1.0
        out.append(vector)
    return out


@pytest.fixture
def encoder(monkeypatch):
    from core.language import learned_matcher

    monkeypatch.setattr(mind, "_KEY_VECTORS", {})
    monkeypatch.setattr(learned_matcher, "embed_sentences", _by_shared_words)


def _asked(key, options=(PUZZLES, PLAY)):
    return Asked(kind=WAY_ON, options=tuple(options), key=key, asks_her_sources=False)


KEPT = {WAY_ON: {"situations": {
    "en-croissant|Play a game against the other player .": {PLAY: [26, 27], "Start game": [22, 23]},
    "en-croissant|Please start a fresh game of chess in En Croissant against Stockfish . You": {PLAY: [3, 9]},
    "a mail app|Send the draft to the team": {"Send": [4, 4]},
}}}


def test_what_an_option_came_to_in_a_like_situation_is_heard(encoder) -> None:
    nearby = mind._outcomes_nearby(
        _asked("en-croissant|Please start a fresh game of chess in En Croissant against Stockfish , and"), KEPT)
    assert set(nearby) == {PLAY}, "only options offered here, and only where they were tried"
    good, tried = nearby[PLAY]
    assert 0 < tried < 36 and good / tried > 0.5, "each situation counts by how like this one it is"
    answer = mind._what_came_of_it_in_situations_like_this(
        Asked(kind=WAY_ON, options=(PUZZLES, PLAY), outcomes_nearby=nearby))
    assert answer.favours[PLAY] > 0.0 and PUZZLES not in answer.favours


def test_a_situation_unlike_this_one_says_nothing_of_it(encoder) -> None:
    kept = {WAY_ON: {"situations": {"zzz|qqq": {PLAY: [0, 9]}}}}
    assert mind._outcomes_nearby(_asked("en-croissant|start a game"), kept) == {}


def test_the_situation_itself_is_left_to_her_memory_of_it(encoder) -> None:
    key = "en-croissant|Play a game against the other player ."
    nearby = mind._outcomes_nearby(_asked(key), KEPT)
    good, tried = nearby[PLAY]
    assert tried < 27 + 9, "the situation itself is counted by her memory of her own decisions, not twice"


def test_without_her_encoder_nothing_is_heard_from_like_situations(monkeypatch) -> None:
    from core.language import learned_matcher

    monkeypatch.setattr(mind, "_KEY_VECTORS", {})
    monkeypatch.setattr(learned_matcher, "embed_sentences", lambda texts: [])
    assert mind._outcomes_nearby(_asked("en-croissant|start a game of chess"), KEPT) == {}


def test_two_controls_meaning_it_as_nearly_are_both_spoken_for() -> None:
    from core.skills.screen_pursuit_a_way_on import _as_near_as_meant

    said = _as_near_as_meant(PUZZLES, {"middle": 0.55, "of": {PUZZLES: 0.852, PLAY: 0.849, "Import": 0.55,
                                                               "Analysis Board": 0.40}})
    assert said[PUZZLES] == 1.0 and said[PLAY] > 0.95
    assert said["Import"] == 0.0 and -1.0 <= said["Analysis Board"] < 0.0
    assert _as_near_as_meant(PUZZLES, None) == {PUZZLES: 1.0}
    assert _as_near_as_meant(PUZZLES, {"middle": 0.9, "of": {PUZZLES: 0.85}}) == {PUZZLES: 1.0}


def test_as_her_record_stood_her_whole_mind_takes_play_chess(encoder, monkeypatch) -> None:
    """Her record of 5 December, her faculties' standing on this kind as it was, and the words of that request."""
    import core.skills.screen_pursuit_a_way_on as way_on

    kept = {WAY_ON: {**KEPT[WAY_ON], "faculties": {"her sense of what the words mean": [54, 66],
                                                     "her memory of her own decisions": [50, 55]}}}
    monkeypatch.setattr(mind, "_kept", lambda: kept)
    meaning = {"middle": 0.55, "of": {PUZZLES: 0.852, PLAY: 0.849, "Analysis Board Analyze a game Open": 0.60}}
    texts = [PUZZLES, PLAY, "Analysis Board Analyze a game Open"]
    act = "Please start a fresh game of chess in En Croissant against Stockfish , and"
    heard = asyncio.run(way_on._which_leads_on("en-croissant", act, texts, PUZZLES, meaning))
    assert heard.chosen == PLAY
    # With the words speaking for the one they chose alone, as they did that morning, her memory of like situations
    # is heard and still does not carry it.
    alone = asyncio.run(way_on._which_leads_on("en-croissant", act, texts, PUZZLES))
    assert alone.chosen == PUZZLES and alone.standing[PLAY] > 0


def test_where_nothing_like_it_was_seen_the_words_still_choose(encoder, monkeypatch) -> None:
    import core.skills.screen_pursuit_a_way_on as way_on

    monkeypatch.setattr(mind, "_kept", lambda: {})
    meaning = {"middle": 0.3, "of": {"New Game": 0.8, "Moves": 0.35}}
    heard = asyncio.run(way_on._which_leads_on("An App", "start a new game", ["New Game", "Moves"], "New Game",
                                               meaning))
    assert heard.chosen == "New Game"


def test_her_key_vectors_are_held_once_each(monkeypatch) -> None:
    from core.language import learned_matcher

    seen: list[str] = []

    def counting(texts):
        seen.extend(texts)
        return _by_shared_words(texts)

    monkeypatch.setattr(mind, "_KEY_VECTORS", {})
    monkeypatch.setattr(learned_matcher, "embed_sentences", counting)
    key = "en-croissant|start a game of chess"
    mind._outcomes_nearby(_asked(key), KEPT)
    first = len(seen)
    mind._outcomes_nearby(_asked(key), KEPT)
    assert len(seen) == first
    vectors = mind._key_vectors([key])
    assert vectors is not None and np.isclose(np.linalg.norm(vectors[0]), 1.0)


def test_the_control_her_whole_mind_chose_is_the_one_pressed(monkeypatch) -> None:
    """Where her whole mind, asked which control leads on, chose another than the words did, that one is pressed: it
    was set aside, and nothing was pressed at all where nothing she had pressed there led toward what was asked."""
    from types import SimpleNamespace

    import core.skills.screen_pursuit as pursuit
    import core.skills.screen_pursuit_a_way_on as way_on
    import core.skills.screen_pursuit_surface as surface
    from tests.test_a_way_on_drawn_to_be_pressed_is_taken_before_words_set_among_others import (
        ASKED,
        _layout,
        _words_in_common,
    )

    layout = _layout(boxed=True)
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        layout[:] = [{"text": "Starting Position", "center_x": 0.63, "center_y": 0.55}]
        return True

    async def her_whole_mind(target_app, act, texts, meant, meaning=None, **_step):
        assert meant == "New Game" and meaning["of"][meant] == max(meaning["of"].values())
        return SimpleNamespace(chosen="Analyze", answers=[])

    async def no_window(_app):
        return None

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(pursuit, "_tell", lambda line: None)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _words_in_common)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    monkeypatch.setattr(way_on, "_which_leads_on", her_whole_mind)
    keep: dict = {}
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert pressed == ["Analyze"]
    assert keep["ways_on_heard"][-1][1] == "Analyze"
