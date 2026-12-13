"""Whether a turn asks for something to go on, read from what its verb means and what it is said of
(core/language/what_she_is_asked_to_do.py, asks_to_go_on_with). Nothing here lists the verbs: WordNet has "keep", "go
on", "carry on" and "proceed" each share a sense with "continue", and "stop", "quit", "close" and "restart" share none."""
from __future__ import annotations

import pytest

from core.language import what_a_word_names as words
from core.language.what_she_is_asked_to_do import asks_to_go_on_with

pytestmark = pytest.mark.skipif(words._verbs() is None, reason="WordNet is not on this host")


@pytest.mark.parametrize("said, named", (
    ("I mean keep playing against Stockfish", ["stockfish"]),
    ("I mean, keep playing against Stockfish.", ["stockfish"]),
    ("Go on with the game against Stockfish", ["game", "stockfish"]),
    ("Please go on painting the fence", ["fence"]),
    ("Carry on with your essay", ["essay"]),
    ("Can you keep sorting the photos?", ["photos"]),
    ("Continue the essay please", ["essay"]),
    ("Resume your game", ["game"]),
    ("Proceed with the essay about ferns", ["essay", "ferns"]),
    ("Keep going", []),
))
def test_what_is_to_go_on_is_what_the_request_names(said, named):
    assert asks_to_go_on_with(said) == named


@pytest.mark.parametrize("said", (
    "Stop playing against Stockfish", "Close Stockfish", "Don't keep playing against Stockfish", "Restart the game",
    "Finish the essay", "Keep your voice down", "Keep the window open", "Keep a list of books", "Hold the game",
    "I keep playing against Stockfish", "Why do you keep playing against Stockfish?", "Did you keep sorting the photos?",
    "She said keep playing against Stockfish", "Keep sorting the photos and then delete the old ones",
))
def test_anything_else_is_not_a_request_to_go_on(said):
    assert asks_to_go_on_with(said) is None
