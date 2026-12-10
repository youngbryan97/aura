"""What a program is, for whoever opens it, is what was asked for, read from the request's grammar and said back to whoever
asked (core/making/what_it_is.py); her model gives its name and nothing more.

LIVE 7 December 2026 her model called a hedgehog game her system made to be seen from above "A side-scrolling arcade game".
"""
from __future__ import annotations

import pytest

from core.making.what_it_is import LONGEST, what_it_is

pytest.importorskip("spacy")


@pytest.mark.parametrize(("asked", "it_is"), [
    # A command, a question put to her, and a request made in a sentence of its own.
    ("Make me a game where a little hedgehog runs through a garden collecting strawberries and dodging the slugs.",
     "A game where a little hedgehog runs through a garden collecting strawberries and dodging the slugs."),
    ("Could you please make me a pomodoro timer?", "A pomodoro timer."),
    ("Make me a little drawing app, please.", "A little drawing app."),
    ("Build me something to track my runs.", "Something to track your runs."),
    # The thing itself, said as a sentence.
    ("A hedgehog rolls downhill for apples.", "A hedgehog rolls downhill for apples."),
    # What its speaker wants, said back to them.
    ("I want a game where I'm a frog hopping between lily pads.", "A game where you're a frog hopping between lily pads."),
    # Asked before a colon, and all it is to do after it.
    ("I keep losing track of which houseplants I've watered. Make me an app for it: each plant has a name and a room.",
     "An app for it: each plant has a name and a room."),
    ("Could you make me an app for my cycling: each ride with how far I went and the date?",
     "An app for your cycling: each ride with how far you went and the date."),
    # A first sentence that is talk, and a later one that asks.
    ("I am learning Spanish. Could you make me a little app for my vocabulary?", "A little app for your vocabulary."),
    ("Finish the failure companion (1d17719c).", "The failure companion (1d17719c)."),
    ("A little app for keeping track of the books I am reading.", "A little app for keeping track of the books you are reading."),
])
def test_what_it_is_is_what_was_asked_for(asked, it_is):
    assert what_it_is(asked) == it_is


def test_it_is_one_sentence_no_longer_than_a_page_says_and_nothing_is_said_of_nothing():
    long = "Make me a game where " + " and ".join(f"a fox jumps over log number {n}" for n in range(60)) + "."
    said = what_it_is(long)
    assert len(said) <= LONGEST and said.endswith(".") and said.startswith("A game where a fox")
    assert what_it_is("") == "" and what_it_is("   ") == ""
