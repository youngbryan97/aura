"""A text that was asked for is the reply, unless the request puts it somewhere on this machine (core/language/where_it_is_put.py)."""
from __future__ import annotations

import types

import pytest

import core.runtime.desktop_objective_intent as desk
from core.language.where_it_is_put import put_in_one_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")

ABOUT_IT = [
    "Write a cover letter for a job application at a bakery.", "Write a blog post about Google's early years.", "Write a poem about a window.", "Create a document outline for a history essay.",
    "Write an essay on desktop publishing in the 1980s.", "Write a story about a man who opens a file and finds a secret.", "Write an ad for a new dating app.", "Write a review of the Notes app.",
    "Write a product description for a screen protector. Highlight at least two parts of it with asterisks.", "Compose a pitch on a new app. Wrap the whole of it in quotation marks.",
    "Can you write a poem about playing a lot of video games? Make it at least ten lines long.", "Write a letter to a hotel asking about its pages of rules, in all lowercase letters.",
]
PUT_THERE = [
    "Write a grocery list and save it to my Desktop.", "Write my shopping list into a text file called list.txt.", "Draft a cover letter in Google Docs.", "Write a limerick and paste it into the window I have open.",
    "Add a paragraph about safety to the document that is open on my screen.", "Open Notes and write a three-sentence note about rain.",
]


@pytest.fixture
def read_as_writing(monkeypatch):
    monkeypatch.setattr(desk, "asked_by", lambda message: types.SimpleNamespace(acts=True, effect="written", decision="act"))


@pytest.mark.parametrize("words", ABOUT_IT)
def test_writing_about_something_on_a_computer_is_not_screen_work(read_as_writing, words):
    assert desk.looks_like_desktop_objective(words) is False


@pytest.mark.parametrize("words", PUT_THERE)
def test_writing_that_is_put_on_the_machine_still_is(read_as_writing, words):
    assert desk.looks_like_desktop_objective(words) is True


def test_with_no_grammar_yet_nothing_is_ruled_out(monkeypatch, read_as_writing):
    monkeypatch.setattr("core.language.english_grammar.parse", lambda text: None)
    assert put_in_one_of("Write an ad for a new dating app.", {"app"}) is None
    assert desk._is_put_somewhere_here("Write an ad for a new dating app.") is True


@pytest.mark.parametrize(("words", "there"), [
    ("Write a haiku in TextEdit.", True), ("Put a poem in my drafts folder.", True), ("Write a comment on https://example.com/post/3.", True), ("Write a haiku about TextEdit.", False),
    ("Save a short story about a fox as fox.txt.", True), ("Write a comment on the page I have open in the folder.", True), ("Write a haiku in Portuguese.", False), ("Write a haiku on a folder.", False), ("Write a haiku on my desktop.", True),
])
def test_the_place_is_told_from_the_topic(words, there):
    assert put_in_one_of(words, {"textedit", "folder", "desktop"}) is there
