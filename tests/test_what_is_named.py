"""What her library says of what a request names, looked up only for the words her reader has no meaning for."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.epistemics import what_her_record_refutes as refutes
from core.making import what_is_named as named


@pytest.fixture(autouse=True)
def _grammar():
    from core.language.english_grammar import LARGE, parse

    if parse("Make a game.", LARGE) is None:
        pytest.skip("no parse by the grammar of English here")


class _Library:
    """A library of articles by title; each opening is its text."""

    def __init__(self, articles: dict[str, str]):
        self.articles = articles
        self.asked: list[str] = []
        self.hits = {title: SimpleNamespace(doc_id=i, title=title) for i, title in enumerate(articles)}

    def by_title(self, title, **_):
        self.asked.append(title)
        return self.hits.get(title)

    def search_titles(self, name, limit=5, *, about=(), **_):
        self.asked.append(name)
        return [hit for title, hit in self.hits.items() if name.lower() in title.lower()][:limit]

    def body(self, doc_id, **_):
        return next(text for title, text in self.articles.items() if self.hits[title].doc_id == doc_id)


def _reader_spells_whole(*words: str):
    return lambda word: word in words


def test_a_word_her_reader_holds_is_not_looked_up(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", _reader_spells_whole("Make", "game", "cat", "rooftops"))
    library = _Library({"Cat": "The cat is a small domesticated carnivorous mammal."})
    assert named.what_is_named("Make a game where a cat runs along rooftops.", library=library) == []
    assert library.asked == [], "nothing was asked of her library"


def test_a_name_her_reader_reads_in_pieces_is_looked_up_and_its_opening_joins_the_request(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", _reader_spells_whole("Make", "me", "game"))
    library = _Library({"Halma": "Halma is a strategy board game invented in 1883. It is played on a board of 16 by 16 squares."})
    assert named.what_is_named("Make me a game of Halma.", library=library) == [
        ("Halma", "Halma is a strategy board game invented in 1883. It is played on a board of 16 by 16 squares.")]
    said = named.with_what_is_named("Make me a game of Halma.", library=library)
    assert said.startswith("Make me a game of Halma. Halma is a strategy board game")


def test_the_sense_taken_is_the_one_most_wholly_made_of_the_requests_own_words(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", _reader_spells_whole("Make", "game"))
    library = _Library({"Hangman (video game)": "Hangman is a 1980s video game.",
                        "Hangman (game)": "Hangman is a guessing game for two or more players.",
                        "Hangman": "Hangman may refer to: an executioner."})
    assert named.what_is_named("Make a game of Hangman.", library=library)[0][0] == "Hangman (game)"


def test_a_phrase_headed_by_a_word_her_reader_holds_is_looked_up_without_it(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", _reader_spells_whole("Make", "game"))
    library = _Library({"Kalah": "Kalah is a game in the mancala family."})
    assert named.what_is_named("Make a Kalah game.", library=library) == [("Kalah", "Kalah is a game in the mancala family.")]


def test_without_her_readers_spelling_nothing_is_looked_up(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", lambda _word: None)
    library = _Library({"Halma": "Halma is a strategy board game."})
    assert named.what_is_named("Make me a game of Halma.", library=library) == [] and library.asked == []


def test_a_library_that_fails_leaves_the_request_as_it_was_said(monkeypatch):
    monkeypatch.setattr(refutes, "spelled_whole", _reader_spells_whole("Make", "me", "game"))

    class _Broken:
        def by_title(self, *_a, **_k):
            raise OSError("the library is not there")

        search_titles = by_title

    assert named.with_what_is_named("Make me a game of Halma.", library=_Broken()) == "Make me a game of Halma."


def test_what_is_wanted_is_read_from_the_request_with_what_her_library_says(monkeypatch):
    from core.making import which_kit

    monkeypatch.setattr(named, "with_what_is_named", lambda asked, **_: asked + " Halma is a strategy board game.")
    read = []

    def follows(premise, hypotheses):
        read.append(premise)
        return [0.0] * len(hypotheses)

    monkeypatch.setattr(refutes, "how_far_each_follows", follows)
    which_kit.read_as_wanted("Make me a game of Halma.")
    assert read[0] == "Make me a game of Halma. Halma is a strategy board game."


def test_her_readers_spelling_tells_a_word_it_holds_from_one_it_reads_in_pieces(monkeypatch):
    monkeypatch.setitem(refutes._LOADED, "spell", lambda text: {" game": ["▁game"], " Halma": ["▁Hal", "ma"]}[text])
    assert refutes.spelled_whole("game") is True
    assert refutes.spelled_whole("Halma") is False
    assert refutes.spelled_whole("  ") is None
