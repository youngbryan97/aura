"""One thing done is read alike however a sentence puts it, and is read only where the sentence says it itself."""
from __future__ import annotations

import pytest

from core.language.english_grammar import parse
from core.language.what_a_word_names import comes_of_doing
from core.language.who_did_what import doings_in, said_by_itself

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("grammars_loaded")]


def said(sentence: str, verb: str) -> set[tuple[str, str]]:
    """Who the sentence itself says did ``verb``, and to what."""
    return {(by.text, to.text) for doing in doings_in(parse(sentence)) if doing.is_doing(verb) and said_by_itself(doing)
            for by in doing.words_for_who() for to in doing.words_for_what()}


@pytest.mark.parametrize("sentence", [
    "Picasso painted Guernica.",
    "Guernica was painted by Picasso in 1937.",
    "Guernica, painted by Picasso, hangs in Madrid.",
    "Picasso, who painted Guernica, was born in Malaga.",
    "It was painted for Picasso's friends, and Picasso painted Guernica in a month.",
    "Guernica is a painting by Picasso.",
    "Guernica, a painting by Picasso, hangs in Madrid.",
])
def test_the_same_doing_is_read_from_each_way_of_putting_it(sentence):
    assert ("Picasso", "Guernica") in said(sentence, "paint")


@pytest.mark.parametrize("sentence", [
    "Guernica painted Picasso.",                       # the same words with their parts the other way round
    "They say Picasso painted Guernica.",
    "Picasso never painted Guernica.",
    "Picasso may have painted Guernica.",
    "Picasso wanted to paint Guernica.",
    "If Picasso painted Guernica, it was in Paris.",
    "According to one story, Picasso painted Guernica.",
    "Did Picasso paint Guernica?",
    '"Picasso painted Guernica" is what the card says.',
    "Picasso photographed Guernica.",
])
def test_what_the_sentence_does_not_say_itself_is_not_read_from_it(sentence):
    assert ("Picasso", "Guernica") not in said(sentence, "paint")


def test_a_noun_goes_with_the_doing_it_comes_of_and_no_other():
    assert "who" in comes_of_doing("author", "write") and "what" in comes_of_doing("novel", "write")
    assert "what" in comes_of_doing("sculpture", "sculpt") and "itself" in comes_of_doing("discovery", "discover")
    for noun, verb in (("photograph", "paint"), ("dog", "write"), ("owner", "paint"), ("table", "write")):
        assert not comes_of_doing(noun, verb)
