"""The order adjectives stand in, and words sorted by an alphabet somebody made up. The questions are made up here."""
from __future__ import annotations

import pytest

from core.cognition.what_is_asked_of_words import asked_of_stated_alphabet, asked_of_words
from core.cognition.words_in_their_order import asked_which_order


@pytest.mark.parametrize(("one", "other", "label"), [
    ("a wooden old small box", "a small old wooden box", "(B)"),
    ("a lovely tiny ancient grey Welsh stone hut", "an ancient lovely tiny Welsh grey stone hut", "(A)"),
])
def test_english_has_an_order_for_its_adjectives(one, other, label):
    assert asked_which_order(f"Which sentence has the correct adjective order:\nOptions:\n(A) {one}\n(B) {other}").answers[0][1].startswith(label)


def test_words_that_are_no_adjectives_have_no_order():
    assert asked_which_order("Which sentence has the correct adjective order:\nOptions:\n(A) a gleep frobbish box\n(B) a frobbish gleep box") is None


def _sorted(asked: str) -> str | None:
    read = asked_of_stated_alphabet(asked) or asked_of_words(asked)
    return read and read.answers[0][1]


def test_a_letter_that_changed_its_place_changes_the_order():
    told = "Consider a new alphabet whose letters have the same order as the English alphabet, except that {} Sort the following words with the new alphabet and separate them with commas: kite, ant, jug, zebra"
    assert _sorted(told.format("k is the first letter.")).replace(" ", "").rstrip(".") == "kite,ant,jug,zebra"
    assert _sorted(told.format("a and z are swapped.")).replace(" ", "").rstrip(".") == "zebra,jug,kite,ant"


def test_an_alphabet_that_is_not_understood_is_not_guessed():
    assert _sorted("Consider an alphabet that feels rather blue. Sort the following words with it: kite, ant, jug") is None
