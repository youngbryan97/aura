"""What somebody says she feels is about her, and what they say they feel is about them."""

from __future__ import annotations

import pytest

from core.interiority.text_features import statistics
from core.interiority.what_a_turn_did import LABELS, TurnReading, read_turn
from core.language.what_is_said_of_you import said_of_you, without_what_is_said_of_you


@pytest.mark.parametrize(("message", "as_she_would_say_it"), [
    ("You seem tired.", "I seem tired"),
    ("You have just become very sad.", "I have just become very sad"),
    ("you're really into this", "I'm really into this"),
    ("You must be exhausted after all that", "I must be exhausted after all that"),
    ("I think you're angry with me", "I'm angry with you"),
    ("You're sad, aren't you?", "I'm sad"),
    ("You were scared last night", "I was scared last night"),
    ("You aren't well", "I am not well"),
    ("It seems you are upset", "I am upset"),
    ("I had a dreadful day, but you seem happy", "I seem happy"),
])
def test_a_state_she_is_said_to_be_in_is_given_as_she_would_say_it(message, as_she_would_say_it):
    assert [one.as_theirs for one in said_of_you(message)] == [as_she_would_say_it]


@pytest.mark.parametrize("message", [
    "Are you tired?",
    "Do you feel sad?",
    "If you are tired we can stop",
    "When you were sad I noticed",
    "Tell me if you're bored",
    "You can be happy with that",
    "You should be proud of yourself",
    "I want something to make you feel happy",
    "I have no idea why you are sad",
    "You make me happy",
    "I feel sad",
    "You two are funny",
    "Thank you",
    "",
])
def test_what_is_asked_supposed_allowed_or_done_is_not_said_to_be_so(message):
    assert said_of_you(message) == () and without_what_is_said_of_you(message) == message


def test_what_is_left_is_what_was_said_of_anything_else():
    assert without_what_is_said_of_you("You seem tired.") == ""
    assert without_what_is_said_of_you("You're a good friend, and I'm so sad today.").endswith("and I'm so sad today.")


class _Reader:
    """Reads sadness in anything with "sad" in it, and blame in anything with "useless"."""

    def feelings(self, text: str) -> dict[str, float]:
        found = dict.fromkeys(LABELS, 0.0)
        found["sadness"] = 0.8 if "sad" in text else 0.0
        found["annoyance"] = 0.7 if "useless" in text else 0.0
        return found


def _read(message: str) -> TurnReading:
    return read_turn(message, reader=_Reader(), embed=lambda text: text)


def test_a_state_she_is_said_to_be_in_is_not_news_of_the_one_who_says_it():
    reading = _read("You have just become very sad.")
    assert reading.their_own == 0.0 and reading.distress == 0.0 and reading.valence == 0.0


def test_a_state_of_their_own_still_is():
    reading = _read("I'm so sad today. What would you do?")
    assert reading.their_own == pytest.approx(-0.8) and reading.distress == pytest.approx(0.8)
    both = _read("You're a good friend, and I'm so sad today.")
    assert both.their_own == pytest.approx(-0.8)


def test_what_they_think_of_her_is_left_whole():
    """Blame has the shape of a state ("you're useless") and is a feeling of the one who says it."""
    reading = _read("You're useless.")
    assert reading.is_about_her and reading.aimed == pytest.approx(-0.7)


@pytest.mark.parametrize(("message", "speaks_to_her", "of_themselves", "of_us", "denies"), [
    ("You're useless.", True, False, False, False),
    ("I’m sure you’ll manage", True, True, False, False),
    ("We're late and I don't mind", False, True, True, True),
    ("They were ill", False, False, False, False),
    ("youre right, i cant", True, True, False, True),
])
def test_a_contraction_says_the_words_it_is_made_of(message, speaks_to_her, of_themselves, of_us, denies):
    counted = statistics(message)
    assert (counted.second_person_rate > 0, counted.first_singular_rate > 0, counted.first_plural_rate > 0,
            counted.negation_rate > 0) == (speaks_to_her, of_themselves, of_us, denies)
