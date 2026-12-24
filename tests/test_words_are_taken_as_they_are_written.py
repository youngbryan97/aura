"""Words put in order, turned round, counted and picked from by how they are written (core/cognition/what_is_asked_of_words.py)."""
from __future__ import annotations

import random

import pytest

from core.cognition.what_is_asked_of_words import asked_of_words

pytestmark = pytest.mark.usefixtures("grammars_loaded")

WORDS = """amber basket cobalt dune ember falcon gravel harbor igloo juniper kettle lantern meadow nectar orchid pebble quartz ribbon saddle timber
umbrella velvet walnut xylophone yonder zephyr ash bay cot den elm fig gum hut ivy jam""".split()


def answer(text: str) -> str | None:
    read = asked_of_words(text)
    return read.answers[0][1] if read is not None else None


@pytest.mark.parametrize(("asked", "key", "turned"), [
    ("Sort these words alphabetically: {}", str, False), ("Put the following words in alphabetical order: {}", str, False), ("Alphabetize this list: {}", str, False),
    ("Arrange the words in reverse alphabetical order: {}", str, True), ("List these names in order from Z to A: {}", str, True),
    ("Sort the following words in descending order.\nWords: {}", str, True), ("Sort the words from longest to shortest: {}", len, True), ("Order the words by length: {}", len, False),
])
@pytest.mark.parametrize("apart", [", ", " ", "\n"])
def test_words_are_put_in_the_order_that_is_named(asked, key, turned, apart):
    rng = random.Random(asked + apart)
    for _ in range(6):
        words = rng.sample(WORDS, rng.randint(2, 12))
        given = "\n" + apart.join(words) if apart == "\n" else apart.join(words)
        assert answer(asked.format(given)) == apart.join(sorted(words, key=key, reverse=turned)), words


def test_numbers_are_put_in_order_by_how_much_they_are():
    rng = random.Random(5)
    for _ in range(20):
        numbers = [str(one) for one in rng.sample(range(-60, 900), rng.randint(2, 9))]
        said = ", ".join(numbers)
        assert answer(f"Sort these numbers from smallest to largest: {said}") == ", ".join(sorted(numbers, key=int))
        assert answer(f"Put the numbers in descending order: {said}") == ", ".join(sorted(numbers, key=int, reverse=True))


def test_letters_are_counted_turned_round_and_picked_out():
    rng = random.Random(8)
    for word in rng.sample(WORDS, 24):
        letter = rng.choice(word)
        assert answer(f"How many {letter}'s are in {word}?") == f"{word.count(letter)}."
        assert answer(f"How many times does the letter {letter} appear in the word {word}?") == f"{word.count(letter)}."
        assert answer(f"How many letters are there in '{word}'?") == f"{len(word)}."
        assert answer(f"Spell {word} backwards.") == word[::-1]
        assert answer(f"What is the second letter of {word}?") == word[1]
        assert answer(f"What is the last letter of the word {word}?") == word[-1]


@pytest.mark.parametrize(("words", "expected"), [
    ("Which of these comes last in the alphabet: plum, kiwi, quince?", "quince"), ("Which word comes first alphabetically: plum, kiwi, or quince?", "kiwi"),
    ("What is the third word of 'the cat sat on the mat'?", "sat"), ("What is the 5th letter of the alphabet?", "e"), ("Reverse this list: a, b, c", "c, b, a"),
    ("Put New York, Oslo and Rome in alphabetical order", "New York, Oslo, Rome"), ("How many words are in 'a cat sat'?", "3."), ("How many vowels does 'education' have?", "5."),
    ("Sort these fractions from least to greatest: 1/2, 1/3, 3/4", "1/3, 1/2, 3/4"), ("How many z's are in banana?", "0."),
])
def test_other_ways_of_asking(words, expected):
    assert answer(words) == expected


@pytest.mark.parametrize("words", [
    "Order these rivers from shortest to longest: Nile, Amazon, Po", "Order these animals from smallest to largest: ant, elephant, dog", "Rank these cities by population: Oslo, Rome",
    "Sort these by price: apple, fig", "Sort the words alphabetically and remove duplicates: a, b, a", "Which comes first, the chicken or the egg?",
    "Which of these comes first: breakfast, lunch, dinner?", "Put the kettle, the pan and the pot in order", "What is the first word of the Bible?", "How many characters are in Hamlet?",
    "How many letters did she send in March?", "How many days are in February?", "What is the third planet of the system?", "What is the last name of the president?",
    "Reverse my decision", "Write 'cat' backwards twice", "How many vowels are in rhythm?", "How many letters are in the Bible?", "Spell cat.", "Don't sort these words: b, a",
    "Sort these words alphabetically, then count them: b, a", "What is the ninth letter of cat?",
])
def test_what_is_not_about_how_they_are_written_is_left_alone(words):
    assert answer(words) is None
