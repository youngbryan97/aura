"""Numeric descriptions and named values keep their collection type."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question, expected", [
    ("Let $S$ be the set of positive integers less than 10. What is the sum of $S$?", "45"),
    ("Let $S$ be the set of positive multiples of 5 below 21. What is its sum?", "50"),
    ("Let $R$ be the set of real solutions of $x^2=9$. What is the product of $R$?", "-9"),
    ("Let $S$ be the set of positive integers less than 10. How many members are there in $S$?", "9"),
    ("Let $S$ be the set of positive divisors of 12. What is the cardinality of $S$?", "6"),
    (r"Let $S$ be the set of numbers $\{1,1,2,3\}$. What is the sum of $S$?", "6"),
    ("Let $L$ be the list $1,1,2,3$. What is the sum of $L$?", "7"),
    ("Let $L$ be the list $1,1,2,3$. What is the size of $L$?", "4"),
    ("Let $S$ be the collection of positive integers less than 10. What is the sum of $S$?", "45"),
    ("Let $U$ be the set of positive integers less than 8. Let $T$ be the set of multiples of 3 between 1 and 19. What is the difference between the sum of $U$ and the sum of $T$?", "-35"),
    ("Let $S$ be the set of positive integers less than 8. What is the product of the sum of $S$ and 2?", "56"),
])
def test_collection_scope_is_kept_through_replay(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_a_new_alias_and_bound_still_resolve_the_same_reading():
    rng = Random(875135)
    for name in "PQSTUVW":
        low, high = sorted(rng.sample(range(1, 33), 2))
        question = f"Let ${name}$ be the set of integers from {low} through {high}. What is the sum of ${name}$?"
        read = asked_in_numbers(words_of(question), question)
        assert read and come_to(read)[0] == str(sum(range(low, high + 1)))


@pytest.mark.parametrize("question", [
    "Let $S$ be the set of positive integers less than 8. What is $S-S+2$?",
    "Let $S$ be the set of positive integers less than 8. Let $S=5$. Find $S$.",
    "Let $S$ be the set of positive integers less than 8. What is the square of $S$?",
    "Let $S$ be the set of positive integers less than 8. What is the sum of $S$ and 5?",
    "Let $S$ be the set of positive multiples of 5 less than 21. What is the sum of $S$?",
    "Let $S$ be the set of positive integers. What is the cardinality of $S$?",
    "Let $S$ be the set of positive integers less than 8. What is the sum of $T$?",
    "Let $S$ be the set of positive integers less than 8. Find the sum of $S$ and message it.",
])
def test_open_or_conflicting_types_cannot_produce_a_number(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)
