"""A finite envelope must follow from the stated set operations."""
import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.integer_region import IntegerBounds

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question,expected", [
    ("Let $A$ be the set of even integers. Let $B$ be the set of positive integers less than 10. What is the cardinality of the intersection of $A$ and $B$?", "4"),
    (r"Let $A$ be the set of positive integers less than 10. Let $B$ be the set of even integers. What is the sum of $A\setminus B$?", "25"),
    (r"Let $A$ be the set of all integers greater than or equal to 4. Let $B$ be the set of integers at most 9. What is the sum of $A\cap B$?", "39"),
    (r"Let $A$ be the set of even integers at least 100. Let $B$ be the set of odd integers at most 120. What is the sum of $A\cap B$?", "0"),
    (r"Let $A$ be the set of positive multiples of 3. Let $B$ be the set of positive multiples of 5. Let $C$ be the set of positive integers less than 31. What is the sum of $(A\cup B)\cap C$?", "225"),
    ("Let $A$ be the set of even integers. Let $B$ be the set of positive integers less than 10. What is the mean of the intersection of $A$ and $B$?", "5"),
    (r"Let $A$ be the set of even integers at least 4. Let $B$ be the set of integers at most 1000000000000. What is the cardinality of $A\cap B$?", "499999999999"),
])
def test_native_calculation_uses_only_the_envelope_proved_by_the_operands(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("query", [
    ("Let $A$ be the set of even integers. Let $B$ be the set of positive integers less than 10. What is the cardinality of the union of $A$ and $B$?"),
    (r"Let $A$ be the set of positive integers. Let $B$ be the set of positive integers less than 10. What is the cardinality of $A\setminus B$?"),
    (r"Let $A$ be the set of positive integers. Let $B$ be the set of even integers. What is the cardinality of $A\cap B$?"),
])
def test_an_unbounded_result_has_no_finite_count(query):
    read = asked_in_numbers(words_of(query), query)
    assert not read or not come_to(read)


def test_envelopes_keep_open_endpoints_through_composition():
    a, b = IntegerBounds(1), IntegerBounds(last=10)
    assert a.intersection(b) == IntegerBounds(1, 10)
    assert a.union_envelope(b) == IntegerBounds()
    assert IntegerBounds(0, -1).union_envelope(b) == b
    assert IntegerBounds(first=11).intersection(b).empty
