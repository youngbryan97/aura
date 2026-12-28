"""Coordinated heads must share their objects through the full mathematical turn."""
import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("premise", [
    "Two positive numbers have a sum of 13 and a product of 40.",
    "The product and sum of two numbers are 40 and 13, respectively.",
    "The sum of two positive integers is 13. Their product is 40.",
    "The sum and the product of $r$ and $s$ are 13 and 40 respectively.",
    "If the sum of $a$ and $b$ is 13 and their product is 40,",
])
def test_preserve_referents_across_different_grammatical_roles(premise):
    text = premise + " what is the sum of their squares?"
    reading = asked_in_numbers(words_of(text), text)
    assert reading
    for way in reading.ways:
        assert len(way.relations) == 2
        owners = way.asked[1].free_symbols
        assert len(owners) == 2
        assert all(relation.free_symbols == owners for relation in way.relations)
    assert come_to(reading)[0] == "89"


@pytest.mark.parametrize("text, expected", [
    ("Two positive numbers have a mean of 5 and a product of 16. What is the smaller number?", "2"),
    ("The sum of $p$ and $q$ is 11. Their product is 30. What is the sum of their reciprocals?", r"\frac{11}{30}"),
    ("Two positive integers have a product of 63 and a sum of 16. Find the sum of their cubes.", "1072"),
    ("The sum and product of two numbers are 40 and 13, respectively. What is the sum of their squares?", "1574"),
    ("The product and sum of $u$ and $v$ are 21 and 10, respectively. What is $u^2+v^2$?", "58"),
    ("The sum of two numbers is 5. Their product is 6. What is the sum of the squares of those two numbers?", "13"),
    ("What are the sum and product of 8 and 5?", "13, 40"),
    ("What is the difference between the sum and the product of 4 and 3?", "-5"),
    ("What is the difference between the product and the sum of 4 and 3?", "5"),
])
def test_transport_preserves_ownership_order_and_arity(text, expected):
    sent = read_mathematics(text)
    assert sent and binds_to_its_words(sent)
    assert work_out_mathematics(sent)[1] == expected


@pytest.mark.parametrize("text", [
    "Two numbers have a product of 56 and a sum of 15. What is their difference?",
    "The sum and product of two numbers are 13 and 40. What is the larger number?",
    "The sum and product of two numbers are 13 and 40 and 1, respectively. What is the larger number?",
    "The sum and product of two numbers are 13, respectively. What is the larger number?",
    "The sum and product of two positive numbers are 5 and 20, respectively. What is the sum of their squares?",
    "The sum of two positive integers is 7. Their product is 15. What is the sum of their squares?",
    "If the product of $x$ and $y$ is 0 and their sum is 9, what is the sum of their reciprocals?",
    "The sum of two numbers is 13. Their product is 40. What is the sum of its squares?",
    "The sum of two numbers is 13. Their product is 40. What is the sum of their square?",
    "Two numbers have a sum of 13 and no product of 40. What is the larger number?",
    "Two numbers have a sum of 13 and a product of 40. What is the sum of their cubes and send it to me?",
])
def test_ill_scoped_ambiguous_or_inconsistent_claims_are_not_answers(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or come_to(reading) is None


@pytest.mark.parametrize("expression", [
    "the reciprocal of the reciprocal of $t$",
    "the ratio of $t$ to $t$",
    "the ratio of $t$ to the ratio of $t$ to $t$",
    "$t$ divided by $t$",
])
def test_cancelled_divisor_must_be_defined_in_every_admissible_world(expression):
    for condition, expected in [("$t=0$", None), ("$t=0$ or $t=1$", None), ("$t=1$", "1")]:
        text = f"If {condition}, what is {expression}?"
        read = asked_in_numbers(words_of(text), text)
        result = read and come_to(read)
        assert (result and result[0]) == expected
