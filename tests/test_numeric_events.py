"""Arithmetic assertions bind results to the entire group and keep unrelated arguments separate."""
import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text, expected", [
    ("If two numbers sum to 15 and multiply to 44, what is the sum of their squares?", "137"),
    ("Two numbers total 15. Their product is 44. What is the sum of their squares?", "137"),
    ("Two positive integers add up to 19 and differ by 3. What is their product?", "88"),
    ("Two positive integers differ by 3 and add up to 19. What is their product?", "88"),
    ("Two integers differ by 5. The larger is twice the smaller. What is their sum?", "15"),
    ("Let $x$ be the larger of two positive numbers whose sum is 15 and product is 44. Find $x$.", "11"),
    ("Three integers average 11. What is their sum?", "33"),
    ("Two positive numbers average 11 and have a product of 120. What is their sum?", "22"),
    ("Two numbers tally to 18 and have a product of 65. What is the sum of their squares?", "194"),
    ("Two positive numbers have a sum of 15. One is twice the other. What is their product?", "50"),
    ("Two positive numbers have a sum of 15. One of them is four times the other. What is their product?", "36"),
    ("Two numbers total 15. One of the two numbers is twice the other. What is the sum of their squares?", "125"),
    ("Two numbers have a sum of 18. One is 4 more than the other. What is the larger?", "11"),
])
def test_result_survives_full_turn_replay(text, expected):
    request = read_mathematics(text)
    assert request and binds_to_its_words(request)
    assert work_out_mathematics(request)[1] == expected


@pytest.mark.parametrize("text", [
    "Two positive integers differ by $-3$ and have a sum of 19. What is their product?",
    "Two positive integers have a sum of 19 and multiply by 3. What is their product?",
    "Two numbers may total 15. What is their sum?",
    "Two integers add up to 12. They average 7. What is their sum?",
    "Two numbers add up to 15 and have something else. What is their sum?",
    "Three numbers differ by 3. What is their product?",
    "Two integers differ by 3 and add up to 19. What is their difference?",
    "Let $x,y$ be real numbers with sum 15. One is twice the other. Find $x$.",
    "Two numbers have a sum of 18. One is 4 more than the other. What is the other?",
    "Three numbers have a sum of 12. One is twice the other. What is their product?",
])
def test_operand_and_scope_mismatches_cannot_give_an_answer(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or come_to(reading) is None
