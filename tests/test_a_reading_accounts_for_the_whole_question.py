"""What her exact arithmetic answers is the question that was asked, and all of it.

Measured 21 December 2026 on the 7,500 published problems of MATH's training set. Her exact forms answered 44 of them and
15 answers were wrong: each had read one piece of the question and passed over the rest. A computed answer outranks what
she worked out in words, so every one of them would have replaced a right answer or misled one.
"""
from __future__ import annotations

import pytest

from core.conversation.arithmetic_check import requested_arithmetic_result

LEFT_UNREAD = (
    "What is the perimeter of a 3 by 4 rectangle?",
    "How much fence do I need around a 3 by 4 rectangle?",
    "What is half the area of a 3 by 4 rectangle?",
    "What is twice the gcd of 12 and 18?",
    "Add 53.463 to 12.9873 and round to the nearest thousandth.",
    "What's 15% of 340 and what is that split three ways?",
    "What is 5 times 6, and tell me how your day was.",
    "Tell me the 10th fibonacci number and explain how you got it.",
    "What is the sum of the greatest common factor of 3 and 6 and the least common multiple of 3 and 6?",
    "Let $A$ be the greatest common factor and let $B$ be the least common multiple of 8, 12 and 24. What is the value of $A + B$?",
    r"Evaluate $\log_2 (4^2)$.",
    r"What is the value of $2^3\times3\times5^3\times7$?",
    "What is the smallest prime factor of 5 factorial?",
)

STILL_ANSWERED = (
    ("What is the area of a 3 by 4 rectangle?", 12),
    ("A rectangle is 3 by 4. What is its area?", 12),
    ("What is the greatest common factor of 30, 90 and 75?", 15),
    ("What is the least common multiple of 3, 4, 6 and 15?", 60),
    ("gcd of 1,200 and 900", 300),
    ("Hey Aura, can you multiply 7919 by 6421 for me?", 50_847_899),
    ("Aura, what is the gcd of 12 and 18?", 6),
    ("what is 7919 times 6421? just the number.", 50_847_899),
    ("What is the square root of 144? Give me the final number.", 12),
    ("I have a maths question for you. What is 5 factorial?", 120),
    ("What's 15% of 340?", 51),
)


@pytest.mark.parametrize("question", LEFT_UNREAD)
def test_a_question_read_in_part_is_left_open(question: str) -> None:
    assert requested_arithmetic_result(question) is None


@pytest.mark.parametrize(("question", "answer"), STILL_ANSWERED)
def test_a_question_read_whole_is_answered(question: str, answer: float) -> None:
    assert requested_arithmetic_result(question) == pytest.approx(answer)


@pytest.mark.parametrize(("question", "value"), [("Quick! (3 + 4) × 2 = ?", 14), ("Hello! What is 12 x 7?", 84)])
def test_a_word_called_out_before_the_question_is_no_part_of_it(question, value):
    from core.conversation.computable_math import complete_arithmetic_term

    assert complete_arithmetic_term(question)[1] == value


def test_a_noun_called_out_before_the_question_may_be_part_of_it():
    from core.conversation.computable_math import complete_arithmetic_term

    assert complete_arithmetic_term("Factorial! (3 + 4) × 2 = ?") is None


def test_a_verb_that_names_the_operation_written_asks_for_it():
    from core.conversation.computable_math import complete_arithmetic_term

    assert complete_arithmetic_term("Divide 1,000 ÷ 8")[1] == 125
    assert complete_arithmetic_term("Divide 6 + 3") is None
    assert complete_arithmetic_term("Divide 1,000 ÷ 8 + 2") is None
