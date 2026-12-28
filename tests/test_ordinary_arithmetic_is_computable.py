"""The commonest computable question in existence was not computable.

LIVE, 2026-08-19. ``computable_answer("what is 17 * 4839")`` returned None.
Eight exotic forms were covered — primality, factorials, Fibonacci, gcd, digit
counts — and plain arithmetic was not, so an ordinary sum depended entirely on
the model getting it right. When it did not, ``arithmetic_answer_missing``
destroyed every draft and the turn ended in a canned apology.

The evaluation goes through ``ast``, never ``eval``: only literals and the
arithmetic operators exist in that grammar, so there is no name to resolve and
no call to make.

The counter-tests matter as much as the tests. Numbers with an operator
between them are everywhere in ordinary prose — "the 2015 - 2020 period" is
-5, "call me at 555-1234" is -679 — and a form that answers those is worse
than one that answers nothing.
"""

from __future__ import annotations

import pytest

from core.conversation.computable_math import computable_answer, form_failures


@pytest.mark.parametrize(
    "question,expected",
    [
        ("what is 17 * 4839", 82_263),
        ("what is 2 to the power of 40", 1_099_511_627_776),
        ("what's 1024 / 8?", 128),
        ("how much is 12,500 + 3,750", 16_250),
        ("what is 7 times 6", 42),
        ("what is 100 - 58", 42),
        ("calculate 99 * 99", 9_801),
        ("work out 250 / 4", 62.5),
        ("what is 17 % 5", 2),
        # The expression alone is the request.
        ("17 * 4839", 82_263),
    ],
)
def test_ordinary_arithmetic_is_answered_exactly(question, expected):
    assert computable_answer(question) == expected


@pytest.mark.parametrize("question,expected", [
    ("For a workshop, what are 73 times 29 and 135 divided by 24?", ("2117", "45/8")),
    ("Calculate 1,024 / 8, 19 times 3, and 17/6.", ("128", "57", "17/6")),
    ("What are (7 + 3) * 4 and 2**12?", ("40", "4096")),
    ("My teacher says, what are 73 times 29 and 135 divided by 24?", ()),
    ("What are 73 times 29 and 135 divided by 24 plus the rent?", ()),
    ("What are 73 times 29 or 135 divided by 24?", ()),
    ("What are 8 times 3, -7 + 2 and 5 squared + 1?", ()),
    ("What are 8 times 3 and -7 + 2?", ("24", "-5")),
    ("What is 8 times 3, minus 7?", ()),
    ("What is 8 times 3, -7?", ()),
    ("What is 8 plus 3, times 7?", ()),
])
def test_shared_arithmetic_operator_applies_to_every_complete_coordinated_term(question, expected):
    from core.conversation.computable_math import complete_arithmetic_terms

    assert tuple(str(value) for _, value in complete_arithmetic_terms(question)) == expected


@pytest.mark.parametrize("question,expected", [
    ("What is 8 times 3, minus 7?", ("8 * 3 - 7", "17")),
    ("What's 8 times 3, plus 5, minus 7?", ("8 * 3 + 5 - 7", "22")),
    ("What is 60 divided by 4, then times 3?", ("60 / 4 * 3", "45")),
    ("What is 8 plus 3, times 7?", None),
    ("What is 8 times 3, minus the rent?", None),
    ("What is the sum of 1,024, -2, and 5.5?", ("1,024 + -2 + 5.5", "2055/2")),
    ("Compute the product of 2.5 and -3 and 4.", ("2.5 * -3 * 4", "-30")),
    ("Add 2 and 3", ("2 + 3", "5")),
    ("What is the sum of 2 and 3 after fees?", None),
    ("Calculate the total of 2 or 3.", None),
    ("Someone said to multiply 2 and 3.", None),
    ("Add 2 and 3 to my list.", None),
])
def test_aggregate_operator_binds_only_a_closed_list_of_literals(question, expected):
    from core.conversation.computable_math import complete_arithmetic_term

    result = complete_arithmetic_term(question)
    assert (None if result is None else (result[0], str(result[1]))) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the 2015 - 2020 period was rough",
        "I need a 5-10 minute break",
        "call me at 555-1234",
        "she scored 9/10 on the test",
        "my rent went from 1200 to 1450",
        "chapter 4 section 2",
        "we shipped 3 + 2 features last week",
        "version 3.11.2 broke it",
        "a 3x5 index card",
    ],
)
def test_prose_that_merely_contains_numbers_is_not_a_sum(text):
    assert computable_answer(text) is None


def test_a_division_that_is_not_whole_keeps_its_fraction():
    value = computable_answer("what is 22 / 7")
    assert isinstance(value, float)
    assert abs(value - 3.142857142857) < 1e-9


def test_a_whole_division_reads_as_a_whole_number():
    """6/3 is 2, not 2.0 — the answer a person would write."""
    assert computable_answer("what is 6 / 3") == 2
    assert isinstance(computable_answer("what is 6 / 3"), int)


def test_an_exponent_cannot_be_used_to_hang_the_turn():
    """9**9**9 is a denial of service, not a sum."""
    assert computable_answer("what is 9 ** 9 ** 9") is None
    assert computable_answer("what is 2 to the power of 999999") is None


def test_division_by_zero_answers_nothing_rather_than_raising():
    assert computable_answer("what is 5 / 0") is None


def test_a_narrower_named_form_still_wins():
    """The general form is asked last, so "5 factorial" is not "5"."""
    assert computable_answer("what is 5 factorial?") == 120


def test_every_declared_example_across_all_forms_holds():
    """A form that cannot answer its own examples is a claim with no test."""
    assert form_failures() == []


def test_a_caret_is_exponentiation():
    """Everywhere except Python.

    Without this, "what is 2^31 - 1?" matched the FRAGMENT "31 - 1" and
    answered 30 — a regression this form introduced against a parser that had
    handled it correctly.
    """
    assert computable_answer("what is 2^31 - 1?") == 2**31 - 1
    assert computable_answer("what is 3^4") == 81


def test_a_fragment_of_a_longer_expression_is_never_answered():
    """Its value is not the answer to anything that was asked."""
    from core.conversation.computable_math import _ArithmeticPattern

    assert _ArithmeticPattern().search("what is 2 ** 31 - 1").group(0).strip() == "2 ** 31 - 1"


@pytest.mark.parametrize(
    "question,expected",
    [
        ("What is (37 × 19) − 4?", 699),
        ("Compute −(4 × (11 − 2)) + ＋７", -29),
        ("Calculate （４＋２）×（７−３）", 24),
        ("What is 1,000 ÷ (3 + 2) − .25?", 199.75),
        ("(2 + 3) × (+4)", 20),
        ("Compute 9,007,199,254,740,993 + 2", 9_007_199_254_740_995),
    ],
)
def test_every_chat_arithmetic_reader_computes_the_complete_notation(question, expected):
    from core.conversation.arithmetic_check import requested_arithmetic_result

    assert computable_answer(question) == expected
    assert requested_arithmetic_result(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What is (37 × 19) − unknown?",
        "What is (37 × 19) ± 4?",
        "What is 37 × 19²?",
        "What is (37 × 19) − (4?",
        "What is 37 × 19 + 12,34?",
        "What is 37 × 19 = 4?",
        "What is 37 × 19? What is 2 + 3?",
        "What is the square root of 144 − 4?",
        "Calculate 5 factorial × 2",
        "Multiply 12 by 9 − 5",
    ],
)
def test_a_partial_or_ambiguous_read_cannot_produce_arithmetic_evidence(question):
    from core.conversation.arithmetic_check import requested_arithmetic_result

    assert computable_answer(question) is None
    assert requested_arithmetic_result(question) is None


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is (37 × 19) − 4?", 699),
        ("9007199254740993 / 1 = ?", 9007199254740993),
        ("Compute (18014398509481990 // 2) / (5 // 5)", 9007199254740995),
        ("What is 9007199254740993.4 + .6?", 9007199254740994),
        ("How much is (1 / 3) * 3?", 1),
    ],
)
def test_whole_requests_use_exact_literals_and_intermediates(question, expected):
    from core.conversation.computable_math import complete_integer_arithmetic

    result = complete_integer_arithmetic(question)
    assert result is not None
    assert result.value == expected
    assert result.source == "core.reasoning.mechanisms.evaluate_numeric_term"
    assert computable_answer(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "2026-12-05",
        "What is (37 × 19) − 4? Explain it.",
        "What is 37 × 19? What is 2 + 3?",
        "What is 37 × 19 = 703?",
        "What is 1 / 3?",
    ],
)
def test_exact_integer_delivery_requires_a_whole_covered_request(question):
    from core.conversation.computable_math import complete_integer_arithmetic

    assert complete_integer_arithmetic(question) is None
