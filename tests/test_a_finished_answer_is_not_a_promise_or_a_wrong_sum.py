"""Two checks on a finished answer, and the true lines they used to take for false ones.

21 December, practice run: a right answer about dates was held for repair because "2013-10-20 = 5 months" was read as a
subtraction, and its last line, a list of activities, was then taken out as work she had announced and not done.
"""
from __future__ import annotations

import pytest

pytest.importorskip("spacy")

from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.epistemics.acts_she_claims import _parser
from core.reasoning.symbolic_bridge import SymbolicBridge

if _parser() is None:  # pragma: no cover - a host with spaCy and no English model
    pytest.skip("no English parser on this host", allow_module_level=True)


@pytest.mark.parametrize("line", [
    "- 2015-03-14 → 2015-11-14 = 8 months",
    "From 3/14/2015 = 8 months to the reunion.",
    "- 10:41 AM + 1 hour = 11:41 AM",
    "- 10:41 AM + 19 minutes = 11:00 AM",
    "| 1 | 9,894 − 23 × 400 = 9,894 − 9,200 | 694 |",
    "250 716 × 3 = 752 148",
    "116 × 17 = 1 972",
    "$8 / 7 = 1$ with a remainder of 1.",
    "317923 / 55 = 5780.4...",
])
def test_a_true_line_is_not_called_a_wrong_sum(line):
    assert SymbolicBridge().check_arithmetic_claims(line) == []
    assert SymbolicBridge().repair_arithmetic_claims(line) == (line, [])


@pytest.mark.parametrize(("line", "right"), [
    ("17 * 3 = 41", 51), ("2013 - 10 - 20 = 5", 1983), ("12-5-3 = 5", 4), ("2 + 2 = 5: check it", 4),
    ("108737 * 1564 = 169,964,668", 170064668), ("9 / 2 = 5", 4.5), ("317923 / 55 = 5781.4", 317923 / 55),
    ("40 - 13-20 = 9", 7),
])
def test_a_wrong_sum_is_still_caught(line, right):
    errors = SymbolicBridge().check_arithmetic_claims(line)
    assert [error["correct"] for error in errors] == [pytest.approx(right)]


@pytest.mark.parametrize("line", [
    "The answer is: [fishing, hiking, hunting, vacationing]",
    "The activities before the cutoff are: [reading, swimming, vacationing]",
    "Subtracting 2: 4 − 2 = **2**",
    "Adding 42: 46 + 42 = **88**",
])
def test_the_answer_is_not_taken_out_as_a_promise(line):
    assert unbacked_work_claims(f"There were four to check.\n\n{line}") == ()


@pytest.mark.parametrize("line", [
    "Running the tests now.",
    "I'm running the tests now.",
    "I'm running the tests: all 12 pass.",
    "Running the benchmark: accuracy = 94%.",
    "Subtracting 2: 4 − 2 = 3",
    "I will send you the file tonight.",
])
def test_a_promise_is_still_a_promise(line):
    assert [claim.code for claim in unbacked_work_claims(f"There were four to check.\n\n{line}")] == ["unbacked_execution_promise"]
