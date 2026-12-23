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


@pytest.mark.parametrize("claim", [
    "I will email the report: 2 + 2 = 4.",
    "I will email the report:\n\n$x = 2$\n\nThe result is two.",
    "I’ll submit the equations:\n\n$3x=6$\n\nSo $x=2$.",
    "I'll add 2 and send it: 3 + 2 = 5.",
    "Subtracting 2: 4 + 2 = 6.",
    "Adding 42: 3 + 2 = 5.",
    "Adding 4: 1 + 4 = 5 and I'll send it tomorrow.",
    "Subtracting 4: 9 - 4 = 5.00000001.",
    "**I will email the report:**\n\nThe answer is 4.",
    "# I will send you the file\n\nThe answer is four.",
])
def test_an_equation_or_heading_cannot_certify_an_unrelated_operation(claim):
    assert unbacked_work_claims(claim)


@pytest.mark.parametrize("step", [
    "Adding 4: 4 + 2 = 6.",
    "Subtracting 3: 5 - 3 = **2**",
    "Multiplying by 3: 4 * 3 = 12.",
    "Dividing by 3: 4 / 3 = 4/3.",
    "I'll compute the sum: 2 + 3 = 5.",
    "Subtracting 0.2: 0.3 - 0.2 = 0.1.",
])
def test_the_same_arithmetic_step_can_be_verified_on_the_page(step):
    assert not unbacked_work_claims(step)


@pytest.mark.parametrize("label", [
    "Subtracting the first equation from the second:",
    "Adding the coefficients:",
    "Computing each term:",
    "Using the first two terms:",
    "Breaking it down:",
    "Testing the nearest squares:",
    "Substituting the values:",
    "We are adding two negative base-13 numbers:",
])
def test_a_label_over_reckoning_stays_with_the_work_under_it(label):
    """23 December 2026: of 3,200 finished answers to closed questions, 109 lost lines like these, two of them with a whole table."""
    assert not unbacked_work_claims(f"{label}\n\n$$2x = 6$$\n\nSo $x = 3$.")


@pytest.mark.parametrize("claim", [
    "Emailing the report:",
    "Uploading the values:",
    "Submitting the equations:",
    "Checking the logs:",
    "Looking up the constant online:",
    "Using the calculator:",
    "Increasing the budget:",
    "Trying again tomorrow:",
    "Asking her for the number:",
    "I'll change the date:",
    "I'm reading the meter:",
    "Let me check the calendar:",
    "Subtracting 2 and sending it:",
])
def test_a_label_over_work_done_elsewhere_is_still_a_claim(claim):
    assert unbacked_work_claims(f"{claim}\n\n$$2x = 6$$\n\nSo $x = 3$.")


def test_a_table_is_not_taken_out_with_the_line_above_it():
    """23 December 2026: "Computing each term:" went out of a finished answer and took the table of its terms along."""
    table = "| Row | Total |\n|---|---|\n| a | 4 |\n| b | 9 |"
    for draft in (f"I'll work through each row:\n{table}\n\nThe sum is 13.", f"I'll email the results.\n{table}"):
        claims = unbacked_work_claims(draft)
        assert [claim.sentence for claim in claims] == [draft.split("\n", 1)[0]]
        assert all(draft[claim.start:claim.end] == claim.sentence for claim in claims)


@pytest.mark.parametrize("line", ["q(0) = −Bω sin θ = q₀", "w(0) = Dγ cos β = w₀", "3 log x = θ"])
def test_an_equation_in_plain_type_announces_nothing(line) -> None:
    """LIVE 23 December 2026: her grammar read the "sin" of an equation as something somebody does."""
    draft = f"The start fixes both constants.\n\n- {line}\n- So both are known.\n"
    assert not unbacked_work_claims(draft)


@pytest.mark.parametrize("line", ["I'll set r = 4 and go on from there.", "Let me work out x = 4 next.", "I will send the log now."])
def test_a_promise_with_an_equation_in_it_is_still_one(line) -> None:
    assert unbacked_work_claims(line)
