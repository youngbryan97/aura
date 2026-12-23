"""A worked answer that stops before its result is carried on. LIVE 23 December 2026: so was a long reply about a fact, because
the question had asked for "the exact amount"; it was carried on twice and then withheld. Of 1,500 published solutions, each
with its answer in a box, 376 were held to have no answer."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import final_answer_missing

FACT = "What is the exact amount paid for the harbour crane?"
ABOUT_IT = (
    "I found three entries that touch on it.\n\n- The harbour's own entry lists its cranes and the years they stood.\n"
    "- The builder's entry names the buyer.\n- The town's entry has a paragraph on the quay.\n\nNone of them gives the sum, and I "
    "would rather say so than guess at it. The harbour board's accounts are the place to look.")
SUM = "A box has 4 red and 6 green pens. Two are drawn. Show the working, then give the exact probability that both match."
CASES = ("- Both red: the chance is 4/10 × 3/9 = 12/90.\n- Both green: the chance is 6/10 × 5/9 = 30/90.\n"
         "- These are the only two ways for a pair to match, and they never happen together.")


@pytest.mark.parametrize(("asked", "reply", "missing"), [
    (FACT, ABOUT_IT, False),
    (SUM, CASES, True),
    (SUM, CASES + "\n\n$\\boxed{\\frac{7}{15}}$", False),
    (SUM, CASES + "\n\nTherefore they match with probability 7/15.", False),
])
def test_only_a_sum_can_stop_before_its_result(asked, reply, missing) -> None:
    assert final_answer_missing(asked, reply) is missing
