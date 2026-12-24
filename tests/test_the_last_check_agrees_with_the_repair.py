"""A corrected answer that the repair called clean is not refused by the last check for the one thing the repair knew to pass over."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import assess_user_facing_reply
from interface.routes.chat import _requested_output_contract_result

ASKED = "Compare a fountain pen with a ballpoint and recommend one for a student, in exactly two sentences."
PLAIN = ("A fountain pen glides and needs filling, and a ballpoint presses harder and never leaks in a bag. "
         "A student is better off with the ballpoint, which works on any paper and costs next to nothing to lose.")


def test_an_answer_in_plain_words_passes():
    trace: dict = {}
    assert assess_user_facing_reply(ASKED, PLAIN).reasons == ("missing_requested_objective_facets",)
    assert _requested_output_contract_result(trace, user_message=ASKED, reply_text=PLAIN) == (PLAIN, True)
    assert trace["final_requested_output_contract_satisfied"] is True


@pytest.mark.parametrize("short", [
    "A fountain pen glides and needs filling, and a ballpoint presses harder and never leaks in a bag.",
    PLAIN + " It is also easy to find.",
    "Pens differ. Choose one.",
])
def test_an_answer_that_misses_the_count_or_says_too_little_does_not(short):
    trace: dict = {}
    _reply, kept = _requested_output_contract_result(trace, user_message=ASKED, reply_text=short)
    assert not kept and trace["final_requested_output_contract_reasons"]
