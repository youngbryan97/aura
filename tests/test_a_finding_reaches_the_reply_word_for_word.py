"""What her own parts find reaches the reply as they said it. The turn's record hides what looks like a phone or card
number, and until 23 December 2026 the reply was read back from that record."""

from __future__ import annotations

import pytest

from core.conversation.supporting_evidence import (
    checked_specialist_observations,
    complete_supported_reply,
    record_supporting_reply_evidence,
)
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.runtime.turn_outcome import TurnOutcome, bind_turn

ASKED = "What does it come to?"


def _found(said: str, scope: str = "Worked out twice."):
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="exact", turn_id=turn.turn_id) as custody:
        assert record_supporting_reply_evidence(ASKED, producer="her sums", source=ASKED.rstrip("?"), observed=said, scope=scope,
                                                evidence_roots=("a" * 64,), completes_clause=True)
        return complete_supported_reply(ASKED), checked_specialist_observations(), turn.receipts(), custody


@pytest.mark.parametrize("said", [
    "416.125", "2468.125 or 1000.500", "11100110011000101", "12345678901234", "He served 1914-1918.", "1234 5678",
])
def test_a_figure_that_looks_like_a_phone_or_card_number_is_said_as_it_is(said):
    reply, found, record, _custody = _found(said, scope=f"Checked against {said}")
    assert reply == f"{said}\n\nChecked against {said}"
    assert found[0]["observation"] == said
    kept = [row["payload"]["observation"] for row in record if row["kind"] == "supporting_reply_evidence"]
    assert kept and said not in kept[0] and "REDACTED" in kept[0]


def test_a_key_is_hidden_in_the_reply_as_well():
    key = "sk-" + "a1" * 15
    reply, found, record, _custody = _found(f"The setting is {key}.")
    assert key not in reply and key not in found[0]["observation"] and key not in str(record)
    assert "[REDACTED_API_KEY]" in reply


def test_nothing_of_it_is_left_when_the_turn_is_over():
    _reply, _found_there, _record, custody = _found("416.125")
    assert not custody._findings
