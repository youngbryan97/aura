"""Shared language is conditional on the speaker's own evidence."""
from __future__ import annotations

import pytest

from core.conversation.borrowed_meaning import borrowed_readings
from core.conversation.transcript_recall import PriorStatement
from core.conversational.dynamics import ConversationalDynamicsEngine


def read(*statements, cue="Oops, the dam again."):
    rows = [PriorStatement(str(i), "a", i, text) for i, text in enumerate(statements, 1)]
    return borrowed_readings(cue, list(reversed(rows)), before=100)


def test_a_reference_can_borrow_from_an_earlier_joke_without_making_similarity_transitive():
    first, = read(
        "We call “the queue” “the dam”.",
        "“the queue” is our inside joke for “the waterfall”.",
        "Think of “the waterfall” as “a river”.",
        "“a river” is like “a flood”.",
    )
    assert first["status"] == "candidate"
    assert [x["turn"] for x in first["links"]] == ["1", "2", "3"]
    assert first["links"][-1]["meaning"] == "a river"
    a, b = first["span"]
    assert "Oops, the dam again."[a:b] == first["mention"]


def test_incompatible_meanings_remain_open_until_explicitly_revised():
    meanings = ('When I say "the dam", I mean "the release".', 'By “the dam” I mean “the backlog”.')
    disputed, = read(*meanings)
    assert disputed["status"] == "disputed" and len(disputed["links"]) == 2
    revised, = read(*meanings, 'Correction: By "the dam", I mean "the deadline".')
    assert revised["status"] == "candidate"
    assert revised["links"][0]["revised"] and revised["links"][0]["turn"] == "3"
    cyclic, = read(meanings[0], 'We call "the dam" "the release".')
    assert cyclic["status"] == "cycle"


@pytest.mark.parametrize("statement", [
    'He said, “I call ‘the backlog’ ‘the dam’.”',
    'I call "the queue" "the dam". Just kidding.',
    'Suppose I call "the queue" "the dam".',
    'By "the dam" I mean "the queue',
    'By "the dam" I mean "the queue"?',
    'I call "the queue" "the dam".' + " " * 400,
])
def test_quoted_interlocutors_partial_and_hypothetical_definitions_supply_no_link(statement):
    assert not read(statement)


def test_reference_is_scoped_before_recall_and_recovered_after_reopening(tmp_path, monkeypatch):
    from core.conversation import persistence
    from core.conversation.our_shared_past import SharedPastScope, read_our_shared_past

    path = tmp_path / "turns.db"
    writer = persistence.ConversationPersistence(path)
    writer.record_exchange('We call “the review queue” “the dam”.', 'I call “other” “the dam”.',
                           session_id="a", principal_id="me", principal_surface="owner")
    writer.record_exchange('I call “unrelated” “the dam”.', "yes",
                           session_id="b", principal_id="me", principal_surface="owner")
    reader = persistence.ConversationPersistence(path)
    monkeypatch.setattr(persistence, "get_persistence", lambda: reader)
    cue = "the dam again..."
    recalled = read_our_shared_past(SharedPastScope("a", "me", "owner"), cue=cue)
    assert recalled.reference_candidates[0]["links"][0]["meaning"] == "the review queue"
    assert "Possible references" in recalled.transcript_evidence
    assert "unrelated" not in recalled.transcript_evidence and "other" not in recalled.transcript_evidence
    assert not read_our_shared_past(SharedPastScope("a", "different", "owner"), cue=cue).reference_candidates
    assert not read_our_shared_past(SharedPastScope("a", "me", "owner", admitted_at=1), cue=cue).reference_candidates


@pytest.mark.parametrize("message", ["Wait... I’m serious.", "1000", 'He asked “lol, bro, why?”', "Actually...", "!!!"])
def test_dynamics_does_not_invent_a_question_or_comic_invitation(message):
    state = ConversationalDynamicsEngine(scoped=True).update(message, "user", [])
    assert not state.escalation_invited and not state.conditional_relevance_open
    assert not state.humor_frame_active


def test_a_real_question_survives_its_quoted_operand():
    words = 'She asked “Why?”. What does “why” mean here?'
    state = ConversationalDynamicsEngine(scoped=True).update(words, "user", [])
    assert state.conditional_relevance_open and state.pending_question == words
