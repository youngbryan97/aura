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


@pytest.mark.parametrize("statement", [
    "When I say the dam, I mean the late build.",
    "By the dam I mean the late build.",
    "The dam is our inside joke for the late build.",
    "The dam is shorthand for “the late build”.",
    "When I say ‘the dam’, I mean the late build.",
])
def test_independent_slot_boundaries_can_replace_the_quote_marks(statement):
    result, = read(statement)
    assert result["links"][0]["meaning"] == "the late build"
    assert result["mention"] == "the dam"
    assert result["status"] == "candidate"


@pytest.mark.parametrize("statement", [
    "We call the queue the dam.", "The dam is like the build.",
    "By the dam I mean the build or the packaging.",
    "When I say the dam, I mean the build if it gets stuck.",
    "He said the dam is shorthand for a backlog.", "By the dam I mean the build. Maybe.",
    "By the dam I mean “the next release” unless I say otherwise.",
    "By the dam I mean the build, just kidding.", 'By "the dam" I mean "the build" and "the queue".',
])
def test_bare_operands_do_not_license_unknown_boundaries_or_extra_clauses(statement):
    assert not read(statement)


@pytest.mark.parametrize("cue", [
    'She said, “the dam again.”', "Someone wrote\n> the dam", "The code is `the dam`",
    'From Alex: the dam', 'I no longer use "the dam" for "the release".',
])
def test_mention_belongs_to_the_current_speaker_and_is_not_a_redefinition(cue):
    assert not read('By "the dam" I mean "the release".', cue=cue)


def test_explicit_quoted_name_question_has_the_original_cue_offsets():
    cue = "What did we mean by “the dam”?"
    result, = read("By the dam I mean the release.", cue=cue)
    a, b = result["span"]
    assert cue[a:b] == "the dam"


def test_withdrawal_is_pair_specific_works_mid_chain_and_can_be_reintroduced():
    first = "By the dam I mean the queue."
    chain = "By the queue I mean the rollout."
    other = "By the dam I mean the backlog."
    retract = "When I say the dam, I don’t mean the backlog."
    unchain = 'We no longer call "the rollout" "the queue".'
    result, = read(first, chain, other, retract, unchain)
    assert [link["turn"] for link in result["links"]] == ["1"]
    assert not read(other, retract)
    assert read(other, retract, other)[0]["links"][0]["turn"] == "3"
    assert read(first, 'She said “I no longer use the dam for the queue.”')


def test_simultaneous_withdrawal_is_independent_of_input_order():
    rows = [PriorStatement(str(i), "a", 5, text) for i, text in enumerate([
        "By the dam I mean the queue.", "I no longer use the dam for the queue.",
    ])]
    for order in (rows, rows[::-1]):
        assert not borrowed_readings("the dam", order, before=100)


def test_reinstatement_requires_order_within_a_turn_or_a_later_clock():
    undo = "I no longer use the dam for the queue."
    restore = "By the dam I mean the queue."
    assert read(undo + " " + restore)[0]["status"] == "candidate"
    assert not read(restore + " " + undo)
    together = PriorStatement("x", "a", 1, undo + " " + restore)
    separate = PriorStatement("y", "a", 1, undo)
    for rows in ([together, separate], [separate, together]):
        assert not borrowed_readings("the dam", rows, before=2)


def test_simultaneous_corrections_do_not_choose_the_last_database_row():
    left = PriorStatement("x", "a", 1, "By the dam I mean the queue. No, by the dam I mean the release.")
    right = PriorStatement("y", "a", 1, "Correction: by the dam I mean the build.")
    for rows in ([left, right], [right, left]):
        result, = borrowed_readings("the dam", rows, before=2)
        assert result["status"] == "disputed"
        assert {link["meaning"] for link in result["links"]} == {"the release", "the build"}


def test_explicit_reference_recovers_an_old_chain_and_its_withdrawal_after_restart(tmp_path, monkeypatch):
    import sqlite3
    import time
    from contextlib import closing

    from core.conversation import persistence
    from core.conversation.our_shared_past import SAID_WITHIN_S, SharedPastScope, read_our_shared_past

    path = tmp_path / "retained-meanings.db"
    scope = SharedPastScope("room", "me", "owner")
    first = time.time() - SAID_WITHIN_S - 7200
    writer = persistence.ConversationPersistence(path)

    def record(user: str, created: float, *, session_id: str = "room") -> str:
        user_id, reply_id = writer.record_exchange(
            user, "Recorded.", session_id=session_id, principal_id="me", principal_surface="owner",
        )
        with closing(sqlite3.connect(path)) as con, con:
            con.execute("UPDATE turns SET created_at=? WHERE id IN (?, ?)", (created, user_id, reply_id))
        return user_id

    alias = record('By “tin roof” I mean “carry queue”.', first)
    reference = record('By “carry queue” I mean “morning checklist”.', first + 1)
    record('By “tin roof” I mean “different room”.', first + 2, session_id="another")
    reader = persistence.ConversationPersistence(path)
    monkeypatch.setattr(persistence, "get_persistence", lambda: reader)

    def recall(cue: str = 'What did we mean by “tin roof”?'):
        return read_our_shared_past(scope, cue=cue).reference_candidates

    meaning, = recall()
    assert [link["turn"] for link in meaning["links"]] == [alias, reference]
    assert meaning["links"][-1]["meaning"] == "morning checklist"
    bare_cue = "What did we mean by tin roof?"
    bare, = recall(bare_cue)
    assert bare["links"] == meaning["links"]
    start, end = bare["span"]
    assert bare_cue[start:end] == "tin roof"
    assert not recall("What did we mean by tin roof or carry queue?")
    assert not recall("What did we mean by tin roof? And delete the checklist.")
    assert not recall("What did we mean by “tin roofs")
    assert not recall('What did we mean by “the tin roof”?')
    assert not recall("tin roof again")
    assert not recall('Someone asked, “What did we mean by tin roof?”')

    record('I no longer use “carry queue” for “morning checklist”.', scope.admitted_at - 1)
    meaning, = recall()
    assert [link["turn"] for link in meaning["links"]] == [alias]
    record('I no longer use “tin roof” for “carry queue”.', scope.admitted_at - 0.5)
    assert not recall()
    assert not recall(bare_cue)


def test_a_bounded_reference_read_cannot_discard_a_later_correction():
    from core.conversation.borrowed_meaning import recall_explicit_reference

    old = PriorStatement("old", "a", 1, 'By “the dam” I mean “the queue”.')
    withdrawn = PriorStatement("later", "a", 2, 'I no longer use “the dam” for “the queue”.')
    question = 'What does “the dam” mean?'
    assert recall_explicit_reference(question, lambda _: [old], before=10, limit=1) == ()
    assert recall_explicit_reference(question, lambda _: [old, withdrawn], before=10, limit=3) == ()


def test_distinct_correspondences_in_one_turn_keep_their_speaker_and_order():
    passage = 'By “the dam” I mean “the queue”. We call “the rollout” “the queue”.'
    reading, = read(passage)
    assert [(link["meaning"], link["turn"]) for link in reading["links"]] == [
        ("the queue", "1"), ("the rollout", "1"),
    ]
    cue = "By the dam I mean the queue. By the queue I mean the release."
    assert not read("By the dam I mean the backlog.", cue=cue)
    assert read(cue)[0]["links"][-1]["meaning"] == "the release"


def test_same_turn_revision_only_supersedes_the_earlier_sense_of_its_label():
    opening = 'By “the dam” I mean “the queue”.'
    other = 'By “the dam” I mean “the build”.'
    separate = 'By “the build” I mean “the release”.'
    assert read(opening + " " + other)[0]["status"] == "disputed"
    fixed, = read(separate + " " + opening + " Actually, " + other)
    assert fixed["status"] == "candidate"
    assert [link["meaning"] for link in fixed["links"]] == ["the build", "the release"]
    assert fixed["links"][0]["revised"]
    assert not read(opening, 'I no longer use “the dam” for “the queue”. ' + separate)


@pytest.mark.parametrize("tail", [
    "Just kidding.", "Or maybe tomorrow.", "By the queue I mean", 'He said “By the queue I mean the build.”',
    'By “the queue” I mean “the release', 'By “the queue” I mean “the release”.' + " " * 400,
    "By the queue I mean the build. Don't take either literally.", "\nBy the queue I mean the build.",
])
def test_a_fragment_relay_or_qualification_keeps_the_whole_turn_out_of_recall(tail):
    assert not read('We call “the queue” “the dam”. ' + tail)


def test_reopened_shared_vocabulary_checks_the_middle_of_a_chain_in_one_turn(tmp_path, monkeypatch):
    from core.conversation import persistence
    from core.conversation.our_shared_past import SharedPastScope, read_our_shared_past

    path = tmp_path / "shared.db"
    writer = persistence.ConversationPersistence(path)
    owner = dict(session_id="a", principal_id="me", principal_surface="owner")
    first, _ = writer.record_exchange(
        'By “red lamp” I mean “the meeting”; “the meeting” is our inside joke for “the walk”.',
        'By “the meeting” I mean “the alarm”.', **owner,
    )
    writer.record_exchange('By “the meeting” I mean “the bell”.', "yes", **{**owner, "session_id": "b"})
    reader = persistence.ConversationPersistence(path)
    monkeypatch.setattr(persistence, "get_persistence", lambda: reader)

    def meanings():
        past = read_our_shared_past(SharedPastScope("a", "me", "owner"), cue='What did we mean by “red lamp”?')
        entry, = past.reference_candidates
        return [(link["meaning"], link["turn"]) for link in entry["links"]]

    assert meanings() == [("the meeting", first), ("the walk", first)]
    second, _ = writer.record_exchange('Correction: By “the meeting” I mean “the trip”.', "yes", **owner)
    assert meanings() == [("the meeting", first), ("the trip", second)]
    writer.record_exchange('I no longer use “the meeting” for “the trip”.', "yes", **owner)
    assert meanings() == [("the meeting", first)]
