"""A sentence that puts words in his mouth is dropped; the answer is kept.

LIVE 2026-09-15: the final requested-output check flagged "The 2 o'clock hour
never exists that night." as fabricated shared history — the floor's
time-reference pattern, since narrowed — and the correct 27B answer failed
closed. A smaller model's wrong answer was served under an apology. The
honest remedy for one sentence is to drop the sentence.
"""

from __future__ import annotations

from core.conversation import response_reliability
from core.dialogue import shared_history
from interface.routes import chat_reply_shaping

USER = (
    "Quick sanity check: if I run a script every night at 2am and it takes 90 "
    "minutes, and the clocks go forward that night, what actually happens on a "
    "Mac? Keep it short."
)
OFFENDING = "You told me the whole team had already agreed on the UTC change."
REPLY = (
    "On spring forward the clock jumps from 1:59 to 3:00. " + OFFENDING + " "
    "launchd tracks wall-clock time, so a job at 2:00 fires at 3:00 and your "
    "script runs 3:00 to 4:30; it runs once and does not skip."
)


def test_the_flagged_sentence_is_excised_and_the_answer_served(monkeypatch):
    calls: list[str] = []

    def flags_only_the_offending(reply, user_message="", recent=None, *, grounding=None, **_kw):
        calls.append(reply)
        return [OFFENDING] if OFFENDING in str(reply) else []

    monkeypatch.setattr(shared_history, "fabricated_shared_history", flags_only_the_offending)
    monkeypatch.setattr(
        response_reliability,
        "has_fabricated_shared_history",
        lambda reply, *a, **k: OFFENDING in str(reply),
    )

    trace: dict = {}
    out = chat_reply_shaping._enforce_final_requested_output_contract(
        trace, user_message=USER, reply_text=REPLY
    )

    assert OFFENDING not in out
    assert "launchd tracks wall-clock time" in out
    assert trace["final_requested_output_contract_satisfied"] is True
    mutation = next(
        m for m in trace.get("text_mutations", [])
        if m.get("method") == "measured_sentence_excision"
    )
    assert mutation["reasons"] == ["fabricated_shared_history"]
    assert mutation["authorship_effect"] == "preserved"


def test_without_sentences_closes_the_gap():
    assert chat_reply_shaping._without_sentences("A first. B here. C last.", ["B here."]) == "A first. C last."
    assert chat_reply_shaping._without_sentences("Only this.", ["Only this."]) == ""


def test_a_reply_with_no_supported_sentences_left_stays_empty(monkeypatch):
    monkeypatch.setattr(response_reliability, "shared_history_violations", lambda *_args: [OFFENDING])
    trace: dict = {}
    assert chat_reply_shaping._drop_sentences_that_put_words_in_his_mouth(
        trace, user_message="What do you remember?", reply_text=OFFENDING,
    ) == ""
    assert trace["text_mutations"][-1]["method"] == "measured_sentence_excision"


def test_delivery_gets_shared_history_evidence_from_conversation_reliability(monkeypatch):
    monkeypatch.setattr(shared_history, "fabricated_shared_history",
                        lambda reply, user, *_args, **_kwargs: [reply + user])
    assert response_reliability.shared_history_violations("reply", "question") == ["replyquestion"]


def test_a_labelled_premise_is_not_a_question_of_its_own():
    """The same turn: "Quick sanity check: if I run a script ..., and the clocks
    go forward that night, what actually happens on a Mac?" is one question.
    The labelled premise had become a segment, and an answer that never
    repeated "happens" or "Mac" was reported as leaving half of it alone."""
    from core.runtime.structured_input import analyze_prompt_shape

    assert analyze_prompt_shape(USER).question_segments == (
        "Quick sanity check: if I run a script every night at 2am and it takes 90 "
        "minutes, and the clocks go forward that night, what actually happens on a Mac?",
    )
    # Two real questions still split.
    assert analyze_prompt_shape("what's 2^20, and what did I ask you to remember?").question_segments == (
        "what's 2^20?",
        "what did I ask you to remember?",
    )



def test_multiline_attribution_is_removed_using_words_as_written():
    fabricated = 'Three thoughts, none of them big:\n\nOne — you said "I missed you" and cancelled your flight to Portugal.'
    supported = "I have been working through the recent project results."
    reply = f"Yeah. {fabricated}\n\n{supported}"
    user = "Anything new you’ve been thinking about that you want to tell me?"
    assert response_reliability.shared_history_violations(reply, user) == [fabricated]
    trace: dict = {}
    kept = chat_reply_shaping._drop_sentences_that_put_words_in_his_mouth(
        trace, user_message=user, reply_text=reply,
    )
    assert 'I missed you' not in kept
    assert supported in kept
    assert trace["text_mutations"][-1]["authorship_effect"] == "preserved"


def test_excision_reads_the_same_turn_bound_grounding():
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    user = "Anything new you’ve been thinking about that you want to tell me?"
    reply = "You told me that the greenhouse irrigation timer stopped after the storm."
    assert response_reliability.shared_history_violations(reply, user)
    with bind_turn_evidence_custody(session_id="session", turn_id="turn") as custody:
        assert custody.append_grounding("The greenhouse irrigation timer stopped after the storm.")
        assert response_reliability.shared_history_violations(reply, user) == []
