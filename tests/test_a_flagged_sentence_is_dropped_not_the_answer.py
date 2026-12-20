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


def test_terminal_shape_check_reads_desktop_intent_only_for_requested_shape(monkeypatch):
    classified = []

    def desktop_objective(message):
        classified.append(message)
        return True

    monkeypatch.setattr(chat_reply_shaping._chat_preflight, "_looks_like_desktop_objective", desktop_objective)
    trace: dict = {}
    assert chat_reply_shaping._enforce_final_requested_output_contract(
        trace, user_message="Please calculate 157 times 43.", reply_text="6751",
    ) == "6751"
    assert trace["final_requested_output_contract_satisfied"] is True
    assert trace["final_requested_output_contract_required"] is False
    assert classified == []

    artifact_request = "Write a new note with three sentences about humpback whales."
    assert chat_reply_shaping._enforce_final_requested_output_contract(
        trace, user_message=artifact_request, reply_text="I created the note.",
    ) == "I created the note."
    assert trace["final_requested_output_contract_reasons"] == ["artifact_shape_not_reply_shape"]
    assert classified == [artifact_request]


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


def test_a_proposed_question_cannot_be_judged_as_speech_the_user_already_said():
    question = "I was uneasy when they changed my work assignment. What's one practical question I could ask?"
    suggested = (
        'To clarify the change, you could ask: "Could you explain how the revised assignments fit the project? '
        'Is there a technical or scheduling reason?"'
    )
    historical = 'You said "The entire shipping committee already approved the international warehouse transfer."'
    draft = f"{suggested} {historical}"
    assert response_reliability.shared_history_violations(suggested, question) == []
    assert response_reliability.shared_history_violations(draft, question) == [historical]
    assert chat_reply_shaping._enforce_or_bind_terminal_output_contract(
        {}, user_message=question, reply_text=draft,
    ) == suggested


def test_excision_reads_the_same_turn_bound_grounding():
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    user = "Anything new you’ve been thinking about that you want to tell me?"
    reply = "You told me that the greenhouse irrigation timer stopped after the storm."
    assert response_reliability.shared_history_violations(reply, user)
    with bind_turn_evidence_custody(session_id="session", turn_id="turn") as custody:
        assert custody.append_grounding("The greenhouse irrigation timer stopped after the storm.")
        assert response_reliability.shared_history_violations(reply, user) == []


def test_terminal_quote_check_preserves_speaker_and_the_rest_of_the_reply():
    from core.brain.her_turn_as_asked import a_turn_is_asked, with_what_the_record_said
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.utils.injected_blocks import stamp_runtime_payload

    spoken = "I was uneasy because the workshop supervisor reassigned my equipment."
    previous = "You were uneasy because the workshop supervisor reassigned your equipment."
    bad = f'If that assumption holds, then when I said “{spoken}” it was true.'
    before = "We can evaluate the reasoning independently."
    after = "We can revisit the original question tomorrow."
    draft = f"{before} {bad} {after}"
    question = "What did you make of that discussion?"
    with a_turn_is_asked("workshop-session"), bind_turn_evidence_custody(
        session_id="workshop-session", turn_id="quote-check",
    ) as custody:
        assert custody.record_transcript([stamp_runtime_payload({"user": spoken, "aura": previous})])
        trace = {}
        kept = chat_reply_shaping._enforce_or_bind_terminal_output_contract(
            trace, user_message=question, reply_text=draft,
        )
        assert kept == f"{before} {after}"
        attribution = [item for item in trace["text_mutations"] if item["stage"] == "chat.quoted_speech_attribution"]
        assert len(attribution) == 1 and attribution[0]["authorship_effect"] == "preserved"
        proper = f'When you said “{spoken}” I understood the situation.'
        assert chat_reply_shaping._hold_quoted_speech_to_transcript(
            {}, user_message=question, reply_text=proper,
        ) == proper
    with bind_turn_evidence_custody(session_id="another-conversation", turn_id="quote-check"):
        assert custody.transcript() is None
        assert chat_reply_shaping._hold_quoted_speech_to_transcript(
            {}, user_message=question, reply_text=draft,
        ) == draft
    followup = [{"role": "user", "content": "What happened?"}]
    with a_turn_is_asked("another-conversation"):
        assert with_what_the_record_said(followup) == followup
    with a_turn_is_asked("workshop-session"):
        next_prompt = with_what_the_record_said(followup)[0]["content"]
        assert "admitted owner record" in next_prompt and spoken in next_prompt
        assert with_what_the_record_said(followup) == followup
    with bind_turn_evidence_custody(session_id="perspective-session", turn_id="quote-check") as other:
        assert other.record_transcript([stamp_runtime_payload({"user": "What do you make of this?", "aura": previous})])
        trace = {}
        assert chat_reply_shaping._hold_quoted_speech_to_transcript(
            trace, user_message=question, reply_text=draft,
        ) == f"{before} {after}"
        assert trace["text_mutations"][-1]["reasons"] == ["opposite_perspective"]
