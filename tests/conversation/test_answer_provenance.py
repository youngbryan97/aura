from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from core.conversation.answer_provenance import (
    AnswerProvenance,
    affect_context_for_prior_answer,
    answer_provenance_from_turn,
    answer_provenance_reply,
    asks_for_prior_answer_provenance,
    select_prior_answer_provenance,
    select_prior_delivered_answer,
)
from core.conversation.session_scope import set_user_question
from core.conversation.surface_disposition import record_tool_receipt
from core.conversation.turn_evidence_custody import (
    bind_turn_evidence_custody,
    record_turn_grounding,
    record_turn_sensory_evidence,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_self_report_keeps_its_affect_reading_after_the_global_tick_buffer_turns_over():
    from core.runtime.cognitive_provenance import (
        AppraisalContribution,
        begin_transformation,
        recent_graphs,
        record_appraisal_contributions,
        recording_tick,
    )
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    answer = "Here is what I worked out."
    state = SimpleNamespace(affect=SimpleNamespace(curiosity=0.3, valence=-0.1))
    appraisal = AppraisalContribution("interest", 0.4, ("novelty",))
    with bind_turn(TurnOutcome(turn_id="measured-answer")), bind_turn_evidence_custody(
        session_id="native", turn_id="measured-answer",
    ):
        with recording_tick(priority=True):
            observed = begin_transformation("AffectUpdatePhase", state)
            state.affect.curiosity = 0.7
            record_appraisal_contributions((appraisal,))
            observed.complete(state)
        with recording_tick(priority=False):
            background = begin_transformation("AffectUpdatePhase", state)
            state.affect.curiosity = 0.01
            background.complete(state)
        for _ in range(64):
            with recording_tick(priority=False):
                pass
        assert all(graph.turn_id != "measured-answer" for graph in recent_graphs(64))
        provenance = answer_provenance_from_turn(answer)
    assert provenance.affect_change == {"curiosity": (0.3, 0.7)}
    assert provenance.appraisal == (appraisal,)
    exchange = {"session_id": "native", "aura": answer, "answer_provenance": provenance.to_dict()}
    selected = select_prior_delivered_answer([exchange], session_id="native")
    assert selected == provenance
    wording = affect_context_for_prior_answer(selected)
    assert "Curiosity rose from 0.3 to 0.7" in wording
    assert "cause and the reason for speaking remain unmeasured" in wording
    assert "AffectUpdatePhase" not in wording
    assert select_prior_delivered_answer([exchange], session_id="different") is None
    assert select_prior_delivered_answer([exchange, {**exchange, "aura": "later answer"}], session_id="native") is None


def test_provenance_snapshots_only_exact_turn_evidence() -> None:
    answer = "Stanisław Lem."
    with bind_turn_evidence_custody(session_id="session-a", turn_id="turn-a"):
        set_user_question("Who wrote Solaris?")
        assert record_tool_receipt(
            "web_search",
            ok=True,
            action="search",
            object_ref="Solaris author",
        )
        assert record_turn_grounding("authenticated encyclopedia excerpt")
        assert record_turn_sensory_evidence(
            {
                "channel": "screen",
                "ok": True,
                "observation": "The page names Stanisław Lem.",
                "observed_at": 123.0,
            }
        )
        provenance = answer_provenance_from_turn(answer, response_path="protected_foreground")

    assert provenance.answer_sha256 == _digest(answer)
    assert provenance.session_id == "session-a"
    assert provenance.turn_id == "turn-a"
    assert provenance.response_path == "protected_foreground"
    assert provenance.model_native_inference is True
    assert provenance.tool_receipts[0]["tool"] == "web_search"
    assert provenance.tool_receipts[0]["turn_id"] == "turn-a"
    assert provenance.sensory_evidence[0]["channel"] == "screen"
    assert provenance.grounding_digests == (_digest("authenticated encyclopedia excerpt"),)


def test_appraisal_receipt_shows_the_measured_change_and_its_computational_dependencies(monkeypatch):
    from core.affect.appraisal import Appraisal
    from core.phases.affect_appraisal import TurnAppraisal
    from core.phases.affect_update import bump_emotion
    from core.runtime.cognitive_provenance import begin_transformation, recording_tick
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    appraisal = TurnAppraisal(lambda *args, **kwargs: pytest.fail("appraisal failed"),
                              gain=0.3, bump=bump_emotion)
    monkeypatch.setattr(appraisal, "read", lambda *args, **kwargs: Appraisal(novelty=0.8, coping=0.5, company=1.0))
    affect = SimpleNamespace(curiosity=0.2, emotions={"interest": 0.2, "surprise": 1.0}, markers={})
    state = SimpleNamespace(affect=affect)
    with bind_turn(TurnOutcome(turn_id="appraised-answer")), bind_turn_evidence_custody(
        session_id="native", turn_id="appraised-answer",
    ):
        with recording_tick(priority=True):
            measured = begin_transformation("AffectUpdatePhase", state)
            appraisal.feel(state, affect, company=True)
            measured.complete(state)
        provenance = answer_provenance_from_turn("An answer that used the appraisal path.")
    restored = AnswerProvenance.from_value(provenance.to_dict())
    assert restored == provenance
    assert len(restored.appraisal) == 1
    interest = restored.appraisal[0]
    assert interest.emotion == "interest"
    assert interest.observed_delta == pytest.approx(affect.emotions["interest"] - 0.2)
    assert interest.checks == ("novelty", "coping")
    assert [path.checks for path in interest.paths] == [("novelty", "coping")]
    assert {trial.withheld: trial.delta for trial in interest.counterfactuals} == {
        ("novelty",): 0.0, ("coping",): 0.0, ("novelty", "coping"): 0.0,
    }
    wording = affect_context_for_prior_answer(restored)
    assert "I felt more interest during that reply." in wording
    assert "how new it seemed and how much I could make of it or do about it" in wording


def test_equal_appraisal_paths_survive_the_delivered_reply_receipt(monkeypatch):
    from core.affect.appraisal import Appraisal
    from core.phases.affect_appraisal import TurnAppraisal
    from core.phases.affect_update import bump_emotion
    from core.runtime.cognitive_provenance import begin_transformation, recording_tick
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    appraisal = TurnAppraisal(lambda *args, **kwargs: pytest.fail("appraisal failed"),
                              gain=0.3, bump=bump_emotion)
    monkeypatch.setattr(appraisal, "read", lambda *args, **kwargs: Appraisal(her_doing=0.5, standards=0.5))
    affect = SimpleNamespace(curiosity=0.2, emotions={"pride": 0.2}, markers={})
    state = SimpleNamespace(affect=affect)
    answer = "The work finished successfully."
    with bind_turn(TurnOutcome(turn_id="tied-paths")), bind_turn_evidence_custody(
        session_id="native", turn_id="tied-paths",
    ):
        with recording_tick(priority=True):
            measured = begin_transformation("AffectUpdatePhase", state)
            appraisal.feel(state, affect, company=True)
            measured.complete(state)
        provenance = answer_provenance_from_turn(answer)
    exchange = {"session_id": "native", "aura": answer, "answer_provenance": provenance.to_dict()}
    restored = select_prior_delivered_answer([exchange], session_id="native")
    (pride,) = restored.appraisal
    assert [path.checks for path in pride.paths] == [("her_doing",), ("standards",)]
    expected_delta = affect.emotions["pride"] - 0.2
    assert pride.observed_delta == pytest.approx(expected_delta)
    assert {trial.withheld: trial.delta for trial in pride.counterfactuals} == pytest.approx({
        ("her_doing",): expected_delta, ("standards",): expected_delta, ("her_doing", "standards"): 0.0,
    })
    wording = affect_context_for_prior_answer(restored)
    assert "I felt more pride" in wording
    assert "what I managed to do or how my choices fit what matters to me" in wording
    assert "Withholding them together changed the result" in wording
    assert "Why I chose those words remains unmeasured" in wording


def test_generic_epistemic_followups_resolve_the_prior_answer() -> None:
    answer = "Stanisław Lem."
    provenance = AnswerProvenance(
        answer_sha256=_digest(answer),
        session_id="session-a",
        turn_id="turn-a",
        captured_at=10.0,
    )
    exchanges = [
        {
            "user": "Who wrote Solaris?",
            "aura": answer,
            "answer_provenance": provenance.to_dict(),
        }
    ]

    for followup in (
        "How'd you know that?",
        "How did you know?",
        "Well then how did you know it?",
        "Where did that answer come from?",
        "What's your source for that?",
        "What is the source?",
        "What evidence did you use for that answer?",
        "How did you reach that conclusion?",
        "What made you say that?",
        "What led you to that conclusion?",
        "Why did you believe that?",
    ):
        assert asks_for_prior_answer_provenance(followup), followup
        assert select_prior_answer_provenance(followup, exchanges) == provenance


def test_unrelated_how_question_does_not_claim_prior_answer_provenance() -> None:
    assert not asks_for_prior_answer_provenance("How does Dijkstra's algorithm work?")
    assert not asks_for_prior_answer_provenance("Where is San Jose?")


@pytest.mark.parametrize(
    "followup",
    (
        "What was the key distinction in your previous answer, and why does it matter here?",
        "What did your previous answer say about model parameters?",
        "Summarize that answer.",
        "Why was that answer important?",
        "Which part of your answer should I use?",
        "What do you think about that answer?",
        "Where in your answer did you mention the model?",
    ),
)
def test_prior_answer_content_questions_do_not_claim_provenance(followup: str) -> None:
    assert not asks_for_prior_answer_provenance(followup)


def test_model_native_provenance_cannot_invent_a_lookup() -> None:
    provenance = AnswerProvenance(
        answer_sha256=_digest("Stanisław Lem."),
        session_id="session-a",
        turn_id="turn-a",
        captured_at=10.0,
    )

    reply = answer_provenance_reply(provenance)

    assert "learned parameters" in reply
    assert "no tool lookup" in reply
    assert "hidden representation" in reply


def test_restored_runtime_reply_cannot_claim_another_turns_or_an_unverified_observation():
    answer = "The result is 12."
    provenance = AnswerProvenance(
        answer_sha256=_digest(answer), session_id="session-a", turn_id="turn-a", captured_at=10.0,
        response_path="native_arithmetic", model_native_inference=False,
    ).to_dict()
    wrong_turn_receipt = {
        "receipt_id": "other", "tool": "web_search", "session_id": "session-a", "turn_id": "turn-b", "ok": True,
    }
    unverified_receipt = {
        **wrong_turn_receipt, "receipt_id": "current", "turn_id": "turn-a", "ok": "false", "effect_observed": "false",
    }
    provenance["tool_receipts"] = [wrong_turn_receipt, unverified_receipt]
    provenance["sensory_evidence"] = [
        {"channel": "screen", "session_id": "session-b", "turn_id": "turn-a", "ok": True},
    ]
    delivered = {"aura": answer, "session_id": "session-a", "answer_provenance": provenance}
    restored = select_prior_delivered_answer([delivered], session_id="session-a")
    assert restored is not None and restored.model_native_inference is False
    assert len(restored.tool_receipts) == 1 and restored.tool_receipts[0]["ok"] is False
    assert restored.tool_receipts[0]["effect_observed"] is False
    assert not restored.sensory_evidence
    assert answer_provenance_reply(restored) == "The retained record identifies the turn that produced that reply."


def test_provenance_rejects_metadata_bound_to_different_answer() -> None:
    provenance = AnswerProvenance(
        answer_sha256=_digest("Different answer"),
        session_id="session-a",
        turn_id="turn-a",
        captured_at=10.0,
    )
    exchanges = [
        {
            "user": "Who wrote Solaris?",
            "aura": "Stanisław Lem.",
            "answer_provenance": provenance.to_dict(),
        }
    ]

    assert select_prior_answer_provenance("How did you know that?", exchanges) is None


def test_repeated_source_question_walks_through_a_provenance_projection() -> None:
    original = "Stanisław Lem."
    original_provenance = AnswerProvenance(
        answer_sha256=_digest(original),
        session_id="session-a",
        turn_id="turn-a",
        captured_at=10.0,
        response_path="protected_foreground",
    )
    explanation = answer_provenance_reply(original_provenance)
    explanation_provenance = AnswerProvenance(
        answer_sha256=_digest(explanation),
        session_id="session-a",
        turn_id="turn-b",
        captured_at=11.0,
        response_path="verified_answer_provenance",
        grounding_digests=(_digest("the original provenance"),),
        model_native_inference=False,
    )
    exchanges = [
        {
            "user": "Who wrote Solaris?",
            "aura": original,
            "answer_provenance": original_provenance.to_dict(),
        },
        {
            "user": "How did you know that?",
            "aura": explanation,
            "answer_provenance": explanation_provenance.to_dict(),
        },
    ]

    selected = select_prior_answer_provenance(
        "Well then how did you know?",
        exchanges,
    )

    assert selected == original_provenance


def test_lookup_language_still_requires_an_exact_turn_receipt() -> None:
    from core.conversation.response_reliability import _has_unfounded_tool_execution_claim

    assert _has_unfounded_tool_execution_claim("I looked it up when your question came in.")
    assert _has_unfounded_tool_execution_claim("I actually used web search for that.")
    assert not _has_unfounded_tool_execution_claim(
        "I looked it up when your question came in.",
        tool_receipts=({"tool": "web_search", "ok": True},),
    )


def test_unrelated_fact_turn_does_not_receive_historical_action_receipts(monkeypatch) -> None:
    import asyncio

    from core.brain.inference_gate import _attach_the_present_moment

    monkeypatch.setattr("core.brain.present_moment.present_moment_block", lambda: "present")
    monkeypatch.setattr(
        "core.brain.recent_actions.recent_actions_block",
        lambda: "old unrelated search",
    )

    ambient: list[str] = []
    asyncio.run(
        _attach_the_present_moment(
            ambient_grounding_blocks=ambient,
            isolated_generation_contract=False,
            recent_actions_already_grounded=False,
            task_grounding_blocks=[],
            visible_user_prompt="Who wrote Solaris?",
        )
    )

    assert ambient == ["present"]


@pytest.mark.asyncio
@pytest.mark.parametrize("same_session", [True, False])
async def test_live_retrieval_binds_source_data_without_authoring_the_reply(
    monkeypatch, same_session,
) -> None:
    from core.conversation.turn_evidence_custody import turn_grounding_evidence
    from interface.routes import chat, chat_memory_state

    answer = "Stanisław Lem."
    provenance = AnswerProvenance(
        answer_sha256=_digest(answer),
        session_id="current-session" if same_session else "prior-session",
        turn_id="prior-turn",
        captured_at=10.0,
    )

    async def _recent(**kwargs):
        assert kwargs["limit"] == 1 and kwargs["allow_cross_session"] is False
        return [
            {
                "user": "Who wrote Solaris?",
                "aura": answer,
                "session_id": "current-session",
                "answer_provenance": provenance.to_dict(),
            }
        ]

    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", _recent)
    with bind_turn_evidence_custody(session_id="current-session", turn_id="current-turn"):
        evidence = await chat._resolve_prior_answer_provenance(
            "Well then how did you know that?",
            session_id="current-session",
        )
        grounding = turn_grounding_evidence()

    if same_session:
        assert evidence == provenance.to_dict()
        assert len(grounding) == 1
        assert "aura.answer_provenance.v1" in grounding[0]
    else:
        assert evidence is None and grounding == ()


@pytest.mark.asyncio
async def test_live_projection_leaves_prior_answer_content_for_the_cortex(
    monkeypatch,
) -> None:
    from interface.routes import chat, chat_memory_state

    answer = "The distinction was between learned parameters and a tool lookup."
    provenance = AnswerProvenance(
        answer_sha256=_digest(answer),
        session_id="prior-session",
        turn_id="prior-turn",
        captured_at=10.0,
    )

    async def _recent(**_kwargs):
        return [
            {
                "user": "How did you know that?",
                "aura": answer,
                "answer_provenance": provenance.to_dict(),
            }
        ]

    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", _recent)

    evidence = await chat._resolve_prior_answer_provenance(
        "What was the key distinction in your previous answer?",
        session_id="current-session",
    )

    assert evidence is None


@pytest.mark.asyncio
async def test_appraisal_follows_an_authenticated_desktop_transcript_across_epochs(monkeypatch, tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import turn_grounding_evidence
    from core.runtime import state_ownership
    from core.runtime.cognitive_provenance import AppraisalContribution
    from interface.routes import chat, chat_memory_state

    old_session = "desktop:12345678:12345678"
    current_session = "desktop:98765432:98765432"
    answer = "I finished the calibration."
    provenance = AnswerProvenance(
        answer_sha256=_digest(answer), session_id=old_session, turn_id="previous-turn", captured_at=150.0,
        affect_change={"curiosity": (0.3, 0.7)},
        appraisal=(AppraisalContribution("interest", 0.4, ("novelty",)),),
    )
    exchange = {
        "user": "How did the calibration go?", "aura": answer, "opened_at": "120", "timestamp": "155",
        "session_id": old_session, "answer_provenance": provenance.to_dict(),
    }
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)

    async def _recent(**kwargs):
        assert kwargs["limit"] == 1
        assert kwargs["allow_cross_session"] is True
        return [exchange]

    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", _recent)
    scope = SharedPastScope(current_session, "owner", "owner", desktop_continuity=True, admitted_at=200.0)
    with bind_shared_past_scope(scope):
        recovered = await chat._resolve_prior_answer_provenance(
            "How did you know that?", session_id=current_session,
        )
        assert recovered == provenance.to_dict()
        assert "Curiosity rose from 0.3 to 0.7" in affect_context_for_prior_answer(AnswerProvenance.from_value(recovered))
        assert select_prior_delivered_answer(
            [{**exchange, "session_id": "other:12345678:12345678"}], session_id=current_session, scope=scope,
        ) is None
        assert select_prior_delivered_answer(
            [{**exchange, "timestamp": "201"}], session_id=current_session, scope=scope,
        ) is None
        cleaned_reply = "The calibration is complete."
        exchange.update({
            "aura": cleaned_reply, "delivered_response_sha256": _digest(cleaned_reply),
            "delivery_turn_id": provenance.turn_id,
        })
        assert select_prior_delivered_answer([exchange], session_id=current_session, scope=scope) is None
        with bind_turn_evidence_custody(session_id=current_session, turn_id="follow-up"):
            assert await chat._resolve_prior_answer_provenance(
                "Why did you answer it that way?", session_id=current_session,
            ) is None
            measured = turn_grounding_evidence()
        assert len(measured) == 1 and "Curiosity rose from 0.3 to 0.7" in measured[0]
        assert "aura.answer_provenance" not in measured[0]
        with bind_turn_evidence_custody(session_id=current_session, turn_id="after-forged-record"):
            exchange["delivery_turn_id"] = "different-turn"
            assert await chat._resolve_prior_answer_provenance(
                "Why did you answer it that way?", session_id=current_session,
            ) is None
            assert not turn_grounding_evidence()
        exchange["delivery_turn_id"] = provenance.turn_id
        settings = tmp_path / "self" / "not_to_be_read.json"
        settings.parent.mkdir()
        settings.write_text('[{"from": 140, "until": 149}]')
        with bind_turn_evidence_custody(session_id=current_session, turn_id="after-exclusion"):
            assert await chat._resolve_prior_answer_provenance(
                "Why did you answer it that way?", session_id=current_session,
            ) is None
            assert not turn_grounding_evidence()


def test_durable_regeneration_cannot_reuse_the_first_turns_affect_with_identical_words(tmp_path):
    import time

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.persistence import ConversationPersistence
    from interface.routes.chat_memory_state import _load_durable_conversation_exchanges_sync

    store = ConversationPersistence(tmp_path / "history.db")
    ownership = {"session_id": "desk", "principal_id": "owner", "principal_surface": "owner"}
    answer = "The calibration is complete."
    digest = _digest(answer)
    provenance = AnswerProvenance(digest, "desk", "first-turn", time.time(), affect_change={"curiosity": (0.3, 0.7)})
    store.record_exchange(
        "Did the instrument work?", answer, cid="observed", **ownership,
        exchange_metadata={"answer_provenance": provenance.to_dict(), "delivery_turn_id": "first-turn",
                           "delivered_response_sha256": digest},
    )

    def load():
        with bind_shared_past_scope(SharedPastScope("desk", "owner", "owner")):
            return _load_durable_conversation_exchanges_sync(
                limit=1, session_id="desk", allow_cross_session=False, persistence=store,
            )

    assert select_prior_delivered_answer(load(), session_id="desk") == provenance
    store.replace_aura_turn(
        exchange_id="observed", expected_revision=1, expected_content_sha256=digest,
        replacement_content=answer, **ownership,
    )
    [edited] = load()
    assert edited["aura"] == answer
    assert select_prior_delivered_answer([edited], session_id="desk") is None


def test_provenance_projection_has_verified_serialization_authority() -> None:
    from interface.routes import chat

    authority = chat._verified_state_projection_authority(
        "verified_answer_provenance"
    )

    assert authority == (
        "verified_answer_provenance_serialization",
        "answer_bound_turn_evidence",
    )


def test_verified_provenance_serialization_proves_delivery_without_model_authorship() -> None:
    from interface.routes import chat

    authority_kind, authority_reason = chat._verified_state_projection_authority(
        "verified_answer_provenance"
    ) or ("", "")
    contract = chat._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="verified_answer_provenance",
        reply_source="fastpath",
        turn_trace={
            "engine_think_invoked": False,
            "cognitive_engine_reply_accepted": False,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "response_path": "verified_answer_provenance",
            "response_authority_kind": authority_kind,
            "response_authority_proven": True,
            "response_authority_reason": authority_reason,
            "live_mind_generation_required": False,
            "foreground_model_generation_consumed": False,
            "foreground_model_generation_count": 0,
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
            "semantic_completion_contract_expected": True,
            "semantic_completion_receipt_present": True,
            "semantic_completion_satisfied": True,
        },
    )

    assert contract["model_native_output"] is False
    assert contract["state_native_output"] is True
    assert contract["response_authority_proven"] is True
    assert contract["answer_delivery_proven"] is True
    assert contract["semantic_completion_mode"] == authority_kind
    assert contract["final_text_authorship"] == authority_kind


def test_answer_provenance_preserves_checked_reasoning_as_conditional_after_reload():
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    asked = "Suppose there are twelve seats. Would two groups of six fit?"
    answer = "In that scenario they fit. I would confirm the available seats first."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="seating", turn_id=turn.turn_id):
        assert record_supporting_reply_evidence(
            asked, producer="rational arithmetic", source="two groups of six",
            observed="The groups need 12 seats.", scope="This holds under the assumed capacity.",
            evidence_roots=(_digest("proof"), "not an evidence digest", _digest("proof")),
        )
        assert record_supporting_reply_evidence(
            asked, producer="unproved", source="absence of information",
            observed="There are definitely 12 seats in the room.", scope="A real capacity claim.",
        )
        record = answer_provenance_from_turn(answer).to_dict()
    assert not answer_provenance_from_turn(answer).specialist_findings
    restored = AnswerProvenance.from_value(record)
    assert restored is not None
    finding, = restored.specialist_findings
    assert finding["evidence_roots"] == (_digest("proof"),)
    assert finding["request_sha256"] == _digest(asked)
    result = answer_provenance_reply(restored)
    assert "The groups need 12 seats." in result
    assert "This holds under the assumed capacity." in result
    assert "definitely 12 seats in the room" not in result
