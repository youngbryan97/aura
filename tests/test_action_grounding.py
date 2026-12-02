"""Response action markers can only report effects owned by the current turn."""
from __future__ import annotations

import pytest

from core.phases.action_grounding import (
    check_unverified_action_claims,
    ground_response,
    receipts_from_context,
)
from core.phases.action_intent import (
    apply_intent_to_context,
    detect_action_intent,
)

# ---------------------------------------------------------------------------
# Marker parser
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "[ACTION:computer_use] open something",
    '[ACTION:computer_use] {"action":"set_clipboard","target":"hypothetical"}',
    '[SKILL_RESULT:computer_use] I opened a document.',
    "[ACTION:execute_nethack_action(key='y')]",
])
async def test_response_markers_never_resolve_or_call_a_capability_executor(monkeypatch, text):
    from core.container import ServiceContainer

    def forbidden(*args, **kwargs):
        pytest.fail("Grounding looked for an executor")

    monkeypatch.setattr(ServiceContainer, "get", forbidden)
    result = await ground_response(text)
    assert result.had_markers and result.replaced == 1
    assert not result.observed_actions
    assert result.marker_hits[0]["status"] == "unverified"
    assert "no unique verified result" in result.grounded_text
    assert "[ACTION" not in result.grounded_text


@pytest.mark.asyncio
async def test_only_current_turn_verified_effects_can_be_reported():
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    result_text = "[SKILL_RESULT:fixture_reader] I changed three files."
    with bind_turn_evidence_custody(session_id="s", turn_id="first"):
        assert record_tool_receipt("fixture_reader", action="read", ok=True, effect_observed=True,
                                   evidence="Read 18 lines.")
        result = await ground_response(result_text)
        assert result.marker_hits[0]["status"] == "receipt_reported"
        assert result.observed_actions[0]["action"] == "read"
        assert "Read 18 lines" in result.grounded_text and "changed" not in result.grounded_text
    with bind_turn_evidence_custody(session_id="s", turn_id="second"):
        result = await ground_response(result_text)
        assert not result.observed_actions


@pytest.mark.asyncio
async def test_unverified_success_and_refusals_cannot_mint_observed_actions():
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    with bind_turn_evidence_custody(session_id="s", turn_id="third"):
        assert record_tool_receipt("fixture_writer", action="write", ok=True, effect_observed=False)
        assert record_tool_receipt("fixture_writer", action="write", ok=False, input_dispatched=False)
        result = await ground_response("[ACTION:fixture_writer] all done")
        assert not result.observed_actions and result.marker_hits[0]["status"] == "unverified"
        assert record_tool_receipt("fixture_writer", action="write", ok=False, input_dispatched=True,
                                   evidence="Write did not finish.")
        result = await ground_response("A plain status update.")
        assert not result.marker_hits and result.observed_actions[0]["status"] == "executed_failed"


def test_unverified_action_claim_detector():
    hallucinated = (
        "I just opened Notes. I typed 'hi'. I clicked the send button. "
        "The note is there."
    )
    flagged = check_unverified_action_claims(hallucinated, skill_receipts=[])
    assert any("opened" in f or "typed" in f or "clicked" in f or "note is there" in f for f in flagged)


def test_unverified_claim_detector_respects_receipts():
    text = "I just opened Notes."
    flagged = check_unverified_action_claims(
        text, skill_receipts=[{"skill": "computer_use", "summary": "Notes opened"}]
    )
    assert flagged == []


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------


def test_imperative_counts_as_permission():
    intent = detect_action_intent("Open Notes and type a message about your status")
    assert intent.has_action_request is True
    assert intent.has_permission_grant is True
    assert intent.should_execute is True


def test_explicit_permission_phrase():
    intent = detect_action_intent("I'm giving you permission. Do it")
    assert intent.has_permission_grant is True


def test_question_without_permission_is_not_should_execute():
    intent = detect_action_intent("Can you open the browser for me?")
    assert intent.should_execute is False


def test_apply_intent_stamps_context():
    ctx: dict[str, object] = {}
    apply_intent_to_context("Please open Notes and type hello", ctx)
    assert ctx.get("user_granted_permission") is True
    assert ctx.get("user_explicit_action_request") is True
    assert ctx.get("user_requested_action") is True


def test_receipts_from_context_helper():
    ctx = {"skill_receipts": [{"skill": "computer_use", "at": 1.0}]}
    out = receipts_from_context(ctx)
    assert out and out[0]["skill"] == "computer_use"
