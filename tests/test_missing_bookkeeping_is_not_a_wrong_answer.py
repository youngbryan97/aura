"""Missing bookkeeping is not evidence the answer is wrong.

LIVE 2026-09-07: "what was the first thing I said to you in this conversation?"
The cortex answered. `quality_metrics` recorded confidence=high, off_topic=False,
stale=False, reply_len=175. The turn was then failed closed and the person got
"I couldn't get my full attention onto that one, and I'd rather tell you that
than answer from half of it."

The proof that was missing was `authored_answer_incomplete:retry_exhausted` — a
fact about a retry counter, not about the text. `chat_turn_contract` already
separates the proofs that say the ANSWER is unfinished from the ones that say a
receipt was never bound, in a comment written after the same shape appeared on
2026-08-29, and nothing acted on the difference.

A gate nobody can pass takes a working system and gates it into a coma. This is
the other direction: the answer is served, disclosed as bounded, and the
withholding is kept for the case where the text itself is unfinished.
"""

from __future__ import annotations

import json

import pytest

from interface.routes.chat import _a_proof_that_says_the_answer_is_unfinished


@pytest.mark.parametrize(
    "proof",
    [
        "authored_answer_incomplete:generation_cut_off",
        "authored_answer_incomplete:semantically_short",
        "authored_answer_incomplete:semantic_contract_unmet",
    ],
)
def test_a_proof_about_the_text_still_withholds(proof: str) -> None:
    assert _a_proof_that_says_the_answer_is_unfinished((proof,)) is True


@pytest.mark.parametrize(
    "proof",
    [
        "authored_answer_incomplete:retry_exhausted",
        "authored_answer_incomplete:nobody_checked",
        "live_mind_controls_unbound",
        "architecture_context_unbound",
        # The name the turn contract actually emits. `live_mind_snapshot_unbound`
        # stood here and in the classifier for months and nothing has ever
        # emitted it, so the entry that was supposed to let a snapshot-less
        # turn serve its answer could not match the proof that withheld it.
        "live_mind_snapshot_not_ready",
    ],
)
def test_a_proof_about_the_receipts_does_not(proof: str) -> None:
    assert _a_proof_that_says_the_answer_is_unfinished((proof,)) is False


def test_one_proof_about_the_text_outranks_any_number_about_receipts() -> None:
    assert _a_proof_that_says_the_answer_is_unfinished(
        (
            "authored_answer_incomplete:retry_exhausted",
            "live_mind_controls_unbound",
            "authored_answer_incomplete:generation_cut_off",
        )
    ) is True


def test_an_unclassified_proof_is_treated_as_being_about_the_answer() -> None:
    """A new proof nobody has classified must not silently serve something."""
    assert _a_proof_that_says_the_answer_is_unfinished(("something_new",)) is True


def test_no_missing_proof_at_all_is_not_a_reason_to_serve() -> None:
    """This helper is only consulted when the contract is already unproven."""
    assert _a_proof_that_says_the_answer_is_unfinished(()) is True


def test_the_route_consults_it_before_replacing_the_reply() -> None:
    """An authored reply enters the normal transcript and output receipt path."""
    from interface.routes import chat
    from tests.source_contract import function_containing, in_order

    _name, body = function_containing(chat, "and _can_deliver_with_missing_bookkeeping(")
    in_order(body, "_can_deliver_with_missing_bookkeeping",
             "_fail_closed_on_an_unproven_full_mind_contract",
             "_complete_logged_exchange", "await _api_chat_turn_part_12")


@pytest.mark.parametrize("gate", ["full_mind", "output_form"])
async def test_a_withheld_draft_keeps_current_turn_evidence_in_the_runtime_notice(monkeypatch, gate):
    from interface.routes import chat_no_reply, chat_refusals

    def held(message, *, session_id, include_tool_observations, include_partial_self):
        assert (message, session_id) == ("the message", "this session")
        assert include_tool_observations and include_partial_self
        return "Tool results from this turn\n\nThe file has 17 entries."

    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", held)
    args = {
        "_final_reply": "An unproven draft.",
        "_live_turn_contract": lambda **fields: fields,
        "_live_turn_trace": {},
        "lane_status": "ready",
        "semantic_message": "the message",
        "session_id": "this session",
    }
    if gate == "full_mind":
        response, _ = await chat_refusals._fail_closed_on_an_unproven_full_mind_contract(
            **args, _full_mind_unproven=True, is_benchmark=False,
            final_live_turn_contract={"full_mind_missing_proofs": ["engine_reply_failed"]},
        )
    else:
        response = await chat_refusals._fail_closed_on_an_unproven_output_contract(
            **args, final_live_turn_contract={"final_requested_output_contract_proven": False},
        )
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["response"] == "" and payload["said_by"] == "runtime"
    assert "The file has 17 entries." in payload["notice"]
    assert "An unproven draft." not in payload["notice"]
    if gate == "full_mind":
        withheld = payload["live_turn_contract"]["withheld_candidate"]
        assert withheld["missing_proofs"] == ["engine_reply_failed"]
        assert withheld["candidate_chars"] == len("An unproven draft.")
        assert withheld["engine_authored_the_text"] is False


@pytest.mark.parametrize("authored", [True, False])
def test_missing_bookkeeping_cannot_confer_authorship(authored):
    from interface.routes.chat_refusals import _can_deliver_with_missing_bookkeeping

    draft = "Here is what I worked out."
    contract = {"engine_authored_the_text": authored,
                "full_mind_missing_proofs": ["architecture_context_unbound"]}
    assert _can_deliver_with_missing_bookkeeping(draft, contract) is authored
    assert not _can_deliver_with_missing_bookkeeping(
        draft, {**contract, "authorship_replacement_applied": True})
    assert not _can_deliver_with_missing_bookkeeping(
        draft, {**contract, "full_mind_missing_proofs": ["authored_answer_incomplete:generation_cut_off"]})


async def test_an_empty_terminal_draft_cannot_be_delivered_as_speech(monkeypatch):
    from interface.routes import chat_no_reply, chat_refusals

    trace = {"cognitive_engine_reply_accepted": True}
    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", lambda *_a, **_k: "")
    response = await chat_refusals._fail_closed_on_an_unproven_output_contract(
        _final_reply="",
        _live_turn_contract=lambda **fields: fields,
        _live_turn_trace=trace,
        final_live_turn_contract={"final_requested_output_contract_proven": True, "full_mind_path": True},
        lane_status="ready",
        semantic_message="Anything you'd like to share?",
        session_id="this session",
    )
    payload = json.loads(response.body)
    assert payload["status"] == "no_reply_after_terminal_checks"
    assert payload["response"] == "" and payload["said_by"] == "runtime"
    assert trace["cognitive_engine_reply_accepted"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["matched", "wrong_request", "wrong_form", "wrong_contract", "benchmark"])
async def test_terminal_recovery_preserves_request_custody_and_output_form(monkeypatch, variant):
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, bind_turn_evidence_custody
    from interface.routes import chat, chat_no_reply, chat_preflight, chat_refusals

    question = "What is 23 times 17? Reply in one sentence."
    sent = []

    async def complete(exchange_id, user, answer, **_kwargs):
        sent.append((exchange_id, user, answer))

    async def emit(*_args, **_kwargs):
        return None

    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", emit)
    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", lambda *_a, **_k: "")
    with bind_turn_evidence_custody(session_id="s", turn_id="t") as custody:
        request = "What is 23 times 19?" if variant == "wrong_request" else question
        answer = "The result is 391. I multiplied 23 by 17." if variant == "wrong_form" else "The answer is 391."
        custody.record_complete_answer(CompleteRuntimeAnswer(request, answer, "verified_arithmetic_claim", "computed"))
        response = await chat_refusals._fail_closed_on_an_unproven_output_contract(
            _final_reply="An unverified draft.",
            _live_turn_contract=lambda **fields: fields,
            _live_turn_trace={},
            final_live_turn_contract={
                "final_requested_output_contract_proven": False,
                "final_requested_output_contract_required": True,
                "final_requested_output_contract_kind": "json" if variant == "wrong_contract" else "sentence_count",
            },
            lane_status={},
            semantic_message=question,
            session_id="s",
            is_benchmark=variant == "benchmark",
            pending_exchange_id="exchange",
        )
    payload = json.loads(response.body)
    if variant == "matched":
        assert sent == [("exchange", question, "The answer is 391.")]
        assert payload["response"] == "The answer is 391."
        assert payload["live_turn_contract"]["recovered_from"] == "requested_output_contract_not_proven"
    else:
        assert response.status_code == (503 if variant == "benchmark" else 200)
        assert payload["response"] == "" and payload["said_by"] == "runtime"
        assert not sent
