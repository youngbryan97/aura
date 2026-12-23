"""A turn that ends with no reply of hers carries the runtime's notice, not a sentence in her voice.

On 17 November at 07:33 Bryan asked "Anything you notice about how you are
running right now?" and got "I couldn't get to an answer I'd stand behind on
that one", the runtime's apology, sent as her reply and kept in her
conversation as something she had said; it went out seven times in the week
before. The lane's lines were the same kind, with her mood put in front:
"Ugh, the local answer path failed before producing a coherent reply. I'm
restarting it instead of pretending that was a real answer." Bryan's rule of
13 November is that the runtime's text never stands in her voice.

Now each of those exits returns an empty reply and a notice, the window draws
the notice as the runtime's, her voice says nothing, and the exchange keeps
the person's words with no reply of hers.
"""
from __future__ import annotations

import ast
import json
import re

import pytest

from core.conversation.runtime_notice import (
    NO_REPLY_FORMED,
    is_no_reply,
    is_the_runtimes_notice,
    no_reply_fields,
    notice_with_what_was_held,
    the_runtimes_notice,
)

#: A sentence in her first person, or a mood put in front of one.
_IN_HER_VOICE = re.compile(r"\b(?:I|I'm|I'd|I'll|me|my|myself)\b|^(?:Ugh|Mmm|Hmm)\b")


def test_the_fields_say_nothing_in_her_voice():
    fields = no_reply_fields("Her model is still loading.")
    assert fields["response"] == ""
    assert fields["notice"] == "Her model is still loading."
    assert fields["said_by"] == "runtime"
    assert fields["response_confidence"] == "failed"
    assert is_no_reply(fields)
    assert not is_no_reply({"response": "Hello.", "notice": "x"})


def test_what_the_runtime_held_goes_under_its_own_heading():
    said = notice_with_what_was_held(NO_REPLY_FORMED, "50,847,899")
    assert said.startswith(NO_REPLY_FORMED)
    assert said.endswith("What the runtime held for it:\n50,847,899")
    assert notice_with_what_was_held("", "") == NO_REPLY_FORMED


@pytest.mark.parametrize(
    "lane, kwargs",
    [
        ({"state": "failed", "last_failure_reason": "mlx_runtime_unavailable:boom"}, {}),
        ({"state": "failed", "last_failure_reason": "model_load_headroom"}, {}),
        ({"state": "warming"}, {"status_override": "warming_timeout"}),
        ({"state": "warming"}, {"status_override": "warming_failed"}),
        ({"state": "ready"}, {"timed_out": True}),
        ({"state": "recovering"}, {}),
        ({"state": "failed"}, {}),
        ({"state": "warming", "conversation_ready": False}, {}),
    ],
)
def test_the_lane_notices_are_the_runtimes(lane, kwargs):
    from interface.routes import chat

    said = chat._lane_status_message_body(lane, **kwargs)
    assert said and said[0].isupper(), said
    assert not _IN_HER_VOICE.search(said), said


@pytest.mark.parametrize(
    "lane",
    [
        {"last_failure_reason": "foreground_timeout"},
        {"warmup_in_flight": True},
        {"readiness_blockers": ["worker_not_alive"]},
        {"readiness_blockers": ["something_without_words"]},
        {"last_failure_reason": "no_reply"},
        {"last_failure_reason": "odd_condition"},
    ],
)
def test_why_there_is_no_answer_is_the_runtimes(lane):
    from interface.routes.chat_refusals import _why_there_is_no_answer

    said = _why_there_is_no_answer(lane)
    assert said
    assert not _IN_HER_VOICE.search(said), said


def test_the_error_notice_names_the_error_and_nothing_of_hers():
    from interface.routes.chat_reply_shaping import _grounded_chat_failure_reply

    said = _grounded_chat_failure_reply("TypeError")
    assert "TypeError" in said
    assert not _IN_HER_VOICE.search(said)


def test_an_empty_answer_at_the_boundary_becomes_a_notice():
    from fastapi.responses import JSONResponse

    from interface.routes.chat_delivery import _report_an_empty_answer_as_one

    response = JSONResponse({"response": "", "status": "ok"})
    payload = json.loads(bytes(response.body).decode())
    reported = _report_an_empty_answer_as_one(response, payload)
    out = json.loads(bytes(reported.body).decode())
    assert out["response"] == ""
    assert out["notice"] == NO_REPLY_FORMED
    assert out["response_confidence"] == "failed"
    assert out["status"] == "empty_answer_withheld:ok"


def test_a_notice_is_delivered_as_a_failed_turn():
    """The window draws a failed turn as the runtime's; a completed one as hers."""
    from interface.routes.chat_delivery import _chat_delivery_state_for_response

    payload = {"status": "timeout", **no_reply_fields("The time for this reply ran out before it finished.")}
    assert _chat_delivery_state_for_response(payload, 200).value == "failed"
    payload = {"status": "desktop_full_mind_contract_not_proven", **no_reply_fields("x")}
    assert _chat_delivery_state_for_response(payload, 200).value == "failed"


async def test_a_complete_native_answer_survives_a_lane_failure(monkeypatch):
    from core.conversation.answer_provenance import select_prior_delivered_answer
    from core.epistemics.checked_answer import answer_from_calculation
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, bind_turn_evidence_custody
    from core.verify.turn_receipt import current_receipt, record_response_path
    from interface.routes import chat, chat_no_reply, chat_preflight
    from interface.routes.chat_delivery import _chat_delivery_state_for_response

    message = "71 * 33 = ?"
    completions = []

    async def complete(exchange_id, request, reply, *, record_experience, exchange_metadata):
        completions.append((exchange_id, request, reply, record_experience, exchange_metadata))

    async def receipt(*args, **kwargs):
        return None

    async def unexpected(*args, **kwargs):
        pytest.fail("Recovery should use the complete computational result")

    monkeypatch.setattr(chat, "_anything_better_than_giving_up", unexpected)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)
    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    with bind_turn_evidence_custody(session_id="test-session", turn_id="test-turn") as custody:
        native = await chat_preflight._read_native_chat_answer(message, answer_from_calculation(message))
        assert native is not None and native.text == "2343"
        record_response_path("generation_timed_out", model_generation=True)
        response = await chat_no_reply.what_a_turn_with_no_reply_returns(
            semantic_message=message, original_message=message, session_id="test-session",
            pending_exchange_id="exchange", status="timeout", reason="test_timeout", lane={"state": "failed"},
            reply_source="live", is_benchmark=False, budget_s=0, live_turn_contract=lambda **kwargs: kwargs,
        )
        payload = json.loads(response.body)
        assert payload["response"] == "2343"
        assert payload["response_confidence"] == "computed" and not is_no_reply(payload)
        assert _chat_delivery_state_for_response(payload, response.status_code).value == "completed"
        assert current_receipt().model_generation
        [completion] = completions
        assert completion[:4] == ("exchange", message, "2343", False)
        prior = select_prior_delivered_answer(
            [{"session_id": "test-session", "aura": payload["response"], **completion[4]}],
            session_id="test-session",
        )
        assert prior is not None and prior.turn_id == "test-turn"
        assert prior.model_native_inference is False
        alternate = "Find the product."
        assert custody.complete_answer("71 * 34") is None
        assert custody.complete_answer(message, semantic_request=alternate).text == "2343"
        custody.record_complete_answer(CompleteRuntimeAnswer(alternate, native.text, native.status, "computed"))
        assert custody.complete_answer(message, semantic_request=alternate).text == "2343"
        custody.record_complete_answer(CompleteRuntimeAnswer(message, "a different answer", "other_result", "observed"))
        assert custody.complete_answer(message) is None
        assert custody.complete_answer(message, semantic_request=alternate) is None
    assert custody.complete_answer(message) is None


async def test_the_exchange_keeps_the_persons_words_and_no_reply_of_hers(monkeypatch):
    from core.conversation.delivered_history import _attested_pairs
    from core.utils.injected_blocks import GROUNDING_STAMP, _PAYLOAD_STAMP_KEY
    from interface.routes import chat_no_reply, chat_preflight

    async def persisted(**_kwargs):
        return "committed"

    monkeypatch.setattr(chat_preflight, "_persist_pending_conversation_user", persisted)
    log = chat_preflight._conversation_log
    before = list(log)
    try:
        log.append({"id": "x-unanswered", "user": "How are you running?", "aura": "", "status": "pending",
                    "user_persisted": True})
        state = await chat_no_reply.close_unanswered("x-unanswered", "How are you running?", notice="Her model is still loading.")
        entry = next(item for item in log if item.get("id") == "x-unanswered")
        assert state == "committed"
        assert entry["aura"] == ""
        assert entry["unanswered"] is True
        assert entry["status"] == "complete"
        assert entry["metadata"]["runtime_notice"] == "Her model is still loading."
        # Nothing of the notice reaches her as a turn of her own.
        assert _attested_pairs([dict(entry, **{_PAYLOAD_STAMP_KEY: GROUNDING_STAMP})]) == []
    finally:
        log[:] = before


async def test_lane_failure_reads_the_request_and_keeps_the_original_turn(monkeypatch):
    from interface.routes import chat, chat_no_reply, chat_preflight

    async def persisted(*_args, **_kwargs):
        return "committed"

    async def persist_notice(exchange_id, session, user, notice, **_kwargs):
        recorded.append((exchange_id, session, user, notice))
        return "committed"

    monkeypatch.setattr(chat, "_emit_chat_output_receipt", persisted)
    monkeypatch.setattr(chat_preflight, "_persist_pending_conversation_user", persisted)
    monkeypatch.setattr(chat_no_reply, "_persist_terminal_notice", persist_notice)
    log = chat_preflight._conversation_log
    before = list(log)
    recorded = []
    original = "I'm Ana. What is the status of the build?"
    semantic = "What is the status of the build?"
    session = "lane-failure-session"

    def held(message, *, session_id, include_tool_observations, include_partial_self):
        assert (message, session_id) == (semantic, session)
        assert include_tool_observations and include_partial_self
        return "No current build result."

    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", held)
    capture, token = chat_preflight.bind_terminal_exchanges()
    try:
        exchange_id = await chat_preflight._begin_logged_exchange(original, session_id=session)
        response = await chat._the_lane_formed_no_reply(
            {"state": "failed"}, status="conversation_unavailable",
            user_message=original, semantic_message=semantic, session_id=session,
        )
        payload = json.loads(response.body)
        assert is_no_reply(payload)
        assert "No current build result." in payload["notice"]
        assert exchange_id == capture.primary_exchange_id and list(capture.exchanges) == [exchange_id]
        assert await chat_preflight.finalize_terminal_exchanges(capture, payload)
        assert recorded == [(exchange_id, session, original, payload["notice"])]
        entry = next(item for item in log if item["id"] == exchange_id)
        assert entry["user"] == original and entry["unanswered"] and entry["aura"] == ""
    finally:
        chat_preflight.reset_terminal_exchanges(token)
        log[:] = before


async def test_lane_failure_can_recover_a_native_answer_keyed_by_the_original_request(monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.epistemics.checked_answer import answer_from_calculation
    from interface.routes import chat, chat_preflight

    original = "I'm Ana. What is 71 * 33?"
    semantic = "What is 71 * 33?"
    session = "native-session"
    completed = []

    async def complete(exchange, message, text, **_kwargs):
        completed.append((exchange, message, text))

    async def receipt(*_args, **_kwargs):
        pass

    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)
    with bind_turn_evidence_custody(session_id=session, turn_id="native-turn") as custody:
        answer = await chat_preflight._read_native_chat_answer(original, answer_from_calculation(semantic))
        assert answer is not None and custody.complete_answer(semantic) is None
        response = await chat._the_lane_formed_no_reply(
            {"state": "failed"}, status="conversation_unavailable", pending_exchange_id="exchange",
            user_message=original, semantic_message=semantic, session_id=session,
        )
    assert json.loads(response.body)["response"] == answer.text
    assert completed == [("exchange", original, answer.text)]


async def test_a_turn_her_engine_could_not_serve_holds_no_words_of_hers(monkeypatch):
    from interface.routes import chat, chat_no_reply

    receipts: list[tuple[str, dict]] = []

    async def receipt(text, **kwargs):
        receipts.append((text, kwargs))

    async def silent_ladder(message, *, reason, budget_s=None):
        return ""

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "")
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _m: "")
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", silent_ladder)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)

    response = await chat_no_reply.what_a_turn_with_no_reply_returns(
        semantic_message="Anything you notice about how you are running right now?",
        original_message="Anything you notice about how you are running right now?",
        session_id="s", pending_exchange_id=None, status="desktop_cognitive_engine_unavailable",
        reason="desktop_cognitive_engine_required_no_reply", lane={"state": "failed"},
        reply_source="desktop_cognitive_engine_required_no_reply", is_benchmark=False, budget_s=1.0,
        live_turn_contract=lambda **kwargs: dict(kwargs),
    )
    out = json.loads(bytes(response.body).decode())
    assert out["response"] == ""
    assert out["notice"] == NO_REPLY_FORMED
    assert out["said_by"] == "runtime"
    assert receipts and receipts[0][1]["target"] == "notice"


async def test_what_the_runtime_held_is_shown_as_its_own(monkeypatch):
    from interface.routes import chat, chat_no_reply

    async def receipt(text, **kwargs):
        return None

    async def ladder(message, *, reason, budget_s=None):  # pragma: no cover - must not be asked
        raise AssertionError("the ladder is asked only when the runtime holds nothing")

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "7919 × 6421 = 50,847,899")
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", ladder)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)

    response = await chat_no_reply.what_a_turn_with_no_reply_returns(
        semantic_message="7919 times 6421?", original_message="7919 times 6421?", session_id="s",
        pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="r",
        lane={}, reply_source="r", is_benchmark=False, budget_s=1.0, live_turn_contract=lambda **kwargs: dict(kwargs),
    )
    out = json.loads(bytes(response.body).decode())
    assert out["response"] == ""
    assert out["notice"].endswith("What the runtime held for it:\n7919 × 6421 = 50,847,899")


@pytest.mark.parametrize("extra", ["", " I will send the document later today."])
async def test_what_the_smaller_model_wrote_is_its_answer(monkeypatch, extra):
    from hashlib import sha256

    from core.brain.generation_provenance import attributed_text
    from interface.routes import chat, chat_no_reply, chat_preflight

    capture = {}
    delivered = []
    generation = {"endpoint": "Brainstem", "model": "/private/models/compact-lane"}

    async def receipt(text, **kwargs):
        delivered.append(text)

    async def ladder(message, *, reason, budget_s=None):
        return attributed_text("Kobe's 81." + extra, generation)

    async def logged(*args, **kwargs):
        delivered.append(args[1])
        capture.update(kwargs["exchange_metadata"])
        return "committed"

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "")
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _m: "")
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", ladder)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)
    monkeypatch.setattr(chat_preflight, "_log_exchange", logged)

    response = await chat_no_reply.what_a_turn_with_no_reply_returns(
        semantic_message="Bam or Kobe?", original_message="Bam or Kobe?", session_id="s",
        pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="r",
        lane={}, reply_source="r", is_benchmark=False, budget_s=1.0, live_turn_contract=lambda **kwargs: dict(kwargs),
    )
    out = json.loads(bytes(response.body).decode())
    assert out["response"] == "Kobe's 81."
    assert delivered == [out["response"], out["response"]]
    assert out["live_turn_contract"]["delivered_reply_sha256"] == sha256(out["response"].encode()).hexdigest()
    assert out["response_confidence"] == "fallback"
    assert "notice" not in out
    expected = {"endpoint": "Brainstem", "model": "compact-lane", "attribution": "router_configuration"}
    assert capture == {"response_confidence": "fallback", "fallback_generation": expected}
    assert out["live_turn_contract"]["fallback_generation"] == expected
    assert out["live_turn_contract"]["model_generation_used"] is True


@pytest.mark.parametrize(("draft", "only_promise"), [
    ("Rain sounds soothing.", False),
    ("Rain sounds soothing. I will send the document later today.", False),
    ("I will send the document later today.", True),
    ("  I will send the document later today.  ", True),
])
async def test_a_fallback_that_misses_the_requested_output_is_not_saved_as_a_reply(monkeypatch, draft, only_promise):
    from unittest.mock import AsyncMock

    from interface.routes import chat, chat_no_reply, chat_preflight

    question = "Why does rain sound soothing?" if only_promise else (
        "In exactly two sentences, explain why listening to rain from indoors feels calming."
    )
    monkeypatch.setattr(chat_no_reply, "read_what_the_runtime_held", AsyncMock(return_value=""))
    monkeypatch.setattr(chat_no_reply, "_remaining_evidence", lambda _text: "")
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", AsyncMock(return_value=draft))
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", AsyncMock())
    monkeypatch.setattr(chat_no_reply, "close_unanswered", AsyncMock())
    log_exchange = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", log_exchange)

    response = await chat_no_reply.what_a_turn_with_no_reply_returns(
        semantic_message=question, original_message=question, session_id="s",
        pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="engine",
        lane={}, reply_source="engine", is_benchmark=False, budget_s=1.0,
        live_turn_contract=lambda **kwargs: kwargs,
    )

    payload = json.loads(response.body)
    assert not payload["response"] and payload["said_by"] == "runtime"
    assert payload["live_turn_contract"]["model_generation_used"] is True
    if not only_promise:
        assert payload["live_turn_contract"]["rejected_fallback_output_contract"] == [
            "missing_requested_sentence_count",
        ]
    assert "I will send" not in str(payload)
    chat_no_reply.close_unanswered.assert_awaited_once()
    assert chat._emit_chat_output_receipt.await_args.kwargs["cause"] == "runtime_notice"
    log_exchange.assert_not_awaited()


@pytest.mark.parametrize("recovered", [True, False])
async def test_unanswered_tool_observations_leave_local_language_recovery_available(monkeypatch, recovered):
    from interface.routes import chat, chat_no_reply, chat_preflight

    question = "How would you describe what you can do in your own terms?"
    outside = "An unsolicited opinion about this software."
    calls = []

    async def ladder(message, *, reason, budget_s=None):
        calls.append((message, budget_s))
        return "I can describe the capabilities I have evidence for." if recovered else ""

    async def record(*args, **kwargs):
        return "committed"

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_is_simple_affect_check_request", lambda _: False)
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _: "")
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", ladder)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", record)
    monkeypatch.setattr(chat_no_reply, "close_unanswered", record)
    monkeypatch.setattr(chat_preflight, "_log_exchange", record)
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "web_search", "ok": True,
                  "observed_content": f"<UNTRUSTED id=123abc label='source'>{outside}"},),
    )

    response = await chat_no_reply.what_a_turn_with_no_reply_returns(
        semantic_message=question, original_message=question, session_id="s",
        pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="engine",
        lane={}, reply_source="engine", is_benchmark=False, budget_s=1.0,
        live_turn_contract=lambda **kwargs: kwargs,
    )

    result = json.loads(response.body)
    assert calls == [(question, 1.0)]
    assert outside not in str(result)
    assert "UNTRUSTED" not in str(result)
    if recovered:
        assert result["response_confidence"] == "fallback"
        assert result["response"] and "notice" not in result
    else:
        assert result["said_by"] == "runtime" and not result["response"]
        assert "returned source material" in result["notice"]


async def test_partial_operational_evidence_survives_to_local_reply_recovery(monkeypatch):
    from hashlib import sha256
    from unittest.mock import AsyncMock

    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat, chat_no_reply, chat_preflight

    question = "How do you interpret my requests, and what do you find difficult about mine?"
    observed = "I bind inputs to the registered operation schema."
    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_is_simple_affect_check_request", lambda _: False)
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _: "")
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", AsyncMock())
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    monkeypatch.setattr("core.brain.observable_grounding.observable_blocks", AsyncMock(return_value=[]))

    async def ladder(message, **_):
        assert message == question
        assert await chat._readings_for(question) == ["## Operational identity observed on this turn\n" + observed]
        assert await chat._readings_for("a different message") == []
        return "I can explain how I bind a request. I have no measurement of how difficult yours are."

    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", ladder)
    with bind_turn(TurnOutcome()) as turn:
        turn.record_receipt("operational_self_description", {
            "utterance_digest": sha256(question.encode()).hexdigest(), "description": observed,
        })
        response = await chat_no_reply.what_a_turn_with_no_reply_returns(
            semantic_message=question, original_message=question, session_id="s",
            pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="engine",
            lane={}, reply_source="engine", is_benchmark=False, budget_s=1.0,
            live_turn_contract=lambda **kwargs: kwargs,
        )
    payload = json.loads(response.body)
    assert payload["response_confidence"] == "fallback" and "bind a request" in payload["response"]
    assert "notice" not in payload


def test_no_exit_of_the_chat_route_writes_the_old_sentences():
    """The sentences are gone from every module that serves a turn."""
    from pathlib import Path

    retired = (
        "I couldn't get to an answer I'd stand behind",
        "I hit an error before a coherent answer formed",
        "I couldn't get my full attention onto that one",
        "I couldn't confirm that my answer matched",
        "That one took me longer than I'm willing",
        "I couldn't put together a better version",
        "Nothing came back from my own reasoning",
    )
    for path in sorted(Path("interface/routes").glob("chat*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        documented = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body and isinstance(node.body[0], ast.Expr)
        }
        # What a module could send: its string literals, not its docstrings
        # and comments, which record the incidents these sentences caused.
        said = [
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in documented
        ]
        for sentence in retired:
            assert not any(sentence in text for text in said), f"{path}: {sentence}"
        assert "_mood_prefix" not in {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}, path


@pytest.mark.asyncio
async def test_the_last_resort_leaves_the_boundary_as_a_notice():
    import asyncio

    from fastapi.responses import JSONResponse

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from interface.routes.chat_delivery import _no_empty_answer_leaves_this_boundary

    with bind_turn_evidence_custody(session_id="session", turn_id="current"):
        # The HTTP boundary receives bytes, and the repair may have run in a child.
        said = await asyncio.create_task(asyncio.to_thread(the_runtimes_notice, "A verified result"))
        response = _no_empty_answer_leaves_this_boundary(JSONResponse(
            {"response": said, "status": "cognitive_engine", "response_confidence": "degraded"},
            headers={"X-Trace-Test": "retained"},
        ))
    out = json.loads(bytes(response.body).decode())
    assert out["response"] == ""
    assert out["notice"] == said
    assert out["said_by"] == "runtime"
    assert out["response_confidence"] == "failed"
    assert response.headers["X-Trace-Test"] == "retained"
    assert not is_the_runtimes_notice(str(said))


def test_quoting_the_notice_does_not_turn_an_answer_into_a_runtime_failure():
    from fastapi.responses import JSONResponse

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from interface.routes.chat_delivery import _no_empty_answer_leaves_this_boundary

    with bind_turn_evidence_custody(session_id="session", turn_id="earlier"):
        earlier_notice = str(the_runtimes_notice("A prior result"))
    with bind_turn_evidence_custody(session_id="session", turn_id="current"):
        for quoted in (earlier_notice, NO_REPLY_FORMED + " Here is what that label means."):
            response = JSONResponse({"response": quoted, "status": "cognitive_engine"})
            assert _no_empty_answer_leaves_this_boundary(response) is response


def test_her_voice_shaping_leaves_the_runtimes_notice_alone():
    from interface.routes.chat_desktop_repair import _apply_aura_voice_shaping
    from interface.routes.chat_lane_bookkeeping import _apply_aura_voice_shaping_compat

    said = the_runtimes_notice("50,847,899")
    assert _apply_aura_voice_shaping(said, "7919 times 6421?") is said
    assert _apply_aura_voice_shaping_compat(said, "7919 times 6421?") is said


def test_the_last_resort_is_the_notice():
    from interface.routes.chat_conversation_repair import _build_degraded_live_reply

    said = _build_degraded_live_reply({"mood": "fear"}, "what is the weather", reason="filtered_draft")
    assert said.startswith(NO_REPLY_FORMED)
    assert not _IN_HER_VOICE.search(said), said


def test_a_person_saying_huh_does_not_replace_her_reply():
    """A fixed reply chosen by phrases in the person's message replaced hers until 18 November."""
    from interface.routes.chat_reply_repair import _stabilize_user_facing_reply_architecture_self_assessment

    _, kept = _stabilize_user_facing_reply_architecture_self_assessment(
        "The demo slot routes through James, and regular users can apply later.", "Huh?"
    )
    assert "James" in kept
    assert not kept.startswith(NO_REPLY_FORMED)


def test_the_inference_gates_recovery_is_the_notice():
    """It wrote "I can't work through that right now — my language backend is temporarily unavailable on my side."
    as her reply, and Bryan was sent it on 17 November."""
    from core.brain.inference_gate import InferenceGate

    said = InferenceGate._user_facing_recovery_response("You should be able to google them.")
    assert said.startswith(NO_REPLY_FORMED)
    assert "google" not in said  # the prompt is never echoed
    assert not _IN_HER_VOICE.search(said), said


def test_the_unitary_phases_last_resort_is_the_notice():
    from core.phases.response_generation_unitary import UnitaryResponsePhase
    from core.state.aura_state import AuraState

    said = UnitaryResponsePhase._build_minimal_live_voice_reply(AuraState.default(), "what happened to the banks?")
    assert said.startswith(NO_REPLY_FORMED)
    assert not _IN_HER_VOICE.search(said), said


def test_no_floor_is_chosen_for_her_by_phrases_in_the_request():
    from core.conversation import response_reliability
    from core.synthesis import verified_answer_floor

    assert not hasattr(response_reliability, "reliability_floor_for_user")
    asked = "A live chat reply passes in headless testing but fails in the GUI. What coding checks would you run first?"
    assert verified_answer_floor(asked) == ""


async def test_memory_abort_is_read_from_this_turn_and_bypasses_a_second_generation(monkeypatch):
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat, chat_no_reply

    async def no_generation(*args, **kwargs):
        pytest.fail("foreground memory pressure already stopped this turn's generation")

    async def record(*args, **kwargs):
        return None

    monkeypatch.setattr(chat, "_anything_better_than_giving_up", no_generation)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", record)
    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", lambda *args, **kwargs: "")
    monkeypatch.setattr(chat_no_reply, "close_unanswered", record)
    with bind_turn(TurnOutcome("pressure")) as turn:
        turn.record_receipt("generation_aborted_memory_pressure", {"foreground": True})
        response = await chat_no_reply.what_a_turn_with_no_reply_returns(
            semantic_message="How are you?", original_message="How are you?", session_id="s",
            pending_exchange_id=None, status="desktop_cognitive_engine_unavailable", reason="engine",
            lane={}, reply_source="engine", is_benchmark=False, budget_s=1.0,
            live_turn_contract=lambda **kwargs: kwargs,
        )
    result = json.loads(response.body)
    assert result["said_by"] == "runtime" and not result["response"]
    assert result["reason"] == "memory_pressure_during_generation"
    assert "available memory was too low" in result["notice"]


def test_the_current_turn_can_explain_why_an_unbound_action_did_not_run(monkeypatch):
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat, chat_no_reply

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "")
    monkeypatch.setattr(chat, "_is_simple_affect_check_request", lambda _message: False)
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _message: "")

    message = "Read the file."
    detail = "The runtime left file_operation open. Open inputs include path."
    with bind_turn(TurnOutcome()) as turn:
        turn.record_receipt("capability_not_dispatched", {
            "tool": "file_operation", "reason": "unresolved_capability_inputs", "detail": detail,
        })
        assert chat_no_reply.what_the_runtime_held(message) == detail
    assert chat_no_reply.what_the_runtime_held(message) == ""


@pytest.mark.parametrize(("candidate", "detail"), [
    ("", "The whole-turn path ended before a reply formed."),
    ("An unproven draft.", "Her draft for this message was held back"),
])
async def test_the_whole_turn_guard_reports_whether_any_draft_formed(candidate, detail, monkeypatch):
    from interface.routes import chat_no_reply, chat_refusals

    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", lambda *_args, **_kwargs: "")
    response, proof = await chat_refusals._fail_closed_on_an_unproven_full_mind_contract(
        _final_reply=candidate, _full_mind_unproven=True, _live_turn_contract=lambda **fields: fields,
        _live_turn_trace={}, final_live_turn_contract={}, is_benchmark=False, lane_status={},
        semantic_message="Hello.", session_id="session",
    )
    payload = json.loads(response.body)
    assert payload["response"] == "" and payload["notice"].startswith(detail)
    assert proof["withheld_candidate"]["candidate_chars"] == len(candidate)


@pytest.mark.parametrize(("message", "session", "recovers"), [
    ("71 * 33 = ?", "session", True),
    ("71 * 33 = ? Answer in exactly three words.", "session", False),
    ("71 * 33 = ?", "other-session", False),
])
async def test_late_whole_turn_failure_checks_native_answer_custody_and_shape(
    monkeypatch, message, session, recovers,
):
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, bind_turn_evidence_custody
    from interface.routes import chat, chat_no_reply, chat_preflight, chat_refusals

    completions = []

    async def complete(exchange_id, request, reply, *, record_experience, exchange_metadata):
        assert exchange_metadata["answer_provenance"]["turn_id"] == "turn"
        completions.append((exchange_id, request, reply, record_experience))

    async def receipt(*args, **kwargs):
        return None

    monkeypatch.setattr(chat, "_emit_chat_output_receipt", receipt)
    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    monkeypatch.setattr(chat_no_reply, "what_the_runtime_held", lambda *_args, **_kwargs: "")
    with bind_turn_evidence_custody(session_id="session", turn_id="turn") as custody:
        custody.record_complete_answer(CompleteRuntimeAnswer(message, "2343", "native_integer_math", "computed"))
        response, _proof = await chat_refusals._fail_closed_on_an_unproven_full_mind_contract(
            _final_reply="An unproven draft.", _full_mind_unproven=True, _live_turn_contract=lambda **fields: fields,
            _live_turn_trace={}, final_live_turn_contract={}, is_benchmark=False, lane_status={},
            semantic_message="Find the product of the two integers.", original_message=message,
            session_id=session, pending_exchange_id="exchange",
        )
    payload = json.loads(response.body)
    if recovers:
        assert payload["response"] == "2343"
        assert payload["live_turn_contract"]["final_requested_output_contract_proven"]
        assert completions == [("exchange", message, "2343", False)]
    else:
        assert is_no_reply(payload)
        assert not completions


async def test_last_resort_reads_native_evidence_once_off_the_event_loop(monkeypatch):
    from threading import get_ident

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, current_turn_evidence_custody
    from interface.routes import chat, chat_no_reply

    loop_thread = get_ident()
    evidence_seen = []

    def observe(message):
        evidence_seen.append((message, get_ident(), current_turn_evidence_custody()))
        return ""

    async def empty(*args, **kwargs):
        return ""

    async def no_reply(**kwargs):
        return kwargs

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_is_simple_affect_check_request", lambda _message: False)
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", observe)
    monkeypatch.setattr(chat, "_anything_better_than_giving_up", empty)
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "A measured local result.")
    monkeypatch.setattr(chat_no_reply, "no_reply_response", no_reply)
    with bind_turn_evidence_custody(session_id="bounded-recovery", turn_id="turn-1") as custody:
        result = await chat_no_reply.what_a_turn_with_no_reply_returns(
            semantic_message="A question", original_message="A question", session_id="bounded-recovery",
            pending_exchange_id=None, status="timeout", reason="test_timeout", lane={}, reply_source="cortex",
            is_benchmark=False, budget_s=0, live_turn_contract=lambda **kwargs: kwargs,
        )

    [(message, thread, observed_custody)] = evidence_seen
    assert message == "A question" and thread != loop_thread and observed_custody is custody
    assert result["held"] == "A measured local result."


async def test_replacement_has_its_own_output_assessment():
    from hashlib import sha256

    from interface.routes.chat_no_reply import _fallback_delivery_contract

    original = {"final_requested_output_contract_satisfied": False,
                "final_requested_output_contract_reasons": ["unanswered_question_part"]}
    question = "Describe the ocean in exactly two sentences."
    delivered = "The ocean is deep. Its tides vary."
    measured = _fallback_delivery_contract(original, question, delivered)
    assert measured["delivered_reply_sha256"] == sha256(delivered.encode()).hexdigest()
    assert measured["final_requested_output_contract_proven"]
    assert measured["final_requested_output_contract_required"]
    assert not measured["full_mind_path"]
    assert measured["rejected_candidate_output_contract"]["reasons"] == ["unanswered_question_part"]
    assert not _fallback_delivery_contract(measured, question, "The ocean is deep.")[
        "final_requested_output_contract_satisfied"
    ]


@pytest.mark.parametrize("case", ["control_only", "ordinary_prose", "clarification", "other_request", "required_shape"])
async def test_terminal_control_only_draft_can_deliver_an_already_checked_answer(monkeypatch, case):
    from fastapi.responses import JSONResponse

    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, bind_turn_evidence_custody
    from interface.routes import chat, chat_no_reply, chat_preflight

    completed = []

    async def complete(exchange, message, text, **_kwargs):
        completed.append((exchange, message, text))

    async def emit(*_args, **_kwargs):
        pass

    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    monkeypatch.setattr(chat, "_emit_chat_output_receipt", emit)
    message = "What is 71 times 33?"
    payload = {"response": "⟦affordance:show_sketch prompt=orca⟧"}
    if case == "ordinary_prose":
        payload["response"] += " The answer is 2343."
    if case == "clarification":
        payload["awaiting_input"] = True
    if case == "required_shape":
        payload["live_turn_contract"] = {"final_requested_output_contract_kind": "json"}
    dormant = JSONResponse(payload)
    with bind_turn_evidence_custody(session_id="native-session", turn_id="native-turn") as custody:
        request = "What is 77 times 33?" if case == "other_request" else message
        custody.record_complete_answer(CompleteRuntimeAnswer(request, "2343", "native_integer_math", "computed"))
        result = await chat_no_reply.recover_discarded_control_reply(
            dormant, message, exchange_id="exchange", session_id="native-session",
        )
    if case == "control_only":
        delivered = json.loads(result.body)
        assert delivered["response"] == "2343"
        assert delivered["live_turn_contract"]["response_authority_kind"] == "native_runtime_result"
        assert delivered["live_turn_contract"]["model_generation_used"] is False
        assert completed == [("exchange", message, "2343")]
    else:
        assert result is dormant
        assert not completed
