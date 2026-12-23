"""How a chat turn ends when no reply of hers formed.

Every exit of the chat route that had nothing of hers to send used to write
a sentence for her: the giving-up line, the lane's status lines with a mood
put in front ("Ugh, ..."), the error floor's line. This module is the one
place those exits go now. The turn returns an empty reply and the runtime's
notice (core/conversation/runtime_notice.py), and the exchange keeps the
person's words with no reply of hers.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any

from fastapi.responses import JSONResponse

from core.container import ServiceContainer
from core.conversation.runtime_notice import NO_REPLY_FORMED, RUNTIME, is_no_reply, no_reply_fields
from core.runtime.errors import record_degradation
from core.runtime.executors import off_the_loop, run_interactive_cpu
from interface.routes import chat_memory_state as _chat_memory_state
from interface.routes import chat_preflight as _chat_preflight
from interface.routes.chat_common import (
    _CHAT_RECOVERABLE_ERRORS,
    _CHAT_REQUEST_PRINCIPAL,
    _CHAT_REQUEST_SURFACE,
)

logger = logging.getLogger("Aura.Server.Chat")


async def close_unanswered(
    exchange_id: str | None, user_message: str, *, notice: str, binding_reply_to: str = "", work_subject_id: str = "",
) -> str:
    """Keep the person's message as an exchange with no reply of hers.

    Under the delivery boundary the exchange is held until the turn is
    sealed, and the boundary calls this again with the sealed notice. The
    person's turn was written durably when the exchange opened; it is written
    here only if that write had failed.
    """
    capture = _chat_preflight._TERMINAL_EXCHANGES.get()
    if capture is not None:
        exchange_id = exchange_id or capture.primary_exchange_id
        if exchange_id in capture.exchanges:
            capture.exchanges[exchange_id]["record_experience"] = False
            return "pending_terminal_delivery"
    async with _chat_memory_state._get_convo_lock():
        target = next(
            (entry for entry in reversed(_chat_preflight._conversation_log)
             if exchange_id and str(entry.get("id") or "") == str(exchange_id)),
            None,
        )
        if target is not None and str(target.get("aura") or "").strip():
            return "committed" if target.get("user_persisted") else "pending"
        if target is None:
            principal_id, principal_surface = _chat_memory_state._chat_memory_identity()
            target = {
                "id": exchange_id or _chat_preflight._new_exchange_id(),
                "timestamp": _chat_preflight._utc_now_iso(),
                "user": str(user_message or ""),
                "principal_id": principal_id,
                "principal_surface": principal_surface,
                "session_id": str(_chat_preflight._CHAT_REQUEST_SESSION.get() or "")[:64],
                "user_persisted": False,
            }
            _chat_preflight._conversation_log.append(target)
        metadata = dict(target.get("metadata") or {}) if isinstance(target.get("metadata"), dict) else {}
        metadata["runtime_notice"] = str(notice or "")
        if binding_reply_to:
            metadata["binding_reply_to"] = binding_reply_to
        if work_subject_id:
            metadata["work_subject_id"] = work_subject_id
        target.update({"aura": "", "status": "complete", "unanswered": True,
                       "completed_at": _chat_preflight._utc_now_iso(), "metadata": metadata})
        _chat_preflight._trim_conversation_log_locked()
        persisted = bool(target.get("user_persisted"))
        recorded = (str(target.get("id") or ""), str(target.get("user") or ""), str(target.get("session_id") or ""))
    if persisted:
        return "committed"
    state = await _chat_preflight._persist_pending_conversation_user(
        exchange_id=recorded[0], user_message=recorded[1], session_id=recorded[2],
    )
    async with _chat_memory_state._get_convo_lock():
        target["user_persisted"] = state == "committed"
        target["user_persistence_state"] = state
    return state


async def _persist_terminal_notice(
    exchange_id: str, session: str, user: str, notice: str, *, binding_reply_to: str = "", work_subject_id: str = "",
) -> str:
    """Commit the UI record after its user turn settles."""
    scope = _chat_preflight._chat_principal_scope_kwargs()
    if not scope:
        return "committed"
    persistence = ServiceContainer.get("persistence", default=None)
    write = getattr(persistence, "record_terminal_notice", None)
    if not callable(write):
        return "failed"
    fields = {"exchange_id": exchange_id, "session_id": session, "user": user, "notice": notice, **scope}
    if binding_reply_to:
        fields["binding_reply_to"] = binding_reply_to
    if work_subject_id:
        fields["work_subject_id"] = work_subject_id
    record = _chat_preflight._start_durable_conversation_write(
        operation_id=f"{exchange_id}:terminal_notice", payload=fields, operation=lambda: write(**fields),
    )
    return await _chat_preflight._await_durable_conversation_write(record)


def ongoing_screen_work_notice_id(payload: dict[str, Any]) -> str:
    """Read the Work identity carried by a successful runtime progress notice."""
    from interface.routes.chat_work_beside import UNDER_WAY

    if payload.get("status") != UNDER_WAY or payload.get("said_by") != RUNTIME or not is_no_reply(payload):
        return ""
    data = payload.get("data")
    result = data.get("desktop_result") if isinstance(data, dict) else None
    if not isinstance(result, dict) or result.get("status") != UNDER_WAY or result.get("ok") is not True:
        return ""
    work_id = result.get("work_id")
    return work_id if isinstance(work_id, str) and re.fullmatch(r"desktop:[0-9a-f]{12}", work_id) else ""


async def close_unanswered_exchanges(capture: Any, payload: dict[str, Any]) -> bool:
    """The delivery boundary's close of a sealed turn that carried a notice and no reply."""
    notice = str(payload.get("notice") or "")
    key = payload.get("idempotency_key")
    continuation = payload.get("binding_continuation")
    reply_key = key if (payload.get("awaiting_input") is True and isinstance(continuation, dict)
                        and isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,240}", key)) else ""
    history_exchange_id = payload.get("history_exchange_id")
    work_id = ongoing_screen_work_notice_id(payload)
    token = _chat_preflight._TERMINAL_EXCHANGES.set(None)
    committed = True
    try:
        for exchange_id, entry in capture.exchanges.items():
            principal_token = _CHAT_REQUEST_PRINCIPAL.set(entry["principal"])
            surface_token = _CHAT_REQUEST_SURFACE.set(entry["surface"])
            session_token = _chat_preflight._CHAT_REQUEST_SESSION.set(entry["session"])
            try:
                user = str(entry["user"])
                reply_to = reply_key if entry["surface"] == "owner" else ""
                subject = work_id if exchange_id == history_exchange_id and entry["surface"] == "owner" else ""
                fields = {"work_subject_id": subject} if subject else {}
                state = await close_unanswered(exchange_id, user, notice=notice, binding_reply_to=reply_to, **fields)
                if state == "committed":
                    state = await _persist_terminal_notice(
                        exchange_id, str(entry["session"]), user, notice, binding_reply_to=reply_to, **fields,
                    )
                    if subject and state == "committed":
                        entry["metadata"] = {**(entry.get("metadata") or {}), "work_subject_id": subject}
            finally:
                _chat_preflight._CHAT_REQUEST_SESSION.reset(session_token)
                _CHAT_REQUEST_SURFACE.reset(surface_token)
                _CHAT_REQUEST_PRINCIPAL.reset(principal_token)
            committed = committed and state == "committed"
    finally:
        _chat_preflight._TERMINAL_EXCHANGES.reset(token)
    return committed


async def no_reply_response(
    *,
    why: str = NO_REPLY_FORMED,
    held: str = "",
    status: str,
    user_message: str = "",
    pending_exchange_id: str | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    path: str = "",
    **fields: Any,
) -> JSONResponse:
    """The response of a turn that ends with no reply of hers, and its exchange closed as unanswered."""
    from .chat import _emit_chat_output_receipt

    notice = no_reply_fields(why, held=held)
    if pending_exchange_id or user_message:
        try:
            await close_unanswered(pending_exchange_id, user_message, notice=notice["notice"])
        except _CHAT_RECOVERABLE_ERRORS as exc:
            record_degradation("chat.unanswered_exchange", exc, action="served the notice without closing its exchange")
    response = no_reply_payload(why=why, held=held, status=status, status_code=status_code, headers=headers, **fields)
    confidence = _notice_confidence({**fields, "status": status, **notice}, status_code)
    await _emit_chat_output_receipt(
        notice["notice"], cause="runtime_notice", origin="runtime", target="notice",
        metadata={"status": status, "reason": str(fields.get("reason") or ""), "path": path or status,
                  "response_confidence": confidence},
    )
    return response


def no_reply_payload(
    *,
    why: str = NO_REPLY_FORMED,
    held: str = "",
    status: str,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    **fields: Any,
) -> JSONResponse:
    """The same response for an exit that cannot wait; the delivery boundary closes its exchange."""
    notice = no_reply_fields(why, held=held)
    payload = {**fields, "status": status, **notice}
    payload["response_confidence"] = confidence = _notice_confidence(payload, status_code)
    if confidence == "observed":
        logger.info("Chat delivered a progress notice (%s).", status)
    elif confidence == "awaiting_input":
        logger.info("Chat awaiting input (%s): %s", status, notice["notice"][:240])
    else:
        logger.warning("No reply of hers formed (%s): %s", status, notice["notice"][:240])
    return JSONResponse(payload, status_code=status_code, headers=headers)


def _notice_confidence(payload: dict[str, Any], status_code: int) -> str:
    if 200 <= status_code < 300 and ongoing_screen_work_notice_id(payload):
        return "observed"
    return "awaiting_input" if payload.get("awaiting_input") is True else "failed"


async def recover_discarded_control_reply(
    response: Any, message: str, *, exchange_id: str | None, session_id: str,
) -> Any:
    """Recover a checked answer when the public draft would vanish at the visibility boundary."""
    import json

    from core.cognition.expressive_affordances import sanitize_affordance_control_syntax
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from interface.routes.chat_delivery import _contains_private_affordance_control_syntax

    if not isinstance(response, JSONResponse) or response.status_code != 200:
        return response
    custody = current_turn_evidence_custody()
    if custody is None or custody.session_id != session_id or custody.complete_answer(message) is None:
        return response
    try:
        payload = json.loads(response.body)
    except (TypeError, ValueError):
        return response
    if not isinstance(payload, dict) or payload.get("awaiting_input") or payload.get("notice"):
        return response
    draft = payload.get("response")
    if not isinstance(draft, str) or not _contains_private_affordance_control_syntax(draft):
        return response
    if sanitize_affordance_control_syntax(draft).text:
        return response
    contract = payload.get("live_turn_contract")
    required_kind = contract.get("final_requested_output_contract_kind") if isinstance(contract, dict) else None
    recovered = await recover_runtime_answer(
        message, lane=payload.get("conversation_lane"), failed_status="chat_control_only_draft",
        exchange_id=exchange_id, session_id=session_id, required_output_kind=required_kind,
        require_complete=True,
    )
    return recovered if recovered is not None else response


async def recover_runtime_answer(
    message: str, *, lane: Any, failed_status: str, exchange_id: str | None, session_id: Any = None,
    required_output_kind: str | None = None, evidence_message: str | None = None,
    require_findings: bool = False, require_complete: bool = False,
) -> JSONResponse | None:
    """Deliver native findings or computation gaps when the conversation lane could not answer."""
    from core.conversation.answer_provenance import answer_provenance_from_turn
    from core.conversation.supporting_evidence import (
        has_actionable_supporting_gap,
        public_search_readings,
        supporting_reading_status,
        supporting_reply_dispositions,
        supporting_reply_evidence,
    )
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.verify.turn_receipt import current_receipt, record_response_path

    from .chat import _emit_chat_output_receipt
    from .chat_http_shapes import record_observed_response

    custody = current_turn_evidence_custody()
    if custody is None or (session_id and session_id != custody.session_id):
        return None
    request = message if evidence_message is None else evidence_message
    answer = custody.complete_answer(message, semantic_request=evidence_message)
    if require_complete and answer is None:
        return None
    if answer is not None:
        text, status, confidence = answer.text, answer.status, answer.confidence
    else:
        support = supporting_reply_evidence(request)
        sources_read = public_search_readings(request)
        read_status = sources_read or supporting_reading_status(request)
        dispositions = supporting_reply_dispositions(request)
        if not (support or read_status) and (not dispositions or require_findings and not has_actionable_supporting_gap(request)):
            return None
        text = "\n\n".join(part for part in (
            support, read_status, dispositions, "The rest of the request is still open." if (support or read_status) and not sources_read else "",
        ) if part)
        status = "supporting_evidence_delivered" if support or read_status else "supporting_computation_unresolved"
        confidence = "checked_findings" if support else "observed" if read_status else "unresolved"
    # The evidence text is already sealed. Check the shape of those exact
    # bytes without calling a draft repairer or letting a late worker mutate
    # the delivery receipt.
    try:
        proof = await run_interactive_cpu(_fallback_delivery_contract, {}, message, text)
    except TimeoutError as exc:
        record_degradation("chat.fallback_output_contract", exc, enforce_failure_policy=False,
                           action="delivered any checked findings with formatting unmeasured")
        proof = {"final_requested_output_contract_reasons": ["evaluation_timed_out"]}
    output_proven = proof.get("final_requested_output_contract_proven") is True
    if required_output_kind:
        output_proven = bool(output_proven and proof.get("final_requested_output_contract_required") is True
                             and proof.get("final_requested_output_contract_kind") == required_output_kind)
    if answer is not None and not output_proven:
        return None
    metadata = {
        "response_confidence": confidence,
        "answer_provenance": answer_provenance_from_turn(
            text, response_path=status, model_native_inference=False,
        ).to_dict(),
    }
    if exchange_id:
        await _chat_preflight._complete_logged_exchange(
            exchange_id, message, text, record_experience=False, exchange_metadata=metadata,
        )
    else:
        await _chat_preflight._log_exchange(
            message, text, session_id=custody.session_id, record_experience=False, exchange_metadata=metadata,
        )
    receipt = current_receipt()
    used_generation = bool(custody.generations() or receipt and receipt.model_generation)
    record_response_path(status, model_generation=used_generation)
    if answer is None:
        record_observed_response(request, text, status=status, complete=False)
    await _emit_chat_output_receipt(
        text, cause="chat_response",
        metadata={"status": status, "path": "native_answer_recovery",
                  "response_confidence": confidence, "recovered_from": failed_status},
    )
    return JSONResponse({
        "response": text,
        "status": status,
        "response_confidence": confidence,
        "conversation_lane": lane,
        "live_turn_contract": {
            "response_authority_kind": (
                "native_runtime_disposition" if status == "supporting_computation_unresolved" else "native_runtime_result"
            ),
            "response_authority_proven": True,
            "semantic_completion_satisfied": answer is not None,
            "model_generation_used": used_generation,
            "final_requested_output_contract_evaluated": proof.get("final_requested_output_contract_evaluated") is True,
            "final_requested_output_contract_required": (
                True if required_output_kind else proof.get("final_requested_output_contract_required")
            ),
            "final_requested_output_contract_kind": required_output_kind or proof.get("final_requested_output_contract_kind"),
            "final_requested_output_contract_satisfied": output_proven,
            "final_requested_output_contract_reasons": (
                [] if output_proven else proof.get("final_requested_output_contract_reasons") or ["bounded_native_observation"]
            ),
            "final_requested_output_contract_proven": output_proven,
            "recovered_from": failed_status,
        },
    })


def what_the_runtime_held(
    message: str, *, session_id: Any = None, include_tool_observations: bool = True,
    include_partial_self: bool = True,
) -> str:
    """What the runtime already holds for this message without her model, or "".

    In order: an exact computed answer, her condition when that is what was
    asked, her live readings or a record of what she did, and what this
    turn's tools returned. Each is a reading; none is written as her reply.
    """
    from core.conversation.turn_evidence_custody import turn_work_status_summary
    from core.runtime.turn_outcome import current_turn

    from . import chat as _chat

    held = _chat._known_answer_for_this_turn() or turn_work_status_summary(message)
    if not held and _chat._is_simple_affect_check_request(message):
        held = _chat._build_grounded_self_condition_reply(message, session_id=session_id)
    if not held:
        held = _chat._chat_conversation_repair._self_health_answer_or_empty(message)
    if not held and include_partial_self:
        held = observed_operational_description(message)
    if not held and (turn := current_turn()) is not None:
        for receipt in reversed(turn.receipts()):
            if receipt["kind"] != "capability_not_dispatched":
                continue
            payload = receipt["payload"]
            detail = payload.get("detail")
            if payload.get("reason") == "unresolved_capability_inputs" and isinstance(detail, str):
                return detail
    if not include_tool_observations:
        return held
    from core.conversation.supporting_evidence import supporting_reply_evidence

    support = supporting_reply_evidence(message)
    if held:
        return f"{support}\n\n{held}" if support and held not in support else support or held
    return _remaining_evidence(message)


async def read_what_the_runtime_held(
    message: str, *, session_id: Any = None, include_tool_observations: bool = True,
    include_partial_self: bool = True,
) -> str:
    """Read evidence in the turn's context without blocking other chat requests."""
    return await off_the_loop(
        what_the_runtime_held, message, session_id=session_id, include_tool_observations=include_tool_observations,
        include_partial_self=include_partial_self,
    )


def observed_operational_description(message: str) -> str:
    """Read only the local architectural observations made for these words."""
    from hashlib import sha256

    from core.runtime.turn_outcome import current_turn

    turn = current_turn()
    if turn is None:
        return ""
    digest = sha256(message.encode()).hexdigest()
    for receipt in reversed(turn.receipts()):
        if receipt["kind"] == "operational_self_description":
            payload = receipt["payload"]
            if digest == payload.get("utterance_digest") and isinstance(payload.get("description"), str):
                return payload["description"]
    return ""


def _held_source_results(message: str) -> str:
    """Report current-turn source progress without replaying external prose."""
    from core.conversation.turn_evidence_custody import turn_world_sources

    sources = {
        source.get("material_digest") or (
            source.get("origin"), source.get("location"), source.get("passage"),
        )
        for source in turn_world_sources()
    }
    status = observed_source_status(message)
    if not sources:
        return status
    count = len(sources)
    label = "one source passage" if count == 1 else f"{count} source passages"
    observation = f"Aura gathered {label} for this turn. She could not establish an answer from the available evidence."
    return f"{status}\n{observation}" if status else observation


def observed_source_status(message: str) -> str:
    """Describe each observed document transport owned by this turn."""
    from hashlib import sha256

    from core.runtime.turn_outcome import current_turn

    turn = current_turn()
    if not message or turn is None:
        return ""
    digest = sha256(message.encode()).hexdigest()
    observed: dict[str, tuple[int, bool]] = {}
    bodies: set[str] = set()
    for receipt in turn.receipts():
        payload = receipt["payload"]
        if payload.get("utterance_digest") != digest:
            continue
        address = str(payload.get("address_digest") or "")
        if receipt["kind"] == "supporting_document_read" and address:
            bodies.add(address)
        if receipt["kind"] == "supporting_http_response":
            status = payload.get("status")
            if type(status) is int and 100 <= status <= 599:
                observed[address] = status, payload.get("limited") is True
    readable = " Aura read text from the response body." if bodies == observed.keys() and observed else ""
    if not observed:
        return "Aura read text from the response body." if bodies else ""
    if bodies and not readable:
        readable = " Aura read text from some of the response bodies."
    if len(observed) == 1:
        from core.conversation.what_the_world_says import links_in

        address = "One of the addresses" if len(set(links_in(message))) > 1 else "The address"
        status, limited = next(iter(observed.values()))
        body_limit = " The response exceeded the reader’s body limit." if limited else ""
        return f"{address} you supplied returned HTTP {status}.{body_limit}{readable}"
    statuses = ", ".join(str(status) for status, _ in observed.values())
    limited = any(limited for _, limited in observed.values())
    body_limit = " At least one response exceeded the reader’s body limit." if limited else ""
    return f"The addresses read for this turn returned HTTP {statuses}.{body_limit}{readable}"


def _remaining_evidence(message: str) -> str:
    from core.conversation.supporting_evidence import supporting_reply_evidence

    from . import chat as _chat

    partial = supporting_reply_evidence(message)
    identity = observed_operational_description(message)
    sources = _held_source_results(message) or _chat._what_the_tools_found()
    return "\n\n".join(part for part in (partial, identity if identity not in partial else "", sources) if part)


def _fallback_delivery_contract(original: dict[str, Any], request: str, delivered: str) -> dict[str, Any]:
    """Measure the replacement verbatim. Its shape cannot restore primary authorship."""
    from hashlib import sha256

    from core.conversation.response_reliability import assess_user_facing_reply, requested_output_contract

    contract = dict(original)
    prefix = "final_requested_output_contract_"
    contract["rejected_candidate_output_contract"] = {
        k.removeprefix(prefix): v for k, v in original.items() if k.startswith(prefix)
    }
    contract["full_mind_path"] = False
    contract["delivered_reply_sha256"] = sha256(delivered.encode()).hexdigest()
    try:
        shape = requested_output_contract(request)
        verdict = assess_user_facing_reply(request, delivered) if shape.needs_validation else None
        ok = verdict is None or verdict.ok
        contract.update(
            final_requested_output_contract_evaluated=True,
            final_requested_output_contract_required=shape.needs_validation,
            final_requested_output_contract_kind=shape.kind or "none",
            final_requested_output_contract_satisfied=ok,
            final_requested_output_contract_proven=ok,
            final_requested_output_contract_reasons=list(verdict.reasons) if verdict else [],
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("chat.fallback_output_contract", exc, enforce_failure_policy=False)
        contract.update(
            final_requested_output_contract_evaluated=False,
            final_requested_output_contract_required=None,
            final_requested_output_contract_kind="unknown",
            final_requested_output_contract_satisfied=False,
            final_requested_output_contract_proven=False,
            final_requested_output_contract_reasons=["evaluation_not_completed"],
        )
    return contract


async def what_a_turn_with_no_reply_returns(
    *,
    semantic_message: str,
    original_message: str,
    session_id: Any,
    pending_exchange_id: str | None,
    status: str,
    reason: str,
    lane: Any,
    reply_source: str,
    is_benchmark: bool,
    budget_s: float | None,
    live_turn_contract: Callable[..., Any],
    receipt_path: str = "",
) -> JSONResponse:
    """The end of a turn her cognitive engine could not serve.

    A complete native answer can finish the exchange. Partial evidence or an
    unresolved action can still accompany a notice.
    A raw tool observation leaves the local language recovery available.
    Its answer is marked "fallback". If recovery cannot answer, the notice
    can still describe what the tools returned.
    """
    from core.runtime.turn_outcome import current_turn

    from . import chat as _chat

    recovered = await recover_runtime_answer(
        original_message, lane=lane, failed_status=status, exchange_id=pending_exchange_id, session_id=session_id,
        evidence_message=semantic_message,
    )
    if recovered is not None:
        return recovered
    turn = current_turn()
    interrupted = turn is not None and any(
        receipt["kind"] == "generation_aborted_memory_pressure" and receipt["payload"].get("foreground")
        for receipt in turn.receipts()
    )
    why = NO_REPLY_FORMED
    if interrupted:
        reason = "memory_pressure_during_generation"
        why = "Aura stopped generating this reply because available memory was too low. Send it again to retry."
    held = await read_what_the_runtime_held(
        semantic_message, session_id=session_id, include_tool_observations=False,
        include_partial_self=False,
    )
    said = "" if held or interrupted else await _chat._anything_better_than_giving_up(
        semantic_message, reason="the cognitive engine could not serve this turn", already="", budget_s=budget_s,
    )
    status_code = 503 if is_benchmark else 200
    fallback_contract = None
    fallback_generation: dict[str, str] = {}
    rejected_fallback = {}
    if said:
        from .chat_foreground_lane import fallback_generation_metadata

        # Attribution belongs to the draft. The output contract and transcript belong to what survives.
        fallback_generation = fallback_generation_metadata(said)
        said = await _chat._what_her_record_leaves(semantic_message, said, deterministic_only=True)
        if not str(said or "").strip():
            said = ""
            rejected_fallback = {"model_generation_used": True, "fallback_generation": fallback_generation}
    if said:
        fallback_contract = await off_the_loop(
            _fallback_delivery_contract,
            {
                **live_turn_contract(
                    lane_status=lane, response_confidence="fallback", status=status, reply_source=reply_source,
                ),
                "model_generation_used": True,
                "fallback_generation": fallback_generation,
            },
            original_message, said,
        )
        if fallback_contract.get("final_requested_output_contract_proven") is not True:
            rejected_fallback = {
                "model_generation_used": True,
                "rejected_fallback_output_contract": fallback_contract["final_requested_output_contract_reasons"],
            }
            said = ""
    if not said:
        if not held:
            held = await off_the_loop(_remaining_evidence, semantic_message)
        return await no_reply_response(
            why=why, held=held, status=status, user_message=original_message,
            pending_exchange_id=pending_exchange_id,
            status_code=status_code, reason=reason, path=receipt_path or reply_source,
            conversation_lane=lane, live_turn_contract={
                **live_turn_contract(
                    lane_status=lane, response_confidence="failed", status=status, reply_source=reply_source,
                ),
                **rejected_fallback,
            },
        )
    exchange_metadata = {"response_confidence": "fallback", "fallback_generation": fallback_generation}
    if pending_exchange_id:
        await _chat_preflight._complete_logged_exchange(
            pending_exchange_id, original_message, said, record_experience=False, exchange_metadata=exchange_metadata,
        )
    else:
        await _chat_preflight._log_exchange(
            original_message, said, record_experience=False, session_id=session_id, exchange_metadata=exchange_metadata,
        )
    await _chat._emit_chat_output_receipt(
        said, cause="chat_response",
        metadata={**exchange_metadata, "path": receipt_path or reply_source, "status": status, "reason": reason},
    )
    return JSONResponse(
        {
            "response": said, "status": status, "reason": reason, "conversation_lane": lane,
            "response_confidence": "fallback",
            "live_turn_contract": fallback_contract,
        },
        status_code=status_code,
    )


__all__ = [
    "close_unanswered",
    "close_unanswered_exchanges",
    "no_reply_payload",
    "no_reply_response",
    "what_a_turn_with_no_reply_returns",
    "what_the_runtime_held",
]
