"""Deliver observed owner operations through the capability authority gateway."""
from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse


async def run_bound_operation(said: str) -> JSONResponse | None:
    from core.cognition.invoking_herself import bind_scoped_operation_arguments, discoverable_skills
    from core.cognition.what_each_input_is import _has_the_semantic_type, held_in
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.tool_result_contracts import tool_requires_reconciliation
    from core.runtime.turn_outcome import current_turn
    from core.runtime.argument_types import ArgumentType
    from core.skills.action_scope import declared_action_name, declared_action_scopes, resolve_skill_target
    from core.skills.http_request import HttpRequestSkill
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_no_reply, chat_preflight
    from interface.routes.chat_capability_inventory import _execute_governed_live_skill

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or not scope.principal_id or scope.principal_surface != "owner"
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    name = HttpRequestSkill.name
    registration = discoverable_skills().get(name)
    if registration is None:
        return None

    async def notice(why: str, status: str, **fields: Any) -> JSONResponse:
        return await chat_no_reply.no_reply_response(why=the_runtimes_notice(why=why), status=status,
                                                     user_message=said, **fields)

    arguments, gap = await asyncio.to_thread(
        bind_scoped_operation_arguments, registration, said, scopes=frozenset({"read_only", "external_io"}),
    )
    if arguments is None:
        if gap and await asyncio.to_thread(
            lambda: any(_has_the_semantic_type(part, ArgumentType.WEB_ADDRESS) for part in held_in(said))
        ):
            return await notice(gap, "operation_arguments_open")
        return None
    if discoverable_skills().get(name) is not registration:
        return await notice("The capability registration changed. Send your request again to retry.",
                            "operation_registration_changed")
    target = resolve_skill_target(registration)
    operation = declared_action_name(target, arguments)
    effect_scope = declared_action_scopes(target)[operation]
    if not custody.claim_capability_dispatch(name, f"{turn.turn_id}:bound-operation"):
        return await notice("This turn already has a request attempt.", "operation_attempt_exists")
    turn.record_receipt("operation_arguments_bound", {
        "utterance_digest": sha256(said.encode()).hexdigest(), "capability": name, "operation": operation,
        "arguments": sorted(key for key, value in arguments.items() if value is not None),
    }, once=True)
    result = await _execute_governed_live_skill(name, arguments, objective=said, extra_context={
        "route": "chat.bound_operation", "origin": "desktop_ui", "source": "desktop_ui",
        "authorised_effect_scope": effect_scope,
    })
    if result.get("ok") is not True:
        reason = str(result.get("error") or "The request did not return a confirmed result.")
        if tool_requires_reconciliation(result):
            return await notice(reason, "delivery_ambiguous")
        status = result.get("status")
        status = status if isinstance(status, str) else "operation_unverified"
        control = {"approval": result["approval"]} if (
            status == "approval_required" and isinstance(result.get("approval"), dict)
        ) else {}
        return await notice(reason, status, **control)

    status_code = result.get("status")
    if type(status_code) is not int or not 100 <= status_code <= 599:
        return await notice("The request returned without an HTTP status.", "operation_unverified")
    lines = [f"HTTP {status_code}"]
    if content_type := result.get("content_type"):
        lines.append(str(content_type))
    if effect_scope == "read_only" and isinstance(result.get("text"), str) and result["text"]:
        lines.extend(("", result["text"][:12_000]))
    if result.get("truncated"):
        lines.extend(("", "The response reached the reader’s output limit."))
    complete = effect_scope == "read_only" or result.get("effect_verified") is True
    if not complete:
        lines.extend(("", "The server responded. Its resulting state is unverified."))
    text = "\n".join(lines)
    status = "bound_operation_observed"
    record_response_path(status, model_generation=False)
    await chat_preflight._log_exchange(said, text, session_id=scope.session_id, record_experience=False)
    return JSONResponse({
        "response": text, "status": status, "response_confidence": "observed",
        "live_turn_contract": {
            "response_authority_kind": "verified_action_receipt_serialization",
            "response_authority_proven": True,
            "model_generation_used": False,
            "semantic_completion_satisfied": complete,
        },
    })
