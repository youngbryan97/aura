"""Deliver observed owner operations through the capability authority gateway."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.invoking_herself import result_form_of
from core.cognition.operation_requests import OperationReading as _OperationReading
from core.cognition.operation_requests import read_operations as _read_operations
from core.conversation.generated_images import generated_image, image_metadata
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.tool_result_contracts import literal_tool_output
from interface.routes.chat_http_shapes import OperationOutput

logger = logging.getLogger(__name__)


def _inbox_output(arguments: Mapping[str, Any], result: Mapping[str, Any], *, body_limit: int) -> OperationOutput:
    """Render only previews received from the requested mailbox selection."""
    selection, limit = arguments.get("mailbox_selection"), arguments.get("limit")
    count, previews = result.get("matching_messages"), result.get("messages")
    if selection != result.get("mailbox_selection") or selection not in ("all", "unread"):
        return OperationOutput("The inbox did not return the requested selection.", status="operation_output_unavailable")
    empty = "There are no unread messages in the inbox." if selection == "unread" else "The inbox is empty."
    return _inbox_previews(limit, count, previews, result.get("effect_verified"), empty, body_limit=body_limit)


def _inbox_search_output(arguments: Mapping[str, Any], result: Mapping[str, Any], *, body_limit: int) -> OperationOutput:
    """Bind the result to the query and its entire requested calendar scope."""
    if any(arguments.get(field) != result.get(field)
           for field in ("query", "search_field", "received_month", "received_year", "mailbox_selection")):
        return OperationOutput("The inbox did not confirm the requested search.", status="operation_output_unavailable")
    return _inbox_previews(arguments.get("limit"), result.get("total"), result.get("results"),
                           result.get("effect_verified"), "No inbox messages matched the search.", body_limit=body_limit)


def _inbox_previews(limit: object, count: object, previews: object, verified: object, empty: str,
                    *, body_limit: int) -> OperationOutput:
    if type(limit) is not int or limit < 1 or type(count) is not int or count < 0 or not isinstance(previews, list):
        return OperationOutput("The inbox did not return a confirmed preview set.", status="operation_output_unavailable")
    expected = min(limit, count)
    if len(previews) > expected:
        return OperationOutput("The inbox returned more previews than requested.", status="operation_output_unavailable")
    entries = []
    for preview in previews:
        if not isinstance(preview, Mapping) or any(not isinstance(preview.get(field), str) for field in ("from", "subject")):
            return OperationOutput("The inbox returned an unreadable preview.", status="operation_output_unavailable")
        sender = " ".join(preview["from"].split())
        subject = " ".join(preview["subject"].split())
        entry = f"{sender} — {subject}"
        body_limit -= len(entry) + 1
        if body_limit < 0:
            break
        entries.append(entry)
    complete = len(entries) == expected and verified is True
    if not entries and complete:
        text = empty
    elif complete:
        text = literal_tool_output("\n".join(entries))
    else:
        text = f"Showing {len(entries)} of {expected} requested inbox previews."
        if entries:
            text += "\n\n" + literal_tool_output("\n".join(entries))
    return OperationOutput(text, complete)


def _observed_property_output(
    said: str, reading: _OperationReading, result: Mapping[str, Any], *, verified: bool, body_limit: int,
    text: str | None = None,
) -> OperationOutput:
    from core.runtime.turn_outcome import current_turn

    observation = reading.observation
    if observation is None:
        raise ValueError("the call did not ask for a declared property")
    field = observation.result_field
    output = result_form_of(reading.registration)
    missing = OperationOutput(f"The capability did not return a verified {observation.label}.")
    if not verified or output is None or field not in result or field not in output.model_fields:
        return missing
    try:
        supplied = {name: result[name] for name in output.model_fields if name in result}
        observed = output.model_validate(supplied, strict=True)
        value = observed.model_dump(mode="json", include={field}).get(field)
        if value is None:
            return missing
        projection = {field: value}
        rendered = text if text is not None else literal_tool_output(json.dumps(projection, ensure_ascii=False))
        value_digest = canonical_request_hash(projection)
        argument_digest = canonical_request_hash(reading.arguments or {})
    except ValueError:
        return missing
    if len(rendered) > body_limit:
        return OperationOutput(f"The observed {observation.label} exceeds the display limit.")
    if (turn := current_turn()) is not None:
        turn.record_receipt("operation_property_observed", {
            "capability": reading.name, "operation": reading.operation, "property": observation.label,
            "result_field": field, "result_digest": value_digest, "argument_digest": argument_digest,
            "utterance_digest": sha256(said.encode()).hexdigest(),
            "result_schema": canonical_request_hash(output.model_json_schema()),
        })
    return OperationOutput(rendered, True)


#: How an operation stands that came back with what it was asked for.
RETURNED = frozenset({"bound_operation_observed", "bound_file_observed", "bound_file_effect_verified"})


async def execute_bound_operation(
    said: str, reading: _OperationReading, *, body_limit: int = 12_000, observe_http_text: bool = False,
    observe_file_text: bool = False,
) -> OperationOutput:
    """Execute and serialize one already admitted member, without closing the turn."""
    from core.agency.calculation_values import calculation_result_text
    from core.cognition.documented_composition import capture_computation, check_invocation, checked_calculation
    from core.runtime.tool_result_contracts import tool_requires_reconciliation
    from core.runtime.turn_outcome import current_turn
    from core.skills.catalog_policy import DESK_COMPANY_TOOLS
    from core.skills.email_adapter import EmailAdapterSkill
    from core.skills.file_operation import FileOperationSkill
    from core.skills.http_request import (
        HttpRequestSkill,
        observed_http_response,
        observed_http_text,
    )
    from core.skills.sovereign_terminal import SovereignTerminalSkill
    from interface.routes.chat_capability_inventory import _execute_governed_live_skill

    name, operation, effect_scope, arguments = reading.name, reading.operation, reading.effect_scope, reading.arguments
    if effect_scope is None or arguments is None:
        raise ValueError("the operation has no complete execution contract")
    try:
        calculation = checked_calculation(reading, said)
        if calculation is not None:
            check_invocation(calculation, said)
    except (TypeError, ValueError):
        return OperationOutput("The calculation's declared contract changed.", status="operation_registration_changed")
    if observe_http_text and (
        (name, operation, effect_scope) != (HttpRequestSkill.name, "get", "read_only")
        or reading.observation is not None or not isinstance(arguments.get("url"), str)
    ):
        raise ValueError("a complete HTTP body requires a bound GET")
    if reading.inquiry_source:
        from interface.routes.chat_inquiry_clarification import execute_bound_inquiry

        if effect_scope != "read_only":
            raise ValueError("an inquiry needs its registered read scope")
        return await execute_bound_inquiry(said, name, reading.inquiry_source, arguments,
                                           registration=reading.registration, body_limit=body_limit)
    if name == FileOperationSkill.name:
        from interface.routes.chat_file_binding import execute_bound_file_operation

        return await execute_bound_file_operation(
            said, name, arguments, effect_scope=effect_scope, body_limit=body_limit, observe_text=observe_file_text,
        )
    turn = current_turn()
    result = await _execute_governed_live_skill(name, arguments, objective=said, extra_context={
        "route": "chat.bound_operation", "origin": "desktop_ui", "source": "desktop_ui",
        "authorised_effect_scope": effect_scope, "required_skills": (name,),
        "local_desktop_action": name in DESK_COMPANY_TOOLS and effect_scope == "foreground_desktop_control",
    })
    if tool_requires_reconciliation(result):
        return OperationOutput(
            "The capability could not confirm the effect. Check its current state before retrying.",
            status="delivery_ambiguous",
        )
    if observe_http_text:
        body = observed_http_text(result, requested_url=arguments["url"])
        if body is None:
            return OperationOutput("The HTTP read did not return a complete text body for the computation.",
                                   status="http_proof_source_open")
        return OperationOutput("", True, status="bound_http_text_observed", http_text=body)
    http = observed_http_response(result) if name == HttpRequestSkill.name else None
    if result.get("ok") is not True and http is None:
        reason = str(result.get("error") or "The request did not return a confirmed result.")
        status = result.get("status")
        approval = result.get("approval")
        return OperationOutput(
            reason, status=status if isinstance(status, str) else "operation_unverified",
            approval=approval if status == "approval_required" and isinstance(approval, dict) else None,
        )

    if calculation is not None:
        try:
            check_invocation(calculation, said)
            values, evidence = capture_computation(calculation, result)
        except (TypeError, ValueError):
            return OperationOutput("I couldn't verify the returned value against its declared result.",
                                   status="operation_unverified")
        return OperationOutput(calculation_result_text(values), True,
                               computation_evidence=(evidence,), calculation_outputs=values)
    if name == EmailAdapterSkill.name:
        if operation == "check":
            return _inbox_output(arguments, result, body_limit=body_limit)
        if operation == "search":
            return _inbox_search_output(arguments, result, body_limit=body_limit)
    complete = result.get("effect_verified") is True
    execution_complete = None
    terminal_view = None
    if reading.observation is not None and name != HttpRequestSkill.name:
        return _observed_property_output(said, reading, result, verified=complete, body_limit=body_limit)
    if name == HttpRequestSkill.name:
        if http is None:
            return OperationOutput("The request returned without an HTTP status.", status="operation_unverified")
        if reading.observation is not None and reading.observation.result_field == "status_code":
            return _observed_property_output(
                said, reading, result | {"status_code": http.status}, verified=True,
                body_limit=body_limit, text=f"HTTP {http.status}",
            )
        read_only = effect_scope == "read_only"
        if not http.succeeded and turn is not None:
            turn.record_error(f"HTTP {http.status} response received" + (
                " with the body limit exceeded" if http.limited else ""
            ), retryable=read_only and (http.status >= 500 or http.status in {408, 429}))
        if read_only:
            complete = http.succeeded
            if operation == "head" and (http.headers is None or http.headers_limited):
                complete = False
            execution_complete = complete
            if operation == "get" and len(http.body) > body_limit:
                complete = False
        text = http.render(
            body_limit=body_limit if read_only and operation != "head" else 0,
            mutation_unverified=not read_only and not complete, show_headers=operation == "head",
        )
        if reading.observation is not None and complete:
            return _observed_property_output(said, reading, result, verified=True, body_limit=body_limit, text=text)
    elif complete and name == SovereignTerminalSkill.name and operation == "view_file":
        candidate = result.get("terminal_view")
        if (not isinstance(candidate, dict) or candidate.get("path") != arguments.get("target")
                or not isinstance(candidate.get("text"), str)):
            return OperationOutput("The terminal did not return the requested file.", status="operation_output_unavailable")
        terminal_view = {
            "path": candidate["path"], "text": candidate["text"],
            "truncated": candidate.get("truncated") is True,
        }
        complete = not terminal_view["truncated"]
        text = ("The file is open in the terminal view." if complete
                else "The terminal view contains a partial preview of the file.")
    elif effect_scope == "sandboxed_compute" and operation == "execute":
        from core.runtime.tool_result_contracts import (
            CAPTURED_OUTPUT_FIELDS,
            captured_output_channels,
        )

        channels = captured_output_channels(result)
        if (type(result.get("returncode")) is not int or result["returncode"] != 0
                or any(channels.get(channel) is None for channel in CAPTURED_OUTPUT_FIELDS)):
            return OperationOutput("The sandbox did not return complete output.", status="operation_output_unavailable")
        sections = [f"{channel}\n\n{literal_tool_output(value)}" for channel, value in channels.items() if value]
        text = "\n\n".join(sections) if sections else "The sandbox run returned no output."
        if len(text) > body_limit:
            return OperationOutput("The sandbox result exceeds the display budget.", status="operation_output_unavailable")
        complete = execution_complete = True
    elif (name == SovereignTerminalSkill.name and operation == "execute"
          and type(result.get("return_code")) is int and result["return_code"] == 0
          and isinstance(result.get("stdout"), str)):
        output = result["stdout"]
        text = literal_tool_output(output) if output else "The command exited successfully with no output."
        complete = True
    elif complete and result.get("type") == "image":
        if not (url := generated_image(name, result)):
            return OperationOutput("The image was produced without an address Aura can display.",
                                   status="operation_output_unavailable")
        return OperationOutput(f"![Generated image]({url})", True, generated_image=url)
    elif complete:
        text = str(result.get("message") or "The requested action completed and its effect was verified.")
    else:
        text = "The capability returned successfully. Its effect is unverified."
    return OperationOutput(text, complete, terminal_view=terminal_view, execution_complete=execution_complete)


async def run_bound_operation(said: str, *, readings: list[_OperationReading] | None = None) -> JSONResponse | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_no_reply, chat_preflight
    from interface.routes.chat_http_shapes import observed_capability_response

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or not scope.principal_id or scope.principal_surface != "owner"
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    if not 0 < len(said) <= 4096:
        return None
    if readings is None:
        readings = await asyncio.to_thread(_read_operations, said, discoverable_skills())
    if not readings:
        return None

    async def notice(why: str, status: str, **fields: Any) -> JSONResponse:
        return await chat_no_reply.no_reply_response(why=the_runtimes_notice(why=why), status=status,
                                                     user_message=said, **fields)

    if len(readings) != 1:
        return await notice("The request has more than one possible capability. Which operation should run?",
                            "operation_arguments_open")
    reading, = readings
    name, registration, operation, effect_scope, arguments, gap = (
        reading.name, reading.registration, reading.operation, reading.effect_scope, reading.arguments, reading.gap,
    )
    if reading.pending is not None:
        from interface.routes.chat_operation_continuation import continuation_receipt
        from interface.routes.chat_pending_arguments import serve_pending_arguments

        continuation = await asyncio.to_thread(
            continuation_receipt, registration, reading.pending, scope.session_id, observation=reading.observation,
        )
        return await serve_pending_arguments(name, reading.pending, said=said, continuation=continuation)
    if arguments is None or effect_scope is None:
        return await notice(gap or "The operation’s execution contract could not be established.",
                            "operation_arguments_open", binding_capability=name)
    if discoverable_skills().get(name) is not registration:
        return await notice("The capability registration changed. Send your request again to retry.",
                            "operation_registration_changed")
    if not custody.claim_capability_dispatch(name, f"{turn.turn_id}:bound-operation"):
        return await notice("This turn already has a request attempt.", "operation_attempt_exists")
    effects: dict[str, Any] = {"arguments": sorted(key for key, value in arguments.items() if value is not None)}
    if reading.argument_sources:
        from dataclasses import asdict

        effects["argument_sources"] = [asdict(source) for source in reading.argument_sources]
    try:
        effects["argument_digest"] = canonical_request_hash(arguments)
    except (TypeError, ValueError, UnicodeError):
        logger.debug("Bound operation could not provide a JSON argument digest", exc_info=True)
    turn.record_receipt("operation_arguments_bound", {
        "utterance_digest": sha256(said.encode()).hexdigest(), "capability": name, "operation": operation,
        **effects,
    }, once=True)
    output = await execute_bound_operation(said, reading)
    if output.status not in RETURNED:
        control = {"approval": output.approval} if output.approval is not None else {}
        return await notice(output.text, output.status, **control)
    if output.computation_evidence:
        turn.record_receipt("operation_calculation_observed", {
            "capability": name, "computation_evidence": output.computation_evidence,
        }, once=True)
    record_response_path(output.status, model_generation=False)
    images = image_metadata([output.generated_image])
    await chat_preflight._log_exchange(said, output.text, session_id=scope.session_id, record_experience=False,
                                       **({"exchange_metadata": images} if images else {}))
    return observed_capability_response(
        said, output.text, status=output.status, complete=output.complete, terminal_view=output.terminal_view,
        data=images or None,
    )
