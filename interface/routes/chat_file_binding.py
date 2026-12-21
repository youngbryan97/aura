"""Send a fully bound owner file operation through the existing governed path."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.runtime.pending_arguments import PendingArguments
from core.runtime.tool_result_contracts import literal_tool_output, tool_requires_reconciliation
from interface.routes.chat_http_shapes import OperationOutput


@dataclass(frozen=True, slots=True)
class FileReading:
    registration: Any
    arguments: dict[str, Any] | None = None
    gap: str = ""
    pending: PendingArguments | None = None


def read_file_operation(said: str, registration: Any) -> FileReading | None:
    from core.cognition.invoking_herself import bind_scoped_operation_arguments
    from core.cognition.what_each_input_is import addressed_text_request, has_argument_literal, held_in, source_of_requested_revision
    from core.runtime.argument_types import ArgumentType

    pending: list[PendingArguments] = []
    args, gap = bind_scoped_operation_arguments(
        registration, said, scopes=frozenset({"read_only", "state_mutation"}), on_pending=pending.append,
    )
    if args is not None:
        return FileReading(registration, arguments=args)
    if len(pending) == 1:
        return FileReading(registration, pending=pending[0])
    if not gap:
        return None
    if has_argument_literal(said, ArgumentType.FILESYSTEM_PATH):
        source = source_of_requested_revision(said, ArgumentType.FILESYSTEM_PATH, predicate="write",
                                             revision_kind="version", source_relation="of")
        if source is not None:
            return FileReading(registration, pending=PendingArguments(
                "write", {"action": "write"}, frozenset({"path", "content"}),
                f"What should the new version of {source.value} contain? Say whether to replace that file or give a new path.",
            ))
        content_request = addressed_text_request(said, ArgumentType.FILESYSTEM_PATH, predicate="write", preposition="to")
        if content_request is not None and content_request[1] is None:
            target, _ = content_request
            return FileReading(registration, pending=PendingArguments(
                "write", {"action": "write", "path": target.value}, frozenset({"content"}),
                "What exact text should Aura write to the file?",
            ))
        return FileReading(registration, gap=gap)
    observations = held_in(said)
    if any(item.reference for item in observations) and not any(
        item.sort in {"quoted words", "email address", "web address"} for item in observations
    ):
        return FileReading(registration, gap=gap)
    return None


async def run_bound_file_operation(said: str, *, reading: FileReading | None = None) -> JSONResponse | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.runtime.chat_delivery_progress import current_chat_delivery_record
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target
    from core.skills.file_operation import FileOperationSkill
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_no_reply, chat_preflight
    from interface.routes.chat_http_shapes import observed_capability_response
    from interface.routes.chat_pending_arguments import serve_pending_arguments

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or not scope.principal_id or scope.principal_surface != "owner"
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    name = FileOperationSkill.name
    if reading is None:
        registration = discoverable_skills().get(name)
        if registration is None:
            return None
        reading = await asyncio.to_thread(read_file_operation, said, registration)
        if reading is None:
            return None

    async def notice(why: str, status: str, **fields: Any) -> JSONResponse:
        return await chat_no_reply.no_reply_response(why=the_runtimes_notice(why=why), status=status,
                                                     user_message=said, **fields)

    registration, args = reading.registration, reading.arguments
    if args is None:
        if reading.pending is not None:
            from interface.routes.chat_operation_continuation import continuation_receipt

            continuation = await asyncio.to_thread(
                continuation_receipt, registration, reading.pending, scope.session_id,
                allow_file_effect=current_chat_delivery_record() is not None,
            )
            return await serve_pending_arguments(
                name, reading.pending, said=said, status="file_arguments_open", continuation=continuation,
            )
        return await notice(reading.gap, "file_arguments_open")
    if discoverable_skills().get(name) is not registration:
        return await notice(
            "The file capability changed while the request was being prepared. Send it again to retry.",
            "file_registration_changed",
        )
    operation = args["action"]
    accessor = declared_action_scopes(resolve_skill_target(registration))
    effect_scope = accessor.get(operation)
    if effect_scope is None:
        return await notice("The file operation has no registered effect scope.", "file_effect_unverified")
    call_id = f"{turn.turn_id}:bound-file"
    if not custody.claim_capability_dispatch(name, call_id):
        return await notice("This turn already has a file action attempt.", "file_attempt_exists")
    turn.record_receipt("file_arguments_bound", {
        "utterance_digest": sha256(said.encode()).hexdigest(), "operation": operation,
        "arguments": sorted(key for key, value in args.items() if value is not None),
    }, once=True)
    output = await execute_bound_file_operation(said, name, args, effect_scope=effect_scope)
    if output.status not in {"bound_file_observed", "bound_file_effect_verified"}:
        control = {"approval": output.approval} if output.approval is not None else {}
        return await notice(output.text, output.status, **control)
    record_response_path(output.status, model_generation=False)
    await chat_preflight._log_exchange(said, output.text, session_id=scope.session_id, record_experience=False)
    return observed_capability_response(said, output.text, status=output.status, complete=output.complete)


async def execute_bound_file_operation(
    said: str, name: str, args: dict[str, Any], *, effect_scope: str, body_limit: int = 12_000,
    observe_text: bool = False,
) -> OperationOutput:
    """Return one governed observation without settling the chat turn."""
    from core.cognition.a_decision_asked_of_her_mind import _publish as offer_activity
    from core.consciousness.broadcast_consumers import FILE_OBSERVATION_SOURCE, FileDisposition
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_capability_inventory import _execute_governed_live_skill

    operation = args["action"]
    read_only = effect_scope == "read_only"
    result = await _execute_governed_live_skill(name, args, objective=said, extra_context={
        "route": "chat.explicit_local_file_objective", "origin": "desktop_ui", "source": "desktop_ui",
        "explicit_local_file_objective": True, "authorised_effect_scope": effect_scope,
        "supporting_evidence_read": read_only,
    })
    if tool_requires_reconciliation(result):
        return OperationOutput("The file operation’s outcome is unconfirmed. Check the file before retrying.",
                               status="delivery_ambiguous")
    if read_only and result.get("status") == "timeout":
        return OperationOutput("The file read timed out before returning a result.", status="timeout")
    if result.get("ok") is not True or (not read_only and result.get("effect_verified") is not True):
        reason = str(result.get("error") or "The requested file operation could not be verified.")
        status = str(result.get("status") or "file_effect_unverified")
        approval = result.get("approval")
        return OperationOutput(reason, status=status,
                               approval=approval if status == "approval_required" and isinstance(approval, dict) else None)

    text = result.get("summary")
    truncated = read_only and result.get("truncated") is True
    complete_observation = read_only and result.get("verification") == "observed" and result.get("truncated") is False
    if read_only and result.get("path") != args["path"]:
        return OperationOutput("The file capability did not confirm the requested path.", status="file_output_unverified")
    disposition = FileDisposition.OBSERVED if read_only else FileDisposition.EFFECT_VERIFIED
    if read_only and operation == "exists":
        present = result.get("exists")
        if type(present) is not bool:
            return OperationOutput("The file capability did not confirm whether the requested path exists.",
                                   status="file_output_unverified")
        disposition = FileDisposition.PRESENT if present else FileDisposition.ABSENT
        if not isinstance(text, str) or not text:
            text = "The requested path exists." if present else "The requested path does not exist."
    elif read_only and operation == "read":
        content = result.get("content")
        if not isinstance(content, str):
            return OperationOutput("The file capability did not return text for the requested read.", status="file_output_unverified")
        truncated |= len(content) > body_limit
        content = content[:body_limit]
        note = result.get("note")
        text = literal_tool_output(content) if content else (
            note if isinstance(note, str) and note else "The requested file read returned no text."
        )
        if truncated:
            text += "\n\nThe file reader reached its output limit."
    elif read_only and operation == "list":
        files = result.get("files")
        if not isinstance(files, list) or any(not isinstance(entry, str) or not entry for entry in files):
            return OperationOutput("The file capability did not return a confirmed directory listing.", status="file_output_unverified")
        entries = []
        for entry in files:
            display = entry if entry.isprintable() else json.dumps(entry, ensure_ascii=False)
            body_limit -= len(display) + 1
            if body_limit < 0:
                truncated = True
                break
            entries.append(display)
        text = literal_tool_output("\n".join(entries)) if entries else (
            "The listing exceeds the display budget." if files else "No matching entries were found in the directory."
        )
        if truncated:
            text += "\n\nMore entries matched than fit in this listing."
    text = str(text or "The requested file operation was verified.")
    status = "bound_file_observed" if read_only else "bound_file_effect_verified"
    file_text = None
    if observe_text and read_only and operation == "read":
        from core.agency.task_result_bindings import observed_file_text

        try:
            file_text = observed_file_text(result)
        except ValueError:
            # A readable preview may lack the complete source required by a dependent computation.
            pass
    if (turn := current_turn()) is not None:
        if truncated:
            disposition = FileDisposition.PARTIAL
        turn.record_receipt("file_result_observed", {
            "capability": name,
            "operation": operation,
            "clause_digest": sha256(said.encode()).hexdigest(),
            "disposition": disposition.value,
            **({"complete_observation": True} if complete_observation else {}),
        }, once=True)
        offer_activity(FILE_OBSERVATION_SOURCE, disposition.workspace_payload(), "Observed the requested file operation")
    return OperationOutput(text, not truncated, status=status, file_text=file_text,
                           execution_complete=True if complete_observation else None)
