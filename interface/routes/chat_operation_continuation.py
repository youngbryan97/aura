"""Resume observed read and compute operations from durable chat custody."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.invoking_herself import _validated_skill_arguments, discoverable_skills, form_of
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.runtime_notice import the_runtimes_notice
from core.conversation.transcript_scope import desktop_transcript_host, is_desktop_epoch
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.runtime.chat_delivery_journal import (
    ChatDeliveryJournalError,
    DeliveryIdentity,
    DeliveryState,
    canonical_request_hash,
    get_chat_delivery_journal,
)
from core.runtime.pending_arguments import PendingArguments
from core.runtime.turn_outcome import current_turn
from core.skills.action_scope import (
    action_field_and_default,
    declared_action_name,
    declared_action_scopes,
    resolve_skill_target,
)
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN
from interface.routes.chat_bound_operation import _OperationReading, run_bound_operation
from interface.routes.chat_no_reply import no_reply_response
from interface.routes.chat_pending_arguments import serve_pending_arguments

_RESUMABLE_EFFECTS = frozenset({"pure_compute", "read_only"})


def _continuation_scope(session_id: str) -> str:
    """Recognize the durable desktop transcript across runtime-issued epochs."""
    if is_desktop_epoch(session_id):
        identity = f"desktop:{desktop_transcript_host(session_id)}"
    else:
        identity = f"session:{session_id}"
    return sha256(identity.encode()).hexdigest()


def continuation_receipt(registration: Any, pending: PendingArguments, session_id: str) -> dict[str, Any] | None:
    """Keep only a declared, scoped operation with an established selector."""
    form = form_of(registration, load_class=False) or form_of(registration)
    if not getattr(form, "foreground_operation_binding", False):
        return None
    target = resolve_skill_target(registration)
    selector, _ = action_field_and_default(target)
    if selector not in pending.observed:
        return None
    operation = declared_action_name(target, dict(pending.observed))
    scope = declared_action_scopes(target).get(operation)
    if operation != pending.operation.casefold() or scope not in _RESUMABLE_EFFECTS:
        return None
    return {
        "session": _continuation_scope(session_id),
        "schema": canonical_request_hash(form.model_json_schema()),
        "contract_version": getattr(registration, "contract_version", "1"),
        "implementation": getattr(registration, "source_sha256", ""),
        "operation": operation,
        "scope": scope,
        "observed": dict(pending.observed),
        "missing": sorted(pending.missing),
    }


def _supplied_values(form: type, missing: frozenset[str], said: str) -> dict[str, Any]:
    from core.cognition.artifact_property_clauses import read_property_clause
    from core.cognition.what_each_input_is import _could_be, _semantic_type, held_in

    if said.rstrip().endswith("?"):
        return {}
    if properties := read_property_clause(form, said, allowed_fields=missing, same_artifact=True):
        return {name: source.value for name, source in properties.items()}
    if len(missing) != 1:
        return {}
    name, = missing
    start = len(said) - len(said.lstrip())
    end = len(said.rstrip(" .!\t\r\n"))
    info = form.model_fields[name]
    answers = [
        value for item in held_in(said)
        if item.at == (start, end) and not (item.asks or item.reference or item.outside)
        for valid, value in [_could_be(item, info, _semantic_type(info))] if valid
    ]
    if not answers or any(type(answer) is not type(answers[0]) or answer != answers[0] for answer in answers):
        return {}
    return {name: answers[0]}


async def resume_operation(said: str, *, reply_to: str, delivery_session: str) -> JSONResponse:
    from core.cognition.procedure import _same_constant

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()

    async def unavailable(message: str) -> JSONResponse:
        return await no_reply_response(why=the_runtimes_notice(why=message),
                                       status="binding_reply_unavailable", user_message=said)

    if (scope is None or scope.principal_surface != "owner" or not scope.principal_id or turn is None
            or custody is None or custody.session_id != scope.session_id or not custody.admits_current_execution()):
        return await unavailable("This turn cannot answer a pending operation.")
    try:
        identity = DeliveryIdentity.create(
            principal=scope.principal_id, session_id=delivery_session, idempotency_key=reply_to,
        )
        journal = await asyncio.to_thread(get_chat_delivery_journal)
        record = await journal.get(identity)
    except (ChatDeliveryJournalError, ValueError):
        return await unavailable("The original operation could not be recovered.")
    response = record.response if record is not None and record.state is DeliveryState.COMPLETED else None
    saved = response.get("binding_continuation") if response and response.get("awaiting_input") is True else None
    if not isinstance(saved, dict) or saved.get("session") != _continuation_scope(scope.session_id):
        return await unavailable("There is no matching pending operation in this conversation.")
    name = response.get("binding_capability")
    registration = discoverable_skills().get(name) if isinstance(name, str) else None
    if registration is None or name in NOT_OFFERED_TO_A_TURN or not getattr(registration, "enabled", True):
        return await unavailable("The original capability is no longer available.")
    try:
        pending = PendingArguments(saved["operation"], saved["observed"], frozenset(saved["missing"]), response["notice"])
    except (KeyError, TypeError, ValueError):
        return await unavailable("The original operation has no usable argument record.")
    if await asyncio.to_thread(continuation_receipt, registration, pending, scope.session_id) != saved:
        return await unavailable("The capability contract changed. Please restate the full request.")

    form = form_of(registration)
    if not pending.missing <= form.model_fields.keys():
        return await unavailable("The capability cannot accept the requested inputs.")
    values = await asyncio.to_thread(_supplied_values, form, pending.missing, said)
    given = dict(pending.observed) | values
    missing = pending.missing - values.keys()
    if missing:
        fields = ", ".join(field.replace("_", " ") for field in sorted(missing))
        still_open = PendingArguments(pending.operation, given, missing, f"What should Aura use for {fields}?")
        continuation = await asyncio.to_thread(continuation_receipt, registration, still_open, scope.session_id)
        return await serve_pending_arguments(name, still_open, said=said, continuation=continuation)
    arguments, failure = await asyncio.to_thread(_validated_skill_arguments, registration, given=given, inquiry="")
    target = resolve_skill_target(registration)
    if (arguments is None or declared_action_name(target, arguments) != pending.operation
            or any(not _same_constant(arguments.get(key), value) for key, value in pending.observed.items())):
        return await unavailable(failure or "The answer changed an input the original request had already established.")
    turn.record_receipt("operation_arguments_continued", {
        "original_turn_id": record.turn_id, "answered_fields": sorted(values),
        "reply_digest": sha256(said.encode()).hexdigest(),
    }, once=True)
    return await run_bound_operation(
        said, readings=[_OperationReading(name, registration, pending.operation, saved["scope"], arguments, "")],
    )
