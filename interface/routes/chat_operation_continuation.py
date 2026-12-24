"""Resume declared operations under the original durable chat custody."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.invoking_herself import (
    _validated_skill_arguments,
    discoverable_skills,
    form_of,
    registered_argument_schema,
    result_form_of,
)
from core.cognition.operation_observations import declared_operation_observations
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.runtime_notice import the_runtimes_notice
from core.conversation.transcript_scope import desktop_transcript_host, is_desktop_epoch
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.runtime.argument_types import (
    OperationObservation,
    OwnedCollectionQuery,
    ScheduledDelivery,
    operation_argument_contracts,
)
from core.runtime.chat_delivery_journal import (
    ChatDeliveryJournalError,
    DeliveryIdentity,
    DeliveryState,
    canonical_request_hash,
    get_chat_delivery_journal,
)
from core.runtime.chat_delivery_progress import claim_chat_continued_effect
from core.runtime.pending_arguments import PendingArguments
from core.runtime.turn_outcome import current_turn
from core.skills.action_scope import (
    action_field_and_default,
    declared_action_name,
    declared_action_scopes,
    resolve_skill_target,
)
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN
from core.skills.file_operation import FileOperationSkill, FileOpInput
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


def _operation_snapshot(
    registration: Any, arguments: dict[str, Any], operation: str, missing: frozenset[str], session_id: str,
    *, observation: OperationObservation | None = None, options: frozenset[str] = frozenset(),
    allow_file_effect: bool = False,
) -> dict[str, Any] | None:
    """Keep the observed arguments and scope of an admitted continuation."""
    form = form_of(registration, load_class=False) or form_of(registration)
    target = resolve_skill_target(registration)
    from core.cognition.described_operation import registered_description_contract

    if observation is None and not options and (contract := registered_description_contract(registration, operation)):
        described_form, description, roles = contract
        if (described_form is not form or arguments.keys() - form.model_fields.keys()
                or missing != frozenset(name for name, info in form.model_fields.items()
                                       if info.is_required() and name not in arguments)):
            return None
        return {
            "session": _continuation_scope(session_id),
            "schema": canonical_request_hash(form.model_json_schema()),
            "contract_version": getattr(registration, "contract_version", "1"),
            "implementation": getattr(registration, "source_sha256", ""),
            "operation": operation, "scope": "pure_compute",
            "observed": dict(arguments), "missing": sorted(missing),
            "description_contract": canonical_request_hash({"description": description, "roles": roles}),
        }
    registered_file = form is FileOpInput and (target is FileOperationSkill or isinstance(target, FileOperationSkill))
    owned_query = any(isinstance(rule, OwnedCollectionQuery) and rule.operation == operation
                      for info in getattr(form, "model_fields", {}).values() for rule in info.metadata)
    schedules = [{name, rule.delay_field} for name, info in getattr(form, "model_fields", {}).items()
                 for rule in info.metadata if isinstance(rule, ScheduledDelivery) and rule.operation == operation]
    scheduled = len(schedules) == 1
    if not getattr(form, "foreground_operation_binding", False) and not registered_file and not owned_query and not scheduled:
        return None
    selector, _ = action_field_and_default(target)
    if not selector or not (missing | arguments.keys()) <= form.model_fields.keys() or missing & arguments.keys():
        return None
    scopes = declared_action_scopes(target)
    scheduled_creation = False
    if options:
        if selector not in missing or observation is not None:
            return None
        contracts = operation_argument_contracts(form, selector)
        provided = missing | arguments.keys()
        if any(choice not in contracts or scopes.get(choice.casefold()) not in _RESUMABLE_EFFECTS
               or not contracts[choice].required <= provided or not contracts[choice].accepts_supplied(provided)
               for choice in options):
            return None
        scope = None
    else:
        scope = scopes.get(operation)
        scheduled_creation = (
            scheduled and scope == "read_write_artifacts" and observation is None
            and (missing | arguments.keys()) == schedules[0] | {selector}
        )
        confirmed_scope = scope in _RESUMABLE_EFFECTS or scheduled_creation or (
            allow_file_effect and scope == "state_mutation" and registered_file
            and len(missing) == 1 and observation is None
        )
        if selector not in arguments or declared_action_name(target, arguments) != operation or not confirmed_scope:
            return None
    result_contract = {}
    if observation is not None:
        output = result_form_of(registration)
        if (output is None or observation.result_field not in output.model_fields
                or all(rule != observation for _, rule in declared_operation_observations(form, selector, {operation}))):
            return None
        declaration = asdict(observation)
        if not observation.source_predicate:
            declaration.pop("source_predicate")
        if not observation.request_predicate:
            declaration.pop("request_predicate")
        result_contract = {
            "observation": declaration,
            "result_schema": canonical_request_hash(output.model_json_schema()),
        }
    return {
        "session": _continuation_scope(session_id),
        "schema": canonical_request_hash(form.model_json_schema()),
        "contract_version": getattr(registration, "contract_version", "1"),
        "implementation": getattr(registration, "source_sha256", ""),
        "operation": operation,
        "scope": scope,
        "observed": arguments,
        "missing": sorted(missing),
        **({"options": sorted(options)} if options else {}),
        **({"scheduled_creation": True} if scheduled_creation else {}),
        **result_contract,
    }


def continuation_receipt(
    registration: Any, pending: PendingArguments, session_id: str, *,
    observation: OperationObservation | None = None, allow_file_effect: bool = False,
) -> dict[str, Any] | None:
    return _operation_snapshot(
        registration, dict(pending.observed), pending.operation.casefold(), pending.missing, session_id,
        observation=observation, options=pending.operation_options, allow_file_effect=allow_file_effect,
    )


def inquiry_snapshot(
    registration: Any, source: str, arguments: dict[str, Any], session_id: str,
) -> dict[str, Any] | None:
    """Preserve the observed inputs with the contract that admitted a read."""
    schema = registered_argument_schema(registration)
    if not schema:
        return None
    return {
        "session": _continuation_scope(session_id), "schema": canonical_request_hash(schema),
        "contract_version": getattr(registration, "contract_version", "1"),
        "implementation": getattr(registration, "source_sha256", ""),
        "inquiry_source": source, "observed": dict(arguments),
    }


def pending_inquiry_receipt(
    registration: Any, source: str, pending: PendingArguments, session_id: str,
) -> dict[str, Any] | None:
    """Keep the exact source and settings while waiting for its topic."""
    from core.cognition.inquiry_sources import registered_inquiry_sources
    from interface.routes.chat_inquiry_clarification import _query_field

    fields = {field for annotation in ("auraInquirySource", "auraOptionalInquirySource")
              if (declaration := _query_field(registration, annotation)) is not None
              for field, identity in (declaration,) if identity == source}
    if len(fields) != 1 or fields != pending.missing or pending.operation_options:
        return None
    target = resolve_skill_target(registration)
    if getattr(target, "inquiry_object_operation", None) != pending.operation:
        return None
    observed = dict(pending.observed)
    snapshot = inquiry_snapshot(registration, source, observed, session_id)
    if snapshot is None:
        return None
    matched = [candidate for candidate in registered_inquiry_sources(target)
               if candidate.identity == source and candidate.available
               and all(observed.get(key) == value for key, value in candidate.parameters)]
    if not matched:
        return None
    specificity = max(len(candidate.parameters) for candidate in matched)
    scopes = [{
        "root": candidate.root, "access": candidate.access, "parameters": dict(candidate.parameters),
    } for candidate in matched if len(candidate.parameters) == specificity]
    if len(scopes) != 1:
        return None
    return {**snapshot, "operation": pending.operation, "missing": sorted(fields), "source_scope": scopes[0]}


def _advance_inquiry(
    registration: Any, pending: PendingArguments, said: str,
) -> tuple[dict[str, Any] | None, str]:
    from core.cognition.invoking_herself import _validate_bound_read
    from core.cognition.what_each_input_is import _written_in

    topic = said.strip()
    written = _written_in(topic)
    if len(written) == 1 and written[0][0] == "quoted words" and written[0][2:] == (0, len(topic)):
        topic = written[0][1]
    if not 0 < len(topic) <= 4096 or not topic.strip():
        return None, "Enter the topic you want to look up."
    field, = pending.missing
    arguments = dict(pending.observed) | {field: topic}
    result, detail = _validate_bound_read(registration, arguments, include_defaults=False)
    if result is None or result != arguments:
        return None, detail or "The answer does not fit the original source’s query contract."
    return result, ""


def _inquiry_snapshot(reading: _OperationReading, session_id: str) -> dict[str, Any] | None:
    if (not reading.inquiry_source or reading.arguments is None or reading.pending is not None
            or reading.effect_scope != "read_only" or reading.operation != "search"):
        return None
    return inquiry_snapshot(reading.registration, reading.inquiry_source, reading.arguments, session_id)


def _group_snapshot(
    members: tuple[tuple[str, _OperationReading], ...], session_id: str, original_turn_id: str,
) -> dict[str, Any] | None:
    rows = []
    for clause, reading in members:
        if reading.inquiry_source:
            snapshot = _inquiry_snapshot(reading, session_id)
            if snapshot is None:
                return None
            rows.append({"clause": clause, "capability": reading.name, "binding": snapshot, "question": ""})
            continue
        pending, arguments = reading.pending, reading.arguments
        if pending is not None:
            snapshot = continuation_receipt(reading.registration, pending, session_id, observation=reading.observation)
        elif arguments is not None:
            snapshot = _operation_snapshot(
                reading.registration, dict(arguments), reading.operation, frozenset(), session_id,
                observation=reading.observation,
            )
        else:
            return None
        if snapshot is None or (pending is None and snapshot["scope"] != reading.effect_scope):
            return None
        rows.append({"clause": clause, "capability": reading.name,
                     "binding": snapshot, "question": pending.question if pending else ""})
    for index, (row, (_, reading)) in enumerate(zip(rows, members, strict=True)):
        if reading.prerequisites == (index - 1,):
            row["after_previous"] = True
        elif reading.prerequisites:
            row["prerequisites"] = list(reading.prerequisites)
    return {"session": _continuation_scope(session_id), "group": rows, "original_turn_id": original_turn_id}


async def serve_pending_operation_group(
    said: str, members: tuple[tuple[str, _OperationReading], ...], session_id: str, *, original_turn_id: str = "",
) -> JSONResponse | None:
    if not original_turn_id and (turn := current_turn()) is not None:
        original_turn_id = turn.turn_id
    saved = await asyncio.to_thread(_group_snapshot, members, session_id, original_turn_id)
    if saved is None:
        return None
    selected = next((reading for _, reading in members if reading.pending is not None), None)
    if selected is None or selected.pending is None:
        return None
    return await serve_pending_arguments(
        selected.name, selected.pending, said=said, status="operation_group_open", continuation=saved,
    )


def _restore_group(saved: dict[str, Any], session_id: str) -> tuple[tuple[str, _OperationReading], ...] | None:
    from core.cognition.procedure import _same_constant
    from interface.routes.chat_registered_binding import _MAX_GROUP_MEMBERS

    rows = saved.get("group")
    if not isinstance(rows, list) or not 2 <= len(rows) <= _MAX_GROUP_MEMBERS:
        return None
    catalog = discoverable_skills()
    readings = []
    for index, row in enumerate(rows):
        name, snapshot, clause = row["capability"], row["binding"], row["clause"]
        after_previous = row.get("after_previous", False)
        if type(after_previous) is not bool or (after_previous and index == 0):
            return None
        prerequisites = row.get("prerequisites", [index - 1] if after_previous else [])
        if (after_previous and "prerequisites" in row or not isinstance(prerequisites, list)
                or len(prerequisites) > index
                or any(type(prior) is not int or not 0 <= prior < index for prior in prerequisites)
                or prerequisites != sorted(set(prerequisites))):
            return None
        if not isinstance(clause, str) or not clause.strip() or len(clause) > 4096:
            return None
        registration = catalog.get(name)
        if name in NOT_OFFERED_TO_A_TURN or registration is None or not getattr(registration, "enabled", True):
            return None
        if "inquiry_source" in snapshot:
            from interface.routes.chat_inquiry_clarification import _bound_inquiries

            inquiries = _bound_inquiries(clause, catalog=catalog, include_default_source=False)
            if len(inquiries) != 1:
                return None
            bound_name, owner, identity, arguments, _ = inquiries[0]
            if bound_name != name or owner is not registration or arguments is None:
                return None
            reading = _OperationReading(name, registration, "search", "read_only", arguments, "", inquiry_source=identity)
            if not _same_constant(_inquiry_snapshot(reading, session_id), snapshot):
                return None
            readings.append((clause, replace(reading, prerequisites=tuple(prerequisites))))
            continue
        operation, observed = snapshot["operation"], snapshot["observed"]
        missing = frozenset(snapshot["missing"])
        options = frozenset(snapshot.get("options", ()))
        observation = OperationObservation(**snapshot["observation"]) if "observation" in snapshot else None
        if _operation_snapshot(registration, observed, operation, missing, session_id,
                               observation=observation, options=options) != snapshot:
            return None
        arguments = None
        pending = None
        if missing:
            pending = PendingArguments(operation, observed, missing, row["question"], operation_options=options)
        else:
            arguments, _ = _validated_skill_arguments(registration, given=observed, inquiry="")
            if arguments is None or not _same_constant(arguments, observed):
                return None
        readings.append((clause, _OperationReading(
            name, registration, operation, snapshot["scope"], arguments, "", pending, observation=observation,
            prerequisites=tuple(prerequisites),
        )))
    return tuple(readings)


def _supplied_values(form: type, pending: PendingArguments, said: str, *, selector: str = "") -> dict[str, Any]:
    from core.cognition.artifact_property_clauses import read_property_reply
    from core.cognition.structured_operation_arguments import read_payload_reply
    from core.cognition.what_each_input_is import _could_be, _semantic_type, held_in

    if said.rstrip().endswith("?"):
        return {}
    missing = pending.missing
    if payload := read_payload_reply(form, said, missing=missing):
        return payload
    if properties := read_property_reply(form, said, allowed_fields=missing | pending.observed.keys()):
        return {name: source.value for name, source in properties.items()}
    if len(missing) != 1 and not pending.operation_options:
        return {}
    start = len(said) - len(said.lstrip())
    end = len(said.rstrip(" .!\t\r\n"))
    choice = [value for value in pending.operation_options if value.casefold() == said[start:end].casefold()]
    if len(choice) == 1 and selector in missing:
        return {selector: choice[0]}
    observations = tuple(
        item for item in held_in(said)
        if item.at == (start, end) and not (item.asks or item.reference or item.outside)
    )
    candidates = {}
    for name in missing - ({selector} if pending.operation_options else set()):
        info = form.model_fields[name]
        answers = [value for item in observations for valid, value in [_could_be(item, info, _semantic_type(info))] if valid]
        if answers and all(type(answer) is type(answers[0]) and answer == answers[0] for answer in answers):
            candidates[name] = answers[0]
    if len(candidates) != 1:
        return {}
    return candidates


def _advance_operation(reading: _OperationReading, said: str) -> tuple[_OperationReading | None, list[str], str]:
    """Bind an answer against only the open fields and recheck the known arguments."""
    from core.cognition.procedure import _same_constant

    pending = reading.pending
    form = form_of(reading.registration)
    if pending is None or form is None or not pending.missing <= form.model_fields.keys():
        return None, [], "The capability cannot accept the requested inputs."
    target = resolve_skill_target(reading.registration)
    selector, _ = action_field_and_default(target)
    from core.cognition.described_operation import (
        question_for_roles,
        read_described_reply,
        registered_description_contract,
    )

    described = (registered_description_contract(reading.registration, pending.operation)
                 if reading.effect_scope == "pure_compute" and reading.observation is None and not pending.operation_options else None)
    supplied = (read_described_reply(form, described[2], pending, said) if described
                else _supplied_values(form, pending, said, selector=selector))
    schedules = [rule for info in form.model_fields.values() for rule in info.metadata
                 if isinstance(rule, ScheduledDelivery) and rule.operation == pending.operation]
    if schedules and pending.missing - supplied.keys():
        from core.cognition.located_arguments import read_located_action

        complete, replayed_operation, incomplete = read_located_action(form, said, scheduled_reply_to=pending.operation)
        if replayed_operation == pending.operation:
            supplied = supplied | (complete or (dict(incomplete.observed) if incomplete is not None else {}))
    if not supplied and pending.operation_options:
        from core.cognition.invoking_herself import bind_scoped_operation_arguments

        complete, _ = bind_scoped_operation_arguments(reading.registration, said, scopes=_RESUMABLE_EFFECTS)
        if complete is not None:
            explicit = {name: value for name, value in complete.items() if value is not None}
            if explicit.keys() <= pending.missing | pending.observed.keys():
                supplied = explicit
    if any(name in supplied and not _same_constant(supplied[name], value) for name, value in pending.observed.items()):
        return None, [], "The answer changed an input the original request had already established."
    values = {name: value for name, value in supplied.items() if name in pending.missing}
    given = dict(pending.observed) | values
    missing = pending.missing - values.keys()
    operation, scope, options = pending.operation, reading.effect_scope, pending.operation_options
    if options and selector in values:
        operation = declared_action_name(target, given)
        scope = declared_action_scopes(target).get(operation)
        if not isinstance(given[selector], str) or given[selector] not in options or scope not in _RESUMABLE_EFFECTS:
            return None, [], "The answer must choose one of the offered operations."
        options = frozenset()
    if missing:
        fields = ", ".join(field.replace("_", " ") for field in sorted(missing))
        question = question_for_roles(described[2], missing) if described else f"What should Aura use for {fields}?"
        if options and selector in missing:
            question += " Choose " + " or ".join(sorted(options)) + "."
        waiting = PendingArguments(operation, given, missing, question, operation_options=options)
        return replace(reading, operation=operation, effect_scope=scope, pending=waiting), sorted(values), ""
    arguments, failure = _validated_skill_arguments(reading.registration, given=given, inquiry="")
    if (arguments is None or (not described and declared_action_name(target, arguments) != operation)
            or any(not _same_constant(arguments.get(key), value) for key, value in given.items())):
        return None, [], failure or "The answer changed an input the original request had already established."
    return replace(reading, operation=operation, effect_scope=scope, arguments=arguments, pending=None), sorted(values), ""


async def resume_operation(said: str, *, reply_to: str, delivery_session: str) -> JSONResponse:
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
    if "group" in saved:
        return await _resume_operation_group(said, saved, record.turn_id, scope.session_id)
    name = response.get("binding_capability")
    registration = discoverable_skills().get(name) if isinstance(name, str) else None
    if registration is None or name in NOT_OFFERED_TO_A_TURN or not getattr(registration, "enabled", True):
        return await unavailable("The original capability is no longer available.")
    try:
        pending = PendingArguments(saved["operation"], saved["observed"], frozenset(saved["missing"]), response["notice"],
                                   operation_options=frozenset(saved.get("options", ())))
        observation = OperationObservation(**saved["observation"]) if "observation" in saved else None
    except (KeyError, TypeError, ValueError):
        return await unavailable("The original operation has no usable argument record.")
    if "inquiry_source" in saved:
        from interface.routes.chat_inquiry_clarification import run_bound_inquiry

        source = saved["inquiry_source"]
        if not isinstance(source, str) or await asyncio.to_thread(
            pending_inquiry_receipt, registration, source, pending, scope.session_id,
        ) != saved:
            return await unavailable("The original source or its query contract changed. Please restate the request.")
        arguments, problem = await asyncio.to_thread(_advance_inquiry, registration, pending, said)
        if arguments is None:
            return await serve_pending_arguments(
                name, replace(pending, question=problem), said=said, status="inquiry_arguments_open", continuation=saved,
            )
        turn.record_receipt("inquiry_arguments_continued", {
            "original_turn_id": record.turn_id, "source": source, "answered_fields": sorted(pending.missing),
            "reply_digest": sha256(said.encode()).hexdigest(),
        }, once=True)
        return await run_bound_inquiry(said, bound=[(name, registration, source, arguments, "")])
    snapshot = await asyncio.to_thread(
        continuation_receipt, registration, pending, scope.session_id,
        observation=observation, allow_file_effect=True,
    )
    if snapshot != saved:
        return await unavailable("The capability contract changed. Please restate the full request.")

    reading = _OperationReading(
        name, registration, pending.operation, saved["scope"], None, "", pending, observation=observation,
    )
    updated, answered, failure = await asyncio.to_thread(_advance_operation, reading, said)
    if updated is None:
        return await unavailable(failure)
    file_mutation = saved["scope"] == "state_mutation"
    claimed_operation = file_mutation or saved.get("scheduled_creation") is True
    if updated.pending is not None:
        if claimed_operation:
            continuation = None
            updated = replace(updated, pending=replace(
                updated.pending,
                question=(
                    "Reply to the original question with the file operation’s missing input." if file_mutation else
                    "Reply to the original question with all of its missing inputs together."
                ),
            ))
        else:
            continuation = await asyncio.to_thread(
                continuation_receipt, registration, updated.pending, scope.session_id, observation=observation,
            )
        return await serve_pending_arguments(name, updated.pending, said=said, continuation=continuation)
    if claimed_operation:
        effect_hash = canonical_request_hash({
            "capability": name, "contract": saved, "arguments": updated.arguments,
        })
        try:
            claimed = await claim_chat_continued_effect(record, effect_hash)
        except ChatDeliveryJournalError:
            return await unavailable(
                "The file operation could not acquire its delivery record. Check its status before retrying."
                if file_mutation else
                "The reminder could not acquire its delivery record. Check its status before retrying."
            )
        if not claimed:
            return await unavailable("The original operation already has an answer or the replying turn is no longer current.")
    turn.record_receipt("operation_arguments_continued", {
        "original_turn_id": record.turn_id, "answered_fields": answered,
        "reply_digest": sha256(said.encode()).hexdigest(),
    }, once=True)
    return await run_bound_operation(said, readings=[updated])



async def _resume_operation_group(
    said: str, saved: dict[str, Any], previous_turn_id: str, session_id: str,
) -> JSONResponse:
    from interface.routes.chat_registered_binding import _execute_operation_group

    async def unavailable(message: str) -> JSONResponse:
        return await no_reply_response(why=the_runtimes_notice(why=message),
                                       status="binding_reply_unavailable", user_message=said)

    try:
        members = await asyncio.to_thread(_restore_group, saved, session_id)
    except (KeyError, TypeError, ValueError):
        members = None
    if not members:
        return await unavailable("An original operation could not be recovered under its current contract.")
    position = next((index for index, (_, reading) in enumerate(members) if reading.pending is not None), None)
    if position is None:
        return await unavailable("The operation group has no pending inputs.")
    clause, selected = members[position]
    updated, answered, failure = await asyncio.to_thread(_advance_operation, selected, said)
    if updated is None:
        return await unavailable(failure)
    original_turn_id = str(saved.get("original_turn_id") or previous_turn_id)
    if (turn := current_turn()) is not None:
        turn.record_receipt("operation_group_continued", {
            "original_turn_id": original_turn_id, "previous_turn_id": previous_turn_id,
            "ordinal": position + 1, "answered_fields": answered,
        }, once=True)
    amended = (*members[:position], (clause, updated), *members[position + 1:])
    if any(reading.pending is not None for _, reading in amended):
        response = await serve_pending_operation_group(said, amended, session_id, original_turn_id=original_turn_id)
    else:
        response = await _execute_operation_group(said, amended, original_turn_id=original_turn_id)
    return response if response is not None else await unavailable("The operation group could not be resumed.")
