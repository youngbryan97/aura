"""Compare the registered capability readings before granting a dispatch."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.inquiry_sources import share_inquiry_sources
from core.cognition.invoking_herself import share_registered_argument_schemas
from core.cognition.what_each_input_is import (
    InquiryScopeGap,
    _in_plain_words,
    _read_as_asked,
    _semantic_type,
    _written_in,
    displaced_request_predicate,
    has_argument_literal,
    pending_argument_clause,
    share_held_observations,
)
from core.conversation.supporting_evidence import question_after_bound_sources
from core.language.english_grammar import LARGE, UNIVERSAL, binding_parser, fronted_preposition
from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates
from core.runtime.argument_types import ArgumentType
from core.runtime.pending_arguments import PendingArguments
from core.runtime.tool_result_contracts import literal_tool_output
from core.skills.file_operation import FileOperationSkill
from core.skills.http_request import HttpRequestSkill
from core.verify.turn_receipt import record_latency
from interface.routes.chat_bound_operation import (
    _OperationReading,
    _read_operations,
    execute_bound_operation,
    run_bound_operation,
)
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_file_binding import (
    FileReading,
    read_file_operation,
    run_bound_file_operation,
)
from interface.routes.chat_floor_analysis import (
    SourceComputationRequest,
    execute_source_computation,
    record_source_computation_for_question,
    run_bound_source_computation,
)
from interface.routes.chat_inquiry_clarification import (
    BindingClarification,
    InquiryReading,
    _active_owner,
    _bound_inquiries,
    binding_clarifications,
    run_bound_inquiry,
    serve_binding_clarification,
)


_Readings = tuple[list[_OperationReading], FileReading | None, list[InquiryReading], list[BindingClarification]]


def _single_argument_reading(readings: _Readings) -> _OperationReading | None:
    """Put one unambiguous reading in the common form used by operation groups."""
    from core.skills.action_scope import resolve_skill_target

    operations, file, inquiries, clarifications = readings
    if len(operations) + int(file is not None) + len(inquiries) != 1 or clarifications:
        return None
    if operations:
        return operations[0]
    if file is not None:
        action = file.arguments.get("action", "") if file.arguments is not None else (
            file.pending.operation if file.pending is not None else ""
        )
        return _OperationReading(FileOperationSkill.name, file.registration, action, None,
                                 file.arguments, file.gap, file.pending)
    name, registration, source, arguments, gap = inquiries[0]
    pending = gap if isinstance(gap, PendingArguments) else None
    operation = getattr(resolve_skill_target(registration), "inquiry_object_operation", "")
    return _OperationReading(name, registration, operation,
                             "read_only", arguments, "", pending, inquiry_source=source)


def _completes_arguments(original: _OperationReading, candidate: _OperationReading | None) -> bool:
    from core.cognition.procedure import _same_constant

    pending = original.pending
    if pending is None or candidate is None or candidate.arguments is None:
        return False
    if (original.registration is not candidate.registration
            or (original.name, pending.operation, original.inquiry_source)
            != (candidate.name, candidate.operation, candidate.inquiry_source)):
        return False
    arguments = candidate.arguments
    return pending.missing <= arguments.keys() and all(
        name in arguments and _same_constant(arguments[name], value)
        for name, value in pending.observed.items()
    )


_WRITTEN_LOCATORS = frozenset({ArgumentType.FILESYSTEM_PATH, ArgumentType.WEB_ADDRESS})


def _read(said: str) -> _Readings:
    from core.cognition.invoking_herself import discoverable_skills, form_of

    catalog = dict(discoverable_skills())
    with share_held_observations():
        readings = _read_once(said, catalog)
    prior = _single_argument_reading(readings)
    if any(readings) and (prior is None or prior.pending is None or prior.pending.operation_options):
        return readings
    if prior is not None and prior.pending is not None and (form := form_of(prior.registration)) is not None:
        # Reparsing can repair attachment. It cannot supply an address that
        # no literal reader found. Retain the existing operation and its gap.
        for name in prior.pending.missing:
            field = form.model_fields.get(name)
            kind = _semantic_type(field) if field is not None else None
            if kind in _WRITTEN_LOCATORS and not has_argument_literal(said, kind):
                return readings

    plain, _ = _in_plain_words(said, _written_in(said))
    document, offset = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return readings
    root = next(document.sents).root
    directed = directed_predicates(document)
    denied = {(document[index].idx - offset, document[index].lemma_) for index in denied_predicates(document)}
    predicate = root if root.i in directed else displaced_request_predicate(document)
    if predicate is None and not directed and not denied and fronted_preposition(root) is not None:
        # The leading phrase and comma locate the proposed action even when
        # the first parser assigns the head a nominal part of speech.
        predicate = root
    if predicate is None or predicate.idx < offset:
        return readings
    companions = [document[index] for index in directed if index != predicate.i]
    if any(word.dep_ != "conj" or word.head != predicate for word in companions):
        return readings
    coordinated = {(word.idx - offset, word.lemma_) for word in companions}
    predicate_at = predicate.idx - offset
    fronted = fronted_preposition(predicate, governor=predicate.head)
    for grammar in (LARGE, UNIVERSAL):
        alternative, offset = _read_as_asked(plain, grammar=grammar)
        if alternative is None or len(tuple(alternative.sents)) != 1:
            continue
        root = next(alternative.sents).root
        acts = directed_predicates(alternative)
        if (root.idx - offset != predicate_at or root.lemma_ != predicate.lemma_ or root.i not in acts):
            continue
        if {(alternative[index].idx - offset, alternative[index].lemma_)
                for index in denied_predicates(alternative)} != denied:
            continue
        other_acts = [alternative[index] for index in acts if index != root.i]
        if (any(word.dep_ != "conj" or word.head != root for word in other_acts)
                or {(word.idx - offset, word.lemma_) for word in other_acts} != coordinated):
            continue
        if fronted is not None and fronted_preposition(root) is None:
            continue
        # Run discovery and the existing contracts again on the entire input.
        with binding_parser(grammar), share_held_observations():
            recovered = _read_once(said, catalog, allow_excerpt=False,
                                   include_default_source=fronted is None and fronted_preposition(root) is None)
        if prior is None and any(recovered):
            return recovered
        if prior is not None and _completes_arguments(prior, _single_argument_reading(recovered)):
            return recovered
    return readings


def _read_once(said: str, catalog: Mapping[str, Any], *, allow_excerpt: bool = True,
               include_default_source: bool = True) -> _Readings:
    file_registration = catalog.get(FileOperationSkill.name)
    operations = _read_operations(said, catalog)
    file = read_file_operation(said, file_registration) if file_registration is not None else None
    inquiries = _bound_inquiries(said, catalog=catalog, include_default_source=include_default_source)
    clarifications = binding_clarifications(said, catalog=catalog)
    if (not allow_excerpt or clarifications or any(item.arguments is not None or item.pending is not None for item in operations)
            or (file is not None and (file.arguments is not None or file.pending is not None))
            or any(item[3] is not None or isinstance(item[4], (PendingArguments, InquiryScopeGap)) for item in inquiries)):
        return operations, file, inquiries, clarifications
    excerpt = pending_argument_clause(said)
    if excerpt is None:
        return operations, file, inquiries, clarifications

    # The entire request must be observed to dispatch or offer an executable
    # restatement. A clause on its own can only tell us what still needs asking.
    excerpt_operations = _read_operations(excerpt, catalog)
    open_file = read_file_operation(excerpt, file_registration) if file_registration is not None else None
    excerpt_inquiries = _bound_inquiries(excerpt, catalog=catalog)
    if (any(item.arguments is not None for item in excerpt_operations)
            or (open_file is not None and open_file.arguments is not None)
            or any(item[3] is not None for item in excerpt_inquiries)):
        return operations, file, inquiries, clarifications
    open_operations = [item for item in excerpt_operations if item.pending is not None]
    if open_file is not None and open_file.pending is None:
        open_file = None
    open_inquiries = [item for item in excerpt_inquiries if isinstance(item[4], PendingArguments)]
    if open_operations or open_file is not None or open_inquiries:
        return open_operations, open_file, open_inquiries, []
    return operations, file, inquiries, clarifications


# The turn ledger and the delivery envelope both have finite room.
_MAX_GROUP_MEMBERS = 8
_MAX_GROUP_SECONDS = 35.0
type _GroupMember = tuple[str, _OperationReading | SourceComputationRequest]


def _group_source(member: _GroupMember) -> _OperationReading:
    operation = member[1]
    return operation.source if isinstance(operation, SourceComputationRequest) else operation


def _source_computation(clause: str, source: _OperationReading, consumer: str) -> SourceComputationRequest | None:
    from core.agency.task_procedure_transforms import OBSERVED_PROCEDURE_TRANSFORMS

    identity = source.name, source.operation, source.effect_scope
    is_file_read = identity == (FileOperationSkill.name, "read", "read_only")
    is_http_read = identity == (HttpRequestSkill.name, "get", "read_only") and source.observation is None
    if not (is_file_read or is_http_read):
        return None
    if consumer == "solve":
        return SourceComputationRequest(clause, source)
    matching = [adapter for transform, adapter in OBSERVED_PROCEDURE_TRANSFORMS
                if is_file_read and transform.predicate == consumer]
    if len(matching) == 1:
        return SourceComputationRequest(clause, source, matching[0])
    return None


def _read_inquiry_with_retention(said: str) -> list[InquiryReading]:
    from core.cognition.operation_requests import operation_clauses, result_consumer

    clauses = operation_clauses(said)
    if clauses is None or clauses.denied or len(clauses.parts) != 2:
        return []
    producer, consumer = clauses.parts
    if result_consumer(consumer, predicate="remember") is None:
        return []
    readings = _bound_inquiries(producer, include_default_source=False)
    if len(readings) != 1 or readings[0][3] is None or readings[0][4]:
        return []
    return readings


def _read_operation_group(
    said: str, *, allow_single: bool = False,
) -> tuple[bool, tuple[_GroupMember, ...]] | SourceComputationRequest | str | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.operation_requests import operation_clauses, result_consumer
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target

    clauses = operation_clauses(said, allow_single=allow_single)
    if clauses is None:
        return None
    catalog = dict(discoverable_skills())
    file_registration = catalog.get(FileOperationSkill.name)
    readings: list[_GroupMember] = []
    member_indices: list[int] = []
    for index, part in enumerate(clauses.parts[:_MAX_GROUP_MEMBERS + 1]):
        prerequisites = tuple(sorted({member_indices[prior] for prior in clauses.dependencies(index)}))
        identified = [item for item in _read_operations(part, catalog)
                      if (item.arguments is not None and item.effect_scope) or item.pending is not None]
        file = read_file_operation(part, file_registration) if file_registration is not None else None
        if file is not None and (file.arguments is not None or file.pending is not None):
            action = file.arguments["action"] if file.arguments is not None else file.pending.operation
            scopes = declared_action_scopes(resolve_skill_target(file.registration))
            identified.append(_OperationReading(FileOperationSkill.name, file.registration, action, scopes.get(action),
                                                file.arguments, file.gap, file.pending))
        inquiries = _bound_inquiries(part, catalog=catalog, include_default_source=False)
        for name, registration, source, arguments, gap in inquiries:
            if arguments is not None or isinstance(gap, PendingArguments):
                identified.append(_OperationReading(
                    name, registration, "search", "read_only", arguments, "",
                    gap if arguments is None else None, inquiry_source=source,
                ))
            elif isinstance(gap, InquiryScopeGap):
                return None
        if not identified and not clauses.denied and (consumer := result_consumer(part)) is not None:
            candidates = [(ordinal, candidate) for ordinal, (clause, earlier) in enumerate(readings)
                          if isinstance(earlier, _OperationReading)
                          and (candidate := _source_computation(clause, earlier, consumer.predicate)) is not None]
            if len(candidates) > 1:
                return "Which earlier reading should the calculation use?"
            if candidates:
                (ordinal, computation), = candidates
                if ordinal != len(readings) - 1:
                    return "Which operation supplies the result for this calculation?"
                retained = tuple(sorted(set(computation.source.prerequisites + prerequisites) - {ordinal}))
                readings[ordinal] = (part, replace(computation, source=replace(computation.source, prerequisites=retained)))
                member_indices.append(ordinal)
                continue
        if len(identified) != 1:
            return None
        member_indices.append(len(readings))
        readings.append((part, replace(identified[0], prerequisites=prerequisites)))
    if len(clauses.parts) > _MAX_GROUP_MEMBERS:
        return f"This request has more than {_MAX_GROUP_MEMBERS} operations. Split it into smaller requests."
    if clauses.denied and _group_source(readings[0]).arguments is None:
        return None
    if len(readings) == 1 and isinstance(computation := readings[0][1], SourceComputationRequest):
        return computation
    return clauses.denied, tuple(readings)


async def _gather_contextual_source_computation(said: str) -> JSONResponse | None:
    """Supply checked computations to a trailing question without answering it here."""
    from core.cognition.operation_requests import question_boundary_after_operation

    def read() -> tuple[int, SourceComputationRequest | tuple[_GroupMember, ...] | str] | None:
        if (boundary := question_boundary_after_operation(said)) is None:
            return None
        group = _read_operation_group(said[:boundary].strip(), allow_single=True)
        if isinstance(group, str):
            return boundary, group
        if group is None:
            return None
        if isinstance(group, SourceComputationRequest):
            pending = group.source.pending
            if pending is not None:
                return boundary, pending.question
            return (boundary, group) if group.source.arguments is not None else None
        denied, members = group
        sources = tuple(map(_group_source, members))
        if denied or any(source.effect_scope != "read_only" for source in sources):
            return None
        missing = tuple(dict.fromkeys(source.pending.question for source in sources if source.pending))
        if missing:
            return boundary, " ".join(missing)
        return (boundary, members) if all(source.arguments is not None for source in sources) else None

    with share_registered_argument_schemas(), share_inquiry_sources():
        binding = await asyncio.to_thread(read)
    if binding is None:
        return None
    boundary, bound = binding
    if isinstance(bound, SourceComputationRequest):
        return await run_bound_source_computation(said, bound, budget_s=_MAX_GROUP_SECONDS, question_at=boundary)
    if isinstance(bound, str):
        return await _open_operation_group(said, bound)
    return await _execute_operation_group(said, bound, question_at=boundary)


async def _open_operation_group(said: str, reason: str) -> JSONResponse:
    from core.conversation.runtime_notice import the_runtimes_notice
    from interface.routes.chat_no_reply import no_reply_response

    return await no_reply_response(why=the_runtimes_notice(why=reason), status="operation_group_open",
                                   user_message=said, awaiting_input=True)


async def _serve_operation_group(said: str) -> JSONResponse | None:
    began = time.monotonic()
    try:
        with share_registered_argument_schemas(), share_inquiry_sources():
            group = await asyncio.to_thread(_read_operation_group, said)
    finally:
        record_latency("binding", time.monotonic() - began)
    if group is None:
        return None
    if isinstance(group, SourceComputationRequest):
        return await run_bound_source_computation(said, group, budget_s=_MAX_GROUP_SECONDS)
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_no_reply import no_reply_response

    if isinstance(group, str):
        return await _open_operation_group(said, group)
    denied, members = group
    readings = tuple(map(_group_source, members))
    waiting = any(reading.pending for reading in readings)
    safe_to_compose = all(reading.effect_scope in {"pure_compute", "read_only"} for reading in readings)
    if not denied and not waiting and safe_to_compose and len(members) <= _MAX_GROUP_MEMBERS:
        return await _execute_operation_group(said, members)
    if (turn := current_turn()) is not None:
        turn.record_receipt("operation_group_withheld", {
            "denied": denied,
            "operations": [{"capability": item.name, "operation": item.operation or item.pending.operation,
                            "missing": sorted(item.pending.missing) if item.pending else []} for item in readings],
        }, once=True)
    if denied:
        return await no_reply_response(
            why=the_runtimes_notice(why="No operation was run."), status="operation_omitted", user_message=said,
        )
    if waiting and all(isinstance(member, _OperationReading) for _, member in members):
        from core.conversation.our_shared_past import current_shared_past_scope
        from interface.routes.chat_operation_continuation import serve_pending_operation_group

        scope = current_shared_past_scope()
        if scope is not None:
            continuation = await serve_pending_operation_group(said, members, scope.session_id)
            if continuation is not None:
                return continuation
    questions = tuple(dict.fromkeys(item.pending.question for item in readings if item.pending is not None))
    if questions:
        reason = " ".join(questions)
    elif len(members) > _MAX_GROUP_MEMBERS:
        reason = f"This request has more than {_MAX_GROUP_MEMBERS} operations. Split it into smaller requests."
    else:
        reason = "This group includes an operation with side effects. Send it separately so its outcome can be tracked."
    return await no_reply_response(
        why=the_runtimes_notice(why=reason), status="operation_group_open",
        user_message=said, awaiting_input=True,
    )


async def _execute_operation_group(
    said: str, members: tuple[_GroupMember, ...], *, original_turn_id: str = "", question_at: int | None = None,
) -> JSONResponse | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.errors import record_degradation
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight
    from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
    from interface.routes.chat_http_shapes import observed_capability_response
    from interface.routes.chat_no_reply import no_reply_response

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if scope is None or custody is None or turn is None or not _active_owner(said):
        return None
    readings = tuple(map(_group_source, members))
    names = frozenset(reading.name for reading in readings) | frozenset(
        operation.computation_name for _, operation in members if isinstance(operation, SourceComputationRequest)
    )
    if not custody.claim_capability_dispatches(names, f"{turn.turn_id}:bound-operation-group"):
        return await no_reply_response(
            why="This turn already attempted a capability in the group.", status="operation_attempt_exists", user_message=said,
        )
    turn.record_receipt("operation_group_bound", {
        "utterance_digest": sha256(said.encode()).hexdigest(),
        "execution_policy": "independently_bound_reads_and_computations",
        **({"original_turn_id": original_turn_id} if original_turn_id else {}),
        "members": [{"capability": reading.name, "operation": reading.operation, "effect_scope": reading.effect_scope,
                     **({"inquiry_source": reading.inquiry_source} if reading.inquiry_source else {}),
                     **({"prerequisites": [index + 1 for index in reading.prerequisites]} if reading.prerequisites else {}),
                     **({"computation": operation.computation_name,
                         "source_clause_digest": sha256(operation.source_clause.encode()).hexdigest()}
                        if isinstance(operation, SourceComputationRequest) else {}),
                     "clause_digest": sha256(clause.encode()).hexdigest()}
                    for (clause, operation), reading in zip(members, readings, strict=True)],
    }, once=True)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + time_for_supporting_read(_MAX_GROUP_SECONDS)
    outputs: list[OperationOutput] = []
    body_limit = 12_000 // len(members)
    ancestors: list[set[int]] = []
    for reading in readings:
        ancestors.append(set().union(reading.prerequisites, *(ancestors[i] for i in reading.prerequisites)))
    for ordinal, ((clause, operation), reading) in enumerate(zip(members, readings, strict=True)):
        if loop.time() >= deadline:
            break
        if any(not outputs[index].prerequisite_complete for index in reading.prerequisites):
            output = OperationOutput("A required earlier operation did not finish, so this operation was held.",
                                     status="operation_prerequisite_unmet")
        elif discoverable_skills().get(reading.name) is not reading.registration:
            output = OperationOutput("The registration changed before this operation could run.",
                                     status="operation_registration_changed")
        else:
            # Reserve time for work that could still proceed if this read times out.
            unavailable = {ordinal, *(index for index, result in enumerate(outputs) if not result.prerequisite_complete)}
            independent = sum(not parents & unavailable for parents in ancestors[ordinal + 1:])
            now = loop.time()
            step_deadline = now + (deadline - now) / (1 + independent)
            try:
                async with asyncio.timeout_at(step_deadline):
                    if isinstance(operation, SourceComputationRequest):
                        output = await execute_source_computation(
                            operation, budget_s=max(0.0, step_deadline - loop.time()), show_receipt=False,
                        )
                    else:
                        output = await execute_bound_operation(clause, reading, body_limit=body_limit)
            except TimeoutError:
                output = OperationOutput("This operation did not return within its allotted time.", status="timeout")
            except _CHAT_RECOVERABLE_ERRORS as exc:
                record_degradation("chat.bound_operation_group", exc, enforce_failure_policy=False,
                                   action="retained observations from completed group members")
                output = OperationOutput("The capability could not return an observation.", status="operation_unverified")
        if output.terminal_view is not None:
            terminal = output.terminal_view
            content = terminal["text"][:body_limit]
            truncated = terminal["truncated"] or len(content) < len(terminal["text"])
            text = literal_tool_output(content)
            if truncated:
                text += "\n\nThe displayed preview is truncated."
            output = replace(output, text=text, complete=output.complete and not truncated, terminal_view=None,
                             execution_complete=output.prerequisite_complete)
        outputs.append(output)
        turn.record_receipt("operation_group_member", {
            "ordinal": len(outputs), "capability": reading.name, "operation": reading.operation,
            "status": output.status, "complete": output.complete,
            "prerequisite_complete": output.prerequisite_complete,
            **({"computation_evidence": output.computation_evidence} if output.computation_evidence else {}),
        }, once=True)
        if output.status in {"approval_required", "delivery_ambiguous"}:
            break

    if question_at is not None:
        for index, (consumer, member) in enumerate(members):
            output = outputs[index] if index < len(outputs) else OperationOutput(
                "This operation was not reached before the group stopped.", status="operation_not_reached",
            )
            if isinstance(member, SourceComputationRequest):
                medium = "http" if member.source.name == HttpRequestSkill.name else "file"
                record_source_computation_for_question(said, f"{member.source_clause} {consumer}", medium,
                                                       question_at, output, ordinal=index + 1)
            else:
                from core.conversation.supporting_evidence import record_source_reading_for_question

                record_source_reading_for_question(said, consumer, question_at, ordinal=index + 1,
                                                   status=output.status, complete=output.complete, text=output.text)
        return None

    labels = (member.computation_name if isinstance(member, SourceComputationRequest) else member.operation
              for _, member in members)
    lines = [f"**{index}. {label.replace('_', ' ').capitalize()}**\n\n{output.text}"
             for index, (label, output) in enumerate(zip(labels, outputs, strict=False), start=1)]
    if len(outputs) < len(members):
        lines.append(f"{len(members) - len(outputs)} remaining operations did not run.")
    complete = len(outputs) == len(members) and all(output.complete for output in outputs)
    text = "\n\n".join(lines)
    status = "bound_operation_group_observed"
    record_response_path(status, model_generation=False)
    await chat_preflight._log_exchange(said, text, session_id=scope.session_id, record_experience=False)
    approval = outputs[-1].approval if outputs else None
    return observed_capability_response(said, text, status=status, complete=complete, approval=approval)


def _read_unresolved_transport(said: str) -> PendingArguments | None:
    from core.cognition.invoking_herself import discoverable_skills, form_of, registered_argument_schema
    from core.cognition.what_each_input_is import unresolved_transport_request
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.argument_types import UnresolvedEndpoint
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN

    if len(said) > 4096 or markdown_fences(said) or extract_supplied_material(said).has_material:
        return None
    predicates = set()
    for name, registration in discoverable_skills().items():
        if name in NOT_OFFERED_TO_A_TURN or not getattr(registration, "enabled", True):
            continue
        schema = registered_argument_schema(registration)
        if not schema or schema.get("auraForegroundOperationBinding") is not True:
            continue
        form = form_of(registration)
        if not getattr(form, "foreground_operation_binding", False):
            continue
        predicates.update(
            entry.predicate for info in form.model_fields.values()
            for entry in info.metadata if isinstance(entry, UnresolvedEndpoint)
        )
    return unresolved_transport_request(said, predicates)


async def run_registered_binding(said: str) -> JSONResponse | None:
    if not _active_owner(said):
        return None
    began = time.monotonic()
    try:
        with share_registered_argument_schemas(), share_inquiry_sources():
            operations, file, inquiries, clarifications = await asyncio.to_thread(_read, said)
    finally:
        record_latency("binding", time.monotonic() - began)
    clarified_capabilities = {choice.capability for choice in clarifications}
    # A proved restatement can explain an open reading of the same capability.
    # Keep every complete reading and every other capability's typed gap.
    operations = [item for item in operations if item.arguments is not None or item.name not in clarified_capabilities]
    if file is not None and file.arguments is None and FileOperationSkill.name in clarified_capabilities:
        file = None
    inquiries = [item for item in inquiries if item[3] is not None or item[0] not in clarified_capabilities]
    # A complete binding and a typed missing input both identify an effect.
    # A reader's diagnostic about a rejected interpretation does not.
    identified_operations = [
        item for item in operations if (item.arguments is not None and item.effect_scope) or item.pending is not None
    ]
    identified_file = file is not None and (file.arguments is not None or file.pending is not None)
    identified_inquiries = [
        item for item in inquiries if item[3] is not None or isinstance(item[4], (PendingArguments, InquiryScopeGap))
    ]
    identified_count = len(identified_operations) + int(identified_file) + len(identified_inquiries) + len(clarifications)
    from core.cognition.operation_requests import has_operation_prerequisite

    requires_prior = await asyncio.to_thread(has_operation_prerequisite, said)
    if not requires_prior and not (identified_operations or identified_file or clarifications) and not any(
        item[3] is not None for item in identified_inquiries
    ):
        with share_registered_argument_schemas(), share_inquiry_sources():
            retention = await asyncio.to_thread(_read_inquiry_with_retention, said)
        if retention:
            prior = _single_argument_reading(([], None, identified_inquiries, []))
            recovered = _single_argument_reading(([], None, retention, []))
            if not identified_inquiries or (prior is not None and _completes_arguments(prior, recovered)):
                return await run_bound_inquiry(said, bound=retention, remember=True)
    if (identified_count != 1 or requires_prior) and (group := await _serve_operation_group(said)) is not None:
        return group
    if identified_count == 0:
        if (contextual := await _gather_contextual_source_computation(said)) is not None:
            return contextual
    # "Find k if the line passes through (1, 2)" asks no tool for anything, so there is nothing here to hold.
    if requires_prior and (identified_count or operations or file is not None):
        return await _open_operation_group(said, "What should I verify before taking the requested action?")
    if identified_count == 0:
        if question_after_bound_sources(said):
            return None
        with share_registered_argument_schemas():
            pending_transport = await asyncio.to_thread(_read_unresolved_transport, said)
        if pending_transport is not None:
            from interface.routes.chat_pending_arguments import serve_pending_arguments

            return await serve_pending_arguments("resource_transport", pending_transport, said=said)
    if identified_operations or identified_file or identified_inquiries or clarifications:
        operations = identified_operations
        file = file if identified_file else None
        inquiries = identified_inquiries
    if len(operations) + int(file is not None) + len(inquiries) + len(clarifications) > 1:
        from core.conversation.runtime_notice import the_runtimes_notice
        from interface.routes.chat_no_reply import no_reply_response

        return await no_reply_response(
            why=the_runtimes_notice(why="More than one capability matches. Which action should Aura take?"),
            status="operation_arguments_open", user_message=said, awaiting_input=True,
        )
    if clarifications:
        return await serve_binding_clarification(clarifications[0], said=said)
    if operations:
        return await run_bound_operation(said, readings=operations)
    if file is not None:
        return await run_bound_file_operation(said, reading=file)
    return await run_bound_inquiry(said, bound=inquiries)
