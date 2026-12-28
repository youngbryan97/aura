"""Compare the registered capability readings before granting a dispatch."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.documented_composition import LinkedReading, linked_computation_plan, references_result, resolve_computation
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
    RETURNED,
    _OperationReading,
    _read_operations,
    execute_bound_operation,
    run_bound_operation,
)
from interface.routes.chat_file_binding import (
    read_file_operation,
    run_bound_file_operation,
)
from interface.routes.chat_floor_analysis import (
    SourceComputationRequest,
    execute_source_computation,
    record_source_computation_for_question,
    run_bound_source_computation,
)
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_inquiry_clarification import (
    InquiryReading,
    _active_owner,
    _bound_inquiries,
    binding_clarifications,
    run_bound_inquiry,
    serve_binding_clarification,
)
from interface.routes.chat_readings_compared import (
    NOTHING_NAMED,
    Group,
    GroupMember,
    Readings,
    ResultComputation,
    acts_in_turn,
    changes_nothing,
    completes_arguments,
    computation_from_prior_results,
    each_by_itself,
    group_source,
    in_any_words,
    is_fuller,
    read_part_by_part,
    single_argument_reading,
    source_computation,
)
from interface.routes.chat_request_reading import Asked, all_in_any_words

_WRITTEN_LOCATORS = frozenset({ArgumentType.FILESYSTEM_PATH, ArgumentType.WEB_ADDRESS})


def _read(said: str) -> Readings:
    from core.cognition.invoking_herself import discoverable_skills, form_of

    catalog = dict(discoverable_skills())
    with share_held_observations():
        readings = _read_once(said, catalog)
    prior = single_argument_reading(readings)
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
        if prior is not None and completes_arguments(prior, single_argument_reading(recovered)):
            return recovered
    return readings


def _read_once(said: str, catalog: Mapping[str, Any], *, allow_excerpt: bool = True,
               include_default_source: bool = True) -> Readings:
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
) -> tuple[bool, tuple[GroupMember, ...]] | SourceComputationRequest | str | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.operation_requests import operation_clauses, result_consumer

    clauses = operation_clauses(said, allow_single=allow_single)
    if clauses is None:
        return None
    catalog = dict(discoverable_skills())
    file_registration = catalog.get(FileOperationSkill.name)
    readings: list[GroupMember] = []
    member_indices: list[int] = []
    if not clauses.denied and references_result(said):
        if len(clauses.parts) <= _MAX_GROUP_MEMBERS and (steps := linked_computation_plan(clauses, catalog)):
            return False, steps
        if any(item.effect_scope == "pure_compute" for item in _read_operations(clauses.parts[0], catalog)):
            return "Which earlier numeric or Boolean result supplies each input? I couldn't match the complete request."
    for index, part in enumerate(clauses.parts[:_MAX_GROUP_MEMBERS + 1]):
        prerequisites = tuple(sorted({member_indices[prior] for prior in clauses.dependencies(index)}))
        identified = [item for item in _read_operations(part, catalog)
                      if (item.arguments is not None and item.effect_scope) or item.pending is not None]
        file = read_file_operation(part, file_registration) if file_registration is not None else None
        if file is not None and (file.arguments is not None or file.pending is not None):
            identified.append(single_argument_reading(([], file, [], [])))
        inquiries = _bound_inquiries(part, catalog=catalog, include_default_source=False)
        for name, registration, source, arguments, gap in inquiries:
            if arguments is not None or isinstance(gap, PendingArguments):
                identified.append(_OperationReading(
                    name, registration, "search", "read_only", arguments, "",
                    gap if arguments is None else None, inquiry_source=source,
                ))
            elif isinstance(gap, InquiryScopeGap):
                return None
        consumer = None if identified or clauses.denied else result_consumer(
            part, allow_numbered_results=True, allow_result_pair=True,
        )
        if consumer is not None and consumer.result_number is not None:
            computation = computation_from_prior_results(
                consumer, member_indices, readings, prerequisites, max_steps=_MAX_GROUP_MEMBERS - len(readings),
            )
            if isinstance(computation, str):
                return computation
            if computation is not None:
                readings.extend((part, step) for step in computation)
                member_indices.append(len(readings) - 1)
                continue
        if consumer is not None and consumer.result_number is None:
            candidates = [(ordinal, candidate) for ordinal, (clause, earlier) in enumerate(readings)
                          if isinstance(earlier, _OperationReading)
                          and (candidate := source_computation(clause, earlier, consumer.predicate)) is not None]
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
    if len(clauses.parts) > _MAX_GROUP_MEMBERS or len(readings) > _MAX_GROUP_MEMBERS:
        return f"This request has more than {_MAX_GROUP_MEMBERS} operations. Split it into smaller requests."
    if clauses.denied and group_source(readings[0]).arguments is None:
        return None
    if len(readings) == 1 and isinstance(computation := readings[0][1], SourceComputationRequest):
        return computation
    return clauses.denied, tuple(readings)


def _plan_text_source_comparison(said: str) -> tuple[bool, tuple[GroupMember, ...]] | str | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.operation_requests import ResultConsumer, read_text_source_comparison

    if (locators := read_text_source_comparison(said)) is None:
        return None
    catalog = dict(discoverable_skills())
    members: list[GroupMember] = []
    for medium, value in locators:
        if medium == "file":
            registration = catalog.get(FileOperationSkill.name)
            clause = f"Read `{value}`."
            read = read_file_operation(clause, registration) if registration is not None else None
            options = [single_argument_reading(([], read, [], []))] if read is not None else []
            name, predicate, field = FileOperationSkill.name, "read", "path"
        else:
            clause = f"Fetch `{value}`."
            options = _read_operations(clause, catalog)
            name, predicate, field = HttpRequestSkill.name, "get", "url"
        complete = [
            item for item in options if item is not None and item.arguments is not None and item.pending is None
            and (item.name, item.operation, item.effect_scope) == (name, predicate, "read_only")
            and item.observation is None and not item.inquiry_source and item.arguments.get(field) == value
        ]
        if len(complete) != 1:
            return "One source could not be bound to a complete read. Check the file path or web address."
        members.append((clause, complete[0]))
    request = ResultConsumer(None, "compare", 1, 2, "text", "text")
    planned = computation_from_prior_results(request, [0, 1], members, (), max_steps=_MAX_GROUP_MEMBERS - 2)
    if not planned or isinstance(planned, str):
        return planned or "I could not plan a checked comparison of these two sources."
    return False, (*members, *((said, step) for step in planned))


async def _gather_contextual_source_computation(said: str) -> JSONResponse | None:
    """Supply checked computations to a trailing question without answering it here."""
    from core.cognition.operation_requests import question_boundary_after_operation

    def read() -> tuple[int, SourceComputationRequest | tuple[GroupMember, ...] | str] | None:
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
        sources = tuple(map(group_source, members))
        if denied or any(not changes_nothing(source) for source in sources):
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


async def _group_in(said: str) -> Group | None:
    began = time.monotonic()
    try:
        with share_registered_argument_schemas(), share_inquiry_sources():
            return await asyncio.to_thread(_read_operation_group, said)
    finally:
        record_latency("binding", time.monotonic() - began)


async def _serve_operation_group(said: str, group: Group) -> JSONResponse | None:
    if isinstance(group, SourceComputationRequest):
        return await run_bound_source_computation(said, group, budget_s=_MAX_GROUP_SECONDS)
    if isinstance(group, str):
        return await _open_operation_group(said, group)
    return await _serve_members(said, *group)


async def _serve_members(said: str, denied: bool, members: tuple[GroupMember, ...]) -> JSONResponse | None:
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_no_reply import no_reply_response

    readings = tuple(map(group_source, members))
    waiting = any(reading.pending for reading in readings)
    if not denied and not waiting and all(reading.effect_scope for reading in readings) and len(members) <= _MAX_GROUP_MEMBERS:
        return await _execute_operation_group(said, acts_in_turn(members))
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
        reason = "Aura could not establish how far one of these operations reaches. Send it separately."
    return await no_reply_response(
        why=the_runtimes_notice(why=reason), status="operation_group_open",
        user_message=said, awaiting_input=True,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayedCalculation(_OperationReading):
    """One independently checked calculation already performed in this owner turn."""

    result: OperationOutput
    replay_digest: str

    @staticmethod
    def digest(owner: str, turn_id: str, result: OperationOutput, source: str, tail: tuple[GroupMember, ...]) -> str:
        from core.runtime.chat_delivery_journal import canonical_request_hash

        if not tail or not all(isinstance(step, LinkedReading) for _, step in tail):
            raise ValueError("A procedure can supply only a checked calculation plan.")
        return canonical_request_hash({
            "owner": owner, "turn": turn_id, "proof": result.computation_evidence,
            "outputs": result.calculation_outputs, "answer": result.text, "status": result.status,
            "source": source, "consumers": [(text, step.identity) for text, step in tail],
        })


async def _execute_operation_group(
    said: str, members: tuple[GroupMember, ...], *, original_turn_id: str = "", question_at: int | None = None,
    question_end: int | None = None, display_source_text: bool = True,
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
    for index, (_, member) in enumerate(members):
        if isinstance(member, ReplayedCalculation):
            from core.runtime.chat_delivery_journal import canonical_request_hash

            owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
            try:
                digest = member.digest(owner, turn.turn_id, member.result, members[0][0], members[1:])
            except (TypeError, ValueError):
                return None
            if (index != 0 or member.result.computation_evidence[:1] != (sha256(said.encode()).hexdigest(),)
                    or member.replay_digest != digest):
                return None
    readings = tuple(map(group_source, members))
    names = frozenset(reading.name for reading in readings if not isinstance(reading, ReplayedCalculation)) | frozenset(
        operation.computation_name for _, operation in members if isinstance(operation, SourceComputationRequest)
    )
    if not custody.claim_capability_dispatches(names, f"{turn.turn_id}:bound-operation-group"):
        return await no_reply_response(
            why="This turn already attempted a capability in the group.", status="operation_attempt_exists", user_message=said,
        )
    turn.record_receipt("operation_group_bound", {
        "utterance_digest": sha256(said.encode()).hexdigest(),
        "execution_policy": ("independently_bound_reads_and_computations" if all(map(changes_nothing, readings))
                             else "acts_in_the_order_asked_each_after_what_came_before_it"),
        **({"original_turn_id": original_turn_id} if original_turn_id else {}),
        "members": [{"capability": reading.name, "operation": reading.operation, "effect_scope": reading.effect_scope,
                     **({"inquiry_source": reading.inquiry_source} if reading.inquiry_source else {}),
                     **({"replay_digest": operation.replay_digest} if isinstance(operation, ReplayedCalculation) else {}),
                     **({"contract_digest": reading.identity, "requested_ordinal": reading.requested_ordinal, "linked_inputs": [
                         {"input": key, "source": source + 1, "output": port} for key, source, port in reading.inputs
                     ]} if isinstance(reading, LinkedReading) else {}),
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
    requested_ports: dict[int, set[str]] = {}
    for _, member in members:
        if isinstance(member, ResultComputation):
            for _, index, port in member.inputs:
                requested_ports.setdefault(index, set()).add(port)
    ancestors: list[set[int]] = []
    for reading in readings:
        ancestors.append(set().union(reading.prerequisites, *(ancestors[i] for i in reading.prerequisites)))
    for ordinal, ((clause, operation), reading) in enumerate(zip(members, readings, strict=True)):
        if loop.time() >= deadline:
            break
        if any(not outputs[index].prerequisite_complete for index in reading.prerequisites):
            output = OperationOutput("A required earlier operation did not finish, so this operation was held.",
                                     status="operation_prerequisite_unmet")
        elif isinstance(operation, ReplayedCalculation):
            output = operation.result
        elif not isinstance(operation, ResultComputation) and discoverable_skills().get(reading.name) is not reading.registration:
            output = OperationOutput("The registration changed before this operation could run.",
                                     status="operation_registration_changed")
        else:
            # Reserve time for work that could still proceed if this read times out.
            unavailable = {ordinal, *(index for index, result in enumerate(outputs) if not result.prerequisite_complete)}
            independent = sum(not parents & unavailable for parents in ancestors[ordinal + 1:])
            now = loop.time()
            step_deadline = now + (deadline - now) / (1 + independent)
            acts = not changes_nothing(reading)
            try:
                # An act that is cut off part way may or may not have happened. It keeps to its own capability's limit, as it does alone.
                async with asyncio.timeout_at(None if acts else step_deadline):
                    if isinstance(operation, SourceComputationRequest):
                        output = await execute_source_computation(
                            operation, budget_s=max(0.0, step_deadline - loop.time()), show_receipt=False,
                        )
                    elif isinstance(operation, ResultComputation):
                        output = await _compute_from_results(operation, outputs, requested_ports.get(ordinal, ()))
                    elif isinstance(operation, LinkedReading):
                        try:
                            resolved = await asyncio.to_thread(
                                resolve_computation, operation, clause, [item.calculation_outputs for item in outputs],
                            )
                        except (TypeError, ValueError):
                            output = OperationOutput("The available values don't meet this calculation's input requirements.",
                                                     status="operation_input_unavailable")
                        else:
                            output = await execute_bound_operation(clause, resolved, body_limit=body_limit)
                    elif "file_text" in requested_ports.get(ordinal, ()):
                        output = await execute_bound_operation(clause, reading, body_limit=body_limit, observe_file_text=True)
                        if not display_source_text and output.status == "bound_file_observed":
                            if output.file_text is None:
                                output = OperationOutput("The file read did not return complete text for the comparison.",
                                                         status="file_procedure_source_open")
                            else:
                                output = replace(output, text="The complete file text is available for comparison.", complete=True)
                    elif "http_text" in requested_ports.get(ordinal, ()):
                        output = await execute_bound_operation(clause, reading, body_limit=body_limit, observe_http_text=True)
                        if output.http_text is not None:
                            output = replace(output, text="The server returned a complete text body.")
                    else:
                        output = await execute_bound_operation(clause, reading, body_limit=body_limit)
            except TimeoutError:
                output = OperationOutput("This operation did not return within its allotted time.", status="timeout")
            except _CHAT_RECOVERABLE_ERRORS as exc:
                record_degradation("chat.bound_operation_group", exc, enforce_failure_policy=False,
                                   action="retained observations from completed group members")
                output = OperationOutput(
                    "The capability could not confirm the effect. Check its current state before retrying.", status="delivery_ambiguous",
                ) if acts else OperationOutput("The capability could not return an observation.", status="operation_unverified")
        if output.terminal_view is not None:
            terminal = output.terminal_view
            content = terminal["text"][:body_limit]
            truncated = terminal["truncated"] or len(content) < len(terminal["text"])
            text = literal_tool_output(content)
            if truncated:
                text += "\n\nThe displayed preview is truncated."
            output = replace(output, text=text, complete=output.complete and not truncated, terminal_view=None,
                             execution_complete=output.prerequisite_complete)
            if acts:
                deadline += loop.time() - now
        outputs.append(output)
        turn.record_receipt("operation_group_member", {
            "ordinal": len(outputs), "capability": reading.name, "operation": reading.operation,
            "status": output.status, "complete": output.complete,
            "prerequisite_complete": output.prerequisite_complete,
            **({"computation_evidence": output.computation_evidence} if output.computation_evidence else {}),
        }, once=True)
        if output.status in {"approval_required", "delivery_ambiguous"}:
            break

    done = len(outputs) == len(members) and all(output.status in RETURNED and output.approval is None for output, reading
                                                in zip(outputs, readings, strict=True) if not changes_nothing(reading))
    # An act that did not come off, or waits for a yes, is told now. Nothing is answered as if it had been done.
    pure_inquiry = bool(readings and all(
        isinstance(item, _OperationReading) and item.inquiry_source and changes_nothing(item)
        for _, item in members
    ) and all(output.approval is None for output in outputs))
    if question_at is not None and done:
        for index, (consumer, member) in enumerate(members):
            output = outputs[index] if index < len(outputs) else OperationOutput(
                "This operation was not reached before the group stopped.", status="operation_not_reached",
            )
            if isinstance(member, SourceComputationRequest):
                medium = "http" if member.source.name == HttpRequestSkill.name else "file"
                record_source_computation_for_question(said, f"{member.source_clause} {consumer}", medium,
                                                       question_at, output, ordinal=index + 1)
            elif isinstance(member, ResultComputation):
                if member.intermediate:
                    # Only the terminal computation answers the owner's clause.
                    continue
                from core.agency.task_procedure_transforms import compare_projected_text

                medium = "result" if member.adapter is compare_projected_text else "file"
                record_source_computation_for_question(said, consumer, medium, question_at, output, ordinal=index + 1)
            else:
                from core.conversation.supporting_evidence import (
                    record_source_reading_for_question,
                    record_supporting_reply_evidence,
                )

                record_source_reading_for_question(said, consumer, question_at, question_end=question_end, ordinal=index + 1,
                                                   status=output.status, complete=output.complete, text=output.text,
                                                   inquiry_count=len(members) if pure_inquiry else 0)
                if not changes_nothing(member) and (at := said.find(consumer)) >= 0:
                    # What was done is told in the words it came back with, whatever her reply goes on to say.
                    record_supporting_reply_evidence(
                        said, producer=member.name, source=consumer, observed=output.text, completes_clause=True,
                        scope="This was carried out during this turn.", source_span=(at, at + len(consumer)),
                        evidence_roots=(sha256(f"{member.name}\n{member.operation}\n{output.text}".encode()).hexdigest(),),
                    )
        return None

    visible = [
        (member.computation_name if isinstance(member, SourceComputationRequest) else reading.operation, output)
        for (_, member), reading, output in zip(members, readings, outputs, strict=False)
        if not (isinstance(member, ResultComputation) and reading.operation == "project" and output.complete)
    ]
    lines = [output.text for output in outputs] if len(members) == 1 else [
             f"**{index}. {label.replace('_', ' ').capitalize()}**\n\n{output.text}"
             for index, (label, output) in enumerate(visible, start=1)]
    if len(outputs) < len(members):
        lines.append(f"{len(members) - len(outputs)} remaining operations did not run.")
    complete = len(outputs) == len(members) and all(output.complete for output in outputs)
    text = "\n\n".join(lines)
    status = "bound_operation_group_observed"
    record_response_path(status, model_generation=False)
    # Replay a delivered group as one observation, including a timeout or
    # shortfall alongside the surviving results. No member's arguments are
    # retained as a binding for a future dispatch.
    from core.conversation.generated_images import image_metadata

    images = image_metadata([result.generated_image for _, result in visible if result.complete])
    metadata: dict[str, Any] = dict(images)
    if pure_inquiry:
        from core.conversation.inquiry_delivery import group_binding

        statuses = tuple(output.status for output in outputs) + ("operation_not_reached",) * (len(members) - len(outputs))
        if binding := group_binding(text, statuses):
            metadata["inquiry_binding"] = binding
    await chat_preflight._log_exchange(
        said, text, session_id=scope.session_id, record_experience=False,
        **({"exchange_metadata": metadata} if metadata else {}),
    )
    approval = outputs[-1].approval if outputs else None
    return observed_capability_response(said, text, status=status, complete=complete, approval=approval, data=images or None)


async def _compute_from_results(
    operation: ResultComputation, sources: list[OperationOutput], requested_ports: Iterable[str],
) -> OperationOutput:
    from core.agency.task_procedure_transforms import (
        observed_procedure_result_ports,
        observed_text_result_matches,
        procedure_input_digest,
    )
    from core.learning.observed_procedure import MAX_SOURCE_BYTES
    from core.runtime.chat_delivery_journal import canonical_request_hash

    values = {}
    for field, index, port in operation.inputs:
        source = sources[index]
        if port == "file_text":
            observation = source.file_text
        elif port == "http_text":
            observation = source.http_text
        else:
            observation = (source.calculation_outputs or {}).get(port)
        if observation is None:
            return OperationOutput("A required observation is missing.",
                                   status="http_proof_source_open" if port == "http_text" else "file_procedure_source_open")
        values[field] = observation
    input_digests = {field: procedure_input_digest(value) for field, value in values.items()}
    result = await operation.adapter(**values)
    evidence = result.get("procedure_evidence")
    if (result.get("ok") is not True or result.get("verified") is not True
            or not isinstance(evidence, dict) or result.get("input_digests") != input_digests):
        reason = result.get("reason") or result.get("error") or "The calculation returned no evidence for the selected inputs."
        return OperationOutput(reason, status="procedure_open")
    if not observed_text_result_matches(operation.adapter, values, result, input_digests):
        return OperationOutput("The calculation did not match the observed text.", status="procedure_open")
    available = observed_procedure_result_ports(operation.adapter)
    retained = {name: available[name].restore(available[name].capture(result, max_bytes=MAX_SOURCE_BYTES))
                for name in requested_ports}
    return OperationOutput(
        result["summary"], True, status="procedure_checked",
        computation_evidence=(*input_digests.values(), canonical_request_hash(evidence)), calculation_outputs=retained,
    )


def _read_unresolved_transport(said: str) -> PendingArguments | None:
    from core.cognition.invoking_herself import (
        discoverable_skills,
        form_of,
        registered_argument_schema,
    )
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


async def _asked_in_any_words(said: str, named: Readings) -> tuple[Asked, ...]:
    """What the reader of ordinary requests makes of ``said``. One that an exact reading has settled is put to it only where it
    has more than one clause, since the exact reader does not notice what else was said."""
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.values_in_words import says_more_than_one_thing

    settled = any(one.arguments is not None for one in each_by_itself(named))
    with share_registered_argument_schemas(), share_inquiry_sources(), share_held_observations():
        if settled and not await asyncio.to_thread(says_more_than_one_thing, said):
            return ()
        return await asyncio.to_thread(all_in_any_words, said, dict(discoverable_skills()))


def _asked_beside_her_answer(said: str, place: tuple[int, int], reading: _OperationReading, question: tuple[int, int], ordinal: int) -> bool:
    """Put what a tool still has to be told in her reply, beside her answer to the rest. False where it could not be put there.

    "How far is the moon? And delete the file." asks two things, and nobody has said which file. Until 23 December 2026 the missing
    file closed the turn, and the other question went unanswered. Nothing is carried out here, so nothing is left untold.
    """
    from core.conversation.supporting_evidence import record_source_reading_for_question, record_supporting_reply_evidence

    asked = said[slice(*place)]
    # Her answer is then to the question alone, as it is where the tool had all it needed.
    record_source_reading_for_question(said, asked, question[0], question_end=question[1], ordinal=ordinal, status="arguments_open",
                                       complete=True, text=f"Nothing was done. {reading.pending.question}")
    return record_supporting_reply_evidence(
        said, producer=reading.name, source=asked, observed=reading.pending.question, completes_clause=True, source_span=place,
        scope="Nothing was done. It waits for this to be told.",
        evidence_roots=(sha256(f"{reading.name}\n{reading.pending.operation}\n{reading.pending.question}".encode()).hexdigest(),),
    )


async def _serve_parts(said: str, asked: tuple[Asked, ...], named: Readings) -> tuple[bool, JSONResponse | None]:
    """Whether a request for several things was taken up, and the response where that closes the turn. What no tool is asked for is
    left to her reply, which is given what came of the rest."""
    if (read := read_part_by_part(said, asked, named)) is None:
        return False, None
    members, places, left = read
    readings = [group_source(member) for member in members]
    if not members:
        return False, None
    if not left:
        return True, await _serve_members(said, False, tuple(members))
    question = left[0][0], left[-1][1]
    if any(question[0] < start < question[1] for start, _ in places):
        return False, None
    if missing := tuple(dict.fromkeys(one.pending.question for one in readings if one.pending is not None)):
        if all(one.pending is not None for one in readings) and all(
                [_asked_beside_her_answer(said, places[at], one, question, at + 1) for at, one in enumerate(readings)]):
            return True, None
        return True, await _open_operation_group(said, " ".join(missing))
    if all(one.effect_scope for one in readings) and len(members) <= _MAX_GROUP_MEMBERS:
        return True, await _execute_operation_group(said, acts_in_turn(tuple(members)), question_at=question[0], question_end=question[1])
    return True, await _serve_members(said, False, tuple(members))


async def run_registered_binding(said: str, *, allow_conversation_arguments: bool = True) -> JSONResponse | None:
    from core.language.action_authority import action_source
    from interface.routes.chat_conversation_arguments import read_conversation_arguments

    if not _active_owner(said) or not action_source(said).allows(0, len(said)):
        return None
    began = time.monotonic()
    try:
        if allow_conversation_arguments and (referred := await read_conversation_arguments(said)) is not None:
            if referred.readings is None:
                return await _open_operation_group(said, "Which operation and value do you want me to use?")
            referred_operations, _, _ = referred.readings
            return await run_bound_operation(said, readings=referred_operations)
        with share_registered_argument_schemas(), share_inquiry_sources():
            direct = await asyncio.to_thread(_plan_text_source_comparison, said)
            if direct is None:
                operations, file, inquiries, clarifications = await asyncio.to_thread(_read, said)
    finally:
        record_latency("binding", time.monotonic() - began)
    if isinstance(direct, str):
        return await _open_operation_group(said, direct)
    if direct is not None:
        _, members = direct
        return await _execute_operation_group(said, acts_in_turn(members), display_source_text=False)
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
    from core.cognition.reading_a_request import waits_for_nothing

    requires_prior = await asyncio.to_thread(has_operation_prerequisite, said) and not await asyncio.to_thread(waits_for_nothing, said)
    if not requires_prior and not (identified_operations or identified_file or clarifications) and not any(
        item[3] is not None for item in identified_inquiries
    ):
        with share_registered_argument_schemas(), share_inquiry_sources():
            retention = await asyncio.to_thread(_read_inquiry_with_retention, said)
        if retention:
            prior = single_argument_reading(([], None, identified_inquiries, []))
            recovered = single_argument_reading(([], None, retention, []))
            if not identified_inquiries or (prior is not None and completes_arguments(prior, recovered)):
                return await run_bound_inquiry(said, bound=retention, remember=True)
    asked: tuple[Asked, ...] | None = None
    if (identified_count != 1 or requires_prior or references_result(said)) and (group := await _group_in(said)) is not None:
        if isinstance(group, tuple) and isinstance(group[1][0][1], LinkedReading):
            return await _serve_operation_group(said, group)
        asked = () if requires_prior else await _asked_in_any_words(said, NOTHING_NAMED)
        if not is_fuller(said, asked, group):
            if (response := await _serve_operation_group(said, group)) is not None:
                return response
            asked = None
        else:
            identified_operations, identified_file, identified_inquiries, clarifications = [], False, [], []
            identified_count = 0
    if identified_count == 0 and asked is None:
        if (contextual := await _gather_contextual_source_computation(said)) is not None:
            return contextual
    # "Find k if the line passes through (1, 2)" asks no tool for anything, so there is nothing here to hold.
    if requires_prior and (identified_count or operations or file is not None):
        return await _open_operation_group(said, "What should I verify before taking the requested action?")
    if identified_count == 0 and asked is None and question_after_bound_sources(said):
        return None
    named = (identified_operations, file if identified_file else None, identified_inquiries, clarifications)
    if asked is None:
        asked = await _asked_in_any_words(said, named)
    if requires_prior and any(part.readings is not None for part in asked):
        return await _open_operation_group(said, "What should I verify before taking the requested action?")
    if identified_count == 0 and not asked:
        with share_registered_argument_schemas():
            pending_transport = await asyncio.to_thread(_read_unresolved_transport, said)
        if pending_transport is not None:
            from interface.routes.chat_pending_arguments import serve_pending_arguments

            return await serve_pending_arguments("resource_transport", pending_transport, said=said)
    if len(asked) > 1:
        taken_up, response = await _serve_parts(said, asked, named)
        if taken_up:
            return response
    if (fuller := in_any_words(asked, named)) is not None:
        operations, file, inquiries = fuller
        clarifications = []
    elif identified_count:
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
