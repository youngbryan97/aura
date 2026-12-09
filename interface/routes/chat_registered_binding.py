"""Compare the registered capability readings before granting a dispatch."""
from __future__ import annotations

import asyncio
import time

from fastapi.responses import JSONResponse

from core.cognition.inquiry_sources import share_inquiry_sources
from core.cognition.invoking_herself import share_registered_argument_schemas
from core.cognition.what_each_input_is import InquiryScopeGap, pending_argument_clause
from core.runtime.pending_arguments import PendingArguments
from core.skills.file_operation import FileOperationSkill
from core.verify.turn_receipt import record_latency
from interface.routes.chat_bound_operation import (
    _OperationReading,
    _read_operations,
    run_bound_operation,
)
from interface.routes.chat_file_binding import (
    FileReading,
    read_file_operation,
    run_bound_file_operation,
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


def _read(said: str) -> tuple[list[_OperationReading], FileReading | None, list[InquiryReading],
                              list[BindingClarification]]:
    from core.cognition.invoking_herself import discoverable_skills

    catalog = dict(discoverable_skills())
    file_registration = catalog.get(FileOperationSkill.name)
    operations = _read_operations(said, catalog)
    file = read_file_operation(said, file_registration) if file_registration is not None else None
    inquiries = _bound_inquiries(said, catalog=catalog)
    clarifications = binding_clarifications(said, catalog=catalog)
    if (clarifications or any(item.arguments is not None or item.pending is not None for item in operations)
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


def _open_operation_group(said: str) -> tuple[bool, tuple[_OperationReading, ...]] | None:
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.operation_requests import operation_clauses

    clauses = operation_clauses(said)
    if clauses is None:
        return None
    catalog = dict(discoverable_skills())
    readings = []
    for part in clauses.parts:
        identified = [item for item in _read_operations(part, catalog)
                      if (item.arguments is not None and item.effect_scope) or item.pending is not None]
        if len(identified) != 1:
            return None
        readings.append(identified[0])
    if clauses.denied and readings[0].arguments is not None:
        return True, tuple(readings)
    return (False, tuple(readings)) if not clauses.denied and any(item.pending for item in readings) else None


async def _serve_open_operation_group(said: str) -> JSONResponse | None:
    began = time.monotonic()
    try:
        with share_registered_argument_schemas():
            group = await asyncio.to_thread(_open_operation_group, said)
    finally:
        record_latency("binding", time.monotonic() - began)
    if group is None:
        return None
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_no_reply import no_reply_response

    denied, readings = group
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
    questions = tuple(dict.fromkeys(item.pending.question for item in readings if item.pending is not None))
    return await no_reply_response(
        why=the_runtimes_notice(why=" ".join(questions)), status="operation_group_open",
        user_message=said, awaiting_input=True,
    )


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
    if not (identified_operations or identified_file or identified_inquiries or clarifications):
        if (group := await _serve_open_operation_group(said)) is not None:
            return group
    if identified_operations or identified_file or identified_inquiries or clarifications:
        operations = identified_operations
        file = file if identified_file else None
        inquiries = identified_inquiries
    if len(operations) + int(file is not None) + len(inquiries) + len(clarifications) > 1:
        from core.conversation.runtime_notice import the_runtimes_notice
        from interface.routes.chat_no_reply import no_reply_response

        return await no_reply_response(
            why=the_runtimes_notice(why="More than one capability matches. Which action should Aura take?"),
            status="operation_arguments_open", user_message=said,
        )
    if clarifications:
        return await serve_binding_clarification(clarifications[0], said=said)
    if operations:
        return await run_bound_operation(said, readings=operations)
    if file is not None:
        return await run_bound_file_operation(said, reading=file)
    return await run_bound_inquiry(said, bound=inquiries)
