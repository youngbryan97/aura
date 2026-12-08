"""Compare the registered capability readings before granting a dispatch."""
from __future__ import annotations

import asyncio

from fastapi.responses import JSONResponse

from core.runtime.pending_arguments import PendingArguments
from interface.routes.chat_bound_operation import _OperationReading, _read_operations, run_bound_operation
from interface.routes.chat_file_binding import FileReading, read_file_operation, run_bound_file_operation
from interface.routes.chat_inquiry_clarification import InquiryReading, _active_owner, _bound_inquiries, run_bound_inquiry


def _read(said: str) -> tuple[list[_OperationReading], FileReading | None, list[InquiryReading]]:
    from core.cognition.invoking_herself import discoverable_skills
    from core.skills.file_operation import FileOperationSkill

    catalog = discoverable_skills()
    file_registration = catalog.get(FileOperationSkill.name)
    return (
        _read_operations(said, catalog),
        read_file_operation(said, file_registration) if file_registration is not None else None,
        _bound_inquiries(said, catalog=catalog),
    )


async def run_registered_binding(said: str) -> JSONResponse | None:
    if not _active_owner(said):
        return None
    operations, file, inquiries = await asyncio.to_thread(_read, said)
    # A complete binding and a typed missing input both identify an effect.
    # A reader's diagnostic about a rejected interpretation does not.
    identified_operations = [
        item for item in operations if (item.arguments is not None and item.effect_scope) or item.pending is not None
    ]
    identified_file = file is not None and (file.arguments is not None or file.pending is not None)
    identified_inquiries = [
        item for item in inquiries if item[3] is not None or isinstance(item[4], PendingArguments)
    ]
    if identified_operations or identified_file or identified_inquiries:
        operations = identified_operations
        file = file if identified_file else None
        inquiries = identified_inquiries
    if len(operations) + int(file is not None) + len(inquiries) > 1:
        from core.conversation.runtime_notice import the_runtimes_notice
        from interface.routes.chat_no_reply import no_reply_response

        return await no_reply_response(
            why=the_runtimes_notice(why="More than one capability matches. Which action should Aura take?"),
            status="operation_arguments_open", user_message=said,
        )
    if operations:
        return await run_bound_operation(said, readings=operations)
    if file is not None:
        return await run_bound_file_operation(said, reading=file)
    return await run_bound_inquiry(said, bound=inquiries)
