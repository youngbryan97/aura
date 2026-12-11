"""Deliver an input clarification while preserving the scoped binding evidence."""
from __future__ import annotations

from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.runtime.pending_arguments import PendingArguments


async def serve_pending_arguments(
    skill: str, request: PendingArguments, *, said: str, status: str = "operation_arguments_open",
    continuation: dict[str, Any] | None = None,
) -> JSONResponse:
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes import chat_no_reply

    if (turn := current_turn()) is not None:
        turn.record_receipt("arguments_pending", {
            "utterance_digest": sha256(said.encode()).hexdigest(),
            "capability": skill,
            "operation": request.operation,
            "observed": sorted(request.observed),
            "missing": sorted(request.missing),
        }, once=True)
    return await chat_no_reply.no_reply_response(
        why=the_runtimes_notice(why=request.question),
        status=status, user_message=said, awaiting_input=True, binding_capability=skill,
        binding_operation=request.operation, binding_missing=sorted(request.missing),
        **({"binding_operation_options": sorted(request.operation_options)} if request.operation_options else {}),
        **({"binding_continuation": continuation} if continuation is not None else {}),
    )
