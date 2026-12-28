"""Bind historical values through the authenticated transcript."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from interface.routes.chat_request_reading import Asked


async def read_conversation_arguments(said: str) -> Asked | None:
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if (scope is None or custody is None or scope.principal_surface != "owner"
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    from core.cognition.references_in_requests import request_reference

    if (mention := await asyncio.to_thread(request_reference, said)) is None:
        return None
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.rolling_dialogue import MAX_PAIRS, admitted_dialogue, current_dialogue
    from interface.routes.chat_request_reading import _read_parts

    window = current_dialogue()
    if window is None:
        from interface.routes.chat_memory_state import _recent_completed_conversation_exchanges

        exchanges = await _recent_completed_conversation_exchanges(
            current_user_message=said, session_id=scope.session_id, limit=MAX_PAIRS, allow_cross_session=False,
        )
        window = admitted_dialogue(exchanges, scope.session_id, custody.turn_id)
    parts = await asyncio.to_thread(_read_parts, said, dict(discoverable_skills()), across_turns=(mention, window))
    return parts[0] if len(parts) == 1 else None
