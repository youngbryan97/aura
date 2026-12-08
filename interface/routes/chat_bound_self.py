"""Deliver the runtime's own architectural evidence through owner chat."""
from __future__ import annotations

import asyncio
from hashlib import sha256

from fastapi.responses import JSONResponse


async def run_bound_self_description(said: str) -> JSONResponse | None:
    from core.conversation.asks_about_the_world import asks_for_sources
    from core.conversation.her_operational_self import SelfQuestion, operational_identity, operational_self_questions
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody, record_turn_grounding
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or scope.principal_surface != "owner" or not scope.principal_id
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    if asks_for_sources(said):
        return None
    questions = await asyncio.to_thread(operational_self_questions, said)
    if SelfQuestion.IDENTITY not in questions:
        return None
    answer = await asyncio.to_thread(operational_identity)
    turn.record_receipt("operational_self_description", {
        "utterance_digest": sha256(said.encode()).hexdigest(),
        "description": answer,
    }, once=True)
    if any(question is not SelfQuestion.IDENTITY for question in questions):
        record_turn_grounding("Operational identity observed on this turn\n\n" + answer)
        return None
    status = "operational_identity_observed"
    record_response_path(status, model_generation=False)
    await chat_preflight._log_exchange(said, answer, session_id=scope.session_id, record_experience=False)
    return JSONResponse({
        "response": answer, "status": status, "response_confidence": "observed",
        "live_turn_contract": {
            "response_authority_kind": "operational_state_serialization",
            "response_authority_proven": True,
            "model_generation_used": False,
            "semantic_completion_satisfied": True,
        },
    })
