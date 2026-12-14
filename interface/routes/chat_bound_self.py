"""Deliver the runtime's own architectural evidence through owner chat."""
from __future__ import annotations

from hashlib import sha256

from fastapi.responses import JSONResponse


async def run_bound_self_description(said: str) -> JSONResponse | None:
    from core.conversation.asks_about_the_world import asks_for_sources
    from core.conversation.her_operational_self import read_turn_operational_identity
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or scope.principal_surface != "owner" or not scope.principal_id
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    evidence = await read_turn_operational_identity(said)
    answer = evidence.text
    if not answer:
        return None
    turn.record_receipt("operational_self_description", {
        "utterance_digest": sha256(said.encode()).hexdigest(),
        "description": answer,
        "questions": [
            {"kind": kind.value, "clause_digest": sha256(clause.encode()).hexdigest()}
            for kind, clause in evidence.questions
        ],
    }, once=True)
    if not evidence.complete or asks_for_sources(said):
        from core.conversation.supporting_evidence import record_supporting_reply_evidence

        record_supporting_reply_evidence(
            said, producer="operational_identity", source=said, observed=answer,
            scope="This is the runtime's observed operation. Other parts of the request may need separate evidence.",
        )
        return None
    status = "operational_identity_observed"
    custody.record_complete_answer(CompleteRuntimeAnswer(said, answer, status, "observed"))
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
