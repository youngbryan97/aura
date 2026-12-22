"""Deliver the runtime's own architectural evidence through owner chat."""
from __future__ import annotations

from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.conversation.her_own_answer import her_whole_answer


async def run_bound_self_description(said: str) -> JSONResponse | None:
    from core.conversation.asks_about_the_world import asks_for_sources
    from core.conversation.her_operational_self import read_turn_operational_identity
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if (scope is None or custody is None or turn is None or scope.principal_surface != "owner" or not scope.principal_id
            or scope.session_id != custody.session_id or not custody.admits_current_execution()):
        return None
    if (own := await her_whole_answer(said)) is not None:
        turn.record_receipt("her_own_answer", {"utterance_digest": sha256(said.encode()).hexdigest(), "kind": own.kind,
                                               "answer": own.answer, "read_from": own.read_from}, once=True)
        return await _deliver(said, own.answer, "answered_from_her_own_record", scope.session_id, custody)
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
    return await _deliver(said, answer, "operational_identity_observed", scope.session_id, custody)


async def _deliver(said: str, answer: str, status: str, session_id: str, custody: Any) -> JSONResponse:
    """Serve what her own records settled, with no model generation, and keep the exchange."""
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight

    custody.record_complete_answer(CompleteRuntimeAnswer(said, answer, status, "observed"))
    record_response_path(status, model_generation=False)
    await chat_preflight._log_exchange(said, answer, session_id=session_id, record_experience=False)
    return JSONResponse({
        "response": answer, "status": status, "response_confidence": "observed",
        "live_turn_contract": {
            "response_authority_kind": "operational_state_serialization",
            "response_authority_proven": True,
            "model_generation_used": False,
            "semantic_completion_satisfied": True,
        },
    })
