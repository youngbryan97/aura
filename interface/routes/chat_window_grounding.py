"""Ground a typed owner request in a fresh desktop observation."""
from __future__ import annotations

import json

from fastapi.responses import JSONResponse

from core.agency.measure_window_transitions import WindowGrounding, WindowGroundingRequest, read_window_grounding
from core.cognition.structured_operation_arguments import read_json_literal
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.errors import record_degradation
from core.runtime.executors import run_blocking_io
from core.runtime.the_turn_clock import time_for_supporting_read
from core.runtime.turn_outcome import current_turn
from core.verify.turn_receipt import record_response_path
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
from interface.routes.chat_http_shapes import observed_capability_response
from interface.routes.chat_inquiry_clarification import _active_owner


async def run_window_grounding(said: str) -> JSONResponse | None:
    """Read one nominated foreground surface under owner and screen policy."""
    if len(said) > 4096 or not said.lstrip().startswith("{") or not _active_owner(said):
        return None
    try:
        document = read_json_literal(said.strip())
    except (ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or document.get("schema") != "aura.window_grounding.v1":
        return None
    turn, scope, custody = current_turn(), current_shared_past_scope(), current_turn_evidence_custody()
    if turn is None or scope is None or custody is None:
        return None

    try:
        request = WindowGroundingRequest.model_validate_json(said)
    except ValueError:
        result = WindowGrounding("invalid_request", "The application, control selectors, or state bounds could not be bound.")
    else:
        if not custody.claim_capability_dispatches(frozenset({"window_grounding"}), f"{turn.turn_id}:window-grounding"):
            result = WindowGrounding("operation_attempt_exists", "This turn already attempted the window reading.")
        else:
            try:
                result = await run_blocking_io(read_window_grounding, request,
                                               timeout_s=time_for_supporting_read(3.0), label="window_grounding")
            except TimeoutError:
                result = WindowGrounding("timeout", "The nominated window did not return a reading in time.")
            except _CHAT_RECOVERABLE_ERRORS as exc:
                record_degradation("chat.window_grounding", exc, enforce_failure_policy=False,
                                   action="left the window state unresolved")
                result = WindowGrounding("inventory_unavailable", "The window could not supply a checked reading.")

    text = result.reason
    if result.measurement is not None:
        values = ", ".join(
            f"{json.dumps(axis)} = {lo}" if lo == hi else f"{json.dumps(axis)} between {lo} and {hi}"
            for axis, (lo, hi) in sorted(result.measurement.measurements.items())
        )
        text = f"I measured {values} in the nominated window."
        if result.anchor is not None:
            text += f" The reading matches {json.dumps(result.anchor)} under the supplied state definitions."
        elif result.candidates:
            text += " The reading leaves the state unresolved."
            if result.next_axis is not None:
                text += f" An exact reading of {json.dumps(result.next_axis)} could narrow it down."
        else:
            text += " The reading falls outside the supplied state definitions."
    turn.record_receipt("window_grounding", {
        "request_sha256": canonical_request_hash(document), "status": result.status,
        "capture": result.measurement.model_dump(mode="json") if result.measurement else None,
        "anchor": result.anchor, "candidates": result.candidates, "next_axis": result.next_axis,
    }, once=True)
    status = "window_grounded" if result.anchor is not None else "window_grounding_open"
    from interface.routes import chat_preflight

    await chat_preflight._log_exchange(said, text, session_id=scope.session_id, record_experience=False)
    record_response_path(status, model_generation=False)
    return observed_capability_response(said, text, status=status, complete=result.anchor is not None)
