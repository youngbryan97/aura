"""Use a checked result in a reply whose other obligations remain open."""

from __future__ import annotations

from hashlib import sha256
from typing import Literal

from core.conversation.turn_evidence_custody import (
    current_turn_evidence_custody,
    record_turn_grounding,
)
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.turn_outcome import current_turn

_RECEIPT_KIND = "supporting_reply_evidence"
_DISPOSITION_KIND = "supporting_computation_disposition"


def record_supporting_reply_evidence(
    request: str, *, producer: str, source: str, observed: str, scope: str,
    evidence_roots: tuple[str, ...] = (), consumes_input: bool = False,
) -> bool:
    """Bind a native observation and its scope to the request's exact turn."""
    if not scope:
        return False
    return _record_scoped_support(
        _RECEIPT_KIND, request, producer, source, observed, scope, evidence_roots, consumes_input,
    )


def record_supporting_computation_disposition(
    request: str, *, producer: str, source: str, status: Literal["deferred", "unresolved"],
    evidence_roots: tuple[str, ...], consumes_input: bool = False, detail: str = "",
    gap: Literal["observation_needed", "observation_budget_exhausted"] | None = None,
) -> bool:
    """Report a specialist's admission or completion gap with no claimed result."""
    observation = f"The {producer} computation in this request is {status}. The runtime has no checked result from it."
    if detail := detail.strip():
        observation += f" {detail}"
    return _record_scoped_support(
        _DISPOSITION_KIND, request, producer, source, observation, "", evidence_roots, consumes_input,
        gap=gap if detail and status == "unresolved" else None,
    )


def _record_scoped_support(
    kind: str, request: str, producer: str, source: str, observed: str, scope: str, evidence_roots: tuple[str, ...],
    consumes_input: bool, *, gap: str | None = None,
) -> bool:
    turn, custody = current_turn(), current_turn_evidence_custody()
    if (turn is None or custody is None or turn.turn_id != custody.turn_id
            or not custody.admits_current_execution() or not all((request, producer, source, observed))):
        return False
    payload = {
        "request_sha256": sha256(request.encode()).hexdigest(),
        "source_sha256": sha256(source.encode()).hexdigest(),
        "producer": producer,
        "observation": observed,
        "scope": scope,
        "evidence_roots": evidence_roots,
    }
    if consumes_input and evidence_roots:
        payload["input_consumed_by_specialist"] = True
    if gap and evidence_roots:
        payload["gap"] = gap
    turn.record_receipt(kind, {
        **payload, "observation_sha256": canonical_request_hash(payload),
    }, once=True)
    return record_turn_grounding(f"{observed}\n{scope}" if scope else observed)


def _supporting_observations(kind: str = _RECEIPT_KIND) -> tuple[dict, ...]:
    turn, custody = current_turn(), current_turn_evidence_custody()
    if turn is None or custody is None or turn.turn_id != custody.turn_id or not custody.admits_current_execution():
        return ()
    return tuple(row["payload"] for row in turn.receipts() if row["kind"] == kind)


def has_supporting_reply_evidence() -> bool:
    """Whether this turn already has checked observations for its narrative reply."""
    return bool(_supporting_observations())


def supporting_reply_evidence(request: str, *, producer: str | None = None) -> str:
    """Render kept observations for a reply that could only be partly established."""
    return _render_support(_RECEIPT_KIND, request, producer)


def supporting_reply_dispositions(request: str) -> str:
    """Render pending specialist results without granting finding or completion authority."""
    return _render_support(_DISPOSITION_KIND, request)


def has_actionable_supporting_gap(request: str) -> bool:
    """Whether a computation established a specific requirement for continuing."""
    digest = sha256(request.encode()).hexdigest()
    return any(item["request_sha256"] == digest and item.get("gap") in {"observation_needed", "observation_budget_exhausted"}
               for item in _supporting_observations(_DISPOSITION_KIND))



def fenced_specialist_findings(request: str) -> str:
    """Quote the current request's observations and unresolved computations for language generation."""
    from core.security.prompt_fencing import fence

    material = "\n".join(filter(None, (
        supporting_reply_evidence(request), supporting_reply_dispositions(request),
    )))
    return fence(material, label="specialist findings and limits for this request") if material else ""


def the_question_after_specialist_inputs(request: str, message: str, delivered_evidence: str) -> str:
    """Set aside a consumed formal input only when its result or gap travels with the draft."""
    from core.conversation.request_coverage import markdown_fences

    request_digest = sha256(request.encode()).hexdigest()
    consumed = {
        item["source_sha256"]
        for kind in (_RECEIPT_KIND, _DISPOSITION_KIND)
        for item in _supporting_observations(kind)
        if item["request_sha256"] == request_digest and item.get("input_consumed_by_specialist") is True
        and item["observation"] in delivered_evidence
    }
    if not consumed:
        return message
    for block in markdown_fences(request):
        source = request[block.start:block.end]
        if block.closed and sha256(source.encode()).hexdigest() in consumed and message.count(source) == 1:
            message = message.replace(source, "[Formal input handled by the specialist above.]\n", 1).strip()
    return message


def _render_support(kind: str, request: str, producer: str | None = None) -> str:
    request_digest = sha256(request.encode()).hexdigest()
    return "\n\n".join(dict.fromkeys(
        "\n".join(filter(None, (observation["observation"], observation["scope"])))
        for observation in _supporting_observations(kind) if observation["request_sha256"] == request_digest
        and (producer is None or observation["producer"] == producer)
    ))
