"""Use a checked result in a reply whose other obligations remain open."""

from __future__ import annotations

from hashlib import sha256

from core.conversation.turn_evidence_custody import current_turn_evidence_custody, record_turn_grounding
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.turn_outcome import current_turn

_RECEIPT_KIND = "supporting_reply_evidence"


def record_supporting_reply_evidence(
    request: str, *, producer: str, source: str, observed: str, scope: str,
    evidence_roots: tuple[str, ...] = (),
) -> bool:
    """Bind a native observation and its scope to the request's exact turn."""
    turn, custody = current_turn(), current_turn_evidence_custody()
    if (turn is None or custody is None or turn.turn_id != custody.turn_id
            or not custody.admits_current_execution() or not all((request, producer, source, observed, scope))):
        return False
    payload = {
        "request_sha256": sha256(request.encode()).hexdigest(),
        "source_sha256": sha256(source.encode()).hexdigest(),
        "producer": producer,
        "observation": observed,
        "scope": scope,
        "evidence_roots": evidence_roots,
    }
    turn.record_receipt(_RECEIPT_KIND, {
        **payload, "observation_sha256": canonical_request_hash(payload),
    }, once=True)
    return record_turn_grounding(f"{observed}\n{scope}")


def _supporting_observations() -> tuple[dict, ...]:
    turn, custody = current_turn(), current_turn_evidence_custody()
    if turn is None or custody is None or turn.turn_id != custody.turn_id or not custody.admits_current_execution():
        return ()
    return tuple(row["payload"] for row in turn.receipts() if row["kind"] == _RECEIPT_KIND)


def has_supporting_reply_evidence() -> bool:
    """Whether this turn already has checked observations for its narrative reply."""
    return bool(_supporting_observations())


def supporting_reply_evidence(request: str, *, producer: str | None = None) -> str:
    """Render kept observations for a reply that could only be partly established."""
    request_digest = sha256(request.encode()).hexdigest()
    return "\n\n".join(dict.fromkeys(
        f"{observation['observation']}\n{observation['scope']}"
        for observation in _supporting_observations() if observation["request_sha256"] == request_digest
        and (producer is None or observation["producer"] == producer)
    ))
