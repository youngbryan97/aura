"""Keep verified phrase occurrences through the relational memory authority."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from core.conation.what_they_took_up_from_each_other import MAX_REFERENCE_CHARS

if TYPE_CHECKING:
    from core.conversation.persistence import DeliveredExchange
    from core.social.relational_memory import RelationalMemoryAuthority


def keep_observed_reuse(
    window: Sequence[DeliveredExchange],
    *,
    principal: str,
    session_id: str,
    authority: RelationalMemoryAuthority,
) -> int:
    """Keep the observed words with their principal, session and source revisions."""
    from core.conation.what_they_took_up_from_each_other import what_they_took_up
    from core.conversation_reflection import contains_injection, contains_sensitive

    if not principal or not session_id or not authority.allows(principal, "shared_ground", "recall"):
        return 0
    messages = [(role, words) for pair in window for role, words in (("user", pair.user), ("assistant", pair.reply))]
    observations = what_they_took_up(messages)
    stored = 0
    for evidence in observations:
        sources = [messages[position][1] for position in evidence.said_in]
        if (len(evidence.phrase) > MAX_REFERENCE_CHARS
                or any(contains_sensitive(text) or contains_injection(text) for text in sources)):
            continue
        references = [
            (window[position // 2].exchange_id, window[position // 2].revision, messages[position][0],
             hashlib.sha256(messages[position][1].encode()).hexdigest())
            for position in evidence.said_in
        ]
        digest = hashlib.sha256(json.dumps(
            [session_id, evidence.phrase, references], ensure_ascii=False, separators=(",", ":"),
        ).encode()).hexdigest()
        authority.record(
            principal,
            kind="shared_ground",
            content=evidence.phrase,
            provenance="delivered_conversation_phrase_reuse",
            evidence_digest=digest,
            metadata={
                "context": "Used by both speakers across separate delivered exchanges.",
                "tags": "observed_phrase_reuse",
                "session_id": session_id,
                "exchange_id": window[-1].exchange_id,
                "revision": window[-1].revision,
            },
        )
        stored += 1
        if stored == 3:
            break
    return stored
