"""What a person is shown when no reply of hers formed.

For months the runtime filled that gap in her first person: "I couldn't get
to an answer I'd stand behind on that one", "Ugh, the local answer path
failed before producing a coherent reply. I'm restarting it", "I hit an
error before a coherent answer formed". Each went out as her reply, her
voice read it aloud, and it was kept in her conversation as something she
had said, so her next turn read it there as her own words. Bryan's rule of
13 November is that the runtime's text never stands in her voice.

A turn that ends with no reply of hers now carries an empty reply and a
notice. The window shows the notice as the runtime's, her voice says
nothing, and the exchange keeps the person's words with no reply of hers.
What the runtime held for the message, such as a computed result or what a
tool returned, goes in the notice under its own heading.
"""

from __future__ import annotations

import hashlib
from typing import Any

#: The notice when nothing more specific is known.
NO_REPLY_FORMED = "No reply formed for this message. Send it again to retry."

#: Who the notice is from, in the payload's ``said_by``.
RUNTIME = "runtime"


class RuntimeNotice(str):
    """An out-of-band runtime utterance carried through a legacy text API."""

    __slots__ = ()


def _notice_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def notice_with_what_was_held(why: str, held: str = "") -> str:
    """The notice: why no reply formed, then whatever the runtime held for the message."""

    if not held and is_the_runtimes_notice(why):
        return str(why)
    said = " ".join(str(why or "").split()) or NO_REPLY_FORMED
    found = str(held or "").strip()
    if not found:
        return said
    return f"{said}\n\nWhat the runtime held for it:\n{found}"


def the_runtimes_notice(held: str = "", *, why: str = NO_REPLY_FORMED) -> RuntimeNotice:
    """Compose a runtime notice and bind it to the turn that produced it."""
    from core.conversation.reply_provenance import ReplyProvenance, declare_provenance
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    notice = RuntimeNotice(notice_with_what_was_held(why, held))
    custody = current_turn_evidence_custody()
    if custody is not None:
        custody.record_runtime_notice(_notice_digest(notice))
    declare_provenance(notice, ReplyProvenance.HONEST_FAILURE)
    return notice


def no_reply_fields(why: str, *, held: str = "") -> dict[str, str]:
    """The payload fields of a turn that ends with no reply of hers."""

    return {
        "response": "",
        "notice": notice_with_what_was_held(why, held),
        "said_by": RUNTIME,
        "response_confidence": "failed",
    }


def is_the_runtimes_notice(text: Any) -> bool:
    """Check typed identity or an exact notice already produced by this turn."""
    if isinstance(text, RuntimeNotice):
        return True
    if not isinstance(text, str) or not text:
        return False
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    custody = current_turn_evidence_custody()
    return custody is not None and custody.owns_runtime_notice(_notice_digest(text))


def is_no_reply(payload: Any) -> bool:
    """Whether a turn's payload ended with the runtime's notice and no reply of hers."""

    return (
        isinstance(payload, dict)
        and not str(payload.get("response") or "").strip()
        and bool(str(payload.get("notice") or "").strip())
    )


__all__ = [
    "NO_REPLY_FORMED",
    "RUNTIME",
    "RuntimeNotice",
    "is_no_reply",
    "is_the_runtimes_notice",
    "no_reply_fields",
    "notice_with_what_was_held",
    "the_runtimes_notice",
]
