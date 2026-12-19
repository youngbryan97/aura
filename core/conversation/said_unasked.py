"""What she says in the chat without being asked, kept in the conversation where she said it.

LIVE 7 November 2026, dress rehearsal at 22:44. Over three videos she made twenty remarks and three last words in the
chat window, and the conversation she keeps held none of them: her store had the person's four requests and her four
answers, eight turns. Asked "So what did you think of all three?", her model read a conversation whose last turn was
her choosing Salad Fingers' *Spoons* and guessing what it would be like, and it answered by choosing it again: "I'm
picking Salad Fingers 1: Spoons. I've actually watched it now, so this is my real read rather than a prediction."
Whoever began it, what was said in the chat is the conversation.

A remark is kept with the exchange it follows, the last one complete when it was said, because the chat window shows
it under that exchange. An exchange is a person's message and everything she said until the next one
(``messages_the_request_reaches`` in core/conversation/delivered_history.py), so her model reads a remark as part of
what she said there.

The conversation itself lives with the chat surface, which registers a keeper here (``keep_with``); this module only
carries what was said to whoever keeps it, so anything that speaks for her without being asked can use it.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping

from core.conversation.sitting import current_desk_conversation, desk_context
from core.runtime.errors import record_degradation
from core.runtime.foreground_guard import foreground_activity_reason

logger = logging.getLogger("Aura.Conversation.SaidUnasked")

__all__ = ["is_remark_id", "keep_with", "keep_with_identity", "new_remark_id", "primary_remark_delivered", "she_said_unasked"]

#: Compatibility keepers receive the words, their origin, and when they were spoken.
Keeper = Callable[[str, str, float], Awaitable[bool]]

IdentifiedKeeper = Callable[[str, str, float, str], Awaitable[bool]]
_KEEPERS: list[Keeper] = []
_IDENTIFIED_KEEPERS: list[IdentifiedKeeper] = []


def keep_with(keeper: Keeper) -> None:
    """Register a receiver for remarks from older producers."""
    if keeper not in _KEEPERS:
        _KEEPERS.append(keeper)


def keep_with_identity(keeper: IdentifiedKeeper) -> None:
    """Register a receiver for the occurrence identity minted at delivery."""
    if keeper not in _IDENTIFIED_KEEPERS:
        _IDENTIFIED_KEEPERS.append(keeper)


def new_remark_id() -> str:
    return uuid.uuid4().hex


def is_remark_id(value: str) -> bool:
    return len(value) == 32 and all(digit in "0123456789abcdef" for digit in value)


def prepare_desk_remark(words: str) -> str:
    """Finish the wording before either the transcript or the desktop receives it."""
    from core.conversation.capability_denial import held_to_the_registry
    from core.conversation.response_reliability import complete_truncated_tail, internal_leak_reasons

    words = complete_truncated_tail(words.strip())
    if not words or internal_leak_reasons(words):
        return ""
    return held_to_the_registry(words, served_by="the desk conversation", in_a_turn=False).strip()


def primary_remark_delivered(decision: object) -> bool:
    """A background release and an attempted emission are both distinct from chat delivery."""
    if not isinstance(decision, Mapping):
        return False
    receipt = decision.get("output_receipt_id")
    return (decision.get("action") == "released" and decision.get("target") == "primary"
            and isinstance(receipt, str) and bool(receipt))


def desk_remark_is_current(exchange_id: str, *, work_subject_id: str = "") -> bool:
    """Check the bound exchange and the foreground floor before a desk remark."""
    scope = desk_context()
    active = current_desk_conversation()
    if scope is None or active is None or scope.conversation != active or active.exchange_id != exchange_id:
        return False
    if work_subject_id:
        return active.work_subject_id == work_subject_id and not foreground_activity_reason(include_quiet=False)
    return not foreground_activity_reason()


async def she_said_unasked(words: str, *, origin: str, remark_id: str = "", at: float | None = None) -> bool:
    """Keep ``words``, said in the chat without being asked, in her conversation. True when a keeper kept them."""
    said = str(words or "").strip()
    if not said:
        return False
    at = time.time() if at is None else at
    kept = False
    legacy = [(keeper, ()) for keeper in _KEEPERS]
    identified = [(keeper, (remark_id,)) for keeper in _IDENTIFIED_KEEPERS]
    for keeper, identity in [*legacy, *identified]:
        try:
            kept = bool(await keeper(said, str(origin or ""), at, *identity)) or kept
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
            record_degradation("conversation", exc, severity="warning",
                               action="something she said unasked was shown but not kept in her conversation")
    if not kept:
        logger.debug("No conversation kept a %d-character remark from %d keeper(s)", len(said), len(legacy) + len(identified))
    return kept
